import os
import torch
import torch.nn as nn
from types import SimpleNamespace
from transformers import AutoTokenizer, AutoConfig, AutoModel, PreTrainedModel
# EfficientNet import removed — no longer used for image detection
import logging

logger = logging.getLogger(__name__)


# ─── Custom Model Class (required by desklib/ai-text-detector-v1.01) ────────
# This model uses mean-pooling + a linear classifier head, NOT the standard
# HuggingFace SequenceClassification head (which uses CLS-token pooling).
# Loading with AutoModelForSequenceClassification causes a complete weight
# mismatch and produces random/garbage predictions.
# Reference: https://huggingface.co/desklib/ai-text-detector-v1.01
# ─────────────────────────────────────────────────────────────────────────────

class DesklibAIDetectionModel(PreTrainedModel):
    """
    Custom model architecture for the Desklib AI Text Detector.
    Uses DeBERTa-v3-large as a base with mean pooling and a single-logit
    classifier head. Must be loaded with this class, NOT AutoModelForSequenceClassification.
    """
    config_class = AutoConfig
    # Required by transformers 5.x
    _tied_weights_keys = {}
    _keys_to_ignore_on_load_missing = [r"pooler\..*"]

    def __init__(self, config):
        super().__init__(config)
        # Initialize the base transformer model (keys prefixed with 'model.')
        self.model = AutoModel.from_config(config)
        # Single-logit classifier head
        self.classifier = nn.Linear(config.hidden_size, 1)
        # Initialize weights and internal attributes (handled by PreTrainedModel.post_init)
        self.post_init()

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        # Forward pass through the transformer
        outputs = self.model(input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs[0]

        # Mean pooling (NOT CLS-token pooling)
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, dim=1)
        sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
        pooled_output = sum_embeddings / sum_mask

        # Classifier
        logits = self.classifier(pooled_output)

        loss = None
        if labels is not None:
            loss_fct = nn.BCEWithLogitsLoss()
            loss = loss_fct(logits.view(-1), labels.float())

        # Return a namespace with .logits so existing code (outputs.logits) works
        return SimpleNamespace(logits=logits, loss=loss)


class ModelManager:
    _instance = None
    text_model = None
    text_tokenizer = None
    image_model = None
    perplexity_model = None
    perplexity_tokenizer = None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelManager, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def load_models(self):
        if self._initialized:
            return

        logger.info(f"Loading models on device: {self.device}")
        
        # Load Text Model
        # Prioritize local path, then environment variable, then the specific desklib pre-trained model
        text_model_path = os.getenv("TEXT_MODEL_PATH", "desklib/ai-text-detector-v1.01")
        
        try:
            logger.info(f"Loading Text Model: {text_model_path}")
            self.text_tokenizer = AutoTokenizer.from_pretrained(text_model_path)
            
            # Load using the CUSTOM model class that matches the checkpoint's architecture.
            # This uses mean-pooling + linear head, matching how the model was trained.
            self.text_model = DesklibAIDetectionModel.from_pretrained(text_model_path)
            
            # Force num_labels=1 on config for downstream sigmoid logic
            self.text_model.config.num_labels = 1
            
            self.text_model.to(self.device)
            self.text_model.eval()
            logger.info("Text model loaded and verified successfully.")

        except Exception as e:
            logger.error(f"Error loading text model {text_model_path}: {e}")
            logger.warning("Text detection will use fallback heuristic.")

        # Load Image Model
        # Using Organika/sdxl-detector: a Swin Transformer fine-tuned on modern AI generators
        # (SDXL, DALL-E 3, Midjourney v5+). Replaces umm-maybe/AI-image-detector which was
        # trained only on SD v1/v2 and couldn't detect ChatGPT/DALL-E 3 images.
        # Previous models:
        #   - umm-maybe/AI-image-detector (ViT, SD v1/v2 only — missed DALL-E 3)
        #   - prithivMLmods/Deep-Fake-Detector-v2-Model (facial deepfake — wrong task)
        image_model_path = os.getenv("IMAGE_MODEL_PATH", "Organika/sdxl-detector")
        
        try:
            logger.info(f"Loading Image Model: {image_model_path}")
            from transformers import AutoModelForImageClassification, AutoImageProcessor
            self.image_processor = AutoImageProcessor.from_pretrained(image_model_path)
            self.image_model = AutoModelForImageClassification.from_pretrained(image_model_path)
            self.image_model.to(self.device)
            self.image_model.eval()
            logger.info("Image model loaded successfully.")
        except Exception as e:
            logger.error(f"Error loading image model {image_model_path}: {e}")
            logger.warning("Image detection will use fallback.")

        # Load GPT-2 Model for Perplexity (Phase 4 requirement)
        try:
            logger.info("Loading lightweight GPT-2 for Perplexity estimation...")
            from transformers import AutoModelForCausalLM
            self.perplexity_tokenizer = AutoTokenizer.from_pretrained("gpt2")
            self.perplexity_model = AutoModelForCausalLM.from_pretrained("gpt2")
            self.perplexity_model.to(self.device)
            self.perplexity_model.eval()
            logger.info("GPT-2 loaded successfully for Perplexity calculations.")
        except Exception as e:
            logger.error(f"Error loading GPT-2: {e}")
            logger.warning("Perplexity will fall back to calibrated heuristic.")


        self._initialized = True

    @property
    def is_ready(self):
        return self._initialized

model_manager = ModelManager()
