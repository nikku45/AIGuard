import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, item):
        text = str(self.texts[item])
        label = self.labels[item]

        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )

        return {
            'text': text,
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def train_epoch(model, data_loader, optimizer, device, scheduler, n_examples):
    model = model.train()
    losses = []
    correct_predictions = 0

    for d in data_loader:
        input_ids = d["input_ids"].to(device)
        attention_mask = d["attention_mask"].to(device)
        labels = d["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss
        logits = outputs.logits
        
        _, preds = torch.max(logits, dim=1)
        correct_predictions += torch.sum(preds == labels)
        losses.append(loss.item())

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

    return correct_predictions.double() / n_examples, sum(losses) / len(losses)

def eval_model(model, data_loader, device, n_examples):
    model = model.eval()
    losses = []
    correct_predictions = 0

    with torch.no_grad():
        for d in data_loader:
            input_ids = d["input_ids"].to(device)
            attention_mask = d["attention_mask"].to(device)
            labels = d["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss
            logits = outputs.logits
            
            _, preds = torch.max(logits, dim=1)
            correct_predictions += torch.sum(preds == labels)
            losses.append(loss.item())

    return correct_predictions.double() / n_examples, sum(losses) / len(losses)

def main():
    # Configuration
    MODEL_NAME = 'roberta-base' # Standard RoBERTa for high accuracy
    MAX_LEN = 512  # Maximum sequence length
    BATCH_SIZE = 16 # Optimized for GPU
    EPOCHS = 5     # 5 epochs for deep fine-tuning
    LEARNING_RATE = 2e-5
    DATA_SUBSET_SIZE = 0 # 0 means use the FULL dataset (best for GPU)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    logger.info(f"Using device: {DEVICE}")

    # Load HC3 dataset (Placeholder for actual loading logic)
    # In a real scenario, we would use the 'datasets' library
    # For now, this script expects a CSV or similar, but we'll try to use HF if available
    try:
        from datasets import load_dataset
        logger.info("Downloading HC3 dataset...")
        dataset = load_dataset('Hello-SimpleAI/HC3', 'default', revision='refs/convert/parquet')
        df = pd.DataFrame(dataset['train'])
        # HC3 specific processing: label 0 for human, 1 for AI
        # Assuming HC3 has 'human_answers' and 'chatgpt_answers'
        # We need to flatten this into [text, label]
        rows = []
        for _, row in df.iterrows():
            for h in row['human_answers']:
                rows.append({'text': h, 'label': 0})
            for a in row['chatgpt_answers']:
                rows.append({'text': a, 'label': 1})
        df_processed = pd.DataFrame(rows)
        
        # CPU Optimization: Shuffle and take a subset
        if DATA_SUBSET_SIZE > 0:
            logger.info(f"Subsetting data to {DATA_SUBSET_SIZE} samples for speed...")
            df_processed = df_processed.sample(n=min(DATA_SUBSET_SIZE, len(df_processed)), random_state=42).reset_index(drop=True)
            
    except Exception as e:
        logger.error(f"Failed to load HC3 dataset from HuggingFace: {e}")
        # Fallback to local or dummy data for testing if needed
        return

    df_train, df_test = train_test_split(df_processed, test_size=0.3, random_state=42)
    df_val, df_test = train_test_split(df_test, test_size=0.5, random_state=42)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    train_data_loader = DataLoader(
        TextDataset(df_train.text.to_numpy(), df_train.label.to_numpy(), tokenizer, MAX_LEN),
        batch_size=BATCH_SIZE,
        num_workers=0
    )

    val_data_loader = DataLoader(
        TextDataset(df_val.text.to_numpy(), df_val.label.to_numpy(), tokenizer, MAX_LEN),
        batch_size=BATCH_SIZE,
        num_workers=0
    )

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    model = model.to(DEVICE)

    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, correct_bias=False)
    total_steps = len(train_data_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=500,
        num_training_steps=total_steps
    )

    best_accuracy = 0

    for epoch in range(EPOCHS):
        logger.info(f'Epoch {epoch + 1}/{EPOCHS}')
        train_acc, train_loss = train_epoch(
            model,
            train_data_loader,
            optimizer,
            DEVICE,
            scheduler,
            len(df_train)
        )
        logger.info(f'Train loss {train_loss} accuracy {train_acc}')

        val_acc, val_loss = eval_model(
            model,
            val_data_loader,
            DEVICE,
            len(df_val)
        )
        logger.info(f'Val loss {val_loss} accuracy {val_acc}')

        if val_acc > best_accuracy:
            os.makedirs('../../models/text_classifier', exist_ok=True)
            model.save_pretrained('../../models/text_classifier')
            tokenizer.save_pretrained('../../models/text_classifier')
            best_accuracy = val_acc

if __name__ == '__main__':
    main()
