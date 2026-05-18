from transformers import PretrainedConfig, PreTrainedModel
config = PretrainedConfig()
model = PreTrainedModel(config)
print(f"Has all_tied_weights_keys: {hasattr(model, 'all_tied_weights_keys')}")
if hasattr(model, 'all_tied_weights_keys'):
    print(f"Value: {model.all_tied_weights_keys}")
    print(f"Type: {type(model.all_tied_weights_keys)}")
