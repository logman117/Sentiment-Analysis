"""
Model Module - Sentiment Analysis
Handles BERT model loading and configuration.
"""

import torch
import torch.nn as nn
from transformers import (
    AutoModelForSequenceClassification,
    AutoConfig
)
from pathlib import Path
from typing import Dict, Any, Optional, List


# Available models for sentiment analysis
AVAILABLE_MODELS = {
    'bert-base-uncased': {
        'num_parameters': 110_000_000,
        'description': 'BERT base model (uncased)'
    },
    'bert-large-uncased': {
        'num_parameters': 340_000_000,
        'description': 'BERT large model (uncased)'
    },
    'distilbert-base-uncased': {
        'num_parameters': 66_000_000,
        'description': 'DistilBERT - 40% smaller, 60% faster than BERT'
    },
    'roberta-base': {
        'num_parameters': 125_000_000,
        'description': 'RoBERTa base model'
    },
    'albert-base-v2': {
        'num_parameters': 12_000_000,
        'description': 'ALBERT - parameter efficient BERT'
    }
}


def load_bert_model(
    model_name: str,
    num_labels: int = 2,
    dropout: Optional[float] = None
) -> nn.Module:
    """
    Load BERT-based model for sequence classification.

    Args:
        model_name: HuggingFace model name
        num_labels: Number of output classes
        dropout: Custom dropout rate (optional)

    Returns:
        Model instance
    """
    config = AutoConfig.from_pretrained(model_name)
    config.num_labels = num_labels

    if dropout is not None:
        config.hidden_dropout_prob = dropout
        config.attention_probs_dropout_prob = dropout
        # For DistilBERT
        if hasattr(config, 'seq_classif_dropout'):
            config.seq_classif_dropout = dropout

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        config=config
    )

    return model


def save_model(model: nn.Module, save_path: Path) -> None:
    """
    Save model to disk.

    Args:
        model: Model to save
        save_path: Directory to save to
    """
    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_path)


def load_saved_model(load_path: Path) -> nn.Module:
    """
    Load saved model from disk.

    Args:
        load_path: Directory to load from

    Returns:
        Loaded model
    """
    return AutoModelForSequenceClassification.from_pretrained(load_path)


def get_available_models() -> List[str]:
    """
    Get list of available model names.

    Returns:
        List of model names
    """
    return list(AVAILABLE_MODELS.keys())


def get_model_info(model_name: str) -> Dict[str, Any]:
    """
    Get information about a model.

    Args:
        model_name: Model name

    Returns:
        Dictionary with model info
    """
    if model_name in AVAILABLE_MODELS:
        return AVAILABLE_MODELS[model_name]

    # For models not in our list, try to load config
    try:
        config = AutoConfig.from_pretrained(model_name)
        return {
            'num_parameters': sum(
                p.numel() for p in
                AutoModelForSequenceClassification.from_pretrained(model_name).parameters()
            ),
            'description': f'Model: {model_name}'
        }
    except Exception:
        return {'num_parameters': 0, 'description': 'Unknown model'}


def count_parameters(model: nn.Module) -> int:
    """
    Count trainable parameters in model.

    Args:
        model: PyTorch model

    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def freeze_base_model(model: nn.Module, freeze: bool = True) -> None:
    """
    Freeze or unfreeze base model layers.

    Args:
        model: Model instance
        freeze: If True, freeze base layers
    """
    # Get base model (varies by architecture)
    base = None
    if hasattr(model, 'bert'):
        base = model.bert
    elif hasattr(model, 'distilbert'):
        base = model.distilbert
    elif hasattr(model, 'roberta'):
        base = model.roberta
    elif hasattr(model, 'albert'):
        base = model.albert

    if base is not None:
        for param in base.parameters():
            param.requires_grad = not freeze
