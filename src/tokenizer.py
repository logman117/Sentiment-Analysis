"""
Tokenization Module - Sentiment Analysis
Handles BERT tokenization and dataset creation.
"""

import torch
from torch.utils.data import Dataset as TorchDataset
from transformers import AutoTokenizer, DataCollatorWithPadding
from typing import List, Dict, Any, Optional


def create_tokenizer(model_name: str):
    """
    Create tokenizer for specified model.

    Args:
        model_name: HuggingFace model name

    Returns:
        Tokenizer instance
    """
    return AutoTokenizer.from_pretrained(model_name)


def tokenize_text(
    tokenizer,
    text: str,
    max_length: int = 512
) -> Dict[str, List[int]]:
    """
    Tokenize single text.

    Args:
        tokenizer: Tokenizer instance
        text: Text to tokenize
        max_length: Maximum sequence length

    Returns:
        Dictionary with input_ids and attention_mask
    """
    encoding = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        padding='max_length',
        return_tensors=None
    )
    return {
        'input_ids': encoding['input_ids'],
        'attention_mask': encoding['attention_mask']
    }


def tokenize_batch(
    tokenizer,
    texts: List[str],
    max_length: int = 512
) -> Dict[str, List[List[int]]]:
    """
    Tokenize batch of texts.

    Args:
        tokenizer: Tokenizer instance
        texts: List of texts
        max_length: Maximum sequence length

    Returns:
        Dictionary with batched input_ids and attention_mask
    """
    encoding = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding='max_length',
        return_tensors=None
    )
    return {
        'input_ids': encoding['input_ids'],
        'attention_mask': encoding['attention_mask']
    }


class TokenizedDataset(TorchDataset):
    """PyTorch Dataset for tokenized texts."""

    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        tokenizer,
        max_length: int = 512
    ):
        """
        Initialize tokenized dataset.

        Args:
            texts: List of texts
            labels: List of labels
            tokenizer: Tokenizer instance
            max_length: Maximum sequence length
        """
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.texts[idx]
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(label, dtype=torch.long)
        }


def get_data_collator(tokenizer):
    """
    Get data collator for dynamic padding.

    Args:
        tokenizer: Tokenizer instance

    Returns:
        DataCollator instance
    """
    return DataCollatorWithPadding(tokenizer=tokenizer)
