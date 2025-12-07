"""
Data Loading Module - Sentiment Analysis
Handles IMDB dataset loading and preprocessing.
"""

import re
from typing import Tuple, Optional
from datasets import load_dataset, Dataset


def load_imdb_dataset() -> Tuple[Dataset, Dataset]:
    """
    Load IMDB dataset from HuggingFace.

    Returns:
        Tuple of (train_dataset, test_dataset)
    """
    dataset = load_dataset('imdb')
    return dataset['train'], dataset['test']


def sample_dataset(
    dataset: Dataset,
    n_samples: int,
    stratified: bool = False,
    seed: int = 42
) -> Dataset:
    """
    Sample subset of dataset.

    Args:
        dataset: HuggingFace Dataset
        n_samples: Number of samples to take
        stratified: If True, preserve label distribution
        seed: Random seed

    Returns:
        Sampled dataset
    """
    if stratified:
        # Get indices for each class
        pos_indices = [i for i, l in enumerate(dataset['label']) if l == 1]
        neg_indices = [i for i, l in enumerate(dataset['label']) if l == 0]

        import random
        random.seed(seed)

        # Sample equal from each class
        n_per_class = n_samples // 2
        sampled_pos = random.sample(pos_indices, min(n_per_class, len(pos_indices)))
        sampled_neg = random.sample(neg_indices, min(n_per_class, len(neg_indices)))

        # Handle odd n_samples
        if n_samples % 2 == 1:
            remaining = list(set(range(len(dataset))) - set(sampled_pos) - set(sampled_neg))
            if remaining:
                sampled_pos.append(random.choice(remaining))

        all_indices = sampled_pos + sampled_neg
        random.shuffle(all_indices)

        return dataset.select(all_indices)
    else:
        return dataset.shuffle(seed=seed).select(range(min(n_samples, len(dataset))))


def create_val_split(
    dataset: Dataset,
    val_ratio: float = 0.1,
    seed: int = 42
) -> Tuple[Dataset, Dataset]:
    """
    Create validation split from training data.

    Args:
        dataset: Training dataset
        val_ratio: Fraction for validation
        seed: Random seed

    Returns:
        Tuple of (train_split, val_split)
    """
    # Use train_test_split without stratify_by_column to avoid numpy copy issue
    split = dataset.train_test_split(test_size=val_ratio, seed=seed)
    return split['train'], split['test']


def clean_text(text: str) -> str:
    """
    Clean text for processing.

    Args:
        text: Raw text

    Returns:
        Cleaned text
    """
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)

    # Remove multiple spaces
    text = re.sub(r'\s+', ' ', text)

    # Strip whitespace
    text = text.strip()

    return text


def preprocess_dataset(dataset: Dataset) -> Dataset:
    """
    Preprocess entire dataset.

    Args:
        dataset: Raw dataset

    Returns:
        Preprocessed dataset
    """
    def preprocess_example(example):
        example['text'] = clean_text(example['text'])
        return example

    return dataset.map(preprocess_example)
