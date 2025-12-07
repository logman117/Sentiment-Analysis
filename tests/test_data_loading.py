"""
TDD Tests for Data Loading - Sentiment Analysis
Tests written FIRST before implementation (RED phase)
"""

import pytest
import torch
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestIMDBDataset:
    """Tests for IMDB dataset loading."""

    def test_load_imdb_dataset(self):
        """Test loading IMDB dataset from HuggingFace."""
        from data_loader import load_imdb_dataset

        train_data, test_data = load_imdb_dataset()

        assert train_data is not None
        assert test_data is not None
        assert len(train_data) > 0
        assert len(test_data) > 0

    def test_dataset_has_required_columns(self):
        """Test dataset has text and label columns."""
        from data_loader import load_imdb_dataset

        train_data, _ = load_imdb_dataset()

        assert 'text' in train_data.column_names
        assert 'label' in train_data.column_names

    def test_dataset_labels_are_binary(self):
        """Test labels are 0 or 1 (negative/positive)."""
        from data_loader import load_imdb_dataset

        train_data, _ = load_imdb_dataset()

        labels = set(train_data['label'])
        assert labels == {0, 1}

    def test_dataset_balanced(self):
        """Test dataset is reasonably balanced."""
        from data_loader import load_imdb_dataset

        train_data, _ = load_imdb_dataset()

        num_positive = sum(1 for l in train_data['label'] if l == 1)
        num_negative = sum(1 for l in train_data['label'] if l == 0)

        ratio = num_positive / num_negative
        assert 0.8 <= ratio <= 1.2  # Within 20% balance


class TestDataSampling:
    """Tests for data sampling functionality."""

    def test_sample_dataset(self):
        """Test sampling subset of data."""
        from data_loader import load_imdb_dataset, sample_dataset

        train_data, _ = load_imdb_dataset()
        sampled = sample_dataset(train_data, n_samples=1000)

        assert len(sampled) == 1000

    def test_stratified_sample(self):
        """Test stratified sampling preserves label distribution."""
        from data_loader import load_imdb_dataset, sample_dataset

        train_data, _ = load_imdb_dataset()
        sampled = sample_dataset(train_data, n_samples=1000, stratified=True)

        num_positive = sum(1 for l in sampled['label'] if l == 1)
        num_negative = sum(1 for l in sampled['label'] if l == 0)

        # Should be roughly balanced
        ratio = num_positive / num_negative
        assert 0.9 <= ratio <= 1.1


class TestTrainValSplit:
    """Tests for train/validation split."""

    def test_create_val_split(self):
        """Test creating validation split from training data."""
        from data_loader import load_imdb_dataset, create_val_split

        train_data, _ = load_imdb_dataset()
        train_split, val_split = create_val_split(train_data, val_ratio=0.1)

        total = len(train_split) + len(val_split)
        val_ratio = len(val_split) / total

        assert 0.08 <= val_ratio <= 0.12

    def test_splits_no_overlap(self):
        """Test train and val splits have no overlap."""
        from data_loader import load_imdb_dataset, create_val_split

        train_data, _ = load_imdb_dataset()
        
        # Use smaller sample for test
        from data_loader import sample_dataset
        sampled = sample_dataset(train_data, n_samples=100)
        
        train_split, val_split = create_val_split(sampled, val_ratio=0.2)

        # Convert to sets of texts for comparison
        train_texts = set(train_split['text'])
        val_texts = set(val_split['text'])

        assert len(train_texts.intersection(val_texts)) == 0


class TestTextPreprocessing:
    """Tests for text preprocessing."""

    def test_clean_text(self):
        """Test basic text cleaning."""
        from data_loader import clean_text

        dirty = "<br /><br />This is a TEST!!!   Multiple   spaces"
        clean = clean_text(dirty)

        assert "<br" not in clean
        assert "  " not in clean  # No double spaces

    def test_clean_text_preserves_content(self):
        """Test cleaning preserves meaningful content."""
        from data_loader import clean_text

        text = "This movie was great!"
        cleaned = clean_text(text)

        assert "movie" in cleaned.lower()
        assert "great" in cleaned.lower()

    def test_preprocess_dataset(self):
        """Test preprocessing entire dataset."""
        from data_loader import load_imdb_dataset, preprocess_dataset, sample_dataset

        train_data, _ = load_imdb_dataset()
        sampled = sample_dataset(train_data, n_samples=100)
        processed = preprocess_dataset(sampled)

        assert len(processed) == 100
        assert 'text' in processed.column_names
