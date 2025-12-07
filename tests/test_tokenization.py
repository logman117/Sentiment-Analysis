"""
TDD Tests for Tokenization - Sentiment Analysis
Tests written FIRST before implementation (RED phase)
"""

import pytest
import torch
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestTokenizer:
    """Tests for BERT tokenizer."""

    def test_create_tokenizer(self):
        """Test creating tokenizer."""
        from tokenizer import create_tokenizer

        tokenizer = create_tokenizer('bert-base-uncased')

        assert tokenizer is not None
        assert hasattr(tokenizer, 'encode')

    def test_tokenize_single_text(self):
        """Test tokenizing single text."""
        from tokenizer import create_tokenizer, tokenize_text

        tokenizer = create_tokenizer('bert-base-uncased')
        text = "This is a test sentence."

        tokens = tokenize_text(tokenizer, text, max_length=128)

        assert 'input_ids' in tokens
        assert 'attention_mask' in tokens
        assert len(tokens['input_ids']) <= 128

    def test_tokenize_batch(self):
        """Test tokenizing batch of texts."""
        from tokenizer import create_tokenizer, tokenize_batch

        tokenizer = create_tokenizer('bert-base-uncased')
        texts = ["This is great!", "This is terrible."]

        batch = tokenize_batch(tokenizer, texts, max_length=128)

        assert 'input_ids' in batch
        assert len(batch['input_ids']) == 2

    def test_tokenizer_handles_long_text(self):
        """Test tokenizer truncates long text."""
        from tokenizer import create_tokenizer, tokenize_text

        tokenizer = create_tokenizer('bert-base-uncased')
        long_text = "word " * 1000  # Very long text

        tokens = tokenize_text(tokenizer, long_text, max_length=256)

        assert len(tokens['input_ids']) == 256


class TestTokenizedDataset:
    """Tests for tokenized dataset."""

    def test_create_tokenized_dataset(self):
        """Test creating tokenized dataset."""
        from tokenizer import create_tokenizer, TokenizedDataset

        tokenizer = create_tokenizer('bert-base-uncased')
        texts = ["Great movie!", "Terrible film."]
        labels = [1, 0]

        dataset = TokenizedDataset(texts, labels, tokenizer, max_length=128)

        assert len(dataset) == 2

    def test_tokenized_dataset_getitem(self):
        """Test getting item from tokenized dataset."""
        from tokenizer import create_tokenizer, TokenizedDataset

        tokenizer = create_tokenizer('bert-base-uncased')
        texts = ["Great movie!", "Terrible film."]
        labels = [1, 0]

        dataset = TokenizedDataset(texts, labels, tokenizer, max_length=128)
        item = dataset[0]

        assert 'input_ids' in item
        assert 'attention_mask' in item
        assert 'labels' in item
        assert isinstance(item['input_ids'], torch.Tensor)

    def test_tokenized_dataset_returns_tensors(self):
        """Test dataset returns PyTorch tensors."""
        from tokenizer import create_tokenizer, TokenizedDataset

        tokenizer = create_tokenizer('bert-base-uncased')
        texts = ["Great movie!"]
        labels = [1]

        dataset = TokenizedDataset(texts, labels, tokenizer, max_length=128)
        item = dataset[0]

        assert item['input_ids'].dtype == torch.long
        assert item['attention_mask'].dtype == torch.long


class TestDataCollator:
    """Tests for data collator."""

    def test_data_collator(self):
        """Test data collator for batching."""
        from tokenizer import create_tokenizer, TokenizedDataset, get_data_collator

        tokenizer = create_tokenizer('bert-base-uncased')
        texts = ["Short.", "A bit longer sentence here."]
        labels = [1, 0]

        dataset = TokenizedDataset(texts, labels, tokenizer, max_length=128)
        collator = get_data_collator(tokenizer)

        batch = collator([dataset[0], dataset[1]])

        assert 'input_ids' in batch
        assert batch['input_ids'].shape[0] == 2


class TestSpecialTokens:
    """Tests for special token handling."""

    def test_cls_token_present(self):
        """Test CLS token is at start."""
        from tokenizer import create_tokenizer, tokenize_text

        tokenizer = create_tokenizer('bert-base-uncased')
        text = "Hello world"

        tokens = tokenize_text(tokenizer, text, max_length=128)
        
        # CLS token should be first
        assert tokens['input_ids'][0] == tokenizer.cls_token_id

    def test_sep_token_present(self):
        """Test SEP token is present."""
        from tokenizer import create_tokenizer, tokenize_text

        tokenizer = create_tokenizer('bert-base-uncased')
        text = "Hello world"

        tokens = tokenize_text(tokenizer, text, max_length=128)
        
        # SEP token should be in sequence
        assert tokenizer.sep_token_id in tokens['input_ids']
