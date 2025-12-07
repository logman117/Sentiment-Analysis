"""
TDD Tests for Model - Sentiment Analysis
Tests written FIRST before implementation (RED phase)
"""

import pytest
import torch
import torch.nn as nn
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestBERTModel:
    """Tests for BERT model loading."""

    def test_load_bert_model(self):
        """Test loading BERT model for sequence classification."""
        from model import load_bert_model

        model = load_bert_model('bert-base-uncased', num_labels=2)

        assert model is not None
        assert isinstance(model, nn.Module)

    def test_model_forward_pass(self):
        """Test model forward pass."""
        from model import load_bert_model

        model = load_bert_model('bert-base-uncased', num_labels=2)
        
        # Create dummy input
        input_ids = torch.randint(0, 30522, (2, 128))
        attention_mask = torch.ones(2, 128, dtype=torch.long)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        assert hasattr(outputs, 'logits')
        assert outputs.logits.shape == (2, 2)

    def test_model_with_labels(self):
        """Test model computes loss with labels."""
        from model import load_bert_model

        model = load_bert_model('bert-base-uncased', num_labels=2)
        
        input_ids = torch.randint(0, 30522, (2, 128))
        attention_mask = torch.ones(2, 128, dtype=torch.long)
        labels = torch.tensor([0, 1])

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

        assert hasattr(outputs, 'loss')
        assert outputs.loss > 0


class TestDistilBERTModel:
    """Tests for DistilBERT model (lighter alternative)."""

    def test_load_distilbert_model(self):
        """Test loading DistilBERT model."""
        from model import load_bert_model

        model = load_bert_model('distilbert-base-uncased', num_labels=2)

        assert model is not None

    def test_distilbert_forward_pass(self):
        """Test DistilBERT forward pass."""
        from model import load_bert_model

        model = load_bert_model('distilbert-base-uncased', num_labels=2)
        
        input_ids = torch.randint(0, 30522, (2, 64))
        attention_mask = torch.ones(2, 64, dtype=torch.long)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        assert outputs.logits.shape == (2, 2)


class TestModelConfiguration:
    """Tests for model configuration."""

    def test_model_num_labels(self):
        """Test model with different number of labels."""
        from model import load_bert_model

        model_binary = load_bert_model('distilbert-base-uncased', num_labels=2)
        model_multi = load_bert_model('distilbert-base-uncased', num_labels=3)

        input_ids = torch.randint(0, 30522, (1, 64))
        attention_mask = torch.ones(1, 64, dtype=torch.long)

        out_binary = model_binary(input_ids=input_ids, attention_mask=attention_mask)
        out_multi = model_multi(input_ids=input_ids, attention_mask=attention_mask)

        assert out_binary.logits.shape[-1] == 2
        assert out_multi.logits.shape[-1] == 3

    def test_model_dropout_config(self):
        """Test model with custom dropout."""
        from model import load_bert_model

        model = load_bert_model('distilbert-base-uncased', num_labels=2, dropout=0.3)

        assert model is not None


class TestModelModes:
    """Tests for model training/eval modes."""

    def test_model_train_mode(self):
        """Test model in training mode."""
        from model import load_bert_model

        model = load_bert_model('distilbert-base-uncased', num_labels=2)
        model.train()

        assert model.training == True

    def test_model_eval_mode(self):
        """Test model in evaluation mode."""
        from model import load_bert_model

        model = load_bert_model('distilbert-base-uncased', num_labels=2)
        model.eval()

        assert model.training == False

    def test_eval_mode_deterministic(self):
        """Test eval mode gives consistent outputs."""
        from model import load_bert_model

        model = load_bert_model('distilbert-base-uncased', num_labels=2)
        model.eval()

        input_ids = torch.randint(0, 30522, (1, 64))
        attention_mask = torch.ones(1, 64, dtype=torch.long)

        with torch.no_grad():
            out1 = model(input_ids=input_ids, attention_mask=attention_mask)
            out2 = model(input_ids=input_ids, attention_mask=attention_mask)

        torch.testing.assert_close(out1.logits, out2.logits)


class TestGPUCompatibility:
    """Tests for GPU compatibility."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_model_to_cuda(self):
        """Test model can be moved to CUDA."""
        from model import load_bert_model

        model = load_bert_model('distilbert-base-uncased', num_labels=2)
        model = model.cuda()

        assert next(model.parameters()).is_cuda

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_forward_on_cuda(self):
        """Test forward pass on CUDA."""
        from model import load_bert_model

        model = load_bert_model('distilbert-base-uncased', num_labels=2).cuda()
        
        input_ids = torch.randint(0, 30522, (2, 64)).cuda()
        attention_mask = torch.ones(2, 64, dtype=torch.long).cuda()

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        assert outputs.logits.is_cuda


class TestModelSaving:
    """Tests for model save/load functionality."""

    def test_save_model(self, tmp_path):
        """Test saving model."""
        from model import load_bert_model, save_model

        model = load_bert_model('distilbert-base-uncased', num_labels=2)
        save_path = tmp_path / "model"

        save_model(model, save_path)

        assert (save_path / "model.safetensors").exists() or (save_path / "pytorch_model.bin").exists()

    def test_load_saved_model(self, tmp_path):
        """Test loading saved model."""
        from model import load_bert_model, save_model, load_saved_model

        model = load_bert_model('distilbert-base-uncased', num_labels=2)
        save_path = tmp_path / "model"
        save_model(model, save_path)

        loaded = load_saved_model(save_path)

        assert loaded is not None


class TestAvailableModels:
    """Tests for listing available models."""

    def test_get_available_models(self):
        """Test getting list of available models."""
        from model import get_available_models

        models = get_available_models()

        assert 'bert-base-uncased' in models
        assert 'distilbert-base-uncased' in models

    def test_model_info(self):
        """Test getting model info."""
        from model import get_model_info

        info = get_model_info('distilbert-base-uncased')

        assert 'num_parameters' in info
        assert info['num_parameters'] > 0
