"""
TDD Tests for Trainer - Sentiment Analysis
Tests written FIRST before implementation (RED phase)
"""

import pytest
import torch
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestTrainerCreation:
    """Tests for trainer initialization."""

    def test_create_trainer(self):
        """Test creating trainer with model and config."""
        from trainer import create_trainer
        from model import load_bert_model

        model = load_bert_model('distilbert-base-uncased', num_labels=2)

        trainer = create_trainer(
            model=model,
            learning_rate=2e-5,
            batch_size=16,
            num_epochs=3
        )

        assert trainer is not None

    def test_trainer_has_optimizer(self):
        """Test trainer has optimizer configured."""
        from trainer import create_trainer
        from model import load_bert_model

        model = load_bert_model('distilbert-base-uncased', num_labels=2)
        trainer = create_trainer(model=model, learning_rate=2e-5)

        assert hasattr(trainer, 'optimizer')
        assert trainer.optimizer is not None

    def test_trainer_has_scheduler(self):
        """Test trainer has learning rate scheduler."""
        from trainer import create_trainer
        from model import load_bert_model

        model = load_bert_model('distilbert-base-uncased', num_labels=2)
        trainer = create_trainer(model=model, learning_rate=2e-5)

        assert hasattr(trainer, 'scheduler')


class TestTrainingLoop:
    """Tests for training loop."""

    def test_train_one_epoch(self):
        """Test training for one epoch."""
        from trainer import create_trainer, train_epoch
        from model import load_bert_model
        from torch.utils.data import DataLoader, TensorDataset

        model = load_bert_model('distilbert-base-uncased', num_labels=2)

        # Create dummy data
        input_ids = torch.randint(0, 30522, (8, 64))
        attention_mask = torch.ones(8, 64, dtype=torch.long)
        labels = torch.randint(0, 2, (8,))

        dataset = TensorDataset(input_ids, attention_mask, labels)
        dataloader = DataLoader(dataset, batch_size=4)

        trainer = create_trainer(model=model, learning_rate=2e-5)

        loss = train_epoch(trainer, dataloader)

        assert isinstance(loss, float)
        assert loss > 0

    def test_train_multiple_epochs(self):
        """Test training for multiple epochs."""
        from trainer import create_trainer, train
        from model import load_bert_model
        from torch.utils.data import DataLoader, TensorDataset

        model = load_bert_model('distilbert-base-uncased', num_labels=2)

        input_ids = torch.randint(0, 30522, (8, 64))
        attention_mask = torch.ones(8, 64, dtype=torch.long)
        labels = torch.randint(0, 2, (8,))

        dataset = TensorDataset(input_ids, attention_mask, labels)
        dataloader = DataLoader(dataset, batch_size=4)

        trainer = create_trainer(model=model, learning_rate=2e-5, num_epochs=2)

        history = train(trainer, dataloader)

        assert 'train_loss' in history
        assert len(history['train_loss']) == 2


class TestValidation:
    """Tests for validation during training."""

    def test_validate(self):
        """Test validation step."""
        from trainer import create_trainer, validate
        from model import load_bert_model
        from torch.utils.data import DataLoader, TensorDataset

        model = load_bert_model('distilbert-base-uncased', num_labels=2)

        input_ids = torch.randint(0, 30522, (8, 64))
        attention_mask = torch.ones(8, 64, dtype=torch.long)
        labels = torch.randint(0, 2, (8,))

        dataset = TensorDataset(input_ids, attention_mask, labels)
        dataloader = DataLoader(dataset, batch_size=4)

        trainer = create_trainer(model=model, learning_rate=2e-5)

        val_loss, val_acc = validate(trainer, dataloader)

        assert isinstance(val_loss, float)
        assert isinstance(val_acc, float)
        assert 0 <= val_acc <= 1

    def test_train_with_validation(self):
        """Test training with validation set."""
        from trainer import create_trainer, train
        from model import load_bert_model
        from torch.utils.data import DataLoader, TensorDataset

        model = load_bert_model('distilbert-base-uncased', num_labels=2)

        input_ids = torch.randint(0, 30522, (8, 64))
        attention_mask = torch.ones(8, 64, dtype=torch.long)
        labels = torch.randint(0, 2, (8,))

        dataset = TensorDataset(input_ids, attention_mask, labels)
        train_loader = DataLoader(dataset, batch_size=4)
        val_loader = DataLoader(dataset, batch_size=4)

        trainer = create_trainer(model=model, learning_rate=2e-5, num_epochs=2)

        history = train(trainer, train_loader, val_loader=val_loader)

        assert 'val_loss' in history
        assert 'val_acc' in history


class TestMixedPrecision:
    """Tests for mixed precision training."""

    def test_mixed_precision_training(self):
        """Test training with mixed precision (FP16)."""
        from trainer import create_trainer
        from model import load_bert_model

        model = load_bert_model('distilbert-base-uncased', num_labels=2)

        trainer = create_trainer(
            model=model,
            learning_rate=2e-5,
            use_fp16=True
        )

        assert trainer.use_fp16 == True

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_fp16_on_gpu(self):
        """Test FP16 training on GPU."""
        from trainer import create_trainer, train_epoch
        from model import load_bert_model
        from torch.utils.data import DataLoader, TensorDataset

        model = load_bert_model('distilbert-base-uncased', num_labels=2).cuda()

        input_ids = torch.randint(0, 30522, (8, 64)).cuda()
        attention_mask = torch.ones(8, 64, dtype=torch.long).cuda()
        labels = torch.randint(0, 2, (8,)).cuda()

        dataset = TensorDataset(input_ids, attention_mask, labels)
        dataloader = DataLoader(dataset, batch_size=4)

        trainer = create_trainer(model=model, learning_rate=2e-5, use_fp16=True)

        loss = train_epoch(trainer, dataloader)

        assert loss > 0


class TestEarlyStopping:
    """Tests for early stopping."""

    def test_early_stopping_config(self):
        """Test early stopping configuration."""
        from trainer import create_trainer
        from model import load_bert_model

        model = load_bert_model('distilbert-base-uncased', num_labels=2)

        trainer = create_trainer(
            model=model,
            learning_rate=2e-5,
            early_stopping_patience=3
        )

        assert trainer.early_stopping_patience == 3

    def test_early_stopping_triggers(self):
        """Test early stopping triggers after no improvement."""
        from trainer import EarlyStopping

        early_stopping = EarlyStopping(patience=2)

        # First validation loss
        early_stopping(0.5)
        assert not early_stopping.should_stop

        # No improvement
        early_stopping(0.6)
        assert not early_stopping.should_stop

        # Still no improvement - should trigger
        early_stopping(0.7)
        assert early_stopping.should_stop


class TestGradientAccumulation:
    """Tests for gradient accumulation."""

    def test_gradient_accumulation_config(self):
        """Test gradient accumulation configuration."""
        from trainer import create_trainer
        from model import load_bert_model

        model = load_bert_model('distilbert-base-uncased', num_labels=2)

        trainer = create_trainer(
            model=model,
            learning_rate=2e-5,
            gradient_accumulation_steps=4
        )

        assert trainer.gradient_accumulation_steps == 4


class TestCheckpointing:
    """Tests for model checkpointing."""

    def test_save_checkpoint(self, tmp_path):
        """Test saving training checkpoint."""
        from trainer import create_trainer, save_checkpoint
        from model import load_bert_model

        model = load_bert_model('distilbert-base-uncased', num_labels=2)
        trainer = create_trainer(model=model, learning_rate=2e-5)

        checkpoint_path = tmp_path / "checkpoint.pt"
        save_checkpoint(trainer, checkpoint_path, epoch=1)

        assert checkpoint_path.exists()

    def test_load_checkpoint(self, tmp_path):
        """Test loading training checkpoint."""
        from trainer import create_trainer, save_checkpoint, load_checkpoint
        from model import load_bert_model

        model = load_bert_model('distilbert-base-uncased', num_labels=2)
        trainer = create_trainer(model=model, learning_rate=2e-5)

        checkpoint_path = tmp_path / "checkpoint.pt"
        save_checkpoint(trainer, checkpoint_path, epoch=5)

        loaded_epoch = load_checkpoint(trainer, checkpoint_path)

        assert loaded_epoch == 5


class TestTrainingMetrics:
    """Tests for training metrics tracking."""

    def test_track_loss(self):
        """Test loss tracking during training."""
        from trainer import TrainingMetrics

        metrics = TrainingMetrics()

        metrics.update(loss=0.5)
        metrics.update(loss=0.4)
        metrics.update(loss=0.3)

        assert metrics.get_average('loss') == pytest.approx(0.4, rel=0.01)

    def test_track_accuracy(self):
        """Test accuracy tracking during training."""
        from trainer import TrainingMetrics

        metrics = TrainingMetrics()

        metrics.update(accuracy=0.8)
        metrics.update(accuracy=0.9)

        assert metrics.get_average('accuracy') == pytest.approx(0.85, rel=0.01)

    def test_reset_metrics(self):
        """Test resetting metrics between epochs."""
        from trainer import TrainingMetrics

        metrics = TrainingMetrics()

        metrics.update(loss=0.5)
        metrics.reset()
        metrics.update(loss=0.2)

        assert metrics.get_average('loss') == pytest.approx(0.2, rel=0.01)


class TestHuggingFaceTrainer:
    """Tests for HuggingFace Trainer integration."""

    def test_create_hf_trainer(self):
        """Test creating HuggingFace Trainer."""
        from trainer import create_hf_trainer
        from model import load_bert_model
        from tokenizer import create_tokenizer, TokenizedDataset

        model = load_bert_model('distilbert-base-uncased', num_labels=2)
        tokenizer = create_tokenizer('distilbert-base-uncased')

        texts = ["Great!", "Bad!"]
        labels = [1, 0]
        dataset = TokenizedDataset(texts, labels, tokenizer, max_length=64)

        hf_trainer = create_hf_trainer(
            model=model,
            train_dataset=dataset,
            learning_rate=2e-5,
            batch_size=2,
            num_epochs=1
        )

        assert hf_trainer is not None

    def test_hf_trainer_train(self):
        """Test training with HuggingFace Trainer."""
        from trainer import create_hf_trainer
        from model import load_bert_model
        from tokenizer import create_tokenizer, TokenizedDataset

        model = load_bert_model('distilbert-base-uncased', num_labels=2)
        tokenizer = create_tokenizer('distilbert-base-uncased')

        texts = ["Great movie!", "Terrible film!"]
        labels = [1, 0]
        dataset = TokenizedDataset(texts, labels, tokenizer, max_length=64)

        hf_trainer = create_hf_trainer(
            model=model,
            train_dataset=dataset,
            learning_rate=2e-5,
            batch_size=2,
            num_epochs=1
        )

        result = hf_trainer.train()

        assert result is not None
