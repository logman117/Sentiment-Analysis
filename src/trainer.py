"""
Trainer Module - Sentiment Analysis
Handles model training with various optimizations.
"""

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from transformers import Trainer, TrainingArguments, get_linear_schedule_with_warmup
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path
from tqdm import tqdm


class TrainingMetrics:
    """Track training metrics."""

    def __init__(self):
        self.metrics = {}
        self.counts = {}

    def update(self, **kwargs):
        """Update metrics with new values."""
        for name, value in kwargs.items():
            if name not in self.metrics:
                self.metrics[name] = 0.0
                self.counts[name] = 0
            self.metrics[name] += value
            self.counts[name] += 1

    def get_average(self, name: str) -> float:
        """Get average value for a metric."""
        if name not in self.metrics or self.counts[name] == 0:
            return 0.0
        return self.metrics[name] / self.counts[name]

    def reset(self):
        """Reset all metrics."""
        self.metrics = {}
        self.counts = {}


class EarlyStopping:
    """Early stopping handler."""

    def __init__(self, patience: int = 3, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.should_stop = False

    def __call__(self, val_loss: float):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0


class SentimentTrainer:
    """Custom trainer for sentiment analysis."""

    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = 2e-5,
        weight_decay: float = 0.01,
        num_epochs: int = 3,
        use_fp16: bool = False,
        gradient_accumulation_steps: int = 1,
        early_stopping_patience: Optional[int] = None,
        device: Optional[torch.device] = None
    ):
        self.model = model
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.num_epochs = num_epochs
        self.use_fp16 = use_fp16
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.early_stopping_patience = early_stopping_patience

        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

        # Initialize optimizer
        self.optimizer = AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        self.scheduler = None
        self.scaler = GradScaler() if use_fp16 else None

    def set_scheduler(self, num_training_steps: int, num_warmup_steps: int = 0):
        """Set learning rate scheduler."""
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps
        )


def create_trainer(
    model: nn.Module,
    learning_rate: float = 2e-5,
    batch_size: int = 16,
    num_epochs: int = 3,
    use_fp16: bool = False,
    gradient_accumulation_steps: int = 1,
    early_stopping_patience: Optional[int] = None
) -> SentimentTrainer:
    """
    Create trainer instance.

    Args:
        model: Model to train
        learning_rate: Learning rate
        batch_size: Batch size (for reference)
        num_epochs: Number of epochs
        use_fp16: Use mixed precision
        gradient_accumulation_steps: Gradient accumulation steps
        early_stopping_patience: Early stopping patience

    Returns:
        Trainer instance
    """
    return SentimentTrainer(
        model=model,
        learning_rate=learning_rate,
        num_epochs=num_epochs,
        use_fp16=use_fp16,
        gradient_accumulation_steps=gradient_accumulation_steps,
        early_stopping_patience=early_stopping_patience
    )


def train_epoch(
    trainer: SentimentTrainer,
    dataloader: DataLoader,
    epoch: int = 0
) -> float:
    """
    Train for one epoch.

    Args:
        trainer: Trainer instance
        dataloader: Training data loader
        epoch: Current epoch number

    Returns:
        Average loss for epoch
    """
    trainer.model.train()
    total_loss = 0.0
    num_batches = 0

    progress = tqdm(dataloader, desc=f'Epoch {epoch + 1}')

    for batch_idx, batch in enumerate(progress):
        # Handle different batch formats
        if isinstance(batch, (list, tuple)):
            input_ids, attention_mask, labels = batch
            input_ids = input_ids.to(trainer.device)
            attention_mask = attention_mask.to(trainer.device)
            labels = labels.to(trainer.device)
        else:
            input_ids = batch['input_ids'].to(trainer.device)
            attention_mask = batch['attention_mask'].to(trainer.device)
            labels = batch['labels'].to(trainer.device)

        if trainer.use_fp16:
            with autocast():
                outputs = trainer.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                loss = outputs.loss / trainer.gradient_accumulation_steps
            trainer.scaler.scale(loss).backward()
        else:
            outputs = trainer.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            loss = outputs.loss / trainer.gradient_accumulation_steps
            loss.backward()

        if (batch_idx + 1) % trainer.gradient_accumulation_steps == 0:
            if trainer.use_fp16:
                trainer.scaler.step(trainer.optimizer)
                trainer.scaler.update()
            else:
                trainer.optimizer.step()

            if trainer.scheduler is not None:
                trainer.scheduler.step()

            trainer.optimizer.zero_grad()

        total_loss += outputs.loss.item()
        num_batches += 1
        progress.set_postfix({'loss': total_loss / num_batches})

    return total_loss / num_batches


def validate(
    trainer: SentimentTrainer,
    dataloader: DataLoader
) -> Tuple[float, float]:
    """
    Validate model.

    Args:
        trainer: Trainer instance
        dataloader: Validation data loader

    Returns:
        Tuple of (val_loss, val_accuracy)
    """
    trainer.model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in dataloader:
            if isinstance(batch, (list, tuple)):
                input_ids, attention_mask, labels = batch
                input_ids = input_ids.to(trainer.device)
                attention_mask = attention_mask.to(trainer.device)
                labels = labels.to(trainer.device)
            else:
                input_ids = batch['input_ids'].to(trainer.device)
                attention_mask = batch['attention_mask'].to(trainer.device)
                labels = batch['labels'].to(trainer.device)

            outputs = trainer.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            total_loss += outputs.loss.item()
            predictions = torch.argmax(outputs.logits, dim=-1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total

    return avg_loss, accuracy


def train(
    trainer: SentimentTrainer,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None
) -> Dict[str, List[float]]:
    """
    Full training loop.

    Args:
        trainer: Trainer instance
        train_loader: Training data loader
        val_loader: Optional validation data loader

    Returns:
        Training history
    """
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_acc': []
    }

    # Setup scheduler
    num_training_steps = len(train_loader) * trainer.num_epochs
    trainer.set_scheduler(num_training_steps, num_warmup_steps=num_training_steps // 10)

    # Early stopping
    early_stopping = None
    if trainer.early_stopping_patience:
        early_stopping = EarlyStopping(patience=trainer.early_stopping_patience)

    for epoch in range(trainer.num_epochs):
        # Train
        train_loss = train_epoch(trainer, train_loader, epoch)
        history['train_loss'].append(train_loss)

        # Validate
        if val_loader is not None:
            val_loss, val_acc = validate(trainer, val_loader)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            print(f'Epoch {epoch + 1}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, val_acc={val_acc:.4f}')

            if early_stopping:
                early_stopping(val_loss)
                if early_stopping.should_stop:
                    print('Early stopping triggered')
                    break
        else:
            print(f'Epoch {epoch + 1}: train_loss={train_loss:.4f}')

    return history


def save_checkpoint(
    trainer: SentimentTrainer,
    path: Path,
    epoch: int
) -> None:
    """
    Save training checkpoint.

    Args:
        trainer: Trainer instance
        path: Save path
        epoch: Current epoch
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': trainer.model.state_dict(),
        'optimizer_state_dict': trainer.optimizer.state_dict(),
    }
    if trainer.scheduler:
        checkpoint['scheduler_state_dict'] = trainer.scheduler.state_dict()

    torch.save(checkpoint, path)


def load_checkpoint(
    trainer: SentimentTrainer,
    path: Path
) -> int:
    """
    Load training checkpoint.

    Args:
        trainer: Trainer instance
        path: Checkpoint path

    Returns:
        Epoch number from checkpoint
    """
    checkpoint = torch.load(path, map_location=trainer.device)
    trainer.model.load_state_dict(checkpoint['model_state_dict'])
    trainer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    if 'scheduler_state_dict' in checkpoint and trainer.scheduler:
        trainer.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    return checkpoint['epoch']


def create_hf_trainer(
    model: nn.Module,
    train_dataset,
    eval_dataset=None,
    learning_rate: float = 2e-5,
    batch_size: int = 16,
    num_epochs: int = 3,
    output_dir: str = './results',
    **kwargs
) -> Trainer:
    """
    Create HuggingFace Trainer.

    Args:
        model: Model to train
        train_dataset: Training dataset
        eval_dataset: Evaluation dataset
        learning_rate: Learning rate
        batch_size: Batch size
        num_epochs: Number of epochs
        output_dir: Output directory

    Returns:
        HuggingFace Trainer instance
    """
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=0.01,
        eval_strategy='epoch' if eval_dataset else 'no',
        save_strategy='epoch',
        load_best_model_at_end=True if eval_dataset else False,
        logging_dir=f'{output_dir}/logs',
        logging_steps=100,
        fp16=torch.cuda.is_available(),
        **kwargs
    )

    return Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset
    )
