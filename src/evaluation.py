"""
Evaluation Module - Sentiment Analysis
Handles model evaluation and metrics computation.
"""

import torch
import torch.nn as nn
import numpy as np
import time
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report as sklearn_classification_report,
    roc_auc_score,
    roc_curve
)
from typing import Dict, Any, List, Tuple, Optional
from pathlib import Path
import matplotlib.pyplot as plt

# Target metrics
TARGET_ACCURACY = 0.92
TARGET_F1 = 0.91
TARGET_INFERENCE_MS = 15


def predict_sentiment(
    model: nn.Module,
    tokenizer,
    text: str,
    max_length: int = 512,
    device: Optional[torch.device] = None
) -> int:
    """
    Predict sentiment for single text.

    Args:
        model: Trained model
        tokenizer: Tokenizer
        text: Input text
        max_length: Max sequence length
        device: Device to use

    Returns:
        Predicted class (0 or 1)
    """
    device = device or next(model.parameters()).device
    model.eval()

    encoding = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        padding='max_length',
        return_tensors='pt'
    )

    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        prediction = torch.argmax(outputs.logits, dim=-1).item()

    return prediction


def predict_batch(
    model: nn.Module,
    tokenizer,
    texts: List[str],
    max_length: int = 512,
    batch_size: int = 32,
    device: Optional[torch.device] = None
) -> List[int]:
    """
    Predict sentiment for batch of texts.

    Args:
        model: Trained model
        tokenizer: Tokenizer
        texts: List of texts
        max_length: Max sequence length
        batch_size: Batch size
        device: Device to use

    Returns:
        List of predictions
    """
    device = device or next(model.parameters()).device
    model.eval()

    all_predictions = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]

        encoding = tokenizer(
            batch_texts,
            truncation=True,
            max_length=max_length,
            padding='max_length',
            return_tensors='pt'
        )

        input_ids = encoding['input_ids'].to(device)
        attention_mask = encoding['attention_mask'].to(device)

        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            predictions = torch.argmax(outputs.logits, dim=-1).tolist()
            all_predictions.extend(predictions)

    return all_predictions


def predict_with_proba(
    model: nn.Module,
    tokenizer,
    text: str,
    max_length: int = 512,
    device: Optional[torch.device] = None
) -> Tuple[int, List[float]]:
    """
    Predict with probability scores.

    Args:
        model: Trained model
        tokenizer: Tokenizer
        text: Input text
        max_length: Max sequence length
        device: Device to use

    Returns:
        Tuple of (prediction, probabilities)
    """
    device = device or next(model.parameters()).device
    model.eval()

    encoding = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        padding='max_length',
        return_tensors='pt'
    )

    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.softmax(outputs.logits, dim=-1).squeeze().tolist()
        prediction = torch.argmax(outputs.logits, dim=-1).item()

    return prediction, probs


def compute_accuracy(predictions: List[int], labels: List[int]) -> float:
    """Compute accuracy score."""
    return accuracy_score(labels, predictions)


def compute_f1(
    predictions: List[int],
    labels: List[int],
    average: str = 'binary'
) -> float:
    """Compute F1 score."""
    return f1_score(labels, predictions, average=average)


def compute_precision(
    predictions: List[int],
    labels: List[int],
    average: str = 'binary'
) -> float:
    """Compute precision score."""
    return precision_score(labels, predictions, average=average)


def compute_recall(
    predictions: List[int],
    labels: List[int],
    average: str = 'binary'
) -> float:
    """Compute recall score."""
    return recall_score(labels, predictions, average=average)


def compute_confusion_matrix(
    predictions: List[int],
    labels: List[int]
) -> np.ndarray:
    """Compute confusion matrix."""
    return confusion_matrix(labels, predictions)


def compute_roc_auc(
    probabilities: List[float],
    labels: List[int]
) -> float:
    """Compute ROC-AUC score."""
    return roc_auc_score(labels, probabilities)


def get_classification_report(
    predictions: List[int],
    labels: List[int],
    per_class: bool = False
) -> Dict[str, Any]:
    """
    Get full classification report.

    Args:
        predictions: Predicted labels
        labels: True labels
        per_class: Include per-class metrics

    Returns:
        Dictionary with metrics
    """
    report = {
        'accuracy': compute_accuracy(predictions, labels),
        'precision': compute_precision(predictions, labels, average='macro'),
        'recall': compute_recall(predictions, labels, average='macro'),
        'f1': compute_f1(predictions, labels, average='macro')
    }

    if per_class:
        for cls in [0, 1]:
            cls_mask = [l == cls for l in labels]
            cls_preds = [p for p, m in zip(predictions, cls_mask) if m]
            cls_labels = [l for l, m in zip(labels, cls_mask) if m]

            if cls_labels:
                report[f'class_{cls}'] = {
                    'precision': precision_score(labels, predictions, pos_label=cls, average='binary') if cls == 1 else precision_score(labels, predictions, pos_label=0, average='binary'),
                    'recall': recall_score(labels, predictions, pos_label=cls, average='binary') if cls == 1 else recall_score(labels, predictions, pos_label=0, average='binary'),
                }

    return report


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: Optional[torch.device] = None
) -> Dict[str, float]:
    """
    Evaluate model on dataset.

    Args:
        model: Model to evaluate
        dataloader: Data loader
        device: Device to use

    Returns:
        Dictionary with evaluation metrics
    """
    device = device or next(model.parameters()).device
    model.eval()

    all_predictions = []
    all_labels = []
    total_loss = 0.0

    with torch.no_grad():
        for batch in dataloader:
            if isinstance(batch, (list, tuple)):
                input_ids, attention_mask, labels = batch
            else:
                input_ids = batch['input_ids']
                attention_mask = batch['attention_mask']
                labels = batch['labels']

            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            total_loss += outputs.loss.item()
            predictions = torch.argmax(outputs.logits, dim=-1)

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    return {
        'accuracy': compute_accuracy(all_predictions, all_labels),
        'f1': compute_f1(all_predictions, all_labels),
        'precision': compute_precision(all_predictions, all_labels),
        'recall': compute_recall(all_predictions, all_labels),
        'loss': total_loss / len(dataloader)
    }


def measure_inference_time(
    model: nn.Module,
    tokenizer,
    text: str,
    num_runs: int = 100,
    warmup_runs: int = 10,
    device: Optional[torch.device] = None
) -> float:
    """
    Measure average inference time.

    Args:
        model: Model to benchmark
        tokenizer: Tokenizer
        text: Sample text
        num_runs: Number of runs
        warmup_runs: Warmup runs (not counted)
        device: Device to use

    Returns:
        Average inference time in milliseconds
    """
    device = device or next(model.parameters()).device
    model.eval()

    encoding = tokenizer(
        text,
        truncation=True,
        max_length=512,
        padding='max_length',
        return_tensors='pt'
    )

    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(input_ids=input_ids, attention_mask=attention_mask)

    # Sync if CUDA
    if device.type == 'cuda':
        torch.cuda.synchronize()

    # Measure
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            start = time.perf_counter()
            _ = model(input_ids=input_ids, attention_mask=attention_mask)

            if device.type == 'cuda':
                torch.cuda.synchronize()

            end = time.perf_counter()
            times.append((end - start) * 1000)  # Convert to ms

    return np.mean(times)


def plot_confusion_matrix(
    predictions: List[int],
    labels: List[int],
    save_path: Optional[Path] = None,
    class_names: List[str] = ['Negative', 'Positive']
) -> None:
    """
    Plot confusion matrix.

    Args:
        predictions: Predicted labels
        labels: True labels
        save_path: Path to save plot
        class_names: Names for classes
    """
    cm = compute_confusion_matrix(predictions, labels)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel='True label',
        xlabel='Predicted label',
        title='Confusion Matrix'
    )

    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    fig.tight_layout()

    if save_path:
        plt.savefig(save_path)
    plt.close()


def plot_roc_curve(
    probabilities: List[float],
    labels: List[int],
    save_path: Optional[Path] = None
) -> None:
    """
    Plot ROC curve.

    Args:
        probabilities: Probabilities for positive class
        labels: True labels
        save_path: Path to save plot
    """
    fpr, tpr, _ = roc_curve(labels, probabilities)
    auc = roc_auc_score(labels, probabilities)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, label=f'ROC curve (AUC = {auc:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', label='Random')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve')
    ax.legend(loc='lower right')
    ax.grid(True)

    if save_path:
        plt.savefig(save_path)
    plt.close()
