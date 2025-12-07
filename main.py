"""
Main Training Script - Sentiment Analysis with BERT
Uses Bayesian Optimization (Optuna) for hyperparameter tuning.

Targets:
- Accuracy: >92%
- F1 Score: >0.91
- Training Time: <45 minutes
- Inference: <15ms per text
"""

import os
import sys
import json
import time
import torch
import optuna
from pathlib import Path
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from data_loader import load_imdb_dataset, sample_dataset, create_val_split, preprocess_dataset
from tokenizer import create_tokenizer, TokenizedDataset
from model import load_bert_model, save_model, get_available_models
from trainer import create_trainer, train, create_hf_trainer
from evaluation import (
    evaluate_model, measure_inference_time, get_classification_report,
    plot_confusion_matrix, plot_roc_curve, predict_batch,
    TARGET_ACCURACY, TARGET_F1, TARGET_INFERENCE_MS
)
from torch.utils.data import DataLoader


def create_dataloaders(
    tokenizer,
    train_texts,
    train_labels,
    val_texts,
    val_labels,
    batch_size: int,
    max_length: int = 256
):
    """Create train and validation dataloaders."""
    train_dataset = TokenizedDataset(train_texts, train_labels, tokenizer, max_length)
    val_dataset = TokenizedDataset(val_texts, val_labels, tokenizer, max_length)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    return train_loader, val_loader


def objective(trial, train_texts, train_labels, val_texts, val_labels, quick_mode=False):
    """Optuna objective function for hyperparameter optimization."""

    # Hyperparameters to tune
    model_name = trial.suggest_categorical('model_name', [
        'distilbert-base-uncased',
        'bert-base-uncased',
        # 'roberta-base'  # Uncomment for full sweep
    ])

    learning_rate = trial.suggest_float('learning_rate', 1e-5, 5e-5, log=True)
    batch_size = trial.suggest_categorical('batch_size', [16, 32])
    num_epochs = trial.suggest_int('num_epochs', 2, 4) if not quick_mode else 1
    max_length = trial.suggest_categorical('max_length', [128, 256])
    dropout = trial.suggest_float('dropout', 0.1, 0.3)
    weight_decay = trial.suggest_float('weight_decay', 0.001, 0.1, log=True)

    print(f"\n--- Trial {trial.number} ---")
    print(f"Model: {model_name}")
    print(f"LR: {learning_rate:.2e}, Batch: {batch_size}, Epochs: {num_epochs}")
    print(f"Max Length: {max_length}, Dropout: {dropout:.2f}")

    # Create tokenizer and model
    tokenizer = create_tokenizer(model_name)
    model = load_bert_model(model_name, num_labels=2, dropout=dropout)

    # Create dataloaders
    train_loader, val_loader = create_dataloaders(
        tokenizer, train_texts, train_labels, val_texts, val_labels,
        batch_size=batch_size, max_length=max_length
    )

    # Create trainer
    trainer = create_trainer(
        model=model,
        learning_rate=learning_rate,
        batch_size=batch_size,
        num_epochs=num_epochs,
        use_fp16=torch.cuda.is_available(),
        gradient_accumulation_steps=2 if batch_size == 16 else 1
    )
    trainer.weight_decay = weight_decay

    # Train
    history = train(trainer, train_loader, val_loader=val_loader)

    # Evaluate
    results = evaluate_model(model, val_loader, device=trainer.device)

    print(f"Val Accuracy: {results['accuracy']:.4f}, F1: {results['f1']:.4f}")

    # Report intermediate values for pruning
    trial.report(results['f1'], num_epochs - 1)
    if trial.should_prune():
        raise optuna.TrialPruned()

    return results['f1']


def main():
    """Main training pipeline with Bayesian optimization."""

    print("=" * 60)
    print("SENTIMENT ANALYSIS - BERT Fine-tuning")
    print("=" * 60)
    print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print()

    # Configuration
    n_trials = int(os.environ.get('OPTUNA_TRIALS', 10))
    quick_mode = os.environ.get('QUICK_MODE', '0') == '1'
    sample_size = int(os.environ.get('SAMPLE_SIZE', 5000))  # Use subset for faster training

    print(f"Optuna Trials: {n_trials}")
    print(f"Quick Mode: {quick_mode}")
    print(f"Sample Size: {sample_size}")
    print()

    # Create output directories
    results_dir = Path("results")
    models_dir = Path("models")
    results_dir.mkdir(exist_ok=True)
    models_dir.mkdir(exist_ok=True)

    # Load data
    print("Loading IMDB dataset...")
    train_data, test_data = load_imdb_dataset()
    print(f"Full train size: {len(train_data)}, Test size: {len(test_data)}")

    # Sample for faster training (adjust based on available time)
    if sample_size < len(train_data):
        print(f"Sampling {sample_size} examples for training...")
        train_data = sample_dataset(train_data, n_samples=sample_size, stratified=True)

    # Preprocess
    print("Preprocessing data...")
    train_data = preprocess_dataset(train_data)
    test_data = preprocess_dataset(test_data)

    # Create validation split
    train_split, val_split = create_val_split(train_data, val_ratio=0.1)

    # Convert to lists for TokenizedDataset
    train_texts = list(train_split['text'])
    train_labels = list(train_split['label'])
    val_texts = list(val_split['text'])
    val_labels = list(val_split['label'])

    print(f"Train: {len(train_texts)}, Val: {len(val_texts)}, Test: {len(test_data)}")
    print()

    # Bayesian Optimization with Optuna
    print("Starting Bayesian Optimization...")
    start_time = time.time()

    study = optuna.create_study(
        direction='maximize',
        pruner=optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=1)
    )

    study.optimize(
        lambda trial: objective(trial, train_texts, train_labels, val_texts, val_labels, quick_mode),
        n_trials=n_trials,
        timeout=45 * 60,  # 45 minute limit
        show_progress_bar=True
    )

    optimization_time = time.time() - start_time
    print(f"\nOptimization completed in {optimization_time / 60:.1f} minutes")

    # Best parameters
    print("\n" + "=" * 60)
    print("BEST HYPERPARAMETERS")
    print("=" * 60)
    best_params = study.best_params
    for param, value in best_params.items():
        print(f"  {param}: {value}")
    print(f"  Best F1: {study.best_value:.4f}")

    # Train final model with best parameters
    print("\n" + "=" * 60)
    print("TRAINING FINAL MODEL")
    print("=" * 60)

    # Use more epochs for final training
    final_epochs = best_params.get('num_epochs', 3) + 1 if not quick_mode else best_params.get('num_epochs', 1)

    tokenizer = create_tokenizer(best_params['model_name'])
    model = load_bert_model(
        best_params['model_name'],
        num_labels=2,
        dropout=best_params['dropout']
    )

    train_loader, val_loader = create_dataloaders(
        tokenizer, train_texts, train_labels, val_texts, val_labels,
        batch_size=best_params['batch_size'],
        max_length=best_params['max_length']
    )

    trainer = create_trainer(
        model=model,
        learning_rate=best_params['learning_rate'],
        batch_size=best_params['batch_size'],
        num_epochs=final_epochs,
        use_fp16=torch.cuda.is_available(),
        early_stopping_patience=2
    )

    final_history = train(trainer, train_loader, val_loader=val_loader)

    # Evaluate on test set
    print("\n" + "=" * 60)
    print("TEST SET EVALUATION")
    print("=" * 60)

    # Convert to lists for TokenizedDataset
    test_texts = list(test_data['text'][:2000])  # Subset for faster evaluation
    test_labels = list(test_data['label'][:2000])

    test_dataset = TokenizedDataset(
        test_texts, test_labels, tokenizer, best_params['max_length']
    )
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    test_results = evaluate_model(model, test_loader, device=trainer.device)

    print(f"\nTest Accuracy: {test_results['accuracy']:.4f}")
    print(f"Test F1: {test_results['f1']:.4f}")
    print(f"Test Precision: {test_results['precision']:.4f}")
    print(f"Test Recall: {test_results['recall']:.4f}")

    # Measure inference time
    print("\nMeasuring inference time...")
    sample_text = "This movie was absolutely fantastic! I loved every minute of it."
    inference_time = measure_inference_time(model, tokenizer, sample_text, num_runs=100)
    print(f"Average inference time: {inference_time:.2f} ms")

    # Check targets
    print("\n" + "=" * 60)
    print("TARGET VERIFICATION")
    print("=" * 60)

    targets_met = {
        'Accuracy > 92%': test_results['accuracy'] >= TARGET_ACCURACY,
        'F1 > 0.91': test_results['f1'] >= TARGET_F1,
        'Inference < 15ms': inference_time < TARGET_INFERENCE_MS,
        'Training < 45min': optimization_time < 45 * 60
    }

    for target, met in targets_met.items():
        status = "PASS" if met else "FAIL"
        print(f"  [{status}] {target}")

    all_targets_met = all(targets_met.values())
    print(f"\nAll targets met: {all_targets_met}")

    # Save model and results
    print("\nSaving model and results...")
    save_model(model, models_dir / "best_model")

    # Generate predictions for plots
    predictions = predict_batch(model, tokenizer, test_texts[:500])
    true_labels = test_labels[:500]

    plot_confusion_matrix(predictions, true_labels, save_path=results_dir / "confusion_matrix.png")

    # Save results
    final_results = {
        'best_params': best_params,
        'best_f1': study.best_value,
        'test_accuracy': test_results['accuracy'],
        'test_f1': test_results['f1'],
        'test_precision': test_results['precision'],
        'test_recall': test_results['recall'],
        'inference_time_ms': inference_time,
        'training_time_min': optimization_time / 60,
        'targets_met': targets_met,
        'all_targets_met': all_targets_met,
        'timestamp': datetime.now().isoformat()
    }

    with open(results_dir / "results.json", 'w') as f:
        json.dump(final_results, f, indent=2)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Model saved to: {models_dir / 'best_model'}")
    print(f"Results saved to: {results_dir / 'results.json'}")

    return all_targets_met


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
