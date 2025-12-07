"""
TDD Tests for Evaluation - Sentiment Analysis
Tests written FIRST before implementation (RED phase)
"""

import pytest
import torch
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestPrediction:
    """Tests for making predictions."""

    def test_predict_single(self):
        """Test predicting single text."""
        from evaluation import predict_sentiment
        from model import load_bert_model
        from tokenizer import create_tokenizer

        model = load_bert_model('distilbert-base-uncased', num_labels=2)
        tokenizer = create_tokenizer('distilbert-base-uncased')

        text = "This movie was absolutely fantastic!"

        prediction = predict_sentiment(model, tokenizer, text)

        assert prediction in [0, 1]

    def test_predict_batch(self):
        """Test predicting batch of texts."""
        from evaluation import predict_batch
        from model import load_bert_model
        from tokenizer import create_tokenizer

        model = load_bert_model('distilbert-base-uncased', num_labels=2)
        tokenizer = create_tokenizer('distilbert-base-uncased')

        texts = ["Great movie!", "Terrible film.", "It was okay."]

        predictions = predict_batch(model, tokenizer, texts)

        assert len(predictions) == 3
        assert all(p in [0, 1] for p in predictions)

    def test_predict_with_probabilities(self):
        """Test getting prediction probabilities."""
        from evaluation import predict_with_proba
        from model import load_bert_model
        from tokenizer import create_tokenizer

        model = load_bert_model('distilbert-base-uncased', num_labels=2)
        tokenizer = create_tokenizer('distilbert-base-uncased')

        text = "This movie was great!"

        prediction, probabilities = predict_with_proba(model, tokenizer, text)

        assert prediction in [0, 1]
        assert len(probabilities) == 2
        assert abs(sum(probabilities) - 1.0) < 0.01


class TestAccuracyMetric:
    """Tests for accuracy metric."""

    def test_compute_accuracy(self):
        """Test computing accuracy."""
        from evaluation import compute_accuracy

        predictions = [1, 0, 1, 1, 0]
        labels = [1, 0, 0, 1, 0]

        accuracy = compute_accuracy(predictions, labels)

        assert accuracy == pytest.approx(0.8, rel=0.01)

    def test_accuracy_perfect(self):
        """Test perfect accuracy."""
        from evaluation import compute_accuracy

        predictions = [1, 0, 1, 0]
        labels = [1, 0, 1, 0]

        accuracy = compute_accuracy(predictions, labels)

        assert accuracy == 1.0

    def test_accuracy_zero(self):
        """Test zero accuracy."""
        from evaluation import compute_accuracy

        predictions = [1, 1, 1, 1]
        labels = [0, 0, 0, 0]

        accuracy = compute_accuracy(predictions, labels)

        assert accuracy == 0.0


class TestF1Score:
    """Tests for F1 score metric."""

    def test_compute_f1(self):
        """Test computing F1 score."""
        from evaluation import compute_f1

        predictions = [1, 0, 1, 1, 0, 1]
        labels = [1, 0, 0, 1, 0, 1]

        f1 = compute_f1(predictions, labels)

        assert 0 <= f1 <= 1

    def test_f1_with_average(self):
        """Test F1 with different averaging methods."""
        from evaluation import compute_f1

        predictions = [1, 0, 1, 1, 0]
        labels = [1, 0, 0, 1, 0]

        f1_binary = compute_f1(predictions, labels, average='binary')
        f1_macro = compute_f1(predictions, labels, average='macro')

        assert 0 <= f1_binary <= 1
        assert 0 <= f1_macro <= 1


class TestPrecisionRecall:
    """Tests for precision and recall metrics."""

    def test_compute_precision(self):
        """Test computing precision."""
        from evaluation import compute_precision

        predictions = [1, 0, 1, 1, 0]
        labels = [1, 0, 0, 1, 0]

        precision = compute_precision(predictions, labels)

        assert 0 <= precision <= 1

    def test_compute_recall(self):
        """Test computing recall."""
        from evaluation import compute_recall

        predictions = [1, 0, 1, 1, 0]
        labels = [1, 0, 0, 1, 0]

        recall = compute_recall(predictions, labels)

        assert 0 <= recall <= 1


class TestConfusionMatrix:
    """Tests for confusion matrix."""

    def test_compute_confusion_matrix(self):
        """Test computing confusion matrix."""
        from evaluation import compute_confusion_matrix

        predictions = [1, 0, 1, 1, 0]
        labels = [1, 0, 0, 1, 0]

        cm = compute_confusion_matrix(predictions, labels)

        assert cm.shape == (2, 2)
        assert cm.sum() == 5

    def test_confusion_matrix_values(self):
        """Test confusion matrix has correct values."""
        from evaluation import compute_confusion_matrix

        predictions = [1, 1, 0, 0]
        labels = [1, 0, 0, 1]

        cm = compute_confusion_matrix(predictions, labels)

        # TP=1, FP=1, TN=1, FN=1
        assert cm[0, 0] == 1  # TN
        assert cm[0, 1] == 1  # FP
        assert cm[1, 0] == 1  # FN
        assert cm[1, 1] == 1  # TP


class TestClassificationReport:
    """Tests for classification report."""

    def test_get_classification_report(self):
        """Test getting full classification report."""
        from evaluation import get_classification_report

        predictions = [1, 0, 1, 1, 0, 0, 1, 0]
        labels = [1, 0, 0, 1, 0, 1, 1, 0]

        report = get_classification_report(predictions, labels)

        assert 'accuracy' in report
        assert 'precision' in report
        assert 'recall' in report
        assert 'f1' in report

    def test_classification_report_per_class(self):
        """Test classification report has per-class metrics."""
        from evaluation import get_classification_report

        predictions = [1, 0, 1, 1, 0, 0]
        labels = [1, 0, 0, 1, 0, 1]

        report = get_classification_report(predictions, labels, per_class=True)

        assert 'class_0' in report or 0 in report
        assert 'class_1' in report or 1 in report


class TestROCAUC:
    """Tests for ROC-AUC metric."""

    def test_compute_roc_auc(self):
        """Test computing ROC-AUC score."""
        from evaluation import compute_roc_auc

        # Probabilities for positive class
        probabilities = [0.9, 0.1, 0.8, 0.7, 0.2]
        labels = [1, 0, 1, 1, 0]

        roc_auc = compute_roc_auc(probabilities, labels)

        assert 0 <= roc_auc <= 1

    def test_roc_auc_perfect(self):
        """Test perfect ROC-AUC."""
        from evaluation import compute_roc_auc

        probabilities = [0.9, 0.8, 0.1, 0.2]
        labels = [1, 1, 0, 0]

        roc_auc = compute_roc_auc(probabilities, labels)

        assert roc_auc == 1.0


class TestModelEvaluation:
    """Tests for full model evaluation."""

    def test_evaluate_model(self):
        """Test evaluating model on dataset."""
        from evaluation import evaluate_model
        from model import load_bert_model
        from tokenizer import create_tokenizer
        from torch.utils.data import DataLoader, TensorDataset

        model = load_bert_model('distilbert-base-uncased', num_labels=2)
        model.eval()

        input_ids = torch.randint(0, 30522, (8, 64))
        attention_mask = torch.ones(8, 64, dtype=torch.long)
        labels = torch.randint(0, 2, (8,))

        dataset = TensorDataset(input_ids, attention_mask, labels)
        dataloader = DataLoader(dataset, batch_size=4)

        results = evaluate_model(model, dataloader)

        assert 'accuracy' in results
        assert 'f1' in results
        assert 'loss' in results


class TestInferenceSpeed:
    """Tests for inference speed measurement."""

    def test_measure_inference_time(self):
        """Test measuring inference time."""
        from evaluation import measure_inference_time
        from model import load_bert_model
        from tokenizer import create_tokenizer

        model = load_bert_model('distilbert-base-uncased', num_labels=2)
        tokenizer = create_tokenizer('distilbert-base-uncased')

        text = "This is a test sentence for inference timing."

        avg_time_ms = measure_inference_time(model, tokenizer, text, num_runs=10)

        assert avg_time_ms > 0
        assert avg_time_ms < 1000  # Should be less than 1 second

    def test_inference_meets_target(self):
        """Test inference time meets target (<15ms on GPU)."""
        from evaluation import measure_inference_time
        from model import load_bert_model
        from tokenizer import create_tokenizer

        model = load_bert_model('distilbert-base-uncased', num_labels=2)
        tokenizer = create_tokenizer('distilbert-base-uncased')

        if torch.cuda.is_available():
            model = model.cuda()

        text = "Test sentence."

        avg_time_ms = measure_inference_time(model, tokenizer, text, num_runs=50)

        # Target: <15ms per text
        if torch.cuda.is_available():
            assert avg_time_ms < 15, f"Inference too slow: {avg_time_ms}ms"


class TestEvaluationVisualization:
    """Tests for evaluation visualization."""

    def test_plot_confusion_matrix(self, tmp_path):
        """Test plotting confusion matrix."""
        from evaluation import plot_confusion_matrix

        predictions = [1, 0, 1, 1, 0, 0]
        labels = [1, 0, 0, 1, 0, 1]

        save_path = tmp_path / "confusion_matrix.png"

        plot_confusion_matrix(predictions, labels, save_path=save_path)

        assert save_path.exists()

    def test_plot_roc_curve(self, tmp_path):
        """Test plotting ROC curve."""
        from evaluation import plot_roc_curve

        probabilities = [0.9, 0.1, 0.8, 0.7, 0.2, 0.3]
        labels = [1, 0, 1, 1, 0, 0]

        save_path = tmp_path / "roc_curve.png"

        plot_roc_curve(probabilities, labels, save_path=save_path)

        assert save_path.exists()


class TestTargetMetrics:
    """Tests for verifying target metrics are achievable."""

    def test_accuracy_target(self):
        """Test that >92% accuracy is achievable (verified after training)."""
        # This test will be meaningful after training
        # For now, just verify the threshold is defined
        from evaluation import TARGET_ACCURACY

        assert TARGET_ACCURACY >= 0.92

    def test_f1_target(self):
        """Test that F1>0.91 is achievable (verified after training)."""
        from evaluation import TARGET_F1

        assert TARGET_F1 >= 0.91

    def test_inference_target(self):
        """Test that <15ms inference is achievable."""
        from evaluation import TARGET_INFERENCE_MS

        assert TARGET_INFERENCE_MS <= 15
