# Sentiment Analysis with BERT

NLP sentiment classification using BERT fine-tuning with HuggingFace Transformers and GPU acceleration.

---

## Development Philosophy

### Test-Driven Development (TDD)
- Tests written FIRST in `tests/` directory
- RED -> GREEN -> REFACTOR cycle
- Minimum 80% code coverage

### Bayesian Hyperparameter Optimization
- Optuna for learning rate, batch size, epochs
- LoRA rank optimization for efficient fine-tuning
- Dropout and warmup schedule tuning

### Hardware Optimization
- **GPU**: RTX 5080 - Mixed precision BERT training with Flash Attention 2
- **CPU**: Intel Core Ultra 9 285K - Multi-worker data preprocessing and tokenization

---

## Project Overview

Fine-tune BERT for sentiment analysis:
- BERT/RoBERTa/DistilBERT models
- Token classification and sequence classification
- Multi-class sentiment (positive/negative/neutral)
- Attention visualization

### Dataset
- IMDb Movie Reviews or Twitter Sentiment140
- 50,000+ labeled examples
- Balanced positive/negative samples

---

## Hardware Optimization

### GPU Optimization (RTX 5080)

```python
import torch
from transformers import AutoModelForSequenceClassification, TrainingArguments
from torch.cuda.amp import autocast

# Optimal configuration for RTX 5080 (16GB VRAM)
model = AutoModelForSequenceClassification.from_pretrained(
    'bert-base-uncased',
    num_labels=3,
    torch_dtype=torch.float16,  # FP16 for faster training
    attn_implementation="flash_attention_2"  # Flash Attention 2
).cuda()

# Training arguments optimized for RTX 5080
training_args = TrainingArguments(
    output_dir='./results',
    per_device_train_batch_size=64,    # Large batch for 16GB VRAM
    per_device_eval_batch_size=128,
    gradient_accumulation_steps=2,      # Effective batch = 128
    fp16=True,                          # Mixed precision
    bf16=False,                         # Use FP16 on RTX 5080
    dataloader_num_workers=8,
    gradient_checkpointing=True,        # Reduce memory usage
    optim="adamw_torch_fused",          # Fused optimizer (faster)
    tf32=True,                          # TF32 for Blackwell arch
)

# With Flash Attention 2 + Mixed Precision:
# - Training speed: ~3x faster than baseline
# - Memory: 40% reduction
# - Can fit larger batches (64 vs 16)
```

### CPU Optimization (Ultra 9 285K)

```python
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from multiprocessing import Pool

# Fast parallel tokenization
tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')

def tokenize_batch(texts):
    return tokenizer(
        texts,
        padding='max_length',
        truncation=True,
        max_length=512,
        return_tensors='pt'
    )

# Parallel preprocessing with 24 cores
with Pool(processes=24) as pool:
    tokenized_batches = pool.map(tokenize_batch, text_chunks)

# Optimized DataLoader
train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    num_workers=12,              # Half of 24 cores for balance
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=4
)
```

---

## Project Structure

```
06_sentiment_analysis/
|-- tests/
|   |-- test_data_loading.py
|   |-- test_tokenization.py
|   |-- test_model.py
|   +-- test_evaluation.py
|-- src/
|   |-- data_loader.py
|   |-- tokenizer.py
|   |-- model.py
|   |-- trainer.py
|   +-- evaluation.py
|-- data/
|   |-- train.csv
|   |-- test.csv
|   +-- validation.csv
|-- models/
|   +-- fine_tuned_bert/
|-- results/
|   |-- training_curves.png
|   |-- confusion_matrix.png
|   |-- attention_visualization.png
|   +-- classification_report.txt
|-- README.md
|-- requirements.txt
+-- main.py
```

---

## Getting Started

```bash
cd 06_sentiment_analysis

# Install dependencies
pip install -r requirements.txt

# Download dataset
# IMDb: from datasets import load_dataset; load_dataset('imdb')
# Or use kaggle: kaggle datasets download -d kazanova/sentiment140

# Run tests first (TDD!)
pytest tests/ -v --cov=src

# Run training
python main.py --model bert-base-uncased --epochs 3 --batch-size 64
```

---

## Expected Results

| Metric | Target |
|--------|--------|
| Accuracy | > 92% |
| F1-Score | > 0.91 |
| Training time (3 epochs) | < 45 min |
| Inference | < 15ms/text |
| Test coverage | > 80% |

---

## Skills Demonstrated

- BERT fine-tuning
- HuggingFace Transformers
- Mixed precision training
- Flash Attention optimization
- NLP preprocessing
- GPU memory management
- Multi-worker data loading

---

## Overfitting Prevention

### Required Tests
- Train/val accuracy gap < 10%
- Early stopping on validation loss
- Learning rate finder test
- Dropout impact verification

### Key Checks
```python
# Monitor train/val gap during fine-tuning
for epoch in range(num_epochs):
    train_loss = train_one_epoch(model, train_loader)
    val_loss, val_acc = evaluate(model, val_loader)

    # Log for analysis
    gap = train_acc - val_acc
    assert gap < 0.10, f"Overfitting at epoch {epoch}: gap={gap:.3f}"

# Early stopping for transformers
from transformers import EarlyStoppingCallback

trainer = Trainer(
    model=model,
    callbacks=[
        EarlyStoppingCallback(
            early_stopping_patience=3,
            early_stopping_threshold=0.001
        )
    ]
)
```

### BERT-Specific Overfitting Prevention
- Use smaller learning rates (2e-5 to 5e-5)
- Fine-tune for few epochs (2-4 typical)
- Apply dropout to classification head
- Use weight decay (0.01)
- Gradient clipping (max_norm=1.0)

---

## Status: NOT STARTED
