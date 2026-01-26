# Glycan Sequence Modeling LLM

A PyTorch-based biological language model specifically designed for glycan sequence modeling. This model uses modern architecture components including **Rotary Positional Embeddings (RoPE)**, **SwiGLU Feed-Forward Networks**, and **Multi-Head Attention** to learn representations of glycan structures from IUPAC-condensed notation.

## Features

- **Custom Glycan Tokenizer**: Handles monosaccharides (e.g., `Neu5Ac`, `Gal`, `GlcNAc`), linkages (e.g., `(a2-3)`, `(b1-4)`), and branching characters (`[`, `]`)
- **Masked Language Modeling (MLM)**: 15% random masking for self-supervised pretraining
- **Modern Architecture**:
  - Rotary Positional Embeddings (RoPE) for relative position encoding
  - SwiGLU FFN with 2/3 hidden dimension ratio (following PaLM/Llama)
  - Pre-norm transformer architecture
- **Linear Probe Evaluation**: Freeze encoder and classify glycans by species using [CLS] embeddings
- **Toy Scale Configuration**: 6 layers, 8 heads, d_model=256 for fast experimentation

## Installation

```bash
# Clone or navigate to the project directory
cd glycan_lm

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 1. Train the Model

Train on the glycowork `df_glycan` dataset with MLM objective:

```bash
# Basic training (10 epochs, default config)
python train.py

# Custom configuration
python train.py --epochs 20 --batch_size 64 --lr 5e-4 --max_seq_len 128

# Quick test on subset
python train.py --epochs 2 --batch_size 8 --max_samples 1000
```

**Arguments:**
- `--epochs`: Number of training epochs (default: 10)
- `--batch_size`: Batch size (default: 32)
- `--lr`: Learning rate (default: 3e-4)
- `--max_seq_len`: Maximum sequence length (default: 128)
- `--max_samples`: Limit dataset size for testing (default: -1, use all)
- `--output_path`: Checkpoint path (default: `glycan_lm_checkpoint.pt`)

### 2. Evaluate with Linear Probe

After training, evaluate the learned representations using a linear probe for species classification:

```bash
python linear_probe.py --checkpoint glycan_lm_checkpoint.pt
```

This will:
1. Load the trained encoder
2. Freeze all encoder weights
3. Extract [CLS] embeddings for all glycans
4. Train a 2-layer MLP to predict `species_group` (or `species`)
5. Report accuracy, F1 score, and classification metrics

## Architecture Details

### Tokenizer
- **Pattern matching**: Regex-based tokenization for glycan-specific syntax
- **Special tokens**: `[CLS]`, `[MASK]`, `[PAD]`, `[SEP]`, `[UNK]`
- **Vocabulary**: Built dynamically from the dataset

### Model Components

**TransformerEncoderLayer:**
```
Input → LayerNorm → Multi-Head Attention (with RoPE) → Residual
      → LayerNorm → SwiGLU FFN → Residual → Output
```

**RoPE (Rotary Positional Embeddings):**
- Applies rotation to query and key embeddings
- Enables relative position encoding without learned position embeddings
- Precomputed frequency cache for efficiency

**SwiGLU FFN:**
- Formula: `(Swish(xW1) ⊙ xW3) W2`
- Hidden dimension: `(8/3) * d_model` ≈ 2.67x expansion
- More parameter-efficient than standard FFN

**Training:**
- Optimizer: AdamW with weight decay
- Learning rate: Cosine schedule with warmup
- Gradient clipping: Max norm 1.0
- Loss: Cross-entropy on masked tokens only

## Project Structure

```
glycan_lm/
├── tokenizer.py         # Custom glycan tokenizer
├── dataset.py           # MLM dataset implementation
├── rope.py              # Rotary positional embeddings
├── swiglu.py            # SwiGLU feed-forward network
├── attention.py         # Multi-head attention with RoPE
├── model.py             # Transformer encoder
├── config.py            # Configuration dataclass
├── train.py             # MLM training script
├── linear_probe.py      # Evaluation script
├── requirements.txt     # Dependencies
└── README.md            # This file
```

## Configuration

Default toy scale configuration (in `config.py`):

```python
d_model: 256           # Model dimension
num_layers: 6          # Number of transformer layers
num_heads: 8           # Number of attention heads
dropout: 0.1           # Dropout probability
max_seq_len: 128       # Maximum sequence length
batch_size: 32         # Training batch size
learning_rate: 3e-4    # Learning rate
num_epochs: 10         # Training epochs
```

## Example Output

**Training:**
```
Created GlycanTransformer with 2,845,696 parameters
Configuration: 6 layers, 8 heads, d_model=256

Epoch 1/10
Training: 100%|████████| 250/250 [00:45<00:00, 5.50it/s, loss=6.2341]
Evaluating: 100%|████████| 28/28 [00:03<00:00, 9.12it/s]
Train Loss: 6.5421, Val Loss: 6.1234, Val Perplexity: 455.23
```

**Linear Probe:**
```
Best Validation Accuracy: 0.8532
Validation F1 Score: 0.8421

Classification Report:
              precision    recall  f1-score   support
      Human       0.89      0.87      0.88       245
  Bacterial       0.82      0.84      0.83       189
```

## Data

The model uses the `df_glycan` dataset from the **glycowork** library, which contains glycan sequences in IUPAC-condensed format along with species annotations.

## Citation

If you use this code, please cite the relevant papers:
- **RoPE**: Su et al. "RoFormer: Enhanced Transformer with Rotary Position Embedding" (2021)
- **SwiGLU**: Shazeer "GLU Variants Improve Transformer" (2020)
- **glycowork**: Thomès et al. "glycowork: A Python package for glycan data science" (2021)

## License

This project is for educational and research purposes.
