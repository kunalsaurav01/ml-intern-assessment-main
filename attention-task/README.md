# Scaled Dot-Product Attention Implementation

This directory contains a complete implementation of the Scaled Dot-Product Attention mechanism from "Attention Is All You Need" (Vaswani et al., 2017), using only NumPy.

## Overview

Scaled Dot-Product Attention is the core mechanism in Transformer models. It computes attention scores between queries and keys, applies softmax to get attention weights, and uses these weights to compute a weighted sum of values.

### Formula

```
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
```

Where:
- Q: Query matrix (seq_len_q, d_k)
- K: Key matrix (seq_len_k, d_k)
- V: Value matrix (seq_len_v, d_v)
- d_k: Dimension of keys/queries (used for scaling)

## Files

- **attention.py**: Core implementation of scaled dot-product attention
  - `scaled_dot_product_attention()`: Main attention function
  - `softmax()`: Numerically stable softmax implementation
  - `create_causal_mask()`: Helper to create look-ahead masks
  - `create_padding_mask()`: Helper to create padding masks

- **demo.py**: Comprehensive demonstrations showing:
  - Basic attention without masking
  - Causal masking (for autoregressive models)
  - Padding masks (for variable-length sequences)
  - Different attention patterns

- **test_attention.py**: Unit tests verifying correctness
  - Tests for softmax
  - Tests for basic attention
  - Tests for masked attention
  - Tests for batched attention
  - Tests for edge cases

## Installation

Only NumPy is required:

```bash
pip install numpy
```

(Already included in the main requirements.txt)

## Usage

### Basic Usage

```python
import numpy as np
from attention import scaled_dot_product_attention

# Create Q, K, V matrices
seq_len = 5
d_k = 64
d_v = 64

Q = np.random.randn(seq_len, d_k)
K = np.random.randn(seq_len, d_k)
V = np.random.randn(seq_len, d_v)

# Compute attention
output, attention_weights = scaled_dot_product_attention(Q, K, V)

# output shape: (seq_len, d_v)
# attention_weights shape: (seq_len, seq_len)
```

### With Causal Masking (for Language Models)

```python
from attention import scaled_dot_product_attention, create_causal_mask

seq_len = 5
mask = create_causal_mask(seq_len)

output, attention_weights = scaled_dot_product_attention(Q, K, V, mask=mask)
```

### With Batching

```python
batch_size = 32
seq_len = 10
d_k = 64

Q = np.random.randn(batch_size, seq_len, d_k)
K = np.random.randn(batch_size, seq_len, d_k)
V = np.random.randn(batch_size, seq_len, d_k)

output, attention_weights = scaled_dot_product_attention(Q, K, V)
# Automatically handles batch dimension
```

## Running Demonstrations

```bash
cd attention-task
python demo.py
```

This will run four different demonstrations showing various use cases of the attention mechanism.

## Running Tests

```bash
cd attention-task
python test_attention.py
```

All tests should pass, verifying the correctness of the implementation.

## Implementation Details

### Key Features

1. **Numerically Stable Softmax**: Uses the `softmax(x) = softmax(x - max(x))` trick to prevent overflow

2. **Flexible Masking**: Supports arbitrary boolean masks for:
   - Causal/autoregressive attention (look-ahead masking)
   - Padding masks (for variable-length sequences)
   - Custom attention patterns

3. **Batch Support**: Automatically handles batched inputs with arbitrary leading dimensions

4. **Proper Scaling**: Divides by sqrt(d_k) to prevent dot products from becoming too large

5. **Type Safety**: Includes dimension validation with helpful error messages

### Computational Complexity

- Time: O(seq_len^2 * d_k)
- Space: O(seq_len^2) for attention weights

This quadratic complexity in sequence length is the main limitation of Transformer models for very long sequences.

## Design Rationale

See the main `evaluation.md` file for detailed design choices and rationale.

## References

- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., ... & Polosukhin, I. (2017).
  "Attention is all you need." Advances in neural information processing systems, 30.
