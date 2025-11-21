# Evaluation: Trigram Language Model Design Choices

## Data Structure for N-gram Storage

I chose a **nested dictionary structure** for storing trigram counts:

```python
trigram_counts = {(word1, word2): {word3: count}}
context_counts = {(word1, word2): total_count}
```

**Rationale:**
- **Efficient lookups**: O(1) average-case access for any context (word1, word2)
- **Space-efficient**: Only stores observed trigrams (sparse representation)
- **Natural probability calculation**: The nested structure directly maps to P(w3 | w1, w2)
- **Memory trade-off**: Uses `defaultdict(lambda: defaultdict(int))` to avoid key errors while maintaining clean code

## Text Cleaning and Preprocessing

### Cleaning Strategy:
1. **Lowercase conversion**: Reduces vocabulary size and treats "The" and "the" as the same word
2. **Punctuation preservation**: Keeps `.!?` as separate tokens to maintain sentence boundaries
3. **Whitespace normalization**: Replaces multiple spaces/newlines with single space
4. **Special character removal**: Removes characters that don't contribute to linguistic meaning

**Rationale:** This balance preserves sentence structure (crucial for trigrams) while simplifying the vocabulary. Keeping sentence-ending punctuation as tokens allows the model to learn natural sentence endings.

## Padding and Boundary Handling

I use **`<START>` and `<END>` tokens**:
- Add `(n-1) = 2` start tokens at the beginning
- Add 1 end token at the end
- This creates a "sliding window" for trigram extraction

**Rationale:** This approach allows the model to learn:
- How sentences typically begin (after `<START>` tokens)
- How sentences naturally end (before `<END>` token)
- Proper generation initialization and termination conditions

## Unknown Word Handling

I maintain a `vocabulary` set during training and include special tokens (`<START>`, `<END>`, `<UNK>`).

**Rationale:** While not fully utilized in the current implementation, this foundation allows for future enhancements like:
- Replacing rare words with `<UNK>` during training (smoothing)
- Handling out-of-vocabulary words during generation

## Probabilistic Generation

The `generate()` method implements **true probabilistic sampling**:

```python
# Convert counts to probabilities
probabilities = [count / total_count for count in counts]

# Sample according to distribution
next_word = random.choices(words, weights=probabilities, k=1)[0]
```

**Key Design Choices:**
1. **Not greedy**: Instead of always picking the most frequent word, we sample proportionally
2. **Uses `random.choices()`**: Python's built-in weighted random sampling
3. **Context window sliding**: After generating a word, we shift the context: `(w1, w2) → (w2, w3)`
4. **Termination conditions**: Stop when hitting `<END>` token or reaching max_length

**Rationale:** True probabilistic sampling produces varied, creative output rather than deterministic, repetitive text. This is the critical difference between a generative model and a simple completion system.

## Additional Design Decisions

### Edge Case Handling:
- **Empty text**: Returns empty string immediately
- **Short text**: Handles texts shorter than n-1 words gracefully
- **Unknown context**: Stops generation if encountering unseen context (fail-safe)

### Code Organization:
- **Separated utilities**: `utils.py` contains reusable preprocessing functions
- **Clear documentation**: Extensive comments explaining the algorithm
- **Modular design**: Each method has a single, well-defined responsibility

## Testing Strategy

The implementation passes all provided test cases:
- Generates valid strings from trained text
- Handles empty input correctly
- Works with minimal text input

**Validation**: Trained on Alice's Adventures in Wonderland (29,594 words), the model generates coherent, grammatically reasonable text that captures Lewis Carroll's style.

---

## How to Test

1. **Install dependencies**: `pip install -r requirements.txt`
2. **Run generation script**: `cd ml-assignment/src && python generate.py`
3. **Run tests**: `cd ml-assignment && pytest tests/test_ngram.py -v`

The model successfully generates varied, Alice-themed text demonstrating proper trigram probability learning and sampling.

---

# Task 2: Scaled Dot-Product Attention (Optional)

## Implementation Overview

I implemented the Scaled Dot-Product Attention mechanism from "Attention Is All You Need" (Vaswani et al., 2017) using only NumPy. The implementation is located in the `attention-task/` directory.

## Core Algorithm

The attention mechanism follows this formula:

```
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
```

### Implementation Steps:

1. **Compute attention scores**: Matrix multiplication Q @ K^T
2. **Scale**: Divide by sqrt(d_k) to prevent vanishing gradients
3. **Apply mask** (optional): Set masked positions to -1e9 (approximates -inf)
4. **Softmax**: Convert scores to probability distribution
5. **Weighted sum**: Multiply attention weights by values V

## Key Design Decisions

### 1. Numerically Stable Softmax

```python
def softmax(x, axis=-1):
    x_shifted = x - np.max(x, axis=axis, keepdims=True)  # Prevent overflow
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)
```

**Rationale**: The `softmax(x - max(x))` trick prevents numerical overflow when dealing with large values, making the implementation robust for real-world use.

### 2. Flexible Masking System

The implementation supports arbitrary boolean masks where:
- `True` = allow attention
- `False` = mask (set to -1e9 before softmax)

**Rationale**: Boolean masks are more intuitive than additive masks, and -1e9 approximates -inf while avoiding NaN issues.

### 3. Automatic Batch Handling

The implementation uses NumPy's broadcasting to handle arbitrary batch dimensions:

```python
attention_scores = np.matmul(Q, K.transpose(*range(K.ndim - 2), -1, -2))
```

**Rationale**: This allows the same code to work for both single sequences and batched inputs without special casing.

### 4. Input Validation

The function validates:
- Q and K have same d_k dimension
- K and V have same sequence length

**Rationale**: Clear error messages help users debug dimension mismatches quickly.

## Additional Features

### Causal Mask Creation

```python
def create_causal_mask(seq_len):
    return np.tril(np.ones((seq_len, seq_len), dtype=bool))
```

Creates lower-triangular masks for autoregressive models where each position can only attend to previous positions.

### Padding Mask Creation

```python
def create_padding_mask(seq_lengths, max_len):
    # Creates masks for variable-length sequences in batches
```

Prevents attention to padding tokens in variable-length sequences.

## Testing and Demonstration

### Comprehensive Test Suite (`test_attention.py`):
- Softmax correctness
- Basic attention without masking
- Causal masking
- Batched attention
- Dimension validation
- Output verification (weighted sum property)

**All tests pass successfully.**

### Demonstration Script (`demo.py`):

Shows four real-world scenarios:
1. **Basic attention**: How Q, K, V interact
2. **Causal masking**: For language model generation
3. **Padding masks**: For variable-length sequences
4. **Attention patterns**: How different inputs create different attention distributions

## Mathematical Correctness

The implementation correctly captures the core properties:

1. **Attention weights sum to 1**: Each query's attention distribution is a valid probability distribution
2. **Output is weighted combination**: output[i] = Σ(attention_weights[i,j] * V[j])
3. **Scaling effect**: Division by sqrt(d_k) stabilizes gradients (important for training)

## Computational Complexity

- **Time**: O(seq_len² × d_k) for computing attention scores
- **Space**: O(seq_len²) for storing attention weights

This quadratic complexity is the fundamental limitation of Transformer attention for very long sequences.

## How to Test Task 2

```bash
# Run demonstrations
cd attention-task
python demo.py

# Run unit tests
python test_attention.py
```

Both scripts should execute successfully, showing the attention mechanism working correctly across various scenarios.

## Connection to Modern NLP

This scaled dot-product attention is the **exact mechanism** used in:
- BERT (encoder-only)
- GPT (decoder-only with causal masking)
- T5 (encoder-decoder)
- And all other Transformer-based models

The only differences in production implementations are:
- Multi-head attention (multiple parallel attention operations)
- Learned Q, K, V projection matrices
- Additional optimizations (Flash Attention, sparse attention, etc.)

My implementation provides the foundational building block that powers all these models.
