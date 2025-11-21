"""
Scaled Dot-Product Attention Implementation

This module implements the core attention mechanism from "Attention Is All You Need" (Vaswani et al., 2017).
The implementation uses only NumPy for numerical computations.

Formula:
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V

Where:
    - Q: Query matrix of shape (seq_len_q, d_k)
    - K: Key matrix of shape (seq_len_k, d_k)
    - V: Value matrix of shape (seq_len_v, d_v)
    - d_k: Dimension of queries and keys
    - seq_len_k == seq_len_v (keys and values must have same sequence length)
"""

import numpy as np


def softmax(x, axis=-1):
    """
    Compute softmax values for array x along specified axis.

    Uses the numerically stable softmax trick: softmax(x) = softmax(x - max(x))
    This prevents overflow for large values.

    Args:
        x (np.ndarray): Input array
        axis (int): Axis along which to compute softmax

    Returns:
        np.ndarray: Softmax probabilities (same shape as input)
    """
    # Subtract max for numerical stability
    x_shifted = x - np.max(x, axis=axis, keepdims=True)

    # Compute exp
    exp_x = np.exp(x_shifted)

    # Normalize by sum
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Compute Scaled Dot-Product Attention.

    This is the core attention mechanism from the Transformer architecture.
    It computes attention scores between queries and keys, applies softmax
    to get attention weights, and uses these to weight the values.

    Args:
        Q (np.ndarray): Query matrix of shape (..., seq_len_q, d_k)
        K (np.ndarray): Key matrix of shape (..., seq_len_k, d_k)
        V (np.ndarray): Value matrix of shape (..., seq_len_v, d_v)
        mask (np.ndarray, optional): Mask of shape (..., seq_len_q, seq_len_k)
                                     where masked positions are -inf or a large negative number

    Returns:
        tuple: (output, attention_weights)
            - output: Attention output of shape (..., seq_len_q, d_v)
            - attention_weights: Attention weights of shape (..., seq_len_q, seq_len_k)

    Raises:
        ValueError: If input dimensions are incompatible

    Algorithm:
        1. Compute attention scores: scores = Q @ K^T
        2. Scale by sqrt(d_k): scores = scores / sqrt(d_k)
        3. Apply mask (if provided): scores[mask] = -inf
        4. Apply softmax: weights = softmax(scores)
        5. Compute output: output = weights @ V
    """
    # Validate inputs
    if Q.shape[-1] != K.shape[-1]:
        raise ValueError(f"Q and K must have same last dimension (d_k). Got Q: {Q.shape}, K: {K.shape}")

    if K.shape[-2] != V.shape[-2]:
        raise ValueError(f"K and V must have same sequence length. Got K: {K.shape}, V: {V.shape}")

    # Get d_k (dimension of keys/queries) for scaling
    d_k = Q.shape[-1]

    # Step 1: Compute attention scores (Q @ K^T)
    # Shape: (..., seq_len_q, seq_len_k)
    # K.T means transpose the last two dimensions
    attention_scores = np.matmul(Q, K.transpose(*range(K.ndim - 2), -1, -2))

    # Step 2: Scale by sqrt(d_k)
    # This prevents the dot products from growing too large, which would lead to
    # extremely small gradients in softmax (vanishing gradients)
    scaling_factor = np.sqrt(d_k)
    attention_scores = attention_scores / scaling_factor

    # Step 3: Apply mask (if provided)
    # Masked positions should have -inf scores so they get 0 weight after softmax
    if mask is not None:
        # Replace masked positions with large negative number (-1e9 approximates -inf)
        # We use -1e9 instead of -inf to avoid NaN in some edge cases
        attention_scores = np.where(mask, attention_scores, -1e9)

    # Step 4: Apply softmax to get attention weights
    # Shape: (..., seq_len_q, seq_len_k)
    # Each row sums to 1.0 (probability distribution over keys)
    attention_weights = softmax(attention_scores, axis=-1)

    # Step 5: Compute weighted sum of values
    # Shape: (..., seq_len_q, d_v)
    # This is the final attended output
    output = np.matmul(attention_weights, V)

    return output, attention_weights


def create_causal_mask(seq_len):
    """
    Create a causal (look-ahead) mask for autoregressive models.

    In autoregressive generation, each position should only attend to previous positions
    and itself, not future positions.

    Args:
        seq_len (int): Sequence length

    Returns:
        np.ndarray: Boolean mask of shape (seq_len, seq_len)
                   True where attention is allowed, False where it should be masked

    Example:
        For seq_len=4, returns:
        [[True,  False, False, False],
         [True,  True,  False, False],
         [True,  True,  True,  False],
         [True,  True,  True,  True]]
    """
    # Create lower triangular matrix (including diagonal)
    mask = np.tril(np.ones((seq_len, seq_len), dtype=bool))
    return mask


def create_padding_mask(seq_lengths, max_len):
    """
    Create a padding mask for variable-length sequences.

    When processing batches of sequences with different lengths, we pad shorter
    sequences. This mask prevents attention to padding positions.

    Args:
        seq_lengths (list or np.ndarray): Actual length of each sequence
        max_len (int): Maximum sequence length (after padding)

    Returns:
        np.ndarray: Boolean mask of shape (batch_size, max_len)
                   True for real tokens, False for padding

    Example:
        seq_lengths = [3, 2, 4], max_len = 4
        Returns:
        [[True,  True,  True,  False],
         [True,  True,  False, False],
         [True,  True,  True,  True]]
    """
    batch_size = len(seq_lengths)
    mask = np.zeros((batch_size, max_len), dtype=bool)

    for i, length in enumerate(seq_lengths):
        mask[i, :length] = True

    return mask
