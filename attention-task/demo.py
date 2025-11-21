"""
Demonstration of Scaled Dot-Product Attention

This script provides several examples showing how the attention mechanism works:
1. Basic attention example with small matrices
2. Attention with causal mask (for autoregressive models)
3. Attention with padding mask (for variable-length sequences)
4. Visualization of attention patterns
"""

import numpy as np
from attention import (
    scaled_dot_product_attention,
    create_causal_mask,
    create_padding_mask
)


def print_section(title):
    """Print a formatted section header."""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def demo_basic_attention():
    """
    Demo 1: Basic scaled dot-product attention without masking.

    This shows how attention computes a weighted combination of values,
    where the weights come from the similarity between queries and keys.
    """
    print_section("Demo 1: Basic Scaled Dot-Product Attention")

    # Create small example matrices
    # Sequence length: 4, d_k: 8, d_v: 8
    seq_len = 4
    d_k = 8
    d_v = 8

    # Random seed for reproducibility
    np.random.seed(42)

    # Create Q, K, V matrices
    Q = np.random.randn(seq_len, d_k)
    K = np.random.randn(seq_len, d_k)
    V = np.random.randn(seq_len, d_v)

    print(f"\nInput shapes:")
    print(f"  Q (Queries): {Q.shape}")
    print(f"  K (Keys):    {K.shape}")
    print(f"  V (Values):  {V.shape}")

    # Compute attention
    output, attention_weights = scaled_dot_product_attention(Q, K, V)

    print(f"\nOutput shapes:")
    print(f"  Output:            {output.shape}")
    print(f"  Attention weights: {attention_weights.shape}")

    print(f"\nAttention weights (each row sums to 1.0):")
    print(attention_weights.round(3))

    print(f"\nRow sums (should all be 1.0):")
    print(attention_weights.sum(axis=-1).round(6))

    print(f"\nOutput (weighted combination of values):")
    print(output.round(3))


def demo_causal_attention():
    """
    Demo 2: Attention with causal mask (for autoregressive models).

    In language models, each position can only attend to previous positions
    and itself. This is crucial for generation tasks.
    """
    print_section("Demo 2: Causal (Look-Ahead) Masking")

    # Create smaller matrices for clearer visualization
    seq_len = 5
    d_k = 4
    d_v = 4

    np.random.seed(123)

    Q = np.random.randn(seq_len, d_k)
    K = np.random.randn(seq_len, d_k)
    V = np.random.randn(seq_len, d_v)

    # Create causal mask
    causal_mask = create_causal_mask(seq_len)

    print(f"\nCausal mask (True = attend, False = mask):")
    print(causal_mask.astype(int))
    print("\nInterpretation:")
    print("  - Row 0 (pos 0): Can only attend to position 0")
    print("  - Row 1 (pos 1): Can attend to positions 0, 1")
    print("  - Row 2 (pos 2): Can attend to positions 0, 1, 2")
    print("  - etc.")

    # Compute attention with mask
    output, attention_weights = scaled_dot_product_attention(Q, K, V, mask=causal_mask)

    print(f"\nAttention weights with causal mask:")
    print(attention_weights.round(3))
    print("\nNote: Upper triangle is all zeros (future positions are masked)")


def demo_padding_attention():
    """
    Demo 3: Attention with padding mask (for variable-length sequences).

    When processing batches, sequences have different lengths.
    We pad shorter sequences and mask the padding tokens.
    """
    print_section("Demo 3: Padding Mask for Variable-Length Sequences")

    # Batch of 3 sequences with different lengths
    batch_size = 3
    max_seq_len = 6
    d_k = 4
    d_v = 4

    np.random.seed(456)

    # Simulate batch with different sequence lengths
    actual_lengths = [4, 3, 6]  # Sequence 1: 4 tokens, Sequence 2: 3 tokens, Sequence 3: 6 tokens

    print(f"\nBatch size: {batch_size}")
    print(f"Max sequence length: {max_seq_len}")
    print(f"Actual sequence lengths: {actual_lengths}")

    # Create Q, K, V for the batch
    Q = np.random.randn(batch_size, max_seq_len, d_k)
    K = np.random.randn(batch_size, max_seq_len, d_k)
    V = np.random.randn(batch_size, max_seq_len, d_v)

    # Create padding mask
    padding_mask = create_padding_mask(actual_lengths, max_seq_len)

    print(f"\nPadding mask (True = real token, False = padding):")
    for i, length in enumerate(actual_lengths):
        print(f"  Sequence {i+1} (length {length}): {padding_mask[i].astype(int)}")

    # Expand mask for attention: (batch, seq_len) -> (batch, seq_len, seq_len)
    # Each query position needs a mask over all key positions
    attention_mask = padding_mask[:, None, :] & padding_mask[:, :, None]

    print(f"\nAttention mask shape: {attention_mask.shape}")

    # Compute attention with padding mask
    output, attention_weights = scaled_dot_product_attention(Q, K, V, mask=attention_mask)

    print(f"\nOutput shape: {output.shape}")
    print(f"Attention weights shape: {attention_weights.shape}")

    # Show attention weights for first sequence
    print(f"\nAttention weights for sequence 1 (length {actual_lengths[0]}):")
    print(attention_weights[0].round(3))
    print("\nNote: Positions beyond length 4 have zero attention (they're padding)")


def demo_attention_patterns():
    """
    Demo 4: Visualize different attention patterns.

    This shows how different Q, K, V configurations lead to different
    attention patterns.
    """
    print_section("Demo 4: Understanding Attention Patterns")

    seq_len = 4
    d_k = 3

    print("\nScenario A: Queries identical to Keys")
    print("(Self-attention where Q = K)")

    np.random.seed(789)
    K = np.random.randn(seq_len, d_k)
    Q = K.copy()  # Q identical to K
    V = np.eye(seq_len)  # Identity matrix for clear visualization

    output, attention_weights = scaled_dot_product_attention(Q, K, V)

    print(f"\nAttention weights:")
    print(attention_weights.round(3))
    print("\nObservation: Diagonal elements are highest (each position attends most to itself)")

    print("\n" + "-" * 70)
    print("\nScenario B: One-hot Queries and Keys")
    print("(Simulating discrete token selection)")

    # One-hot encoding
    Q = np.array([[1, 0, 0],
                  [0, 1, 0],
                  [0, 0, 1],
                  [1, 0, 0]])

    K = np.array([[1, 0, 0],
                  [0, 1, 0],
                  [0, 0, 1],
                  [0, 1, 0]])

    V = np.random.randn(seq_len, seq_len)

    output, attention_weights = scaled_dot_product_attention(Q, K, V)

    print(f"\nAttention weights:")
    print(attention_weights.round(3))
    print("\nObservation: Attention focuses sharply on matching key positions")


def main():
    """Run all demonstrations."""
    print("\n" + "#" * 70)
    print("#" + " " * 68 + "#")
    print("#" + "  Scaled Dot-Product Attention Demonstration".center(68) + "#")
    print("#" + " " * 68 + "#")
    print("#" * 70)

    # Run all demos
    demo_basic_attention()
    demo_causal_attention()
    demo_padding_attention()
    demo_attention_patterns()

    print("\n" + "=" * 70)
    print("  All demonstrations completed successfully!")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
