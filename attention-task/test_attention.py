"""
Unit tests for Scaled Dot-Product Attention implementation.

These tests verify the correctness of the attention mechanism.
"""

import numpy as np
from attention import (
    scaled_dot_product_attention,
    softmax,
    create_causal_mask,
    create_padding_mask
)


def test_softmax():
    """Test softmax function."""
    print("Testing softmax...")

    # Test 1D array
    x = np.array([1.0, 2.0, 3.0])
    result = softmax(x)

    # Should sum to 1
    assert np.allclose(result.sum(), 1.0), "Softmax should sum to 1"

    # Should be positive
    assert np.all(result > 0), "Softmax values should be positive"

    # Test 2D array
    x = np.array([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])
    result = softmax(x, axis=-1)

    # Each row should sum to 1
    assert np.allclose(result.sum(axis=-1), [1.0, 1.0]), "Each row should sum to 1"

    print("  [PASS] Softmax tests passed")


def test_basic_attention():
    """Test basic attention without masking."""
    print("Testing basic attention...")

    # Create simple inputs
    seq_len = 3
    d_k = 4
    d_v = 5

    Q = np.random.randn(seq_len, d_k)
    K = np.random.randn(seq_len, d_k)
    V = np.random.randn(seq_len, d_v)

    # Compute attention
    output, attention_weights = scaled_dot_product_attention(Q, K, V)

    # Check output shape
    assert output.shape == (seq_len, d_v), f"Output shape mismatch: {output.shape}"

    # Check attention weights shape
    assert attention_weights.shape == (seq_len, seq_len), f"Attention weights shape mismatch: {attention_weights.shape}"

    # Check attention weights sum to 1 along last axis
    assert np.allclose(attention_weights.sum(axis=-1), 1.0), "Attention weights should sum to 1"

    # Check attention weights are non-negative
    assert np.all(attention_weights >= 0), "Attention weights should be non-negative"

    print("  [PASS] Basic attention tests passed")


def test_attention_with_mask():
    """Test attention with causal mask."""
    print("Testing attention with causal mask...")

    seq_len = 4
    d_k = 3
    d_v = 3

    Q = np.random.randn(seq_len, d_k)
    K = np.random.randn(seq_len, d_k)
    V = np.random.randn(seq_len, d_v)

    # Create causal mask
    mask = create_causal_mask(seq_len)

    # Compute attention with mask
    output, attention_weights = scaled_dot_product_attention(Q, K, V, mask=mask)

    # Check that upper triangle (future positions) has zero attention
    for i in range(seq_len):
        for j in range(i + 1, seq_len):
            assert np.allclose(attention_weights[i, j], 0.0, atol=1e-6), \
                f"Position {i} should not attend to future position {j}"

    # Check that visible positions have positive attention
    for i in range(seq_len):
        assert np.any(attention_weights[i, :i+1] > 0), \
            f"Position {i} should attend to some past/present position"

    print("  [PASS] Masked attention tests passed")


def test_batched_attention():
    """Test attention with batch dimension."""
    print("Testing batched attention...")

    batch_size = 2
    seq_len = 3
    d_k = 4
    d_v = 5

    Q = np.random.randn(batch_size, seq_len, d_k)
    K = np.random.randn(batch_size, seq_len, d_k)
    V = np.random.randn(batch_size, seq_len, d_v)

    # Compute attention
    output, attention_weights = scaled_dot_product_attention(Q, K, V)

    # Check shapes
    assert output.shape == (batch_size, seq_len, d_v), f"Output shape mismatch: {output.shape}"
    assert attention_weights.shape == (batch_size, seq_len, seq_len), \
        f"Attention weights shape mismatch: {attention_weights.shape}"

    # Check attention weights for each batch
    for b in range(batch_size):
        assert np.allclose(attention_weights[b].sum(axis=-1), 1.0), \
            f"Attention weights should sum to 1 for batch {b}"

    print("  [PASS] Batched attention tests passed")


def test_dimension_mismatch():
    """Test that dimension mismatches raise errors."""
    print("Testing dimension mismatch handling...")

    # Q and K with different d_k
    Q = np.random.randn(3, 4)
    K = np.random.randn(3, 5)  # Different d_k
    V = np.random.randn(3, 6)

    try:
        scaled_dot_product_attention(Q, K, V)
        assert False, "Should have raised ValueError for Q/K dimension mismatch"
    except ValueError:
        pass  # Expected

    # K and V with different seq_len
    Q = np.random.randn(3, 4)
    K = np.random.randn(5, 4)  # Different seq_len
    V = np.random.randn(3, 6)  # Different seq_len than K

    try:
        scaled_dot_product_attention(Q, K, V)
        assert False, "Should have raised ValueError for K/V sequence length mismatch"
    except ValueError:
        pass  # Expected

    print("  [PASS] Dimension mismatch tests passed")


def test_causal_mask_creation():
    """Test causal mask creation."""
    print("Testing causal mask creation...")

    seq_len = 4
    mask = create_causal_mask(seq_len)

    # Check shape
    assert mask.shape == (seq_len, seq_len), f"Mask shape mismatch: {mask.shape}"

    # Check that it's lower triangular (including diagonal)
    for i in range(seq_len):
        for j in range(seq_len):
            if j <= i:
                assert mask[i, j] == True, f"Position ({i}, {j}) should be True"
            else:
                assert mask[i, j] == False, f"Position ({i}, {j}) should be False"

    print("  [PASS] Causal mask tests passed")


def test_padding_mask_creation():
    """Test padding mask creation."""
    print("Testing padding mask creation...")

    seq_lengths = [2, 3, 1]
    max_len = 4

    mask = create_padding_mask(seq_lengths, max_len)

    # Check shape
    assert mask.shape == (3, 4), f"Mask shape mismatch: {mask.shape}"

    # Check first sequence (length 2)
    assert np.array_equal(mask[0], [True, True, False, False]), "First sequence mask incorrect"

    # Check second sequence (length 3)
    assert np.array_equal(mask[1], [True, True, True, False]), "Second sequence mask incorrect"

    # Check third sequence (length 1)
    assert np.array_equal(mask[2], [True, False, False, False]), "Third sequence mask incorrect"

    print("  [PASS] Padding mask tests passed")


def test_attention_output_range():
    """Test that attention output is a valid weighted combination of values."""
    print("Testing attention output range...")

    seq_len = 5
    d_k = 4
    d_v = 4

    Q = np.random.randn(seq_len, d_k)
    K = np.random.randn(seq_len, d_k)
    V = np.random.randn(seq_len, d_v)

    output, attention_weights = scaled_dot_product_attention(Q, K, V)

    # For each output position
    for i in range(seq_len):
        # Manually compute weighted sum
        expected = np.sum(attention_weights[i:i+1, :].T * V, axis=0)

        # Check that it matches
        assert np.allclose(output[i], expected), \
            f"Output at position {i} doesn't match weighted sum of values"

    print("  [PASS] Output range tests passed")


def run_all_tests():
    """Run all tests."""
    print("\n" + "=" * 70)
    print("  Running Scaled Dot-Product Attention Tests")
    print("=" * 70 + "\n")

    test_softmax()
    test_basic_attention()
    test_attention_with_mask()
    test_batched_attention()
    test_dimension_mismatch()
    test_causal_mask_creation()
    test_padding_mask_creation()
    test_attention_output_range()

    print("\n" + "=" * 70)
    print("  [SUCCESS] All tests passed successfully!")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    run_all_tests()
