"""
Utility functions for text preprocessing and cleaning.
"""
import re
import string

def clean_text(text):
    """
    Clean and preprocess text for training.

    Args:
        text (str): Raw text to clean

    Returns:
        str: Cleaned text
    """
    # Convert to lowercase
    text = text.lower()

    # Replace newlines with spaces
    text = text.replace('\n', ' ')

    # Replace multiple spaces with single space
    text = re.sub(r'\s+', ' ', text)

    # Remove special characters but keep sentence-ending punctuation
    # Keep periods, exclamation marks, and question marks for sentence boundaries
    text = re.sub(r'[^\w\s.!?]', '', text)

    return text.strip()

def tokenize(text):
    """
    Tokenize text into words, preserving sentence boundaries.

    Args:
        text (str): Cleaned text

    Returns:
        list: List of tokens (words)
    """
    # Split by whitespace
    tokens = text.split()

    # Split punctuation from words
    result = []
    for token in tokens:
        # Check if token ends with sentence-ending punctuation
        if token and token[-1] in '.!?':
            if len(token) > 1:
                result.append(token[:-1])  # Add the word
            result.append(token[-1])  # Add the punctuation as separate token
        else:
            result.append(token)

    return [t for t in result if t]  # Remove empty tokens

def add_padding(tokens, n=3, start_token='<START>', end_token='<END>'):
    """
    Add start and end padding tokens for n-gram modeling.

    Args:
        tokens (list): List of tokens
        n (int): N-gram size (default 3 for trigrams)
        start_token (str): Token to use for start padding
        end_token (str): Token to use for end padding

    Returns:
        list: Padded list of tokens
    """
    # Add n-1 start tokens at the beginning
    padded = [start_token] * (n - 1)
    padded.extend(tokens)
    padded.append(end_token)

    return padded
