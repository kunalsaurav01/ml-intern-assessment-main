# Trigram Language Model

This directory contains the implementation of a Trigram (N=3) Language Model that learns from text and generates new text based on learned patterns.

## Project Structure

```
ml-assignment/
├── src/
│   ├── ngram_model.py      # Main TrigramModel implementation
│   ├── generate.py         # Script to train and generate text
│   ├── utils.py            # Text preprocessing utilities
│   └── download_data.py    # Script to download training data
├── data/
│   ├── alice_in_wonderland.txt  # Training corpus from Project Gutenberg
│   └── example_corpus.txt       # Small example corpus
├── tests/
│   └── test_ngram.py       # Unit tests
└── README.md

```

## Installation

1. Install required dependencies:
```bash
pip install -r ../requirements.txt
```

## How to Run

### Option 1: Generate Text Directly

```bash
cd src
python generate.py
```

This will:
- Train the model on Alice's Adventures in Wonderland
- Generate 3 sample texts
- Display the results

### Option 2: Download New Training Data

```bash
cd src
python download_data.py
```

This downloads Alice's Adventures in Wonderland from Project Gutenberg.

### Option 3: Use the Model Programmatically

```python
from ngram_model import TrigramModel

# Create and train the model
model = TrigramModel()
with open('data/alice_in_wonderland.txt', 'r', encoding='utf-8') as f:
    text = f.read()
model.fit(text)

# Generate new text
generated_text = model.generate(max_length=50)
print(generated_text)
```

### Running Tests

```bash
cd ml-assignment
pytest tests/test_ngram.py -v
```

## Implementation Features

- **Text Cleaning**: Converts to lowercase, removes special characters, normalizes whitespace
- **Tokenization**: Splits text into words while preserving sentence boundaries
- **Padding**: Adds start/end tokens to handle sentence boundaries
- **Trigram Counting**: Uses nested dictionaries for efficient storage
- **Probabilistic Generation**: Samples next word based on probability distribution (not just most likely)
- **Unknown Word Handling**: Maintains vocabulary for robust text processing

## Design Choices

See `evaluation.md` for detailed documentation of design decisions.
