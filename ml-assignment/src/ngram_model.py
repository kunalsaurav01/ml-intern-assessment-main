import random
from collections import defaultdict
from utils import clean_text, tokenize, add_padding

class TrigramModel:
    def __init__(self):
        """
        Initializes the TrigramModel.

        Data Structure:
        - trigram_counts: Nested dictionary storing counts for each trigram
          Format: {(w1, w2): {w3: count}}
        - context_counts: Dictionary storing total counts for each context (w1, w2)
          Format: {(w1, w2): total_count}
        """
        # Nested dictionary to store trigram counts
        # Structure: {(word1, word2): {word3: count}}
        self.trigram_counts = defaultdict(lambda: defaultdict(int))

        # Dictionary to store total counts for each context (for probability calculation)
        self.context_counts = defaultdict(int)

        # Special tokens
        self.start_token = '<START>'
        self.end_token = '<END>'
        self.unknown_token = '<UNK>'

        # Store vocabulary for unknown word handling
        self.vocabulary = set()

        # N-gram size (3 for trigrams)
        self.n = 3

    def fit(self, text):
        """
        Trains the trigram model on the given text.

        Args:
            text (str): The text to train the model on.

        Training Process:
        1. Clean the text (lowercase, remove special chars)
        2. Tokenize into words
        3. Add padding tokens for sentence boundaries
        4. Count all trigrams
        5. Build vocabulary for unknown word handling
        """
        # Handle empty text
        if not text or not text.strip():
            return

        # Step 1: Clean the text
        cleaned_text = clean_text(text)

        # Step 2: Tokenize the text
        tokens = tokenize(cleaned_text)

        # Handle very short text
        if len(tokens) < self.n - 1:
            # For very short text, still build vocabulary
            self.vocabulary.update(tokens)
            return

        # Step 3: Add padding tokens
        padded_tokens = add_padding(tokens, n=self.n,
                                   start_token=self.start_token,
                                   end_token=self.end_token)

        # Build vocabulary (excluding special tokens for cleaner vocab)
        self.vocabulary.update([t for t in tokens if t not in [self.start_token, self.end_token]])

        # Step 4: Count trigrams
        # For trigrams (n=3), we look at sequences of 3 words
        for i in range(len(padded_tokens) - self.n + 1):
            # Get the trigram: (word_i, word_i+1, word_i+2)
            w1, w2, w3 = padded_tokens[i], padded_tokens[i+1], padded_tokens[i+2]

            # Context is (w1, w2), and we're counting how often w3 follows
            context = (w1, w2)

            # Increment the count for this trigram
            self.trigram_counts[context][w3] += 1

            # Increment the total count for this context
            self.context_counts[context] += 1

    def generate(self, max_length=50):
        """
        Generates new text using the trained trigram model.

        Args:
            max_length (int): The maximum length of the generated text (in words).

        Returns:
            str: The generated text.

        Algorithm:
        1. Start with two start tokens as initial context
        2. For each position, look up the context in trigram_counts
        3. Convert counts to probabilities
        4. Probabilistically sample the next word
        5. Update context and continue until end token or max_length
        """
        # Handle case where model hasn't been trained
        if not self.trigram_counts:
            return ""

        # Step 1: Initialize with start tokens
        current_context = [self.start_token, self.start_token]
        generated_words = []

        # Step 2: Generate words one at a time
        for _ in range(max_length):
            # Get the current context as a tuple
            context = tuple(current_context)

            # Check if we have seen this context during training
            if context not in self.trigram_counts:
                # If context is unknown, stop generation
                break

            # Get all possible next words and their counts
            next_word_counts = self.trigram_counts[context]

            # Step 3: Convert counts to probabilities
            words = list(next_word_counts.keys())
            counts = list(next_word_counts.values())

            # Calculate probabilities (normalized counts)
            total_count = sum(counts)
            probabilities = [count / total_count for count in counts]

            # Step 4: Probabilistically sample the next word
            # Use random.choices which samples according to weights (probabilities)
            next_word = random.choices(words, weights=probabilities, k=1)[0]

            # If we hit the end token, stop generation
            if next_word == self.end_token:
                break

            # Add the generated word to our output
            generated_words.append(next_word)

            # Step 5: Update the context for the next iteration
            # Slide the window: remove the first word, add the new word
            current_context = [current_context[1], next_word]

        # Join the generated words into a sentence
        # Handle punctuation by not adding space before it
        result = []
        for word in generated_words:
            if word in ['.', '!', '?', ',', ';', ':']:
                # Append punctuation directly to last word
                if result:
                    result[-1] += word
            else:
                result.append(word)

        return ' '.join(result)
