from ngram_model import TrigramModel
import os

def main():
    # Create a new TrigramModel
    model = TrigramModel()

    # Determine data path relative to script location
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, "..", "data")

    # Try to use Alice in Wonderland if available, otherwise use example corpus
    alice_path = os.path.join(data_dir, "alice_in_wonderland.txt")
    example_path = os.path.join(data_dir, "example_corpus.txt")

    if os.path.exists(alice_path):
        print("Training model on Alice's Adventures in Wonderland...")
        with open(alice_path, "r", encoding="utf-8") as f:
            text = f.read()
        corpus_name = "Alice in Wonderland"
    elif os.path.exists(example_path):
        print("Training model on example corpus...")
        with open(example_path, "r", encoding="utf-8") as f:
            text = f.read()
        corpus_name = "Example Corpus"
    else:
        print("No training data found!")
        return

    # Train the model
    model.fit(text)
    print(f"Model trained on {corpus_name}!\n")

    # Generate multiple samples to show variation
    print("=" * 60)
    for i in range(3):
        generated_text = model.generate(max_length=30)
        print(f"Sample {i+1}:")
        print(generated_text)
        print("=" * 60)

if __name__ == "__main__":
    main()
