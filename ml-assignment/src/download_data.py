"""
Script to download training data from Project Gutenberg.
Downloads Alice's Adventures in Wonderland by Lewis Carroll.
"""
import urllib.request
import os

def download_alice_in_wonderland():
    """Download Alice's Adventures in Wonderland from Project Gutenberg."""
    url = "https://www.gutenberg.org/files/11/11-0.txt"
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(data_dir, exist_ok=True)

    output_path = os.path.join(data_dir, "alice_in_wonderland.txt")

    print(f"Downloading Alice's Adventures in Wonderland from {url}...")
    try:
        urllib.request.urlretrieve(url, output_path)
        print(f"Successfully downloaded to {output_path}")
        return output_path
    except Exception as e:
        print(f"Error downloading: {e}")
        return None

if __name__ == "__main__":
    download_alice_in_wonderland()
