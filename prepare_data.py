"""Download a small starter text (Tiny Shakespeare, ~1 MB) to data/input.txt.

You can replace data/input.txt with any text file you like.
"""
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
dest = Path(__file__).parent / "data" / "input.txt"
dest.parent.mkdir(exist_ok=True)
if dest.exists():
    print(f"{dest} already exists, leaving it alone.")
else:
    urllib.request.urlretrieve(URL, dest)
    print(f"Saved {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
