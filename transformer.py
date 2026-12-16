from pathlib import Path
import numpy as np


def encode(text, stoi):
    """Convert characters to indices without silently dropping unknowns."""
    unknown = sorted(set(text) - stoi.keys())
    if unknown:
        raise ValueError(f"Characters outside the vocabulary: {unknown!r}")
    return np.array([stoi[c] for c in text], dtype=int)


def decode(tokens, chars):
    return ''.join(chars[i] for i in tokens)


text = Path(__file__).with_name('sample.txt').read_text(encoding='utf-8')
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
data = encode(text, stoi)
assert decode(data, chars) == text
print(data[:50])
