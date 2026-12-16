from pathlib import Path
import numpy as np

seed = 7236
context_length = 32
batch_size = 16


def encode(text, stoi):
    """Convert characters to indices without silently dropping unknowns."""
    unknown = sorted(set(text) - stoi.keys())
    if unknown:
        raise ValueError(f"Characters outside the vocabulary: {unknown!r}")
    return np.array([stoi[c] for c in text], dtype=int)


def decode(tokens, chars):
    return ''.join(chars[i] for i in tokens)


def get_batch(data, rng):
    """Draw windows of T + 1 characters from one split only."""
    starts = rng.integers(len(data) - context_length, size=batch_size)
    windows = data[starts[:, None] + np.arange(context_length + 1)]
    return windows[:, :-1], windows[:, 1:]


text = Path(__file__).with_name('sample.txt').read_text(encoding='utf-8')
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
data = encode(text, stoi)
assert decode(data, chars) == text
split = int(0.9 * len(data))
train_data, val_data = data[:split], data[split:]
rng = np.random.default_rng(seed)
x, y = get_batch(train_data, rng)
print(decode(x[0], chars))
print(decode(y[0], chars))
