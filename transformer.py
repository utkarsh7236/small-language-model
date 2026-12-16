from pathlib import Path
import numpy as np

seed = 7236
context_length = 32
embedding_dim = 32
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


def initialize_parameters(rng, vocab_size, T, d):
    """Initialize embeddings and scale linear maps by inverse sqrt(fan-in)."""
    def matrix(m, n):
        return rng.standard_normal((m, n)) / np.sqrt(m)

    return dict(E=rng.normal(0, 0.2, (vocab_size, d)),
                P=rng.normal(0, 0.02, (T, d)),
                W_out=matrix(d, vocab_size))


def softmax(x):
    z = np.exp(x - x.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


def forward(tokens, p):
    """Return logits and intermediate arrays needed for the chain rule.

    Parameters
    ----------
    tokens : integer array, shape (B, T)
        Each row is a sequence ordered from past to future.
    p : dict
        Embeddings and weight matrices.
    """
    T = tokens.shape[1]
    x = p['E'][tokens] + p['P'][:T]  # (B, T, d)
    return x @ p['W_out'], (tokens, x)


text = Path(__file__).with_name('sample.txt').read_text(encoding='utf-8')
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
data = encode(text, stoi)
assert decode(data, chars) == text
split = int(0.9 * len(data))
train_data, val_data = data[:split], data[split:]
rng = np.random.default_rng(seed)
x, y = get_batch(train_data, rng)
p = initialize_parameters(rng, len(chars), context_length, embedding_dim)
logits, _ = forward(x, p)
probs = softmax(logits)
print(decode(x[0], chars))
print(decode(probs[0].argmax(axis=1), chars))
