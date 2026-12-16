# Building a small language model from scratch

I’m building a small language model (SLM) from scratch to see how much I can get it to learn from a thousand words on my CPU. I want to be able to follow every parameter update, so I wrote both the forward and backward passes in NumPy.

## Where the parameters go

With the 71 characters in `sample.txt`, the model has **18,880 trainable parameters**. The feedforward network accounts for 8,192 of them.

The model takes up to 64 characters at a time. It adds learned positional embeddings to 32-dimensional character embeddings, then passes them through one decoder block with a single causal attention head and a 32 → 128 → 32 feedforward network with tanh. Both have residual connections.

## Training

I’m starting with the introduction to [my paper on spectral sirens](https://arxiv.org/abs/2410.07416). I hold out the last 10% to see when the model starts overfitting.

Each run starts from random weights and uses 10,000 Adam updates with 16 sequences per batch and a learning rate of 0.003. I sample from the weights with the lowest validation loss.

```sh
python -m pip install numpy matplotlib
python transformer.py
```
