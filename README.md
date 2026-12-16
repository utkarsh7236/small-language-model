# Building a 43K-parameter language model from scratch

I’m building a **43K-parameter, decoder-only Transformer language model** on my CPU to see how much it can learn from three of my papers. I wanted to follow every parameter update, so I wrote the forward and backward passes in NumPy.

## The model

It predicts the next character from the previous 10. Each character gets a 64-dimensional embedding and a learned position embedding. A single decoder block combines one causal attention head with a 64 → 128 → 64 feedforward network using tanh. Both have residual connections.

With 77 distinct characters in `sample.txt`, the model has **43,264 trainable parameters**. The attention and feedforward layers each account for 16,384.

## Training

I use about 9,000 words from papers on [spectral sirens](https://arxiv.org/abs/2410.07416), [compact binary classification](https://arxiv.org/abs/2511.19393v2) and [neutron star oscillations](https://arxiv.org/abs/2410.16689). I hold out the last 10% to track overfitting.

Each run starts from random weights and takes 3,000 Adam steps with 8 sequences per batch and a learning rate of 0.002. I use the weights with the lowest validation loss to generate three samples in `results.txt`.

## Next steps

I’ll explore these ideas in a separate repository.

- [ ] Stack multiple decoder blocks, each with its own causal self-attention layer followed by a 64 → 128 → 64 MLP.
- [ ] Add LayerNorm before each attention layer and MLP.
- [ ] Compare validation loss for 1, 2 and 4 blocks using the same training and validation batches.
