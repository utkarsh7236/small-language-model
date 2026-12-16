# A small language model

I wanted to understand how a Transformer learns to predict the next character, so I kept the whole model in one Python file. It has a single decoder block with one attention head. The forward pass and all the gradients are written out in NumPy.

For training data, I used the introduction to [my paper on spectral sirens](https://arxiv.org/abs/2410.07416), with the citations removed. It's about a thousand words, so expect some familiar phrases and a fair bit of gibberish.

## Running it

```sh
python -m pip install numpy matplotlib
python transformer.py
```

The script checks the gradients and causal mask, trains from scratch, then prints samples at three temperatures and saves the loss curves to `loss.png`.

To try your own text, set `text_file` near the top of `transformer.py` to the path of a UTF-8 file. The default is `sample.txt`.

I use `./run.sh` locally. It assumes a Conda environment named `desi`.
