## Bengio Neural Probabilistic Language Model

Implementation of the Neural Probabilistic Language Model proposed by Yoshua Bengio et al. in the 2003 paper - A Neural Probabilistic Language Model.

This project contains implementation of the architecture using PyTorch, and understanding the contributions of the linear and non-linear pathways of the architecture through experiments.

## Model Architecture

The model implements: 

$$
y = b + Wx + U\tanh(d+Hx)
$$

The implementation consists of: 
- Trainable word embeddings.
- A linear pathway (Path A).
- A non-linear pathway (Path B) consisting of tanh introducing the non-linearity.

## References

Bengio et al. (2003), [A Neural Probabilistic Language Model](https://www.jmlr.org/papers/v3/bengio03a.html).
