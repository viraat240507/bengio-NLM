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

# Non-Linearity created by tanh:
- The function tanh changes values rapidly when input is near 0, but grows slowly when values become larger. This is already an advantage over linear function.
- tanh is non-linear, i.e. $$ tanh(a)+tanh(b)!=tanh(a+b) $$
- All these effects due to tanh enable it to learn the relationships between the $$ n-1 $$ context words instead of independent contributions like the linear path.

## References

Bengio et al. (2003), [A Neural Probabilistic Language Model](https://www.jmlr.org/papers/v3/bengio03a.html).
