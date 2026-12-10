# Bengio Neural Probabilistic Language Model - Penn Treebank Dataset Experimental Results
## 1. Objective:
- Investigate the Perplexity and Loss when the model is evaluated upon Validation and Test datasets of the Penn Treebank dataset.
- For these set of experiments, the model now uses Mini-Batch Gradient descent, taking into account the large number of training examples (and the number of validation, test examples) from the Penn Treebank dataset.

## 2. Training Configuration:
- Dataset: Penn Treebank (PTB)
- Context Size (n-1): 2
- Embedding Dimension: 50
- Hidden Dimension: 100
- Optimizer: Adam
- Learning Rate: 0.001

## 3. Experiment 1: Evaluate the Model on the Validation dataset


### Results:
| Epochs | Training Loss | Validation Loss | Validation Perplexity |
|:---:|:---------------:|:---------------:|:---------------:|
| 5 | 4.775852120448628 | 5.4499292328043 | 232.74169921875 |
| 10 | 4.40164268997791 | 5.515776151364664 | 248.5828399658203 |
| 25 | 3.9156978760039176 | 5.81249814907369 | 334.4535827636719 |
| 50 | 3.641801513615964 | 6.178873951341501 | 482.44842529296875 |

<br>

### Plots:

#### a. Training vs Validation Loss

<img src="../results/loss_curve.png" width="800">

#### b. Validation Perplexity

<img src="../results/perplexity_curve.png" width="800">

### Observations:
As training progressed, training loss continued to decrease while validation loss and validation perplexity increased, indicating Overfitting.