## Bengio Neural Probabilistic Language Model - Experimental Results
# 1. Objective:
- Investigate the contributions of the linear pathway A and non-linear pathway B in Bengio's 2003 Neural Probabibilistic Language Model.
- This experiment uses a Synthetic XOR like dataset to specially test the cases where either individually, path A or path B fail.
- The number of context words used in this experiment (n-1) are 2 only.

# 2. Dataset
Context Word 1          Context Word 2          Target Word(Expected)
very                    good                    1
very                    bad                     0
not                     good                    0
not                     bad                     1

# 3. Experimental Setup
- Embedding dimension: 10
- Hidden dimension: 20
- Optimizer: Adam
- Learning Rate: 0.01
- Random Seed: 42

# 4. Experiment 1: Complete Model (Path A and Path B both present)

Results: 
- Initial Loss: 1.3584034442901611
- Final Loss: 0.009047076106071472
- Predicted Words: ['1', '0', '0', '1'] 

Observation:
The model was able to learn the XOR-like relationship and predicted the expected outputs for each combination of context words.

# 5. Experiment 2: Remove Path B, only Path A present

Results: 
- Initial Loss: 1.4806149005889893
- Final Loss: 0.6956441402435303
- Predicted Words: ['1', '0', '1', '1'] 

Observation:
- The model could only correctly predict 3 out of the 4 training examples.
- the model incorrectly classified not good as 1, although the expected output was 0.
- The model failed to capture the XOR-like relationship between all 4 combinations of the words, proving the limitations of using a linear transform only, which independently adds the effect of each context word instead of their combined impact.
- This could have happened because since very+good produced 1, each of very and good produced high values.
- Similarly, since very+bad produced 0, bad must have a large negative value to pull the total down.
- Now, for not+bad to produce 1, not has raised its value since bad was already quite low.
- Due to this mixup, the not+good combination ended up producing a large value instead of a small value, this outputting 1 instead of 0.

# 6. Experiment 1: Remove path A, only path B present

Results: 
- Initial Loss: 1.6529343128204346
- Final Loss: 0.01965191774070263
- Predicted Words: ['1', '0', '0', '1']

Observation:
- The model was able to learn the XOR-like relationship and predicted the expected outputs for each combination of context words.
- The initial and final losses turned out to be higher as compared to the case of Experiment 1, where both pathways were present.