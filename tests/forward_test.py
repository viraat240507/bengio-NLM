import torch
from src.model import NeuralLM

# assign the model parameters
vocab_size=6
embedding_dim=4
context_size=2
hidden_dim=8

model=NeuralLM(vocab_size=vocab_size, 
               embedding_dim=embedding_dim,
               context_size=context_size,
               hidden_dim=hidden_dim)

# consider four examples, each having two context words
X=torch.tensor([
    [0,2], [0,3], [1,2], [1,3]
])

#forward pass
outputs=model.forward(context_ids=X)

print(f"Logits: {outputs["logits"].shape}")
print(f"Path A: {outputs["path_A"].shape}")
print(f"Path B: {outputs["path_B"].shape}")
print(f"Hidden: {outputs["hidden"].shape}")

# Shape verification
assert outputs["logits"].shape==(4,6)
assert outputs["path_A"].shape==(4,6)
assert outputs["path_B"].shape==(4,6)
assert outputs["hidden"].shape==(4,8)

print("\nCongratulations!!!")