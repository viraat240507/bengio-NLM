import torch
import torch.nn as nn
vocab_size=5
embedding_dim=3

embedding_table=nn.Embedding(vocab_size,embedding_dim)

print(f"Embedding table weights: {embedding_table.weight}")
print(f"Embedding table: {embedding_table}")

context_ids=torch.tensor([0,2],dtype=torch.long)

looked_up=embedding_table(context_ids)

print(f"Looked up table: {looked_up}")