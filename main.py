import torch
from src.model import NeuralLM
from src.syn_data import X,Y,vocab,idx2word

embedding_dim=10
context_size=len(X[0])

# create the model
model=NeuralLM(vocab_size=len(vocab), 
               embedding_dim=embedding_dim, 
               context_size=context_size, 
               hidden_dim=context_size*embedding_dim)

# create the optimizer
optimizer=torch.optim.Adam(model.parameters(), lr=0.01)

# call the fit method
logits, loss_history=model.fit(context_ids=X, 
                               epochs=50, 
                               targets=Y, 
                               optimizer=optimizer)

predicted_ids=torch.argmax(logits, dim=1)
predicted_words=[idx2word[idx.item()] for idx in predicted_ids]

print(f"Initial Loss: {loss_history[0]}")
print(f"Final Loss: {loss_history[-1]}")
print(f"Predicted words: {predicted_words}")