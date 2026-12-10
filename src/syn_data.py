import torch

# create a vocabulary of words
vocab=["very", "good", "not", "bad", "1", "0"]

# create a mapping from a word to its associated index word2idx and vice versa (idx2word)
word2idx={word:idx for idx,word in enumerate(vocab)}
idx2word={idx:word for idx,word in enumerate(vocab)}

# examples for training the model
examples=[
    (["very","good"],"1"), (["very","bad"],"0"), (["not","good"],"0"), (["not","bad"],"1"), 
    ]

# now we need to create X (n-1 context word indices for each example) and Y(target word indices for each example)
X,Y=[],[]
for tuple_ in examples:
    X.append([word2idx[word] for word in tuple_[0]])
    Y.append(word2idx[tuple_[1]])

# convert X and Y into PyTorch tensors to be used in model.py
X=torch.tensor(X,dtype=torch.long)
Y=torch.tensor(Y,dtype=torch.long)