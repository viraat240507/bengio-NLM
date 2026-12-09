import torch
import torch.nn as nn

class NeuralLM(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, context_size: int, hidden_dim: int):
        super().__init__()

        self.vocab_size=vocab_size
        self.embedding_dim=embedding_dim
        self.context_size=context_size
        self.hidden_dim=hidden_dim

        self.input_dim=self.embedding_dim*self.context_size # input_dim=m*(n-1), the dimension for concatenated vector embedding

        # create a matrix to store the embeddings for all words in the vocabulary
        self.embedding=nn.Embedding(self.vocab_size, self.embedding_dim)

        # create the path A
        self.path_A=nn.Linear(self.input_dim, self.vocab_size, bias=False) # bias is set to False since we are going to manually add a separate bias b at the end

        # create the path B
        self.path_B_hidden=nn.Linear(self.input_dim, self.hidden_dim) # note that we have not yet added tanh activation for d+Hx, we have only calculated d+Hx here using nn.Linear
        self.path_B_output=nn.Linear(self.hidden_dim,self.vocab_size,bias=False)

        # create the overall output bias b
        self.output_bias=nn.Parameter(torch.zeros(self.vocab_size))

    def forward(self, context_ids: torch.Tensor):
        # look up to the word embeddings of all the (n-1) context words
        embeddings=self.embedding(context_ids)

        # concatenate the context word embeddings
        x=embeddings.reshape(embeddings.shape[0],-1)

        # path A
        path_A=self.path_A(x)

        # path B
        hidden=torch.tanh(self.path_B_hidden(x))
        path_B=self.path_B_output(hidden)

        # combine path A and path B
        logits=self.output_bias+path_A+path_B

        return {
            "logits": logits,
            "path_A": path_A,
            "path_B": path_B,
            "hidden": hidden,
        }
    
    def fit(self, 
            context_ids: torch.Tensor,
            epochs: int,
            targets: torch.Tensor,
            optimizer: torch.optim.Optimizer)->None:

        # defining the loss function (Cross-Entropy for softmax)
        loss_function=nn.CrossEntropyLoss()

        loss_history:list[float]=[]

        for epoch in range(epochs):

            # calculate logits from the forward pass function
            forward_outputs=self.forward(context_ids=context_ids)
            logits=forward_outputs["logits"]

            # calculate and store the loss using logits and targets
            loss=loss_function(logits,targets)
            loss_history.append(loss)

            # clear the previously accumulated gradients-necessary when using PyTorch
            optimizer.zero_grad()

            # calculate gradients for all learnable parameters using loss.backward()
            loss.backward()

            # update the parameters now
            optimizer.step()

        return loss_history