import torch
import torch.nn as nn
from src.ptb_data import X_train, Y_train, X_valid, Y_valid, X_test, Y_test, word2idx, idx2word
from torch.utils.data import DataLoader, TensorDataset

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
            epochs: int,
            optimizer: torch.optim.Optimizer)->list[float]:

        # defining the loss function (Cross-Entropy for softmax)
        loss_function=nn.CrossEntropyLoss()

        # creating loss_history as an empty list for storing the loss history
        loss_history:list[float]=[]

        # stitching the training dataset using TensorDataset class of PyTorch, which binds the context and target tensors at the corresponding indices. Hence, if we access train_dataset[0], we get the context words and the target together
        train_dataset=TensorDataset(X_train, Y_train)

        # using the DataLoader class of PyTorch for Batch Gradient Descent, which creates batches automatically as per the provided arguments to it
        train_loader=DataLoader(
            train_dataset,
            batch_size=256,
            shuffle=True
        )

        for epoch in range(epochs):
            total_loss=0.0
            total_examples=0

            for context_batch, batch_target in train_loader:

                batch_size=context_batch.shape[0]
                # increment the total number of examples seen in this epoch until now
                total_examples+=batch_size

                # calculate logits from the forward pass function
                forward_outputs=self.forward(context_ids=context_batch)
                logits=forward_outputs["logits"]

                # calculate and store the loss using logits and targets
                loss=loss_function(logits,batch_target)

                # increment the total loss for this epoch seen until now
                total_loss+=loss.item()*batch_size

                # clear the previously accumulated gradients-necessary when using PyTorch
                optimizer.zero_grad()

                # calculate gradients for all learnable parameters using loss.backward()
                loss.backward()

                # update the parameters now
                optimizer.step()

            # calculate the mean for the total loss for this epoch
            epoch_loss=total_loss/total_examples
            loss_history.append(epoch_loss)

        return loss_history

    # function for testing with test and validation datasets
    def eval(self, X:torch.Tensor, Y:torch.Tensor, batch_size:int)->float:
        self.eval()
        device=next(self.parameters()).device

        # define the loss function once again
        loss_function=nn.functional.CrossEntropyLoss()

        # stitch the dataset again using TensorDataset
        dataset=TensorDataset(X,Y)

        # create the data loader
        loader=DataLoader(dataset, batch_size=batch_size)

        total_loss=0.0
        total_examples=0

        # since we do not need to calcualte gradients here, we use torch.no_grad()
        with torch.no_grad():
            for context_batch, batch_target in loader:
                context_batch=context_batch.to(device)
                batch_target=batch_target.to(device)

                forward_outputs=self.forward(context_batch)
                logits=forward_outputs["logits"]

                batch_loss=loss_function(logits,batch_target)

                current_batch_size=context_batch.shape[0]
                total_loss+=batch_loss.item()*current_batch_size
                total_examples+=current_batch_size

        return total_loss/total_examples