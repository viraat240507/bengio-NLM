from pathlib import Path
import torch
from collections import Counter

# create the directory path for the ptb data
data_path=Path(__file__).parent.parent/"data"/"ptb"

# create the function to split the file into sentences
def read_data(filename:str)->list[list[str]]:
    with open(data_path/filename, "r") as file:
        sentences=[line.strip().split() for line in file]

    return sentences

train_sentences=read_data("ptb.train.txt")
valid_sentences=read_data("ptb.valid.txt")
test_sentences=read_data("ptb.test.txt")

# now we need to map each unique word to its index. For this, we first count the frequencies of each word in training data, and then create a mapping
word_counts=Counter(word 
                    for sentences in train_sentences 
                    for word in sentences)
# counter returns a dictionary, where the keys are the unique words and the values are their frequencies

# now, make a vocabulary of all unique words, including <unk>. We deliberately place <unk> at index 0 for convenience
vocab=["<unk>"]+sorted(word for word in word_counts if word!="<unk>")

# create word2idx and idx2word mappings
word2idx={word:idx for idx,word in enumerate(vocab)}
idx2word={idx:word for idx,word in enumerate(vocab)}

# now convert the words into their indices in their corresponding sentences
def encode_sentences(sentences:list[list[str]])->list[list[int]]:
    return [[word2idx.get(word,word2idx["<unk>"]) for word in sentence] for sentence in sentences]
    # extract the index of the word from the word2idx if present, and if not, then the default index is the index of "<unk>", which is 0 for us

train_ids=encode_sentences(train_sentences)
valid_ids=encode_sentences(valid_sentences)
test_ids=encode_sentences(test_sentences)

def create_examples(encoded_sentences: list[list[int]], context_size:int)->tuple[torch.Tensor, torch.Tensor]:
# note that context size=n-1. Hence, for a sentence length of L and context size C, we shall have L-C examples
    X,Y=[],[]

    for sentence in encoded_sentences:
        L,C=len(sentence), context_size

        for i in range(L-C):
            X.append(sentence[i:i+C])
            Y.append(sentence[i+C])

    # convert X and Y into PyTorch tensors
    X=torch.tensor(X,dtype=torch.long)
    Y=torch.tensor(Y,dtype=torch.long)
    return X,Y

# create the context-target pairs for train, test, validation datasets
X_train,Y_train=create_examples(encoded_sentences=train_ids,context_size=2)
X_valid,Y_valid=create_examples(encoded_sentences=valid_ids,context_size=2)
X_test,Y_test=create_examples(encoded_sentences=test_ids,context_size=2)