import torch
from torch import nn
from training.tokenizer import VOCAB


class LanguageModel(nn.Module):
    """Single recurrent layer; optional training-only dropout and learned embedding.

    Defaults preserve the original checkpoint keys and one-hot computation.
    An embedding can be folded into GRU input weights at export time.
    """
    def __init__(self, hidden=64, architecture="gru", embedding=0, dropout=0.0):
        super().__init__()
        if architecture not in ("gru", "lstm"):
            raise ValueError("architecture must be gru or lstm")
        self.hidden = hidden
        self.architecture = architecture
        self.embedding = nn.Embedding(VOCAB, embedding) if embedding else None
        self.input_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)
        cell = nn.GRU if architecture == "gru" else nn.LSTM
        self.rnn = cell(embedding or VOCAB, hidden, batch_first=True)
        self.head = nn.Linear(hidden, VOCAB)

    def forward(self, tokens, state=None):
        x = self.embedding(tokens) if self.embedding is not None else torch.nn.functional.one_hot(tokens, VOCAB).float()
        y, state = self.rnn(self.input_dropout(x), state)
        return self.head(self.output_dropout(y)), state
