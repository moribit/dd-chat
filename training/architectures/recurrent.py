import torch
from torch import nn
from training.tokenizer import VOCAB
class LanguageModel(nn.Module):
    def __init__(self, hidden=64, architecture="gru"):
        super().__init__()
        self.hidden = hidden
        self.architecture = architecture
        cell = nn.GRU if architecture == "gru" else nn.LSTM
        self.rnn = cell(VOCAB, hidden, batch_first=True)
        self.head = nn.Linear(hidden, VOCAB)
    def forward(self, tokens, state=None):
        x = torch.nn.functional.one_hot(tokens, VOCAB).float()
        y, state = self.rnn(x, state)
        return self.head(y), state
