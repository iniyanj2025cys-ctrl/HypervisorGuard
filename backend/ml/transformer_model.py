import torch
from torch import nn

class PositionalEncoding(nn.Module):
    def __init__(self, dim, max_len=4096):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2) * (-torch.log(torch.tensor(10000.0)) / dim))
        pe = torch.zeros(max_len, 1, dim)
        pe[:, 0, 0::2] = torch.sin(pos * div)
        pe[:, 0, 1::2] = torch.cos(pos * div[:pe[:, 0, 1::2].shape[-1]])
        self.register_buffer("pe", pe)
    def forward(self, x):
        return x + self.pe[:x.size(0)]

class TransformerAutoencoder(nn.Module):
    def __init__(self, input_dim=11, d_model=128, nhead=8, layers=4, dropout=.1):
        super().__init__()
        self.embedding = nn.Linear(input_dim, d_model)
        self.position = PositionalEncoding(d_model)
        block = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=d_model*4,
            dropout=dropout, batch_first=False, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(block, num_layers=layers, enable_nested_tensor=False)
        self.decoder = nn.Linear(d_model, input_dim)
    def forward(self, x):
        # x: batch, sequence, features
        z = self.embedding(x).transpose(0, 1)
        z = self.encoder(self.position(z)).transpose(0, 1)
        return self.decoder(z)
