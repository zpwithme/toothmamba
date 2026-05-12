from torch import nn
import torch
import math
from functools import partial

class FeedForwardBlock(nn.Module):
    
    def __init__(self, d_model: int, d_ff: int, dropout :float) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)
        
    def forward(self, x):
        return self.linear2(self.dropout(torch.relu(self.linear1(x))))
    
    
class MultiheadSelfAttention(nn.Module):
    
    def __init__(self, d_model: int, h:int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.h = h
        self.dropout = nn.Dropout(dropout)
        self.d_h = d_model // h 
        
        assert d_model % h == 0, "d_model must be divided by head"
        
        self.d_att = self.d_model // h 
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        
        self.w_o = nn.Linear(d_model, d_model)

    @staticmethod
    def attention(query, key, value, mask, dropout):
        d_h = query.shape[-1]
        atten_score = (query @ key.transpose(-2, -1)) / math.sqrt(d_h)
        
        if mask is not None:
            atten_score.masked_fill_(mask == 0, -1e10)
        
        atten_score = atten_score.softmax(dim = -1)
        if dropout is not None:
            atten_score = dropout(atten_score)
        
        return(atten_score @ value), atten_score    
        
        
    def forward(self, x, mask = None):
        query = self.w_q(x)
        key = self.w_k(x)
        value = self.w_v(x)
        
        B, L, C = query.shape
        
        query = query.view(B, L, self.h, self.d_h).transpose(1,2)
        key = key.view(B, L, self.h, self.d_h).transpose(1,2)
        value = value.view(B, L, self.h, self.d_h).transpose(1,2)
        
        x, atten_weight = MultiheadSelfAttention.attention(query, key, value, mask, self.dropout)
        
        x = x.transpose(1,2).contiguous().view(B,L,C)
        
        return x
        
        
class ResidualConnettion(nn.Module):
    def __init__(self, d_model: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, x, sublayer):

        return x + self.dropout(sublayer(self.norm(x)))
    
class AttentionBLock(nn.Module):
    def __init__(self, d_model:int, attentionblock: MultiheadSelfAttention, feed_forward: FeedForwardBlock, dropout: float):
        super().__init__()
        
        self.dropout = nn.Dropout(dropout)
        self.attention_block = attentionblock
        self.feeforward = feed_forward
        self.ResidualBlock = nn.ModuleList([ResidualConnettion(d_model, dropout) for _ in range(2)])
        
    def forward(self, x, mask):
        x = self.ResidualBlock[0](x, lambda x: self.attention_block(x, mask))
        x = self.ResidualBlock[1](x, self.feeforward)
        return x
    
class FinalToothAtten(nn.Module):
    
    def __init__(self, d_model: int, layers: int, h:int, d_ff: int, dropout: float):
        super().__init__()
        self.layers = layers
        self.norm = nn.LayerNorm(d_model)
        
        self.transformer_blocks = []
        for i in range(layers):
            attention = MultiheadSelfAttention(d_model, h, dropout)
            feedforward = FeedForwardBlock(d_model, d_ff, dropout)
            attentionblock = AttentionBLock(d_model, attention, feedforward, dropout)
            self.transformer_blocks.append(attentionblock)
        self.transformer_blocks = nn.ModuleList(self.transformer_blocks)   
        
        
    def forward(self, x, mask = None):
        for block in self.transformer_blocks:
            x = block(x, mask)
        return(self.norm(x))

if __name__ == "__main__":
    tran = FinalToothAtten(d_model=512 , layers=4, h=8, d_ff=1024, dropout=0.1)
    input = torch.randn(2,24,512)
    output = tran(input,mask = None)
    print(output.shape)