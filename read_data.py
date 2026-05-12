import torch
import pytorch_lightning as pl

x = torch.randn(1, 4)
y = torch.randn(2, 4)
x1 = x.repeat(2, 1)
x2 = x.expand(2, -1) + y
print(y)
print(x)
print(x1)
print(x2)

# S = 6
# attn_mask = torch.tril(torch.ones(S, S)).cuda()
# backward_attn_mask = torch.fliplr(attn_mask)
# attn_mask = torch.max(attn_mask, backward_attn_mask)
# attn_mask[S//2:] = torch.flip(attn_mask, dims=[0])[S//2:]
# print(attn_mask)
