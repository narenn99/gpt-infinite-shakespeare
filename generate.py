import torch, torch.nn as nn
from torch.nn import functional as F

batch_size,block_size,n_embd,n_head,n_layer,dropout = 32,256,384,6,6,0.2
device = 'cuda'

with open('input.txt','r') as f: text=f.read()
chars=sorted(list(set(text)))
vocab_size=len(chars)
stoi={ch:i for i,ch in enumerate(chars)}
itos={i:ch for i,ch in enumerate(chars)}
decode=lambda l:''.join([itos[i] for i in l])

class Head(nn.Module):
    def __init__(self,hs):
        super().__init__()
        self.key=nn.Linear(n_embd,hs,bias=False)
        self.query=nn.Linear(n_embd,hs,bias=False)
        self.value=nn.Linear(n_embd,hs,bias=False)
        self.register_buffer('tril',torch.tril(torch.ones(block_size,block_size)))
        self.dropout=nn.Dropout(dropout)
    def forward(self,x):
        B,T,C=x.shape
        k,q=self.key(x),self.query(x)
        wei=q@k.transpose(-2,-1)*(C**-0.5)
        wei=wei.masked_fill(self.tril[:T,:T]==0,float('-inf'))
        wei=self.dropout(F.softmax(wei,dim=-1))
        return wei@self.value(x)

class MultiHeadAttention(nn.Module):
    def __init__(self,nh,hs):
        super().__init__()
        self.heads=nn.ModuleList([Head(hs) for _ in range(nh)])
        self.proj=nn.Linear(n_embd,n_embd)
        self.dropout=nn.Dropout(dropout)
    def forward(self,x):
        return self.dropout(self.proj(torch.cat([h(x) for h in self.heads],dim=-1)))

class FeedForward(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(n,4*n),nn.ReLU(),nn.Linear(4*n,n),nn.Dropout(dropout))
    def forward(self,x): return self.net(x)

class Block(nn.Module):
    def __init__(self,n,nh):
        super().__init__()
        self.ln1,self.ln2=nn.LayerNorm(n),nn.LayerNorm(n)
        self.sa=MultiHeadAttention(nh,n//nh)
        self.ffwd=FeedForward(n)
    def forward(self,x):
        x=x+self.sa(self.ln1(x))
        x=x+self.ffwd(self.ln2(x))
        return x

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.te=nn.Embedding(vocab_size,n_embd)
        self.pe=nn.Embedding(block_size,n_embd)
        self.blocks=nn.Sequential(*[Block(n_embd,n_head) for _ in range(n_layer)])
        self.ln_f=nn.LayerNorm(n_embd)
        self.lm_head=nn.Linear(n_embd,vocab_size)
    def forward(self,idx,targets=None):
        B,T=idx.shape
        x=self.te(idx)+self.pe(torch.arange(T,device=device))
        x=self.lm_head(self.ln_f(self.blocks(x)))
        if targets is None: return x,None
        B,T,C=x.shape
        return x,F.cross_entropy(x.view(B*T,C),targets.view(B*T))

# Load saved model
model=GPT().to(device)
model.load_state_dict(torch.load('gpt_shakespeare.pt'))
model.eval()
print('Model loaded from checkpoint!')

# Generate 10k tokens
idx=torch.zeros((1,1),dtype=torch.long,device=device)
with torch.no_grad():
    for i in range(10000):
        logits,_=model(idx[:,-block_size:])
        probs=F.softmax(logits[:,-1,:],dim=-1)
        idx=torch.cat([idx,torch.multinomial(probs,1)],dim=1)
        print(decode([idx[0,-1].item()]),end='',flush=True)
print()
