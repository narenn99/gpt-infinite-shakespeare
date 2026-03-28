import torch, torch.nn as nn, time, json
from torch.nn import functional as F

# ═══ Hyperparameters ═══
batch_size,block_size,n_embd,n_head,n_layer,dropout = 32,256,384,6,6,0.2
device = 'cuda'
max_iters, eval_interval, eval_iters = 3000, 500, 200

# ═══ Data ═══
with open('input.txt','r') as f: text=f.read()
chars=sorted(list(set(text)))
vocab_size=len(chars)
stoi={ch:i for i,ch in enumerate(chars)}
itos={i:ch for i,ch in enumerate(chars)}
encode=lambda s:[stoi[c] for c in s]
decode=lambda l:''.join([itos[i] for i in l])
data=torch.tensor(encode(text),dtype=torch.long)
n=int(0.9*len(data))
train_data,val_data=data[:n],data[n:]

def get_batch(split):
    d=train_data if split=='train' else val_data
    ix=torch.randint(len(d)-block_size,(batch_size,))
    x=torch.stack([d[i:i+block_size] for i in ix])
    y=torch.stack([d[i+1:i+block_size+1] for i in ix])
    return x.to(device),y.to(device)

# ═══ Model ═══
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

# ═══ Train with timing + loss logging ═══
model=GPT().to(device)
opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
params=sum(p.numel() for p in model.parameters())/1e6
loss_log=[]

print(f"Training {params:.2f}M params on {device}...")
start_time=time.time()

for i in range(max_iters):
    if i%eval_interval==0:
        model.eval()
        tl,vl=torch.zeros(eval_iters),torch.zeros(eval_iters)
        with torch.no_grad():
            for k in range(eval_iters):
                X,Y=get_batch('train'); _,loss=model(X,Y); tl[k]=loss.item()
                X,Y=get_batch('val');   _,loss=model(X,Y); vl[k]=loss.item()
        entry={'step':i,'train_loss':round(tl.mean().item(),4),'val_loss':round(vl.mean().item(),4)}
        loss_log.append(entry)
        print(f"  Step {i:5d} | train {entry['train_loss']:.4f} | val {entry['val_loss']:.4f}")
        model.train()
    xb,yb=get_batch('train')
    _,loss=model(xb,yb)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()

train_time=time.time()-start_time

# Save checkpoint
torch.save(model.state_dict(),'gpt_shakespeare.pt')

# ═══ Generate 2500 tokens ═══
model.eval()
idx=torch.zeros((1,1),dtype=torch.long,device=device)
with torch.no_grad():
    for _ in range(2500):
        logits,_=model(idx[:,-block_size:])
        probs=F.softmax(logits[:,-1,:],dim=-1)
        idx=torch.cat([idx,torch.multinomial(probs,1)],dim=1)
generated_text=decode(idx[0].tolist())

# ═══ Save everything ═══
results={
    'model':'GPT (Pre-Norm Transformer)',
    'params':f'{params:.2f}M',
    'device':device,
    'gpu':torch.cuda.get_device_name(0),
    'hyperparameters':{
        'batch_size':batch_size,'block_size':block_size,
        'n_embd':n_embd,'n_head':n_head,'n_layer':n_layer,
        'dropout':dropout,'lr':1e-4,'max_iters':max_iters
    },
    'training_time_seconds':round(train_time,2),
    'training_time_readable':f'{int(train_time//60)}m {int(train_time%60)}s',
    'loss_log':loss_log,
    'final_train_loss':loss_log[-1]['train_loss'],
    'final_val_loss':loss_log[-1]['val_loss'],
}

with open('training_results.json','w') as f:
    json.dump(results,f,indent=2)

with open('generated_shakespeare.txt','w') as f:
    f.write(generated_text)

# ═══ Print summary ═══
print(f"""
{'='*60}
  TRAINING COMPLETE
{'='*60}
  Model:          {results['params']} parameters
  GPU:            {results['gpu']}
  Training time:  {results['training_time_readable']}
  Final train:    {results['final_train_loss']}
  Final val:      {results['final_val_loss']}

  Saved:
    gpt_shakespeare.pt        (model checkpoint)
    training_results.json      (losses + config)
    generated_shakespeare.txt  (2500 tokens)
{'='*60}
  SAMPLE OUTPUT (first 500 chars)
{'='*60}
{generated_text[:500]}
""")
