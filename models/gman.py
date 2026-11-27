"""PyTorch port of the official GMAN equations (Zheng et al., AAAI 2020).
Reference: models/vendor/gman_reference/original_tensorflow.py (Apache-2.0).
Daily data uses one time slot per day; spatial embeddings use node2vec p=q=1.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

class FC(nn.Module):
    def __init__(self,dims,relu=True,bias=True):
        super().__init__();self.linear=nn.Linear(dims[0],dims[1],bias=bias);self.bn=nn.BatchNorm1d(dims[1],momentum=.1);self.relu=relu
    def forward(self,x):
        x=self.linear(x);shape=x.shape;x=self.bn(x.reshape(-1,shape[-1])).reshape(shape)
        return F.relu(x) if self.relu else x

def mlp(a,b,c):return nn.Sequential(FC([a,b]),FC([b,c],relu=False))

class Attention(nn.Module):
    def __init__(self,dim=64,heads=8,temporal=False):
        super().__init__();self.heads=heads;self.temporal=temporal;self.q=FC([2*dim,dim]);self.k=FC([2*dim,dim]);self.v=FC([2*dim,dim]);self.out=mlp(dim,dim,dim)
    def forward(self,x,ste):
        B,T,N,D=x.shape;h=self.heads;joined=torch.cat([x,ste.expand(B,-1,-1,-1)],-1)
        def split(t):return t.reshape(B,T,N,h,D//h).permute(0,3,2,1,4) if self.temporal else t.reshape(B,T,N,h,D//h).permute(0,3,1,2,4)
        y=F.scaled_dot_product_attention(split(self.q(joined)),split(self.k(joined)),split(self.v(joined)),is_causal=self.temporal)
        y=y.permute(0,3,2,1,4) if self.temporal else y.permute(0,2,3,1,4)
        return self.out(y.reshape(B,T,N,D))

class STBlock(nn.Module):
    def __init__(self,dim=64):
        super().__init__();self.spatial=Attention(dim);self.temporal=Attention(dim,temporal=True);self.sgate=FC([dim,dim],relu=False,bias=False);self.tgate=FC([dim,dim],relu=False);self.out=mlp(dim,dim,dim)
    def forward(self,x,ste):
        s=self.spatial(x,ste);t=self.temporal(x,ste);g=torch.sigmoid(self.sgate(s)+self.tgate(t));return x+self.out(g*s+(1-g)*t)

class GMAN(nn.Module):
    def __init__(self,spatial_embeddings,dim=64):
        super().__init__();self.register_buffer('spatial_embeddings',spatial_embeddings);self.spatial=mlp(dim,dim,dim);self.temporal=mlp(8,dim,dim);self.input=mlp(1,dim,dim);self.encoder=STBlock(dim);self.decoder=STBlock(dim);self.q=FC([dim,dim]);self.k=FC([dim,dim]);self.v=FC([dim,dim]);self.transform=mlp(dim,dim,dim);self.output=nn.Sequential(nn.Dropout(.1),FC([dim,dim]),nn.Dropout(.1),FC([dim,1],relu=False))
    def forward(self,x,weekday):
        B,T,N=x.shape;day=F.one_hot(weekday.long(),7).float();slot=torch.ones(B,T+3,1,device=x.device);temporal=self.temporal(torch.cat([day,slot],-1)[:,:,None,:]);spatial=self.spatial(self.spatial_embeddings[None,None,:,:]);ste=temporal+spatial;past=ste[:,:T];future=ste[:,T:];value=self.encoder(self.input(x[:,:,:,None]),past)
        def split(v):return v.reshape(B,v.shape[1],N,8,8).permute(0,3,2,1,4)
        q=split(self.q(future));k=split(self.k(past));v=split(self.v(value));value=F.scaled_dot_product_attention(q,k,v).permute(0,3,2,1,4).reshape(B,3,N,64);value=self.transform(value);return self.output(self.decoder(value,future)).squeeze(-1).transpose(1,2)

def node2vec_embeddings(adjacency,seed=42,dim=64):
    """Weighted node2vec with p=q=1; only static coordinates/graph are used."""
    rng=np.random.default_rng(seed);a=np.asarray(adjacency);N=len(a);pairs=[]
    for node in range(N):
        for _ in range(10):
            walk=[node]
            for j in range(39):
                p=a[walk[-1]].clip(min=0);p=p/p.sum();walk.append(int(rng.choice(N,p=p)))
            for j,center in enumerate(walk):
                for k in range(max(0,j-5),min(len(walk),j+6)):
                    if k!=j:pairs.append((center,walk[k]))
    pairs=torch.tensor(pairs,dtype=torch.long);embedding=nn.Embedding(N,dim);context=nn.Embedding(N,dim);optimizer=torch.optim.Adam([*embedding.parameters(),*context.parameters()],lr=.01)
    for epoch in range(2):
        for lo in range(0,len(pairs),2048):
            batch=pairs[lo:lo+2048];left=embedding(batch[:,0]);pos=context(batch[:,1]);neg=context(torch.randint(N,(len(batch),5)));loss=-(F.logsigmoid((left*pos).sum(-1)).mean()+F.logsigmoid(-torch.einsum('bd,bkd->bk',left,neg)).mean());optimizer.zero_grad();loss.backward();optimizer.step()
    return embedding.weight.detach()
