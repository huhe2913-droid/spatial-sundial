"""Adapters to pinned upstream architectures; shared input [B,100,N], output [B,N,3]."""
from types import SimpleNamespace as NS
import numpy as np
import pandas as pd
import torch
from torch import nn
from .vendor.gptst.stgcn import STGCN
from .vendor.autoformer.model import Model as AutoformerModel
from .gman import GMAN,node2vec_embeddings

class STGCNAdapter(nn.Module):
    def __init__(self,data,input_dim=1):
        super().__init__();A=data.adjacency.numpy();A=(A+A.T)/2;degree=A.sum(1);D=np.diag(1/np.sqrt(np.maximum(degree,1e-8)));L=np.eye(data.N)-D@A@D;scaled=2*L/max(np.linalg.eigvalsh(L).max(),1e-8)-np.eye(data.N);cheb=np.stack([np.eye(data.N),scaled,2*scaled@scaled-np.eye(data.N)]).astype(np.float32)
        args=NS(Ks=3,Kt=3,num_nodes=data.N,G=torch.from_numpy(cheb),blocks1=[64,32,128],drop_prob=0.,outputl_ks=3);self.core=STGCN(args,'cpu',input_dim,1);self.readout=nn.Linear(data.config['lookback'],3)
    def forward(self,x):
        if x.ndim==3:x=x[:,:,:,None]
        y=self.core(x).squeeze(-1).transpose(1,2);return self.readout(y)

class AutoformerAdapter(nn.Module):
    def __init__(self,data):
        super().__init__();self.label_len=50
        self.core=AutoformerModel(NS(seq_len=100,label_len=50,pred_len=3,output_attention=False,moving_avg=25,enc_in=data.N,dec_in=data.N,c_out=data.N,d_model=64,embed='timeF',freq='d',dropout=.1,factor=3,n_heads=4,d_ff=256,e_layers=2,d_layers=1,activation='gelu'))
    def forward(self,x,calendar):
        decoder=torch.cat([x[:,-50:],torch.zeros_like(x[:,:3])],1);out=self.core(x,calendar[:,:100],decoder,calendar[:,-53:]);return out.transpose(1,2)

def calendar_tensors(data):
    dates=pd.to_datetime(data.dates);dow=np.asarray(dates.dayofweek);dom=np.asarray(dates.day);doy=np.asarray(dates.dayofyear)
    starts=data.starts;week=np.stack([dow[s-100:s+3] for s in starts]);features=np.stack([dow/6-.5,(dom-1)/30-.5,(doy-1)/365-.5],-1).astype(np.float32);cal=np.stack([features[s-100:s+3] for s in starts]);return torch.from_numpy(week),torch.from_numpy(cal)
