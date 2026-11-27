from easydict import EasyDict
import torch
from torch import nn
from .vendor.diffstg.model import DiffSTG

class DiffSTGAdapter(nn.Module):
    def __init__(self,data,steps=20,samples=8):
        super().__init__();self.samples=samples
        config=EasyDict(N=200,sample_steps=steps,sample_strategy='ddim_multi',device='cpu',beta_start=.0001,beta_end=.02,beta_schedule='quad',epsilon_theta='UGnet',F=1,V=data.N,T_h=100,T_p=3,d_h=32,channel_multipliers=[1,2],n_blocks=2,supports_len=2,A=data.adjacency.numpy())
        self.core=DiffSTG(config)
    def condition(self,x):
        full=torch.cat([x,torch.zeros_like(x[:,:3])],1).transpose(1,2)[:,None,:,:];return (full,None,None)
    def loss(self,x,y):
        truth=torch.cat([x,y.transpose(1,2)],1).transpose(1,2)[:,None,:,:];return self.core.loss(truth,self.condition(x))
    def forward(self,x,samples=None):
        output=self.core(self.condition(x),n_samples=samples or self.samples)
        return output.mean(1)[:,0,:,-3:]
