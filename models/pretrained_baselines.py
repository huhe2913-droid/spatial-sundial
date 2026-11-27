"""STEP and GPT-ST training stages, retaining their upstream graph/pretraining modules."""
from types import SimpleNamespace as NS
import torch
from torch import nn
from .extended import STGCNAdapter
from .vendor.step.step import STEP
from .vendor.step.tsformer import TSFormer
from .vendor.gptst.pretrain import GPTST_Model


def make_tsformer(mode):
    return TSFormer(patch_size=10,in_channel=1,embed_dim=96,num_heads=4,mlp_ratio=4,dropout=.1,num_token=10,mask_ratio=.75,encoder_depth=4,decoder_depth=1,mode=mode)

def make_step(data,checkpoint):
    args=dict(patch_size=10,in_channel=1,embed_dim=96,num_heads=4,mlp_ratio=4,dropout=.1,num_token=10,mask_ratio=.75,encoder_depth=4,decoder_depth=1,mode='forecasting')
    backend=dict(num_nodes=data.N,support_len=2,dropout=.3,gcn_bool=True,addaptadj=True,aptinit=None,in_dim=1,out_dim=3,residual_channels=32,dilation_channels=32,skip_channels=256,end_channels=512,kernel_size=2,blocks=4,layers=5)
    train_end=int(len(data.values)*data.config['train_ratio'])
    return STEP('PM25',str(checkpoint),args,backend,dict(dataset_name='PM25',k=min(10,data.N-1),input_seq_len=100,output_seq_len=3,train_values=data.z[:train_end],num_nodes=data.N))

def make_gptst(data,mode='pretrain'):
    args=NS(num_nodes=data.N,input_base_dim=1,input_extra_dim=2,hidden_dim=64,output_dim=1,horizon=100,lag=100,embed_dim=16,embed_dim_spa=4,HS=10,HT=16,HT_Tem=8,num_route=2,mode=mode,model='STGCN',device='cpu',scaler_zeros=float(-data.mean/data.std),interval=1440,week_day=7,mask_ratio=.25,ada_mask_ratio=.5,ada_type='all',change_epoch=10,epochs=data.config.get('pretrain_epochs',30))
    model=GPTST_Model(args)
    for parameter in model.parameters():
        if parameter.ndim>1: nn.init.xavier_uniform_(parameter)
        else: nn.init.uniform_(parameter)
    return model

class GPTSTForecast(nn.Module):
    def __init__(self,data,checkpoint):
        super().__init__();self.pretrain=make_gptst(data,'eval');self.pretrain.load_state_dict(torch.load(checkpoint,weights_only=True));self.pretrain.eval()
        for p in self.pretrain.parameters():p.requires_grad=False
        self.raw=nn.Linear(1,64);self.hs=nn.Linear(64,64);self.ht=nn.Linear(64,64);self.fusion=nn.Linear(64,64);self.predictor=STGCNAdapter(data,input_dim=64)
    def train(self,mode=True):
        super().train(mode);self.pretrain.eval();return self
    def forward(self,source):
        with torch.no_grad():embedding=self.pretrain(source,None)[0]
        raw=self.raw(source[...,:1]);g=torch.sigmoid(self.hs(embedding)+self.ht(raw));return self.predictor(self.fusion(g*embedding+(1-g)*raw))
