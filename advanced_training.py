"""Seven graph/transformer baselines with train/validation stages and resumable checkpoints."""
import json,random,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from models.extended import STGCNAdapter,AutoformerAdapter,calendar_tensors
from models.gman import GMAN,node2vec_embeddings
from models.pretrained_baselines import make_tsformer,make_step,make_gptst,GPTSTForecast
from models.diffusion import DiffSTGAdapter
from models import SpatialSundial
from models.spatial_sundial import ensure_architecture
from evaluate import save_predictions

MODELS=['stgcn','autoformer','gman','step','gpt_st','diffstg','spatial_sundial']

def atomic_save(path,value):
    temp=path.with_suffix('.tmp');torch.save(value,temp);temp.replace(path)

def rng():return dict(torch=torch.get_rng_state(),numpy=np.random.get_state(),python=random.getstate())
def restore_rng(state):torch.set_rng_state(state['torch']);np.random.set_state(state['numpy']);random.setstate(state['python'])

class Experiment:
    def __init__(self,name,data):
        if data.config['lookback']!=100 or data.config['horizon']!=3:raise ValueError('七模型当前适配固定100天输入、3天输出')
        if name=='spatial_sundial':ensure_architecture(data.out/name)
        self.name=name;self.data=data;self.config=data.config;self.folder=data.out/name;self.folder.mkdir(exist_ok=True);self.week,self.calendar=calendar_tensors(data);self.model=None;self.epoch=0;self.pretraining=False
        seed=self.config['seed'];torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
        self.source=torch.cat([data.history[:,:,:,None],torch.ones(data.W,100,data.N,1),(self.week[:,:100,None,None].expand(-1,-1,data.N,1).float()+1)],-1)
    def status(self,**kw):
        p=self.folder/'status.tmp';p.write_text(json.dumps(dict(updated_unix=time.time(),model=self.name,**kw),indent=2));p.replace(self.folder/'status.json')
    def build(self):
        d=self.data
        if self.name=='spatial_sundial':
            from features import get_features
            self.model=SpatialSundial(d);state=rng();self.features=get_features(d);restore_rng(state)
        elif self.name=='stgcn':self.model=STGCNAdapter(d)
        elif self.name=='autoformer':self.model=AutoformerAdapter(d)
        elif self.name=='gman':
            p=self.folder/'spatial_embeddings.pt'
            if p.exists():emb=torch.load(p,weights_only=True)
            else:emb=node2vec_embeddings(d.adjacency.numpy(),self.config['seed']);atomic_save(p,emb)
            self.model=GMAN(emb)
        elif self.name=='diffstg':self.model=DiffSTGAdapter(d,steps=self.config.get('diffusion_sample_steps',20),samples=self.config.get('diffusion_test_samples',8))
        elif self.name in ['step','gpt_st']:
            path=self.folder/'pretraining/best.pt'
            # Continue interrupted pretraining or reuse only a completed stage.
            self.pretraining=True
            self.model=make_tsformer('pre-train') if self.name=='step' else make_gptst(d)
            self.fit_stage('pretraining',epochs=self.config.get('pretrain_epochs',30))
            self.pretraining=False
            if self.name=='step':
                export=self.folder/'tsformer.pt';atomic_save(export,{'model_state_dict':torch.load(path,weights_only=True)})
                self.model=make_step(d,export)
            else:self.model=GPTSTForecast(d,path)
    def train_mode(self):
        self.model.train()
        if self.name=='step' and not self.pretraining:self.model.tsformer.eval()
    def forecast(self,ids,validation=False):
        x=self.data.history[ids]
        if self.name=='spatial_sundial':return self.model(x,self.features[ids])
        if self.name == 'stgcn':return self.model(x)
        if self.name=='autoformer':return self.model(x,self.calendar[ids])
        if self.name=='gman':return self.model(x,self.week[ids])
        if self.name=='gpt_st':return self.model(self.source[ids])
        if self.name=='step':
            output=self.model(x[:,:,:,None],x[:,:,:,None],None,0,self.epoch)
            return output[0].squeeze(-1).transpose(1,2)
        return self.model(x,samples=1 if validation else self.config.get('diffusion_test_samples',8))
    def objective(self,ids):
        d=self.data
        if self.pretraining:
            if self.name=='step':p,y=self.model(d.history[ids,:,:,None]);return F.l1_loss(p,y)
            p,_,mask,prob,hs=self.model(self.source[ids],None,epoch=self.epoch+1)
            loss=torch.abs((p-self.source[ids,...,:1])*mask).mean()
            if self.epoch+1>10:loss=loss+.1*F.kl_div(prob.clamp_min(1e-8).log(),hs,reduction='sum')
            return loss
        if self.name=='step':
            x=d.history[ids,:,:,None];p,theta,prior,coef=self.model(x,x,None,0,self.epoch)
            prediction=p.squeeze(-1).transpose(1,2)
            return F.mse_loss(prediction,d.target[ids])+coef*F.binary_cross_entropy(theta,prior)
        if self.name=='diffstg':return self.model.loss(d.history[ids],d.target[ids])
        return F.mse_loss(self.forecast(ids),d.target[ids])
    def validation(self):
        self.model.eval();state=rng();torch.manual_seed(1042);np.random.seed(1042);random.seed(1042)
        total=0.;count=0;size=self.config.get('graph_batch_size',4)
        with torch.no_grad():
            for lo in range(0,len(self.data.splits['validation']),size):
                ids=self.data.splits['validation'][lo:lo+size]
                if self.pretraining:
                    if self.name=='step':p,y=self.model(self.data.history[ids,:,:,None]);loss=F.l1_loss(p,y)
                    else:
                        p,_,mask,_,_=self.model(self.source[ids],None,epoch=1);loss=torch.abs((p-self.source[ids,...,:1])*mask).mean()
                else:loss=F.mse_loss(self.forecast(ids,validation=True),self.data.target[ids])
                if not torch.isfinite(loss):raise ValueError('Non-finite validation loss')
                total+=float(loss)*len(ids);count+=len(ids)
        restore_rng(state);return total/count
    def fit_stage(self,stage,epochs):
        folder=self.folder/stage;folder.mkdir(exist_ok=True);complete=folder/'complete.json'
        if complete.exists():self.model.load_state_dict(torch.load(folder/'best.pt',weights_only=True));return
        params=[p for p in self.model.parameters() if p.requires_grad];optimizer=torch.optim.AdamW(params,lr=self.config['learning_rate'],weight_decay=self.config['weight_decay']);scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=5)
        start=0;offset=0;order=None;total=0.;bad=0;best=float('inf');logs=[];resume=folder/'resume.pt'
        if resume.exists():
            c=torch.load(resume,weights_only=False);self.model.load_state_dict(c['model']);optimizer.load_state_dict(c['optimizer']);scheduler.load_state_dict(c['scheduler']);start=c['epoch'];offset=c['offset'];order=c['order'];total=c['total'];bad=c['bad'];best=c['best'];logs=c['logs'];restore_rng(c['rng'])
        def checkpoint(epoch,offset,order,total):atomic_save(resume,dict(model=self.model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch,offset=offset,order=order,total=total,bad=bad,best=best,logs=logs,rng=rng()))
        batch=self.config.get('graph_batch_size',4)
        if bad>=self.config['patience']:start=epochs
        for epoch in range(start,epochs):
            self.epoch=epoch;self.train_mode()
            if order is None:order=np.random.permutation(self.data.splits['train']);offset=0;total=0.
            for lo in range(offset,len(order),batch):
                ids=order[lo:lo+batch];optimizer.zero_grad();loss=self.objective(ids)
                if not torch.isfinite(loss):raise ValueError(f'{self.name}: non-finite training loss')
                loss.backward();nn.utils.clip_grad_norm_(params,1.);optimizer.step();total+=float(loss.detach())*len(ids)
                if (lo//batch)%25==0:
                    checkpoint(epoch,min(lo+batch,len(order)),order,total);self.status(stage=stage,epoch=epoch+1,completed_origins=min(lo+batch,len(order)),total_origins=len(order))
            self.status(stage='validation_'+stage,epoch=epoch+1);val=self.validation();scheduler.step(val)
            if val<best:best=val;bad=0;atomic_save(folder/'best.pt',self.model.state_dict())
            else:bad+=1
            logs.append(dict(epoch=epoch+1,train_loss=total/len(order),validation_loss=val));pd.DataFrame(logs).to_csv(folder/'training.csv',index=False);print(self.name,stage,'EPOCH',epoch+1,'VAL',val,flush=True)
            order=None;offset=0;total=0.;checkpoint(epoch+1,0,None,0.)
            if bad>=self.config['patience']:break
        self.model.load_state_dict(torch.load(folder/'best.pt',weights_only=True));complete.write_text(json.dumps({'best_validation_loss':best,'epochs_completed':len(logs)},indent=2))
    def run(self):
        (self.folder/'experiment.json').write_text(json.dumps({'model':self.name,'config':self.config,'split':'shared chronological manifest','scope':'PM2.5 adaptation of pinned upstream implementation','pretraining':self.name in ['step','gpt_st'],'input_history_days':100,'forecast_days':3,'test_targets':len(self.data.splits['test'])*self.data.N*3,'validation_diffusion_samples':1,'gpt_st_backend':'STGCN' if self.name=='gpt_st' else None},indent=2))
        self.build();self.fit_stage('forecasting',self.config['epochs']);self.model.eval();seed=self.config['seed'];torch.manual_seed(seed+2000);predictions=[];size=self.config.get('graph_batch_size',4)
        with torch.no_grad():
            for lo in range(0,len(self.data.splits['test']),size):
                ids=self.data.splits['test'][lo:lo+size];prediction=self.forecast(ids)
                if prediction.shape!=self.data.target[ids].shape or not torch.isfinite(prediction).all():raise ValueError('Invalid forecast output')
                predictions.append(prediction.numpy());self.status(stage='testing',completed_origins=min(lo+size,len(self.data.splits['test'])),total_origins=len(self.data.splits['test']))
        pred=np.concatenate(predictions)*self.data.std+self.data.mean;save_predictions(self.data,self.name,pred);self.status(stage='completed')

def run_extended(name,data):
    experiment=Experiment(name,data)
    try:experiment.run()
    except Exception as error:
        experiment.status(stage='failed',error=repr(error));raise
