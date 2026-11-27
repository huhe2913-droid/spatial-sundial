"""Section 5.2: five models on three Notebook synthetic spatial layouts."""
from pathlib import Path
import sys,json,argparse,hashlib,os
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import torch
from torch import nn
from types import SimpleNamespace
from models import TimeSeriesLSTM,GCN_LSTM_Model,time_head,SpatialSundial
from models.spatial_sundial import ensure_architecture
from advanced_training import Experiment
from features import get_features
from evaluate import NAMES,metrics
OUT=Path(os.environ.get('SIMULATION_OUTPUT',str(ROOT/'results/section52_ungated'))).resolve()
MODELS=['lstm','gcn_lstm','gman','sundial','spatial_sundial']
LAYOUTS={'ring':0,'uniform':1,'irregular':2}
LABELS={'ring':'环形','uniform':'均匀网格','irregular':'不规则'}

class SyntheticData:
 def __init__(self,layout,threads=2):
  self.out=OUT/layout;self.out.mkdir(parents=True,exist_ok=True)
  self.config={'seed':42,'threads':threads,'lookback':100,'horizon':3,'epochs':50,'patience':10,'learning_rate':.001,'weight_decay':.00001,'graph_batch_size':4,'batch_size':32,'feature_batch_size':128,'model_dir':os.environ.get('SUNDIAL_MODEL_DIR',str(ROOT/'results/pretrained/sundial-base-128m')),'output_dir':str(self.out),'train_ratio':.7,'validation_ratio':.1}
  from generate import generate_ring, generate_uniform, generate_irregular
  generators=[generate_ring, generate_uniform, generate_irregular]
  series,index,adj,distance,coords=generators[LAYOUTS[layout]](15,2000,42)
  self.stations=np.array(list(index));self.values=np.stack([series[s] for s in self.stations],axis=1).astype(np.float32);self.N=len(self.stations);self.coords=coords
  self.mean=self.values[:1400].astype(float).mean();self.std=self.values[:1400].astype(float).std();self.z=(self.values-self.mean)/self.std
  self.dates=pd.date_range('2000-01-01',periods=2000).strftime('%Y-%m-%d').to_numpy()
  records=[]
  for s in range(100,1998):
   split='train' if s+2<1400 else 'validation' if s>=1400 and s+2<1600 else 'test' if s>=1600 else None
   if split:records.append(dict(target_start_index=s,forecast_start=self.dates[s],forecast_end=self.dates[s+2],split=split))
  self.manifest=pd.DataFrame(records);self.starts=self.manifest.target_start_index.to_numpy();self.W=len(self.starts)
  self.splits={k:np.flatnonzero(self.manifest.split==k) for k in ['train','validation','test']};self.flat={k:np.concatenate([np.arange(i*self.N,(i+1)*self.N) for i in v]) for k,v in self.splits.items()}
  self.history=torch.from_numpy(np.stack([self.z[s-100:s] for s in self.starts]));self.lookback=self.history.permute(0,2,1).reshape(-1,100).contiguous();self.target=torch.from_numpy(np.stack([self.z[s:s+3].T for s in self.starts]));self.spatial=torch.from_numpy(self.z[self.starts-1]);self.adjacency=torch.tensor(adj,dtype=torch.float32);self.adjacency_lstm=self.adjacency
  self.manifest.to_csv(self.out/'split_manifest.csv',index=False)
  path=self.out/'data.npz'
  if not path.exists():np.savez_compressed(path,values=self.values,coordinates=coords,adjacency=adj,dates=self.dates.astype(str),stations=self.stations,starts=self.starts,mean=self.mean,std=self.std)
  info={'layout':layout,'stations':15,'time_steps':2000,'input':100,'horizon':3,'split_dates_indices':[1400,1600],'normalization':'global training period only','coordinate_system':'synthetic Euclidean plane; not latitude/longitude','graph':'Notebook distance <35 with self loops, D^-1/2 A D^-1/2','data_generation':'exact original Notebook function, including clipped concentrations [5,25]','data_sha256':hashlib.sha256(self.values.tobytes()).hexdigest(),'generator_sha256':hashlib.sha256((ROOT/'simulation/generate.py').read_bytes()).hexdigest(),'clip_upper_fraction':float((self.values==25).mean()),'clip_lower_fraction':float((self.values==5).mean()),'test_targets':len(self.splits['test'])*15*3,'train_origins':len(self.splits['train']),'validation_origins':len(self.splits['validation']),'test_origins':len(self.splits['test'])}
  (self.out/'data_info.json').write_text(json.dumps(info,indent=2));(self.out/'config.json').write_text(json.dumps(self.config,indent=2))

class SimulationExperiment(Experiment):
 def __init__(self,name,data,features=None):super().__init__(name,data);self.features=features;self.original=data;self.flat_mode=False
 def build(self):
  if self.name=='lstm':self.model=TimeSeriesLSTM()
  elif self.name=='gcn_lstm':self.model=GCN_LSTM_Model(self.data.adjacency)
  elif self.name=='sundial':self.model=time_head()
  elif self.name=='spatial_sundial':self.model=SpatialSundial(self.data)
  else:super().build()
 def forecast(self,ids,validation=False):
  d=self.original
  if self.name=='spatial_sundial':return self.model(d.history[ids],self.features[ids])
  if self.name in ['lstm','gcn_lstm','sundial']:
   flat=np.asarray(ids) if self.flat_mode else np.concatenate([np.arange(i*d.N,(i+1)*d.N) for i in ids])
   if self.name=='lstm':pred=self.model(d.lookback[flat,:,None])
   elif self.name=='gcn_lstm':pred=self.model(d.lookback[flat],d.spatial[flat//d.N],torch.as_tensor(flat%d.N))
   else:pred=self.model(self.features.reshape(-1,768)[flat])
   return pred if self.flat_mode else pred.reshape(len(ids),d.N,3)
  return super().forecast(ids,validation)
 def objective(self,ids):return nn.functional.mse_loss(self.forecast(ids),self.data.target[ids])
 def fit_stage(self,stage,epochs):
  if self.name not in ['lstm','gcn_lstm','sundial']:return super().fit_stage(stage,epochs)
  saved=self.data;batch=self.config['graph_batch_size'];self.flat_mode=True;self.data=SimpleNamespace(target=saved.target.reshape(-1,3),splits=saved.flat);self.config['graph_batch_size']=32
  try:return super().fit_stage(stage,epochs)
  finally:self.data=saved;self.flat_mode=False;self.config['graph_batch_size']=batch


def summarize():
 rows=[];keys=['station','forecast_start','target_date','step']
 for layout in LAYOUTS:
  reference=None
  for name in MODELS:
   p=OUT/layout/name/'predictions.csv'
   if not p.exists():continue
   if name=='spatial_sundial':ensure_architecture(p.parent)
   frame=pd.read_csv(p);assert len(frame)==17910 and not frame[keys].duplicated().any()
   if reference is not None:assert frame[keys].equals(reference[keys]) and np.allclose(frame.true_value,reference.true_value)
   else:reference=frame
   rows.append(dict(layout=layout,Model=NAMES[name],seed=42,**metrics(frame.true_value,frame.pred_value)))
 frame=pd.DataFrame(rows,columns=['layout','Model','seed','N','RMSE','MAE','MAPE_percent','R2','zero_targets']);frame.to_csv(OUT/'all_metrics.csv',index=False)
 lines=['# 5.2 不同空间结构下的模拟实验','',f'完成 {len(rows)}/{len(MODELS)*len(LAYOUTS)} 个模型×空间结构组合。','', '| 模型 | 环形RMSE↓ | 环形MAE↓ | 均匀RMSE↓ | 均匀MAE↓ | 不规则RMSE↓ | 不规则MAE↓ |','|---|---:|---:|---:|---:|---:|---:|'];wide=[]
 for name in MODELS:
  label=NAMES[name];values=[];row={'Model':label}
  for layout in LAYOUTS:
   subset=frame[(frame.Model==label)&(frame.layout==layout)]
   for key in ['RMSE','MAE']:
    value=float(subset.iloc[0][key]) if len(subset) else np.nan;row[f'{layout}_{key}']=value;values.append(f'{value:.4f}' if np.isfinite(value) else '待完成')
  wide.append(row);lines.append('| '+label+' | '+' | '.join(values)+' |')
 pd.DataFrame(wide).to_csv(OUT/'table52.csv',index=False);(OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n\n三场景采用原Notebook生成方法，统一15站/2000时间点/100输入/3输出/种子42；训练、验证、测试按原始日期70%/10%/20%切分并剔除跨界预测窗口，标准化仅拟合训练期。各模型预测部分均在对应模拟数据上训练；汇总已有预测，来源见各模型experiment.json或provenance.json，不把复用结果称作本轮重训。Sundial为冻结隐藏特征＋预测层。模型参数适配沿用真实实验，训练预算按模拟Notebook统一50轮、早停10。此表为单种子探索实验，完整四指标在all_metrics.csv。\n',encoding='utf-8')
 print('Simulation completed',len(rows),'/',len(MODELS)*len(LAYOUTS),flush=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('--layout',choices=LAYOUTS);p.add_argument('--model',choices=['features',*MODELS]);p.add_argument('--summarize',action='store_true');a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
 if a.summarize:summarize();return
 d=SyntheticData(a.layout);torch.set_num_threads(2)
 if a.model=='features':get_features(d);print('FEATURES COMPLETE',a.layout,flush=True);return
 if a.model=='spatial_sundial':ensure_architecture(d.out/a.model)
 if not (d.out/a.model/'predictions.csv').exists():
  features=get_features(d) if a.model in ['sundial','spatial_sundial'] else None
  SimulationExperiment(a.model,d,features).run()
  metadata=d.out/a.model/'experiment.json';info=json.loads(metadata.read_text());info.update(scope='section5.2 synthetic topology experiment, freshly trained prediction modules',layout=a.layout,data_info=str(d.out/'data_info.json'));metadata.write_text(json.dumps(info,indent=2))
 summarize()
if __name__=='__main__':main()
