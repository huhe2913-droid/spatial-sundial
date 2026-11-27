"""共享数据、日期划分和距离图；不修改原始文件。"""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parent

def load_config(path='config.yaml'):
    path = Path(path)
    if not path.is_absolute(): path = ROOT / path
    config = yaml.safe_load(path.read_text(encoding='utf-8'))
    for key in ['data_dir','locations','model_dir','output_dir']:
        p = Path(config[key]).expanduser()
        config[key] = str(p if p.is_absolute() else ROOT / p)
    if config['horizon'] != 3:
        raise ValueError('当前预测层固定输出3天，请保持 horizon=3。')
    return config

class Data:
    def __init__(self, config):
        self.config = config
        self.out = Path(config['output_dir']); self.out.mkdir(parents=True,exist_ok=True)
        locations = pd.read_excel(config['locations'])
        self.stations = locations.location.astype(str).to_numpy()
        if len(set(self.stations)) != len(self.stations): raise ValueError('站点名称重复')
        frames = []
        for station in self.stations:
            frame = pd.read_csv(Path(config['data_dir']) / f'{station}.csv')
            frame['date'] = pd.to_datetime(frame['date'])
            frame = frame.sort_values('date').set_index('date')
            if frame.index.has_duplicates: raise ValueError(f'重复日期: {station}')
            frames.append(frame['PM2.5'])
        frame = pd.concat(frames,axis=1)
        if frame.isna().any().any() or not np.isfinite(frame.to_numpy()).all(): raise ValueError('存在缺失或非有限浓度')
        if not frame.index.equals(pd.date_range(frame.index.min(),frame.index.max())): raise ValueError('日期不连续')
        raw = frame.to_numpy(); T,N = raw.shape
        first = int(T*config['train_ratio']); second = int(T*(config['train_ratio']+config['validation_ratio']))
        self.mean = raw[:first].mean(); self.std = raw[:first].std()
        if self.std <= 0: raise ValueError('训练数据标准差必须大于0')
        self.values = raw.astype(np.float32)
        self.z = (self.values-self.mean)/self.std
        self.dates = frame.index.strftime('%Y-%m-%d').to_numpy(); self.N=N
        records=[]; L=config['lookback']; H=config['horizon']
        for start in range(L,T-H+1):
            end=start+H-1
            split='train' if end<first else 'validation' if start>=first and end<second else 'test' if start>=second else None
            if split: records.append(dict(target_start_index=start,forecast_start=self.dates[start],forecast_end=self.dates[end],split=split))
        self.manifest=pd.DataFrame(records); self.starts=self.manifest.target_start_index.to_numpy(); self.W=len(self.starts)
        self.splits={s:np.flatnonzero(self.manifest.split==s) for s in ['train','validation','test']}
        self.flat={s:np.concatenate([np.arange(i*N,(i+1)*N) for i in ids]) for s,ids in self.splits.items()}
        self.history=torch.from_numpy(np.stack([self.z[s-L:s] for s in self.starts]))
        self.lookback=self.history.permute(0,2,1).reshape(-1,L).contiguous()
        self.target=torch.from_numpy(np.stack([self.z[s:s+H].T for s in self.starts]))
        self.spatial=torch.from_numpy(self.z[self.starts-1])
        self.coords=locations[['latitude','longitude']].to_numpy()
        lat,lon=np.radians(self.coords).T
        hav=np.sin((lat[:,None]-lat)/2)**2+np.cos(lat[:,None])*np.cos(lat)*np.sin((lon[:,None]-lon)/2)**2
        distance=6371*2*np.arcsin(np.sqrt(np.clip(hav,0,1)))
        adj=np.zeros((N,N),np.float32); weights=np.zeros((N,N),np.float32)
        for i in range(N):
            ids=np.argsort(distance[i],kind='stable')[:11]
            adj[i,ids]=np.exp(-distance[i,ids]**2/(2*100**2))
            ids=np.flatnonzero(distance[i]>0); w=1/distance[i,ids]**2; weights[i,ids]=w/w.sum()
        degree=adj.sum(1)**-.5
        self.adjacency=torch.from_numpy(degree[:,None]*adj*degree[None,:])
        # Original GCN-LSTM used haversine's 6371.0088 km radius.
        lstm_adj=np.zeros((N,N),np.float32)
        for i in range(N):
            ids=np.argsort(distance[i],kind='stable')[:11]
            lstm_adj[i,ids]=np.exp(-(distance[i,ids]*(6371.0088/6371))**2/(2*100**2))
        lstm_degree=lstm_adj.sum(1)**-.5
        self.adjacency_lstm=torch.from_numpy(lstm_degree[:,None]*lstm_adj*lstm_degree[None,:])
        self.idw=torch.from_numpy(self.z[self.starts-1]@weights.T)
        signature=hashlib.sha256(self.values.tobytes()+self.stations.astype('U').tobytes()+self.dates.astype('U').tobytes()).hexdigest()
        previous=self.out/'data_signature.txt'
        if previous.exists() and previous.read_text()!=signature: raise ValueError('输入数据已变化，请使用新的 output_dir')
        if not previous.exists(): previous.write_text(signature)
        self.manifest.to_csv(self.out/'split_manifest.csv',index=False)
        (self.out/'data_info.json').write_text(json.dumps({'stations':N,'days':T,'train_end':self.dates[first-1],'validation_end':self.dates[second-1],'test_start':self.dates[second],'test_targets':len(self.flat['test'])*H},indent=2))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--config',default='config.yaml')
    data=Data(load_config(p.parse_args().config)); print((data.out/'data_info.json').read_text())
