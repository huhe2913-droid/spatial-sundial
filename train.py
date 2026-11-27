"""14模型统一入口；spatial-sundial为可学习混合图＋历史GCN–GRU＋等权融合。"""
from pathlib import Path
import argparse,json,os
import numpy as np
import torch
from prepare_data import Data,load_config
from models import GCN_LSTM_Model,time_head,idw_head,TimeSeriesLSTM
from models.spatial_sundial import ensure_architecture
from features import get_features
from training import seed,fit,predict
from evaluate import NAMES,save_predictions,summarize
from advanced_training import MODELS as EXTENDED,run_extended

def train_neural(name,data,features=None):
    config=data.config; seed(config['seed']); folder=data.out/name; folder.mkdir(exist_ok=True)
    target=data.target.reshape(-1,3)
    if name=='lstm':
        model=TimeSeriesLSTM()
        def forward(ids):return model(data.lookback[ids,:,None])
        batch=128
    elif name=='gcn_lstm':
        model=GCN_LSTM_Model(data.adjacency_lstm)
        def forward(ids):return model(data.lookback[ids],data.spatial[ids//data.N],torch.as_tensor(ids%data.N))
        batch=128
    elif name=='sundial':
        model=time_head()
        def forward(ids):return model(features.reshape(-1,768)[ids])
        batch=256
    else:
        model=idw_head()
        def forward(ids):return model(torch.cat([features.reshape(-1,768)[ids],data.idw[ids//data.N,ids%data.N,None]],1))
        batch=256
    fit(model,forward,target,data.flat['train'],data.flat['validation'],folder,config,evaluation_batch=batch)
    prediction=predict(model,forward,data.flat['test'],batch).reshape(len(data.splits['test']),data.N,3)*data.std+data.mean
    save_predictions(data,name,prediction)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',choices=['all',*NAMES],default='all');parser.add_argument('--config',default='config.yaml');args=parser.parse_args()
    config=load_config(args.config);torch.set_num_threads(config['threads'])
    path=Path(config['output_dir'])/'config.json'
    if path.exists() and json.loads(path.read_text())!=config: raise ValueError('output_dir 已有其他配置的实验，请换一个输出目录。')
    data=Data(config)
    temp=path.with_name(f'config.{os.getpid()}.tmp');temp.write_text(json.dumps(config,ensure_ascii=False,indent=2));temp.replace(path);features=None
    selected=[n for n in NAMES if n not in ('lstm','sundial_idw')] if args.model=='all' else [args.model]
    for name in selected:
        folder=data.out/name;folder.mkdir(exist_ok=True)
        if name=='spatial_sundial':ensure_architecture(folder)
        if (folder/'predictions.csv').exists():print(f'{name}: 已有结果，跳过。新实验请更换 output_dir。',flush=True);continue
        if name in EXTENDED:run_extended(name,data)
        elif name in ['arima','kriging']:
            from classical import run_classical
            seed(config['seed']);save_predictions(data,name,run_classical(name,data,folder))
        else:
            if name not in ['gcn_lstm','lstm'] and features is None: features=get_features(data)
            train_neural(name,data,features)
    summarize(config)

if __name__=='__main__':main()
