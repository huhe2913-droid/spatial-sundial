"""从预测文件重新计算四指标。reference 模式只复核历史结果，不训练。"""
from pathlib import Path
import argparse,subprocess,sys,os
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from prepare_data import Data,load_config,ROOT
from models.spatial_sundial import ensure_architecture

NAMES={'arima':'ARIMA','kriging':'Kriging','gcn_lstm':'GCN-LSTM','sundial':'Sundial','sundial_idw':'Sundial-IDW（全邻站）','spatial_sundial':'spatial-sundial（本文模型）','lstm':'LSTM','stgcn':'STGCN','autoformer':'Autoformer','gman':'GMAN（PyTorch移植）','step':'STEP（PM2.5预训练）','gpt_st':'GPT-ST＋STGCN','diffstg':'DiffSTG（DDIM20，8样本均值）'}

def metrics(truth,prediction):
    y=np.asarray(truth,dtype=float).ravel(); p=np.asarray(prediction,dtype=float).ravel()
    if y.shape!=p.shape or not np.isfinite(y).all() or not np.isfinite(p).all(): raise ValueError('预测和真实值形状或数值异常')
    mask=y!=0
    return dict(N=len(y),RMSE=float(np.sqrt(mean_squared_error(y,p))),MAE=float(mean_absolute_error(y,p)),MAPE_percent=float(np.mean(abs((y[mask]-p[mask])/y[mask]))*100),R2=float(r2_score(y,p)),zero_targets=int((~mask).sum()))

def save_predictions(data,name,prediction,extra=None):
    folder=data.out/name; folder.mkdir(exist_ok=True)
    truth=data.target[data.splits['test']].numpy()*data.std+data.mean
    if np.shape(prediction)!=np.shape(truth): raise ValueError('测试预测形状不一致')
    records=[]
    for j,wi in enumerate(data.splits['test']):
        start=data.starts[wi]
        for si,station in enumerate(data.stations):
            for h in range(3):records.append((station,data.dates[start],data.dates[start+h],h+1,float(truth[j,si,h]),float(prediction[j,si,h])))
    frame=pd.DataFrame(records,columns=['station','forecast_start','target_date','step','true_value','pred_value'])
    temp=folder/f'predictions.{os.getpid()}.tmp';frame.to_csv(temp,index=False);temp.replace(folder/'predictions.csv')
    result=dict(Model=NAMES[name],seed=data.config['seed'],**metrics(truth,prediction),**(extra or {}))
    temp=folder/f'metrics.{os.getpid()}.tmp';pd.DataFrame([result]).to_csv(temp,index=False);temp.replace(folder/'metrics.csv'); print(result,flush=True)

def summarize(config):
    rows=[]; reference=None
    keys=['station','forecast_start','target_date','step']
    for name in NAMES:
        folder=Path(config['output_dir'])/name; path=folder/'predictions.csv'
        if not path.exists(): continue
        if name=='spatial_sundial':ensure_architecture(folder)
        frame=pd.read_csv(path)
        if frame[keys].duplicated().any(): raise ValueError(f'{name}: 重复预测身份')
        if reference is not None:
            if not frame[keys].equals(reference[keys]) or not np.allclose(frame.true_value,reference.true_value): raise ValueError(f'{name}: 测试样本不一致')
        else: reference=frame
        rows.append(dict(Model=NAMES[name],seed=config['seed'],**metrics(frame.true_value,frame.pred_value)))
    if not rows: raise FileNotFoundError('还没有训练结果。先运行 train.py，或使用 --reference 查看历史结果。')
    result=pd.DataFrame(rows);temp=Path(config['output_dir'])/f'summary.{os.getpid()}.tmp';result.to_csv(temp,index=False);temp.replace(Path(config['output_dir'])/'summary.csv')
    print(result.to_string(index=False)); print(f'已完成 {len(rows)}/{len(NAMES)} 个模型；结果保存在 {config["output_dir"]}/summary.csv')
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--config',default='config.yaml'); args=parser.parse_args()
    summarize(load_config(args.config))
