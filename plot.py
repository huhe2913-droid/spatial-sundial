"""Plot metrics from an experiment summary or stability all_runs.csv."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser()
p.add_argument('input',type=Path)
p.add_argument('--output',type=Path,default=Path('results/metrics.png'))
a=p.parse_args()
df=pd.read_csv(a.input)
label=next((x for x in ('model_id','variant','Model','model') if x in df),None)
if label is None: raise ValueError('Expected model_id, variant, Model, or model column')
metrics=[x for x in ('RMSE','MAE','MAPE_percent','R2') if x in df]
if not metrics: raise ValueError('No metric columns')
if 'layout' in df: df[label]=df['layout'].astype(str)+' / '+df[label].astype(str)
means=df.groupby(label,sort=False)[metrics].mean()
std=df.groupby(label,sort=False)[metrics].std().fillna(0)
fig,axes=plt.subplots(1,len(metrics),figsize=(5*len(metrics), max(4,len(means)*.4)),squeeze=False)
for ax,key in zip(axes[0],metrics):
    ax.barh(means.index,means[key],xerr=std[key],capsize=3)
    ax.set_title(key);ax.invert_yaxis()
fig.tight_layout();a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output,dpi=200);plt.close(fig)
