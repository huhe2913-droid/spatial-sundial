"""Run the four-model fixed-split seed study and aggregate completed predictions."""
import argparse
import subprocess
import sys
from pathlib import Path
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
MODELS = ('sundial', 'lstm', 'gcn_lstm', 'spatial_sundial')
p = argparse.ArgumentParser()
p.add_argument('--config', default='config.yaml')
p.add_argument('--output', default='results/stability')
p.add_argument('--seeds', type=int, nargs='+', default=[2026, 2027, 2028, 2029, 2030])
p.add_argument('--summarize', action='store_true')
a = p.parse_args()
out = Path(a.output).resolve()
out.mkdir(parents=True, exist_ok=True)
config_path = Path(a.config)
if not config_path.is_absolute(): config_path = ROOT / config_path
base = yaml.safe_load(config_path.read_text())
for key in ('data_dir', 'locations', 'model_dir'):
    path = Path(base[key]).expanduser()
    base[key] = str(path if path.is_absolute() else ROOT / path)
if not a.summarize:
    for seed in a.seeds:
        config = dict(base, seed=seed, output_dir=str(out / str(seed)))
        path = out / f'config_{seed}.yaml'
        path.write_text(yaml.safe_dump(config))
        for model in MODELS:
            subprocess.run([sys.executable, str(ROOT / 'train.py'), '--config', str(path), '--model', model], cwd=ROOT, check=True)
rows = []
for seed in a.seeds:
    for model in MODELS:
        path = out / str(seed) / model / 'metrics.csv'
        if path.exists():
            row = pd.read_csv(path).iloc[0].to_dict()
            row.update(seed=seed, model_id=model)
            rows.append(row)
if not rows: raise SystemExit('No completed metrics found.')
frame = pd.DataFrame(rows)
frame.to_csv(out/'all_runs.csv', index=False)
keys = ['RMSE', 'MAE', 'MAPE_percent', 'R2']
summary = frame.groupby('model_id')[keys].agg(['count', 'mean', 'std'])
summary.to_csv(out/'summary.csv')
print(f'{len(frame)}/{len(a.seeds)*len(MODELS)} runs; sample standard deviation (ddof=1).')
