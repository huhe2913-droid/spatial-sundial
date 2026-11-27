"""Section 5.5: train five controlled ablations or reuse matching completed runs."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('SUNDIAL_REPO', str(HERE.parent))).resolve()
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from advanced_training import Experiment
from prepare_data import Data, load_config
from features import get_features
from models.spatial_sundial import SpatialSundial
from spatial_comparison.run import FixedGraph
from evaluate import NAMES, metrics

OUT = ROOT / 'results/section55_ablation'
LABELS = {'A0': 'Full spatial-sundial (ungated)', 'A1': 'w/o GCN-GRU',
          'A2': 'Fixed Graph', 'A3': 'w/o Sundial', 'A4': 'w/o GRU'}
METRICS = ['RMSE', 'MAE', 'MAPE_percent', 'R2']
NAMES.update(LABELS)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

class Ablation(SpatialSundial):
    """Construct shared layers identically, then remove the selected component."""
    def __init__(self, data, variant):
        super().__init__(data)
        self.variant = variant
        if variant == 'A1':
            del self.gcn1, self.gcn2, self.gru, self.space_projection
            del self.node_source, self.node_target, self.graph_logit, self.dropout
        elif variant == 'A3':
            del self.time_projection
        elif variant == 'A4':
            del self.gru
        else:
            raise ValueError(variant)

    def forward(self, history, temporal):
        if self.variant == 'A1':
            return self.head(0.5 * self.time_projection(temporal))
        learned = torch.softmax(torch.relu(self.node_source @ self.node_target), -1)
        weight = torch.sigmoid(self.graph_logit)
        adj = (1 - weight) * self.adj + weight * learned
        x = torch.relu(adj @ self.gcn1(history[..., None]))
        x = torch.relu(adj @ self.gcn2(self.dropout(x)))
        b, length, n, channels = x.shape
        if self.variant == 'A4':
            spatial = x.mean(dim=1)  # Keep all 100 dates; remove recurrent ordering only.
        else:
            _, h = self.gru(x.permute(0, 2, 1, 3).reshape(b * n, length, channels))
            spatial = h[-1].reshape(b, n, channels)
        spatial = self.space_projection(spatial)
        if self.variant == 'A3':
            return self.head(0.5 * spatial)
        return self.head(0.5 * self.time_projection(temporal) + 0.5 * spatial)

def build_model(data, variant):
    if variant == 'A0':
        return SpatialSundial(data)
    if variant == 'A2':
        return FixedGraph(data)
    return Ablation(data, variant)

class AblationExperiment(Experiment):
    def __init__(self, name, data, features):
        super().__init__(name, data)
        self.features = features

    def build(self):
        self.model = build_model(self.data, self.name)

    def forecast(self, ids, validation=False):
        return self.model(self.data.history[ids], self.features[ids])

    def run(self):
        super().run()
        metadata = json.loads((self.folder / 'experiment.json').read_text())
        metadata.update(scope='section5.5 component ablation, fresh training',
                        label=LABELS[self.name], frozen_sundial_backbone=True,
                        selection='best validation MSE only; test used after selection',
                        fusion='0.5*time+0.5*space; absent branch is zero, no renormalization',
                        gru_removal='mean pooling of the same 100 daily GCN outputs' if self.name == 'A4' else None)
        (self.folder / 'experiment.json').write_text(json.dumps(metadata, indent=2))

def load_data(config_path=None):
    global OUT
    config = load_config(config_path or HERE / 'config.yaml')
    OUT = Path(config['output_dir'])
    previous = OUT / 'config.json'
    if previous.exists() and json.loads(previous.read_text()) != config:
        raise ValueError('训练配置改变，请使用新的output_dir。')
    data = Data(config)
    torch.set_num_threads(config['threads'])
    features = get_features(data)
    previous.write_text(json.dumps(config, indent=2))
    (OUT / 'protocol.json').write_text(json.dumps({
        'variants': LABELS, 'config': config, 'frozen_backbone': True,
        'common_initialization': 'construct full model, then remove selected modules',
        'fusion': '0.5*time+0.5*space; absent branch is zero; no renormalization',
        'A4': 'same100 daily GCN outputs, temporal mean replaces GRU',
        'selection': 'best validation MSE only', 'runner_sha256': sha(__file__),
        'feature_cache': json.loads((OUT/'features/info.json').read_text()),
        'data_signature': (OUT/'data_signature.txt').read_text(),
    }, indent=2))
    return data, features

def reuse_completed(source, data, features):
    source = Path(source).resolve()
    if source == OUT.resolve():
        raise ValueError('复用源目录与输出目录不能相同。')
    assert (source/'data_signature.txt').read_text() == (OUT/'data_signature.txt').read_text()
    old_config = json.loads((source/'config.json' if (source/'config.json').exists() else source.parent/'config.json').read_text())
    for key in ['seed','lookback','horizon','train_ratio','validation_ratio','epochs',
                'graph_batch_size','learning_rate','weight_decay','patience']:
        assert old_config[key] == data.config[key], key
    for variant in LABELS:
        src, dst = source/variant, OUT/variant
        if not (src/'predictions.csv').exists() or (dst/'predictions.csv').exists():
            continue
        dst.mkdir(exist_ok=True)
        for filename in ['best.pt','complete.json','training.csv']:
            (dst/'forecasting').mkdir(exist_ok=True)
            shutil.copy2(src/'forecasting'/filename, dst/'forecasting'/filename)
        model = build_model(data, variant).eval()
        model.load_state_dict(torch.load(dst/'forecasting/best.pt', weights_only=True))
        ids = data.splits['test'][:4]
        with torch.no_grad():
            pred = model(data.history[ids], features[ids]).numpy()*data.std+data.mean
        stored = pd.read_csv(src/'predictions.csv')
        assert np.allclose(stored.pred_value.to_numpy()[:pred.size], pred.ravel(), atol=1e-4, rtol=0)
        shutil.copy2(src/'predictions.csv', dst/'predictions.csv')
        (dst/'experiment.json').write_text(json.dumps({
            'scope': 'verified existing run reused, not retrained', 'label': LABELS[variant],
            'source': str(src), 'source_predictions_sha256': sha(src/'predictions.csv'),
            'config': data.config,
        }, indent=2))

def prepare(data, features):
    checks = {}
    # Check all retained layer initializations against the full model, before training.
    torch.manual_seed(data.config['seed'])
    full = SpatialSundial(data).state_dict()
    for variant in ['A1', 'A3', 'A4']:
        torch.manual_seed(data.config['seed'])
        model = build_model(data, variant)
        shared = [k for k in model.state_dict() if k in full]
        assert all(torch.equal(model.state_dict()[k], full[k]) for k in shared)
        model.eval()
        with torch.no_grad():
            pred = model(data.history[:2], features[:2])
        assert pred.shape == (2, data.N, 3) and torch.isfinite(pred).all()
        forbidden = {'A1': ('gcn1', 'gcn2', 'gru', 'space_projection', 'node_', 'graph_logit'),
                     'A3': ('time_projection',), 'A4': ('gru',)}[variant]
        assert not any(k.startswith(forbidden) for k in model.state_dict())
        checks[variant] = {'shared_initialization_exact': True,
                           'trainable_parameters': sum(p.numel() for p in model.parameters())}
    (OUT / 'initial_verification.json').write_text(json.dumps(checks, indent=2))

def summarize():
    rows = []
    reference = None
    keys = ['station', 'forecast_start', 'target_date', 'step']
    for variant, label in LABELS.items():
        path = OUT / variant / 'predictions.csv'
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        assert len(frame) == 50367 and not frame[keys].duplicated().any()
        assert np.isfinite(frame[['true_value', 'pred_value']]).all().all()
        if reference is None:
            reference = frame
        else:
            assert frame[keys].equals(reference[keys])
            assert np.array_equal(frame.true_value, reference.true_value)
        completion = json.loads((OUT/variant/'forecasting/complete.json').read_text())
        training = pd.read_csv(OUT/variant/'forecasting/training.csv')
        rows.append(dict(variant=variant, Model=label,
                         **metrics(frame.true_value, frame.pred_value),
                         epochs=completion['epochs_completed'],
                         best_epoch=int(training.loc[training.validation_loss.idxmin(), 'epoch']),
                         best_validation_MSE=completion['best_validation_loss'],
                         source=json.loads((OUT/variant/'experiment.json').read_text())['scope']))
    if not rows:
        print('No completed variants in', OUT)
        return
    result = pd.DataFrame(rows)
    result.to_csv(OUT/'summary.csv', index=False)
    if 'A0' in result.variant.tolist():
        base = result.loc[result.variant == 'A0', METRICS].iloc[0]
        changes = result[['variant', 'Model']].copy()
        for metric in METRICS:
            changes[metric] = (result[metric] - base[metric]) / abs(base[metric]) * (100 if metric != 'R2' else -100)
        changes.to_csv(OUT/'relative_changes.csv', index=False)
    lines = ['# 5.5 消融实验', '', f'已完成 {len(result)}/5 个版本。', '',
             '| 编号 | 模型变体 | RMSE↓ | MAE↓ | MAPE（%）↓ | R²↑ |',
             '|---|---|---:|---:|---:|---:|']
    for _, row in result.iterrows():
        lines.append(f'| {row.variant} | {row.Model} | '+ ' | '.join(f'{row[k]:.4f}' for k in METRICS) + ' |')
    lines += ['', 'A0为无门控主模型；A1去掉空间分支；A2固定图；A3去掉Sundial时间分支；A4用100天GCN输出的时间平均替代GRU。',
              '', '统一100天输入、3天输出，划分、种子和优化器见config.json。所有四指标从相同测试身份的预测重新计算。',
              '仅用验证MSE选择训练轮次；各行source列标注新训练或复用。删除分支时保留另一分支0.5系数，预测头结构不变。',
              '单种子探索性结果，没有重复种子的误差条。R²在图中转换为相对A0的下降百分比，其余三项转换为上升百分比；正值统一表示变差。']
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(result.to_string(index=False), flush=True)
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['all', *LABELS], default='all')
    parser.add_argument('--config', default=str(HERE/'config.yaml'))
    parser.add_argument('--reuse-from', help='Optional matching completed A0-A4 output directory')
    parser.add_argument('--summarize', action='store_true')
    args = parser.parse_args()
    global OUT
    OUT = Path(load_config(args.config)['output_dir'])
    if args.summarize:
        summarize()
        return
    data, features = load_data(args.config)
    prepare(data, features)
    if args.reuse_from:
        reuse_completed(args.reuse_from, data, features)
    summarize()
    for variant in list(LABELS) if args.model == 'all' else [args.model]:
        if (OUT/variant/'predictions.csv').exists():
            continue
        print('START', variant, LABELS[variant], flush=True)
        experiment = AblationExperiment(variant, data, features)
        experiment.run()
        del experiment
        summarize()

if __name__ == '__main__':
    main()
