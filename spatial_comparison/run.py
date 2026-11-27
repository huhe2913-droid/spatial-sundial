"""Section 5.4: spatial strategy comparisons on the verified real-data split."""
from pathlib import Path
import os, sys, json, hashlib, argparse
ROOT = Path(os.environ.get('SUNDIAL_REPO', str(Path(__file__).resolve().parents[1]))).resolve()
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from torch import nn
from prepare_data import Data, load_config
from models import SpatialSundial, idw_head
from models.kriging import Kriging
from advanced_training import Experiment
from evaluate import NAMES, metrics

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get('SECTION54_OUTPUT', str(ROOT / 'results/section54_ungated'))).resolve()
LABELS = {
    'sundial': 'Sundial', 'sundial_idw': 'Sundial-IDW（全邻站）',
    'sundial_kriging': 'Sundial-Kriging（最近10邻站）',
    'fixed_no_gate': 'spatial-sundial（固定图，无门控）',
    'spatial_sundial': 'spatial-sundial（可学习混合图，无门控主模型）',
}
NAMES.update(LABELS)
NEW = ['sundial_kriging', 'fixed_no_gate', 'spatial_sundial']

def data_for(config_path=None):
    config = load_config(Path(config_path) if config_path else HERE / 'config.yaml')
    config.update(output_dir=str(OUT), threads=2)
    return Data(config)

def load_features(data):
    from features import get_features
    return get_features(data)

class FixedGraph(SpatialSundial):
    """Same history encoding, projections and equal fusion; geographic graph only."""
    def __init__(self, data):
        super().__init__(data)
        del self.node_source, self.node_target, self.graph_logit

    def forward(self, history, temporal):
        x = torch.relu(self.adj @ self.gcn1(history[..., None]))
        x = torch.relu(self.adj @ self.gcn2(self.dropout(x)))
        b, length, n, channels = x.shape
        _, hidden = self.gru(x.permute(0, 2, 1, 3).reshape(b * n, length, channels))
        spatial = self.space_projection(hidden[-1].reshape(b, n, 32))
        temporal = self.time_projection(temporal)
        return self.head(0.5 * temporal + 0.5 * spatial)

def kriging_features(data):
    cache = data.out / 'kriging_features.npz'
    if cache.exists():
        return torch.from_numpy(np.load(cache)['values'])
    # Fit the variogram only to training observations. Exclude the target station.
    state = np.random.get_state()
    model = Kriging()
    train_end = int(len(data.values) * data.config['train_ratio'])
    model.fit(data.z[:train_end], data.coords)
    np.random.set_state(state)
    lat, lon = np.radians(data.coords).T
    hav = np.sin((lat[:, None] - lat) / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2
    distance = 6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(hav, 0, 1)))
    weights = np.zeros((data.N, data.N))
    max_error = 0.0
    fallbacks = 0
    for station in range(data.N):
        candidates = np.flatnonzero(np.arange(data.N) != station)
        ids = candidates[np.argsort(distance[station, candidates], kind='stable')[:10]]
        n = len(ids)
        cov = model.sill * np.exp(-distance[np.ix_(ids, ids)] / model.range_)
        np.fill_diagonal(cov, model.sill + model.nugget + 1e-4 * model.sill)
        system = np.ones((n + 1, n + 1)); system[:n, :n] = cov; system[n, n] = 0
        rhs = np.r_[model.sill * np.exp(-distance[station, ids] / model.range_), 1.0]
        try:
            solution = np.linalg.solve(system, rhs)
        except np.linalg.LinAlgError:
            solution = np.linalg.lstsq(system, rhs, rcond=None)[0]; fallbacks += 1
        max_error = max(max_error, float(np.max(np.abs(system @ solution - rhs))))
        weights[station, ids] = solution[:n]
    assert np.isfinite(weights).all() and np.allclose(weights.sum(1), 1, atol=1e-6)
    assert np.all(weights.diagonal() == 0)
    # Last known date for every split: never the target day's observations.
    values = (data.z[data.starts - 1] @ weights.T).astype(np.float32)
    assert np.isfinite(values).all()
    np.savez_compressed(cache, values=values, weights=weights, distance_km=distance)
    (data.out / 'kriging_metadata.json').write_text(json.dumps({
        'nugget': float(model.nugget), 'sill': float(model.sill), 'range_km': float(model.range_),
        'fit_last_date': data.dates[train_end - 1], 'neighbors': 10,
        'neighbor_selection': 'haversine kilometers; exclude target station',
        'input_date': 'forecast_start minus one day', 'clip': None,
        'max_linear_system_error': max_error, 'least_squares_fallbacks': fallbacks,
        'note': 'New spatial feature, not the legacy standalone Kriging forecast; no degree-distance neighbor selection or clipping.'
    }, indent=2))
    return torch.from_numpy(values)

class SpatialExperiment(Experiment):
    def __init__(self, name, data, features):
        super().__init__(name, data)
        self.features = features; self.original = data; self.flat_mode = False
        self.kriging = kriging_features(data) if name == 'sundial_kriging' else None

    def build(self):
        if self.name == 'sundial_kriging': self.model = idw_head()
        elif self.name == 'spatial_sundial': self.model = SpatialSundial(self.data)
        else: self.model = FixedGraph(self.data)

    def forecast(self, ids, validation=False):
        data = self.original
        if self.name != 'sundial_kriging':
            return self.model(data.history[ids], self.features[ids])
        flat = np.asarray(ids) if self.flat_mode else np.concatenate([np.arange(i * data.N, (i + 1) * data.N) for i in ids])
        spatial = self.kriging.reshape(-1, 1)[flat]
        pred = self.model(torch.cat([self.features.reshape(-1, 768)[flat], spatial], -1))
        return pred if self.flat_mode else pred.reshape(len(ids), data.N, 3)

    def fit_stage(self, stage, epochs):
        if self.name != 'sundial_kriging':
            return super().fit_stage(stage, epochs)
        from types import SimpleNamespace
        original, batch = self.data, self.config['graph_batch_size']
        self.flat_mode = True
        self.data = SimpleNamespace(target=original.target.reshape(-1, 3), splits=original.flat)
        self.config['graph_batch_size'] = self.config['batch_size']
        try:
            return super().fit_stage(stage, epochs)
        finally:
            self.data = original; self.flat_mode = False; self.config['graph_batch_size'] = batch

def summarize():
    rows = []; reference = None
    keys = ['station', 'forecast_start', 'target_date', 'step']
    for name, label in LABELS.items():
        path = OUT / name / 'predictions.csv'
        if not path.exists():
            continue
        if name == 'spatial_sundial':
            from models.spatial_sundial import ensure_architecture
            ensure_architecture(path.parent)
        frame = pd.read_csv(path)
        assert len(frame) == 50367 and not frame[keys].duplicated().any()
        if reference is None:
            reference = frame
        else:
            assert frame[keys].equals(reference[keys])
            assert np.allclose(frame.true_value, reference.true_value, atol=1e-4, rtol=0)
        rows.append(dict(model_id=name, Model=label, seed=42, **metrics(frame.true_value, frame.pred_value),
                         provenance='saved predictions; see experiment.json or provenance.json for origin'))
    result = pd.DataFrame(rows)
    if result.empty:
        print('No completed predictions in', OUT); return
    base = result.loc[result.model_id == 'sundial', 'RMSE']
    baseline = float(base.iloc[0]) if len(base) else np.nan
    result['RMSE_improvement_percent'] = (baseline - result.RMSE) / baseline * 100
    temp = OUT / f'summary.{os.getpid()}.tmp'; result.to_csv(temp, index=False); temp.replace(OUT / 'summary.csv')
    lines = ['# 5.4 空间模块贡献分析', '', f'完成 {len(rows)}/5 个版本。已有预测跳过；数据与模型来源见各版本experiment.json。', '',
             '| 模型 | RMSE↓ | MAE↓ | MAPE（%）↓ | R²↑ | 相对Sundial的RMSE改善 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name, label in LABELS.items():
        row = result[result.model_id == name]
        values = ['待完成'] * 5 if row.empty else [f'{float(row.iloc[0][k]):.4f}' for k in ['RMSE', 'MAE', 'MAPE_percent', 'R2']] + [f'{float(row.iloc[0].RMSE_improvement_percent):.2f}%']
        lines.append('| ' + label + ' | ' + ' | '.join(values) + ' |')
    lines += ['', '103站、1096天，原始日期70%/15%/15%；仅训练期全局标准化；100天输入、3天输出；同一50,367个测试目标；种子42，最多30轮、早停8、AdamW学习率0.001。', '',
              '两个GCN版本统一采用0.5时间特征＋0.5空间特征；固定图与可学习混合图之间只改变图结构。可学习混合图版本为本文主模型，没有时间/空间特征门控。', '',
              'Sundial-Kriging将训练期拟合的普通克里金对前一日邻站观测的估计作为单个空间特征，与Sundial768维特征拼接训练预测层；不是把原Kriging预测结果直接改名。最近10邻站按球面距离选择，排除目标站；与IDW相同预测层结构，但邻站规则不同。', '',
              '单种子探索性结果，不能据此证明稳定优势。空间策略比较也包含特征维度、历史输入和融合结构的差异，不能把全部性能变化归因于单个空间算子。']
    temp = OUT / f'RESULTS.{os.getpid()}.tmp'; temp.write_text('\n'.join(lines) + '\n', encoding='utf-8'); temp.replace(OUT / 'RESULTS.md')
    print(result.to_string(index=False), flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['all', *LABELS], default='all')
    parser.add_argument('--config')
    parser.add_argument('--summarize', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize(); return
    data = data_for(args.config)
    torch.set_num_threads(data.config['threads'])
    features = None
    selected = list(LABELS) if args.model == 'all' else [args.model]
    for name in selected:
        folder = data.out / name
        if (folder / 'predictions.csv').exists():
            if name == 'spatial_sundial':
                from models.spatial_sundial import ensure_architecture
                ensure_architecture(folder)
            print(name, 'already completed; skipping'); continue
        if features is None:
            features = load_features(data)
        if name in ['sundial', 'sundial_idw']:
            from train import train_neural
            train_neural(name, data, features)
        else:
            SpatialExperiment(name, data, features).run()
        (folder / 'experiment.json').write_text(json.dumps({
            'model': name, 'config': data.config, 'scope': 'fresh section5.4 real-data training',
            'fusion': 'equal weights0.5/0.5' if name in ['fixed_no_gate', 'spatial_sundial'] else
                      'Sundial768 plus Kriging scalar' if name == 'sundial_kriging' else 'original table head',
            'frozen_backbone': True, 'selection': 'validation MSE, not test metrics'
        }, indent=2))
        summarize()
    summarize()

if __name__ == '__main__':
    main()
