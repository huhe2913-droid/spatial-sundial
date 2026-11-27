"""Verify sample identities, selected checkpoints, and removed-branch behavior."""
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from run import HERE, LABELS, METRICS, load_data, build_model, metrics, sha

parser = argparse.ArgumentParser()
parser.add_argument('--config', default=str(HERE/'config.yaml'))
args = parser.parse_args()
data, features = load_data(args.config)
OUT = data.out
summary = pd.read_csv(OUT / 'summary.csv').set_index('variant')
assert list(summary.index) == list(LABELS)
keys = ['station', 'forecast_start', 'target_date', 'step']
ids = data.splits['test']
expected = [(station, data.dates[data.starts[i]], data.dates[data.starts[i] + h], h + 1)
            for i in ids for station in data.stations for h in range(3)]
expected = pd.DataFrame(expected, columns=keys)
truth = (data.target[ids].numpy() * data.std + data.mean).ravel()
checks = {}
for variant in LABELS:
    folder = OUT / variant
    frame = pd.read_csv(folder / 'predictions.csv')
    assert frame[keys].equals(expected) and len(frame) == 50367
    assert np.allclose(frame.true_value, truth, atol=1e-5, rtol=0)
    recalculated = metrics(frame.true_value, frame.pred_value)
    for key in METRICS:
        assert abs(recalculated[key] - summary.loc[variant, key]) < 1e-10
    training = pd.read_csv(folder / 'forecasting/training.csv')
    assert int(training.loc[training.validation_loss.idxmin(), 'epoch']) == summary.loc[variant, 'best_epoch']
    assert abs(training.validation_loss.min() - summary.loc[variant, 'best_validation_MSE']) < 1e-12
    model = build_model(data, variant).eval()
    model.load_state_dict(torch.load(folder / 'forecasting/best.pt', weights_only=True))
    assert not any('gate' in name.lower() for name, _ in model.named_parameters())
    predicted = []
    with torch.no_grad():
        for lo in range(0, len(ids), 4):
            chunk = ids[lo:lo+4]
            predicted.append(model(data.history[chunk], features[chunk]).numpy())
    predicted = (np.concatenate(predicted) * data.std + data.mean).ravel()
    error = float(np.max(np.abs(predicted - frame.pred_value.to_numpy())))
    assert error < 1e-4, (variant, error)
    small_ids = ids[:2]
    history = data.history[small_ids]
    temporal = features[small_ids]
    with torch.no_grad():
        original = model(history, temporal)
        if variant == 'A1':
            assert torch.equal(original, model(torch.zeros_like(history), temporal))
        if variant == 'A3':
            assert torch.equal(original, model(history, torch.zeros_like(temporal)))
        if variant == 'A4':
            assert torch.allclose(original, model(history.flip(1), temporal), atol=1e-6, rtol=1e-5)
    checks[variant] = {
        'targets': 50367, 'unique_identities_match_data': True,
        'metrics_recomputed': recalculated,
        'checkpoint_prediction_max_absolute_difference': error,
        'checkpoint_sha256': sha(folder / 'forecasting/best.pt'),
        'predictions_sha256': sha(folder / 'predictions.csv'),
        'trainable_parameters': sum(p.numel() for p in model.parameters()),
        'best_epoch_selected_by_validation': int(summary.loc[variant, 'best_epoch']),
        'removed_branch_behavior': 'passed' if variant in ['A1', 'A3', 'A4'] else 'not applicable',
        'no_fusion_gate': True,
    }
(OUT / 'verification.json').write_text(json.dumps(checks, indent=2))
print(json.dumps(checks, indent=2))
