"""Inspect historical experiment metrics without third-party dependencies."""
from pathlib import Path
import json
import math

ROOT = Path(__file__).resolve().parents[1]


def main():
    base = ROOT / 'render_new' / 'data'
    rows = []
    for name, path, key in [
        ('Direct transfer', base/'denali0917/pretrained_zero_shot_metrics.json', 'metrics'),
        ('Fine-tuning', base/'denali0917/metrics.json', None),
        ('From scratch', base/'denali0917_v2/metrics.json', None),
    ]:
        report = json.loads(path.read_text(encoding='utf-8'))
        m = (report[key] if key else report)['test']
        if not math.isclose(m['mae'], (m['x_mae'] + m['y_mae']) / 2, abs_tol=1e-5):
            raise ValueError(f'{name}: inconsistent coordinate MAE')
        if not math.isclose(m['rmse'] ** 2, m['mse'], abs_tol=1e-5):
            raise ValueError(f'{name}: inconsistent RMSE')
        rows.append((name, m))
    splits = []
    for run in ['denali0917', 'denali0917_v2']:
        s = json.loads((base/run/'location_splits.json').read_text(encoding='utf-8'))
        groups = [set(s[k]) for k in ['train', 'val', 'test']]
        if [len(g) for g in groups] != [70, 15, 15]:
            raise ValueError(f'{run}: unexpected location counts')
        if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
            raise ValueError(f'{run}: overlapping locations')
        splits.append(s)
    if splits[0] != splits[1]:
        raise ValueError('Fine-tuning and scratch splits differ')
    print('Saved simulation results (coordinate errors in metres; no inference run)')
    print(f'{"Setting":<20} {"MAE":>9} {"RMSE":>9} {"X MAE":>9} {"Y MAE":>9}')
    for name, m in rows:
        print(f'{name:<20} {m["mae"]:9.4f} {m["rmse"]:9.4f} {m["x_mae"]:9.4f} {m["y_mae"]:9.4f}')
    print('Checked: metric identities; matching disjoint 70/15/15 location splits.')


if __name__ == '__main__':
    main()
