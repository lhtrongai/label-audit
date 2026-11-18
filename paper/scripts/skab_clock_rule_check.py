# Approximate re-implementation of the clock-only rule (no sensors), leave-one-experiment-out
import sys, os, glob
import numpy as np, pandas as pd
root = sys.argv[1]; width = float(sys.argv[2])
files = sorted(f for f in glob.glob(os.path.join(root, 'data', '*', '*.csv')) if 'anomaly-free' not in f)
D = []
for k, f in enumerate(files):
    df = pd.read_csv(f, sep=';', index_col='datetime', parse_dates=True)
    t = (df.index - df.index[0]).total_seconds().values
    D.append(pd.DataFrame(dict(exp=k, cell=np.floor(t / width).astype(int), y=df['anomaly'].values.astype(int),
                               test=np.arange(len(df)) >= 400)))
D = pd.concat(D)
def best_cells(tr):
    g = tr.groupby('cell').y.agg(['sum', 'count'])
    g['rate'] = g['sum'] / g['count']
    g = g.sort_values('rate', ascending=False)
    P = tr.y.sum(); tp = np.cumsum(g['sum'].values); n = np.cumsum(g['count'].values)
    f1 = 2 * tp / (P + n)
    k = int(np.argmax(f1)) + 1
    return set(g.index[:k])
TP = FP = FN = 0
for e in D.exp.unique():
    tr = D[(D.exp != e) & D.test]; te = D[(D.exp == e) & D.test]
    S = best_cells(tr)
    pred = te.cell.isin(S).values; y = te.y.values
    TP += (pred & (y == 1)).sum(); FP += (pred & (y == 0)).sum(); FN += (~pred & (y == 1)).sum()
print('bin width', width, 'pooled F1 on the test rows', 2 * TP / (2 * TP + FP + FN))
