"""Recompute development-set CER and paired intervals from paired_counts.csv. Requires NumPy."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

def main():
    groups = defaultdict(lambda: np.zeros((20, 2), dtype=np.int64))
    keys, refs = set(), {}
    with Path(__file__).with_name("paired_counts.csv").open(encoding="utf-8", newline="") as fp:
        for row in csv.DictReader(fp):
            m, df, idx = row['model'], float(row['offset']), int(row['idx'])
            g, wave = int(row['group']), row['wave']
            n, ed = int(row['n']), int(row['ed'])
            assert (m, df, idx) not in keys and n > 0 and ed >= 0
            keys.add((m, df, idx))
            assert refs.setdefault(idx, (g, wave, n)) == (g, wave, n)
            kind = 'harm' if wave in ('strong_odd','weak_odd') else wave
            groups[m, df, kind][g] += (ed, n)
    assert len(keys) == 1920 and len(refs) == 160
    ids = np.random.default_rng(88132).integers(20, size=(10000,20))
    print("offset  waveform  model  edits/n  CER(%)  delta vs v1 (pp)  paired 95% interval")
    for df in (0., 2.5):
        for wave in ('harm','pure_sine','lowpass_degraded'):
            ref = groups['v1.0.1',df,wave]
            for m in ('v1.0.1','7BC','8B','8C','8E','8F'):
                a = groups[m,df,wave]
                assert np.all(a[:,1] == ref[:,1]) and np.all(a[:,1] > 0)
                ed, n = a.sum(0)
                diff = a[:,0]-ref[:,0]
                boots = 100*diff[ids].sum(1)/a[ids,1].sum(1)
                lo,hi = np.percentile(boots,[2.5,97.5])
                print(f"{df:3.1f} {wave:17s} {m:7s} {ed:3d}/{n} {100*ed/n:6.2f} {100*diff.sum()/n:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]")
if __name__ == "__main__":
    main()
