"""Mine hard pure-music negative windows from a user's split=0 tracks using an existing model.

Outputs a JSONL file compatible with `synth_and_train.py --hard-neg`.
"""
from pathlib import Path
import sys
import json
import argparse
import numpy as np
import torch

REL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REL_DIR))

from morse_sep import load_ensemble, demod_stereo_to_1k, pack_lr_res
from build_index import read_clip_8k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', type=str, required=True, help='Index JSON from build_index.py')
    ap.add_argument('--weights', nargs='+', required=True, help='Checkpoint(s) used to score pure-music windows')
    ap.add_argument('--out', type=str, default='hard_neg.jsonl')
    ap.add_argument('--n-scan', type=int, default=1000, help='Number of random 8s windows to scan from split=0')
    ap.add_argument('--top-k', type=int, default=200, help='Number of hardest windows to keep')
    ap.add_argument('--hz', type=float, default=1000.0)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    args = ap.parse_args()

    dev = torch.device('cuda' if (args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available())) else 'cpu')
    models = load_ensemble([Path(w) for w in args.weights], dev)
    rows = [r for r in json.loads(Path(args.index).read_text(encoding='utf8')) if r['split'] == 0]
    if not rows:
        raise RuntimeError("No split=0 tracks found in index.")

    rng = np.random.default_rng(args.seed)
    scored = []
    use_bf16 = (dev.type == 'cuda' and torch.cuda.is_bf16_supported())
    with torch.no_grad():
        for _ in range(args.n_scan):
            r = rows[int(rng.integers(0, len(rows)))]
            start = float(rng.uniform(0.2, max(0.3, r['duration'] - 8.2)))
            try:
                x = read_clip_8k(Path(r['path']), start, 8.0).astype(np.float64)
            except Exception:
                continue
            if x.shape != (2, 64000) or x.std() <= 0.005:
                continue
            x /= max(float(np.abs(x).max()), 1e-3)
            bb = demod_stereo_to_1k(x, args.hz)
            x6, _ = pack_lr_res(bb, pan=0.20)
            xb = torch.from_numpy(x6).unsqueeze(0).to(dev)
            p_sum = 0.0
            for m in models:
                if use_bf16:
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                        out = m(xb)
                else:
                    out = m(xb)
                p_sum = p_sum + out['key_logit'][0].sigmoid().float().cpu().numpy()
            p = p_sum / len(models)
            fp_rate = float((p >= 0.5).mean())
            if fp_rate > 0.0:
                scored.append((fp_rate, float(p.max()), r['path'], round(start, 3)))

    scored.sort(reverse=True)
    kept = scored[:args.top_k]
    with open(args.out, 'w', encoding='utf8') as f:
        for fp_rate, p_max, path, start in kept:
            f.write(json.dumps(dict(path=path, start=start, fp_rate=round(fp_rate, 5), p_max=round(p_max, 4))) + '\n')
    print(f"Scanned {args.n_scan} windows -> kept {len(kept)} hard negatives in {args.out}")


if __name__ == '__main__':
    main()
