"""Public, self-contained quantitative evaluator for Stereo Morse-in-Music separation models.

Evaluates any checkpoint (or multi-seed ensemble) on a user-generated split-stem dataset
(val or test from train/synth_and_train.py) under known/offset-demodulated carrier Hz,
computing:
  - Dictionary-free Level 1 CER (using unified semi-Markov soft-duration DP)
  - Strict 1-to-1 short-dot miss rate & dash-split rate
  - Pure-music negative frame FP % (sil_fp_pct) and predicted events per window
  - Right-channel complex baseband SI-SDR & SI-SDRi (dB) and pure-music silence residual (dB)
  - Exact model selection score:
      sel_score = all_cer + 0.3 * weak_cer + 0.2 * weak_dot_miss_1to1 + 5.0 * neg_sil_fp_pct
"""
from pathlib import Path
import sys
import json
import argparse
import numpy as np
import pandas as pd
import torch

REL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REL_DIR))

from morse_sep import load_ensemble
from morse_decode import decode_soft_dp, levenshtein_edits


def complex_si_sdr(est: np.ndarray, ref: np.ndarray, eps: float = 1e-10) -> float:
    """Complex-valued SI-SDR in dB (right-channel complex baseband)."""
    ref_e = float(np.sum(np.abs(ref) ** 2))
    if ref_e < eps:
        return float('nan')
    alpha = np.vdot(ref, est) / (ref_e + eps)
    proj = alpha * ref
    err = est - proj
    return float(10.0 * np.log10((np.sum(np.abs(proj) ** 2) + eps) / (np.sum(np.abs(err) ** 2) + eps)))


def extract_events_5ms(prob: np.ndarray, thr: float = 0.5) -> list[tuple[int, int]]:
    on = (prob >= thr).astype(np.int8)
    d = np.diff(np.r_[0, on, 0])
    s = np.flatnonzero(d == 1)
    e = np.flatnonzero(d == -1)
    return [(int(a), int(b)) for a, b in zip(s, e) if b - a >= 2]


def evaluate_predictions(probs: np.ndarray, units: np.ndarray, meta: list[dict],
                         thr: float = 0.5, decode_bias: float = -0.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for i, m in enumerate(meta):
        p = probs[i]
        u = float(units[i])
        pred_ev = extract_events_5ms(p, thr=thr)
        text = m.get('text', '')
        if not text:
            rows.append(dict(
                idx=i, group='neg', n_chars=0, edit_dist=0,
                n_dots=0, dot_miss_1to1=0, n_dashes=0, dash_split=0,
                n_pred_ev=len(pred_ev), sil_fp_pct=100.0 * float((p >= thr).mean()),
            ))
            continue

        pred_txt = decode_soft_dp(p, u, bias=decode_bias)
        ed = levenshtein_edits(text, pred_txt)
        snr = float(m.get('snr', 0.0))
        grp = 'weak(-12..-6)' if snr < -6.0 else ('mid(-6..6)' if snr < 6.0 else 'clean(6..18)')
        u_frames = max(2.0, float(m.get('u', 0.047)) * 200.0)

        gt_ev = [(a // 40, (b + 39) // 40) for a, b in m.get('events', []) if b > a]
        n_dots = 0
        dot_miss = 0
        n_dashes = 0
        dash_split = 0
        used_pred = set()
        for ga, gb in gt_ev:
            gdur = gb - ga
            gmid = 0.5 * (ga + gb)
            is_dot = gdur < 1.95 * u_frames
            overlaps = [(k, pa, pb) for k, (pa, pb) in enumerate(pred_ev) if min(gb, pb) > max(ga, pa)]
            if is_dot:
                n_dots += 1
                best_k = None
                best_err = 1e9
                for k, pa, pb in overlaps:
                    if k in used_pred:
                        continue
                    err = abs(0.5 * (pa + pb) - gmid)
                    if err <= 0.5 * u_frames and err < best_err:
                        best_err = err
                        best_k = k
                if best_k is not None:
                    used_pred.add(best_k)
                else:
                    dot_miss += 1
            else:
                n_dashes += 1
                if len(overlaps) >= 2:
                    dash_split += 1

        gt_mask = np.zeros(len(p), dtype=bool)
        for ga, gb in gt_ev:
            gt_mask[max(0, ga):min(len(p), gb)] = True
        sil_fp = 100.0 * float((p[~gt_mask] >= thr).mean()) if (~gt_mask).any() else 0.0

        rows.append(dict(
            idx=i, group=grp, n_chars=len(text), edit_dist=ed,
            n_dots=n_dots, dot_miss_1to1=dot_miss, n_dashes=n_dashes, dash_split=dash_split,
            n_pred_ev=len(pred_ev), sil_fp_pct=sil_fp,
        ))

    df = pd.DataFrame(rows)
    summ_rows = []
    for gname, sub in [
        ('weak(-12..-6)', df[df.group == 'weak(-12..-6)']),
        ('mid(-6..6)', df[df.group == 'mid(-6..6)']),
        ('clean(6..18)', df[df.group == 'clean(6..18)']),
        ('ALL_POS', df[df.group != 'neg']),
        ('neg', df[df.group == 'neg']),
    ]:
        if len(sub) == 0:
            continue
        if gname == 'neg':
            summ_rows.append(dict(
                group=gname, n_samples=len(sub), cer_pct=np.nan,
                dot_miss_1to1_pct=np.nan, dash_split_pct=np.nan,
                neg_events_per_win=round(float(sub['n_pred_ev'].mean()), 3),
                sil_fp_pct=round(float(sub['sil_fp_pct'].mean()), 3),
            ))
        else:
            cer = 100.0 * sub['edit_dist'].sum() / max(1, sub['n_chars'].sum())
            dm = 100.0 * sub['dot_miss_1to1'].sum() / max(1, sub['n_dots'].sum())
            ds = 100.0 * sub['dash_split'].sum() / max(1, sub['n_dashes'].sum())
            summ_rows.append(dict(
                group=gname, n_samples=len(sub), cer_pct=round(float(cer), 2),
                dot_miss_1to1_pct=round(float(dm), 2), dash_split_pct=round(float(ds), 2),
                neg_events_per_win=np.nan,
                sil_fp_pct=round(float(sub['sil_fp_pct'].mean()), 3),
            ))
    return df, pd.DataFrame(summ_rows)


def compute_selection_score(summ: pd.DataFrame) -> float:
    s = summ.set_index('group')
    all_cer = float(s.loc['ALL_POS', 'cer_pct']) if 'ALL_POS' in s.index else 0.0
    weak_cer = float(s.loc['weak(-12..-6)', 'cer_pct']) if 'weak(-12..-6)' in s.index else all_cer
    weak_dm = float(s.loc['weak(-12..-6)', 'dot_miss_1to1_pct']) if 'weak(-12..-6)' in s.index else 0.0
    neg_fp = float(s.loc['neg', 'sil_fp_pct']) if 'neg' in s.index else 0.0
    return all_cer + 0.3 * weak_cer + 0.2 * weak_dm + 5.0 * neg_fp


@torch.no_grad()
def evaluate_dataset(models: list[torch.nn.Module], data_dir: Path, split: str,
                     device: torch.device, batch_size: int = 16) -> dict:
    mix = np.load(data_dir / f'{split}_mix.npy')
    tgt = np.load(data_dir / f'{split}_tgt.npy')
    meta = [json.loads(l) for l in open(data_dir / f'{split}_meta.jsonl', encoding='utf8')]
    use_bf16 = (device.type == 'cuda' and torch.cuda.is_bf16_supported())

    probs, units = [], []
    si_in, si_out, neg_sil = [], [], []
    for i in range(0, len(mix), batch_size):
        xb = torch.from_numpy(mix[i:i + batch_size]).to(device).float()
        t_sum = 0.0
        p_sum = 0.0
        u_l = []
        for m in models:
            if use_bf16:
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    out = m(xb)
            else:
                out = m(xb)
            t_sum = t_sum + out['tgt'].float().cpu().numpy()
            p_sum = p_sum + out['key_logit'].sigmoid().float().cpu().numpy()
            u_l.append(out['unit_s'].float().cpu().numpy())
        t_hat = t_sum / len(models)
        p_b = p_sum / len(models)
        u_b = np.median(np.stack(u_l, axis=0), axis=0)
        probs.append(p_b)
        units.append(u_b)

        tgt_b = tgt[i:i + batch_size].astype(np.float32)
        mix_b = mix[i:i + batch_size].astype(np.float32)
        for k in range(len(p_b)):
            r_gt = tgt_b[k, 2] + 1j * tgt_b[k, 3]
            r_hat = t_hat[k, 2] + 1j * t_hat[k, 3]
            r_mix = mix_b[k, 2] + 1j * mix_b[k, 3]
            if meta[i + k].get('text'):
                s0 = complex_si_sdr(r_mix, r_gt)
                s1 = complex_si_sdr(r_hat, r_gt)
                if np.isfinite(s0) and np.isfinite(s1):
                    si_in.append(s0)
                    si_out.append(s1)
            else:
                neg_sil.append(10.0 * np.log10(float(np.mean(np.abs(r_hat) ** 2)) + 1e-10))

    probs = np.concatenate(probs, axis=0)
    units = np.concatenate(units, axis=0)
    per_sample, summ = evaluate_predictions(probs, units, meta)
    sel_score = compute_selection_score(summ)
    sep_metrics = dict(
        sisdr_in_db=round(float(np.mean(si_in)), 2) if si_in else float('nan'),
        sisdr_out_db=round(float(np.mean(si_out)), 2) if si_out else float('nan'),
        sisdri_db=round(float(np.mean(np.array(si_out) - np.array(si_in))), 2) if si_in else float('nan'),
        neg_sil_db=round(float(np.mean(neg_sil)), 2) if neg_sil else float('nan'),
        sel_score=round(float(sel_score), 3),
    )
    return dict(per_sample=per_sample, summary=summ, sep_metrics=sep_metrics)


def main():
    ap = argparse.ArgumentParser(description='Public known/offset-Hz evaluator for Stella Morse split-stem datasets')
    ap.add_argument('--weights', nargs='+', required=True)
    ap.add_argument('--data-dir', type=str, required=True)
    ap.add_argument('--split', choices=['val', 'test'], default='test')
    ap.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--out', type=str, default='')
    args = ap.parse_args()

    dev = torch.device('cuda' if (args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available())) else 'cpu')
    models = load_ensemble([Path(w) for w in args.weights], dev)
    res = evaluate_dataset(models, Path(args.data_dir), args.split, dev, batch_size=args.batch)

    print(f"\n=== Public Evaluation ({args.split}, known/offset-demodulated Hz, L1 soft DP, no dict) ===")
    print(f"Right-ch Complex Baseband SI-SDR: {res['sep_metrics']['sisdr_out_db']} dB "
          f"(SI-SDRi: +{res['sep_metrics']['sisdri_db']} dB) | neg_sil: {res['sep_metrics']['neg_sil_db']} dB "
          f"| sel_score: {res['sep_metrics']['sel_score']}")
    print(res['summary'].to_string(index=False))

    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        res['summary'].to_csv(out_dir / f'{args.split}_summary.csv', index=False)
        res['per_sample'].to_csv(out_dir / f'{args.split}_per_sample.csv', index=False)
        (out_dir / f'{args.split}_sep_metrics.json').write_text(
            json.dumps(res['sep_metrics'], indent=2), encoding='utf8'
        )
        print(f"Saved evaluation outputs to {out_dir.resolve()}")


if __name__ == '__main__':
    main()
