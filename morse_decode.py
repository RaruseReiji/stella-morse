"""Standalone Morse codebook and multi-level decoders (L1 Soft-Duration DP, L1 Simple, L2 Fixed-Clock DP, L3 Optional CMUdict Lattice).

Zero private dependencies: reproduces internal stage3/soft.py (L1), dp.py (L2), and stage4a/words4.py (L3).
"""
from pathlib import Path
import re
import tempfile
import zipfile
from collections import defaultdict
import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        def deco(fn):
            return fn
        return deco

# Exact Morse table matching stage3/synth.py
MORSE_TABLE = {
    'A': '.-',   'B': '-...', 'C': '-.-.', 'D': '-..',  'E': '.',    'F': '..-.',
    'G': '--.',  'H': '....', 'I': '..',   'J': '.---', 'K': '-.-',  'L': '.-..',
    'M': '--',   'N': '-.',   'O': '---',  'P': '.--.', 'Q': '--.-', 'R': '.-.',
    'S': '...',  'T': '-',    'U': '..-',  'V': '...-', 'W': '.--',  'X': '-..-',
    'Y': '-.--', 'Z': '--..',
    '0': '-----', '1': '.----', '2': '..---', '3': '...--', '4': '....-',
    '5': '.....', '6': '-....', '7': '--...', '8': '---..', '9': '----.',
    ',': '--..--', '.': '.-.-.-', '?': '..--..',
}
INV_MORSE = {v: k for k, v in MORSE_TABLE.items()}


def encode_morse(text: str) -> str:
    """Encode uppercase text into binary 1/0 grid with 4-cell letter gaps and 8-cell word gaps."""
    return '00000000'.join(
        '0000'.join('0'.join('1' if s == '.' else '111' for s in MORSE_TABLE[c]) for c in w)
        for w in text.split()
    )


def levenshtein_edits(a: str, b: str) -> int:
    d = list(range(len(b) + 1))
    for i, x in enumerate(a):
        row = [i + 1]
        for j, y in enumerate(b):
            row.append(min(row[-1] + 1, d[j + 1] + 1, d[j] + (x != y)))
        d = row
    return d[-1]


# ---------------------------------------------------------------------------
# Level 1 (Default): Exact Semi-Markov Soft-Duration Viterbi DP (port of stage3/soft.py)
# ---------------------------------------------------------------------------
@njit(cache=True)
def _soft_dp_segments(p: np.ndarray, u: float, g: int, bias: float):
    """Semi-Markov Viterbi over 5 ms keying probabilities (all-off model has score 0)."""
    n = len(p)
    cum = np.zeros(n + 1)
    for i in range(n):
        v = min(0.985, max(0.015, p[i]))
        cum[i + 1] = cum[i] + (np.log(v / (1.0 - v)) - bias) * 6.0 / u
    start = np.zeros(n + 1)
    end = np.full(n + 1, -1.0e8)
    prev = np.full(n + 1, -1, np.int64)
    begin = prev.copy()
    code = prev.copy()
    gap = prev.copy()
    for j in range(1, n + 1):
        for k in (1, 3):
            target = k * u - 0.70
            sd = 0.135 * k * u + 1.15
            d_lo = max(3, int(target - 2.6 * sd))
            d_hi = min(j, int(target + 2.6 * sd))
            for d in range(d_lo, d_hi + 1):
                score = start[j - d] + cum[j] - cum[j - d] - ((d - target) / sd) ** 2 - 0.6
                if score > end[j]:
                    end[j] = score
                    begin[j] = j - d
                    code[j] = k
        for k in (1, g, g + 4):
            target = k * u + 0.70
            sd = 0.10 * k * u + 1.25
            d_lo = max(3, int(target - 2.8 * sd))
            d_hi = min(j, int(target + 2.8 * sd))
            for d in range(d_lo, d_hi + 1):
                score = end[j - d] - ((d - target) / sd) ** 2
                if score > start[j]:
                    start[j] = score
                    prev[j] = j - d
                    gap[j] = k
    j = int(np.argmax(end))
    val = end[j]
    # Collect reversed sequence
    cnt = 0
    jj = j
    while jj > 0:
        cnt += 1
        jj = prev[begin[jj]]
    out = np.empty((cnt, 4), np.int64)
    idx = cnt - 1
    while j > 0:
        k = begin[j]
        out[idx, 0] = k
        out[idx, 1] = j
        out[idx, 2] = code[j]
        out[idx, 3] = gap[k]
        idx -= 1
        j = prev[k]
    return val, out


def decode_soft_dp_detailed(prob_5ms: np.ndarray, unit_s: float, bias: float = -0.5, wide: bool = False) -> dict:
    """Level 1 default decoder: exact semi-Markov soft-duration DP matching stage3/soft.py.

    Also records raw dot/dash patterns for every emitted '?' so unknown patterns can be
    distinguished from the legitimate '?' Morse code ('..--..').
    """
    p = np.asarray(prob_5ms, dtype=np.float64)
    u = float(np.clip(unit_s * 200.0, 5.0, 20.0))
    candidates = [u * z for z in ([0.9, 0.95, 1.0, 1.05, 1.1] if wide else [1.0])]
    best = -1e12
    best_text = ''
    best_unknown = []
    best_gap = 3
    for w in candidates:
        for g in (3, 4):
            val, seq = _soft_dp_segments(p, float(w), int(g), float(bias))
            if val * w <= best:
                continue
            best = val * w
            best_gap = g
            if len(seq) < 3:
                best_text = ''
                best_unknown = []
                continue
            chars = []
            unknown = []
            cur = []
            for row in seq:
                mark = int(row[2])
                pause = int(row[3])
                if pause > 1:
                    pat = ''.join(cur)
                    ch = INV_MORSE.get(pat, '?')
                    if pat not in INV_MORSE:
                        unknown.append({'char_pos': len(chars), 'pattern': pat, 'is_valid_qmark': False})
                    elif ch == '?':
                        unknown.append({'char_pos': len(chars), 'pattern': pat, 'is_valid_qmark': True})
                    chars.append(ch)
                    cur = []
                    if pause >= 7:
                        chars.append(' ')
                cur.append('.' if mark == 1 else '-')
            if cur:
                pat = ''.join(cur)
                ch = INV_MORSE.get(pat, '?')
                if pat not in INV_MORSE:
                    unknown.append({'char_pos': len(chars), 'pattern': pat, 'is_valid_qmark': False})
                elif ch == '?':
                    unknown.append({'char_pos': len(chars), 'pattern': pat, 'is_valid_qmark': True})
                chars.append(ch)
            best_text = ''.join(chars)
            best_unknown = unknown
    return {
        'text': best_text,
        'gap_chosen': best_gap,
        'question_marks_and_unknowns': best_unknown,
    }


def decode_soft_dp(prob_5ms: np.ndarray, unit_s: float, bias: float = -0.5, wide: bool = False) -> str:
    return decode_soft_dp_detailed(prob_5ms, unit_s, bias=bias, wide=wide)['text']


# ---------------------------------------------------------------------------
# Level 1 (Simple Baseline): Binary threshold segmenter (retained for comparison)
# ---------------------------------------------------------------------------
def decode_simple_threshold(prob_5ms: np.ndarray, unit_s: float, bias: float = -0.5) -> str:
    """Simple binary threshold segmenter (explicitly NOT semi-Markov DP; retained for comparison)."""
    p = np.asarray(prob_5ms, dtype=np.float64)
    thr = 1.0 / (1.0 + np.exp(bias)) if bias != -0.5 else 0.5
    on = (p >= thr).astype(np.int8)
    diff = np.diff(np.r_[0, on, 0])
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    if len(starts) == 0:
        return ''
    unit_frames = max(2.0, unit_s * 200.0)
    durs = (ends - starts) / unit_frames
    gaps = (starts[1:] - ends[:-1]) / unit_frames

    out = []
    cur = []
    for k, d in enumerate(durs):
        if d < 0.35:
            continue
        cur.append('-' if d >= 1.95 else '.')
        if k < len(gaps):
            g = gaps[k]
            if g >= 5.2:
                out.append(INV_MORSE.get(''.join(cur), '?'))
                out.append(' ')
                cur = []
            elif g >= 2.1:
                out.append(INV_MORSE.get(''.join(cur), '?'))
                cur = []
    if cur:
        out.append(INV_MORSE.get(''.join(cur), '?'))
    return ''.join(out).strip()


# ---------------------------------------------------------------------------
# Level 2: Fixed-Clock Dictionary-Free DP (port of dp.py:blind)
# ---------------------------------------------------------------------------
def decode_fixed_clock_dp(cell_probs: np.ndarray) -> str:
    """Dictionary-free DP over legal Morse letters/punctuation with 4/8-cell gaps."""
    v = np.asarray(cell_probs, dtype=np.float64)
    n = len(v)
    dp = {0: (0.0, '')}
    chars = {k: np.array([int(b) for b in encode_morse(k)], dtype=np.float64)
             for k in MORSE_TABLE if k not in '0123456789?'}
    for i in range(n):
        if i not in dp:
            continue
        score, prefix = dp[i]
        for ch, bits in chars.items():
            j = i + len(bits)
            if j > n:
                continue
            val = score + float(np.dot(bits, np.clip(v[i:j] - 0.5, -0.5, 0.5)))
            gaps = [0] if j == n else [g for g in (4, 8) if j + g < n]
            for g in gaps:
                nxt = j + g
                if val > dp.get(nxt, (-1e9, ''))[0]:
                    dp[nxt] = (val, prefix + ch + (' ' if g == 8 else ''))
    return dp.get(n, (0.0, ''))[1]


# ---------------------------------------------------------------------------
# Level 3: Optional CMUdict Word Lattice (port of stage4a/words4.py)
# ---------------------------------------------------------------------------
def load_cmudict(cmudict_path: str | Path | None = None) -> tuple[dict | None, str]:
    """Load CMUdict words grouped by Morse cell length.

    Accepts a plain text cmudict.dict, a cmudict .whl file, or an installed `cmudict` package.
    Returns (by_len_dict, source_description) or (None, reason) if unavailable.
    """
    lines = None
    src = ''

    def _read_path(p: Path):
        if p.suffix.lower() == '.whl' or p.suffix.lower() == '.zip':
            with zipfile.ZipFile(p) as z:
                return z.read('cmudict/data/cmudict.dict').decode('utf-8', errors='ignore').splitlines()
        return p.read_text(encoding='utf-8', errors='ignore').splitlines()

    if cmudict_path:
        p = Path(cmudict_path)
        if not p.exists():
            return None, f'Specified CMUdict path not found: {p}'
        lines = _read_path(p)
        src = str(p.name)
    else:
        # 1. Try installed python `cmudict` package
        try:
            import cmudict as _cmu
            words_raw = sorted({w.upper() for w in _cmu.dict().keys() if re.fullmatch('[A-Z]+', w.upper())})
            lines = words_raw
            src = 'python package cmudict'
        except Exception:
            pass
        # 2. Try standard wheel locations
        if lines is None:
            rel_dir = Path(__file__).resolve().parent
            candidates = [
                rel_dir / 'cmudict-1.1.3-py3-none-any.whl',
                rel_dir / 'dsp' / 'cmudict-1.1.3-py3-none-any.whl',
                Path(tempfile.gettempdir()) / 'cmudict-1.1.3-py3-none-any.whl',
            ]
            for c in candidates:
                if c.exists():
                    lines = _read_path(c)
                    src = c.name
                    break

    if lines is None:
        return None, 'CMUdict not found (install `pip install cmudict` or pass `--cmudict path/to/cmudict.dict|.whl`)'

    words_by_len = defaultdict(list)
    seen = set()
    for line in lines:
        s = line.strip()
        if not s or s.startswith(';;;'):
            continue
        w = s.split()[0].upper()
        if re.fullmatch('[A-Z]+', w) and w not in seen:
            seen.add(w)
            words_by_len[len(encode_morse(w))].append(w)

    by_len = {}
    for length, ws in words_by_len.items():
        if length > 150:
            continue
        ws_sorted = sorted(ws)
        by_len[length] = (ws_sorted, np.array([list(encode_morse(w)) for w in ws_sorted], dtype=np.int8))
    return by_len, src


def decode_lexicon_lattice(cell_probs: np.ndarray, by_len: dict, fragments: bool = True) -> list[tuple[int, int, str]]:
    """Exact port of stage4a/words4.py:lattice over fixed-clock cell probabilities."""
    p = np.asarray(cell_probs, dtype=np.float64)
    n = len(p)
    score = p - 0.5
    starts = [0] + [i for i in range(13, n - 4) if float(np.mean(p[i - 8:i])) < 0.36]
    ends = [i - 8 for i in starts[1:]] + [n]
    best = {0: (0.0, [])}
    for i in starts:
        if i not in best:
            continue
        val, hyp = best[i]
        for j in ends:
            if j < i + 1:
                continue
            choices = []
            for suffix in (['', '.', ','] if j == n else ['']):
                tail = ('0000' + encode_morse(suffix)) if suffix else ''
                l = j - i - len(tail)
                if l not in by_len:
                    continue
                names, bits = by_len[l]
                a = bits @ score[i:i + l]
                idx = int(a.argmax())
                add = float(np.array(list(tail), dtype=np.int8) @ score[i + l:j]) if tail else 0.0
                choices.append((float(a[idx]) + add, names[idx] + suffix))
            if fragments and (i == 0 or j == n) and (j - i) <= 38:
                txt = decode_fixed_clock_dp(p[i:j])
                if txt and ' ' not in txt and len(encode_morse(txt)) == (j - i):
                    enc = np.array(list(encode_morse(txt)), dtype=np.int8)
                    choices.append((float(enc @ score[i:j]) - 0.25, '[' + txt + ']'))
            if choices:
                a_best, w_best = max(choices)
                dest = j + 8 if j < n else j
                if val + a_best - 0.65 > best.get(dest, (-1e6, []))[0]:
                    best[dest] = (val + a_best - 0.65, hyp + [(i, j, w_best)])
    return best.get(n, (0.0, []))[1]
