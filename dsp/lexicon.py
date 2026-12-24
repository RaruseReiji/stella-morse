from codebook import *
import numpy as np, zipfile, tempfile, pathlib, re, os
from collections import defaultdict

words = defaultdict(list)
_warned = False


def _load_words():
    # 1. Explicit CMUDICT_PATH env var
    env_p = os.environ.get('CMUDICT_PATH', '').strip()
    candidates = [pathlib.Path(env_p)] if env_p else []
    here = pathlib.Path(__file__).resolve().parent
    candidates += [
        here / 'cmudict-1.1.3-py3-none-any.whl',
        here.parent / 'cmudict-1.1.3-py3-none-any.whl',
        pathlib.Path(tempfile.gettempdir()) / 'cmudict-1.1.3-py3-none-any.whl',
    ]
    for p in candidates:
        if p.exists():
            if p.suffix.lower() in ('.whl', '.zip'):
                with zipfile.ZipFile(p) as z:
                    data = z.read('cmudict/data/cmudict.dict').decode('utf-8', errors='ignore').splitlines()
            else:
                data = p.read_text(encoding='utf-8', errors='ignore').splitlines()
            for w in sorted(set(line.split()[0].upper() for line in data if line.strip() and not line.startswith(';;;'))):
                if re.fullmatch('[A-Z]+', w):
                    words[len(encode(w))].append(w)
            return
    # 2. Installed cmudict package
    try:
        import cmudict as _cmu
        for w in sorted(set(k.upper() for k in _cmu.dict().keys())):
            if re.fullmatch('[A-Z]+', w):
                words[len(encode(w))].append(w)
    except Exception:
        pass


_load_words()


def rank(word, v, amp, tones):
    global _warned
    suffix = '.' if word.endswith('.') else ''
    if not words:
        if not _warned:
            print('[lexicon] CMUdict not found (set CMUDICT_PATH or install `cmudict`); skipping word ranking.')
            _warned = True
        return
    scores = []
    for w in words[len(encode(word.rstrip('.')))]:
        bits = encode(w + suffix)
        val = .22 * np.dot(np.array(list(bits), int), np.clip(v / amp - .5, -.5, .5))
        for g in re.finditer('1+', bits):
            n = len(g.group())
            val += (tones[n // 2, g.start()] / amp - (.45 if n == 1 else .41)) * n ** .6
        scores.append((val, w + suffix))
    order = [w for _, w in sorted(scores, reverse=True)]
    print(word, order.index(word) + 1 if word in order else '-', len(order), order[:6])
