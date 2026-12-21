"""Точная проверка утечки carve-out в J: для каждого документа carve-out — доля 12-грамм, найденных в J-потоке,
и позиции совпадений (начало = шаблон/каталог, середина/конец = содержание эпизода)."""
import sys, json, numpy as np
sys.argv = ['x']
sys.path.insert(0, '/home/roman/jev-slm/training')
import ax_deep_test as D
from tokenizers import Tokenizer
import numpy as np

K = 12
P = np.uint64(1000003)
W = np.array([pow(int(P), K - 1 - j, 1 << 64) for j in range(K)], dtype=np.uint64)
TOK = Tokenizer.from_file(D.TOK_DATASET)


def hashes(arr):
    """uint64 hash каждого 12-окна (arr: 1-D uint32)."""
    n = len(arr) - K + 1
    out = np.empty(n, dtype=np.uint64)
    sw = np.lib.stride_tricks.sliding_window_view(arr, K)
    for i in range(0, n, 2_000_000):
        w = sw[i:i + 2_000_000].astype(np.uint64)
        out[i:i + w.shape[0]] = w @ W
    return out


# J-поток целиком
jfiles = D.stream_files('J')
jarr = np.concatenate([np.asarray(np.memmap(f, dtype=np.uint32, mode='r')) for f in jfiles]).astype(np.uint32)
print('J tokens', len(jarr), 'files', len(jfiles))
jh = np.sort(hashes(jarr.astype(np.int64).astype(np.uint32)))
print('J hashes', len(jh))

car = [json.loads(l) for l in open('/home/roman/jev-slm/training/data/sft_carveout.jsonl')]
per = []
for i, r in enumerate(car):
    txt = (r['prompt'] + '\n' + r['thought'] + '\n' + r['target'])
    ids = np.asarray(TOK.encode(txt).ids, dtype=np.uint32)
    if len(ids) < K:
        continue
    h = hashes(ids)
    idx = np.searchsorted(jh, h)
    idx = np.clip(idx, 0, len(jh) - 1)
    hit = jh[idx] == h
    nh = int(hit.sum())
    if nh:
        pos = np.nonzero(hit)[0]
        # нормализованные позиции совпадений (0..1 по документу)
        frac = pos / max(len(ids) - K, 1)
    else:
        frac = np.array([])
    per.append({'i': i, 'n_tok': int(len(ids)), 'n_ngram': int(len(h)), 'hit': nh,
                'hit_frac': nh / max(len(h), 1),
                'first_hit_frac': float(frac.min()) if nh else None,
                'last_hit_frac': float(frac.max()) if nh else None,
                'mean_hit_frac': float(frac.mean()) if nh else None,
                'task': r.get('family') or r.get('kind') or r.get('id')})
hitf = np.array([p['hit_frac'] for p in per])
print('docs', len(per), 'with >=1 hit', int((hitf > 0).sum()), 'mean hit_frac %.3f' % hitf.mean())
for q in (10, 25, 50, 75, 90, 95, 100):
    print('  hit_frac p%d = %.3f' % (q, np.percentile(hitf, q)))
top = sorted(per, key=lambda x: -x['hit_frac'])[:12]
print('топ-документы по hit_frac:')
for t in top:
    print('  ', t)
# где находятся совпадения: распределение first_hit_frac по хитам
fh = np.array([p['first_hit_frac'] for p in per if p['first_hit_frac'] is not None])
print('first_hit_frac: p10=%.2f p50=%.2f p90=%.2f' % (np.percentile(fh, 10), np.percentile(fh, 50), np.percentile(fh, 90)) if len(fh) else 'нет')
json.dump({'per_doc': per, 'summary': {'docs': len(per), 'with_hit': int((hitf > 0).sum()), 'mean_hit_frac': float(hitf.mean()),
                                         'p50': float(np.percentile(hitf, 50)), 'p90': float(np.percentile(hitf, 90)),
                                         'p95': float(np.percentile(hitf, 95)), 'max': float(hitf.max())}},
          open('/home/roman/jev-slm/training/results/deep1665/leak_carveout_detail.json', 'w'), ensure_ascii=False)
