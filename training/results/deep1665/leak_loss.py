import sys
sys.argv = ['x']
sys.path.insert(0, '/home/roman/jev-slm/training')
import ax_deep_test as D, json, numpy as np
from tokenizers import Tokenizer

tok = Tokenizer.from_file(D.TOK_DATASET)
cfg = D.A.load_cfg()
p = D.load('1665', cfg)
lt, _, _ = D.make_loss_fn(cfg)
T = 512


def loss_of(text):
    ids = tok.encode(text).ids[:T - 1]
    ids = np.asarray([D.BOS] + ids + [D.PAD] * (T - 1 - len(ids)), dtype=np.int32)
    l, n = lt(p, ids)
    return float(l)


car = [json.loads(l) for l in open('/home/roman/jev-slm/training/data/sft_carveout.jsonl')]
L = np.array([loss_of(r['prompt'] + '\n' + r['thought'] + '\n' + r['target']) for r in car])
print('carveout texts: n=%d mean=%.3f median=%.3f p10=%.3f p90=%.3f' % (len(L), L.mean(), np.median(L), np.percentile(L, 10), np.percentile(L, 90)))
for s in ('J', 'S', 'D'):
    w = np.array([loss_of(tok.decode(D.read_records(s, tail=8)['tail'][i][:T].tolist())) for i in range(8)])
    print(s, 'windows: mean=%.3f' % w.mean())
tr = [json.loads(l) for l in open('/home/roman/jev-slm/training/data/sft_train_clean.jsonl')]
Lt = np.array([loss_of(r['prompt'] + '\n' + r['thought'] + '\n' + r['target']) for r in tr])
print('sft_train_clean: n=%d mean=%.3f median=%.3f' % (len(Lt), Lt.mean(), np.median(Lt)))
