import sys
import pandas as pd
from math import comb
a = pd.read_csv('vqa_v5b_baseline_image_testsubset_scored.csv', keep_default_na=False)
b = pd.read_csv(sys.argv[1], keep_default_na=False)
m = a.merge(b, on=['split', 'idx'], suffixes=('_b', '_a'))
print('짝지은 문제 수', len(m), '| 파일', sys.argv[1])
def pv(n, k):
    k = min(k, n - k)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
def ok(x, c, s):
    return x['ok_' + c + s].astype(str) == 'True'
for c in ['original', 'fullmask', 'replaced']:
    x = m[m['rep_status_b'] == 'ok'] if c == 'replaced' else m
    pa = ok(x, c, '_a'); pb = ok(x, c, '_b')
    up = int((pa & ~pb).sum()); dn = int((~pa & pb).sum())
    print(c, '| 전 %.1f%% -> 후 %.1f%%' % (pb.mean() * 100, pa.mean() * 100), '| 새로 맞힘', up, '| 새로 틀림', dn, '| 우연일 확률 %.3f' % pv(up + dn, up))
for s, nm in (('_b', '가르치기 전'), ('_a', '가르친 뒤')):
    o = ok(m, 'original', s); f = ok(m, 'fullmask', s)
    print('원본 정답 중 가려도 계속 맞힘', nm, '%.1f%% (n=%d)' % (f[o].mean() * 100, o.sum()))
