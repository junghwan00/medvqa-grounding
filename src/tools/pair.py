import pandas as pd
from math import comb
a = pd.read_csv('vqa_v5b_baseline_image_testsubset_scored.csv', keep_default_na=False)
b = pd.read_csv('vqa_v5b_llavamed_ft_image_results_scored.csv', keep_default_na=False)
m = a.merge(b, on=['split', 'idx'], suffixes=('_b', '_a'))
print('짝지은 문제 수', len(m))
def pv(n, k):
    k = min(k, n - k)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
for c in ['original', 'fullmask', 'replaced']:
    x = m[m['rep_status_b'] == 'ok'] if c == 'replaced' else m
    pa = x['ok_' + c + '_a'].astype(str) == 'True'
    pb = x['ok_' + c + '_b'].astype(str) == 'True'
    up = int((pa & ~pb).sum()); dn = int((~pa & pb).sum())
    print(c, '| 새로 맞힘', up, '| 새로 틀림', dn, '| 차이가 우연일 확률 %.3f' % pv(up + dn, up))
