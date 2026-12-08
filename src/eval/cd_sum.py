import os, re, numpy as np, pandas as pd
D = os.environ.get('DIR', '/data/' + os.environ.get('USER', 'user'))
STOP = {'a','an','the','of','in','on','is','are','and','with','to','this','it','at','by','for','there'}
toks = lambda t: re.findall(r'[a-z0-9]+', str(t).lower().replace('-', ' '))
key = lambda t: [w for w in toks(t) if w not in STOP] or toks(t)
ANTI = [('left','right'),('upper','lower'),('anterior','posterior'),('superior','inferior'),('increased','decreased'),('bilateral','unilateral'),('pa','ap'),('axial','coronal'),('axial','sagittal'),('coronal','sagittal')]
def rec(g, a):
    G, A = set(toks(g)), set(toks(a))
    if any((u in G and v in A and u not in A) or (v in G and u in A and v not in A) for u, v in ANTI): return 0.0
    G, A = set(key(g)), set(key(a)); return len(G & A) / len(G) if G else 0.0
pref = lambda t: 'yes' if str(t).strip().lower().startswith('yes') else ('no' if str(t).strip().lower().startswith('no') else 'other')
rd = lambda n: pd.read_csv(f'{D}/{n}', keep_default_na=False) if os.path.exists(f'{D}/{n}') else None
t0 = rd('vqa_v5b_llavamed_ft_image_results.csv'); keys = set(zip(t0['split'], t0['idx'].astype(int)))
base = rd('vqa_v5b_results.csv'); base = base[[(s, int(i)) in keys for s, i in zip(base['split'], base['idx'])]]
M = {'파인튜닝 전 (기본 방식)': base, '일반 파인튜닝 2에폭 s0': t0}
for a in ('0.5', '1.0', '2.0'):
    d = rd(f'vqa_cd_a{a}_results.csv')
    if d is not None: M[f'파인튜닝 전 + CD alpha={a}'] = d
print('Contrastive decoding 결과 (평가 439문제, 원본 사진, 파인튜닝 안 한 LLaVA-Med에 적용)\n')
print(f"{'방식':<30}{'n(예/아니오)':>12}{'정확도':>8}{'yes예측%':>10}{'yes정답을 맞힘':>14}{'no정답을 맞힘':>14}{'n(주관식)':>10}{'주관식(규칙)':>12}")
for name, df in M.items():
    g = df['gt_answer'].astype(str).str.strip().str.lower(); isy = g.isin(['yes', 'no'])
    y, o = df[isy], df[~isy]; gy = g[isy]; p = y['answer_original'].map(pref)
    acc = (p == gy).mean() * 100; yp = (p == 'yes').mean() * 100
    ry = ((p == 'yes') & (gy == 'yes')).sum() / max((gy == 'yes').sum(), 1) * 100; rn = ((p == 'no') & (gy == 'no')).sum() / max((gy == 'no').sum(), 1) * 100
    oa = np.mean([rec(a, b) >= 0.5 for a, b in zip(o['gt_answer'], o['answer_original'].astype(str))]) * 100 if len(o) else float('nan')
    print(f"{name:<30}{len(y):>12}{acc:>8.1f}{yp:>10.1f}{ry:>14.1f}{rn:>14.1f}{len(o):>10}{oa:>12.1f}")
print('\n설명: yes예측% = 모델이 yes라고 답한 비율(정답 yes 비율과 비교). 정답 비율은 평가 문제에서 yes가', f"{(t0['gt_answer'].astype(str).str.lower()=='yes').sum()}개, no가 {(t0['gt_answer'].astype(str).str.lower()=='no').sum()}개.")
