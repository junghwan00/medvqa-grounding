import os, re, numpy as np, pandas as pd
D = os.environ.get('DIR', f"/data/{os.environ.get('USER','user')}")
STOP = {'a','an','the','of','in','on','is','are','and','with','to','this','it','at','by','for','there'}
toks = lambda t: re.findall(r'[a-z0-9]+', str(t).lower().replace('-', ' '))
def key(t): return [w for w in toks(t) if w not in STOP] or toks(t)
ANTI = [('left','right'),('upper','lower'),('anterior','posterior'),('superior','inferior'),('increased','decreased'),('bilateral','unilateral'),('pa','ap'),('axial','coronal'),('axial','sagittal'),('coronal','sagittal')]
def contra(g, a):
    G, A = set(toks(g)), set(toks(a))
    return any((u in G and v in A and u not in A) or (v in G and u in A and v not in A) for u, v in ANTI)
def rec(g, a, anti):
    if anti and contra(g, a): return 0.0
    G, A = set(key(g)), set(key(a)); return len(G & A) / len(G) if G else 0.0
rd = lambda n: pd.read_csv(f'{D}/{n}', keep_default_na=False) if os.path.exists(f'{D}/{n}') else None
F = {'일반2e s0': 'vqa_v5b_llavamed_ft_image_results.csv', '일반2e s1': 'vqa_v5b_llavamed_ft_image_s1_results.csv', '일반2e s2': 'vqa_v5b_llavamed_ft_image_s2_results.csv',
     '방법1 2e': 'vqa_v5b_llavamed_ft_image_debias_results.csv', '방법2 2e': 'vqa_v5b_llavamed_ft_image_rw_results.csv',
     '일반5e s10': 'vqa_v5b_llavamed_ft_image_s10_results.csv', '일반5e s11': 'vqa_v5b_llavamed_ft_image_s11_results.csv', '일반5e s12': 'vqa_v5b_llavamed_ft_image_s12_results.csv',
     '방법1 5e': 'vqa_v5b_llavamed_ft_image_s10_debias_results.csv', '방법2 5e(주관식용)': 'vqa_v5b_llavamed_ft_image_s10_rwopen_results.csv'}
t0 = rd(F['일반2e s0']); keys = set(zip(t0['split'], t0['idx'].astype(int)))
sel = lambda df: df[[(s, int(i)) in keys for s, i in zip(df['split'], df['idx'])]]
M = {'파인튜닝 전': sel(rd('vqa_v5b_results.csv'))}
for k, f in F.items():
    d = rd(f)
    if d is not None: M[k] = d
q = rd('vqa_v5b_qwen35-4b_results.csv')
if q is not None: M['Qwen3.5-4B'] = sel(q)
TH = [0.3, 0.5, 0.7, 1.0]
print('주관식 정확도(%), 평가 439문제 중 주관식만. 기준=정답 핵심단어 중 답에 들어있는 비율이 이 값 이상이면 맞음')
print('반의어 처리 없음(기존) / 있음(수정) 비교\n')
print(f"{'모델':<20}" + ''.join(f'{"기존"+str(t):>9}' for t in TH) + ''.join(f'{"수정"+str(t):>9}' for t in TH))
for name, df in M.items():
    g = df['gt_answer'].astype(str).str.strip().str.lower(); d = df[~g.isin(['yes', 'no'])]
    row = []
    for anti in (False, True):
        r = np.array([rec(x, y, anti) for x, y in zip(d['gt_answer'], d['answer_original'].astype(str))])
        row += [100 * np.mean(r >= t - 1e-9) for t in TH]
    print(f'{name:<20}' + ''.join(f'{v:9.1f}' for v in row) + f'   (n={len(d)})')
chg = 0; tot = 0
for name, df in M.items():
    g = df['gt_answer'].astype(str).str.strip().str.lower(); d = df[~g.isin(['yes', 'no'])]
    for x, y in zip(d['gt_answer'], d['answer_original'].astype(str)):
        tot += 1; chg += int(rec(x, y, False) >= 0.5 and rec(x, y, True) < 0.5)
print(f'\n반의어 처리로 맞음 -> 틀림으로 바뀐 답: {chg}개 / 전체 주관식 답 {tot}개')
