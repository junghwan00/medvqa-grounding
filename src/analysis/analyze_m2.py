# 합친 학습 + 방법 1/2 + SLAKE 단독 결과 요약 (이전 실험과 같은 채점 규칙)
# 실행: python analyze_m2.py            (DIR 환경변수 = 결과 CSV 폴더, 기본 현재 폴더)
import os, re, numpy as np, pandas as pd
D = os.environ.get('DIR', '.')
STOP = {'a','an','the','of','in','on','is','are','and','with','to','this','it','at','by','for','there'}
toks = lambda t: re.findall(r'[a-z0-9]+', str(t).lower().replace('-', ' '))
def key(t): return [w for w in toks(t) if w not in STOP] or toks(t)
ANTI = [('left','right'),('upper','lower'),('anterior','posterior'),('superior','inferior'),('increased','decreased'),('bilateral','unilateral'),('pa','ap'),('axial','coronal'),('axial','sagittal'),('coronal','sagittal')]
def contradict(g, a):
    G, A = set(toks(g)), set(toks(a)); return any((u in G and v in A and u not in A) or (v in G and u in A and v not in A) for u, v in ANTI)
def recall(g, a, anti):
    if anti and contradict(g, a): return 0.0
    g, a = set(key(g)), set(key(a)); return len(g & a) / len(g) if g else 0.0
def pref(t):
    t = str(t).strip().lower(); return 'yes' if t.startswith('yes') else ('no' if t.startswith('no') else 'other')
def ok(df, col, anti):
    if col not in df: return pd.Series(np.nan, index=df.index)
    g = df['gt_answer'].astype(str).str.strip().str.lower(); yn = g.isin(['yes', 'no']); a = df[col].astype(str)
    rec = pd.Series([recall(x, y, anti) for x, y in zip(df['gt_answer'], a)], index=df.index)
    return (a.map(pref) == g).where(yn, rec >= 0.5).astype(float)
def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n))/d; h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return 100*(c-h), 100*(c+h)
RUNS = [  # (이름, VQA-RAD 파일, SLAKE 파일)
    ('합친 일반(2에폭)', 'vqa_v5b_llavamed_ft_merged_results.csv', 'slake_llavamed_ft_merged_results.csv'),
    ('합친 일반(재평가)', 'vqa_v5b_llavamed_ft_merged_e2_results.csv', 'slake_llavamed_ft_merged_e2_results.csv'),
    ('합친+방법1', 'vqa_v5b_llavamed_ft_merged_debias_e2_results.csv', 'slake_llavamed_ft_merged_debias_e2_results.csv'),
    ('합친+방법2', 'vqa_v5b_llavamed_ft_merged_rwopen_e2_results.csv', 'slake_llavamed_ft_merged_rwopen_e2_results.csv'),
    ('SLAKE 단독', 'vqa_v5b_llavamed_ft_slakeonly_e2_results.csv', 'slake_llavamed_ft_slakeonly_e2_results.csv'),
]
CON = [('원본', 'answer_original'), ('전체가림', 'answer_fullmask'), ('섞기', 'answer_shuffle'), ('질문만', 'answer_absent')]
def load(f):
    p = f"{D}/{f}"
    return pd.read_csv(p, keep_default_na=False) if os.path.exists(p) else None
def summarize(df, anti):
    out = {}
    g = df['gt_answer'].astype(str).str.strip().str.lower(); yn = g.isin(['yes', 'no'])
    for qt, m in (('예/아니오', yn), ('주관식', ~yn)):
        sub = df[m]; r = {'n': len(sub)}
        for nm, col in CON:
            s = ok(sub, col, anti)
            if s.notna().any(): r[nm] = 100 * s.mean(); r[nm + '_ci'] = wilson(s.sum(), s.notna().sum())
        if '원본' in r and '전체가림' in r: r['Δ'] = r['원본'] - r['전체가림']
        if qt == '예/아니오':
            for nm, col in CON[1:]:
                if col in sub: r['yes비율_' + nm] = 100 * (sub[col].astype(str).map(pref) == 'yes').mean()
            r['정답yes비율'] = 100 * (g[m] == 'yes').mean()
        out[qt] = (r, sub)
    return out
def boot_diff(a, b, fn, B=2000, seed=0):
    # a, b: 같은 문항 순서의 0/1 배열 쌍 (원본, 가림) 두 모델. fn(a)-fn(b) 의 부트스트랩 신뢰구간
    rng = np.random.default_rng(seed); n = len(a[0]); vals = []
    for _ in range(B):
        i = rng.integers(0, n, n); vals.append(fn([x[i] for x in a]) - fn([x[i] for x in b]))
    return np.percentile(vals, [2.5, 97.5])
res, raw = {}, {}
for name, fr, fs in RUNS:
    for ds, f, anti in (('VQA-RAD', fr, True), ('SLAKE', fs, True)):
        df = load(f)
        if df is None or len(df) < 20: continue
        res[(name, ds)] = summarize(df, anti); raw[(name, ds)] = (df, anti)
lines = []
for ds in ('VQA-RAD', 'SLAKE'):
    for qt in ('예/아니오', '주관식'):
        lines.append(f"\n### {ds} {qt}")
        lines.append("| 실험 | n | 원본 | 전체가림 | 가림 하락 Δ | 섞기 | 질문만 | 가림 때 yes 비율 | 섞기 때 yes 비율 |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for name, _, _ in RUNS:
            if (name, ds) not in res: continue
            r = res[(name, ds)][qt][0]
            fm = lambda k: (f"{r[k]:.1f}" if k in r else "-")
            lo, hi = r.get('원본_ci', (np.nan, np.nan))
            lines.append(f"| {name} | {r['n']} | {fm('원본')} ({lo:.1f}~{hi:.1f}) | {fm('전체가림')} | {fm('Δ')} | {fm('섞기')} | {fm('질문만')} | {fm('yes비율_전체가림')} | {fm('yes비율_섞기')} |")
# 합친 일반 대비 차이 (같은 문항 쌍체 부트스트랩)
lines.append("\n### 합친 일반(2에폭) 대비 차이 (쌍체 부트스트랩 95% 구간, %p)")
lines.append("| 비교 | 데이터 | 유형 | 원본 정확도 차이 | Δ 차이 |")
lines.append("|---|---|---|---|---|")
base = '합친 일반(2에폭)'
for name, _, _ in RUNS[1:]:
    for ds, kcols in (('VQA-RAD', ['split', 'idx']), ('SLAKE', ['idx'])):
        if (name, ds) not in raw or (base, ds) not in raw: continue
        (d1, anti), (d0, _) = raw[(name, ds)], raw[(base, ds)]
        m = d1.merge(d0, on=kcols, suffixes=('_n', '_b'))
        if len(m) == 0: continue
        for qt in ('예/아니오', '주관식'):
            g = m['gt_answer_b'].astype(str).str.strip().str.lower(); isyn = g.isin(['yes', 'no'])
            mm = m[isyn] if qt == '예/아니오' else m[~isyn]
            if len(mm) < 10: continue
            def sc(sfx, col):
                t = pd.DataFrame({'gt_answer': mm['gt_answer' + sfx], col: mm[col + sfx]}); return ok(t, col, anti).values
            on, mn = sc('_n', 'answer_original'), sc('_n', 'answer_fullmask'); ob, mb = sc('_b', 'answer_original'), sc('_b', 'answer_fullmask')
            d_acc = 100 * (on.mean() - ob.mean()); d_del = 100 * ((on.mean() - mn.mean()) - (ob.mean() - mb.mean()))
            ci1 = 100 * boot_diff([on], [ob], lambda x: x[0].mean()); ci2 = 100 * boot_diff([on, mn], [ob, mb], lambda x: x[0].mean() - x[1].mean())
            lines.append(f"| {name} − 일반 | {ds} | {qt} (n={len(mm)}) | {d_acc:+.1f} ({ci1[0]:+.1f}~{ci1[1]:+.1f}) | {d_del:+.1f} ({ci2[0]:+.1f}~{ci2[1]:+.1f}) |")
txt = "\n".join(lines); print(txt)
open(f"{D}/m2_summary.md", 'w', encoding='utf-8').write(txt)
