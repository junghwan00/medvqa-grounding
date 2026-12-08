# SLAKE 결과 요약: 예/아니오와 주관식 따로, 사진 조건별 하락(VRS), 질문만 줬을 때 yes 비율, 사진 기반 정답 비율
import os, re, numpy as np, pandas as pd
D = os.environ.get('OUTDIR', f"/data/{os.environ.get('USER','user')}")
STOP = {'a','an','the','of','in','on','is','are','and','with','to','this','it','at','by','for','there'}
toks = lambda t: re.findall(r'[a-z0-9]+', str(t).lower().replace('-', ' '))
def key(t): return [w for w in toks(t) if w not in STOP] or toks(t)
ANTI = [('left','right'),('upper','lower'),('anterior','posterior'),('superior','inferior'),('increased','decreased'),('bilateral','unilateral'),('pa','ap'),('axial','coronal'),('axial','sagittal'),('coronal','sagittal')]
def contradict(g, a):
    G, A = set(toks(g)), set(toks(a)); return any((u in G and v in A and u not in A) or (v in G and u in A and v not in A) for u, v in ANTI)
def recall(g, a):
    if contradict(g, a): return 0.0
    g, a = set(key(g)), set(key(a)); return len(g & a) / len(g) if g else 0.0
def pref(t):
    t = str(t).strip().lower(); return 'yes' if t.startswith('yes') else ('no' if t.startswith('no') else 'other')
def ok(df, col):
    g = df['gt_answer'].astype(str).str.strip().str.lower(); yn = g.isin(['yes', 'no']); a = df[col].astype(str)
    rec = pd.Series([recall(x, y) for x, y in zip(df['gt_answer'], a)], index=df.index)
    return (a.map(pref) == g).where(yn, rec >= 0.5).astype(float)
CONDS = [('원본', 'answer_original'), ('가림', 'answer_fullmask'), ('섞기', 'answer_shuffle'), ('질문만', 'answer_absent')]
def ci(p, n): return 196 * np.sqrt(p * (1 - p) / n) if n else np.nan
rows, brk = [], []
for tag, name in (('llava', 'LLaVA-Med 1.5 (파인튜닝 전)'), ('qwen', 'Qwen3.5-4B')):
    f = f"{D}/slake_{tag}_results.csv"
    if not os.path.exists(f): continue
    df = pd.read_csv(f, keep_default_na=False)
    yn = df['gt_answer'].astype(str).str.strip().str.lower().isin(['yes', 'no'])
    for typ, sub in (('예/아니오', df[yn]), ('주관식', df[~yn])):
        r = {'모델': name, '유형': typ, 'n': len(sub)}
        acc = {}
        for lab, col in CONDS:
            acc[lab] = 100 * ok(sub, col).mean(); r[lab] = round(acc[lab], 1)
        r['원본 ±95%'] = round(ci(acc['원본'] / 100, len(sub)) , 1)
        for lab in ('가림', '섞기', '질문만'): r[f'VRS({lab})'] = round(acc['원본'] - acc[lab], 1)
        if typ == '예/아니오':
            r['yes예측%(원본)'] = round(100 * (sub['answer_original'].map(pref) == 'yes').mean(), 1)
            r['yes예측%(질문만)'] = round(100 * (sub['answer_absent'].map(pref) == 'yes').mean(), 1)
            r['정답중 yes%'] = round(100 * (sub['gt_answer'].astype(str).str.lower() == 'yes').mean(), 1)
        rows.append(r)
        o, z = ok(sub, 'answer_original') == 1, ok(sub, 'answer_absent') == 1; n = len(sub)
        A, B = (o & z).sum(), (o & ~z).sum()
        brk.append({'모델': name, '유형': typ, 'n': n, '둘다 맞음(질문만으로도)%': round(100 * A / n, 1), '사진 덕분에 맞음%': round(100 * B / n, 1),
                    '사진 없이만 맞음%': round(100 * (~o & z).sum() / n, 1), '둘다 틀림%': round(100 * (~o & ~z).sum() / n, 1),
                    '정답 중 사진 기반%': round(100 * B / (A + B), 1) if A + B else np.nan})
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print('\n[1] SLAKE 영어 평가: 정확도(%) 와 사진 조건별 하락 폭 (주관식은 단어 규칙+반대말 처리)'); print(pd.DataFrame(rows).to_string(index=False))
print('\n[2] 문제별 비교: 사진 있을 때 vs 질문만 줬을 때'); print(pd.DataFrame(brk).to_string(index=False))
pd.DataFrame(rows).to_csv(f"{D}/slake_summary.csv", index=False, encoding='utf-8-sig'); pd.DataFrame(brk).to_csv(f"{D}/slake_breakdown.csv", index=False, encoding='utf-8-sig')
