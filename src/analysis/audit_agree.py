import sys, pandas as pd, numpy as np
f = sys.argv[1] if len(sys.argv) > 1 else 'open_audit.csv'
d = pd.read_csv(f, keep_default_na=False)
h = pd.to_numeric(d['사람판정(1/0)'], errors='coerce'); d = d[h.notna()].copy(); d['H'] = h[h.notna()].astype(int)
print(f"사람이 채점한 행 {len(d)}개 (사람 기준 정답 비율 {d['H'].mean():.0%})\n")
d['F1>=0.5'] = (pd.to_numeric(d['F1']) >= 0.5).astype(int)
cols = {'현재 규칙(재현율>=0.5)': '현재판정', '정확 일치': '정확일치', '토큰 F1>=0.5': 'F1>=0.5'}
if (d['LLM판정'].astype(str) != '').any(): d['LLM'] = pd.to_numeric(d['LLM판정'], errors='coerce'); cols['LLM 채점'] = 'LLM'
rows = []
for name, c in cols.items():
    x = pd.to_numeric(d[c], errors='coerce'); m = x.notna(); x, y = x[m].astype(int), d.loc[m, 'H']
    agree = (x == y).mean(); po = agree; pe = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
    rows.append({'채점 방식': name, '사람과 일치율': f"{agree:.0%}", 'kappa': round((po - pe) / (1 - pe), 2) if pe < 1 else np.nan,
                 '오답을 정답 처리': int(((x == 1) & (y == 0)).sum()), '정답을 오답 처리': int(((x == 0) & (y == 1)).sum()), 'n': int(m.sum())})
print(pd.DataFrame(rows).to_string(index=False))
best = list(cols.values())[-1]
print(f"\n[{list(cols.keys())[-1]}] 와 사람이 다른 행 (최대 15개)")
x = pd.to_numeric(d[best], errors='coerce'); bad = d[(x != d['H']) & x.notna()].head(15)
for _, r in bad.iterrows(): print(f" Q:{r['질문']} | 정답:{r['정답']} | 답변:{r['모델답변']} | 사람 {r['H']} / 방식 {int(x[_])}")
