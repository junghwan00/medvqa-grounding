import os, re, sys, random
import pandas as pd
from collections import defaultdict

# 사용법: python3 analyze_cf.py <결과.csv> [추가조건.csv]
path = sys.argv[1]
extra = sys.argv[2] if len(sys.argv) > 2 else None
df = pd.read_csv(path, keep_default_na=False)
df['gt_answer'] = df['gt_answer'].astype(str)
if extra and os.path.exists(extra):
    ex = pd.read_csv(extra, keep_default_na=False)
    df = df.merge(ex[['split', 'idx'] + [c for c in ex.columns if c.startswith('answer_')]], on=['split', 'idx'], how='left')
print("불러온 문제 수:", len(df), "| 파일:", path)

STOP = {'a','an','the','of','in','on','is','are','and','with','to','this','it','at','by','for','there'}
def toks(t): return re.findall(r'[a-z0-9]+', str(t).lower().replace('-', ' '))
def recall(gt, ans):
    g = [w for w in toks(gt) if w not in STOP] or toks(gt)
    if not g: return 0.0
    return len(set(g) & set(toks(ans))) / len(set(g))
def yn(t):
    t = str(t).strip().lower()
    return 'yes' if t.startswith('yes') else ('no' if t.startswith('no') else 'other')
def pct(x): return f"{x:.1%}" if pd.notna(x) else "-"

gtl = df['gt_answer'].str.strip().str.lower()
df['is_yn'] = gtl.isin(['yes', 'no'])
conds = {'original': '원본', 'fullmask': '전체 가림', 'replaced': '같은 종류 교체', 'shuffle': '조각 섞기', 'absent': '사진 없음(질문만)'}
conds = {k: v for k, v in conds.items() if 'answer_' + k in df.columns}
for c in conds:
    a = df['answer_' + c]
    present = a.astype(str).str.len() > 0 if c != 'absent' else a.notna() & (a.astype(str) != '')
    rec = pd.Series([recall(g, x) for g, x in zip(df['gt_answer'], a)], index=df.index)
    ok = (a.map(yn) == gtl).where(df['is_yn'], rec >= 0.5)
    df['ok_' + c] = ok.where(present)
    df['pred_' + c] = a.map(yn)

print("\n================ [A] 논문 [2][3] 방식 지표 (정확도 차이 = VRS, 원본 오답→바꾼 조건 정답 = VHR) ================")
print("VRS = 원본 정확도 - 바꾼 조건 정확도 (클수록 사진에 의존)")
print("VHR = (원본은 틀렸는데 바꾼 조건에서 맞힌 문제) / 전체 문제 (작을수록 좋음. 사진을 망쳤는데 맞히면 우연이라는 뜻)")
for c in [k for k in conds if k != 'original']:
    sub = df[df['ok_' + c].notna()]
    for title, g in [('전체', sub), ('예/아니오', sub[sub['is_yn']]), ('주관식', sub[~sub['is_yn']])]:
        if len(g) == 0: continue
        o, m = g['ok_original'].astype(float).mean(), g['ok_' + c].astype(float).mean()
        vhr = ((g['ok_original'] == False) & (g['ok_' + c] == True)).mean()
        print(f"[{conds[c]} / {title}] n={len(g)}  원본 {pct(o)} -> {pct(m)}  VRS={100*(o-m):+.1f}%p  VHR={pct(vhr)}")
if 'ok_absent' in df.columns:
    g = df[df['ok_absent'].notna()]
    print(f"\n[질문만 줬을 때] 정확도 {pct(g['ok_absent'].astype(float).mean())} (원본 {pct(g['ok_original'].astype(float).mean())}) -> 사진 없이 질문만으로 얻는 점수의 크기")
    yy = g[g['is_yn']]
    print(f"   예/아니오에서 yes로 답한 비율: 원본 {pct((yy['pred_original']=='yes').mean())} / 질문만 {pct((yy['pred_absent']=='yes').mean())}")

print("\n================ [B] 교수님 제안: 같은 질문이 여러 사진에 붙은 경우 (예/아니오만) ================")
def norm_q(q): return re.sub(r'\s+', ' ', str(q).lower().strip().rstrip('?').strip())
d = df[df['is_yn']].copy()
d['qn'] = d['question'].map(norm_q)
d['gt'] = gtl[d.index]
groups = {q: g for q, g in d.groupby('qn') if len(g) >= 2}
n_items = sum(len(g) for g in groups.values())
print(f"예/아니오 문제 {len(d)}개 중, 같은 질문이 2번 이상 나오는 질문 {len(groups)}종 / 해당 문제 {n_items}개 ({n_items/max(len(d),1):.0%})")
both = {q: g for q, g in groups.items() if set(g['gt']) == {'yes', 'no'}}
print(f"그중 사진에 따라 정답이 yes와 no로 갈리는 질문 {len(both)}종 / 문제 {sum(len(g) for g in both.values())}개")

def pair_stats(col, cap=40):
    rng = random.Random(0)
    res = {'diff': [0, 0, 0], 'same': [0, 0, 0]}   # [쌍 수, 답이 달랐던 쌍, 두 문제 다 맞힌 쌍]
    for q, g in groups.items():
        rows = list(zip(g['gt'], g[col]))
        if len(rows) > cap: rows = rng.sample(rows, cap)
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                k = 'diff' if rows[i][0] != rows[j][0] else 'same'
                res[k][0] += 1; res[k][1] += (rows[i][1] != rows[j][1])
                res[k][2] += (rows[i][1] == rows[i][0] and rows[j][1] == rows[j][0])
    return res
for c in ['original']:                      # 쌍 비교는 원본 사진일 때의 답변끼리가 핵심
    r = pair_stats('pred_' + c)
    nd, sd, _ = r['diff']; ns, ss, _ = r['same']
    print(f"\n[{conds[c]} 답변끼리 비교] (한 질문당 최대 40문제를 뽑아 모든 쌍 비교)")
    print(f"  정답이 다른 쌍 {nd}개 중 모델 답이 달랐던 비율: {pct(sd/max(nd,1))}   <- 사진을 보면 높아야 함")
    print(f"  정답이 같은 쌍 {ns}개 중 모델 답이 달랐던 비율: {pct(ss/max(ns,1))}   <- 통제군. 사진을 봐도 낮아야 함")
    print(f"  차이(사진 민감도) = {100*(sd/max(nd,1)-ss/max(ns,1)):+.1f}%p   (0에 가까우면 질문만 보고 답, 클수록 사진 보고 답)")
    print(f"  정답이 다른 쌍에서 두 문제를 모두 맞힌 비율: {pct(r['diff'][2]/max(nd,1))}")

print("\n[질문별 yes 비율 차이] 한 질문에서 (정답이 yes인 사진에 모델이 yes라고 한 비율) - (정답이 no인 사진에 yes라고 한 비율)")
print("  1.0이면 완벽히 사진대로 답함, 0이면 사진과 상관없이 같은 답")
gaps, wts = [], []
for q, g in both.items():
    a = g[g['gt'] == 'yes']['pred_original']; b = g[g['gt'] == 'no']['pred_original']
    gaps.append((a == 'yes').mean() - (b == 'yes').mean()); wts.append(min(len(a), len(b)))
if gaps:
    print(f"  질문 {len(gaps)}종 단순 평균 {sum(gaps)/len(gaps):+.2f} | 문제 수로 가중평균 {sum(x*w for x,w in zip(gaps,wts))/sum(wts):+.2f}")
print("\n[가장 많이 반복되는 질문 10개] (n=문제 수, yes정답=정답이 yes인 비율, 모델 yes율은 정답 yes 사진 / 정답 no 사진)")
top = sorted(groups.items(), key=lambda kv: -len(kv[1]))[:10]
for q, g in top:
    a = g[g['gt'] == 'yes']['pred_original']; b = g[g['gt'] == 'no']['pred_original']
    fa = f"{(a=='yes').mean():.0%}" if len(a) else "-"; fb = f"{(b=='yes').mean():.0%}" if len(b) else "-"
    print(f"  n={len(g):3d} yes정답 {(g['gt']=='yes').mean():.0%} | 모델 yes율 {fa} / {fb} | {q[:70]}")

print("\n================ [C] 사진 없이 '같은 질문의 흔한 답'만 찍는 규칙 (모델 아님) ================")
ok_rule, ok_model, n = 0, 0, 0
for q, g in groups.items():
    for i, (idx, r) in enumerate(g.iterrows()):
        others = g.drop(idx)['gt']
        y, nn = (others == 'yes').sum(), (others == 'no').sum()
        guess = 'yes' if y >= nn else 'no'
        ok_rule += (guess == r['gt']); ok_model += (r['pred_original'] == r['gt']); n += 1
print(f"같은 질문이 반복되는 예/아니오 문제 {n}개에서 (자기 자신은 빼고 나머지 문제의 다수결 답으로 찍기):")
print(f"  규칙 정확도 {pct(ok_rule/max(n,1))}   vs   모델(원본) 정확도 {pct(ok_model/max(n,1))}")
print("  규칙이 모델과 비슷하면, 모델 점수는 질문 패턴만으로도 설명된다는 뜻")
print("\n끝.")
