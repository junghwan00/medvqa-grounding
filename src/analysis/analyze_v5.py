import os, re, sys
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else f"/data/{os.environ.get('USER','user')}/vqa_v5_results.csv"
df = pd.read_csv(path, keep_default_na=False)
df['gt_answer'] = df['gt_answer'].astype(str)
print("불러온 문제 수:", len(df), "| 파일:", path)

STOP = {'a','an','the','of','in','on','is','are','and','with','to','this','it','at','by','for','there'}
def toks(t): return re.findall(r'[a-z0-9]+', str(t).lower().replace('-', ' '))
def recall(gt, ans):
    g = [w for w in toks(gt) if w not in STOP] or toks(gt)
    if not g: return 0.0
    g = set(g); a = set(toks(ans))
    return len(g & a) / len(g)
def yn(t):
    t = str(t).strip().lower()
    return 'yes' if t.startswith('yes') else ('no' if t.startswith('no') else 'other')

conds = ['original', 'fullmask', 'replaced']
if 'answer_partial' in df.columns: conds.insert(2, 'partial')
name = {'original': '원본', 'fullmask': '전체가림', 'partial': '일부가림', 'replaced': '같은종류 다른사진'}
df['is_yn'] = df['type'] == 'presence_yesno'
gtl = df['gt_answer'].str.strip().str.lower()
has_rep = df['rep_status'] == 'ok'
for c in conds:
    df['pred_' + c] = df['answer_' + c].map(yn)
    rec = pd.Series([recall(g, a) for g, a in zip(df['gt_answer'], df['answer_' + c])], index=df.index)
    ok = (df['pred_' + c] == gtl).where(df['is_yn'], rec >= 0.5)
    if c == 'replaced': ok = ok.where(has_rep)          # 교체 안 한 문제는 계산에서 제외(NaN)
    df['ok_' + c] = ok
df.to_csv(path.replace('.csv', '_scored.csv'), index=False)

def pct(x): return f"{x:.1%}" if pd.notna(x) else "-"
def se(p, n): return (p*(1-p)/n)**0.5 if n > 0 and pd.notna(p) else 0
def line(g, cs=conds, prefix=''):
    parts = []
    for c in cs:
        v = g['ok_' + c].dropna()
        if len(v): parts.append(f"{name[c]} {pct(v.mean())}(±{se(v.mean(), len(v)):.1%}, n={len(v)})")
    return prefix + " | ".join(parts)

print("\n================ [0] 데이터 현황 ================")
print(df['rep_status'].value_counts().rename({'ok':'교체 가능','is_rep':'원본이 대표이미지라 교체에서 제외','unlabeled':'라벨 없어 교체에서 제외'}).to_string())
print(df['type'].value_counts().to_string())

print("\n================ [1] 질문 종류별 정답률 ================")
print("(전체가림·원본은 모든 문제, 교체는 교체 가능한 문제만. 아래 [1b]는 같은 문제끼리 비교)")
for t in ['presence_yesno', 'attribute', 'location', 'other', 'count']:
    g = df[df['type'] == t]
    if len(g): print(f"{t} ({len(g)}개): " + line(g))
print("전체: " + line(df))
print("\n[1b] 교체 가능한 문제만 놓고 세 조건 비교 (같은 문제끼리)")
sub = df[has_rep]
print(f"교체 가능 {len(sub)}개: " + line(sub))

print("\n================ [2] 예/아니오: yes 버릇 ================")
d = df[df['is_yn']]
for lab in ['yes', 'no']:
    g = d[gtl[d.index] == lab]
    print(f"정답이 {lab} ({len(g)}개): " + line(g))
for c in conds:
    v = d['pred_' + c] if c != 'replaced' else d[has_rep[d.index]]['pred_replaced']
    print(f"  {name[c]}에서 모델이 yes라고 답한 비율: {pct((v == 'yes').mean())}")
print(f"  (정답 중 yes 비율 {pct((gtl[d.index]=='yes').mean())} -> 아무 생각 없이 항상 yes라고 해도 이 정도는 맞음)")

print("\n================ [3] 교수님 제안: 원본에서 맞힌 문제만 보기 ================")
for title, g0 in [('전체', df), ('예/아니오', df[df['is_yn']]), ('주관식', df[~df['is_yn']])]:
    b = g0[g0['ok_original'] == True]
    if len(b) == 0: continue
    print(f"[{title}] 원본에서 맞힌 {len(b)}개 중")
    for c in conds[1:]:
        v = b['ok_' + c].dropna()
        if len(v): print(f"   {name[c]}에서도 계속 맞힌 비율: {pct(v.mean())} (±{se(v.mean(), len(v)):.1%}, n={len(v)})")
w = df[df['ok_original'] == False]
if len(w):
    print(f"[참고] 원본에서 틀린 {len(w)}개 중 전체가림에서 맞힌 비율: {pct(w['ok_fullmask'].mean())}")

print("\n================ [4] 교수님 제안: 영상을 전부 가려도 맞히면 language prior ================")
for title, g0 in [('예/아니오', df[df['is_yn']]), ('주관식', df[~df['is_yn']])]:
    o, f = g0['ok_original'].mean(), g0['ok_fullmask'].mean()
    print(f"[{title}] 원본 정답률 {pct(o)} vs 전체가림 정답률 {pct(f)} -> 영상 없이도 원본 성능의 {pct(f/o) if o else '-'} 유지")
print("(주의: 예/아니오는 찍어도 약 50%가 맞으니, 기준선(항상 yes 찍기)과 같이 비교해야 해요)")

print("\n================ [5] 촬영방식·부위별 (원본/전체가림/교체) ================")
for (m, r), g in df[df['modality'] != 'unk'].groupby(['modality', 'region']):
    if r == 'unk' or len(g) < 5: continue
    print(f"{m}-{r} ({len(g)}개): " + line(g))

print("\n================ [6] 교체했는데도 계속 맞힌 주관식 사례 (최대 5개) ================")
ex = df[(~df['is_yn']) & (df['ok_original'] == True) & (df['ok_replaced'] == True)].head(5)
for _, r in ex.iterrows():
    print('-' * 40); print("질문:", r['question']); print("정답:", r['gt_answer'])
    print("원본:", str(r['answer_original'])[:120]); print("교체:", str(r['answer_replaced'])[:120])
print("\n채점 결과 저장:", path.replace('.csv', '_scored.csv'))
