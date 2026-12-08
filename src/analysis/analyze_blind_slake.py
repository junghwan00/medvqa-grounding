# SLAKE 주관식: 사진 없이(질문만) 맞힌 약 20% 문항 분석
#  [1] 두 모델이 같은 문항을 맞히는가  [2] 어떤 문항인가(유형/정답)  [3] 질문 문구만으로 짐작 가능한 정도  [4] 모델이 질문만으로 실제로 어떻게 답하는가
import os, re, json, collections, numpy as np, pandas as pd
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
def ok_open(gts, ans): return pd.Series([recall(g, a) >= 0.5 for g, a in zip(gts, ans)], index=gts.index)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60); pd.set_option('display.max_rows', 200)

# 메타 정보(질문 유형 등): test.json 영어 문항, prep 과 같은 순서로 idx 부여
data = json.load(open(f"{D}/slake/test.json", encoding='utf-8'))
meta = pd.DataFrame([{'idx': i, 'content_type': d.get('content_type'), 'modality': d.get('modality'), 'location': d.get('location')}
                     for i, d in enumerate([x for x in data if x.get('q_lang') == 'en'])])
R = {}
for tag in ('llava', 'qwen'):
    df = pd.read_csv(f"{D}/slake_{tag}_results.csv", keep_default_na=False)
    g = df['gt_answer'].astype(str).str.strip().str.lower()
    df = df[~g.isin(['yes', 'no'])].copy()
    df['orig_ok'] = ok_open(df['gt_answer'], df['answer_original']); df['blind_ok'] = ok_open(df['gt_answer'], df['answer_absent']); df['mask_ok'] = ok_open(df['gt_answer'], df['answer_fullmask'])
    R[tag] = df.set_index('idx')
idx = R['llava'].index.intersection(R['qwen'].index)
L, Q = R['llava'].loc[idx], R['qwen'].loc[idx]
M = meta.set_index('idx').reindex(idx)
N = len(idx)
print(f"주관식(정답이 yes/no 아님) 문항 수 N = {N}  (두 모델 공통)")

print("\n[1] 질문만 줬을 때 맞힌 문항: 두 모델이 같은 문항인가")
for lab, c in (('질문만', 'blind_ok'), ('가림', 'mask_ok')):
    a, b = L[c], Q[c]; both = (a & b).sum(); lo = (a & ~b).sum(); qo = (~a & b).sum(); none = (~a & ~b).sum(); union = both + lo + qo
    exp = a.mean() * b.mean() * N
    print(f"  [{lab}] LLaVA {a.sum()}개({100*a.mean():.1f}%), Qwen {b.sum()}개({100*b.mean():.1f}%) | 둘 다 {both} | LLaVA만 {lo} | Qwen만 {qo} | 둘 다 못 맞힘 {none}")
    print(f"        겹침 비율(둘 다/합집합) {100*both/union if union else 0:.1f}%  | 서로 무관하게 맞힌다고 가정했을 때 둘 다 맞힐 개수 {exp:.1f} (실제 {both})")
for tag, X in (('LLaVA', L), ('Qwen', Q)):
    b = X['blind_ok']; print(f"  {tag}: 질문만으로 맞힌 {b.sum()}개 중 사진이 있을 때도 맞힘 {100*(X['orig_ok'][b]).mean():.1f}% | 사진 있을 때 맞힌 {X['orig_ok'].sum()}개 중 질문만으로도 맞힘 {100*(X['blind_ok'][X['orig_ok']]).mean():.1f}%")

print("\n[2] 어떤 문항인가: 질문 유형별 (content_type)")
T = pd.DataFrame({'type': M['content_type'], 'LLaVA원본': L['orig_ok'], 'LLaVA질문만': L['blind_ok'], 'Qwen원본': Q['orig_ok'], 'Qwen질문만': Q['blind_ok']})
T['둘다질문만'] = L['blind_ok'] & Q['blind_ok']
tab = T.groupby('type').agg(n=('type', 'size'), **{c: (c, 'mean') for c in ['LLaVA원본', 'LLaVA질문만', 'Qwen원본', 'Qwen질문만']}, 둘다질문만=('둘다질문만', 'sum'))
tab[['LLaVA원본', 'LLaVA질문만', 'Qwen원본', 'Qwen질문만']] = (100 * tab[['LLaVA원본', 'LLaVA질문만', 'Qwen원본', 'Qwen질문만']]).round(1)
print(tab.sort_values('n', ascending=False).to_string())

print("\n[2b] 질문만으로 맞힌 문항(두 모델 합집합)의 정답 상위 15개 vs 전체 문항에서의 비율")
gt = L['gt_answer'].astype(str).str.lower().str.strip(); u = (L['blind_ok'] | Q['blind_ok'])
c1, c0 = collections.Counter(gt[u]), collections.Counter(gt)
print(pd.DataFrame([{'정답': k, '질문만으로 맞힌 문항 수': v, '전체 문항 수': c0[k]} for k, v in c1.most_common(15)]).to_string(index=False))

print("\n[3] 질문 문구만으로 짐작 가능한 정도(같은 문구의 다수 정답으로 찍었을 때 정확도, 평가셋 내부 기준이라 상한 추정)")
q = L['question'].astype(str).str.lower().str.strip(); base_ok = pd.Series(False, index=idx); cnt = q.map(q.value_counts())
for qq, grp in gt.groupby(q):
    if len(grp) < 2: continue
    maj = grp.value_counts().index[0]; base_ok[grp.index] = [recall(g, maj) >= 0.5 for g in grp]
cov = cnt >= 2
print(f"  같은 질문 문구가 2번 이상 나오는 문항 {cov.sum()}개({100*cov.mean():.1f}%) | 그 문구의 다수 정답으로 찍으면 {100*base_ok[cov].mean():.1f}% 맞힘 | 전체 문항 기준 {100*base_ok.mean():.1f}%")
print(f"  같은 문항들에서 질문만 정확도: LLaVA {100*L['blind_ok'][cov].mean():.1f}%, Qwen {100*Q['blind_ok'][cov].mean():.1f}% (전체 문항 기준 LLaVA {100*L['blind_ok'].mean():.1f}%, Qwen {100*Q['blind_ok'].mean():.1f}%)")
tb = pd.Series(False, index=idx)
for tp, grp in gt.groupby(M['content_type']):
    maj = grp.value_counts().index[0]; tb[grp.index] = [recall(g, maj) >= 0.5 for g in grp]
print(f"  질문 유형(content_type)별 다수 정답으로 찍으면 전체 {100*tb.mean():.1f}% 맞힘")

def short(t): return re.split(r'[,.]', str(t).lower().strip())[0][:70]
print("\n[4] 모델이 질문만 받았을 때 실제로 어떻게 답하나: 가장 많이 나온 답(첫 문장 기준)")
for tag, X in (('LLaVA', L), ('Qwen', Q)):
    s = X['answer_absent'].map(short); vc = s.value_counts().head(8)
    print(f"  [{tag}] 서로 다른 답 {s.nunique()}종 / {N}개 응답, 상위 8개가 {100*vc.sum()/N:.1f}%")
    for k, v in vc.items(): print(f"     {v:4d}  {k}")
print("\n[4b] 질문만으로 맞힌 예시 (무작위 12개씩, 질문 / 정답 / 질문만 응답 / 원본 응답)")
for tag, X in (('LLaVA', L), ('Qwen', Q)):
    sub = X[X['blind_ok']].sample(min(12, int(X['blind_ok'].sum())), random_state=0)
    print(f"  [{tag}]")
    print(sub[['question', 'gt_answer', 'answer_absent', 'answer_original']].assign(answer_absent=lambda d: d.answer_absent.str[:60], answer_original=lambda d: d.answer_original.str[:60]).to_string(index=False))
out = pd.DataFrame({'question': L['question'], 'gt': L['gt_answer'], 'type': M['content_type'], 'LLaVA_질문만맞음': L['blind_ok'], 'Qwen_질문만맞음': Q['blind_ok'], 'LLaVA_원본맞음': L['orig_ok'], 'Qwen_원본맞음': Q['orig_ok'],
                    'LLaVA_질문만응답': L['answer_absent'], 'Qwen_질문만응답': Q['answer_absent']})
out.to_csv(f"{D}/slake_blind_analysis.csv", encoding='utf-8-sig'); print("\n저장:", f"{D}/slake_blind_analysis.csv")
