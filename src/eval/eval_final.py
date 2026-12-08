import os, re, time, numpy as np, pandas as pd
D = os.environ.get('DIR', f"/data/{os.environ.get('USER','user')}")
def rd(n):
    p = f'{D}/{n}'
    return pd.read_csv(p, keep_default_na=False) if os.path.exists(p) else None
STOP = {'a','an','the','of','in','on','is','are','and','with','to','this','it','at','by','for','there'}
toks = lambda t: re.findall(r'[a-z0-9]+', str(t).lower().replace('-', ' '))
def key(t): return [w for w in toks(t) if w not in STOP] or toks(t)
ANTI = [('left','right'),('upper','lower'),('anterior','posterior'),('superior','inferior'),('increased','decreased'),('bilateral','unilateral'),('pa','ap'),('axial','coronal'),('axial','sagittal'),('coronal','sagittal')]
def contradict(g, a):
    G, A = set(toks(g)), set(toks(a))
    return any((u in G and v in A and u not in A) or (v in G and u in A and v not in A) for u, v in ANTI)
def recall(g, a):
    if os.environ.get('NOANT') != '1' and contradict(g, a): return 0.0
    g, a = set(key(g)), set(key(a)); return len(g & a) / len(g) if g else 0.0
def f1(g, a):
    g, a = set(key(g)), set(key(a)); c = len(g & a)
    return 0.0 if c == 0 else 2 * (c / len(a)) * (c / len(g)) / ((c / len(a)) + (c / len(g)))
def em(g, a): return float([w for w in toks(g) if w not in ('a','an','the')] == [w for w in toks(a) if w not in ('a','an','the')])
def pref(t):
    t = str(t).strip().lower(); return 'yes' if t.startswith('yes') else ('no' if t.startswith('no') else 'other')
CONDS = [('원본', 'answer_original'), ('가림', 'answer_fullmask'), ('교체', 'answer_replaced'), ('섞기', 'answer_shuffle'), ('질문만', 'answer_absent')]
def ok_cur(df, col):
    a = df[col] if col in df else pd.Series(np.nan, index=df.index)
    g = df['gt_answer'].astype(str).str.strip().str.lower(); isyn = g.isin(['yes', 'no'])
    rec = pd.Series([recall(x, y) for x, y in zip(df['gt_answer'], a.astype(str))], index=df.index)
    ok = (a.astype(str).map(pref) == g).where(isyn, rec >= 0.5).astype(float)
    return ok.where(a.notna() & (a.astype(str) != ''))
def isyn(df): return df['gt_answer'].astype(str).str.strip().str.lower().isin(['yes', 'no'])
b = rd('vqa_v5b_results.csv'); ex = rd('vqa_cf_extra_results.csv')
if ex is not None: b = b.merge(ex[['split', 'idx', 'answer_shuffle', 'answer_absent']], on=['split', 'idx'], how='left')
F = {'[CD]a0.5': 'vqa_cd_a0.5_results.csv', '[CD]a1.0': 'vqa_cd_a1.0_results.csv', '[CD]a2.0': 'vqa_cd_a2.0_results.csv', '일반s0': 'vqa_v5b_llavamed_ft_image_results.csv', '일반s1': 'vqa_v5b_llavamed_ft_image_s1_results.csv', '일반s2': 'vqa_v5b_llavamed_ft_image_s2_results.csv', '방법1': 'vqa_v5b_llavamed_ft_image_debias_results.csv', '방법2': 'vqa_v5b_llavamed_ft_image_rw_results.csv',
     '[e5]일반s10': 'vqa_v5b_llavamed_ft_image_s10_results.csv', '[e5]일반s11': 'vqa_v5b_llavamed_ft_image_s11_results.csv', '[e5]일반s12': 'vqa_v5b_llavamed_ft_image_s12_results.csv',
     '[e5]방법1': 'vqa_v5b_llavamed_ft_image_s10_debias_results.csv', '[e5]방법2주관식': 'vqa_v5b_llavamed_ft_image_s10_rwopen_results.csv'}
t0 = rd(F['일반s0']); keys = set(zip(t0['split'], t0['idx'].astype(int)))
in_t = pd.Series([(s, int(i)) in keys for s, i in zip(b['split'], b['idx'])], index=b.index)
M = {'전': b[in_t]}
for k, f in F.items():
    d = rd(f)
    if d is not None: M[k] = d
q = rd('vqa_v5b_qwen35-4b_results.csv')
if q is not None:
    q['idx'] = q['idx'].astype(int); M['Qwen'] = q[[(s, int(i)) in keys for s, i in zip(q['split'], q['idx'])]]

# ---------------- LLM 채점 (JUDGE=1 일 때만 GPU 모델 사용, 결과는 judge_cache.csv 에 저장되고 이어하기 가능) ----------------
CACHE = f'{D}/judge_cache.csv'
def load_cache():
    if not os.path.exists(CACHE): return {}
    c = pd.read_csv(CACHE, keep_default_na=False)
    return {(r.question, str(r.gt), str(r.pred)): float(r.p_yes) for r in c.itertuples()}
JC = load_cache()
def collect():
    T = set(); sets = list(M.items()) + [('전체전', b)] + ([('Qwen전체', q)] if q is not None else [])
    for _, df in sets:
        d = df[~isyn(df)]
        for _, col in CONDS:
            if col in d:
                for qq, g, a in zip(d['question'], d['gt_answer'], d[col]):
                    if str(a) not in ('', 'nan'): T.add((qq, str(g), str(a)))
    return T
PROMPT = ("You are a strict grader for medical visual question answering.\nQuestion: {q}\nReference answer: {g}\nModel answer: {a}\n\n"
          "Does the model answer give the same answer as the reference answer? Synonyms, different wording and extra harmless detail are fine. "
          "Answers that are different, contradictory, the opposite (e.g. left vs right, present vs absent, normal vs abnormal) or that do not actually answer the question are wrong.\n"
          "Reply with only Yes or No.")
if os.environ.get('JUDGE', '0') == '1':
    todo = [t for t in collect() if t not in JC]
    print(f"[LLM 채점] 새로 채점할 (질문,정답,답변) 조합 {len(todo)}개 (이미 저장된 것 {len(JC)}개)")
    fake = os.environ.get('JUDGE_FAKE', '0') == '1'
    if not fake:
        import torch, transformers
        from transformers import AutoProcessor
        MID = os.environ.get('JUDGE_MODEL', 'Qwen/Qwen3.5-4B')
        processor = AutoProcessor.from_pretrained(MID)
        cls = getattr(transformers, "AutoModelForMultimodalLM", None) or getattr(transformers, "AutoModelForImageTextToText")
        try: model = cls.from_pretrained(MID, dtype=torch.bfloat16, device_map="auto")
        except TypeError: model = cls.from_pretrained(MID, torch_dtype=torch.bfloat16, device_map="auto")
        tk = processor.tokenizer
        YI = sorted({tk.encode(w, add_special_tokens=False)[0] for w in ('Yes', 'yes')}); NI = sorted({tk.encode(w, add_special_tokens=False)[0] for w in ('No', 'no')})
        print("yes 토큰", YI, "no 토큰", NI)
    def judge_one(qq, g, a):
        if fake: return float(recall(g, a) >= 0.5)
        msg = [{"role": "user", "content": [{"type": "text", "text": PROMPT.format(q=qq, g=g, a=a)}]}]
        try: inp = processor.apply_chat_template(msg, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False)
        except TypeError: inp = processor.apply_chat_template(msg, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        inp = inp.to(model.device)
        with torch.no_grad(): lg = model(**inp).logits[0, -1].float()
        lp = torch.log_softmax(lg, -1); y = torch.logsumexp(lp[YI], 0); n = torch.logsumexp(lp[NI], 0)
        return float(torch.exp(y - torch.logaddexp(y, n)))
    buf = []; t0 = time.time()
    def flush():
        global buf
        if buf: pd.DataFrame(buf).to_csv(CACHE, mode='a', header=not os.path.exists(CACHE), index=False, encoding='utf-8'); buf = []
    for i, (qq, g, a) in enumerate(todo):
        try: p = judge_one(qq, g, a)
        except Exception as e: print('실패(건너뜀):', e); continue
        JC[(qq, g, a)] = p; buf.append({'question': qq, 'gt': g, 'pred': a, 'p_yes': round(p, 4)})
        if i < 5: print(f"  예) Q: {qq[:60]} | 정답: {g} | 답변: {a[:60]} -> yes확률 {p:.2f}")
        if (i + 1) % 100 == 0 or i == len(todo) - 1:
            flush(); el = time.time() - t0; print(f"[{i+1}/{len(todo)}] 경과 {el/60:.1f}분 / 남은 {el/(i+1)*(len(todo)-i-1)/60:.1f}분", flush=True)
    flush()
def llm_ok(qq, g, a):
    return JC.get((qq, str(g), str(a)), np.nan)
HAVE_LLM = len(JC) > 0

print("[1] 구성: 예/아니오 vs 주관식 문제 수")
for name, df in [('전체', b), ('학습', b[~in_t]), ('시험', b[in_t])]:
    n = len(df); y = int(isyn(df).sum()); print(f"  {name}: 전체 {n} | 예/아니오 {y} ({y/n:.1%}) | 주관식 {n-y} ({(n-y)/n:.1%})")
def report(M, lab):
    print(f"\n[2:{lab}] 유형별 정확도(%) — 현재 채점 기준. 열: 사진 조건. VRS = 원본 - 조건 (%p)")
    rng = np.random.default_rng(0); ci = []
    for typ, sel in [('예/아니오', True), ('주관식', False)]:
        rows = []
        for m, df in M.items():
            d = df[isyn(df) == sel]; r = {'모델': m, 'n': len(d)}
            oks = {c: ok_cur(d, col) for c, col in CONDS}
            for c, s in oks.items(): r[c] = round(100 * s.mean(), 1) if s.notna().any() else np.nan
            for c in ('가림', '섞기', '질문만'): r['VRS' + c] = round(r['원본'] - r[c], 1) if pd.notna(r[c]) else np.nan
            rows.append(r)
            v = oks['원본'].dropna().values; bs = [rng.choice(v, len(v)).mean() for _ in range(1000)]
            ci.append(f"  {typ} {m}: 원본 {100*v.mean():.1f}% [{100*np.percentile(bs,2.5):.1f}, {100*np.percentile(bs,97.5):.1f}]")
        print(f"\n--- {typ} ---"); print(pd.DataFrame(rows).to_string(index=False))
    print(f"\n[3:{lab}] 원본 정확도 95% 구간 (문제 단위 부트스트랩; 같은 사진 묶임은 반영 안 됨)"); print('\n'.join(ci))
    print(f"\n[4:{lab}] 주관식 채점 기준별 비교 (모델 순위가 기준에 따라 바뀌는지)")
    for name, fn in [('현재(재현율>=0.5)', lambda g, a: float(recall(g, a) >= 0.5)), ('연속 재현율', recall), ('토큰 F1', f1), ('정확 일치', em)]:
        rows = []
        for m, df in M.items():
            d = df[~isyn(df)]; r = {'모델': m}
            for c, col in CONDS:
                if col in d: r[c] = round(100 * np.mean([fn(g, a) for g, a in zip(d['gt_answer'], d[col].astype(str)) if a not in ('', 'nan')] or [np.nan]), 1)
            r['VRS가림'] = round(r['원본'] - r['가림'], 1); r['VRS질문만'] = round(r['원본'] - r['질문만'], 1) if '질문만' in r else np.nan
            rows.append(r)
        print(f"\n--- {name} ---"); print(pd.DataFrame(rows).to_string(index=False))
report(M, '시험 439문제')
def llm_table(M, lab):
    if not HAVE_LLM: print(f"\n[4b:{lab}] LLM 채점 결과 없음 (JUDGE=1 로 먼저 돌려야 함)"); return
    rows = []
    for m, df in M.items():
        d = df[~isyn(df)]; r = {'모델': m, 'n': len(d)}
        for c, col in CONDS:
            if col in d:
                v = [llm_ok(qq, g, a) for qq, g, a in zip(d['question'], d['gt_answer'], d[col].astype(str)) if a not in ('', 'nan')]
                v = [x for x in v if not np.isnan(x)]
                r[c] = round(100 * np.mean([x >= 0.5 for x in v]), 1) if v else np.nan
        r['VRS가림'] = round(r['원본'] - r['가림'], 1) if '가림' in r else np.nan
        r['VRS질문만'] = round(r['원본'] - r['질문만'], 1) if '질문만' in r else np.nan
        rows.append(r)
    print(f"\n[4b:{lab}] 주관식 정확도(%) — LLM 채점 (질문·정답·답변을 심판 모델에게 보여주고 yes/no 판정)"); print(pd.DataFrame(rows).to_string(index=False))
llm_table(M, '시험 439문제')
print("\n[최종 요약] 시험 439문제 — 파인튜닝 전/후/방법별 (원본 사진 기준)")
rows = []
for m, df in M.items():
    y, o = df[isyn(df)], df[~isyn(df)]
    r = {'모델': m, '예/아니오 n': len(y), '주관식 n': len(o), '예/아니오 비율': f"{len(y)/len(df):.0%}", '예/아니오 정확도': round(100 * ok_cur(y, 'answer_original').mean(), 1)}
    r['주관식(현재규칙)'] = round(100 * ok_cur(o, 'answer_original').mean(), 1)
    r['주관식 F1'] = round(100 * np.mean([f1(g, a) for g, a in zip(o['gt_answer'], o['answer_original'].astype(str))]), 1)
    if HAVE_LLM:
        v = [llm_ok(qq, g, a) for qq, g, a in zip(o['question'], o['gt_answer'], o['answer_original'].astype(str))]; v = [x for x in v if not np.isnan(x)]
        r['주관식(LLM)'] = round(100 * np.mean([x >= 0.5 for x in v]), 1) if v else np.nan
    r['yes비율(질문만)'] = round(100 * (y['answer_absent'].astype(str).map(pref) == 'yes').mean(), 1) if 'answer_absent' in y else np.nan
    rows.append(r)
print(pd.DataFrame(rows).to_string(index=False))
if q is not None:
    report({'LLaVA-Med 전(전체)': b, 'Qwen(전체)': q}, '전체 데이터: 파인튜닝 안 한 두 모델'); llm_table({'LLaVA-Med 전(전체)': b, 'Qwen(전체)': q}, '전체 데이터')
print("\n[5] 예/아니오 답변 형식 점검 (원본 사진 답변)")
rows = []
for m, df in M.items():
    d = df[isyn(df)]; a = d['answer_original'].astype(str).str.strip().str.lower(); tk = a.map(toks)
    clean = tk.map(lambda t: t in (['yes'], ['no'])).mean(); p = a.map(pref)
    sus = ((p == 'no') & tk.map(lambda t: (t[:1] != ['no']))).mean()
    rows.append({'모델': m, '정확히 yes/no만': f"{clean:.1%}", 'yes/no로 시작': f"{(p != 'other').mean():.1%}", '둘 다 아님': f"{(p == 'other').mean():.1%}", 'no로 오인 의심(normal/none 등)': f"{sus:.1%}"})
print(pd.DataFrame(rows).to_string(index=False))
oo = M['일반s0'][~isyn(M['일반s0'])]; op = oo.sample(min(40, len(oo)), random_state=0)[['split', 'idx']]
au = []
for m in ('전', '일반s0', '방법1', '방법2', 'Qwen'):
    if m in M:
        x = M[m].merge(op, on=['split', 'idx'])
        for _, r in x.iterrows():
            au.append({'모델': m, 'idx': r['idx'], '질문': r['question'], '정답': r['gt_answer'], '모델답변': str(r['answer_original']).replace('\n', ' '), '현재판정': int(recall(r['gt_answer'], r['answer_original']) >= 0.5), '재현율': round(recall(r['gt_answer'], r['answer_original']), 2), 'F1': round(f1(r['gt_answer'], r['answer_original']), 2), 'LLM판정': (int(llm_ok(r['question'], r['gt_answer'], r['answer_original']) >= 0.5) if HAVE_LLM and not np.isnan(llm_ok(r['question'], r['gt_answer'], r['answer_original'])) else ''), '정확일치': int(em(r['gt_answer'], r['answer_original'])), '사람판정(1/0)': ''})
pd.DataFrame(au).sort_values(['idx', '모델']).to_csv('open_audit.csv', index=False, encoding='utf-8-sig')
print(f"\n[6] 주관식 40문제 x 모델 {len(au)}행을 open_audit.csv 로 저장 (사람 판정 열을 채우면 채점 기준 신뢰도 확인 가능)")
