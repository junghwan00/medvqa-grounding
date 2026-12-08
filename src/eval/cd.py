import os, re, sys, time, math
import numpy as np, pandas as pd, torch
from PIL import Image

# Contrastive decoding (VCD 방식): 진짜 사진일 때와 '검은 사진'일 때의 다음 단어 확률을 비교해서,
# 사진을 봤을 때만 올라가는 단어를 더 높게 쳐 줌.  점수 = (1+a)*log p(사진) - a*log p(검은 사진)
# 사용법: python cd.py [테스트로 할 문제 수]      (파인튜닝 안 한 LLaVA-Med 로 평가 439문제)
USER = os.environ.get('USER', 'user')
OUTDIR = os.environ.get('OUTDIR', f"/data/{USER}")
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None
ALPHAS = [float(x) for x in os.environ.get('ALPHAS', '0.5,1.0,2.0').split(',')]
BETA = float(os.environ.get('BETA', '0.1'))      # 사진 있을 때 확률이 beta*최고 이상인 후보만 허용 (엉뚱한 단어 방지)
SRC = f"{OUTDIR}/vqa_v5b_llavamed_ft_image_results.csv"   # 평가 문제 목록 (439개)
MODEL_PATH = "chaoyinshe/llava-med-v1.5-mistral-7b-hf"
tag = lambda a: f"{OUTDIR}/vqa_cd_a{a}{'_test' if LIMIT else ''}_results.csv"

src = pd.read_csv(SRC, keep_default_na=False)[['split', 'idx', 'question', 'gt_answer']]
src['idx'] = src['idx'].astype(int)
if LIMIT: src = src.iloc[:LIMIT]
done = {}
for a in ALPHAS:
    p = tag(a)
    done[a] = set(map(tuple, pd.read_csv(p, keep_default_na=False)[['split', 'idx']].astype({'idx': int}).values)) if os.path.exists(p) else set()

def cd_generate(model, eos_ids, inp_img, inp_blind, alpha, beta, max_new=40):
    """두 입력(진짜 사진 / 검은 사진)을 한 단어씩 같이 진행시키며 contrastive 점수가 최고인 단어를 고름"""
    with torch.no_grad():
        o1 = model(**inp_img, use_cache=True); o2 = model(**inp_blind, use_cache=True)
        pk1, pk2 = o1.past_key_values, o2.past_key_values
        l1, l2 = o1.logits[0, -1].float(), o2.logits[0, -1].float()
        a1, a2 = inp_img['attention_mask'], inp_blind['attention_mask']
        toks = []
        for _ in range(max_new):
            lp1, lp2 = torch.log_softmax(l1, -1), torch.log_softmax(l2, -1)
            sc = (1 + alpha) * lp1 - alpha * lp2
            sc[lp1 < lp1.max() + math.log(beta)] = -float('inf')
            nxt = int(sc.argmax())
            if nxt in eos_ids: break
            toks.append(nxt)
            nx = torch.tensor([[nxt]], device=a1.device)
            a1 = torch.cat([a1, torch.ones_like(a1[:, :1])], 1); a2 = torch.cat([a2, torch.ones_like(a2[:, :1])], 1)
            o1 = model(input_ids=nx, attention_mask=a1, past_key_values=pk1, use_cache=True)
            o2 = model(input_ids=nx, attention_mask=a2, past_key_values=pk2, use_cache=True)
            pk1, pk2 = o1.past_key_values, o2.past_key_values
            l1, l2 = o1.logits[0, -1].float(), o2.logits[0, -1].float()
    return toks

if __name__ == '__main__':
    from datasets import load_dataset
    from transformers import LlavaForConditionalGeneration, AutoProcessor
    print("데이터셋 로딩 중...", flush=True); ds = load_dataset("flaviagiammarino/vqa-rad")
    print("모델 로딩 중...", flush=True)
    model = LlavaForConditionalGeneration.from_pretrained(MODEL_PATH, torch_dtype=torch.float16, device_map="auto").eval()
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    eos = {processor.tokenizer.eos_token_id}
    ge = model.generation_config.eos_token_id
    eos |= set(ge if isinstance(ge, (list, tuple)) else [ge]) if ge is not None else set()
    print("모델 로딩 완료! alpha =", ALPHAS, "beta =", BETA, flush=True)
    def prep(img, q):
        conv = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q.strip() + " Answer in one short sentence."}]}]
        prompt = processor.apply_chat_template(conv, add_generation_prompt=True)
        return processor(images=img, text=prompt, return_tensors="pt").to(model.device, torch.float16)
    bufs = {a: [] for a in ALPHAS}; start = time.time()
    todo = [r for r in src.itertuples() if any((r.split, r.idx) not in done[a] for a in ALPHAS)]
    print(f"할 문제 {len(todo)}개", flush=True)
    for n, r in enumerate(todo):
        try:
            img = ds[r.split][r.idx]['image'].convert('RGB'); blind = Image.new('RGB', img.size, (0, 0, 0))
            for a in ALPHAS:
                if (r.split, r.idx) in done[a]: continue
                t = cd_generate(model, eos, prep(img, r.question), prep(blind, r.question), a, BETA)
                ans = processor.tokenizer.decode(t, skip_special_tokens=True).strip()
                bufs[a].append({'split': r.split, 'idx': r.idx, 'question': r.question, 'gt_answer': r.gt_answer, 'answer_original': ans, 'answer_fullmask': '', 'answer_replaced': ''})
        except Exception as e:
            print(f"[{n+1}/{len(todo)}] 실패(건너뜀): {e}", flush=True)
        if (n + 1) % 20 == 0 or n == len(todo) - 1:
            for a in ALPHAS:
                if bufs[a]: pd.DataFrame(bufs[a]).to_csv(tag(a), mode='a', header=not os.path.exists(tag(a)), index=False); bufs[a] = []
            el = time.time() - start; print(f"[{n+1}/{len(todo)}] 경과 {el/60:.1f}분 / 남은 {el/(n+1)*(len(todo)-n-1)/60:.1f}분", flush=True)
    print("\n끝! 저장 위치:", [tag(a) for a in ALPHAS])
