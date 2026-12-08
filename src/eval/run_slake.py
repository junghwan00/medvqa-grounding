# SLAKE 영어 평가셋에서 4가지 조건으로 답을 받음 (파인튜닝 없는 모델)
# 사용법: python run_slake.py llava|qwen [테스트로 할 문제 수]
#   original / fullmask(검게 가림) / shuffle(32x32 조각 섞기) / absent(사진 없이 질문만)
import os, re, sys, time, random
import numpy as np, torch, pandas as pd
from PIL import Image
import transformers
USER = os.environ.get('USER', 'user'); OUTDIR = os.environ.get('OUTDIR', f"/data/{USER}")
WHICH = sys.argv[1]; LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
assert WHICH in ('llava', 'qwen')
OUT = f"{OUTDIR}/slake_{WHICH}_" + ("test" if LIMIT else "results") + ".csv"
df = pd.read_csv(f"{OUTDIR}/slake/slake_test_en.csv", keep_default_na=False)
if LIMIT: df = df.iloc[:LIMIT]
done = set(pd.read_csv(OUT, keep_default_na=False)['idx'].astype(int)) if os.path.exists(OUT) else set()
todo = df[~df['idx'].isin(done)]
print(f"전체 {len(df)}문제 중 이번에 할 문제 {len(todo)}개", flush=True)
if WHICH == 'llava':
    from transformers import LlavaForConditionalGeneration, AutoProcessor
    MID = "chaoyinshe/llava-med-v1.5-mistral-7b-hf"
    model = LlavaForConditionalGeneration.from_pretrained(MID, torch_dtype=torch.float16, device_map="auto"); processor = AutoProcessor.from_pretrained(MID)
    def ask(image, q):
        p = q.strip() + " Answer in one short sentence."
        content = ([{"type": "image"}] if image is not None else []) + [{"type": "text", "text": p}]
        prompt = processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
        inp = (processor(images=image, text=prompt, return_tensors="pt").to(model.device, torch.float16) if image is not None
               else processor(text=prompt, return_tensors="pt").to(model.device))
        out = model.generate(**inp, max_new_tokens=40)
        return processor.decode(out[0][inp['input_ids'].shape[1]:], skip_special_tokens=True).strip()
else:
    from transformers import AutoProcessor
    MID = os.environ.get("MODEL", "Qwen/Qwen3.5-4B")
    processor = AutoProcessor.from_pretrained(MID)
    cls = getattr(transformers, "AutoModelForMultimodalLM", None) or getattr(transformers, "AutoModelForImageTextToText")
    try: model = cls.from_pretrained(MID, dtype=torch.bfloat16, device_map="auto")
    except TypeError: model = cls.from_pretrained(MID, torch_dtype=torch.bfloat16, device_map="auto")
    def ask(image, q):
        p = q.strip() + " Answer in one short sentence."
        content = ([{"type": "image", "image": image}] if image is not None else []) + [{"type": "text", "text": p}]
        msgs = [{"role": "user", "content": content}]
        try: inp = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False)
        except TypeError: inp = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        inp = inp.to(model.device)
        out = model.generate(**inp, max_new_tokens=40, do_sample=False)
        return re.sub(r"<think>.*?</think>", "", processor.decode(out[0][inp["input_ids"].shape[-1]:], skip_special_tokens=True).strip(), flags=re.S).strip()
print("모델 로딩 완료", flush=True)
def shuffle_patches(img, key, patch=32):
    img = img.convert('RGB'); w, h = img.size; gw, gh = max(w // patch, 1), max(h // patch, 1)
    arr = np.asarray(img.resize((gw * patch, gh * patch)))
    tiles = [arr[r*patch:(r+1)*patch, c*patch:(c+1)*patch] for r in range(gh) for c in range(gw)]
    random.Random(key).shuffle(tiles); out = np.zeros_like(arr)
    for n, t in enumerate(tiles):
        r, c = divmod(n, gw); out[r*patch:(r+1)*patch, c*patch:(c+1)*patch] = t
    return Image.fromarray(out)
buf, start = [], time.time()
def flush():
    global buf
    if buf: pd.DataFrame(buf).to_csv(OUT, mode='a', header=not os.path.exists(OUT), index=False); buf = []
for n, r in enumerate(todo.itertuples()):
    try:
        img = Image.open(r.img_path).convert('RGB'); q = r.question
        buf.append({'split': r.split, 'idx': int(r.idx), 'answer_type': r.answer_type, 'question': q, 'gt_answer': r.gt_answer,
                    'answer_original': ask(img, q), 'answer_fullmask': ask(Image.new('RGB', img.size, (0, 0, 0)), q),
                    'answer_shuffle': ask(shuffle_patches(img, f"test-{r.idx}"), q), 'answer_absent': ask(None, q)})
    except Exception as e:
        print(f"[{n+1}/{len(todo)}] 실패(건너뜀): {e}", flush=True)
    if (n + 1) % 20 == 0 or n == len(todo) - 1:
        flush(); el = time.time() - start
        print(f"[{n+1}/{len(todo)}] 경과 {el/60:.1f}분 / 예상 남은시간 {el/(n+1)*(len(todo)-n-1)/60:.1f}분", flush=True)
flush(); print("끝! 저장:", OUT)
