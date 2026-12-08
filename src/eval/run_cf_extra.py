import os, sys, time, random
import numpy as np
import torch
import pandas as pd
from PIL import Image
from datasets import load_dataset
from transformers import LlavaForConditionalGeneration, AutoProcessor

# 사용법: python3 run_cf_extra.py [테스트로 할 문제 수]
# 이미 끝난 vqa_v5b_results.csv 의 모든 문제에 대해 두 조건을 추가로 돌림
#   shuffle : 사진을 32x32 조각으로 쪼개서 섞음 (논문 [2][3]의 조건)
#   absent  : 사진을 아예 안 주고 질문만 줌 (language bias 확인용)
USER = os.environ.get('USER', 'user')
OUTDIR = os.environ.get('OUTDIR', f"/data/{USER}")
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None
MAIN = os.environ.get('MAIN', f"{OUTDIR}/vqa_v5b_results.csv")
OUT = f"{OUTDIR}/vqa_cf_extra_test.csv" if LIMIT else f"{OUTDIR}/vqa_cf_extra_results.csv"

main = pd.read_csv(MAIN, keep_default_na=False)
todo_all = list(zip(main['split'], main['idx'].astype(int), main['question']))
if LIMIT: todo_all = todo_all[:LIMIT]
done = set()
if os.path.exists(OUT):
    d0 = pd.read_csv(OUT, keep_default_na=False); done = set(zip(d0['split'], d0['idx'].astype(int)))
todo = [t for t in todo_all if (t[0], t[1]) not in done]
print(f"전체 {len(todo_all)}문제 중 이번에 할 문제 {len(todo)}개 (이미 한 것 {len(done)}개는 건너뜀)", flush=True)

def shuffle_patches(img, key, patch=32):
    img = img.convert('RGB')
    w, h = img.size
    gw, gh = max(w // patch, 1), max(h // patch, 1)
    arr = np.asarray(img.resize((gw * patch, gh * patch)))
    tiles = [arr[r*patch:(r+1)*patch, c*patch:(c+1)*patch] for r in range(gh) for c in range(gw)]
    random.Random(key).shuffle(tiles)
    out = np.zeros_like(arr)
    for n, t in enumerate(tiles):
        r, c = divmod(n, gw); out[r*patch:(r+1)*patch, c*patch:(c+1)*patch] = t
    return Image.fromarray(out)

if __name__ == '__main__' and not todo:
    print("할 일이 없습니다."); sys.exit(0)

print("데이터셋 로딩 중...", flush=True)
ds = load_dataset("flaviagiammarino/vqa-rad")
print("모델 로딩 중...", flush=True)
model_path = "chaoyinshe/llava-med-v1.5-mistral-7b-hf"
model = LlavaForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.float16, device_map="auto")
processor = AutoProcessor.from_pretrained(model_path)
print("모델 로딩 완료!", flush=True)

def ask_model(image, question):
    prompt_q = question.strip() + " Answer in one short sentence."
    conv = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_q}]}]
    prompt = processor.apply_chat_template(conv, add_generation_prompt=True)
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(model.device, torch.float16)
    out = model.generate(**inputs, max_new_tokens=40)
    return processor.decode(out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()

def ask_text_only(question):
    prompt_q = question.strip() + " Answer in one short sentence."
    conv = [{"role": "user", "content": [{"type": "text", "text": prompt_q}]}]
    prompt = processor.apply_chat_template(conv, add_generation_prompt=True)
    inputs = processor(text=prompt, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=40)
    return processor.decode(out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()

buf, start = [], time.time()
def flush():
    global buf
    if not buf: return
    pd.DataFrame(buf).to_csv(OUT, mode='a', header=not os.path.exists(OUT), index=False); buf = []

for n, (split, idx, q) in enumerate(todo):
    try:
        img = ds[split][idx]['image'].convert('RGB')
        a_s = ask_model(shuffle_patches(img, f"{split}-{idx}"), q)
        a_a = ask_text_only(q)
        buf.append({'split': split, 'idx': idx, 'answer_shuffle': a_s, 'answer_absent': a_a})
    except Exception as e:
        print(f"[{n+1}/{len(todo)}] 실패(건너뜀): {e}", flush=True)
    if (n + 1) % 20 == 0 or n == len(todo) - 1:
        flush(); el = time.time() - start
        print(f"[{n+1}/{len(todo)}] 경과 {el/60:.1f}분 / 예상 남은시간 {el/(n+1)*(len(todo)-n-1)/60:.1f}분 (저장됨: {OUT})", flush=True)
flush()
print("\n끝! 저장 위치:", OUT)
