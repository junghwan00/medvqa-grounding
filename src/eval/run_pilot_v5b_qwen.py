import os, re, sys, time, random, hashlib
import torch
import pandas as pd
from PIL import Image
from datasets import load_dataset
import transformers
from transformers import AutoProcessor

USER = os.environ.get('USER', 'user')
OUTDIR = os.environ.get('OUTDIR', f"/data/{USER}")
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None          # 예: 40 -> 테스트용 40문제만
MODEL_ID = os.environ.get("MODEL", "Qwen/Qwen3.5-4B")
TAG = MODEL_ID.split("/")[-1].lower().replace(".", "")
OUT = f"{OUTDIR}/vqa_v5b_{TAG}_test.csv" if LIMIT else f"{OUTDIR}/vqa_v5b_{TAG}_results.csv"
CONF_MIN = float(os.environ.get('CONF_MIN', '0.5'))
LABELS = f"{OUTDIR}/vqa_v5b_image_labels.csv"                     # LLaVA-Med 실험 때 CLIP으로 만든 이름표를 그대로 재사용

print("데이터셋 로딩 중...")
ds = load_dataset("flaviagiammarino/vqa-rad")

def img_hash(img):
    return hashlib.md5(img.convert('L').resize((64, 64)).tobytes()).hexdigest()

def classify_type(question, answer):
    q, a = question.strip().lower(), str(answer).strip().lower()
    if a in ('yes', 'no'): return 'presence_yesno'
    if q.startswith('where'): return 'location'
    if q.startswith('what') or q.startswith('which'): return 'attribute'
    if 'how many' in q: return 'count'
    return 'other'

print("이미지 해시 만드는 중... (1~3분)")
items, first_pos = [], {}
for split in ds.keys():
    for i, ex in enumerate(ds[split]):
        h = img_hash(ex['image'])
        items.append((split, i, h, ex['question'], ex['answer']))
        first_pos.setdefault(h, (split, i))
print(f"전체 문제 {len(items)}개 | 고유 이미지 {len(first_pos)}장")

# ---------- 이름표와 대표 이미지: LLaVA-Med 실험과 똑같이 ----------
if not os.path.exists(LABELS):
    sys.exit(f"이름표 파일이 없습니다: {LABELS}  (먼저 run_pilot_v5b.py 를 한 번 돌려야 만들어져요)")
lab = pd.read_csv(LABELS)
label_of = dict(zip(lab['hash'], lab['label']))
conf_of = dict(zip(lab['hash'], lab['conf']))
cls_names = sorted(lab['label'].unique())
rep_of, rep_img = {}, {}
for c in cls_names:
    g = lab[(lab['label'] == c) & (lab['conf'] >= CONF_MIN)]
    if len(g) >= 2:
        h = g.sort_values('conf', ascending=False).iloc[0]['hash']
        rep_of[c] = h
        s, i = first_pos[h]
        rep_img[c] = ds[s][i]['image'].convert('RGB')
print("\n[대표 이미지]")
for c, h in rep_of.items():
    print(f"  {c}: 확신도 {conf_of[h]:.2f}")
print("  (대표를 못 정한 이름표 -> 교체 안 함:", [c for c in cls_names if c not in rep_of], ")")

# ---------- 모델 (Qwen 계열) ----------
print("\n모델 로딩 중:", MODEL_ID)
processor = AutoProcessor.from_pretrained(MODEL_ID)
cls = getattr(transformers, "AutoModelForMultimodalLM", None) or getattr(transformers, "AutoModelForImageTextToText")
try:
    model = cls.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="auto")
except TypeError:
    model = cls.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto")
print("모델 로딩 완료!")

def ask_model(image, question):
    prompt_q = question.strip() + " Answer in one short sentence."
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt_q}]}]
    try:
        inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                               return_dict=True, return_tensors="pt", enable_thinking=False)
    except TypeError:
        inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                               return_dict=True, return_tensors="pt")
    inputs = inputs.to(model.device)
    out = model.generate(**inputs, max_new_tokens=40, do_sample=False)
    text = processor.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()

def full_mask(img):
    return Image.new('RGB', img.size, (0, 0, 0))

# ---------- 실험 (LLaVA-Med 때와 같은 무작위 순서, 중간 저장, 이어하기 가능) ----------
order = list(range(len(items)))
random.Random(0).shuffle(order)
if LIMIT: order = order[:LIMIT]
done = set()
if os.path.exists(OUT):
    d0 = pd.read_csv(OUT); done = set(zip(d0['split'], d0['idx']))
todo = [k for k in order if (items[k][0], items[k][1]) not in done]
print(f"이번에 할 문제 {len(todo)}개\n")

buf, start = [], time.time()
def flush():
    global buf
    if not buf: return
    pd.DataFrame(buf).to_csv(OUT, mode='a', header=not os.path.exists(OUT), index=False); buf = []

for n, k in enumerate(todo):
    split, idx, h, q, gt = items[k]
    try:
        c = label_of[h]
        if c not in rep_of or conf_of[h] < CONF_MIN: status = 'unlabeled'
        elif rep_of[c] == h: status = 'is_rep'
        else: status = 'ok'
        orig = ds[split][idx]['image'].convert('RGB')
        a_o, a_f = ask_model(orig, q), ask_model(full_mask(orig), q)
        a_r = ask_model(rep_img[c], q) if status == 'ok' else ''
        mod, reg = c.split('_')
        buf.append({'split': split, 'idx': idx, 'type': classify_type(q, gt), 'question': q, 'gt_answer': gt,
                    'modality': mod, 'region': reg, 'clip_conf': round(conf_of[h], 3), 'rep_status': status,
                    'answer_original': a_o, 'answer_fullmask': a_f, 'answer_replaced': a_r})
    except Exception as e:
        print(f"[{n+1}/{len(todo)}] 실패(건너뜀): {e}")
    if (n + 1) % 20 == 0 or n == len(todo) - 1:
        flush(); el = time.time() - start
        print(f"[{n+1}/{len(todo)}] 경과 {el/60:.1f}분 / 예상 남은시간 {el/(n+1)*(len(todo)-n-1)/60:.1f}분 (저장됨: {OUT})", flush=True)
flush()
print("\n끝! 저장 위치:", OUT)
