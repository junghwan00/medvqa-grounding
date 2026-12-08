import os, re, sys, time, random, hashlib
import torch
import pandas as pd
from PIL import Image
from datasets import load_dataset
import transformers
from transformers import AutoProcessor

USER = os.environ.get('USER', 'user')
OUTDIR = f"/data/{USER}"
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None      # 예: 40 -> 테스트용 40문제만
PARTIAL = os.environ.get('PARTIAL', '0') == '1'               # PARTIAL=1 이면 일부가림(25%)도 추가
MODEL_ID = os.environ.get("MODEL", "Qwen/Qwen3.5-9B")
TAG = MODEL_ID.split("/")[-1].lower()
OUT = f"{OUTDIR}/vqa_v5_{TAG}_test.csv" if LIMIT else f"{OUTDIR}/vqa_v5_{TAG}_results.csv"

print("데이터셋 로딩 중...")
ds = load_dataset("flaviagiammarino/vqa-rad")

# ---------- 1. 전체(train+test) 문제 목록 + 이미지 라벨 ----------
def img_hash(img):
    return hashlib.md5(img.convert('L').resize((64, 64)).tobytes()).hexdigest()

MOD_PATTERNS = {
    'MRI': r'\bmri\b|\bmr\b|\bt1\b|\bt2\b|flair|\bdwi\b|weighted|magnetic',
    'CT': r'\bct\b|computed tomography|hounsfield|\bcta\b',
    'XRAY': r'x-?ray|radiograph|\bcxr\b|plain film|\bpa view\b',
}
REG_PATTERNS = {
    'head': r'brain|head|skull|ventric|cerebr|cerebell|midline shift|frontal lobe|temporal lobe|parietal|occipital|hematoma|gyri|sulci|orbit',
    'chest': r'chest|lung|pleura|pneumo|effusion|cardiac|heart|cardiomegaly|mediastin|thora|hilum|hilar|\brib|clavicle|diaphragm',
    'abdomen': r'abdom|liver|hepat|spleen|kidney|renal|bowel|colon|stomach|bladder|pelvi|gallbladder|pancrea|psoas|ovar|uter|aorta|mesenter',
}

def label_text(text, patterns):
    counts = {k: len(re.findall(p, text)) for k, p in patterns.items()}
    best = max(counts.values())
    if best == 0:
        return 'unk'
    tops = [k for k, v in counts.items() if v == best]
    return tops[0] if len(tops) == 1 else 'unk'

def classify_type(question, answer):
    q, a = question.strip().lower(), str(answer).strip().lower()
    if a in ('yes', 'no'): return 'presence_yesno'
    if q.startswith('where'): return 'location'
    if q.startswith('what') or q.startswith('which'): return 'attribute'
    if 'how many' in q: return 'count'
    return 'other'

print("이미지 라벨 만드는 중... (1~3분)")
items = []      # (split, idx, hash, question, answer)
texts = {}
for split in ds.keys():
    for i, ex in enumerate(ds[split]):
        h = img_hash(ex['image'])
        items.append((split, i, h, ex['question'], ex['answer']))
        texts.setdefault(h, []).append(ex['question'] + ' ' + str(ex['answer']))

meta = {}
for h, tl in texts.items():
    t = ' '.join(tl).lower()
    meta[h] = {'mod': label_text(t, MOD_PATTERNS), 'reg': label_text(t, REG_PATTERNS), 'n_qa': len(tl)}

lab = pd.DataFrame([{'hash': h, **m} for h, m in meta.items()])
print(f"전체 문제 {len(items)}개 | 고유 이미지 {len(meta)}장")
print(f"촬영방식 라벨 있음 {(lab['mod']!='unk').sum()}장, 부위 라벨 있음 {(lab['reg']!='unk').sum()}장, 둘 다 있음 {((lab['mod']!='unk')&(lab['reg']!='unk')).sum()}장")
both = lab[(lab['mod'] != 'unk') & (lab['reg'] != 'unk')]
print("\n[촬영방식 x 부위 조합별 이미지 수]")
print(both.groupby(['mod', 'reg']).size().to_string())
lab.to_csv(f"{OUTDIR}/vqa_v5_image_labels.csv", index=False)

# ---------- 2. 조합마다 대표 이미지 1장 고르기 ----------
rep_rng = random.Random(0)
rep_of = {}      # (mod, reg) -> hash
for (m, r), g in both.groupby(['mod', 'reg']):
    rep_of[(m, r)] = rep_rng.choice(sorted(g['hash']))
src_of = {h: (s, i) for s, i, h, _, _ in items}   # 해시 -> 이미지 위치(아무거나 하나)
rep_img = {}
os.makedirs(f"{OUTDIR}/vqa_v5_rep_images", exist_ok=True)
for k, h in rep_of.items():
    s, i = src_of[h]
    img = ds[s][i]['image'].convert('RGB')
    rep_img[k] = img
    img.save(f"{OUTDIR}/vqa_v5_rep_images/{k[0]}_{k[1]}.png")
print("\n[대표 이미지] (원본이 대표 이미지인 문제는 교체 분석에서 제외)")
for k, h in rep_of.items():
    print(f"  {k[0]}-{k[1]}: 이미지 {meta[h]['n_qa']}개 질문이 붙은 사진 (제외될 질문 수 {meta[h]['n_qa']})")

# ---------- 3. 모델 (Qwen 계열) ----------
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

def partial_mask(img, ratio=0.5):
    from PIL import ImageDraw
    img = img.convert('RGB').copy()
    w, h = img.size
    bw, bh = int(w * ratio), int(h * ratio)
    x0, y0 = (w - bw) // 2, (h - bh) // 2
    ImageDraw.Draw(img).rectangle([x0, y0, x0 + bw, y0 + bh], fill=(0, 0, 0))
    return img

# ---------- 4. 실험 (무작위 순서, 중간 저장, 이어하기 가능) ----------
order = list(range(len(items)))
random.Random(0).shuffle(order)
if LIMIT:
    order = order[:LIMIT]

done = set()
if os.path.exists(OUT):
    old = pd.read_csv(OUT)
    done = set(zip(old['split'], old['idx']))
    print(f"이미 한 문제 {len(done)}개는 건너뛰고 이어서 합니다.")

buf, start, n_new = [], time.time(), 0
def flush():
    global buf
    if not buf: return
    df = pd.DataFrame(buf)
    df.to_csv(OUT, mode='a', header=not os.path.exists(OUT), index=False)
    buf = []

todo = [k for k in order if (items[k][0], items[k][1]) not in done]
print(f"이번에 할 문제 {len(todo)}개\n")
for n, k in enumerate(todo):
    split, idx, h, q, gt = items[k]
    try:
        orig = ds[split][idx]['image'].convert('RGB')
        m = meta[h]
        key = (m['mod'], m['reg'])
        if m['mod'] == 'unk' or m['reg'] == 'unk':
            rep_status = 'unlabeled'
        elif rep_of[key] == h:
            rep_status = 'is_rep'
        else:
            rep_status = 'ok'
        row = {
            'split': split, 'idx': idx, 'type': classify_type(q, gt), 'question': q, 'gt_answer': gt,
            'modality': m['mod'], 'region': m['reg'], 'rep_status': rep_status,
            'answer_original': ask_model(orig, q),
            'answer_fullmask': ask_model(full_mask(orig), q),
            'answer_replaced': ask_model(rep_img[key], q) if rep_status == 'ok' else '',
        }
        if PARTIAL:
            row['answer_partial'] = ask_model(partial_mask(orig), q)
        buf.append(row)
        n_new += 1
    except Exception as e:
        print(f"[{n+1}/{len(todo)}] 실패(건너뜀): {e}")
    if (n + 1) % 20 == 0 or n == len(todo) - 1:
        flush()
        el = time.time() - start
        rem = el / (n + 1) * (len(todo) - n - 1)
        print(f"[{n+1}/{len(todo)}] 경과 {el/60:.1f}분 / 예상 남은시간 {rem/60:.1f}분 (저장됨: {OUT})", flush=True)
flush()
print("\n끝! 저장 위치:", OUT)
