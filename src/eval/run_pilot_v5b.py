import os, re, sys, time, random, hashlib, subprocess
import torch
import pandas as pd
from PIL import Image
from datasets import load_dataset
from transformers import LlavaForConditionalGeneration, AutoProcessor, CLIPModel, CLIPProcessor

USER = os.environ.get('USER', 'user')
OUTDIR = os.environ.get('OUTDIR', f"/data/{USER}")
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None
OLD = f"{OUTDIR}/vqa_v5_results.csv"            # 이미 끝난 원본/전체가림 답변 재사용
OUT = f"{OUTDIR}/vqa_v5b_test.csv" if LIMIT else f"{OUTDIR}/vqa_v5b_results.csv"
CONF_MIN = float(os.environ.get('CONF_MIN', '0.5'))                                   # 이름표 확신도가 이보다 낮으면 교체에서 제외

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
hashes = sorted(first_pos)
print(f"전체 문제 {len(items)}개 | 고유 이미지 {len(hashes)}장")

# ---------- 1. 이미지 내용을 보고 촬영방식+부위 이름표 붙이기 (CLIP 제로샷) ----------
CLASSES = {
    'XRAY_chest':   ["a chest x-ray", "a frontal chest radiograph", "a PA chest film"],
    'XRAY_abdomen': ["an abdominal x-ray", "a plain abdominal radiograph"],
    'CT_head':      ["a CT scan of the head", "an axial head CT image of the brain"],
    'CT_chest':     ["a CT scan of the chest", "an axial chest CT image of the lungs"],
    'CT_abdomen':   ["a CT scan of the abdomen", "an axial abdominal CT image"],
    'MRI_head':     ["an MRI of the brain", "an axial brain MRI image"],
    'MRI_chest':    ["an MRI of the chest", "a cardiac MRI image"],
    'MRI_abdomen':  ["an MRI of the abdomen", "an axial abdominal MRI image"],
}
cls_names = list(CLASSES)
prompts, prompt_cls = [], []
for ci, c in enumerate(cls_names):
    for p in CLASSES[c]:
        prompts.append(p); prompt_cls.append(ci)

print("\n이미지 분류용 모델 로딩 중...")
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
try:
    CLIP_ID = "flaviagiammarino/pubmed-clip-vit-base-patch32"
    clip = CLIPModel.from_pretrained(CLIP_ID).to(dev).eval(); clip_proc = CLIPProcessor.from_pretrained(CLIP_ID)
except Exception as e:
    print("PubMedCLIP 로딩 실패, 일반 CLIP으로 대체:", str(e)[:100])
    CLIP_ID = "openai/clip-vit-base-patch32"
    clip = CLIPModel.from_pretrained(CLIP_ID).to(dev).eval(); clip_proc = CLIPProcessor.from_pretrained(CLIP_ID)
print("분류 모델:", CLIP_ID)

pc = torch.tensor(prompt_cls)
probs_all = {}
with torch.no_grad():
    for b in range(0, len(hashes), 16):
        hs = hashes[b:b + 16]
        imgs = [ds[first_pos[h][0]][first_pos[h][1]]['image'].convert('RGB') for h in hs]
        inp = clip_proc(text=prompts, images=imgs, return_tensors='pt', padding=True).to(dev)
        lg = clip(**inp).logits_per_image.float().cpu()                       # [B, 프롬프트수]
        per_cls = torch.stack([lg[:, pc == ci].mean(1) for ci in range(len(cls_names))], 1)
        pr = per_cls.softmax(1)
        for h, p in zip(hs, pr): probs_all[h] = p
label_of, conf_of = {}, {}
for h, p in probs_all.items():
    k = int(p.argmax()); label_of[h] = cls_names[k]; conf_of[h] = float(p[k])
del clip; torch.cuda.empty_cache() if dev == 'cuda' else None

lab = pd.DataFrame({'hash': hashes, 'label': [label_of[h] for h in hashes], 'conf': [conf_of[h] for h in hashes]})
lab.to_csv(f"{OUTDIR}/vqa_v5b_image_labels.csv", index=False)
print("\n[이미지 이름표별 장수] (확신도 평균)")
print(lab.groupby('label')['conf'].agg(['count', 'mean']).round(2).to_string())

# 글(질문)에서 뽑은 부위와 비교: 얼마나 일치하나 (이름표가 믿을만한지 확인용)
REG = {'head': r'brain|head|skull|ventric|cerebr|cerebell', 'chest': r'chest|lung|pleura|pneumo|heart|cardi|mediastin|rib|thora',
       'abdomen': r'abdom|liver|hepat|spleen|kidney|renal|bowel|colon|stomach|pelvi|gallbladder|pancrea'}
txt = {}
for s, i, h, q, a in items: txt.setdefault(h, []).append(q + ' ' + str(a))
agree = tot = 0
for h in hashes:
    t = ' '.join(txt[h]).lower()
    cnt = {k: len(re.findall(p, t)) for k, p in REG.items()}
    best = max(cnt.values())
    if best == 0 or list(cnt.values()).count(best) > 1: continue
    reg = [k for k, v in cnt.items() if v == best][0]
    tot += 1; agree += (label_of[h].split('_')[1] == reg)
print(f"\n[검증] 질문 글에서 부위를 알 수 있는 이미지 {tot}장 중 이미지 이름표의 부위와 일치: {agree}장 ({agree/max(tot,1):.0%})")

# 대표 이미지: 각 이름표에서 확신도가 가장 높은 이미지 1장 (그 이름표 이미지가 2장 이상일 때만)
rep_of = {}
os.makedirs(f"{OUTDIR}/vqa_v5b_rep_images", exist_ok=True)
rep_img = {}
for c in cls_names:
    g = lab[(lab['label'] == c) & (lab['conf'] >= CONF_MIN)]
    if len(g) >= 2:
        h = g.sort_values('conf', ascending=False).iloc[0]['hash']
        rep_of[c] = h
        s, i = first_pos[h]
        rep_img[c] = ds[s][i]['image'].convert('RGB')
        rep_img[c].save(f"{OUTDIR}/vqa_v5b_rep_images/{c}.png")
# 눈으로 확인용 모음 이미지 (이름표별로 무작위 8장씩)
for c in cls_names:
    g = lab[lab['label'] == c]
    if len(g) == 0: continue
    pick = list(g['hash'].sample(min(8, len(g)), random_state=0))
    sheet = Image.new('RGB', (4 * 200, 2 * 200), 'white')
    for n, h in enumerate(pick):
        s, i = first_pos[h]
        im = ds[s][i]['image'].convert('RGB'); im.thumbnail((200, 200))
        sheet.paste(im, ((n % 4) * 200, (n // 4) * 200))
    sheet.save(f"{OUTDIR}/vqa_v5b_rep_images/sheet_{c}.png")
print("\n[대표 이미지]")
for c, h in rep_of.items():
    print(f"  {c}: 확신도 {conf_of[h]:.2f}, 그 사진에 붙은 질문 {len(txt[h])}개는 교체 분석에서 제외")
print("  (이미지가 1장뿐이거나 확신도가 낮은 이름표는 대표를 못 정해 교체 안 함:", [c for c in cls_names if c not in rep_of], ")")

# ---------- 2. 기존 실험 멈추고 이어받기 ----------
if os.environ.get('KILL_OLD', '1') == '1':
    print("\n기존 v5 실험을 멈춥니다 (원본/전체가림 답은 저장된 것까지 재사용)")
    subprocess.run(["pkill", "-f", "run_pilot_v5.py"])
    time.sleep(8)
old = {}
if os.path.exists(OLD):
    o = pd.read_csv(OLD, keep_default_na=False)
    for r in o.to_dict('records'):
        old[(r['split'], int(r['idx']))] = r
print(f"재사용할 기존 답변: {len(old)}문제")

print("\n모델 로딩 중...")
model_path = "chaoyinshe/llava-med-v1.5-mistral-7b-hf"
model = LlavaForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.float16, device_map="auto")
processor = AutoProcessor.from_pretrained(model_path)
print("모델 로딩 완료!")

def ask_model(image, question):
    prompt_q = question.strip() + " Answer in one short sentence."
    conv = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_q}]}]
    prompt = processor.apply_chat_template(conv, add_generation_prompt=True)
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(model.device, torch.float16)
    out = model.generate(**inputs, max_new_tokens=40)
    return processor.decode(out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()

def full_mask(img):
    return Image.new('RGB', img.size, (0, 0, 0))

order = list(range(len(items)))
random.Random(0).shuffle(order)
if LIMIT: order = order[:LIMIT]
done = set()
if os.path.exists(OUT):
    d0 = pd.read_csv(OUT); done = set(zip(d0['split'], d0['idx']))
todo = [k for k in order if (items[k][0], items[k][1]) not in done]
print(f"이번에 할 문제 {len(todo)}개 (그중 원본/전체가림을 새로 계산해야 하는 것: {sum(1 for k in todo if (items[k][0], items[k][1]) not in old)}개)\n")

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
        key = (split, idx)
        if key in old:
            a_o, a_f = old[key]['answer_original'], old[key]['answer_fullmask']
        else:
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
