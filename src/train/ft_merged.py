import os, re, sys, time, random, hashlib, math, json
import torch, torch.nn as nn
import pandas as pd
from PIL import Image
from datasets import load_dataset

# 합친 데이터(VQA-RAD 학습분 + SLAKE 영어 학습분)로 LLaVA-Med LoRA 파인튜닝, 그리고 두 평가셋에서 평가
# 사용법: python ft_merged.py train [개수] | python ft_merged.py eval [개수]   (개수를 주면 시험 실행)
USER = os.environ.get('USER', 'user')
OUTDIR = os.environ.get('OUTDIR', f"/data/{USER}")
CMD = sys.argv[1] if len(sys.argv) > 1 else ''
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
EPOCHS = int(os.environ.get('EPOCHS', '1'))
LR = float(os.environ.get('LR', '1e-4'))
R = int(os.environ.get('R', '16')); ALPHA = float(os.environ.get('ALPHA', '32'))
ACCUM = int(os.environ.get('ACCUM', '8'))
SAVE_EVERY = int(os.environ.get('SAVE_EVERY', '200'))
SEED = int(os.environ.get('SEED', '0'))
SLAKE_N = int(os.environ.get('SLAKE_N', '2500'))               # 학습에 쓸 SLAKE 영어 학습 문항 수 (0 이면 전부)
TRAIN_MAX_MIN = float(os.environ.get('TRAIN_MAX_MIN', '480'))  # 이 시간(분)을 넘기면 저장하고 학습 종료
TAG = "llavamed_ft_merged" + (f"_s{SEED}" if SEED else "")
CKPT = f"{OUTDIR}/{TAG}_lora.pt"
SUF = "_test" if LIMIT else ""
OUT_R = f"{OUTDIR}/vqa_v5b_{TAG}_results{SUF}.csv"
OUT_S = f"{OUTDIR}/slake_{TAG}_results{SUF}.csv"
SL = f"{OUTDIR}/slake"
MODEL_PATH = "chaoyinshe/llava-med-v1.5-mistral-7b-hf"
if CMD not in ('train', 'eval'):
    sys.exit("사용법: python ft_merged.py [train|eval] [개수]")

print("VQA-RAD 로딩 중...")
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
# 이전 실험과 같은 방식: 이미지 단위로 20%를 평가용으로 떼어놓기 (시드 0)
hs = sorted(first_pos); random.Random(0).shuffle(hs)
held = set(hs[:int(len(hs) * 0.2)])
is_test = [h in held for (_, _, h, _, _) in items]
train_idx = [k for k, t in enumerate(is_test) if not t]
test_idx = [k for k, t in enumerate(is_test) if t]
print(f"VQA-RAD 학습용 {len(train_idx)}개 | 평가용 {len(test_idx)}개")

# SLAKE 영어 학습분
slake_train = []
if CMD == 'train':
    tr = json.load(open(f"{SL}/train.json", encoding='utf-8'))
    base_dir = next((p for p in (f"{SL}/imgs", f"{SL}/imgs/imgs") if os.path.isdir(p)), f"{SL}/imgs")
    for d in tr:
        if d.get('q_lang') != 'en': continue
        p = f"{base_dir}/{d['img_name']}"
        if os.path.exists(p): slake_train.append((p, d['question'], str(d['answer']).strip()))
    random.Random(0).shuffle(slake_train)
    print(f"SLAKE 영어 학습 문항 {len(slake_train)}개 중", (SLAKE_N if SLAKE_N else '전부'), "사용")
    if SLAKE_N: slake_train = slake_train[:SLAKE_N]

from transformers import LlavaForConditionalGeneration, AutoProcessor
class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha, dropout=0.05):
        super().__init__()
        self.base, self.scale = base, alpha / r
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=dev))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        out = self.base(x)
        lo = (self.drop(x).to(self.A.dtype) @ self.A.t()) @ self.B.t()
        return out + (lo * self.scale).to(out.dtype)
    @torch.no_grad()
    def merge(self):
        self.base.weight += (self.B @ self.A * self.scale).to(self.base.weight.dtype)

TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj')
def inject(model):
    for p in model.parameters(): p.requires_grad = False
    n = 0
    for name, mod in list(model.named_modules()):
        last = name.split('.')[-1]
        if 'language_model' in name and last in TARGETS and isinstance(mod, nn.Linear):
            parent = model.get_submodule(name.rsplit('.', 1)[0])
            setattr(parent, last, LoRALinear(mod, R, ALPHA)); n += 1
    if n == 0:
        sys.exit("LoRA를 붙일 곳을 못 찾았습니다.")
    print(f"LoRA 붙인 곳: {n}개 | 학습할 숫자 {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.1f}M개")

if SEED: torch.manual_seed(SEED)
print("\n모델 로딩 중...")
model = LlavaForConditionalGeneration.from_pretrained(MODEL_PATH, torch_dtype=torch.float16, device_map="auto")
processor = AutoProcessor.from_pretrained(MODEL_PATH)
dev = model.device
inject(model)
print("모델 로딩 완료!")

def make_prompt(q):
    conv = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q.strip() + " Answer in one short sentence."}]}]
    return processor.apply_chat_template(conv, add_generation_prompt=True)

# =============================== 학습 ===============================
if CMD == 'train':
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    scaler = torch.amp.GradScaler('cuda')
    pmap = dict(model.named_parameters())

    entries = [('rad', items[k][0], items[k][1], items[k][3], items[k][4]) for k in train_idx] + \
              [('slake', p, None, q, a) for (p, q, a) in slake_train]
    seq = []
    for e in range(EPOCHS):
        o = list(range(len(entries))); random.Random(1000 + e + 100 * SEED).shuffle(o); seq += o
    if LIMIT: seq = seq[:LIMIT]
    total = len(seq); total_steps = max(1, math.ceil(total / ACCUM))
    start_g = 0
    if os.path.exists(CKPT) and not LIMIT:
        ck = torch.load(CKPT, map_location='cpu')
        for n_, t in ck['lora'].items(): pmap[n_].data.copy_(t.to(pmap[n_].device))
        opt.load_state_dict(ck['opt']); scaler.load_state_dict(ck['scaler']); start_g = ck['g']
        print(f"이전 저장({start_g}번째 학습 샘플)에서 이어서 합니다.")
    print(f"학습 샘플 총 {total}개 (VQA-RAD {len(train_idx)} + SLAKE {len(slake_train)}, 에폭 {EPOCHS}) | 한 번 갱신에 {ACCUM}개 | 시작 위치 {start_g}\n")

    def save(g):
        torch.save({'lora': {n_: p.detach().cpu() for n_, p in model.named_parameters() if p.requires_grad},
                    'opt': opt.state_dict(), 'scaler': scaler.state_dict(), 'g': g}, CKPT)

    t0, run_loss, cnt, shown = time.time(), 0.0, 0, False
    for g in range(start_g, total):
        src, a1, a2, q, a = entries[seq[g]]
        try:
            img = (ds[a1][a2]['image'] if src == 'rad' else Image.open(a1)).convert('RGB')
            prompt = make_prompt(q)
            full = prompt + " " + str(a).strip() + processor.tokenizer.eos_token
            ip = processor(images=img, text=prompt, return_tensors="pt")
            inp = processor(images=img, text=full, return_tensors="pt")
            ids = inp['input_ids']; labels = ids.clone(); labels[:, :ip['input_ids'].shape[1]] = -100
            if not shown:
                shown = True
                print("[학습 문장 확인] 모델이 맞혀야 하는 부분(라벨):", repr(processor.tokenizer.decode(ids[0][labels[0] != -100])), "\n")
            with torch.autocast('cuda', dtype=torch.float16):
                out = model(input_ids=ids.to(dev), attention_mask=inp['attention_mask'].to(dev),
                            pixel_values=inp['pixel_values'].to(dev, torch.float16), labels=labels.to(dev))
            loss = out.loss
            if not torch.isfinite(loss):
                print(f"[{g+1}] 손실이 이상해서 건너뜀"); opt.zero_grad(set_to_none=True); continue
            scaler.scale(loss / ACCUM).backward()
            run_loss += float(loss); cnt += 1
        except torch.cuda.OutOfMemoryError:
            print(f"[{g+1}] GPU 메모리 부족으로 건너뜀"); opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); continue
        except Exception as e:
            print(f"[{g+1}] 실패(건너뜀): {e}"); continue
        if (g + 1) % ACCUM == 0 or g == total - 1:
            step = (g + 1) // ACCUM
            lr = LR * min(1.0, (step + 1) / 10) * max(0.05, 1 - step / total_steps)
            for pg in opt.param_groups: pg['lr'] = lr
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        if (g + 1) % 20 == 0 or g == total - 1:
            el = time.time() - t0
            print(f"[{g+1}/{total}] 평균 손실 {run_loss/max(cnt,1):.3f} | 경과 {el/60:.1f}분 | 샘플당 {el/max(g+1-start_g,1):.1f}초 | 예상 남은시간 {el/max(g+1-start_g,1)*(total-g-1)/60:.0f}분 | GPU 최대 {torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
            run_loss, cnt = 0.0, 0
        if not LIMIT and ((g + 1) % SAVE_EVERY == 0 or g == total - 1):
            save(g + 1)
        if not LIMIT and (time.time() - t0) / 60 > TRAIN_MAX_MIN:
            save(g + 1); print(f"\n시간 제한({TRAIN_MAX_MIN}분)에 도달해서 {g+1}번째 샘플에서 멈추고 저장했습니다."); break
    print("\n끝! 저장 위치:", CKPT if not LIMIT else "(시험 실행이라 저장 안 함)")
    sys.exit(0)

# =============================== 평가 ===============================
if os.path.exists(CKPT):
    pmap = dict(model.named_parameters())
    ck = torch.load(CKPT, map_location='cpu')
    for n_, t in ck['lora'].items(): pmap[n_].data.copy_(t.to(pmap[n_].device))
    print(f"파인튜닝 가중치 불러옴 (학습 샘플 {ck['g']}개 분량)")
elif LIMIT:
    print("[시험 실행] 저장된 가중치가 없어 평가 경로만 확인합니다")
else:
    sys.exit(f"파인튜닝 결과 파일이 없습니다: {CKPT}  (먼저 train 을 해야 해요)")
for name, mod in list(model.named_modules()):
    if isinstance(mod, LoRALinear):
        mod.merge()
        setattr(model.get_submodule(name.rsplit('.', 1)[0]), name.split('.')[-1], mod.base)
model.eval()

def ask_model(image, question):
    prompt = make_prompt(question)
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(model.device, torch.float16)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=40)
    return processor.decode(out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
def full_mask(img): return Image.new('RGB', img.size, (0, 0, 0))

def run_eval(todo, out_path, make_row, label):
    start, buf = time.time(), []
    def flush():
        nonlocal buf
        if buf: pd.DataFrame(buf).to_csv(out_path, mode='a', header=not os.path.exists(out_path), index=False); buf = []
    print(f"\n[{label}] 이번에 평가할 문제 {len(todo)}개", flush=True)
    for n, it in enumerate(todo):
        try: buf.append(make_row(it))
        except Exception as e: print(f"[{n+1}/{len(todo)}] 실패(건너뜀): {e}")
        if (n + 1) % 20 == 0 or n == len(todo) - 1:
            flush(); el = time.time() - start
            print(f"[{label} {n+1}/{len(todo)}] 경과 {el/60:.1f}분 / 예상 남은시간 {el/(n+1)*(len(todo)-n-1)/60:.1f}분", flush=True)
    flush()

# (1) VQA-RAD 평가용(이미지 단위 20%)
order = list(test_idx); random.Random(0).shuffle(order)
if LIMIT: order = order[:LIMIT]
done = set(zip(*[pd.read_csv(OUT_R)[c] for c in ('split', 'idx')])) if os.path.exists(OUT_R) else set()
def row_rad(k):
    split, idx, h, q, gt = items[k]
    orig = ds[split][idx]['image'].convert('RGB')
    return {'split': split, 'idx': idx, 'type': classify_type(q, gt), 'question': q, 'gt_answer': gt,
            'answer_original': ask_model(orig, q), 'answer_fullmask': ask_model(full_mask(orig), q)}
run_eval([k for k in order if (items[k][0], items[k][1]) not in done], OUT_R, row_rad, 'VQA-RAD')

# (2) SLAKE 영어 평가셋
st = pd.read_csv(f"{SL}/slake_test_en.csv", keep_default_na=False)
if LIMIT: st = st.iloc[:LIMIT]
done_s = set(pd.read_csv(OUT_S)['idx'].astype(int)) if os.path.exists(OUT_S) else set()
def row_sl(r):
    img = Image.open(r.img_path).convert('RGB')
    return {'idx': int(r.idx), 'question': r.question, 'gt_answer': r.gt_answer, 'answer_type': r.answer_type,
            'answer_original': ask_model(img, r.question), 'answer_fullmask': ask_model(full_mask(img), r.question)}
run_eval([r for r in st.itertuples() if int(r.idx) not in done_s], OUT_S, row_sl, 'SLAKE')
print("\n끝! 저장:", OUT_R, OUT_S)
