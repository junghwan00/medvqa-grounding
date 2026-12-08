import os, re, sys, time, random, hashlib, math
import numpy as np
import torch, torch.nn as nn
import pandas as pd
from PIL import Image
from datasets import load_dataset

# 사용법: python3 ft_llavamed.py train [개수]   -> 파인튜닝(LoRA)
#         python3 ft_llavamed.py eval  [개수]   -> 파인튜닝한 모델로 평가 (원본/전체가림/교체)
#         python3 ft_llavamed.py subset         -> 같은 평가 문제만 뽑은 '파인튜닝 전' 결과 파일 만들기
# [debias 버전] DEBIAS=1 이면 예/아니오 학습 문제에서 '망가뜨린 사진'(조각 섞기/검은 사진)일 때 yes/no 확률이 50:50이 되도록 벌점을 더함
#   LAMBDA(벌점 크기, 기본 0.5) PEN_P(벌점을 줄 확률, 기본 1.0) BLIND_MODE(mix|shuffle|black, 기본 mix) SEED
USER = os.environ.get('USER', 'user')
OUTDIR = os.environ.get('OUTDIR', f"/data/{USER}")
CMD = sys.argv[1] if len(sys.argv) > 1 else ''
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
SPLIT_MODE = os.environ.get('SPLIT_MODE', 'orig')       # orig: 원래 train/test | image: 이미지 단위로 20%를 평가용으로 떼어놓기
EPOCHS = int(os.environ.get('EPOCHS', '2'))
LR = float(os.environ.get('LR', '1e-4'))
R = int(os.environ.get('R', '16')); ALPHA = float(os.environ.get('ALPHA', '32'))
ACCUM = int(os.environ.get('ACCUM', '8'))
SAVE_EVERY = int(os.environ.get('SAVE_EVERY', '200'))
CONF_MIN = float(os.environ.get('CONF_MIN', '0.5'))
SEED = int(os.environ.get('SEED', '0'))
DEBIAS = os.environ.get('DEBIAS', '0') == '1'
LAMBDA = float(os.environ.get('LAMBDA', '0.5'))
PEN_P = float(os.environ.get('PEN_P', '1.0'))
BLIND_MODE = os.environ.get('BLIND_MODE', 'mix')
REWEIGHT = os.environ.get('REWEIGHT', '')                       # 'open' 이면 주관식 학습 문제에만 비중 조절 (예/아니오는 그대로 1)
RW_RANGE = float(os.environ.get('RW_RANGE', '0.5'))              # 비중 폭: 질문만으로 맞히는 문제는 1-폭, 사진이 필요한 문제는 1+폭 (평균은 1로 맞춤)
EVAL_EXTRA = os.environ.get('EVAL_EXTRA', '1') == '1'          # 평가 때 '조각 섞기'와 '질문만' 조건도 같이 계산
TAG = f"llavamed_ft_{SPLIT_MODE}" + (f"_s{SEED}" if SEED else "") + ("_debias" if DEBIAS else "") + ("_rwopen" if REWEIGHT == 'open' else "")
CKPT = f"{OUTDIR}/{TAG}_lora.pt"
LABELS = f"{OUTDIR}/vqa_v5b_image_labels.csv"
BASE_RESULTS = f"{OUTDIR}/vqa_v5b_results.csv"
OUT = f"{OUTDIR}/vqa_v5b_{TAG}_test.csv" if (LIMIT and CMD == 'eval') else f"{OUTDIR}/vqa_v5b_{TAG}_results.csv"
MODEL_PATH = "chaoyinshe/llava-med-v1.5-mistral-7b-hf"
if CMD not in ('train', 'eval', 'subset'):
    sys.exit("사용법: python3 ft_llavamed.py [train|eval|subset] [개수]")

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

# ---------- 학습용 / 평가용 나누기 ----------
if SPLIT_MODE == 'image':
    hs = sorted(first_pos); random.Random(0).shuffle(hs)
    held = set(hs[:int(len(hs) * 0.2)])
    is_test = [h in held for (_, _, h, _, _) in items]
else:
    is_test = [s == 'test' for (s, _, _, _, _) in items]
train_idx = [k for k, t in enumerate(is_test) if not t]
test_idx = [k for k, t in enumerate(is_test) if t]
tr_img = {items[k][2] for k in train_idx}; te_img = {items[k][2] for k in test_idx}
print(f"\n[나누기: {SPLIT_MODE}] 학습용 문제 {len(train_idx)}개 (이미지 {len(tr_img)}장) | 평가용 문제 {len(test_idx)}개 (이미지 {len(te_img)}장)")
print(f"[주의 확인] 평가용 이미지 {len(te_img)}장 중 학습용에도 있는 이미지: {len(te_img & tr_img)}장")


# ---------- [방법 2: 주관식용] 학습 문제별 비중 ----------
# '질문만 줬을 때(사진 없이) 파인튜닝 전 모델 답에 정답 단어가 얼마나 들어있나'(재현율 p)를 쉬움 정도로 사용.
#   p 가 높다 = 사진 없이도 맞힘(쉬움) -> 비중 낮춤 / p 가 낮다 = 사진이 필요 -> 비중 높임. 예/아니오는 찍어도 절반이라 건드리지 않음(비중 1).
STOPW = {'a','an','the','of','in','on','is','are','and','with','to','this','it','at','by','for','there'}
def _toks(t): return re.findall(r'[a-z0-9]+', str(t).lower().replace('-', ' '))
def _key(t): return [w for w in _toks(t) if w not in STOPW] or _toks(t)
def _recall(g, a):
    g, a = set(_key(g)), set(_key(a)); return len(g & a) / len(g) if g else 0.0
W = {}
if REWEIGHT == 'open':
    ex_ = pd.read_csv(f"{OUTDIR}/vqa_cf_extra_results.csv", keep_default_na=False)
    ab = {(r.split, int(r.idx)): str(r.answer_absent) for r in ex_.itertuples()}
    raw = {}
    for k in train_idx:
        sp, ix, _, q_, a_ = items[k]
        if str(a_).strip().lower() in ('yes', 'no'): continue
        p_ = _recall(a_, ab.get((sp, ix), ''))
        raw[k] = 1 + RW_RANGE * (1 - 2 * p_)
    mean_w = sum(raw.values()) / max(len(raw), 1)
    W = {k: v / mean_w for k, v in raw.items()}
    ps = [(raw[k] - 1) / RW_RANGE for k in raw]
    n_easy = sum(1 for v in raw.values() if v < 1 - 1e-9)
    print(f"[방법 2: 주관식] 비중 적용 주관식 학습 문제 {len(W)}개 | 질문만으로 정답 단어가 일부라도 들어간 문제 {n_easy}개 ({n_easy/max(len(W),1):.0%}) | 비중 범위 {min(W.values()):.2f}~{max(W.values()):.2f} (평균 1)")

# ---------- 파인튜닝 전(기준) 결과에서 같은 평가 문제만 뽑기 ----------
if CMD == 'subset':
    b = pd.read_csv(BASE_RESULTS, keep_default_na=False)
    keys = {(items[k][0], items[k][1]) for k in test_idx}
    sub = b[[(s, int(i)) in keys for s, i in zip(b['split'], b['idx'])]]
    path = f"{OUTDIR}/vqa_v5b_baseline_{SPLIT_MODE}_testsubset.csv"
    sub.to_csv(path, index=False)
    print(f"파인튜닝 전 결과 중 평가용 문제 {len(sub)}개를 저장: {path}")
    sys.exit(0)

# ---------- 모델 + LoRA ----------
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
        sys.exit("LoRA를 붙일 곳을 못 찾았습니다. 모듈 이름 예: " + str([n for n, _ in model.named_modules()][:8]))
    print(f"LoRA 붙인 곳: {n}개 | 학습할 숫자 {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.1f}M개")

print("\n모델 로딩 중...")
if SEED: torch.manual_seed(SEED)
model = LlavaForConditionalGeneration.from_pretrained(MODEL_PATH, torch_dtype=torch.float16, device_map="auto")
processor = AutoProcessor.from_pretrained(MODEL_PATH)
dev = model.device
inject(model)
print("모델 로딩 완료!")

def make_prompt(q):
    conv = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q.strip() + " Answer in one short sentence."}]}]
    return processor.apply_chat_template(conv, add_generation_prompt=True)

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

# =============================== 학습 ===============================
if CMD == 'train':
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    scaler = torch.amp.GradScaler('cuda')
    pmap = dict(model.named_parameters())

    YES_IDS = NO_IDS = None
    if DEBIAS:
        dummy = Image.new('RGB', (64, 64)); pr = make_prompt("Is there a finding?")
        ipl = len(processor(images=dummy, text=pr)['input_ids'][0])
        def first_tok(ans): return int(processor(images=dummy, text=pr + " " + ans)['input_ids'][0][ipl])
        YES_IDS = sorted({first_tok('yes'), first_tok('Yes')}); NO_IDS = sorted({first_tok('no'), first_tok('No')})
        print(f"[debias] yes 토큰 {YES_IDS} -> {[processor.tokenizer.decode([i]) for i in YES_IDS]} | no 토큰 {NO_IDS} -> {[processor.tokenizer.decode([i]) for i in NO_IDS]}")
        if set(YES_IDS) & set(NO_IDS): sys.exit("yes/no 토큰이 겹쳐요. 알려주세요.")
        print(f"[debias] 켜짐: 벌점 크기 {LAMBDA} | 벌점 줄 확률 {PEN_P} | 망가뜨리는 방식 {BLIND_MODE}\n")
    seq = []
    for e in range(EPOCHS):
        o = list(train_idx); random.Random(1000 + e + 100 * SEED).shuffle(o); seq += o
    if LIMIT: seq = seq[:LIMIT]
    total = len(seq); total_steps = max(1, math.ceil(total / ACCUM))
    start_g = 0
    if os.path.exists(CKPT) and not LIMIT:
        ck = torch.load(CKPT, map_location='cpu')
        for n_, t in ck['lora'].items(): pmap[n_].data.copy_(t.to(pmap[n_].device))
        opt.load_state_dict(ck['opt']); scaler.load_state_dict(ck['scaler']); start_g = ck['g']
        print(f"이전 저장({start_g}번째 학습 샘플)에서 이어서 합니다.")
    print(f"학습 샘플 총 {total}개 (에폭 {EPOCHS}) | 한 번 갱신에 {ACCUM}개 | 시작 위치 {start_g}\n")

    def save(g):
        torch.save({'lora': {n_: p.detach().cpu() for n_, p in model.named_parameters() if p.requires_grad},
                    'opt': opt.state_dict(), 'scaler': scaler.state_dict(), 'g': g}, CKPT)

    t0, run_loss, cnt, shown = time.time(), 0.0, 0, False
    run_b, cnt_b, run_qy = 0.0, 0, 0.0
    for g in range(start_g, total):
        split, idx, h, q, a = items[seq[g]]
        try:
            img = ds[split][idx]['image'].convert('RGB')
            prompt = make_prompt(q)
            full = prompt + " " + str(a).strip() + processor.tokenizer.eos_token
            ip = processor(images=img, text=prompt, return_tensors="pt")
            inp = processor(images=img, text=full, return_tensors="pt")
            ids = inp['input_ids']; labels = ids.clone(); labels[:, :ip['input_ids'].shape[1]] = -100
            if not shown:
                shown = True
                print("[학습 문장 확인] 모델이 맞혀야 하는 부분(라벨):", repr(processor.tokenizer.decode(ids[0][labels[0] != -100])))
                print("[학습 문장 확인] 프롬프트 끝부분:", repr(prompt[-40:]), "\n")
            with torch.autocast('cuda', dtype=torch.float16):
                out = model(input_ids=ids.to(dev), attention_mask=inp['attention_mask'].to(dev),
                            pixel_values=inp['pixel_values'].to(dev, torch.float16), labels=labels.to(dev))
            loss = out.loss
            if not torch.isfinite(loss):
                print(f"[{g+1}] 손실이 이상해서 건너뜀"); opt.zero_grad(set_to_none=True); continue
            scaler.scale(loss * W.get(seq[g], 1.0) / ACCUM).backward()
            run_loss += float(loss); cnt += 1
            if DEBIAS and str(a).strip().lower() in ('yes', 'no') and random.Random(g * 7 + SEED).random() < PEN_P:
                mode = BLIND_MODE if BLIND_MODE != 'mix' else ('shuffle' if g % 2 == 0 else 'black')
                bimg = shuffle_patches(img, f"{split}-{idx}-{g}") if mode == 'shuffle' else Image.new('RGB', img.size, (0, 0, 0))
                ipb = processor(images=bimg, text=prompt, return_tensors="pt")
                with torch.autocast('cuda', dtype=torch.float16):
                    ob = model(input_ids=ipb['input_ids'].to(dev), attention_mask=ipb['attention_mask'].to(dev),
                               pixel_values=ipb['pixel_values'].to(dev, torch.float16))
                lp = torch.log_softmax(ob.logits[0, -1].float(), -1)
                ly = torch.logsumexp(lp[YES_IDS], 0); ln_ = torch.logsumexp(lp[NO_IDS], 0)
                z = torch.logsumexp(torch.stack([ly, ln_]), 0)
                lb = -0.5 * ((ly - z) + (ln_ - z))              # yes:no 가 50:50 일 때 가장 작음 (0.693)
                if torch.isfinite(lb):
                    scaler.scale(LAMBDA * lb / ACCUM).backward()
                    run_b += float(lb); cnt_b += 1; run_qy += float(torch.exp(ly - z))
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
            extra = f" | 망가뜨린 사진 벌점 {run_b/max(cnt_b,1):.3f}(0.693이면 50:50), 그때 yes 확률 {run_qy/max(cnt_b,1):.2f}" if DEBIAS else ""
            print(f"[{g+1}/{total}] 평균 손실 {run_loss/max(cnt,1):.3f}{extra} | 경과 {el/60:.1f}분 | 샘플당 {el/max(g+1-start_g,1):.1f}초 | GPU 최대 {torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
            run_loss, cnt = 0.0, 0
            run_b, cnt_b, run_qy = 0.0, 0, 0.0
        if not LIMIT and ((g + 1) % SAVE_EVERY == 0 or g == total - 1):
            save(g + 1)
    print("\n끝! 저장 위치:", CKPT if not LIMIT else "(시험 실행이라 저장 안 함)")
    sys.exit(0)

# =============================== 평가 ===============================
if not os.path.exists(CKPT):
    sys.exit(f"파인튜닝 결과 파일이 없습니다: {CKPT}  (먼저 train 을 해야 해요)")
pmap = dict(model.named_parameters())
ck = torch.load(CKPT, map_location='cpu')
for n_, t in ck['lora'].items(): pmap[n_].data.copy_(t.to(pmap[n_].device))
print(f"파인튜닝 가중치 불러옴 (학습 샘플 {ck['g']}개 분량)")
for name, mod in list(model.named_modules()):          # 합쳐 넣고 LoRA 껍데기는 제거
    if isinstance(mod, LoRALinear):
        mod.merge()
        setattr(model.get_submodule(name.rsplit('.', 1)[0]), name.split('.')[-1], mod.base)
model.eval()

lab = pd.read_csv(LABELS)
label_of = dict(zip(lab['hash'], lab['label'])); conf_of = dict(zip(lab['hash'], lab['conf']))
rep_of, rep_img = {}, {}
for c in sorted(lab['label'].unique()):
    g_ = lab[(lab['label'] == c) & (lab['conf'] >= CONF_MIN)]
    if len(g_) >= 2:
        h = g_.sort_values('conf', ascending=False).iloc[0]['hash']; rep_of[c] = h
        s, i = first_pos[h]; rep_img[c] = ds[s][i]['image'].convert('RGB')

def ask_model(image, question):
    prompt = make_prompt(question)
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(model.device, torch.float16)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=40)
    return processor.decode(out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()

def full_mask(img): return Image.new('RGB', img.size, (0, 0, 0))

def ask_text_only(question):
    conv = [{"role": "user", "content": [{"type": "text", "text": question.strip() + " Answer in one short sentence."}]}]
    prompt = processor.apply_chat_template(conv, add_generation_prompt=True)
    inputs = processor(text=prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=40)
    return processor.decode(out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()

order = list(test_idx); random.Random(0).shuffle(order)
if LIMIT: order = order[:LIMIT]
done = set()
if os.path.exists(OUT):
    d0 = pd.read_csv(OUT); done = set(zip(d0['split'], d0['idx']))
todo = [k for k in order if (items[k][0], items[k][1]) not in done]
print(f"이번에 평가할 문제 {len(todo)}개\n")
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
        row = {'split': split, 'idx': idx, 'type': classify_type(q, gt), 'question': q, 'gt_answer': gt,
               'modality': mod, 'region': reg, 'clip_conf': round(conf_of[h], 3), 'rep_status': status,
               'answer_original': a_o, 'answer_fullmask': a_f, 'answer_replaced': a_r}
        if EVAL_EXTRA:
            row['answer_shuffle'] = ask_model(shuffle_patches(orig, f"{split}-{idx}"), q)
            row['answer_absent'] = ask_text_only(q)
        buf.append(row)
    except Exception as e:
        print(f"[{n+1}/{len(todo)}] 실패(건너뜀): {e}")
    if (n + 1) % 20 == 0 or n == len(todo) - 1:
        flush(); el = time.time() - start
        print(f"[{n+1}/{len(todo)}] 경과 {el/60:.1f}분 / 예상 남은시간 {el/(n+1)*(len(todo)-n-1)/60:.1f}분 (저장됨: {OUT})", flush=True)
flush()
print("\n끝! 저장 위치:", OUT)
