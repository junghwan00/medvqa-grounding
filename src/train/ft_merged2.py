import os, re, sys, time, random, hashlib, math, json
import numpy as np
import torch, torch.nn as nn
import pandas as pd
from PIL import Image
from datasets import load_dataset

# ft_merged.py 에 '방법 1(DEBIAS)', '방법 2(REWEIGHT)', 'SLAKE 단독(USE_RAD=0)', 추가 평가 조건(조각 섞기, 질문만)을 붙인 버전
# 사용법: python ft_merged2.py qonly [개수]   -> (방법 2 준비) SLAKE 학습 주관식 문제를 '질문만' 줬을 때 파인튜닝 전 모델 답 저장 (한 번만)
#         python ft_merged2.py train [개수] -> 파인튜닝       python ft_merged2.py eval [개수] -> 평가 (개수를 주면 시험 실행)
# 환경변수: EPOCHS(기본 2) USE_RAD(1=합친 데이터, 0=SLAKE 단독) DEBIAS(1=방법 1) LAMBDA(0.5) REWEIGHT(open=방법 2) RW_RANGE(0.5) SLAKE_N(0=전부)
USER = os.environ.get('USER', 'user')
OUTDIR = os.environ.get('OUTDIR', f"/data/{USER}")
CMD = sys.argv[1] if len(sys.argv) > 1 else ''
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
EPOCHS = int(os.environ.get('EPOCHS', '2'))
LR = float(os.environ.get('LR', '1e-4'))
R = int(os.environ.get('R', '16')); ALPHA = float(os.environ.get('ALPHA', '32'))
ACCUM = int(os.environ.get('ACCUM', '8'))
SAVE_EVERY = int(os.environ.get('SAVE_EVERY', '200'))
SEED = int(os.environ.get('SEED', '0'))
SLAKE_N = int(os.environ.get('SLAKE_N', '0'))                  # 학습에 쓸 SLAKE 영어 학습 문항 수 (0 이면 전부 = 4,919)
TRAIN_MAX_MIN = float(os.environ.get('TRAIN_MAX_MIN', '4000'))  # 이 시간(분)을 넘기면 저장하고 학습 종료
USE_RAD = os.environ.get('USE_RAD', '1') == '1'                 # 0 이면 SLAKE 단독 학습
DEBIAS = os.environ.get('DEBIAS', '0') == '1'                   # 방법 1: 망가뜨린 사진에서 yes/no 확률이 50:50 이 되도록 벌점
LAMBDA = float(os.environ.get('LAMBDA', '0.5'))
PEN_P = float(os.environ.get('PEN_P', '1.0'))
BLIND_MODE = os.environ.get('BLIND_MODE', 'mix')
REWEIGHT = os.environ.get('REWEIGHT', '')                       # 'open' 이면 방법 2: 주관식 학습 문제에만 비중 조절
RW_RANGE = float(os.environ.get('RW_RANGE', '0.5'))
EVAL_EXTRA = os.environ.get('EVAL_EXTRA', '1') == '1'           # 평가 때 '조각 섞기'와 '질문만' 조건도 같이 계산
TAG = "llavamed_ft_" + ("merged" if USE_RAD else "slakeonly") + ("_debias" if DEBIAS else "") + ("_rwopen" if REWEIGHT == 'open' else "") \
      + f"_e{EPOCHS}" + (f"_s{SEED}" if SEED else "")
CKPT = f"{OUTDIR}/{TAG}_lora.pt"
SUF = "_test" if LIMIT else ""
OUT_R = f"{OUTDIR}/vqa_v5b_{TAG}_results{SUF}.csv"
OUT_S = f"{OUTDIR}/slake_{TAG}_results{SUF}.csv"
SL = f"{OUTDIR}/slake"
QONLY_CSV = f"{OUTDIR}/slake_train_qonly{'_test' if (CMD == 'qonly' and LIMIT) else ''}.csv"
MODEL_PATH = "chaoyinshe/llava-med-v1.5-mistral-7b-hf"
if CMD not in ('qonly', 'train', 'eval'):
    sys.exit("사용법: python ft_merged2.py [qonly|train|eval] [개수]")
print(f"[설정] 태그 {TAG} | 데이터 {'VQA-RAD+SLAKE' if USE_RAD else 'SLAKE 단독'} | 에폭 {EPOCHS} | 방법 1 {DEBIAS} | 방법 2 {REWEIGHT or '꺼짐'}")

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
slake_all, slake_train = [], []
if CMD in ('train', 'qonly'):
    tr = json.load(open(f"{SL}/train.json", encoding='utf-8'))
    base_dir = next((p for p in (f"{SL}/imgs", f"{SL}/imgs/imgs") if os.path.isdir(p)), f"{SL}/imgs")
    for d in tr:
        if d.get('q_lang') != 'en': continue
        p = f"{base_dir}/{d['img_name']}"
        if os.path.exists(p): slake_all.append((p, d['question'], str(d['answer']).strip()))
    random.Random(0).shuffle(slake_all)
    slake_train = list(slake_all)
    print(f"SLAKE 영어 학습 문항 {len(slake_all)}개 중", (SLAKE_N if (SLAKE_N and CMD == 'train') else '전부'), "사용")
    if SLAKE_N and CMD == 'train': slake_train = slake_train[:SLAKE_N]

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

def ask_text_only(question):
    conv = [{"role": "user", "content": [{"type": "text", "text": question.strip() + " Answer in one short sentence."}]}]
    prompt = processor.apply_chat_template(conv, add_generation_prompt=True)
    inputs = processor(text=prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=40)
    return processor.decode(out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()

def is_yn(a): return str(a).strip().lower() in ('yes', 'no')

# =============== 방법 2 준비: SLAKE 학습 주관식 문제의 '질문만' 답 (파인튜닝 전 모델) ===============
if CMD == 'qonly':
    model.eval()
    todo_q = [(p, q, a) for (p, q, a) in slake_all if not is_yn(a)]
    if LIMIT: todo_q = todo_q[:LIMIT]
    done = set()
    if os.path.exists(QONLY_CSV):
        d0 = pd.read_csv(QONLY_CSV, keep_default_na=False); done = set(zip(d0['img_path'], d0['question']))
    todo_q = [t for t in todo_q if (t[0], t[1]) not in done]
    print(f"SLAKE 학습 주관식 {len(todo_q)}개의 '질문만' 답을 구합니다 (이미 한 것 {len(done)}개는 건너뜀)", flush=True)
    buf, start = [], time.time()
    def flush_q():
        global buf
        if buf: pd.DataFrame(buf).to_csv(QONLY_CSV, mode='a', header=not os.path.exists(QONLY_CSV), index=False); buf = []
    for n, (p, q, a) in enumerate(todo_q):
        try: buf.append({'img_path': p, 'question': q, 'gt_answer': a, 'answer_absent': ask_text_only(q)})
        except Exception as e: print(f"[{n+1}/{len(todo_q)}] 실패(건너뜀): {e}")
        if (n + 1) % 50 == 0 or n == len(todo_q) - 1:
            flush_q(); el = time.time() - start
            print(f"[qonly {n+1}/{len(todo_q)}] 경과 {el/60:.1f}분 / 예상 남은시간 {el/(n+1)*(len(todo_q)-n-1)/60:.1f}분", flush=True)
    flush_q(); print("끝! 저장:", QONLY_CSV); sys.exit(0)

# =============================== 학습 ===============================
if CMD == 'train':
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    scaler = torch.amp.GradScaler('cuda')
    pmap = dict(model.named_parameters())

    entries = ([('rad', items[k][0], items[k][1], items[k][3], items[k][4]) for k in train_idx] if USE_RAD else []) + \
              [('slake', p, None, q, a) for (p, q, a) in slake_train]

    # ---------- 방법 2: 주관식 문제별 학습 비중 = 1 + 폭 x (1 - 2p) (p: 질문만 줬을 때 정답 단어 재현율), 평균 1 로 맞춤 ----------
    STOPW = {'a','an','the','of','in','on','is','are','and','with','to','this','it','at','by','for','there'}
    def _toks(t): return re.findall(r'[a-z0-9]+', str(t).lower().replace('-', ' '))
    def _key(t): return [w for w in _toks(t) if w not in STOPW] or _toks(t)
    def _recall(g, a):
        g, a = set(_key(g)), set(_key(a)); return len(g & a) / len(g) if g else 0.0
    W = {}
    if REWEIGHT == 'open':
        ab_rad, ab_sl = {}, {}
        if USE_RAD:
            ex_ = pd.read_csv(f"{OUTDIR}/vqa_cf_extra_results.csv", keep_default_na=False)
            ab_rad = {(r.split, int(r.idx)): str(r.answer_absent) for r in ex_.itertuples()}
        if os.path.exists(QONLY_CSV):
            q_ = pd.read_csv(QONLY_CSV, keep_default_na=False)
            ab_sl = {(r.img_path, r.question): str(r.answer_absent) for r in q_.itertuples()}
        elif not LIMIT:
            sys.exit(f"{QONLY_CSV} 가 없습니다. 먼저 python ft_merged2.py qonly 를 한 번 실행하세요.")
        else:
            print("[시험 실행] SLAKE 질문만 답 파일이 없어 SLAKE 비중은 p=0.5(=1)로 둡니다")
        raw, miss = {}, 0
        for ei, (src, a1, a2, q_, a_) in enumerate(entries):
            if is_yn(a_): continue
            if src == 'rad': ab = ab_rad.get((a1, a2))
            else: ab = ab_sl.get((a1, q_))
            if ab is None: ab = ''; p_ = 0.5; miss += 1
            else: p_ = _recall(a_, ab)
            raw[ei] = 1 + RW_RANGE * (1 - 2 * p_)
        mean_w = sum(raw.values()) / max(len(raw), 1)
        W = {k: v / mean_w for k, v in raw.items()}
        n_easy = sum(1 for v in raw.values() if v < 1 - 1e-9)
        print(f"[방법 2: 주관식] 비중 적용 주관식 학습 문제 {len(W)}개 | 질문만으로 정답 단어가 일부라도 들어간 문제 {n_easy}개 ({n_easy/max(len(W),1):.0%}) | 비중 범위 {min(W.values()):.2f}~{max(W.values()):.2f} (평균 1) | 답 파일에 없어 p=0.5 로 둔 문제 {miss}개")

    # ---------- 방법 1: yes / no 토큰 ----------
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
        o = list(range(len(entries))); random.Random(1000 + e + 100 * SEED).shuffle(o); seq += o
    if LIMIT: seq = seq[:LIMIT]
    total = len(seq); total_steps = max(1, math.ceil(total / ACCUM))
    start_g = 0
    if os.path.exists(CKPT) and not LIMIT:
        ck = torch.load(CKPT, map_location='cpu')
        for n_, t in ck['lora'].items(): pmap[n_].data.copy_(t.to(pmap[n_].device))
        opt.load_state_dict(ck['opt']); scaler.load_state_dict(ck['scaler']); start_g = ck['g']
        print(f"이전 저장({start_g}번째 학습 샘플)에서 이어서 합니다.")
    print(f"학습 샘플 총 {total}개 (VQA-RAD {len(train_idx) if USE_RAD else 0} + SLAKE {len(slake_train)}, 에폭 {EPOCHS}) | 한 번 갱신에 {ACCUM}개 | 시작 위치 {start_g}\n")

    def save(g):
        torch.save({'lora': {n_: p.detach().cpu() for n_, p in model.named_parameters() if p.requires_grad},
                    'opt': opt.state_dict(), 'scaler': scaler.state_dict(), 'g': g}, CKPT)

    t0, run_loss, cnt, shown = time.time(), 0.0, 0, False
    run_b, cnt_b, run_qy = 0.0, 0, 0.0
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
            scaler.scale(loss * W.get(seq[g], 1.0) / ACCUM).backward()
            run_loss += float(loss); cnt += 1
            if DEBIAS and is_yn(a) and random.Random(g * 7 + SEED).random() < PEN_P:
                mode = BLIND_MODE if BLIND_MODE != 'mix' else ('shuffle' if g % 2 == 0 else 'black')
                bimg = shuffle_patches(img, f"{src}-{a1}-{a2}-{g}") if mode == 'shuffle' else Image.new('RGB', img.size, (0, 0, 0))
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
            print(f"[{g+1}/{total}] 평균 손실 {run_loss/max(cnt,1):.3f}{extra} | 경과 {el/60:.1f}분 | 샘플당 {el/max(g+1-start_g,1):.1f}초 | 예상 남은시간 {el/max(g+1-start_g,1)*(total-g-1)/60:.0f}분 | GPU 최대 {torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
            run_loss, cnt = 0.0, 0
            run_b, cnt_b, run_qy = 0.0, 0, 0.0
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
    row = {'split': split, 'idx': idx, 'type': classify_type(q, gt), 'question': q, 'gt_answer': gt,
           'answer_original': ask_model(orig, q), 'answer_fullmask': ask_model(full_mask(orig), q)}
    if EVAL_EXTRA:
        row['answer_shuffle'] = ask_model(shuffle_patches(orig, f"{split}-{idx}"), q)
        row['answer_absent'] = ask_text_only(q)
    return row
run_eval([k for k in order if (items[k][0], items[k][1]) not in done], OUT_R, row_rad, 'VQA-RAD')

# (2) SLAKE 영어 평가셋
st = pd.read_csv(f"{SL}/slake_test_en.csv", keep_default_na=False)
if LIMIT: st = st.iloc[:LIMIT]
done_s = set(pd.read_csv(OUT_S)['idx'].astype(int)) if os.path.exists(OUT_S) else set()
def row_sl(r):
    img = Image.open(r.img_path).convert('RGB')
    row = {'idx': int(r.idx), 'question': r.question, 'gt_answer': r.gt_answer, 'answer_type': r.answer_type,
           'answer_original': ask_model(img, r.question), 'answer_fullmask': ask_model(full_mask(img), r.question)}
    if EVAL_EXTRA:
        row['answer_shuffle'] = ask_model(shuffle_patches(img, f"slake-{int(r.idx)}"), r.question)
        row['answer_absent'] = ask_text_only(r.question)
    return row
run_eval([r for r in st.itertuples() if int(r.idx) not in done_s], OUT_S, row_sl, 'SLAKE')
print("\n끝! 저장:", OUT_R, OUT_S)
