# 공용 함수: 채점 규칙 + 모델 불러오기(LLaVA-Med, Qwen3.5-4B). 답 생성(ask)과 "특정 답의 로그확률"(score) 제공
import os, re
import numpy as np, pandas as pd
STOP = {'a','an','the','of','in','on','is','are','and','with','to','this','it','at','by','for','there'}
toks = lambda t: re.findall(r'[a-z0-9]+', str(t).lower().replace('-', ' '))
def key(t): return [w for w in toks(t) if w not in STOP] or toks(t)
ANTI = [('left','right'),('upper','lower'),('anterior','posterior'),('superior','inferior'),('increased','decreased'),('bilateral','unilateral'),('pa','ap'),('axial','coronal'),('axial','sagittal'),('coronal','sagittal')]
def contradict(g, a):
    G, A = set(toks(g)), set(toks(a)); return any((u in G and v in A and u not in A) or (v in G and u in A and v not in A) for u, v in ANTI)
def recall(g, a):
    if contradict(g, a): return 0.0
    g, a = set(key(g)), set(key(a)); return len(g & a) / len(g) if g else 0.0
def pref(t):
    t = str(t).strip().lower(); return 'yes' if t.startswith('yes') else ('no' if t.startswith('no') else 'other')
def ok_series(df, col):
    g = df['gt_answer'].astype(str).str.strip().str.lower(); yn = g.isin(['yes', 'no']); a = df[col].astype(str)
    rec = pd.Series([recall(x, y) for x, y in zip(df['gt_answer'], a)], index=df.index)
    return (a.map(pref) == g).where(yn, rec >= 0.5).astype(float)

def load_model(which):
    import torch, transformers
    from types import SimpleNamespace
    assert which in ('llava', 'qwen')
    if which == 'llava':
        from transformers import LlavaForConditionalGeneration, AutoProcessor
        MID = "chaoyinshe/llava-med-v1.5-mistral-7b-hf"
        model = LlavaForConditionalGeneration.from_pretrained(MID, torch_dtype=torch.float16, device_map="auto"); processor = AutoProcessor.from_pretrained(MID)
        def build(image, q):
            p = q.strip() + " Answer in one short sentence."
            content = ([{"type": "image"}] if image is not None else []) + [{"type": "text", "text": p}]
            prompt = processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
            return (processor(images=image, text=prompt, return_tensors="pt").to(model.device, torch.float16) if image is not None
                    else processor(text=prompt, return_tensors="pt").to(model.device))
    else:
        from transformers import AutoProcessor
        MID = os.environ.get("MODEL", "Qwen/Qwen3.5-4B")
        processor = AutoProcessor.from_pretrained(MID)
        cls = getattr(transformers, "AutoModelForMultimodalLM", None) or getattr(transformers, "AutoModelForImageTextToText")
        try: model = cls.from_pretrained(MID, dtype=torch.bfloat16, device_map="auto")
        except TypeError: model = cls.from_pretrained(MID, torch_dtype=torch.bfloat16, device_map="auto")
        def build(image, q):
            p = q.strip() + " Answer in one short sentence."
            content = ([{"type": "image", "image": image}] if image is not None else []) + [{"type": "text", "text": p}]
            msgs = [{"role": "user", "content": content}]
            try: inp = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False)
            except TypeError: inp = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
            return inp.to(model.device)
    def ask(image, q):
        inp = build(image, q)
        with torch.no_grad(): out = model.generate(**inp, max_new_tokens=40, **(dict(do_sample=False) if which == 'qwen' else {}))
        txt = processor.decode(out[0][inp['input_ids'].shape[-1]:], skip_special_tokens=True).strip()
        return re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
    tok = processor.tokenizer
    def ans_ids(ans, k=8):
        return tok(ans, add_special_tokens=False, return_tensors='pt').input_ids[0][:k].to(model.device)
    @torch.no_grad()
    def score(inp, ids):   # 주어진 입력(inp) 뒤에 답 토큰(ids)이 나올 로그확률의 합
        n0 = inp['input_ids'].shape[-1]; k = ids.shape[0]
        full = torch.cat([inp['input_ids'], ids[None].to(inp['input_ids'].device)], dim=1); kw = {}
        for name, v in inp.items():
            if name == 'input_ids': continue
            if name == 'attention_mask': continue
            if 'token_type' in name and torch.is_tensor(v) and v.dim() == 2 and v.shape[-1] == n0:
                kw[name] = torch.cat([v, torch.zeros(v.shape[0], k, dtype=v.dtype, device=v.device)], dim=1); continue
            kw[name] = v
        try: out = model(input_ids=full, attention_mask=torch.ones_like(full), logits_to_keep=k + 1, **kw)
        except TypeError: out = model(input_ids=full, attention_mask=torch.ones_like(full), **kw)
        L = out.logits[0]; lg = (L[n0 - 1: n0 - 1 + k] if L.shape[0] == full.shape[1] else L[:k]).float()
        return torch.log_softmax(lg, -1).gather(1, ids[:, None].to(lg.device)).sum().item()
    return SimpleNamespace(which=which, model=model, processor=processor, build=build, ask=ask, ans_ids=ans_ids, score=score)
