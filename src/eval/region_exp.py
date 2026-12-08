# 영역 기반 실험 (SLAKE 박스 사용)
#  python region_exp.py llava|qwen mask [문항수]  : 정답 영역 가림 / 같은 크기 무작위 영역 가림 / 정답 영역만 남김 으로 다시 답하게 함
#  python region_exp.py llava|qwen attr [문항수]  : 사진을 조금씩 가려 보며(occlusion) 답의 로그확률이 얼마나 떨어지는지로 중요도 지도를 만들고 박스와 비교
import os, sys, json, time, random, numpy as np, pandas as pd
from PIL import Image
from slake_common import load_model
D = os.environ.get('OUTDIR', f"/data/{os.environ.get('USER','user')}")
WHICH, MODE = sys.argv[1], sys.argv[2]; LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else None
assert WHICH in ('llava', 'qwen') and MODE in ('mask', 'attr')
q = pd.read_csv(f"{D}/slake_region_q.csv", keep_default_na=False).sample(frac=1, random_state=0).reset_index(drop=True)   # 두 모델이 같은 문항, 같은 순서
if LIMIT: q = q.iloc[:LIMIT]
TEST = LIMIT is not None and LIMIT <= 10   # 10개 이하는 시험 실행(결과 파일 이름에 _test)
OUT = f"{D}/slake_region_{WHICH}_{MODE}" + ("_test" if TEST else "") + ".csv"
done = set(pd.read_csv(OUT, keep_default_na=False)['idx'].astype(int)) if os.path.exists(OUT) else set()
todo = q[~q['idx'].isin(done)]; print(f"[{WHICH}/{MODE}] 문항 {len(q)}개 중 이번에 할 것 {len(todo)}개", flush=True)
m = load_model(WHICH); print("모델 로딩 완료", flush=True)

def black(img, boxes):
    a = np.array(img)
    for x1, y1, x2, y2 in boxes: a[max(y1, 0):y2, max(x1, 0):x2] = 0
    return Image.fromarray(a)
def only(img, boxes):
    a = np.array(img); o = np.zeros_like(a)
    for x1, y1, x2, y2 in boxes: o[max(y1, 0):y2, max(x1, 0):x2] = a[max(y1, 0):y2, max(x1, 0):x2]
    return Image.fromarray(o)
def rand_boxes(boxes, W, H, rng):
    gt = np.zeros((H, W), bool)
    for x1, y1, x2, y2 in boxes: gt[max(y1, 0):y2, max(x1, 0):x2] = True
    out = []
    for x1, y1, x2, y2 in boxes:
        w, h = max(x2 - x1, 1), max(y2 - y1, 1); best = None
        for _ in range(40):
            x = rng.randint(0, max(W - w, 0)); y = rng.randint(0, max(H - h, 0)); ov = gt[y:y + h, x:x + w].mean()
            if best is None or ov < best[0]: best = (ov, x, y)
            if ov == 0: break
        out.append([best[1], best[2], best[1] + w, best[2] + h])
    return out

G = 7   # 7x7 위치에서 사진의 1/4 x 1/4 크기 창을 가려 봄 (49번)
def box_mask(boxes, W, H):
    bm = np.zeros((64, 64), bool)
    for x1, y1, x2, y2 in boxes:
        a, b = int(max(y1, 0) / H * 64), int(max(x1, 0) / W * 64)
        bm[a:max(int(np.ceil(y2 / H * 64)), a + 1), b:max(int(np.ceil(x2 / W * 64)), b + 1)] = True
    return bm
def heat_map(img, qtext, ans):
    ids = m.ans_ids(ans); base = m.score(m.build(img, qtext), ids)
    W, H = img.size; ww, hh = W / 4, H / 4; sx, sy = (W - ww) / (G - 1), (H - hh) / (G - 1)
    acc, cnt, arr = np.zeros((64, 64)), np.zeros((64, 64)), np.array(img)
    for i in range(G):
        for j in range(G):
            x1, y1 = int(j * sx), int(i * sy); x2, y2 = int(x1 + ww), int(y1 + hh)
            a = arr.copy(); a[y1:y2, x1:x2] = 0
            d = base - m.score(m.build(Image.fromarray(a), qtext), ids)
            gx1, gy1 = int(x1 / W * 64), int(y1 / H * 64); gx2, gy2 = max(int(np.ceil(x2 / W * 64)), gx1 + 1), max(int(np.ceil(y2 / H * 64)), gy1 + 1)
            acc[gy1:gy2, gx1:gx2] += d; cnt[gy1:gy2, gx1:gx2] += 1
    return base, acc / np.maximum(cnt, 1)
def metrics(hm, bm):
    pos = np.maximum(hm, 0); tot = pos.sum(); area = float(bm.mean())
    in_box = float(pos[bm].sum() / tot) if tot > 0 else np.nan
    pointing = float(bm[np.unravel_index(np.argmax(hm), hm.shape)])
    a, b = hm[bm], hm[~bm]
    auc = (pd.Series(np.r_[a, b]).rank().values[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)) if len(a) and len(b) else np.nan
    return pointing, in_box, area, (in_box / area if area > 0 else np.nan), float(auc)

if MODE == 'attr':
    res = pd.read_csv(f"{D}/slake_{WHICH}_results.csv", keep_default_na=False).set_index('idx')['answer_original']
    HP = OUT.replace('.csv', '_heat.npz'); heats = dict(np.load(HP)) if os.path.exists(HP) else {}
buf, start = [], time.time()
def flush():
    global buf
    if buf: pd.DataFrame(buf).to_csv(OUT, mode='a', header=not os.path.exists(OUT), index=False); buf = []
    if MODE == 'attr' and heats: np.savez_compressed(HP, **heats)
for n, r in enumerate(todo.itertuples()):
    try:
        img = Image.open(r.img_path).convert('RGB'); W, H = img.size; boxes = json.loads(r.boxes_json)
        if MODE == 'mask':
            rng1, rng2 = random.Random(int(r.idx) * 10 + 1), random.Random(int(r.idx) * 10 + 2)
            buf.append({'idx': int(r.idx), 'answer_hide_gt': m.ask(black(img, boxes), r.question),
                        'answer_hide_r1': m.ask(black(img, rand_boxes(boxes, W, H, rng1)), r.question), 'answer_hide_r2': m.ask(black(img, rand_boxes(boxes, W, H, rng2)), r.question),
                        'answer_only_gt': m.ask(only(img, boxes), r.question)})
        else:
            ans = str(res.loc[int(r.idx)]).strip()
            if not ans: continue
            base, hm = heat_map(img, r.question, ans); pt, ib, ar, lift, auc = metrics(hm, box_mask(boxes, W, H)); heats[str(int(r.idx))] = hm.astype(np.float32)
            buf.append({'idx': int(r.idx), 'base_score': round(base, 3), 'pointing': pt, 'in_box': ib, 'area': ar, 'lift': lift, 'auc': auc})
    except Exception as e:
        print(f"[{n+1}/{len(todo)}] 실패(건너뜀): {type(e).__name__}: {e}", flush=True)
        e = None; import gc, torch; gc.collect(); torch.cuda.empty_cache()
    if (n + 1) % 10 == 0 or n == len(todo) - 1:
        flush(); el = time.time() - start; print(f"[{n+1}/{len(todo)}] 경과 {el/60:.1f}분 / 예상 남은시간 {el/(n+1)*(len(todo)-n-1)/60:.1f}분", flush=True)
flush(); print("끝! 저장:", OUT)
