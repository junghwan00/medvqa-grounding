# SLAKE 문항 <-> 사진 속 영역(박스) 연결표 만들기. 질문/정답에 나온 장기 이름과 같은 이름의 박스를 정답 영역으로 사용
import os, re, json, collections, numpy as np, pandas as pd
from PIL import Image
D = os.environ.get('OUTDIR', f"/data/{os.environ.get('USER','user')}"); SL = f"{D}/slake"
df = pd.read_csv(f"{SL}/slake_test_en.csv", keep_default_na=False)
data = [x for x in json.load(open(f"{SL}/test.json", encoding='utf-8')) if x.get('q_lang') == 'en']
assert len(df) == len(data), (len(df), len(data))
GENERIC = {'left', 'right', 'upper', 'lower', 'middle', 'anterior', 'posterior', 'small', 'large', 'lobe', 'of', 'the'}
sing = lambda w: w[:-1] if len(w) > 3 and w.endswith('s') else w
words = lambda t: [sing(w) for w in re.findall(r'[a-z]+', str(t).lower())]
def parse_boxes(obj):
    out = []
    def add(name, b):
        if isinstance(b, (list, tuple)) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b): out.append((str(name), [float(v) for v in b]))
        elif isinstance(b, (list, tuple)):
            for bb in b: add(name, bb)
        elif isinstance(b, dict):
            for k, v in b.items(): add(k, v)
    if isinstance(obj, dict):
        for k, v in obj.items(): add(k, v)
    elif isinstance(obj, list):
        for it in obj:
            if isinstance(it, dict):
                for k, v in it.items(): add(k, v)
    return out
def to_xyxy(b, W, H):
    x, y, p, q = b; tol = 1.03
    if x >= 0 and y >= 0 and p > 0 and q > 0 and x + p <= W * tol and y + q <= H * tol: return [x, y, x + p, y + q], 'xywh'
    if p > x and q > y and x >= 0 and y >= 0 and p <= W * tol and q <= H * tol: return [x, y, p, q], 'xyxy'
    return None, 'bad'
stat = collections.Counter(); rows = []; cache = {}
for r, d in zip(df.itertuples(), data):
    folder = os.path.dirname(r.img_path); p = f"{folder}/detection.json"
    if not os.path.exists(p): stat['detection.json 없음'] += 1; continue
    if folder not in cache:
        W, H = Image.open(r.img_path).size; cache[folder] = (W, H, parse_boxes(json.load(open(p, encoding='utf-8'))))
    W, H, boxes = cache[folder]
    if not boxes: stat['박스 0개'] += 1; continue
    text = set(words(r.question) + words(r.gt_answer)); names, xy = [], []
    for name, b in boxes:
        key = [w for w in words(name) if w not in GENERIC] or words(name)
        if key and any(w in text for w in key):
            bb, fmt = to_xyxy(b, W, H); stat['박스형식 ' + fmt] += 1
            if bb: names.append(name); xy.append([int(round(v)) for v in bb])
    if not xy: stat['질문/정답과 맞는 박스 없음'] += 1; continue
    m = np.zeros((H, W), bool)
    for x1, y1, x2, y2 in xy: m[max(y1, 0):y2, max(x1, 0):x2] = True
    af = float(m.mean()); stat['연결됨'] += 1
    rows.append({'idx': int(r.idx), 'question': r.question, 'gt_answer': r.gt_answer, 'answer_type': r.answer_type, 'content_type': data[int(r.idx)].get('content_type'),
                 'img_path': r.img_path, 'W': W, 'H': H, 'matched': '|'.join(names), 'boxes_json': json.dumps(xy), 'area_frac': round(af, 4)})
out = pd.DataFrame(rows)
print('전체 문항', len(df), '|', dict(stat))
print(f"영역 연결된 문항 {len(out)}개 ({100*len(out)/len(df):.1f}%)")
if len(out):
    use = out[(out.area_frac >= 0.02) & (out.area_frac <= 0.6)].copy()
    print(f"실험에 쓸 문항(영역 넓이 2~60%): {len(use)}개 | 예/아니오(정답 yes/no) {int(use.gt_answer.str.lower().isin(['yes','no']).sum())} | 그 외 {int((~use.gt_answer.str.lower().isin(['yes','no'])).sum())}")
    print('질문 유형별:', use.content_type.value_counts().to_dict()); print('영역 넓이 분위수:', use.area_frac.describe()[['min', '25%', '50%', '75%', 'max']].round(3).to_dict())
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 50)
    print('\n[연결 예시 10개]'); print(use.sample(min(10, len(use)), random_state=0)[['question', 'gt_answer', 'matched', 'area_frac']].to_string(index=False))
    use.to_csv(f"{D}/slake_region_q.csv", index=False, encoding='utf-8'); print('\n저장:', f"{D}/slake_region_q.csv")
