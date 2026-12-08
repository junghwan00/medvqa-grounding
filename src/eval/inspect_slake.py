# SLAKE 폴더 구조와 영역(박스) 정보 확인용 (읽기만 함)
import os, json, collections
D = os.environ.get('OUTDIR', f"/data/{os.environ.get('USER','user')}"); SL = f"{D}/slake"
print('slake 폴더:', os.listdir(SL))
base = next((p for p in (f"{SL}/imgs", f"{SL}/imgs/imgs") if os.path.isdir(p)), None); print('이미지 폴더 위치:', base)
dirs = sorted(os.listdir(base)); print('이미지 폴더 수:', len(dirs), dirs[:5])
for d in dirs[:3]: print(' ', d, '->', os.listdir(f"{base}/{d}"))
n_det = sum(os.path.exists(f"{base}/{d}/detection.json") for d in dirs); print('detection.json 이 있는 폴더:', n_det, '/', len(dirs))
for d in dirs[:2]:
    p = f"{base}/{d}/detection.json"
    if os.path.exists(p): print('\n[detection.json 앞부분]', d); print(open(p, encoding='utf-8').read()[:600])
data = [x for x in json.load(open(f"{SL}/test.json", encoding='utf-8')) if x.get('q_lang') == 'en']
print('\n[영어 문항 예시 6개]')
for x in data[:6]: print({k: x.get(k) for k in ('img_name', 'question', 'answer', 'location', 'modality', 'content_type', 'base_type', 'triple')})
print('\n[질문 유형(content_type) 분포]', collections.Counter(x.get('content_type') for x in data).most_common())
