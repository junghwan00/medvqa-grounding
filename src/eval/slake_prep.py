# SLAKE 영어 평가셋 준비: Hugging Face에서 받아 질문/정답/사진 경로 CSV로 변환
# 사용법: python slake_prep.py   (결과: $OUTDIR/slake/slake_test_en.csv)
import os, json, zipfile, glob
import pandas as pd
USER = os.environ.get('USER', 'user'); OUTDIR = os.environ.get('OUTDIR', f"/data/{USER}")
SL = f"{OUTDIR}/slake"; os.makedirs(SL, exist_ok=True)
from huggingface_hub import hf_hub_download
for fn in ('test.json', 'imgs.zip'):
    if not os.path.exists(f"{SL}/{fn}"):
        print('받는 중:', fn, flush=True)
        hf_hub_download('BoKelvin/SLAKE', fn, repo_type='dataset', local_dir=SL)
if not glob.glob(f"{SL}/imgs/*"):
    print('압축 해제 중...', flush=True); zipfile.ZipFile(f"{SL}/imgs.zip").extractall(SL)
data = json.load(open(f"{SL}/test.json", encoding='utf-8'))
print('전체 항목', len(data), '| 키:', list(data[0].keys()))
rows = []
for d in data:
    if d.get('q_lang') != 'en': continue
    rows.append({'split': 'test', 'q_id': d.get('qid'), 'question': d['question'], 'gt_answer': str(d['answer']).strip(),
                 'answer_type': d.get('answer_type'), 'img_name': d['img_name']})
df = pd.DataFrame(rows).reset_index(drop=True); df['idx'] = df.index
base = next((p for p in (f"{SL}/imgs", f"{SL}/imgs/imgs") if os.path.isdir(p)), f"{SL}/imgs")
df['img_path'] = df['img_name'].map(lambda n: f"{base}/{n}")
miss = (~df['img_path'].map(os.path.exists)).sum()
g = df['gt_answer'].str.lower()
print(f"영어 평가 문제 {len(df)}개 | 닫힌 {int((df.answer_type=='CLOSED').sum())} 주관식 {int((df.answer_type=='OPEN').sum())} | 정답이 yes/no인 문제 {int(g.isin(['yes','no']).sum())}(yes {int((g=='yes').sum())}) | 사진 없음 {miss}")
df.to_csv(f"{SL}/slake_test_en.csv", index=False, encoding='utf-8')
print('저장:', f"{SL}/slake_test_en.csv")
