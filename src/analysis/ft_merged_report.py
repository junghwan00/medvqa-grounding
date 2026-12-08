# 학습 전 / VQA-RAD만 학습 / 합쳐서 학습 결과를 같은 규칙으로 채점해서 표로 비교 (규칙 기반 채점)
import os, glob, pandas as pd
from slake_common import ok_series
D = os.environ.get('OUTDIR', f"/data/{os.environ.get('USER','user')}")
def summarize(title, path, keep=None):
    if not os.path.exists(path): print(f"  (없음) {title}: {os.path.basename(path)}"); return
    df = pd.read_csv(path, keep_default_na=False)
    if keep is not None: df = df[keep(df)]
    g = df['gt_answer'].astype(str).str.strip().str.lower(); yn = g.isin(['yes', 'no']); parts = []
    for c in [c for c in df.columns if c.startswith('answer_') and 'replaced' not in c]:
        ok = ok_series(df, c) * 100
        parts.append(f"{c.replace('answer_','')}: 예/아니오 {ok[yn].mean():.1f}  주관식 {ok[~yn].mean():.1f}")
    print(f"  {title} (n={len(df)}; 예/아니오 {int(yn.sum())}, 주관식 {int((~yn).sum())})\n      " + " | ".join(parts))
print("[VQA-RAD 평가용(이미지 20%)]  원본 vs 전체 가림")
merged = f"{D}/vqa_v5b_llavamed_ft_merged_results.csv"
keys = set()
if os.path.exists(merged):
    m = pd.read_csv(merged); keys = set(zip(m['split'], m['idx'].astype(int)))
same = (lambda df: [(s, int(i)) in keys for s, i in zip(df['split'], df['idx'])]) if keys else None
summarize("학습 전", f"{D}/vqa_v5b_baseline_image_testsubset.csv", same)
summarize("VQA-RAD만 학습(이전 결과)", f"{D}/vqa_v5b_llavamed_ft_image_results.csv", same)
summarize("합쳐서 학습(VQA-RAD+SLAKE)", merged)
print("\n[SLAKE 영어 평가셋]  원본 vs 전체 가림")
summarize("학습 전", f"{D}/slake_llava_results.csv")
summarize("합쳐서 학습", f"{D}/slake_llavamed_ft_merged_results.csv")
print("\n(채점: 정답 핵심어 50% 이상 포함 규칙. 예/아니오는 첫 단어. 학습 전과 학습 후를 같은 문항·같은 규칙으로 비교)")
