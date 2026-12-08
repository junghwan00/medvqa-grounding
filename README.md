# 이미지 마스킹 및 교체를 통한 의료 VQA 모델의 근거(Grounding) 검증

Grounding Verification of Medical VQA Models via Image Masking and Replacement

경희대학교 컴퓨터공학과 졸업프로젝트 (2026-2) · 신정환 · 지도교수 김성태

의료 영상 질의응답(VQA) 모델이 정답을 맞혔을 때, 그것이 **영상을 보고** 맞힌 것인지 **질문 문구의 편향**으로 맞힌 것인지를 같은 질문에 입력 영상만 바꾸어 측정합니다. 새 모델을 만들지 않고 공개 모델을 검사하는 블랙박스 평가 틀입니다.

- 모델: LLaVA-Med v1.5 (`chaoyinshe/llava-med-v1.5-mistral-7b-hf`), Qwen3.5-4B
- 데이터: VQA-RAD (평가 439문항), SLAKE 영어 평가셋 (1,061문항)
- 영상 조건: 원본 / 전체 가림 / 교체 / 조각 섞기(32×32) / 질문만 / 영역 가림
- 핵심 지표: 가림 하락 Δ = Acc(원본) − Acc(전체 가림). 클수록 영상을 많이 사용합니다.

최종 보고서와 발표자료는 [`docs/`](docs)에 있습니다.

## 연구 질문과 결론

| 질문 | 결과 |
|---|---|
| RQ1. 모델은 영상을 얼마나 쓰는가 | LLaVA-Med는 거의 쓰지 않고(VQA-RAD Δ 3.3%p) Qwen3.5-4B는 크게 씀(16.6%p). SLAKE 예/아니오에서 Qwen은 영상을 가리면 찍기 수준(48.5%)으로 떨어짐 |
| RQ2. 맞힌 정답은 영상 덕분인가 | 파인튜닝 전 LLaVA-Med의 예/아니오 정답 약 89%는 영상 없이도 맞힘. Qwen은 정답 영역을 가리면 58.3 → 45.4%로 떨어지고 엉뚱한 영역을 가리면 변화 없음 |
| RQ3. 영상 사용을 높이는 학습이 가능한가 | 제한적. 방법 1은 학습에서 연습한 조건(가림, 섞기)에서만 효과가 있고 질문만 습관은 그대로. 방법 2는 효과 없음. 데이터를 합치거나 3.7배로 늘려도 같음 |

**정확도가 오르는 것과 영상을 근거로 쓰는 것은 다르므로, 정확도와 가림 하락 Δ를 함께 보고해야 합니다.**

### 마지막 실험: 합친 데이터(6,724문항)에서 방법 1·2 재학습

LLaVA-Med, LoRA, 2에폭(13,448샘플), 시드 1회. Δ는 %p, 괄호는 일반 학습 대비 차이의 95% 구간(짝지은 부트스트랩).

| 평가셋 | 설정 | 원본 | 가림 | 섞기 | 질문만 | Δ | Δ 일반 대비 |
|---|---|---|---|---|---|---|---|
| VQA-RAD 예/아니오 (246) | 일반 | 71.5 | 66.7 | 63.8 | 65.4 | 4.9 | - |
| | 방법 1 | 72.4 | 55.3 | 51.2 | 63.0 | 17.1 | +12.2 (+4.9~+19.5) |
| | 방법 2 | 73.2 | 66.3 | 67.5 | 65.9 | 6.9 | +2.0 (−2.4~+6.9) |
| VQA-RAD 주관식 (193) | 일반 | 34.7 | 24.9 | 22.3 | 29.0 | 9.8 | - |
| | 방법 1 | 35.2 | 17.6 | 14.0 | 26.9 | 17.6 | +7.8 (+2.1~+14.0) |
| | 방법 2 | 34.2 | 23.3 | 22.8 | 24.4 | 10.9 | +1.0 (−4.7~+6.7) |
| SLAKE 예/아니오 (355) | 일반 | 86.5 | 58.0 | 66.2 | 49.9 | 28.5 | - |
| | 방법 1 | 85.9 | 60.6 | 56.6 | 48.5 | 25.4 | −3.1 (−10.7~+4.5) |
| | 방법 2 | 85.9 | 53.5 | 63.9 | 52.4 | 32.4 | +3.9 (−0.0~+7.9) |
| SLAKE 주관식 (706) | 일반 | 78.0 | 43.3 | 49.7 | 42.2 | 34.7 | - |
| | 방법 1 | 78.9 | 39.4 | 35.0 | 43.8 | 39.5 | +4.8 (+1.4~+8.4) |
| | 방법 2 | 77.5 | 42.2 | 51.4 | 44.6 | 35.3 | +0.6 (−2.1~+3.3) |

합친 학습과 SLAKE 단독 학습 비교 (원본 정확도 %, Δ %p)

| 평가셋 | 합친 (원본 / Δ) | SLAKE 단독 (원본 / Δ) | 원본 차이 (단독 − 합친) |
|---|---|---|---|
| VQA-RAD 예/아니오 | 71.5 / 4.9 | 62.6 / −2.8 | −8.9 (−15.9~−2.0) |
| VQA-RAD 주관식 | 34.7 / 9.8 | 21.8 / 6.2 | −13.0 (−20.2~−5.7) |
| SLAKE 예/아니오 | 86.5 / 28.5 | 85.9 / 29.0 | −0.6 (−2.8~+1.4) |
| SLAKE 주관식 | 78.0 / 34.7 | 79.9 / 35.4 | +1.8 (−0.1~+4.0) |

한계: 단일 모델, 시드 1회, 섞기·질문만 조건의 차이는 신뢰구간 없이 경향으로 해석, 질문만 조건은 영상 토큰이 없는 입력, 주관식은 규칙 기반 채점(Claude 채점 200개와 일치율 93.5%, κ 0.85, 사람 채점 아님).

## 저장소 구조

```
src/
  eval/       평가 (파인튜닝 없는 모델): VQA-RAD, SLAKE, 영역 가림, 채점
  train/      LoRA 파인튜닝: 일반, 방법 1·2, 합친 학습, SLAKE 단독
  analysis/   결과 CSV 요약 (신뢰구간, 쌍체 부트스트랩, 질문만 분석)
  tools/      보조 분석 스크립트
slurm/        세라프(Slurm) 제출 스크립트
results/      문항별 결과 CSV, 실험 보고서(reports/), 채점 검증 자료
docs/         최종 보고서 초안, 발표자료, 마지막 실험 결과정리 (PDF), 패키지 버전(environment_freeze.txt)
```

| 파일 | 역할 |
|---|---|
| `src/eval/run_pilot_v5*.py` | VQA-RAD 원본·가림·교체 평가 (LLaVA-Med / Qwen) |
| `src/eval/run_cf_extra.py` | 조각 섞기·질문만 조건 추가 평가 |
| `src/eval/slake_prep.py`, `run_slake.py`, `eval_slake.py` | SLAKE 평가셋 준비, 4개 조건 평가, 요약 |
| `src/eval/eval_final.py` | 채점 함수 (예/아니오 첫 토큰, 주관식 단어 규칙+반대말, LLM 채점 `JUDGE=1`) |
| `src/eval/grounded.py` | 정답 중 영상 기반 비율 분석 |
| `src/eval/slake_common.py` | 공용 함수: 채점 규칙(반대말 포함), 모델 불러오기, 답 생성과 로그확률 |
| `src/eval/region_prep.py` | SLAKE 문항과 영상 속 박스 연결 (박스가 연결된 275문항 중 넓이 2~60%인 163문항 선정) |
| `src/eval/region_exp.py` | 영역 가림(정답 박스 / 같은 크기 무작위 박스 / 박스만 남김)과 중요도 지도(occlusion) 실험 |
| `src/eval/region_eval.py` | 영역 실험 요약: 정확도, 포인팅·lift, 맞힌/틀린 문항 비교 |
| `src/eval/inspect_slake.py` | SLAKE 폴더 구조와 박스 정보 확인 (읽기만 함) |
| `src/eval/cd.py`, `cd_sum.py` | 디코딩 개선(contrastive decoding, α=0.5·1.0·2.0)과 결과 요약 (보고서 4.11절) |
| `src/train/ft_llavamed.py` | 일반 LoRA 파인튜닝 (VQA-RAD) |
| `src/train/ft_debias*.py` | 방법 1·2 (VQA-RAD 단독) |
| `src/train/ft_merged.py` | 두 데이터 합친 학습 (초기 버전), `analysis/ft_merged_report.py`로 요약 |
| `src/train/ft_reweight.py` | 방법 2(비중 조절) 관련 학습 스크립트 |
| `src/train/ft_merged2.py` | 합친 학습, 방법 1(`DEBIAS=1`), 방법 2(`REWEIGHT=open`), SLAKE 단독(`USE_RAD=0`) |
| `src/analysis/analyze_m2.py` | 마지막 실험 요약표와 일반 대비 차이 |
| `src/analysis/analyze_blind_slake.py` | 질문만으로 맞히는 문항 분석 |
| `src/analysis/audit_agree.py` | 채점 방식과 Claude 채점의 일치 |
| `src/tools/` | 보조 분석: `pair.py`, `pair2.py`(같은 문항 쌍체 비교), `thr.py`(채점 기준 민감도, `results/reports/thr_report_*`), `filter_cat.py`(질문 유형별 필터) |

## 환경

- 경희대학교 GPU 클러스터(세라프), Slurm, GPU 1장
- Python 3, PyTorch, Hugging Face `transformers`, `datasets`, `pandas`, `numpy`, `Pillow` (`requirements.txt`). 실험 당시의 정확한 패키지 버전은 `docs/environment_freeze.txt`
- 학습: LoRA (r=16, α=32, q/k/v/o), 학습률 1e-4, 그래디언트 누적 8, fp16, gradient checkpointing, 200샘플마다 체크포인트, 선형 학습률 감소

## 재현 방법

스크립트는 한 폴더에 모아 두고 실행하는 구조입니다(`OUTDIR` 환경변수, 기본값 `/data/$USER`). `slurm/*.sh`는 세라프 기준이므로 환경에 맞게 `PY`(파이썬 경로)와 파티션을 바꾸세요.

```bash
# 1. 데이터: VQA-RAD는 코드가 Hugging Face(flaviagiammarino/vqa-rad)에서 받고,
#    SLAKE는 slake_prep.py 가 Hugging Face(BoKelvin/SLAKE)에서 받아 CSV로 변환합니다.
python slake_prep.py

# 2. 파인튜닝 없는 모델 평가 (SLAKE)
python run_slake.py llava ; python run_slake.py qwen
python eval_slake.py

# 2-1. 영역 가림과 중요도 지도 (SLAKE 박스 163문항)
python region_prep.py
sbatch slurm/job_mask.sh ; sbatch slurm/job_attr.sh
python region_eval.py

# 3. 마지막 실험 (합친 데이터, 방법 1·2, SLAKE 단독)
python ft_merged2.py qonly                       # 방법 2 준비 (한 번만)
sbatch -J plain slurm/job_ft2.sh                 # 일반 학습
sbatch -J m1 --export=ALL,DEBIAS=1 slurm/job_ft2.sh        # 방법 1
sbatch -J m2 --export=ALL,REWEIGHT=open slurm/job_ft2.sh   # 방법 2
sbatch -J sl --export=ALL,USE_RAD=0 slurm/job_ft2.sh       # SLAKE 단독
python analyze_m2.py                             # 결과 요약
```

일반 학습(`DEBIAS=0`, `REWEIGHT` 없음, `USE_RAD=1`)은 이전의 합친 학습과 같은 설정이며, 같은 모델을 모든 조건에서 다시 평가했을 때 기존 수치가 그대로 재현되었습니다.

## 결과 파일 (`results/`)

| 파일 이름 | 내용 |
|---|---|
| `vqa_pilot_results*.csv`, `vqa_v5_results.csv`, `vqa_v5b_results*.csv`, `vqa_v5b_qwen35-4b_results*.csv` | 초기 파일럿과 VQA-RAD 파인튜닝 전 평가 (두 모델) |
| `vqa_cf_extra_results.csv` | 조각 섞기·질문만 조건 추가 평가 |
| `vqa_v5b_llavamed_ft_image_*` | VQA-RAD 단독 파인튜닝 (일반 시드 0·1·2·10~12, 방법 1 `debias`, 방법 2 `rw`·`rwopen`) |
| `vqa_cd_a*_results.csv` | 디코딩 개선 (α = 0.5, 1.0, 2.0) |
| `slake_llava_results.csv`, `slake_qwen_results.csv` | SLAKE 파인튜닝 없는 평가 |
| `slake_blind_analysis.csv`, `slake_train_qonly.csv`, `qonly_p_image.csv` | 질문만 분석, 방법 2에 쓴 질문만 응답 |
| `slake_region_*.csv`, `slake_summary.csv`, `slake_breakdown.csv` | 영역 가림, 중요도 지도, 요약 |
| `*_ft_merged*`, `*_ft_slakeonly*` | 합친 학습, 마지막 실험(`debias` = 방법 1, `rwopen` = 방법 2, `slakeonly` = SLAKE 단독, `e2` = 2에폭) |
| `reports/` | 각 실험의 요약 출력 텍스트 |
| `open_audit_claude_grading.csv` | 주관식 채점 일치 검증 (200개) |

## 데이터와 모델 출처

- VQA-RAD: Lau et al., *A dataset of clinically generated visual questions and answers about radiology images*, Scientific Data, 2018
- SLAKE: Liu et al., *SLAKE: A Semantically-Labeled Knowledge-Enhanced Dataset for Medical Visual Question Answering*, ISBI 2021
- LLaVA-Med: Li et al., NeurIPS 2023 (HF 변환본 `chaoyinshe/llava-med-v1.5-mistral-7b-hf`)
- 데이터 원본, 영상, 모델 가중치, LoRA 체크포인트는 이 저장소에 포함하지 않습니다.

## 문서 (`docs/`)

| 파일 | 내용 |
|---|---|
| `final_presentation.pdf` | 최종 발표자료 |
| `final_report_draft.pdf` | 최종 보고서 초안 |
| `last_experiment_summary.pdf` | 마지막 실험(합친 데이터에서 방법 1·2 재학습, SLAKE 단독 학습) 결과 요약 |
| `weekly_reports/` | 2026.9.29 ~ 12.8 주차별 실험 결과 보고서 (`00_목차.pdf`에 주차별 목록) |
| `environment_freeze.txt` | 실험 환경의 패키지 버전 목록 |
