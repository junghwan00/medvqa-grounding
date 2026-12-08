# results

문항별 결과 CSV(모델 응답과 채점 결과)를 두는 폴더입니다. 세라프의 작업 폴더에서 다음 파일을 복사합니다.

- `vqa_v5b_*_results.csv`, `vqa_v5b_llavamed_ft_*_results.csv`: VQA-RAD 결과 (파인튜닝 전, 일반, 방법 1·2, 합친 학습, SLAKE 단독)
- `slake_*_results.csv`: SLAKE 결과 (파인튜닝 전 두 모델, 합친 학습 계열)
- `slake_train_qonly.csv`: 방법 2에 쓴 질문만 응답
- 영역 실험과 중요도 지도 결과 CSV, `region_report_*.txt`, `region_examples.png`
- `open_audit_claude_grading.csv`: 주관식 채점 일치 검증 (200개)

영상, 모델 가중치, 체크포인트, `judge_cache.csv`는 올리지 않습니다.
