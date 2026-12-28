# legacy — 2026년 캠프 당시 노트북 원본

이 디렉터리의 노트북 3개는 **2026년 캠프에서 Jetson Nano 기기로 실제 동작을 확인한 원본**입니다.
2027년 캠프용 학생 참여형 개편(`notebooks/`)의 복귀 지점으로 보존합니다.

## 쓰는 때

캠프 당일 `notebooks/` 의 노트북에 문제가 생기면 **즉시 이쪽으로 복귀**합니다.

```bash
cp legacy/rdkit_molecular_graph_tutorial.ipynb notebooks/
cp legacy/gcn_basics_tutorial.ipynb           notebooks/
cp legacy/freesolv_finetune_tutorial.ipynb    notebooks/
```

경로 구조가 같으므로 (`../data`, `../src`) 복사만 하면 그대로 실행됩니다.

## 고치지 마세요

이 파일들은 **검증된 상태의 기록**입니다. 버그를 발견하더라도 여기서는 고치지 않습니다.
저장된 출력(실행 결과)도 비우지 마세요 — 작년에 어떤 숫자가 나왔는지가 비교 기준입니다.

수정은 `notebooks/` 쪽에서만 합니다.
