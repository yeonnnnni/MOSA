# 외부 코드와 사용 범위

- Espresso-3D 비공식 재구현: `https://github.com/LHC0312/espresso-3d-reimplementation`, 기준 commit `b33d608d10e1619984cfc90d7b66fb218f9b56bb`. 원래 LICENSE는 `espresso/LICENSE`에 보존했다. 저자의 공식 코드나 논문 수치의 완벽 재현으로 표현하지 않는다.
- PartField 관련 source: `espresso/partfield/`. 포함된 `LICENSE`, `NOTICE.md`를 유지했다. 이 checkout은 native extension 대신 PyTorch 연산을 사용하는 경로를 포함한다.
- LASO / PointRefer: `https://github.com/yl3800/LASO`, 기준 commit `c412ec376310fd9d2de0d3ea06516dea50b9d4e8`. `baselines/pointrefer/upstream/`는 metric 정의 대조 등에 사용한다. upstream 저작권 및 사용 조건은 해당 source 문서를 따른다.
- PartField, Recap-CLIP, BERT의 공개 checkpoint·데이터는 별도 다운로드다. 해당 제공처의 라이선스와 이용 조건을 따른다. 이 ZIP에 가중치나 원본 데이터를 재배포하지 않는다.

새 실험 코드는 과제 제출용으로 정리했으며, 이 문서가 외부 코드의 라이선스를 바꾸거나 사용자 프로젝트 전체에 새 라이선스를 부여하지 않는다.
