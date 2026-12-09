# 외부 코드와 사용 범위

- Espresso-3D 비공식 재구현: `https://github.com/LHC0312/espresso-3d-reimplementation`, 기준 commit `b33d608d10e1619984cfc90d7b66fb218f9b56bb`. 원래 LICENSE는 `espresso/LICENSE`에 보존했다. 비공식 재구현이며 저자의 공식 코드 또는 논문 수치와의 정확한 동등성은 검증하지 않았다.
- PartField 관련 source: `espresso/partfield/`. 포함된 `LICENSE`, `NOTICE.md`를 유지했다. 이 checkout은 native extension 대신 PyTorch 연산을 사용하는 경로를 포함한다.
- LASO / PointRefer: `https://github.com/yl3800/LASO`, 기준 commit `c412ec376310fd9d2de0d3ea06516dea50b9d4e8`. `baselines/pointrefer/upstream/`는 metric 정의 대조 등에 사용한다. upstream 저작권 및 사용 조건은 해당 source 문서를 따른다.
- PartField, Recap-CLIP, BERT의 공개 checkpoint·데이터는 별도 다운로드다. 해당 제공처의 라이선스와 이용 조건을 따른다. 이 ZIP에 가중치나 원본 데이터를 재배포하지 않는다.

각 외부 코드에는 해당 원본 라이선스가 적용된다. 이 문서는 외부 코드의 이용 조건을 변경하거나 프로젝트 전체에 별도 라이선스를 부여하지 않는다.
