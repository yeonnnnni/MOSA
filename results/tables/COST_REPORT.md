# 시간·메모리 비용 표 연결

논문 Table 3/11의 비용은 이 정량 폴더의 과거 job 경과시간을 읽어 추정하지 않는다. 같은 GPU·입력점수·batch·precision에서 측정한 자료는 패키지의 [cost/](../cost/)를 확인한다.

PartField 특징 추출을 포함한 전체 추론 비용과, feature cache 이후 local/decoder 비용을 구분해야 한다. 과거 JSON에 저장된 inference_seconds·elapsed_seconds·peak_gpu_memory_gib는 해당 실행의 기록이며, 동시 GPU 부하와 cache 범위가 다른 실행끼리 공정한 반복 latency benchmark로 사용하면 안 된다.

특히 원본 집계 report의 큐 대기·cache job 시간은 실제 처리 시간과 혼동하지 않는다. 이 폴더에서는 공정한 직접 benchmark로 검증하지 않은 비용 숫자를 새 표로 만들지 않았다. 비용의 최종 수치·측정 조건은 cost 자료의 설명을 따른다.
