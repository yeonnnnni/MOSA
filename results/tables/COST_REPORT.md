# 시간·메모리 비용

논문 Table 3/11은 같은 GPU·입력점수·batch·precision에서 측정한 추론 비용을 보고한다. 측정 결과와 재실행 명령은 [cost/](../cost/)에 있다.

PartField 특징 추출을 포함한 전체 추론 비용과 feature cache 이후 local/decoder 비용은 별도로 측정했다. 과거 JSON의 inference_seconds·elapsed_seconds·peak_gpu_memory_gib는 각 실행의 관측 기록이다. 이 값들은 동시 GPU 부하와 cache 범위가 달라 동일 조건의 반복 latency benchmark와 직접 대응하지 않는다.

큐 대기와 cache 준비 시간은 모델 추론시간과 별도의 항목이다. 논문 비용 표는 cost 자료에 명시된 측정 조건과 수치를 사용한다.
