"""재현 감사와 비교 실행의 validation 결과를 읽어 진행 문서를 갱신한다."""
from datetime import datetime
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "runs/baseline_reproduction_20261207"
AUDIT = ROOT / "runs/espresso_repro_audit_20261207"


def read(path, fallback=None):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return fallback


def main():
    entries = [("기존 재구현", setting, BASE / f"espresso_{setting}") for setting in ("seen", "unseen")]
    manifest = read(AUDIT / "manifest.json", {"jobs": {}})
    entries.extend((job["variant"], job["setting"], Path(job["out"])) for job in manifest["jobs"].values())
    lines = ["# Espresso 재현 설정 감사 및 검증", "", f"갱신: {datetime.now().astimezone().isoformat()}", "",
        "사용자 승인으로 19시 제한을 해제하고 PartField 미세조정의 seen/unseen 실험을 각각 50 epoch까지 진행한다. "
        "현재 GPU 배정과 진행 상태는 아래 표 및 manifest, resume_config, provenance에 기록한다. "
        "Espresso 저자 코드가 공개되지 않은 상태이므로 수치가 근접해도 동일 구현을 증명하지는 못한다.", "",
        "## 평가 원칙", "",
        "- 기존 Espresso: LASO-only seen/unseen 각 50 epoch 완료. test aIoU 18.59/16.91%.",
        "- 비교 실행은 동일 seed 42, 공식 encoder 초기화, 전체 LASO 학습셋, batch 64, 50 epoch를 유지한다.",
        "- 정상 실행은 50 epoch를 목표로 하며 validation aIoU로 checkpoint와 설정을 비교한다. 오류나 중단이 생기면 사유를 별도로 기록한다.",
        "- test는 설정 선택에 사용하지 않는다. 사용자가 요청한 중간 test와 50 epoch 완료 후 평가를 구분하며, 중간 test 결과로 이후 설정이나 checkpoint 선정 기준을 바꾸지 않는다.",
        "- 비교 실험은 공식 encoder 초기화에서 시작한다. vision_finetune seen의 병렬 전환은 같은 실행의 epoch 8 checkpoint에서 재개하고 unseen은 공식 encoder에서 새로 시작한다.",
        "- vision_finetune은 PartField 가중치를 학습하고 매번 online 추출한다. Vision 통계 모드는 eval, microbatch32를 두 번 누적해 global batch64를 유지한다. 학습 vision만 2GPU에 분산하며 validation/test는 single GPU microbatch32이다.",
        "- 새 비교 실행의 source/와 manifest.json에 실행 당시 코드, 설정, 변경 이유를 보존한다. 최초 baseline에는 소스 복사본이 없어 별도 기록 한계가 있다.", "",
        "## 진행 결과", "",
        "아래 값은 validation이며 논문의 test 성능과 직접 비교하지 않는다.", "",
        "| 설정 | split | 학습 GPU | 완료 epoch | 현재 학습 epoch | 최고 val aIoU (%) | 최고 epoch | 마지막 val aIoU (%) | 상태 |",
        "|---|---|---|---:|---:|---:|---:|---:|---|"]
    summary = []
    for variant, setting, directory in entries:
        path = directory / "val_log.jsonl"
        records = []
        for line in path.read_text().splitlines() if path.exists() else []:
            try:
                if line.strip():
                    records.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # 기록 중인 마지막 행은 다음 갱신에서 읽는다.
        status = read(directory / "status.json", {})
        failure = read(directory / "failure.json", {})
        state = "오류 확인 필요" if failure else "중단" if status.get("state") == "stopped" else "완료" if status.get("done") else "실행 중"
        job = next((job for job in manifest["jobs"].values() if Path(job["out"]) == directory), {})
        gpus = job.get("gpus", [job["gpu"]] if "gpu" in job else [])
        gpu_label = ", ".join(map(str, gpus)) if gpus else "기록 참조"
        progress = float(status.get("epoch", records[-1]["epoch"] if records else 0))
        row = dict(variant=variant, setting=setting, completed_epochs=records[-1]["epoch"] if records else 0,
                   training_epoch=progress, physical_gpus=gpus, state=state)
        if records:
            best = max(records, key=lambda r: r["overall"]["aIoU"])
            row.update(best_val=best["overall"]["aIoU"], best_epoch=best["epoch"], last_val=records[-1]["overall"]["aIoU"])
            lines.append(f"| {variant} | {setting} | {gpu_label} | {row['completed_epochs']} | {progress:.2f} | {row['best_val']:.3f} | {row['best_epoch']} | {row['last_val']:.3f} | {state} |")
        else:
            lines.append(f"| {variant} | {setting} | {gpu_label} | 0 | {progress:.2f} | — | — | — | {state} |")
        summary.append(row)
    lines.extend(["", "## PartField 미세조정의 연장 실행과 test 구분", "",
                  "GPU 번호는 물리 장치 번호이며 표에 적힌 순서의 첫 GPU가 primary이다.", "",
                  "| split | 시작·재개 방식 | 현재 학습 GPU | 50 epoch 완료 후 test |",
                  "|---|---|---|---|"])
    for job in manifest["jobs"].values():
        if job["variant"] != "vision_finetune":
            continue
        command = job.get("command", [])
        mode = "같은 실행의 epoch 8 checkpoint에서 재개" if "--resume" in command else "공식 encoder에서 새로 초기화"
        gpu_label = ", ".join(map(str, job.get("gpus", [job["gpu"]])))
        test_policy = ("validation 최고 checkpoint로 자동 평가" if "--evaluate-test" in command else
                       "자동 평가 없음; 완료 후 선택 기록을 고정하고 별도 평가")
        if "--evaluate-test" not in command and job["setting"] == "seen" and (AUDIT / "vision_finalizer.pid").exists():
            test_policy = "trainer에서는 생략; 별도 후처리가 50 epoch 완료·validation 선정 확인 후 평가"
        lines.append(f"| {job['setting']} | {mode} | {gpu_label} | {test_policy} |")
    transition = read(AUDIT / "vision_finetune_seen/parallel_transition.json", {})
    if transition.get("partial_steps_replayed"):
        lines.extend(["", f"seen은 완료한 epoch 8의 step {transition['resume_step']}에서 재개했다. "
                      f"저장 이후의 {transition['partial_steps_replayed']} step은 다시 계산했다. "
                      "로그는 보존하며 그래프는 같은 train global_step의 최신 기록을 사용한다. "
                      "checkpoint 시점으로 누적 timer가 조금 되돌아간 것을 전체 timer 초기화로 해석하지 않는다."])
    interim = read(AUDIT / "vision_interim_epoch8_test/evaluation_test_interim.json")
    if interim:
        m = interim["overall"]
        lines.extend(["", "### 첫 중간 test: 학습 8 epoch 시점", "",
                      f"seen {interim['completed_training_epochs']} epoch 완료 시점에 validation으로 선택한 "
                      f"epoch {interim['selected_epoch']} checkpoint를 고정해 test {m['n']:,}쌍을 평가했다. "
                      "이는 50 epoch 완료 결과가 아니며 이후 설정이나 checkpoint를 test로 재선택하지 않는다.", "",
                      "| Test aIoU (%) | AUC (%) | SIM (%) | MAE |", "|---:|---:|---:|---:|",
                      f"| {m['aIoU']:.4f} | {m['AUC']:.4f} | {m['SIM']:.4f} | {m['MAE']:.6f} |", "",
                      "[중간 test 선정 기록](../runs/espresso_repro_audit_20261207/vision_interim_epoch8_test/selection_before_test.json)"])
    probes = [(path, read(path)) for path in sorted(AUDIT.glob("vision_probe_*/evaluation_test_probe.json"))]
    probes = [(path, result) for path, result in probes if result]
    if probes:
        lines.extend(["", "### 추가 중간 probe 평가", "",
                      "각 실행은 validation으로 선택한 checkpoint를 고정해 전체 validation과 test를 순차 평가한다. "
                      "Validation 예측은 실패 분석용이고 test는 중간 재현 수치 확인용이다. "
                      "50 epoch 완료 후 최종 test와 구분하며, 여러 후보를 test로 선별하거나 이 수치만으로 저자 구현의 완전 재현을 단정하지 않는다.", "",
                      "| split | 선정 epoch | 평가 당시 완료 epoch | Test aIoU (%) | AUC (%) | SIM (%) | MAE | 자료 |",
                      "|---|---:|---:|---:|---:|---:|---:|---|"])
        for path, result in probes:
            m = result["overall"]
            artifacts = [(path, "test 결과"),
                         (path.parent / "selection_before_evaluation.json", "선정 기록"),
                         (path.parent / "evaluation_val_probe.json", "validation 결과"),
                         (path.parent / "evaluation_val_probe.npz", "실패 분석용 validation 예측")]
            links = " · ".join(f"[{label}](../{artifact.relative_to(ROOT).as_posix()})"
                               for artifact, label in artifacts if artifact.exists())
            lines.append(f"| {result['setting']} | {result['selected_epoch']} | {result['completed_training_epochs']} | "
                         f"{m['aIoU']:.4f} | {m['AUC']:.4f} | {m['SIM']:.4f} | {m['MAE']:.6f} | {links} |")
    selected = read(AUDIT / "analysis/frozen_selection_1900.json")
    if selected:
        lines.extend(["", "## 완료된 frozen 설정의 선택", "",
                      f"선택 설정: **{selected['selected_variant']}**. Seen/unseen 최고 validation aIoU 평균은 "
                      f"**{selected['selected_mean_val_aIoU']:.4f}%**이다. 선택 기록을 저장한 후 test를 평가하며 test로 재선택하지 않는다.", "",
                      "[고정된 선택 기록](../runs/espresso_repro_audit_20261207/analysis/frozen_selection_1900.json)", "",
                      "| 선택 실행 | Test aIoU | AUC | SIM | MAE |", "|---|---:|---:|---:|---:|"])
        for run_path in selected["selected_run_paths"]:
            directory = Path(run_path)
            result = read(directory / "evaluation_test_best.json")
            if result is None and selected['selected_variant'] == 'baseline':
                result = read(directory / "test_metrics.json")
            metrics = (result or {}).get("overall")
            if metrics:
                lines.append(f"| {directory.name} | {metrics['aIoU']:.4f} | {metrics['AUC']:.4f} | {metrics['SIM']:.4f} | {metrics['MAE']:.6f} |")
            else:
                lines.append(f"| {directory.name} | 평가 대기 | — | — | — |")
    lines.extend(["", "## 변경의 근거", "",
        "- frozen_text: text encoder를 고정해 학습 후반의 검증 성능 하락과의 관련성을 점검한다. v2 본문의 text finetuning과 다른 대조 조건이다.",
        "- sentence_query: 논문에 명시되지 않은 추가 token query를 제거한다. 문장 query, 나머지 decoder·loss·optimizer는 유지한다.",
        "- laso_loss: Espresso 서플의 BCE+Dice 서술과 참조 대상인 LASO 공식 Focal+Dice 구현이 달라 각각 검증한다.",
        "- text_lr_1e6: finetuning은 유지하고 text 학습률만 5e-6에서 1e-6으로 낮춘다.",
        "- adam: optimizer만 AdamW에서 참조 LASO의 Adam으로 바꾸어 coupled L2의 영향을 확인한다.",
        "- scaled_dot: cosine affine head를 인용 모델의 dot/sqrt(D) head로 바꾼다. learned scale/bias를 사용하지 않는다.", "",
        "- vision_finetune: 본문과 서플의 encoder 고정 서술 차이를 직접 비교한다. Vision lr1e-5는 실험 가정이며 PartField 원본의 활성 경로 전체를 학습한다.", "",
        "![Validation 학습 곡선](../runs/espresso_repro_audit_20261207/analysis/validation_curves.png)", "",
        "![Seen PartField 고정과 미세조정 비교](../runs/espresso_repro_audit_20261207/analysis/vision_progress.png)", "",
        "![Unseen PartField 고정과 미세조정 비교](../runs/espresso_repro_audit_20261207/analysis/vision_progress_unseen.png)", "",
        "[재학습·평가 명령](espresso_baseline_reproduction_commands.md) · "
        "[선택 기준과 판단 기록](espresso_reproduction_decisions_20261207.md) · "
        "[같은 validation 샘플 비교](espresso_validation_paired_20261207.md) · "
        "[공식 cache 독립 생성 검증](espresso_official_cache_audit_20261207.md)", "",
        "[Espresso 본문·서플](https://arxiv.org/html/2506.12009v2) · "
        "[LASO 공식 loss](https://github.com/yl3800/LASO/blob/main/utils/loss.py)", "",
        "## W&B", ""])
    for _, _, directory in entries:
        connection = read(directory / "wandb_connection.json", {})
        if connection.get("url"):
            lines.append(f"- [{directory.name}]({connection['url']})")
    (ROOT / "doc/espresso_reproduction_audit_20261207.md").write_text("\n".join(lines) + "\n")
    AUDIT.mkdir(exist_ok=True)
    (AUDIT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
