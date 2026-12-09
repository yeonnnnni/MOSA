"""최종 미세조정 checkpoint의 자동 비교 대기열과 validation 결과를 보고한다."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from summarize_local_aug_snapshot import atomic_text, collect, render, cell

DEFAULT_ROOT = ROOT / "runs/local_aug_final50_20261207_2154"
DEFAULT_REPORT = ROOT / "doc/local_aug_final50_comparison_20261207.md"


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def build(root, report):
    summary = collect(root)
    queue = read(root / "queue_status.json")
    plan = summary["protocol"]
    summary["final_queue"] = queue
    lines = ["# 최종 미세조정 모델의 4조건 자동 비교", "",
             f"갱신: {datetime.now().astimezone().isoformat()}", "",
             "Seen·unseen의 원본 미세조정이 각각 50에폭을 정상 완료하면, 전체 validation 기록에서 최고인 checkpoint를 고정한 뒤 4조건을 다시 학습하도록 예약한 실험임. 마지막 50에폭 가중치를 강제로 사용하는 것은 아님.", "",
             "각 조건은 12에폭이며 PartField·text encoder는 최종 snapshot으로 고정하고 decoder와 해당 local 모듈만 학습함. 최종 checkpoint가 중간 실험과 동일해도 4조건은 새로 학습하며, 동일성이 검증된 feature cache만 재사용함.", "",
             "## 원본 학습과 자동 실행", "",
             "| 설정 | 원본 학습 진행 | 원본 학습 상태 | 최종 snapshot |",
             "|---|---:|---|---|"]
    for setting in ("seen", "unseen"):
        path = plan.get("source_runs", {}).get(setting)
        state = read(Path(path) / "status.json") if path else {}
        selection = read(root / "snapshots" / setting / "selection.json")
        valid = state.get("done") and state.get("epoch") == 50 and state.get("stop_reason") == "maximum_epochs"
        selected_epoch = selection.get("selected_epoch")
        selected = f"epoch {selected_epoch}" if selected_epoch is not None else "선정 대기"
        epoch = state.get("epoch", 0)
        progress = f"{epoch:.2f}/50" if isinstance(epoch, (float, int)) else "확인 중"
        lines.append(f"| {setting} | {progress} | {'50에폭 완료' if valid else '완료 대기'} | {selected} |")
    lines += ["", "GPU 0·3은 현재 진행 중인 중간 비교 실행에 예약되어 있으며, GPU 1은 seen 최종 평가가 끝날 때까지 예약됨. GPU 2는 unseen 학습과 최종 평가가 끝나면 사용함. 예약이 해제된 GPU에 대기 작업을 자동 배정하고, 다른 프로세스가 쓰는 GPU는 기다림.", "",
              "학습 시작 전 checkpoint·캐시·실행 코드의 일치 여부와 초기 validation 성능을 검사함. 오류가 나면 해당 작업의 실패를 기록하며 다른 설정의 독립 작업은 계속 진행함.", "",
              f"- [자동 실행 상태 JSON]({Path(root / 'queue_status.json').as_posix()})",
              f"- [실험 설정]({Path(root / 'protocol.json').as_posix()})", ""]
    if queue:
        # 상세 schema와 무관하게 주요 상태와 설정별 대기 이유를 보존한다.
        overview = {key: queue[key] for key in ("stage", "status", "done", "updated_at", "pid", "error") if key in queue}
        lines += ["현재 실행 관리자 상태:", "", "```json", json.dumps(overview, ensure_ascii=False, indent=2), "```", ""]
        settings = queue.get("settings", {})
        if isinstance(settings, dict):
            lines += ["| 설정 | 대기열 상태 |", "|---|---|"]
            for setting, value in settings.items():
                if isinstance(value, dict):
                    info = {key: value[key] for key in ("phase", "stage", "status", "reason", "waiting_reason", "error", "prepared") if key in value}
                else:
                    info = value
                lines.append(f"| {cell(setting)} | {cell(json.dumps(info, ensure_ascii=False))} |")
            lines.append("")
        slots = queue.get("gpu_slots", {})
        if isinstance(slots, dict) and slots:
            lines += ["| GPU | 현재 작업 | 상태·대기 이유 |", "|---:|---|---|"]
            for gpu, slot in sorted(slots.items()):
                lines.append(f"| {cell(gpu)} | {cell(slot.get('active_job') or '—')} | {cell(slot.get('waiting_reason') or ('사용 가능' if slot.get('released') and slot.get('idle') else '사용 중'))} |")
            lines.append("")
        jobs = queue.get("jobs", {})
        if isinstance(jobs, dict) and jobs:
            labels = {"pending": "대기", "launching": "시작 중", "running": "실행 중", "complete": "완료", "failed": "실패"}
            lines += ["| 작업 | 상태 | GPU |", "|---|---|---:|"]
            for name, job in jobs.items():
                lines.append(f"| {cell(name)} | {cell(labels.get(job.get('state'), job.get('state', '확인 중')))} | {cell(job.get('gpu_index', '—'))} |")
            lines.append("")
    body = render(summary, report)
    body = body.replace("# 미세조정 Espresso에 local feature와 증강 적용", "## 최종 checkpoint의 비교 결과", 1)
    body = body.replace("현재 고정한 최고 validation checkpoint에서", "50에폭 완료 후 고정한 최고 validation checkpoint에서", 1)
    body = body.replace("- Test는 읽거나 방법 선택에 사용하지 않음. 50에폭 실행의 최종 checkpoint가 달라지면 최종 확인 실험은 그 가중치를 공통 출발점으로 다시 수행함.",
                        "- 새 4조건 비교에서 test는 읽거나 방법 선택에 사용하지 않음. 각 설정에서 최종 확정한 동일 checkpoint를 공통 출발점으로 사용함.")
    text = "\n".join(lines) + "\n" + body
    return summary, text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    root, report = args.root.resolve(), args.out.resolve()
    if not root.is_dir():
        parser.error("실험 root가 없음")
    summary, text = build(root, report)
    atomic_text(root / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    atomic_text(report, text)
    print(json.dumps({"report": str(report), "all_done": summary["all_done"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
