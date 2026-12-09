"""진행 중인 야간 실험 JSON을 읽어 한국어 Markdown을 원자적으로 갱신한다.

표준 라이브러리만 사용하며 torch/GPU를 불러오지 않는다. 미완료 결과도
기록된 범위만 보여 주고, 완료 marker 없이 전체 완료라고 보고하지 않는다.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime
import json
import math
import os
from pathlib import Path
import tempfile
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
SINGLE = ("clean", "rotate_z90", "rotate_x90", "anisotropic_xz", "uniform_scale_0.5", "uniform_scale_2")
SCENE = ("clean", "object_scale", "object_rotate_z", "rotate_z90", "anisotropic_xz", "uniform_scale_2", "combined")
LABELS = {"clean": "기본", "rotate_z90": "z축 90°", "rotate_x90": "x축 90°",
          "anisotropic_xz": "축별 크기 변경", "object_scale": "물체별 상대 크기", "object_rotate_z": "물체별 z축 회전",
          "uniform_scale_0.5": "전체 0.5배", "uniform_scale_2": "전체 2배", "combined": "복합 변형"}
STAGES = {"cache_scene": "장면 feature 저장", "cache_teacher": "단독 teacher 예측 저장", "data": "데이터 확인",
          "epoch": "학습 epoch 및 validation 기록", "test_prep": "선택 후 test 준비", "tested": "선택 모델 test 평가",
          "complete": "선택한 평가 실행 종료", "time_limit": "시간 한도에서 종료", "cache_laso": "LASO feature 저장",
          "prepare": "실험 준비", "geometry_inference_validation": "PCA·여러 방향 추론 validation 진단"}


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def history_rows(path):
    try:
        lines = Path(path).read_text().splitlines()
    except FileNotFoundError:
        return []
    rows = {}
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue  # 쓰는 중인 마지막 줄은 다음 갱신 때 읽는다.
        rows[row["epoch"]] = row
    return [rows[key] for key in sorted(rows)]


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def number(value, digits=2, signed=False):
    if not finite(value):
        return "미기록"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def kst(value):
    if not value:
        return "미기록"
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d %H:%M:%S KST")
    except (ValueError, TypeError):
        return str(value)


def numpy_shape(path):
    """큰 feature 배열을 읽지 않고 NPY header의 shape만 확인한다."""
    try:
        with Path(path).open("rb") as stream:
            if stream.read(6) != b"\x93NUMPY":
                return None
            major, minor = stream.read(2)
            size = int.from_bytes(stream.read(2 if major == 1 else 4), "little")
            header = ast.literal_eval(stream.read(size).decode("utf-8" if major >= 3 else "latin1"))
            return header["shape"]
    except (FileNotFoundError, ValueError, SyntaxError, KeyError):
        return None


def table(headers, rows):
    def escape(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    result = ["| " + " | ".join(map(escape, headers)) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    result.extend("| " + " | ".join(map(escape, row)) + " |" for row in rows)
    return "\n".join(result)


def metric_tables(named_metrics):
    """LASO의 % 단위와 scene의 0~1 단위를 구분해 aIoU(%)로 통일한다."""
    sections = []
    for domain, conditions, title in (("single", SINGLE, "단일 물체 aIoU (%)"), ("scene", SCENE, "장면 aIoU (%)")):
        present = [condition for condition in conditions if any(condition in metrics.get(domain, {}) for _, metrics in named_metrics)]
        if not present:
            continue
        rows = []
        for label, metrics in named_metrics:
            values = metrics.get(domain, {})
            key, factor = ("aIoU", 1) if domain == "single" else ("scene_aiou", 100)
            clean = values.get("clean", {}).get(key)
            clean = clean * factor if finite(clean) else None
            cells = []
            for condition in present:
                value = values.get(condition, {}).get(key)
                value = value * factor if finite(value) else None
                cell = number(value)
                if condition != "clean" and finite(value) and finite(clean):
                    cell += f" ({number(value-clean, signed=True)})"
                cells.append(cell)
            rows.append([label, *cells])
        sections += [f"### {title}", "괄호는 **해당 모델의 기본 조건 대비 변화(%p)**다. 다른 모델과의 차이가 아니다.",
                     table(["모델", *[LABELS[k] for k in present]], rows)]
        if domain == "scene":
            count_groups = {}
            for label, metrics in named_metrics:
                counts = tuple((condition, metrics.get(domain, {}).get(condition, {}).get("scene_aiou_n_valid"),
                                metrics.get(domain, {}).get(condition, {}).get("n_samples")) for condition in present)
                count_groups.setdefault(counts, []).append(label)
            for counts, labels in count_groups.items():
                prefix = "모든 표시 모델" if len(count_groups) == 1 else ", ".join(labels)
                text = ", ".join(f"{LABELS[condition]} {valid}/{total}" for condition, valid, total in counts if valid is not None and total is not None)
                if text:
                    sections.append(f"{prefix}의 aIoU 유효 장면 수: {text}. 분모는 전체 장면 수다.")
    return "\n\n".join(sections)


def inference_section(payload):
    if not payload:
        return "## PCA·여러 방향 추론 진단\n\n아직 별도 validation 추론 진단 결과가 없다."
    state = "요청한 변형 계산 완료" if payload.get("complete") else "일부 변형만 완료된 중간 기록"
    lines = ["## PCA·여러 방향 추론 진단",
             f"상태: **{state}**. 공식 LASO val {payload.get('n_pairs', '미기록')} pair / "
             f"{payload.get('n_shapes', '미기록')} shape. 완료 variant "
             f"{len(payload.get('completed_variants', []))}/{len(payload.get('requested_variants', []))}개.",
             "고정 checkpoint의 별도 validation 진단이다. 독립 test 성능이나 새로운 최종 winner 선정 결과로 해석하지 않는다."]
    winner = payload.get("winner_snapshot")
    if winner:
        lines.append(f"진단 시작 시의 validation 후보: {winner.get('method')} / seed {winner.get('seed')} / "
                     f"epoch {winner.get('epoch')}. 이후 갱신된 순위의 후보와 같지 않을 수 있다.")
    strategies = {"ordinary": "기존 추론", "whole_cloud_pca": "전체 PCA", "yaw_tta4": "yaw 4방향 평균"}
    rows = []
    for model, strategy_values in payload.get("models", {}).items():
        for strategy, label in strategies.items():
            conditions = strategy_values.get(strategy, {})
            if not conditions:
                continue
            cells = []
            for condition in SINGLE[:4]:
                metrics = conditions.get(condition, {})
                cell = number(metrics.get("aIoU"))
                delta = metrics.get("delta_vs_same_model_ordinary_pp", {}).get("aIoU")
                if finite(delta):
                    cell += f" ({number(delta, signed=True)})"
                cells.append(cell)
            rows.append([model, label, *cells])
    if rows:
        lines += ["aIoU는 %다. 이 표의 괄호는 **같은 모델·같은 변형 조건의 기존 추론 대비 변화(%p)**다.",
                  table(["모델", "추론 전략", *[LABELS[k] for k in SINGLE[:4]]], rows)]
    else:
        lines.append("아직 완전한 예측 배열로 계산한 지표가 없다.")
    pca = payload.get("pca", {})
    lines += [f"PCA 축 퇴화 shape: {pca.get('degenerate_axis_shapes', '미기록')}개, "
              f"rank가 부족한 shape: {pca.get('rank_deficient_shapes', '미기록')}개. 대칭·반복 고유값에서 좌표축 선택이 불안정할 수 있다.",
              "PCA는 전체 입력 좌표만 사용하고 정답 instance로 물체를 나누지 않는다. yaw 평균은 0/90/180/270°의 점별 확률을 평균한다. "
              "기본 입력과 z축 90° 입력은 같은 네 입력 집합을 평균하므로 두 점수가 같아질 수 있으며, 이를 임의의 3D 회전에 대한 equivariance 증명으로 해석하지 않는다. 추가 추론 비용도 필요하다."]
    return "\n\n".join(lines)


def render_report(run, output):
    protocol = read_json(run / "protocol.json", {})
    status = read_json(run / "status.json", {})
    completed = read_json(run / "completed.json")
    baseline = read_json(run / "baseline_val.json")
    ranking = read_json(run / "validation_ranking.json", [])
    tests = read_json(run / "test_results.json", [])
    locked = read_json(run / "locked_test_selection.json")
    worker_exit = read_json(run / "worker_exit.json")
    inference = read_json(run / "val_inference_robustness.json")
    now = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d %H:%M:%S KST")

    def link(path, label):
        return f"[{label}]({os.path.relpath(path, output.parent)})"

    lines = ["# 야간 구조·학습·형상 변형 실험 현황", f"자동 갱신: {now}"]
    if completed is None:
        lines += ["**아직 전체 실행 종료 기록이 없다. 아래 표는 저장된 중간 결과이며 최종 결론이 아니다.**"]
    else:
        marker = completed.get("status")
        state = "시간 한도로 종료되어 평가가 일부 남았다" if marker == "time_limit" else "실행 종료 기록이 생성되었다"
        expected = completed.get("n_expected_tests")
        test_count = str(completed.get("n_tested", "미기록")) + (f"/{expected}" if expected is not None else "")
        lines += [f"**{state}.** Validation 기록 {completed.get('n_validation_runs', '미기록')}개, "
                  f"test 평가 {test_count}개가 보고되었다. 계획한 모든 후보와 epoch가 완료되었다는 뜻은 아니다."]
    if worker_exit is not None:
        code = worker_exit.get("exit_code")
        if code == 124:
            lines.append("**Worker가 시간 제한으로 종료되었다(exit code 124).** 저장된 결과만 유효하며, 미완료 항목을 성공으로 처리하지 않는다.")
        elif code not in (0, None):
            lines.append(f"**Worker 비정상 종료 기록이 있다(exit code {code}).** 오류 기록과 마지막 완료 checkpoint를 확인해야 한다.")
        elif code == 0:
            lines.append("Worker의 정상 프로세스 종료(exit code 0)가 기록되었다. 실제 완료한 평가 수는 별도 완료 기록을 따른다.")
    stage = status.get("stage", "기록 없음")
    lines += [f"마지막 상태: **{STAGES.get(stage, stage)}**. 상태 기록 시각: {kst(status.get('at', status.get('time_utc')))}.",
              f"실험 기한: {kst(protocol.get('deadline'))}."]
    fields = [f"{label}: {status[key]}" for key, label in (("method", "방법"), ("seed", "seed"),
              ("epoch", "epoch"), ("epochs", "목표 epoch"), ("split", "조건"),
              ("scenes_done", "저장한 장면"), ("scenes_total", "장면 수")) if key in status]
    if fields:
        lines.append(" · ".join(fields))
    lines += ["완료 marker가 없다는 사실만으로 프로세스가 현재 정상 실행 중이라고 보장하지 않는다. 이 문서는 마지막으로 저장된 상태를 보여 준다.",
              "## 데이터와 평가 범위"]
    train_pairs = protocol.get("train_pairs")
    count_rows = [["LASO 학습 query–object 쌍", f"{train_pairs:,}" if isinstance(train_pairs, int) else "미기록", "protocol.json"]]
    for split in ("train", "val", "test"):
        count = protocol.get("scene_counts", {}).get(split)
        count_rows.append([f"합성 장면 {split}", f"{count:,}" if isinstance(count, int) else "미기록", "계획한 장면 수; 생성 완료 수와 구분"])
        directory = run / "features" / f"{split}_clean"
        shape = numpy_shape(directory / "features.npy") if (directory / "complete.json").exists() else None
        if shape:
            count_rows.append([f"LASO {split} 고유 shape 수", f"{shape[0]:,}", "완료된 feature cache의 첫 차원"])
        manifest = read_json(run / "manifests" / f"{split}_clean_scenes.json")
        if isinstance(manifest, list):
            objects = {str(sid) for row in manifest for sid in row.get("object_ids", [])}
            families = {row.get("family_id") for row in manifest if row.get("family_id") is not None}
            count_rows.append([f"실제 {split} 합성 장면 source", f"{len(objects):,}개 물체 / {len(families):,} family / {len(manifest):,} 장면", "완료된 clean manifest"])
    excluded = protocol.get("test_excluded_previous_scene_source_ids", [])
    count_rows.append(["이전 장면 평가에서 사용하여 제외한 source ID", f"{len(set(excluded)):,}", "protocol에 기록된 고유 ID 수"])
    lines += [table(["항목", "수", "근거"], count_rows),
              "합성 장면은 category를 명시한 LASO query와 알려진 mask를 사용하는 제한된 과제다. 제안서의 일반 행동 문장·Affogato benchmark를 그대로 재현한 결과가 아니다.",
              "**공식 LASO test는 이전 실험에서도 평가에 사용했다.** 이전 장면 source를 제외해 만든 새 합성 test와 공식 LASO test의 재사용 여부를 구분한다. 새 장면도 baseline의 사전학습에 노출되지 않았다는 보장은 없다.",
              "## 실제 학습 노출과 후보 상태"]
    progress = []
    provisional = []
    known = set()
    for directory in sorted((run / "methods").glob("*")) if (run / "methods").exists() else []:
        if not directory.is_dir():
            continue
        config = read_json(directory / "config.json", {})
        history = history_rows(directory / "history.jsonl")
        best = read_json(directory / "best.json")
        name = config.get("name", directory.name)
        known.add(name)
        epoch = max((row["epoch"] for row in history), default=0)
        seen = sum(row.get("train_pairs_seen", 0) for row in history)
        checked = [row.get("train_pairs_seen") for row in history]
        coverage = "미확인" if not checked else ("모든 기록 epoch에서 일치" if all(v == train_pairs for v in checked) else "일부 불일치: 원본 로그 확인")
        state = "설정 epoch 완료" if (directory / "done.json").exists() else "완료 marker 없음"
        progress.append([name, config.get("seed", "미기록"), f"{epoch}/{config.get('epochs', '미기록')}",
                         f"{seen:,}", coverage, state])
        if best:
            provisional.append(best)
    if progress:
        lines += [table(["후보", "seed", "기록된 마지막 epoch/목표", "완료 epoch의 pair 누적 노출", "epoch별 전체 train 확인", "상태"], progress)]
    else:
        lines += ["아직 완료 epoch의 학습 기록이 없다. Feature 생성과 baseline 평가 준비 단계일 수 있다."]
    pending = [row["name"] for row in protocol.get("screen", []) if row["name"] not in known]
    if pending:
        lines.append("아직 방법별 실행 디렉터리가 없는 초기 후보: " + ", ".join(f"`{name}`" for name in pending) + ".")
    lines += ["누적 노출은 history에 기록된 완료 epoch의 `train_pairs_seen` 합이다. 같은 데이터를 여러 epoch 읽은 횟수이며 고유 데이터 수가 아니다. 진행 중인 미완료 epoch와 별도 scene batch의 정확한 누적 노출은 이 값에 포함하지 않는다.",
              "## Validation 비교와 선택"]
    lines += [f"선택 점수: {protocol.get('validation_primary', '아직 protocol에 없음')}. "
              f"보존 조건: {protocol.get('retention', '아직 protocol에 없음')}.",
              "가중합 점수는 후보 선택을 위한 운영 기준이다. 장면 성능과 단일 물체 성능의 변화도 별도로 확인한다."]
    rows = ranking or sorted(provisional, key=lambda r: (r.get("eligible", False), r.get("objective", -float("inf"))), reverse=True)
    if not ranking and provisional:
        lines.append("아직 누적 순위 파일이 없어 각 실행의 best validation 기록을 임시로 표시한다. 이 순서는 최종 test 선택이 아니다.")
    if rows:
        lines.append(table(["후보", "seed", "선택 epoch", "보존 조건", "선택 점수", "장면 평균 변화 %p", "변형 단일 평균 변화 %p"],
                           [[r["method"], r["seed"], r["epoch"], "충족" if r.get("eligible") else "미충족",
                             number(r.get("objective"), signed=True), number(r.get("scene_aiou_gain_pp"), signed=True),
                             number(r.get("robust_single_aiou_gain_pp"), signed=True)] for r in rows]))
    else:
        lines.append("아직 학습 후보의 validation 결과가 없다.")
    named = ([('원래 baseline', baseline)] if baseline else []) + [
        (f"{r['method']} / seed {r['seed']} / e{r['epoch']}", r["validation"]) for r in rows if "validation" in r]
    if named:
        lines.append(metric_tables(named))
    else:
        lines.append("Baseline validation도 아직 저장되지 않았다. 빈 결과를 0점으로 채우지 않는다.")
    lines += [inference_section(inference), "## Test 결과"]
    if locked is not None:
        lines.append(f"Test 평가 전 비교 대상을 고정한 기록이 있다: {link(run/'locked_test_selection.json', '선택 기록')}. "
                     f"기록 {len(locked)}개이며 baseline·이전 실험의 참고 모델을 포함할 수 있다.")
    else:
        lines.append("아직 test 후보 고정 기록이 없다. Validation 결과와 test 결과를 섞어 최종 성능을 판단하지 않는다.")
    if tests:
        lines.append(f"현재 저장된 test 평가: baseline을 포함할 수 있는 {len(tests)}개 모델. "
                     + ("종료 marker가 없으므로 test 평가도 부분 결과다." if completed is None else "실제로 평가된 모델만 아래 표에 표시한다."))
        lines.append(metric_tables([(row["method"], row["metrics"]) for row in tests]))
        if any("previous_replay_distill" in row.get("method", "") for row in tests):
            lines.append("`previous_replay_distill`은 이전 clean 실험에서 validation으로 선택한 참고 checkpoint다. "
                         "이번 야간 학습에서 새로 훈련하거나 이번 test 점수로 고른 후보가 아니다.")
    else:
        lines.append("아직 test 결과가 없다. Validation 개선을 test 개선으로 표현하지 않는다.")
    lines += ["## 변형 실험을 읽을 때의 주의점",
              "- `rotate_z90`과 `rotate_x90`은 같은 원본 점과 mask를 유지한 축 회전이다. 변형 후에도 대응되는 점의 기능 해석을 유지하도록 구성한 예측 안정성 실험이며, 중력이나 실제 행동 가능성을 다시 라벨링한 실험은 아니다.",
              "- 축별 크기 변경은 x/y/z에 1.5/1.0/0.75를 적용한다. 물체별 상대 크기 변경은 물체마다 0.75~1.25배로 바꾸므로 장면 전체의 동일 배율과 다르다.",
              "- 전체를 똑같이 0.5배·2배로 바꾸는 변환은 bbox 중심·최장변 정규화에서 대체로 상쇄된다. 이 조건에서 점수가 유지되는 것만으로 scale 강건성을 학습했다고 주장하지 않는다. 극단적인 수치 범위와 정규화 최소값은 별도 예외다.",
              "- 회전·크기 증강으로 점수가 좋아지는 것은 관찰된 변형에 대한 강건성이다. 모든 회전에 대한 수학적 equivariance를 증명하지 않는다. 거리 기반 위치 branch를 추가해도 나머지 PartField와 decoder까지 자동으로 equivariant해지는 것은 아니다.",
              "- 단일 입력 aIoU는 원래 % 단위이고 장면 aIoU는 원래 0~1 단위다. 이 문서에서는 장면 값에 100을 곱했다. 정의되지 않은 값과 아직 없는 값은 0으로 대체하지 않았다.",
              "- 여러 seed가 서로 다른 학습 길이·학습률로 수행되면 같은 설정의 seed 반복으로 합쳐 평균내지 않는다. 장면 수를 늘려도 같은 source 물체나 family의 반복은 독립 표본 증가와 다르다.",
              "## 구조 후보의 참고 근거",
              "다음 논문은 설계 방향을 참고한 1차 자료다. 이번 작은 adapter와 pooling 후보를 해당 논문의 재구현이나 같은 성능을 보장하는 방법으로 표현하지 않는다.",
              "- [Mask3D](https://arxiv.org/abs/2210.03105)는 instance query가 여러 scale의 point feature를 반복 조회하는 decoder를 사용한다. 이번 fine/coarse voxel token 비교의 참고 방향이다.",
              "- [Point Transformer V3](https://arxiv.org/abs/2312.10035)는 직렬화된 점 순서로 이웃을 구성해 효율과 넓은 문맥을 추구한다. 공간 이웃과 문맥 범위를 다루는 근거이며, 이번 grid pooling이 PTv3 구현이라는 뜻은 아니다.",
              "- [PointNet++](https://arxiv.org/abs/1706.02413)는 거리 기반 지역 구조와 여러 scale의 특징을 계층적으로 다룬다. 국소 feature 보완을 시험할 배경이다.",
              "- [PointNeXt](https://arxiv.org/abs/2206.04670)는 구조 외에도 증강·최적화·모델 크기가 성능에 크게 기여함을 분석한다. 같은 학습 조건의 구조 비교와 별도 증강 대조군을 두는 이유다.",
              "- [Vector Neurons](https://arxiv.org/abs/2104.12229)는 SO(3) 작용과 맞는 벡터 표현·연산으로 equivariance를 구성한다. 단순 회전 증강과 구조적으로 보장한 equivariance를 구분할 때 참고한다.",
              "## 기록과 재현"]
    for filename, label in (("protocol.json", "계획과 평가 기준"), ("status.json", "마지막 상태"),
                            ("baseline_val.json", "Baseline validation"), ("validation_ranking.json", "Validation 순위"),
                            ("val_inference_robustness.json", "PCA·여러 방향 validation 진단"),
                            ("worker_exit.json", "Worker 종료 기록"),
                            ("test_results.json", "Test 원시 결과")):
        if (run / filename).exists():
            lines.append(f"- {link(run/filename, label)}")
    errors = [(path.name, read_json(path, {})) for path in sorted(run.glob("error_*.json"))]
    if errors:
        lines += ["### 별도로 기록된 오류", table(["기록", "종류", "메시지"],
                  [[name, error.get("type", "미기록"), error.get("message", "미기록")] for name, error in errors])]
    lines.append("이 문서는 저장된 JSON과 완료 epoch 기록을 읽어 갱신한다. GPU 상태를 변경하거나 새 평가를 실행하지 않는다.")
    return "\n\n".join(lines) + "\n"


def write_report(run, output):
    run, output = Path(run), Path(output)
    if not (run / "protocol.json").is_file():
        raise FileNotFoundError(f"보고할 protocol.json이 없습니다: {run}")
    content = render_report(run, output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # 고유 임시 파일 후 replace하여 읽는 쪽이 절반만 쓴 Markdown을 보지 않게 한다.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent,
                                     prefix=f".{output.name}.", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(content)
    try:
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/architecture_overnight")
    parser.add_argument("--out", default="doc/overnight_architecture_results.md")
    args = parser.parse_args()
    run = Path(args.run) if Path(args.run).is_absolute() else ROOT / args.run
    output = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    print(f"현황 문서 갱신: {write_report(run, output)}")


if __name__ == "__main__":
    main()
