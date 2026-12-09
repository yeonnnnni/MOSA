"""데이터와 checkpoint의 파일 위치를 지정하는 경로 도우미.

checkpoint 및 데이터 SHA256 검사는 유지한다. 학습 설정이나 tensor 연산에는
관여하지 않으며, 원래 머신의 절대 경로 없이 코드를 실행하도록 한다.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def output_root() -> Path:
    """대용량 출력의 허용 루트. 환경 변수로 다른 디스크를 지정할 수 있다."""
    return Path(os.environ.get("AFFORDANCE_OUTPUT_ROOT", ROOT / "outputs")).expanduser().resolve()


def validate_output_path(path) -> Path:
    resolved = Path(path).expanduser().resolve()
    allowed = output_root()
    if not resolved.is_relative_to(allowed):
        raise ValueError(
            f"출력 {resolved}은 AFFORDANCE_OUTPUT_ROOT={allowed} 아래여야 함. "
            "다른 디스크를 쓰려면 실행 전에 AFFORDANCE_OUTPUT_ROOT를 지정할 것."
        )
    return resolved


def source_root(original) -> Path:
    """원본 LASO 위치를 이동해도 manifest의 source_sha256 검사는 유지한다."""
    return Path(os.environ.get("AFFORDANCE_SOURCE_ROOT", original)).expanduser().resolve()


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _inventory_paths(value, expected_sha: str):
    """목록형 record와 SHA256→파일명 매핑을 모두 허용한다."""
    if isinstance(value, dict):
        direct = value.get(expected_sha)
        if isinstance(direct, str):
            yield direct
        own_sha = value.get("sha256", value.get("checkpoint_sha256", ""))
        if str(own_sha).lower() == expected_sha:
            for key in ("filename", "release_filename", "local_filename", "path"):
                if isinstance(value.get(key), str):
                    yield value[key]
        for nested in value.values():
            if isinstance(nested, (dict, list)):
                yield from _inventory_paths(nested, expected_sha)
    elif isinstance(value, list):
        for nested in value:
            yield from _inventory_paths(nested, expected_sha)


def resolve_source_checkpoint(original, expected_sha: str) -> Path:
    """compact checkpoint가 참조하는 원본을 SHA256로 확인해 찾는다.

    검색 순서: 원래 경로, 지정한 checkpoint 디렉터리의 원래 파일명,
    provenance/checkpoints.json에 기록한 동일 SHA256 파일명.
    checkpoint 파일 내부의 출처 기록을 수정하거나 SHA 검사를 생략하지 않는다.
    """
    expected_sha = str(expected_sha).lower()
    if len(expected_sha) != 64 or any(c not in "0123456789abcdef" for c in expected_sha):
        raise ValueError("참조 checkpoint SHA256 형식이 잘못됨")
    original = Path(original).expanduser()
    directory = Path(os.environ.get("AFFORDANCE_CHECKPOINT_DIR", ROOT / "weights")).expanduser().resolve()
    inventory = Path(os.environ.get(
        "AFFORDANCE_CHECKPOINT_MANIFEST", ROOT / "provenance/checkpoints.json"
    )).expanduser()
    candidates = [original, directory / original.name]
    if inventory.is_file():
        data = json.loads(inventory.read_text(encoding="utf-8"))
        for filename in _inventory_paths(data, expected_sha):
            name = Path(filename).expanduser()
            candidates.append(name if name.is_absolute() else directory / name)
    mismatches, checked = [], set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in checked:
            continue
        checked.add(candidate)
        if not candidate.is_file():
            continue
        actual = _sha256(candidate)
        if actual == expected_sha:
            return candidate
        mismatches.append(f"{candidate}: {actual}")
    if mismatches:
        raise ValueError(
            "참조 checkpoint SHA256이 일치하는 파일이 없음. "
            f"필요 SHA256={expected_sha}; 검사 결과=" + "; ".join(mismatches)
        )
    raise FileNotFoundError(
        f"참조 checkpoint를 찾지 못함: {original.name} (SHA256={expected_sha}). "
        f"provenance/checkpoints.json의 파일을 {directory}에 내려받거나 "
        "AFFORDANCE_CHECKPOINT_DIR를 지정할 것."
    )
