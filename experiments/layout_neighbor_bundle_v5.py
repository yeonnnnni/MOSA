"""기존 일렬 이웃과 신규 bent 이웃을 복사 없이 읽는 독립 bundle reader."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.scene_dataset_v3 import SceneDatasetV3, digest, write_json
from experiments.cache_local_neighbors_v3 import LocalNeighborCache as StoredNeighborCache


class CombinedNeighborCache:
    def __init__(self, directory, dataset, allow_subset=False, mode=None, view=None):
        self.directory = Path(directory)
        path = self.directory / "neighbor_bundle.json"
        bundle = json.loads(path.read_text())
        if bundle["schema"] != "layout_neighbor_bundle_v5":
            raise ValueError("이웃 bundle schema 불일치")
        if not allow_subset and bundle["manifest_sha256"] != digest(dataset.manifest_path):
            raise ValueError("이웃 bundle manifest 불일치")
        requested = set(dataset.samples_by_geometry)
        self.parts, self.routing, identities = [], {}, []
        for component in bundle["components"]:
            directory = Path(component["directory"])
            if digest(directory / "complete.json") != component["complete_sha256"]:
                raise ValueError("이웃 component 완료 기록 변경")
            index = json.loads((directory / "index.json").read_text())
            covered = requested & set(index)
            if not covered:
                continue
            if covered & set(self.routing):
                raise ValueError("이웃 bundle geometry 중복")
            subset = copy.copy(dataset)
            subset.samples_by_geometry = {gid: dataset.samples_by_geometry[gid] for gid in covered}
            subset.samples = [s for s in dataset.samples if s["geometry_id"] in covered]
            cache = StoredNeighborCache(directory, subset, True, mode, view)
            for gid in covered:
                self.routing[gid] = len(self.parts)
            self.parts.append(cache)
            identities.append(cache.identity)
        if set(self.routing) != requested:
            raise ValueError("이웃 bundle에 필요한 geometry가 누락됨")
        if any(part["mode"] != identities[0]["mode"] or part["seed"] != identities[0]["seed"]
               or part["view"] != identities[0]["view"] for part in identities):
            raise ValueError("이웃 component 생성 규칙이 다름")
        self.identity = {**identities[0], "schema": "layout_neighbor_bundle_v5",
                         "manifest_sha256": digest(dataset.manifest_path),
                         "bundle_sha256": digest(path), "components": identities}
        self.mode, self.view = identities[0]["mode"], identities[0]["view"]

    def for_geometry(self, geometry_id):
        return self.parts[self.routing[geometry_id]].for_geometry(geometry_id)

    def for_shape(self, shape_id):
        raise ValueError("혼합 배치 bundle은 전체 장면 이웃 전용임")


def LocalNeighborCache(directory, dataset=None, allow_subset=False, mode=None, view=None):
    if (Path(directory) / "neighbor_bundle.json").exists():
        if dataset is None:
            raise ValueError("bundle 검사에는 dataset이 필요함")
        return CombinedNeighborCache(directory, dataset, allow_subset, mode, view)
    return StoredNeighborCache(directory, dataset, allow_subset, mode, view)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--components", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "neighbor_bundle.json"
    if path.exists():
        raise FileExistsError("기존 이웃 bundle을 덮어쓰지 않음")
    value = {"schema": "layout_neighbor_bundle_v5", "manifest": str(args.manifest.resolve()),
             "manifest_sha256": digest(args.manifest),
             "components": [{"directory": str(p.resolve()), "complete_sha256": digest(p / "complete.json")}
                            for p in args.components]}
    write_json(path, value)
    cache = LocalNeighborCache(args.out, SceneDatasetV3(args.manifest))
    write_json(args.out / "complete.json", {"finished": True, "geometry_count": len(cache.routing),
                                            "identity": cache.identity})


if __name__ == "__main__":
    main()
