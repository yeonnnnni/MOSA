"""검증 로그만으로 Espresso 설정 비교 곡선을 그린다."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "runs/espresso_repro_audit_20261207"


def main():
    manifest = json.loads((AUDIT / "manifest.json").read_text())
    jobs = [dict(variant="original", setting=s,
                 out=str(ROOT / "runs/baseline_reproduction_20261207" / f"espresso_{s}"))
            for s in ("seen", "unseen")]
    jobs.extend(manifest["jobs"].values())
    names = list(dict.fromkeys(j["variant"] for j in jobs))
    colors = dict(zip(names, plt.get_cmap("tab10").colors))
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    for job in jobs:
        path = Path(job["out"]) / "val_log.jsonl"
        if not path.exists():
            continue
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if not records:
            continue
        column = 0 if job["setting"] == "seen" else 1
        epoch = [r["epoch"] for r in records]
        for row, group in enumerate(("overall", "heldout")):
            values = [r[group]["aIoU"] for r in records]
            ax = axes[row, column]
            name = job["variant"]
            ax.plot(epoch, values, label=name, color=colors[name],
                    linewidth=2.5 if name == "original" else 1.5,
                    alpha=1 if name == "original" else .85)
            best = max(range(len(values)), key=values.__getitem__)
            ax.scatter(epoch[best], values[best], color=colors[name], s=24)
    for row, group in enumerate(("All validation pairs", "Subset excluded only in unseen training")):
        for column, setting in enumerate(("Seen training", "Unseen training")):
            ax = axes[row, column]
            ax.set_title(f"{setting}: {group}")
            ax.set_ylabel("Validation aIoU (%)")
            ax.grid(alpha=.2)
            ax.set_xlim(1, 50)
            if row == 1:
                ax.set_xlabel("Completed epoch")
            ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("Espresso reproduction audit | validation only | seed 42", fontsize=15)
    fig.tight_layout()
    out = AUDIT / "analysis"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "validation_curves.png", dpi=160)
    fig.savefig(out / "validation_curves.pdf")
    plt.close(fig)
    print(out / "validation_curves.png")


if __name__ == "__main__":
    main()
