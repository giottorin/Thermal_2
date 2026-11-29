"""Aggregate all run JSONs + logs into results_summary.md tables."""
import json
from pathlib import Path
ROOT=Path("/Users/arina_1/PycharmProject/thermal2")
rows=[]
for p in sorted(ROOT.glob("runs/*.json")):
    try: r=json.loads(p.read_text())
    except Exception: continue
    if "macroF1" in r:
        rows.append((p.name, r.get("mode"), r.get("model","resnet18"), r.get("aug",True),
                     r.get("seed"), r.get("n"), round(r.get("acc", r.get("test_acc", 0)),3), round(r["macroF1"],3)))
out=["# Results summary\n", "| file | mode | model | aug | seed | n | acc | macroF1 |",
     "|---|---|---|---|---|---|---|---|"]
for r in rows: out.append("| " + " | ".join(str(x) for x in r) + " |")
for log in ["curve","overnight","overnight2","overnight3"]:
    f=ROOT/f"runs/{log}.log"
    if f.exists():
        out.append(f"\n## {log}.log tail\n```\n" + "\n".join(f.read_text().strip().splitlines()[-30:]) + "\n```")
for cv in sorted(ROOT.glob("runs/cv*.json")):
    c=json.loads(cv.read_text())
    out.append(f"\n## 5-fold CV ({cv.stem}): mean={c['mean']:.3f} std={c['std']:.3f} folds={c['folds']}")
(ROOT/"report/results_summary.md").write_text("\n".join(out))
print("written report/results_summary.md,", len(rows), "runs")
