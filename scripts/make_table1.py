"""
Print report Table 1 (Model Candidate Evaluation and Promotion Benchmark) as
Markdown, built from the JSON summaries DAG 1's log_pipeline_summary writes to
artifacts/reports/retrain_<run_id>.json.

By default it uses the run that compared against the Ridge baseline (v1.0.0),
i.e. the run that produced the first promotion. Use --report to pick a file,
or --list to see every recorded run.

    python scripts/make_table1.py
    python scripts/make_table1.py --list
    python scripts/make_table1.py --report artifacts/reports/retrain_manual__....json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPORTS_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "reports"
DISPLAY = {
    "RandomForestRegressor": "Model A (RandomForestRegressor)",
    "HistGradientBoostingRegressor": "Model B (HistGradientBoostingRegressor)",
}


def load_reports() -> list[dict]:
    reports = []
    for path in sorted(REPORTS_DIR.glob("retrain_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        data["_path"] = path
        reports.append(data)
    return sorted(reports, key=lambda r: r["generated_at"])


def pick_default(reports: list[dict]) -> dict:
    baseline_runs = [r for r in reports if r["champion_before"]["model_version"] == "1.0.0"]
    return baseline_runs[0] if baseline_runs else reports[-1]


def decision_for(cand: dict, report: dict) -> str:
    is_best = cand["model_name"] == report["best_challenger"]
    if is_best and report["decision"] == "promoted":
        new_version = report["outcome"]["new_version"]
        return f"**Promoted -> Champion v{new_version}** (dR2 = {report['delta_r2']:+.4f})"
    if is_best:
        return f"Not promoted: {report['reason']}"
    best = next(c for c in report["candidates"] if c["model_name"] == report["best_challenger"])
    return f"Not promoted (passes gate, but R2 below best challenger {best['r2']:.4f})" \
        if cand["r2"] >= 0.78 else "Not promoted (R2 below 0.78 floor)"


def render(report: dict) -> str:
    champ = report["champion_before"]
    rows = [
        "| Model | RMSE | MAE | R² | Promotion Decision |",
        "|---|---|---|---|---|",
        f"| Champion v{champ['model_version']} ({champ['model_family']} Baseline) | "
        f"{champ['rmse']:.4f} | {champ['mae']:.4f} | {champ['r2']:.4f} | "
        + ("Baseline Champion (archived after promotion)" if report["decision"] == "promoted"
           else "Baseline Champion (retained)") + " |",
    ]
    order = {"random_forest": 0, "hist_gb": 1}
    for cand in sorted(report["candidates"], key=lambda c: order.get(c["model_name"], 9)):
        rows.append(
            f"| {DISPLAY.get(cand['model_family'], cand['model_family'])} | "
            f"{cand['rmse']:.4f} | {cand['mae']:.4f} | {cand['r2']:.4f} | "
            f"{decision_for(cand, report)} |"
        )
    note = (
        f"\n*Source: Airflow run `{report['run_id']}` — trained on {report['train_rows']:,} rows "
        f"(baseline_train + new_batch), evaluated on eval_holdout.csv (2,064 rows). "
        f"Gate: R² ≥ 0.78 and ΔR² ≥ 0.005.*"
    )
    return "\n".join(rows) + "\n" + note


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--report", type=Path, help="Specific retrain_<run_id>.json file.")
    parser.add_argument("--list", action="store_true", help="List recorded retraining runs.")
    args = parser.parse_args()

    if args.report:
        report = json.loads(args.report.read_text(encoding="utf-8"))
    else:
        reports = load_reports()
        if not reports:
            print(f"No reports in {REPORTS_DIR}. Run DAG retrain_and_promote_pipeline first.")
            return 1
        if args.list:
            for r in reports:
                print(f"{r['generated_at']}  {r['decision']:<9} champion_before="
                      f"v{r['champion_before']['model_version']}  {r['_path'].name}")
            return 0
        report = pick_default(reports)

    print(render(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
