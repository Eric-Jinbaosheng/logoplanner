#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path


def summarize_csv(path: Path, min_distance: float | None) -> dict:
    rows = []
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                {
                    "success": float(row["success"]),
                    "spl": float(row["spl"]),
                    "distance": float(row["distance"]),
                }
            )

    if min_distance is None:
        kept = rows
    else:
        kept = [row for row in rows if row["distance"] > min_distance]

    success_sum = sum(row["success"] for row in kept)
    spl_sum = sum(row["spl"] for row in kept)

    return {
        "metric_csv": str(path),
        "episodes_total": len(rows),
        "episodes_kept": len(kept),
        "distance_threshold_m": min_distance,
        "successes": success_sum,
        "success_rate": (success_sum / len(kept)) if kept else None,
        "spl": (spl_sum / len(kept)) if kept else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize pointgoal metric.csv files.")
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        help="Repeated NAME=/abs/path/to/metric.csv entries.",
    )
    parser.add_argument(
        "--min-distance",
        type=float,
        default=None,
        help="Optional distance threshold. If omitted, summarize all episodes.",
    )
    parser.add_argument("--output", type=str, default="", help="Optional JSON output path.")
    args = parser.parse_args()

    results = {}
    for item in args.input:
        if "=" not in item:
            raise ValueError(f"Invalid --input value: {item}")
        name, csv_path = item.split("=", 1)
        csv_file = Path(csv_path).resolve()
        if not csv_file.is_file():
            raise FileNotFoundError(f"metric csv not found: {csv_file}")
        results[name] = summarize_csv(csv_file, args.min_distance)

    payload = {
        "distance_threshold_m": args.min_distance,
        "runs": results,
    }

    if args.output:
        output_path = Path(args.output).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2))

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
