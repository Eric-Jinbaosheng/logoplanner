#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot Stage 2 train/val loss curves.")
    parser.add_argument("--train-jsonl", required=True, help="Path to training metrics jsonl.")
    parser.add_argument("--val-json", required=True, help="Path to validation metrics json.")
    parser.add_argument("--output", required=True, help="Output PNG path.")
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=25,
        help="Moving-average window for smoothed train curves. Set <=1 to disable.",
    )
    return parser.parse_args()


def load_train_metrics(path: Path) -> list[dict]:
    records = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    if not records:
        raise ValueError(f"No train metrics found in {path}")
    return records


def load_val_metrics(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) < window:
        return values
    kernel = np.ones(window, dtype=np.float64) / window
    smoothed = np.convolve(values, kernel, mode="valid")
    pad_left = window - 1
    prefix = np.full(pad_left, np.nan, dtype=np.float64)
    return np.concatenate([prefix, smoothed])


def series(records: list[dict], key: str) -> np.ndarray:
    return np.asarray([float(r[key]) for r in records], dtype=np.float64)


def svg_polyline(points: list[tuple[float, float]], color: str, width: float = 2.0, opacity: float = 1.0, dash: str | None = None) -> str:
    coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points if not (math.isnan(x) or math.isnan(y)))
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<polyline fill="none" stroke="{color}" stroke-width="{width}" '
        f'stroke-opacity="{opacity}" points="{coords}"{dash_attr}/>'
    )


def svg_line(x1: float, y1: float, x2: float, y2: float, color: str, width: float = 1.5, dash: str | None = None) -> str:
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
        f'stroke="{color}" stroke-width="{width}"{dash_attr}/>'
    )


def svg_text(x: float, y: float, text: str, size: int = 14, weight: str = "normal", fill: str = "#111827", anchor: str = "start") -> str:
    safe = (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    return f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{safe}</text>'


def scale_points(xs: np.ndarray, ys: np.ndarray, left: float, top: float, width: float, height: float, y_max: float) -> list[tuple[float, float]]:
    x_min = float(xs.min())
    x_max = float(xs.max()) if float(xs.max()) > x_min else x_min + 1.0
    points: list[tuple[float, float]] = []
    for x, y in zip(xs, ys):
        if math.isnan(y):
            points.append((float("nan"), float("nan")))
            continue
        px = left + width * ((float(x) - x_min) / (x_max - x_min))
        py = top + height * (1.0 - (float(y) / y_max if y_max > 0 else 0.0))
        points.append((px, py))
    return points


def plot_curves(records: list[dict], val_metrics: dict, output_path: Path, smooth_window: int) -> None:
    steps = series(records, "step")
    train_loss = series(records, "loss")
    train_ref = series(records, "loss_ref")
    train_ref_pos = series(records, "loss_ref_pos")
    train_ref_yaw = series(records, "loss_ref_yaw")

    best_idx = int(np.argmin(train_loss))
    best_step = int(steps[best_idx])
    best_loss = float(train_loss[best_idx])

    train_loss_s = moving_average(train_loss, smooth_window)
    train_ref_s = moving_average(train_ref, smooth_window)
    train_ref_pos_s = moving_average(train_ref_pos, smooth_window)
    train_ref_yaw_s = moving_average(train_ref_yaw, smooth_window)

    width = 1200
    height = 900
    margin_left = 80
    margin_right = 40
    margin_top = 70
    margin_bottom = 60
    panel_gap = 70
    panel_width = width - margin_left - margin_right
    panel_height = (height - margin_top - margin_bottom - panel_gap) / 2
    top1 = margin_top
    top2 = margin_top + panel_height + panel_gap

    total_y_max = max(float(np.nanmax(train_loss)), float(val_metrics["loss"])) * 1.05
    ref_y_max = max(
        float(np.nanmax(train_ref)),
        float(np.nanmax(train_ref_pos)),
        float(np.nanmax(train_ref_yaw)),
        float(val_metrics["loss_ref"]),
        float(val_metrics["loss_ref_pos"]),
        float(val_metrics["loss_ref_yaw"]),
    ) * 1.05

    loss_pts = scale_points(steps, train_loss, margin_left, top1, panel_width, panel_height, total_y_max)
    loss_s_pts = scale_points(steps, train_loss_s, margin_left, top1, panel_width, panel_height, total_y_max)
    ref_pts = scale_points(steps, train_ref_s, margin_left, top2, panel_width, panel_height, ref_y_max)
    ref_pos_pts = scale_points(steps, train_ref_pos_s, margin_left, top2, panel_width, panel_height, ref_y_max)
    ref_yaw_pts = scale_points(steps, train_ref_yaw_s, margin_left, top2, panel_width, panel_height, ref_y_max)

    best_x = margin_left + panel_width * ((best_step - float(steps.min())) / (float(steps.max()) - float(steps.min())))
    best_y = top1 + panel_height * (1.0 - best_loss / total_y_max)
    val_loss_y = top1 + panel_height * (1.0 - float(val_metrics["loss"]) / total_y_max)
    val_ref_y = top2 + panel_height * (1.0 - float(val_metrics["loss_ref"]) / ref_y_max)
    val_ref_pos_y = top2 + panel_height * (1.0 - float(val_metrics["loss_ref_pos"]) / ref_y_max)
    val_ref_yaw_y = top2 + panel_height * (1.0 - float(val_metrics["loss_ref_yaw"]) / ref_y_max)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        svg_text(margin_left, 32, "Stage 2 relref: train vs val", size=24, weight="bold"),
        svg_text(margin_left, 54, f"best_train_loss={best_loss:.6f} @ step={best_step} | val_loss={float(val_metrics['loss']):.6f} | val_ref={float(val_metrics['loss_ref']):.6f}", size=12, fill="#4b5563"),
    ]

    for top, y_max, title, ylabel in [
        (top1, total_y_max, "Total loss", "loss"),
        (top2, ref_y_max, "Reference losses", "ref loss"),
    ]:
        parts.extend(
            [
                svg_line(margin_left, top, margin_left, top + panel_height, "#111827", width=1.2),
                svg_line(margin_left, top + panel_height, margin_left + panel_width, top + panel_height, "#111827", width=1.2),
                svg_text(margin_left, top - 12, title, size=16, weight="bold"),
                svg_text(26, top + panel_height / 2, ylabel, size=12, fill="#374151"),
            ]
        )
        for frac in (0.25, 0.5, 0.75):
            y = top + panel_height * frac
            parts.append(svg_line(margin_left, y, margin_left + panel_width, y, "#e5e7eb", width=1.0))
            parts.append(svg_text(margin_left - 10, y + 4, f"{(1-frac)*y_max:.2f}", size=11, fill="#6b7280", anchor="end"))
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            x = margin_left + panel_width * frac
            step_label = int(float(steps.min()) + frac * (float(steps.max()) - float(steps.min())))
            parts.append(svg_line(x, top, x, top + panel_height, "#f3f4f6", width=1.0))
            parts.append(svg_text(x, top + panel_height + 18, str(step_label), size=11, fill="#6b7280", anchor="middle"))

    parts.extend(
        [
            svg_polyline(loss_pts, "#9aa4b2", width=1.2, opacity=0.4),
            svg_polyline(loss_s_pts, "#1f77b4", width=2.4),
            svg_line(margin_left, val_loss_y, margin_left + panel_width, val_loss_y, "#d62728", width=1.8, dash="8 6"),
            f'<circle cx="{best_x:.2f}" cy="{best_y:.2f}" r="4.5" fill="#1f77b4"/>',
            svg_polyline(ref_pts, "#8c564b", width=2.2),
            svg_polyline(ref_pos_pts, "#2ca02c", width=2.0),
            svg_polyline(ref_yaw_pts, "#9467bd", width=2.0),
            svg_line(margin_left, val_ref_y, margin_left + panel_width, val_ref_y, "#8c564b", width=1.6, dash="8 6"),
            svg_line(margin_left, val_ref_pos_y, margin_left + panel_width, val_ref_pos_y, "#2ca02c", width=1.6, dash="8 6"),
            svg_line(margin_left, val_ref_yaw_y, margin_left + panel_width, val_ref_yaw_y, "#9467bd", width=1.6, dash="8 6"),
        ]
    )

    legend_x = width - 300
    legend_y = 85
    legend_items = [
        ("#1f77b4", "train loss (smoothed)"),
        ("#d62728", "val loss"),
        ("#8c564b", "train loss_ref / val loss_ref"),
        ("#2ca02c", "train loss_ref_pos / val loss_ref_pos"),
        ("#9467bd", "train loss_ref_yaw / val loss_ref_yaw"),
    ]
    for idx, (color, label) in enumerate(legend_items):
        y = legend_y + idx * 22
        parts.append(svg_line(legend_x, y, legend_x + 24, y, color, width=2.2, dash="8 6" if "val" in label and "train" not in label else None))
        parts.append(svg_text(legend_x + 32, y + 4, label, size=12))

    parts.append("</svg>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(parts))


def main() -> None:
    args = parse_args()
    train_path = Path(args.train_jsonl)
    val_path = Path(args.val_json)
    output_path = Path(args.output)
    records = load_train_metrics(train_path)
    val_metrics = load_val_metrics(val_path)
    plot_curves(records, val_metrics, output_path, args.smooth_window)
    print(output_path)


if __name__ == "__main__":
    main()
