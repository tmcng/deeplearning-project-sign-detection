"""Vẽ biểu đồ so sánh quá trình huấn luyện và kết quả đánh giá YOLOv8 (Thành viên B).

Đọc:
    - output/**/results.csv cho 3 lần train (yolov8s_640, yolov8s_1280, yolov8s_tiled_640)
    - reports/eval/*.json cho các kết quả pycocotools trên tập val

Xuất ra reports/yolo_charts/:
    - yolo_training_curves.png  : Đường cong mAP và Validation Loss qua các epoch
    - yolo_eval_comparison.png  : So sánh mAP@0.5, mAP@0.5:0.95, AP_small, AP_medium
    - yolo_per_class_ap50.png   : So sánh AP@0.5 theo từng lớp biển báo
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def find_results_csv(output_root: Path, exp_name: str) -> Path | None:
    """Tìm file results.csv đầu tiên khớp tên thí nghiệm trong output/."""
    for p in sorted(output_root.rglob("results.csv")):
        if p.parent.name == exp_name:
            return p
    return None


def load_csv_metrics(csv_path: Path) -> dict[str, list[float]]:
    """Đọc các cột số liệu từ file results.csv của Ultralytics."""
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cols: dict[str, list[float]] = {}
    for row in rows:
        for k, v in row.items():
            cols.setdefault(k.strip(), []).append(float(v.strip()))
    return cols


def plot_training_curves(output_root: Path, out_dir: Path) -> None:
    """Vẽ 4 biểu đồ đường cong huấn luyện: mAP@0.5, mAP@0.5:0.95, Val Box Loss, Val Cls Loss."""
    runs = [
        ("yolov8s_640", "YOLOv8s (imgsz=640)", "#4C78A8", "-"),
        ("yolov8s_1280", "YOLOv8s (imgsz=1280)", "#F58518", "-"),
        ("yolov8s_tiled_640", "YOLOv8s Tiled (640x640/tile)", "#54A24B", "--"),
    ]
    loaded = []
    for exp, label, color, ls in runs:
        p = find_results_csv(output_root, exp)
        if p is not None:
            loaded.append((label, color, ls, load_csv_metrics(p)))

    if not loaded:
        print("Không tìm thấy results.csv trong output/, bỏ qua biểu đồ training curves.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), dpi=300)
    panels = [
        ("metrics/mAP50(B)", "Validation mAP@0.5 (%)", 100.0, True),
        ("metrics/mAP50-95(B)", "Validation mAP@0.5:0.95 (%)", 100.0, True),
        ("val/box_loss", "Validation Box Loss", 1.0, False),
        ("val/cls_loss", "Validation Classification Loss", 1.0, False),
    ]

    for ax, (col, title, scale, higher_better) in zip(axes.flat, panels):
        for label, color, ls, data in loaded:
            epochs = data["epoch"]
            vals = [v * scale for v in data[col]]
            ax.plot(epochs, vals, label=label, color=color, linestyle=ls, linewidth=2.0)
            best_idx = int(np.argmax(vals) if higher_better else np.argmin(vals))
            ax.scatter([epochs[best_idx]], [vals[best_idx]], color=color, s=36, zorder=5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.98))
    fig.suptitle("Quá trình huấn luyện các cấu hình YOLOv8s trên tập Val", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "yolo_training_curves.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Đã lưu: {out_path}")


def plot_eval_comparison(eval_dir: Path, out_dir: Path) -> None:
    """Vẽ biểu đồ cột nhóm so sánh các chỉ số COCO (pycocotools) trên tập Val."""
    configs = [
        ("yolov8s_640", "YOLOv8s\n(640)", "#9ECAE9"),
        ("yolov8s_640_sahi", "YOLOv8s\n(640+SAHI)", "#4C78A8"),
        ("yolov8s_1280", "YOLOv8s\n(1280)", "#F58518"),
        ("yolov8s_tiled_640_sahi", "YOLOv8s\n(Tiled+SAHI)", "#54A24B"),
        ("exp03_fpn_aug", "Faster R-CNN\n(FPN+Aug)", "#B279A2"),
    ]
    items = []
    for key, label, color in configs:
        p = eval_dir / f"{key}.json"
        if p.exists():
            items.append((label, color, json.loads(p.read_text(encoding="utf-8"))))

    metrics = [
        ("mAP50", "mAP@0.5"),
        ("mAP50_95", "mAP@0.5:0.95"),
        ("AP_small", "AP_small (<32px)"),
        ("AP_medium", "AP_medium"),
    ]
    x = np.arange(len(metrics))
    width = 0.15
    fig, ax = plt.subplots(figsize=(11.5, 5.8), dpi=300)

    offsets = (np.arange(len(items)) - (len(items) - 1) / 2.0) * width
    for idx, (label, color, data) in enumerate(items):
        vals = [data[m] * 100 for m, _ in metrics]
        bars = ax.bar(x + offsets[idx], vals, width=width * 0.92, label=label.replace("\n", " "), color=color)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.9, f"{val:.1f}",
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([t for _, t in metrics], fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Điểm (%) – pycocotools", fontsize=10.5)
    ax.set_ylim(0, 96)
    ax.set_title("So sánh hiệu năng phát hiện biển báo trên tập Val (696 ảnh)", fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=8.8)

    fig.tight_layout()
    out_path = out_dir / "yolo_eval_comparison.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Đã lưu: {out_path}")


def plot_per_class_ap50(eval_dir: Path, out_dir: Path) -> None:
    """Vẽ biểu đồ cột AP@0.5 từng lớp giữa 4 cấu hình YOLOv8."""
    configs = [
        ("yolov8s_640", "YOLOv8s (640)", "#9ECAE9"),
        ("yolov8s_640_sahi", "YOLOv8s (640 + SAHI)", "#4C78A8"),
        ("yolov8s_1280", "YOLOv8s (1280)", "#F58518"),
        ("yolov8s_tiled_640_sahi", "YOLOv8s (Tiled + SAHI)", "#54A24B"),
    ]
    items = []
    for key, label, color in configs:
        p = eval_dir / f"{key}.json"
        if p.exists():
            items.append((label, color, json.loads(p.read_text(encoding="utf-8"))))

    classes = list(items[0][2]["per_class"].keys())
    x = np.arange(len(classes))
    width = 0.19
    fig, ax = plt.subplots(figsize=(12.5, 6.0), dpi=300)

    offsets = (np.arange(len(items)) - (len(items) - 1) / 2.0) * width
    for idx, (label, color, data) in enumerate(items):
        vals = [data["per_class"][c]["AP50"] * 100 for c in classes]
        bars = ax.bar(x + offsets[idx], vals, width=width * 0.92, label=label, color=color)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.1f}",
                    ha="center", va="bottom", fontsize=7.0, rotation=90 if len(classes) > 5 else 0)

    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontsize=9.5, rotation=15, ha="right")
    ax.set_ylabel("AP@0.5 (%)", fontsize=10.5)
    ax.set_ylim(0, 108)
    ax.set_title("AP@0.5 theo từng lớp biển báo giữa các phương pháp YOLOv8s (tập Val)", fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=9)

    fig.tight_layout()
    out_path = out_dir / "yolo_per_class_ap50.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Đã lưu: {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Vẽ biểu đồ báo cáo cho các thí nghiệm YOLOv8.")
    ap.add_argument("--output-root", default="output", help="Thư mục chứa results.csv đã tải từ Kaggle")
    ap.add_argument("--eval-dir", default="reports/eval", help="Thư mục chứa file JSON của evaluate.py")
    ap.add_argument("--out", default="reports/yolo_charts", help="Thư mục lưu ảnh biểu đồ")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_training_curves(Path(args.output_root), out_dir)
    plot_eval_comparison(Path(args.eval_dir), out_dir)
    plot_per_class_ap50(Path(args.eval_dir), out_dir)


if __name__ == "__main__":
    main()
