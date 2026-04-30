#!/usr/bin/env python3
"""
用 SAM 2 对单张图片做点提示分割（与 README「Image prediction」示例一致）。

默认：弹出窗口显示图片。**左键** = 前景点（要分割的物体，图上用**绿点**标记）；**右键** = 背景点（告诉模型「这里不要算进物体里」，可选，用**红点**标记）。
按 **s** 保存到仓库内固定目录 ``test/output/``（RGBA 抠图 + 预览），**r** 清空所有点，**q** 退出。

非交互：传入 --point / --bg-point / --box，或加 --no-interactive（无提示时用图像中心点）。

用法::

    python test/segment_image.py --image path/to/image.jpg
    python test/segment_image.py --image path/to/image.jpg --no-interactive --point 100 200
"""

from __future__ import annotations

import argparse
import contextlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

_REPO_ROOT = Path(__file__).resolve().parents[1]
# 分割结果固定保存到仓库下 test/output（无需再选路径）
OUTPUT_DIR = _REPO_ROOT / "test" / "output"


def _load_rgb(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.array(img)


def _rgba_cutout(image_hwc: np.ndarray, mask_hw: np.ndarray) -> np.ndarray:
    """前景保留原图 RGB，背景 alpha=0（透明）。返回 HxWx4 uint8。"""
    m = np.asarray(mask_hw)
    if np.issubdtype(m.dtype, np.floating):
        fg = m > 0.5
    else:
        fg = m.astype(bool)
    alpha = np.where(fg, 255, 0).astype(np.uint8)[..., None]
    rgb = image_hwc.astype(np.uint8)
    return np.concatenate([rgb, alpha], axis=-1)


def _overlay_mask(image_hwc: np.ndarray, mask_hw: np.ndarray, color=(30, 144, 255)) -> np.ndarray:
    """半透明叠加单通道 mask 到 RGB 图（uint8）。"""
    img = image_hwc.astype(np.float32)
    m = mask_hw.astype(np.float32)
    if m.max() <= 1.0:
        m = m * 255.0
    m = np.clip(m / 255.0, 0.0, 1.0)
    color_arr = np.array(color, dtype=np.float32).reshape(1, 1, 3)
    blend = img * (1.0 - 0.5 * m[..., None]) + color_arr * (0.5 * m[..., None])
    return np.clip(blend, 0, 255).astype(np.uint8)


def _predict_mask(
    predictor: SAM2ImagePredictor,
    point_coords: np.ndarray | None,
    point_labels: np.ndarray | None,
    box_np: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """返回 masks, scores, best_idx。"""
    if point_coords is not None:
        multimask = len(point_coords) == 1 and box_np is None
    else:
        multimask = True
    masks, scores, _ = predictor.predict(
        point_coords=point_coords,
        point_labels=point_labels,
        box=box_np,
        multimask_output=multimask,
    )
    best = int(np.argmax(scores))
    return masks, scores, best


def _save_outputs(
    image_np: np.ndarray,
    mask: np.ndarray,
    output_dir: Path,
    stem: str,
) -> tuple[Path, Path]:
    """保存 RGBA 抠图（主输出）与半透明叠加预览图。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    seg_path = output_dir / f"{stem}_segmentation.png"
    overlay_path = output_dir / f"{stem}_overlay.png"
    rgba = _rgba_cutout(image_np, mask)
    Image.fromarray(rgba, mode="RGBA").save(seg_path)
    Image.fromarray(_overlay_mask(image_np, mask)).save(overlay_path)
    return seg_path, overlay_path


def _run_interactive(
    predictor: SAM2ImagePredictor,
    image_np: np.ndarray,
    device: torch.device,
    stem: str,
) -> None:
    import matplotlib.pyplot as plt

    h, w = image_np.shape[:2]
    points: list[list[float]] = []
    labels: list[int] = []
    current_mask: np.ndarray | None = None

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_title(
        "左键=前景(绿)  右键=背景(红，可选)  |  s→保存到 test/output  |  r 重置  |  q 退出",
        fontsize=10,
    )
    display = np.array(image_np)
    im = ax.imshow(display)
    ax.axis("off")

    scatter = ax.scatter(
        [],
        [],
        s=120,
        linewidths=1.5,
        edgecolors="white",
        zorder=10,
    )

    def _redraw_points() -> None:
        if not points:
            scatter.set_offsets(np.empty((0, 2)))
            scatter.set_facecolors([])
        else:
            scatter.set_offsets(np.array(points))
            scatter.set_facecolors(["tab:green" if lb == 1 else "tab:red" for lb in labels])
        fig.canvas.draw_idle()

    def _run_predict() -> None:
        nonlocal display, current_mask
        if not points:
            display = np.array(image_np)
            im.set_data(display)
            current_mask = None
            _redraw_points()
            return
        coords = np.array(points, dtype=np.float32)
        labs = np.array(labels, dtype=np.int32)
        autocast_ctx = (
            torch.autocast(device.type, dtype=torch.bfloat16)
            if device.type == "cuda"
            else contextlib.nullcontext()
        )
        with torch.inference_mode(), autocast_ctx:
            masks, scores, best = _predict_mask(predictor, coords, labs, None)
        current_mask = masks[best]
        display = _overlay_mask(image_np, current_mask)
        im.set_data(display)
        _redraw_points()
        ax.set_title(
            f"绿=要分割 红=排除  |  s→test/output  |  r 重置  |  q 退出  |  score={scores[best]:.3f}",
            fontsize=10,
        )

    def on_click(event) -> None:
        if event.inaxes != ax or event.xdata is None or event.ydata is None:
            return
        x = float(np.clip(event.xdata, 0, w - 1))
        y = float(np.clip(event.ydata, 0, h - 1))
        if event.button == 1:
            points.append([x, y])
            labels.append(1)
        elif event.button == 3:
            points.append([x, y])
            labels.append(0)
        else:
            return
        _run_predict()

    def on_key(event) -> None:
        nonlocal display, current_mask
        if event.key == "r":
            points.clear()
            labels.clear()
            display = np.array(image_np)
            im.set_data(display)
            current_mask = None
            ax.set_title(
                "左键=前景(绿)  右键=背景(红，可选)  |  s→保存到 test/output  |  r 重置  |  q 退出",
                fontsize=10,
            )
            _redraw_points()
            fig.canvas.draw_idle()
        elif event.key == "s":
            if current_mask is None:
                print("还没有分割结果：请先左键点击目标区域。")
                return
            seg, op = _save_outputs(image_np, current_mask, OUTPUT_DIR, stem)
            print(f"已保存分割图 (RGBA 原色+透明背景): {seg}")
            print(f"已保存预览叠加图: {op}")
        elif event.key == "q":
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.tight_layout()
    print(
        "窗口已打开：左键点要分割的物体（绿点）；若分多了，可右键点在误包含的区域（红点=背景提示）。"
        f"\n按 s 保存到：{OUTPUT_DIR.resolve()}"
        "\n按 q 退出。"
    )
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="SAM 2 图像分割测试脚本")
    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="输入图片路径（RGB）",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=_REPO_ROOT / "checkpoints" / "sam2.1_hiera_large.pt",
        help="模型权重路径（默认：仓库 checkpoints/sam2.1_hiera_large.pt）",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/sam2.1/sam2.1_hiera_l.yaml",
        help="Hydra 配置名（默认与 README 中 large 模型一致）",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="cuda / cpu，默认自动选择",
    )
    parser.add_argument(
        "--no-interactive",
        action="store_true",
        help="不显示窗口：使用命令行点/框；若未提供点/框则使用图像中心前景点",
    )
    parser.add_argument(
        "--point",
        nargs=2,
        type=float,
        action="append",
        metavar=("X", "Y"),
        help="前景点坐标 (x y)，可多次指定",
    )
    parser.add_argument(
        "--bg-point",
        nargs=2,
        type=float,
        action="append",
        metavar=("X", "Y"),
        help="背景点坐标 (x y)，可多次指定",
    )
    parser.add_argument(
        "--box",
        nargs=4,
        type=float,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="框提示 XYXY（像素）",
    )
    args = parser.parse_args()

    if not args.image.is_file():
        raise SystemExit(f"找不到图片: {args.image}")
    if not args.checkpoint.is_file():
        raise SystemExit(
            f"找不到 checkpoint: {args.checkpoint}\n"
            "请先按 README 在 checkpoints 目录运行 ./download_ckpts.sh 或手动下载权重。"
        )

    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)

    image_np = _load_rgb(args.image)
    h, w = image_np.shape[:2]

    use_cli = args.no_interactive or args.point or args.bg_point or args.box

    if not use_cli:
        print(f"设备: {device}")
        print(f"图片尺寸: {w}x{h}")
        print("正在加载模型并计算图像特征…")
        sam = build_sam2(
            args.config,
            str(args.checkpoint.resolve()),
            device=device_str,
        )
        predictor = SAM2ImagePredictor(sam)
        autocast_ctx = (
            torch.autocast(device.type, dtype=torch.bfloat16)
            if device.type == "cuda"
            else contextlib.nullcontext()
        )
        with torch.inference_mode(), autocast_ctx:
            predictor.set_image(image_np)
        _run_interactive(predictor, image_np, device, args.image.stem)
        return

    # —— 非交互：命令行点/框或中心点 —— #
    if args.point is None and args.bg_point is None and args.box is None:
        point_coords = np.array([[w / 2.0, h / 2.0]], dtype=np.float32)
        point_labels = np.array([1], dtype=np.int32)
    else:
        point_coords_list = []
        point_labels_list = []
        if args.point:
            for xy in args.point:
                point_coords_list.append(xy)
                point_labels_list.append(1)
        if args.bg_point:
            for xy in args.bg_point:
                point_coords_list.append(xy)
                point_labels_list.append(0)
        if point_coords_list:
            point_coords = np.array(point_coords_list, dtype=np.float32)
            point_labels = np.array(point_labels_list, dtype=np.int32)
        else:
            point_coords, point_labels = None, None

    box_np = np.array(args.box, dtype=np.float32) if args.box is not None else None

    print(f"设备: {device}")
    print(f"图片尺寸: {w}x{h}")
    if point_coords is not None:
        print(f"点提示: coords=\n{point_coords}, labels={point_labels}")
    if box_np is not None:
        print(f"框提示 (XYXY): {box_np}")

    sam = build_sam2(
        args.config,
        str(args.checkpoint.resolve()),
        device=device_str,
    )
    predictor = SAM2ImagePredictor(sam)

    autocast_ctx = (
        torch.autocast(device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )

    with torch.inference_mode(), autocast_ctx:
        predictor.set_image(image_np)
        masks, scores, best = _predict_mask(predictor, point_coords, point_labels, box_np)

    mask_best = masks[best]

    seg_path, overlay_path = _save_outputs(image_np, mask_best, OUTPUT_DIR, args.image.stem)

    print(f"已保存分割图 (RGBA 原色+透明背景): {seg_path}")
    print(f"已保存预览叠加图: {overlay_path}")
    print(f"选用第 {best} 号 mask（共 {masks.shape[0]} 个候选），scores={scores}")


if __name__ == "__main__":
    main()
