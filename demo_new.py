# Copyright (c) Meta Platforms, Inc. and affiliates.
# python demo_new.py --image path/to/rgb.png --mask path/to/mask.png -o splat.ply
import argparse
import sys

# import inference code
sys.path.append("notebook")
from inference import Inference, load_image, load_mask

# load model
tag = "hf"
config_path = f"checkpoints/{tag}/pipeline.yaml"
inference = Inference(config_path, compile=False)


def _split_rgba(path: str):
    """从 RGBA 图中取出 RGB 与二值 mask（alpha > 0）。"""
    arr = load_image(path)
    if arr.ndim != 3:
        raise ValueError(f"需要 HxWxC 图像，当前 shape={arr.shape}")
    if arr.shape[-1] == 4:
        image = arr[..., :3]
        mask = arr[..., 3] > 0
        return image, mask
    if arr.shape[-1] == 3:
        raise ValueError(
            "该文件为 RGB（无 alpha）。请使用 PNG 等 RGBA，"
            "或改用 --image / --mask 分别指定图与 mask。"
        )
    raise ValueError(f"不支持的通道数: {arr.shape[-1]}")


def main():
    parser = argparse.ArgumentParser(
        description="SAM-3D 推理：支持「一张 RGBA（mask 在 alpha）」或「RGB + 单独 mask 图」。"
    )
    parser.add_argument(
        "--rgba",
        metavar="PATH",
        help="单张 RGBA 图片路径；不透明区域 (alpha>0) 作为前景 mask",
    )
    parser.add_argument(
        "--image",
        metavar="PATH",
        help="RGB 图片路径（与 --mask 一起用）",
    )
    parser.add_argument(
        "--mask",
        metavar="PATH",
        help="mask 图片路径（与 --image 一起用）；非零为前景",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="splat.ply",
        help="输出 Gaussian splat PLY（默认: splat.ply）",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.rgba:
        if args.image or args.mask:
            parser.error("不能同时指定 --rgba 与 --image/--mask")
        image, mask = _split_rgba(args.rgba)
    elif args.image and args.mask:
        image = load_image(args.image)
        if image.shape[-1] == 4:
            image = image[..., :3]
        mask = load_mask(args.mask)
    else:
        parser.error(
            "请二选一：\n"
            "  --rgba <RGBA图>   （mask 在 alpha 通道）\n"
            "  或 --image <RGB图> --mask <mask图>"
        )

    output = inference(image, mask, seed=args.seed)
    output["gs"].save_ply(args.output)
    print(f"Your reconstruction has been saved to {args.output}")


if __name__ == "__main__":
    main()
