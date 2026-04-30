#!/usr/bin/env python3
"""使用 Open3D 可视化 PLY 点云或三角网格。"""

import argparse
import sys
from typing import Optional

import numpy as np
import open3d as o3d

# 与 sam3d_objects/.../renderers/sh_utils.py 中 3DGS 颜色一致：RGB = sh * C0 + 0.5
_C0 = 0.28209479177387814


def _sh_dc_to_rgb(f_dc: np.ndarray) -> np.ndarray:
    """将球谐 DC 系数 (N,3) 转为 [0,1] RGB。"""
    rgb = f_dc * _C0 + 0.5
    return np.clip(rgb, 0.0, 1.0)


def _try_load_3dgs_point_cloud(path: str) -> Optional[o3d.geometry.PointCloud]:
    """
    读取 3D Gaussian Splatting 导出的 PLY（含 f_dc_*，无 rgb 列）。
    Open3D 无法识别该格式，需手动解码颜色。
    """
    try:
        from plyfile import PlyData
    except ImportError:
        return None

    try:
        plydata = PlyData.read(path)
    except Exception:
        return None

    try:
        vertex = plydata["vertex"]
    except (KeyError, ValueError):
        return None

    names = vertex.data.dtype.names
    if not names or "f_dc_0" not in names:
        return None

    v = vertex.data
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
    f_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1).astype(
        np.float64
    )
    rgb = _sh_dc_to_rgb(f_dc)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.colors = o3d.utility.Vector3dVector(rgb)
    return pcd


def load_and_show(path: str) -> None:
    # 优先：3DGS / 带 f_dc 的 PLY（无标准 rgb 时 Open3D 会显示为灰）
    gs_pcd = _try_load_3dgs_point_cloud(path)
    if gs_pcd is not None:
        o3d.visualization.draw_geometries(
            [gs_pcd], window_name=f"3DGS point cloud: {path}"
        )
        return

    mesh = o3d.io.read_triangle_mesh(path)
    if mesh.has_triangles() and len(mesh.triangles) > 0:
        mesh.compute_vertex_normals()
        o3d.visualization.draw_geometries([mesh], window_name=f"mesh: {path}")
        return

    pcd = o3d.io.read_point_cloud(path)
    if pcd.is_empty():
        print(f"无法从该文件读取有效点云或网格: {path}", file=sys.stderr)
        sys.exit(1)
    o3d.visualization.draw_geometries([pcd], window_name=f"point cloud: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="可视化 PLY 点云或三角网格（Open3D）")
    parser.add_argument(
        "ply",
        type=str,
        help="PLY 文件路径",
    )
    args = parser.parse_args()
    load_and_show(args.ply)


if __name__ == "__main__":
    main()
