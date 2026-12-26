# -*- coding: utf-8 -*-
"""
visualization.py
- 把渲染出的 RGBA 图合成为 RGB 并保存 PNG
"""

import torch
import numpy as np
from PIL import Image


def save_rgb(tchw: torch.Tensor, path: str):
    """
    保留原脚本中的 save_rgb（虽然目前主流程没用到，也可以以后用）
    """
    x = tchw.detach().clamp(0, 1).cpu().permute(1, 2, 0).numpy()
    Image.fromarray((x * 255 + 0.5).astype(np.uint8)).save(path)


def save_composite_rgba(img_rgba: torch.Tensor, path: str):
    """
    输入: H x W x 4 (RGBA, 0-1 float tensor, CUDA or CPU)
    输出: 把 alpha 与 RGB 合成并保存 PNG
    逻辑和原脚本里所有保存 PNG 的代码保持一致。
    """
    a = img_rgba[..., 3:4]
    rgb = img_rgba[..., :3]
    comp = (a * rgb + (1 - a)).detach().cpu().numpy()
    Image.fromarray((comp * 255 + 0.5).astype(np.uint8)).save(path)
