# -*- coding: utf-8 -*-
"""
preprocess.py — 图像预处理模块
包含：读图、自适应缩放、CLAHE 光照均衡、HSV 金属掩码、细长轮廓屏蔽、形态学后处理。
依赖：config.py
"""

import cv2
import numpy as np
import sys
import os

from config import (
    MAX_LONG_EDGE, CLAHE_CLIP_LIMIT, CLAHE_GRID_SIZE,
    HSV_S_MAX, HSV_V_MIN, HSV_V_MAX,
    LINE_ASPECT_RATIO, LINE_MIN_AREA,
    MORPH_CLOSE_KERNEL, MORPH_CLOSE_ITER,
    MORPH_OPEN_KERNEL, MORPH_OPEN_ITER,
    OUTPUT_DIR, SAVE_INTERMEDIATE,
)


# =====================================================================
#                           工具函数
# =====================================================================

def log(msg):
    print(f"[INFO] {msg}")


def read_image(path):
    """读取图像，路径无效则退出"""
    img = cv2.imread(path)
    if img is None:
        print(f"读图失败，检查路径：{path}")
        sys.exit(1)
    return img


def save_debug(img, name):
    """保存中间调试图到 output/debug/ 目录"""
    if not SAVE_INTERMEDIATE:
        return
    debug_dir = os.path.join(OUTPUT_DIR, 'debug')
    os.makedirs(debug_dir, exist_ok=True)
    cv2.imwrite(os.path.join(debug_dir, f'{name}.jpg'), img)


# =====================================================================
#                        预处理函数
# =====================================================================

def preprocess(img):
    """
    预处理流水线：
      1. 自适应缩放（超大图像等比缩小）
      2. CLAHE 光照均衡（抑制板面反光不均）
      3. HSV 金属色掩码（提取银白色焊盘）
      4. 细长轮廓掩码（屏蔽走线 / 丝印文字）
      5. 形态学闭运算合并碎片 + 开运算去噪
    返回：(缩放后原图, CLAHE灰度图, 处理后二值图, 金属色掩码原图)
    """
    h, w = img.shape[:2]

    # ---- 自适应缩放 ----
    scale = 1.0
    long_edge = max(h, w)
    if long_edge > MAX_LONG_EDGE:
        scale = MAX_LONG_EDGE / long_edge
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        log(f"图像缩放: {w}x{h} → {img.shape[1]}x{img.shape[0]}  (scale={scale:.3f})")

    # ---- CLAHE 光照均衡 ----
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_GRID_SIZE)
    gray_eq = clahe.apply(gray)
    save_debug(gray_eq, '01_clahe')

    # ---- HSV 金属色掩码 ----
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    metal_mask = cv2.inRange(hsv, (0, 0, HSV_V_MIN), (180, HSV_S_MAX, HSV_V_MAX))
    save_debug(metal_mask, '02_metal_mask')

    # ---- 细长轮廓掩码（屏蔽走线 / 丝印） ----
    # 在金属色掩码上找轮廓，标记并清除长宽比 > LINE_ASPECT_RATIO 的细长区域
    line_mask = np.zeros_like(metal_mask)
    thin_contours, _ = cv2.findContours(
        metal_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    for cnt in thin_contours:
        area = cv2.contourArea(cnt)
        if area < LINE_MIN_AREA:
            continue
        x, y, cw, ch = cv2.boundingRect(cnt)
        aspect = max(cw, ch) / (min(cw, ch) + 1e-5)
        if aspect > LINE_ASPECT_RATIO:
            # 在掩码上把这条走线涂黑
            cv2.drawContours(line_mask, [cnt], -1, 255, thickness=cv2.FILLED)

    # 从金属掩码中减去细长区域
    metal_clean = cv2.bitwise_and(metal_mask, cv2.bitwise_not(line_mask))
    save_debug(metal_clean, '03_metal_no_lines')
    save_debug(line_mask, '03_line_mask')

    # ---- 形态学后处理 ----
    # 闭运算：合并同一焊盘碎片、填充内部缝隙
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, MORPH_CLOSE_KERNEL)
    closed = cv2.morphologyEx(metal_clean, cv2.MORPH_CLOSE, close_k, iterations=MORPH_CLOSE_ITER)
    save_debug(closed, '04_closed')

    # 开运算：去除细小噪声碎片
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, MORPH_OPEN_KERNEL)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_k, iterations=MORPH_OPEN_ITER)
    save_debug(opened, '05_opened')

    return img, gray_eq, opened, metal_mask
