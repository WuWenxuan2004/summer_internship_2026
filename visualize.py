# -*- coding: utf-8 -*-
"""
visualize.py — 可视化与结果保存模块
包含：PIL 中文文本绘制、缺陷标记绘图、统计信息叠加、结果图保存、GUI 窗口显示。
依赖：config.py
"""

import cv2
import numpy as np
import os
from datetime import datetime
from PIL import ImageFont, ImageDraw, Image

from config import OUTPUT_DIR, FONT_PATH, FONT_SIZE_LABEL, FONT_SIZE_STATS


# =====================================================================
#                    PIL 中文文本绘制工具函数
# =====================================================================

def put_chinese_text(img, text, position, font_path, font_size, color_bgr):
    """
    使用 PIL 在图像上绘制中文文本，解决 OpenCV putText 不支持中文的问题。

    算法流程：
      1. 将 OpenCV BGR 图像转换为 PIL RGB 图像
      2. 加载指定 TTF/TTC 中文字体
      3. 使用 PIL ImageDraw 绘制文本
      4. 转换回 OpenCV BGR 格式返回

    参数：img - BGR 图像数组；text - 待绘制文本字符串；
          position - (x, y) 文本左上角坐标；
          font_path - 中文字体文件路径；font_size - 字号；
          color_bgr - BGR 颜色元组
    返回：绘制文本后的 BGR 图像
    """
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    font = ImageFont.truetype(font_path, font_size)
    color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])
    draw.text(position, text, font=font, fill=color_rgb)
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


# =====================================================================
#                    缺陷标记绘图 + 统计信息叠加
# =====================================================================

def draw_results(img, pad_metrics, void_results, bridge_results,
                 missing_regions, void_indices, bridge_pad_indices):
    """
    在图像上绘制所有检测结果标记和统计信息。

    标记配色规则：
      - 空洞缺陷：红色框 + 中文标签"空洞(百分比)"
      - 连锡缺陷：紫色框 + 中文标签"连锡"
      - 缺失焊盘：橙色框 + 中文标签"缺失"
      - 正常焊盘：绿色细框
      - 左上角中文统计信息

    参数：img - 缩放后原图；pad_metrics - 焊盘指标列表；
          void_results - 空洞检测结果；bridge_results - 连锡检测结果；
          missing_regions - 缺失区域列表；void_indices - 空洞焊盘索引集合；
          bridge_pad_indices - 连锡焊盘索引集合
    返回：(result_img, void_count, bridge_count, missing_count)
    """
    result_img = img.copy()
    total_pads = len(pad_metrics)

    # 缺陷焊盘索引集合（一个焊盘最多归入一个缺陷类别）
    defective_pad_indices = set()

    # ---- 空洞：红色框 + 中文标签 ----
    void_count = 0
    for idx, ratio in void_results:
        x, y, w, h = pad_metrics[idx]['bbox']
        cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 0, 255), 2)
        label = f'空洞({ratio:.0%})'
        result_img = put_chinese_text(
            result_img, label, (x, max(0, y - FONT_SIZE_LABEL - 4)),
            FONT_PATH, FONT_SIZE_LABEL, (0, 0, 255))
        void_indices.add(idx)
        defective_pad_indices.add(idx)
        void_count += 1

    # ---- 连锡：紫色框 + 中文标签（排除已归类为空洞的焊盘） ----
    for pi, pj, box in bridge_results:
        if pi in defective_pad_indices and pj in defective_pad_indices:
            continue
        bx, by, bw, bh = box
        cv2.rectangle(result_img, (bx, by), (bx + bw, by + bh), (255, 0, 255), 2)
        result_img = put_chinese_text(
            result_img, '连锡', (bx, max(0, by - FONT_SIZE_LABEL - 4)),
            FONT_PATH, FONT_SIZE_LABEL, (255, 0, 255))
        if pi not in defective_pad_indices:
            bridge_pad_indices.add(pi)
            defective_pad_indices.add(pi)
        if pj not in defective_pad_indices:
            bridge_pad_indices.add(pj)
            defective_pad_indices.add(pj)
    bridge_count = len(bridge_pad_indices)

    # ---- 缺失：橙色框 + 中文标签 ----
    missing_count = 0
    for rx, ry, rw, rh in missing_regions:
        cv2.rectangle(result_img, (rx, ry), (rx + rw, ry + rh), (0, 165, 255), 2)
        result_img = put_chinese_text(
            result_img, '缺失', (rx, max(0, ry - FONT_SIZE_LABEL - 4)),
            FONT_PATH, FONT_SIZE_LABEL, (0, 165, 255))
        missing_count += 1

    # ---- 正常焊盘：绿色细框 ----
    for i, m in enumerate(pad_metrics):
        if i not in void_indices and i not in bridge_pad_indices:
            x, y, w, h = m['bbox']
            cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 200, 0), 1)

    # ---- 计数逻辑隔离校验 ----
    defect_total = void_count + bridge_count + missing_count
    pad_defects = len(defective_pad_indices)
    assert pad_defects <= total_pads, \
        f"缺陷焊盘数({pad_defects})不应超过焊盘总数({total_pads})"

    # ---- 左上角中文统计信息（PIL 绘制） ----
    stats_lines = [
        f'焊盘: {total_pads}  缺陷: {defect_total}',
        f'空洞: {void_count}  连锡: {bridge_count}  缺失: {missing_count}',
    ]
    for i, text in enumerate(stats_lines):
        ty = 10 + i * (FONT_SIZE_STATS + 8)
        # 黑色描边 + 白色填充，增强可读性
        result_img = put_chinese_text(
            result_img, text, (12, ty), FONT_PATH, FONT_SIZE_STATS, (0, 0, 0))
        result_img = put_chinese_text(
            result_img, text, (10, ty - 1), FONT_PATH, FONT_SIZE_STATS, (255, 255, 255))

    return result_img, void_count, bridge_count, missing_count


# =====================================================================
#                         保存结果
# =====================================================================

def save_results(result_img, bin_img, metal_mask, img_path):
    """
    保存检测结果图、二值图和金属掩膜到 output/ 目录。
    文件命名包含原始文件名和时间戳，便于追溯管理。
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    base = os.path.splitext(os.path.basename(img_path))[0]
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')

    out_path = os.path.join(OUTPUT_DIR, f'{base}_result_{ts}.jpg')
    cv2.imwrite(out_path, result_img)
    print(f"检测结果已保存：{out_path}")

    bin_path = os.path.join(OUTPUT_DIR, f'{base}_binary_{ts}.jpg')
    cv2.imwrite(bin_path, bin_img)
    print(f"二值图已保存：{bin_path}")

    metal_path = os.path.join(OUTPUT_DIR, f'{base}_metal_{ts}.jpg')
    cv2.imwrite(metal_path, metal_mask)
    print(f"金属掩膜已保存：{metal_path}")


# =====================================================================
#                         GUI 窗口显示
# =====================================================================

def display_images(img_scaled, bin_img, metal_mask, out_img):
    """
    在 GUI 窗口中展示原图、二值图、金属掩膜和检测结果图。
    需要图形界面环境，无 GUI 时自动跳过并输出提示信息。
    """
    try:
        for win_name, disp_img in [
            ('Original', img_scaled),
            ('Binary', bin_img),
            ('Metal Mask', metal_mask),
            ('Result', out_img),
        ]:
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
            h, w = disp_img.shape[:2]
            s = 800 / max(w, h)
            cv2.resizeWindow(win_name, int(w * s), int(h * s))
            cv2.imshow(win_name, disp_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except cv2.error:
        print("(无 GUI 环境，已跳过窗口显示，结果已保存到 output/ 目录)")
