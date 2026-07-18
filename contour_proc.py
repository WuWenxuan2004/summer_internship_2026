# -*- coding: utf-8 -*-
"""
contour_proc.py — 轮廓处理模块
包含：Union-Find 碎片合并、四维度焊盘初筛、NMS 去重。
依赖：config.py
"""

import cv2
import numpy as np

from config import (
    AREA_MIN, AREA_MAX, ASPECT_RATIO_MAX,
    SOLIDITY_MIN, CIRCULARITY_MIN,
    FRAGMENT_MERGE_DIST, NMS_IOU_THRESHOLD,
    SAVE_INTERMEDIATE,
)
from preprocess import log, save_debug


# =====================================================================
#                    碎片轮廓聚类合并（Union-Find）
# =====================================================================

def merge_fragments(contours, merge_dist):
    """
    Union-Find 碎片合并：
      计算所有轮廓中心点，中心距 < merge_dist 的碎片视为同一焊盘，
      用凸包合并为一整块轮廓，彻底解决单焊盘被拆成多个碎片的问题。
    """
    n = len(contours)
    if n == 0:
        return []

    # 计算每个轮廓的中心
    centers = []
    for cnt in contours:
        M = cv2.moments(cnt)
        if M['m00'] > 0:
            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])
        else:
            cx, cy = 0, 0
        centers.append((cx, cy))

    # Union-Find
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    # 两两比较中心距，距离小于阈值的合并
    for i in range(n):
        for j in range(i + 1, n):
            dx = centers[i][0] - centers[j][0]
            dy = centers[i][1] - centers[j][1]
            if dx * dx + dy * dy < merge_dist * merge_dist:
                union(i, j)

    # 按组别收集，用凸包合并
    groups = {}
    for i in range(n):
        root = find(i)
        groups.setdefault(root, []).append(contours[i])

    merged = []
    for group in groups.values():
        all_pts = np.vstack(group)
        hull = cv2.convexHull(all_pts)
        merged.append(hull)

    return merged


# =====================================================================
#                 焊盘初筛（四维度独立函数）
# =====================================================================

def filter_real_pads(contours):
    """
    批量计算所有轮廓的四维度指标：
      - 面积
      - 长宽比
      - 密实度 (solidity = area / convex_hull_area)
      - 圆形度 (circularity = 4πA / P²)
    仅保留符合全部阈值的真实焊盘，干扰轮廓直接丢弃。
    返回 (valid_contours, valid_metrics)
    """
    valid = []
    metrics_list = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < AREA_MIN or area > AREA_MAX:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        aspect = max(w, h) / (min(w, h) + 1e-5)
        if aspect > ASPECT_RATIO_MAX:
            continue

        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = area / (hull_area + 1e-5)
        if solidity < SOLIDITY_MIN:
            continue

        perimeter = cv2.arcLength(cnt, True)
        circularity = 4.0 * np.pi * area / (perimeter * perimeter + 1e-5)
        if circularity < CIRCULARITY_MIN:
            continue

        valid.append(cnt)
        metrics_list.append({
            'area': area,
            'aspect': aspect,
            'solidity': solidity,
            'circularity': circularity,
            'bbox': (x, y, w, h),
        })

    return valid, metrics_list


# =====================================================================
#                    NMS 去重（bbox IoU 抑制）
# =====================================================================

def bbox_iou(b1, b2):
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[0] + b1[2], b2[0] + b2[2])
    y2 = min(b1[1] + b1[3], b2[1] + b2[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    union = b1[2] * b1[3] + b2[2] * b2[3] - inter
    return inter / (union + 1e-5)


def nms_deduplicate(contours, metrics, iou_thresh=0.3):
    """按面积从大到小，IoU 超过阈值的只保留最大的"""
    if not contours:
        return [], []

    order = sorted(range(len(contours)), key=lambda i: metrics[i]['area'], reverse=True)
    keep, suppressed = [], set()

    for i in order:
        if i in suppressed:
            continue
        keep.append(i)
        for j in order:
            if j <= i or j in suppressed:
                continue
            if bbox_iou(metrics[i]['bbox'], metrics[j]['bbox']) > iou_thresh:
                suppressed.add(j)

    return [contours[i] for i in keep], [metrics[i] for i in keep]


# =====================================================================
#                 轮廓提取与处理流水线（供 main.py 调用）
# =====================================================================

def extract_and_filter(binary, img):
    """
    完整轮廓处理流水线：
      提取轮廓 → 碎片合并 → 四维度初筛 → NMS 去重
    返回 (valid_pads, pad_metrics, debug_images_dict)
    """
    # ---- Step 1: 提取所有外层轮廓 ----
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    log(f"原始轮廓数: {len(contours)}")

    # 调试：画出所有轮廓
    if SAVE_INTERMEDIATE:
        dbg = img.copy()
        cv2.drawContours(dbg, contours, -1, (0, 255, 0), 1)
        save_debug(dbg, '06_all_contours')

    # ---- Step 2: 碎片聚类合并 ----
    merged_contours = merge_fragments(contours, FRAGMENT_MERGE_DIST)
    log(f"碎片合并后轮廓数: {len(merged_contours)}")

    # ---- Step 3: 四维度初筛（面积 / 长宽比 / 密实度 / 圆形度） ----
    valid_pads, pad_metrics = filter_real_pads(merged_contours)
    log(f"初筛后焊盘数: {len(valid_pads)}")

    if not valid_pads:
        return [], [], None

    # 调试：画出初筛通过的焊盘
    if SAVE_INTERMEDIATE:
        dbg = img.copy()
        for cnt in valid_pads:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(dbg, (x, y), (x + w, y + h), (255, 255, 0), 2)
        save_debug(dbg, '07_filtered_pads')

    # ---- Step 4: NMS 去重 ----
    valid_pads, pad_metrics = nms_deduplicate(valid_pads, pad_metrics, NMS_IOU_THRESHOLD)
    log(f"NMS 去重后焊盘数: {len(valid_pads)}")

    return valid_pads, pad_metrics, True
