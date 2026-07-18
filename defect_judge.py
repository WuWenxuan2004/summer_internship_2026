# -*- coding: utf-8 -*-
"""
defect_judge.py — 缺陷判定模块
包含：空洞检测、连锡检测、缺失焊盘检测。
三类缺陷判定规则完全独立，互不干扰。
依赖：config.py
"""

import cv2
import numpy as np

from config import (
    VOID_AREA_RATIO, VOID_MIN_AREA, VOID_ADAPTIVE_BLOCK, VOID_FILL_MIN,
    VOID_EDGE_MARGIN, VOID_CIRCULARITY_MIN,
    BRIDGE_CENTER_DIST_FACTOR, BRIDGE_CONNECT_RATIO, BRIDGE_SAMPLE_RADIUS,
    MISSING_MAX_COUNT, MISSING_ROW_MIN_PADS, MISSING_GAP_FACTOR,
    MISSING_NEIGHBOR_DIST, MISSING_GRID_TOL, MISSING_CROSS_MIN,
)


# =====================================================================
#         空洞缺陷检测（bbox ROI 裁剪 + adaptive threshold 暗区轮廓）
# =====================================================================

def detect_voids(gray_eq, binary, pad_contours, pad_metrics):
    """
    空洞检测（仅在焊盘 bbox ROI 内部检测，外部背景完全忽略）：
      1. 裁剪焊盘 bbox 矩形 ROI
      2. bbox 填充率检查（排除非实心区域）
      3. 腐蚀 bbox 掩膜，去除边缘效应
      4. 对灰度图 ROI 做 adaptive threshold → 提取暗区二值图
      5. 在腐蚀掩膜内查找暗区封闭轮廓
      6. 过滤面积 < VOID_MIN_AREA 的微小噪点
      7. 累计空洞面积 / 焊盘内部面积 > VOID_AREA_RATIO → 判为空洞缺陷
    返回: [(pad_index, void_ratio), ...]
    """
    void_list = []

    for i, cnt in enumerate(pad_contours):
        x, y, w, h = pad_metrics[i]['bbox']

        # 边界检查：bbox 太小无法可靠分析
        if w < 12 or h < 12:
            continue

        # ---- 1. bbox 填充率检查（排除走线交叉、元件边框等非焊盘区域） ----
        bbox_binary = binary[y:y + h, x:x + w]
        total_px = w * h
        metal_px = cv2.countNonZero(bbox_binary)
        fill_ratio = metal_px / (total_px + 1e-5)
        if fill_ratio < VOID_FILL_MIN:
            continue

        # ---- 3. 二值图检测金属缺失区域 ----
        # 焊盘 bbox 内二值图为黑的区域 = 金属缺失 = 候选空洞
        pad_mask = np.zeros(binary.shape, dtype=np.uint8)
        cv2.rectangle(pad_mask, (x, y), (x + w - 1, y + h - 1), 255, cv2.FILLED)
        erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        inner_mask = cv2.erode(pad_mask, erode_k, iterations=2)
        inner_area = cv2.countNonZero(inner_mask)
        if inner_area < VOID_MIN_AREA * 2:
            continue

        # 二值图中内部黑色区域 = 候选空洞
        inner_binary = cv2.bitwise_and(binary, binary, mask=inner_mask)
        binary_void_mask = cv2.bitwise_and(inner_mask, cv2.bitwise_not(inner_binary))

        # ---- 4. Adaptive threshold 提取 ROI 内暗区（验证用） ----
        gray_roi = gray_eq[y:y + h, x:x + w]
        dark_binary = cv2.adaptiveThreshold(
            gray_roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, VOID_ADAPTIVE_BLOCK, 5
        )
        # 形态学闭运算：过滤孤立噪点小黑斑
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        dark_binary = cv2.morphologyEx(dark_binary, cv2.MORPH_CLOSE, close_k, iterations=1)
        inner_roi = inner_mask[y:y + h, x:x + w]
        dark_masked = cv2.bitwise_and(dark_binary, inner_roi)

        # ---- 5. 双重确认：仅保留二值图 AND 自适应阈值同时检测到的空洞 ----
        # 二值图捕获金属缺失，自适应捕获暗区，交集 = 真实空洞
        binary_void_roi = binary_void_mask[y:y + h, x:x + w]
        confirmed_void = cv2.bitwise_and(binary_void_roi, dark_masked)

        # ---- 6. 提取封闭轮廓，过滤噪点 ----
        void_contours, _ = cv2.findContours(
            confirmed_void, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        void_area = 0
        for vc in void_contours:
            a = cv2.contourArea(vc)
            if a < VOID_MIN_AREA:    # 只有满足最小面积的暗孔才算空洞
                continue

            # ---- 位置过滤：剔除贴近 ROI 边缘的暗轮廓（光影缝隙） ----
            M = cv2.moments(vc)
            if M['m00'] < 1e-5:
                continue
            cx_v = int(M['m10'] / M['m00'])
            cy_v = int(M['m01'] / M['m00'])
            if (cx_v < VOID_EDGE_MARGIN or cx_v >= w - VOID_EDGE_MARGIN or
                    cy_v < VOID_EDGE_MARGIN or cy_v >= h - VOID_EDGE_MARGIN):
                continue  # 质心距边缘 < VOID_EDGE_MARGIN，视为边缘阴影

            # ---- 形状过滤：计算圆形度，丢弃长条/窄缝，仅保留近圆形孔洞 ----
            peri = cv2.arcLength(vc, True)
            if peri < 1e-5:
                continue
            circ = 4 * np.pi * a / (peri * peri)
            if circ < VOID_CIRCULARITY_MIN:
                continue  # 低圆形度 = 细长缝隙，非封闭孔洞

            void_area += a

        # ---- 6. 计算空洞比例并判定 ----
        ratio = void_area / (inner_area + 1e-5)
        if ratio > VOID_AREA_RATIO:
            void_list.append((i, ratio))

    return void_list


# =====================================================================
#     连锡缺陷检测（中心距筛选 + 中心线二值连通性双重校验）
# =====================================================================

def detect_bridges(binary, pad_contours, pad_metrics):
    """
    连锡检测（必须同时满足距离+连通性两个条件）：
      条件 ① 距离筛选：两焊盘中心距 < 平均焊盘直径 × BRIDGE_CENTER_DIST_FACTOR
      条件 ② 连通性校验（满足任一即确认连锡）：
        2a. 两焊盘 bbox 直接重叠 → 确认连锡
        2b. 沿两中心连线采样，白色像素连续占比 > BRIDGE_CONNECT_RATIO
            → 确认有锡膏短路连通；独立相邻焊盘间隙处无连续白色像素
    仅满足距离、无连通锡膏的相邻焊盘直接过滤
    """
    if len(pad_contours) < 2:
        return []

    avg_diameter = np.mean([(m['bbox'][2] + m['bbox'][3]) / 2 for m in pad_metrics])
    max_center_dist = avg_diameter * BRIDGE_CENTER_DIST_FACTOR

    bridge_list = []  # [(pad_i, pad_j, bbox), ...]
    used = set()      # 已标记为连锡的焊盘索引

    for i in range(len(pad_contours)):
        for j in range(i + 1, len(pad_contours)):
            if i in used or j in used:
                continue

            ci = pad_metrics[i]['bbox']
            cj = pad_metrics[j]['bbox']
            cx_i = ci[0] + ci[2] // 2
            cy_i = ci[1] + ci[3] // 2
            cx_j = cj[0] + cj[2] // 2
            cy_j = cj[1] + cj[3] // 2

            dist = np.sqrt((cx_i - cx_j) ** 2 + (cy_i - cy_j) ** 2)
            if dist >= max_center_dist:
                continue

            # 两焊盘 bbox 的并集包围盒
            rx1 = min(ci[0], cj[0])
            ry1 = min(ci[1], cj[1])
            rx2 = max(ci[0] + ci[2], cj[0] + cj[2])
            ry2 = max(ci[1] + ci[3], cj[1] + cj[3])

            # ---- 条件 2a: bbox 直接重叠 → 确认连锡 ----
            overlap_x = ci[0] + ci[2] > cj[0] and cj[0] + cj[2] > ci[0]
            overlap_y = ci[1] + ci[3] > cj[1] and cj[1] + cj[3] > ci[1]
            if overlap_x and overlap_y:
                bridge_box = (rx1, ry1, rx2 - rx1, ry2 - ry1)
                bridge_list.append((i, j, bridge_box))
                used.add(i)
                used.add(j)
                continue

            # ---- 条件 2b: 间隙段二值连通性校验 ----
            # 仅检查两焊盘 bbox 之间的间隙段（排除焊盘自身像素）
            # 独立焊盘间隙处二值图为黑 → 间隙连通性低
            # 真正连锡间隙处有锡膏桥接 → 间隙连通性高
            num_steps = max(int(dist), 10)
            gap_white = 0
            gap_total = 0
            for t in range(num_steps + 1):
                frac = t / num_steps
                px = int(cx_i + frac * (cx_j - cx_i))
                py = int(cy_i + frac * (cy_j - cy_i))
                # 只统计间隙段：不在任一焊盘 bbox 内部的采样点
                in_i = (ci[0] <= px < ci[0] + ci[2] and ci[1] <= py < ci[1] + ci[3])
                in_j = (cj[0] <= px < cj[0] + cj[2] and cj[1] <= py < cj[1] + cj[3])
                if not in_i and not in_j:
                    gap_total += 1
                    # 邻域采样：检查 (2r+1)×(2r+1) 区域，区分渐变与真实短路
                    r = BRIDGE_SAMPLE_RADIUS
                    y0 = max(0, py - r)
                    y1 = min(binary.shape[0], py + r + 1)
                    x0 = max(0, px - r)
                    x1 = min(binary.shape[1], px + r + 1)
                    patch = binary[y0:y1, x0:x1]
                    if cv2.countNonZero(patch) > 0:
                        gap_white += 1

            if gap_total == 0:
                continue  # 无间隙段（bbox 完全重叠，已被 2a 处理）

            connectivity = gap_white / gap_total
            if connectivity > BRIDGE_CONNECT_RATIO:
                bridge_box = (rx1, ry1, rx2 - rx1, ry2 - ry1)
                bridge_list.append((i, j, bridge_box))
                used.add(i)
                used.add(j)

    return bridge_list


# =====================================================================
#       缺失焊盘检测（基于标准网格阵列拟合 + 邻近焊盘双向验证）
# =====================================================================

def detect_missing_pads(pad_metrics):
    """
    缺失焊盘检测（仅在标准焊盘网格阵列的预期点位检测缺失）：
      1. 按 Y 坐标聚类为行（≥ MISSING_ROW_MIN_PADS 个焊盘），行内按 X 排序
      2. 计算行内相邻间距中位数，间距 > 中位数 × MISSING_GAP_FACTOR 才怀疑缺失
      3. 间隙两侧必须有相邻焊盘在正常间距内（双向验证），排除行端自然终止
      4. 按 X 坐标聚类为列，列方向同理
      网格外空白基板、走线间隙不参与缺失判断
    """
    n = len(pad_metrics)
    if n < MISSING_ROW_MIN_PADS:
        return []

    # 提取所有焊盘中心和 bbox
    centers = []
    bboxes = []
    for m in pad_metrics:
        x, y, w, h = m['bbox']
        centers.append((x + w // 2, y + h // 2))
        bboxes.append((x, y, w, h))
    centers = np.array(centers, dtype=float)
    avg_size = np.mean([(b[2] + b[3]) / 2 for b in bboxes])

    xs = centers[:, 0]
    ys = centers[:, 1]

    # ---- 按 Y 坐标聚类为行 ----
    sorted_ys = np.sort(ys)
    y_diffs = np.diff(sorted_ys)
    if len(y_diffs) == 0:
        return []
    y_tol = np.median(y_diffs) * 0.5 if np.median(y_diffs) > 0 else avg_size * 0.5

    rows = []
    row_indices = [0]
    row_y = sorted_ys[0]
    for k, diff in enumerate(y_diffs):
        if diff > y_tol:
            rows.append((row_y, row_indices))
            row_indices = [k + 1]
            row_y = sorted_ys[k + 1]
        else:
            row_indices.append(k + 1)
    rows.append((row_y, row_indices))

    # 用实际索引替换排序后的索引
    y_order = np.argsort(ys)
    rows_real = []
    for row_y, idxs in rows:
        real_idxs = [int(y_order[k]) for k in idxs]
        rows_real.append((row_y, real_idxs))

    missing = []
    box_size = int(avg_size * 1.2)

    def _cross_dirs_have_pads(cx, cy):
        """十字邻域密度校验：检查缺失点位上下左右 4 个方向是否存在焊盘"""
        search_r = avg_size * MISSING_NEIGHBOR_DIST * 1.5
        dirs = 0
        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            for c in centers:
                if (abs(c[0] - cx - dx * search_r) < search_r * 0.5 and
                        abs(c[1] - cy - dy * search_r) < search_r * 0.5):
                    dirs += 1
                    break
        return dirs >= MISSING_CROSS_MIN

    # ---- 行内 X 方向缺失检测 ----
    for row_y, idxs in rows_real:
        if len(idxs) < MISSING_ROW_MIN_PADS:
            continue
        row_xs = [(centers[k][0], k) for k in idxs]
        row_xs.sort(key=lambda t: t[0])

        spacings = [row_xs[k + 1][0] - row_xs[k][0]
                    for k in range(len(row_xs) - 1)]
        if not spacings:
            continue
        median_sx = np.median(spacings)
        if median_sx < 5:
            continue

        for k in range(len(row_xs) - 1):
            gap = row_xs[k + 1][0] - row_xs[k][0]
            if gap > median_sx * MISSING_GAP_FACTOR:
                # 网格间距校验：间隙须接近 1 倍网格间距（即缺少 1 个焊盘）
                # 排除自然间距变化或非网格区域的虚假间隙
                gap_ratio = gap / (median_sx + 1e-5)
                if abs(gap_ratio - 2.0) > MISSING_GRID_TOL:
                    continue  # 间隙不接近 2 倍间距（缺 1 个焊盘），跳过
                # 间距异常，验证间隙两侧有正常间距的焊盘（双向确认）
                left_x = row_xs[k][0]
                right_x = row_xs[k + 1][0]
                left_ok = (k > 0 and
                           left_x - row_xs[k - 1][0] < median_sx * MISSING_NEIGHBOR_DIST)
                right_ok = (k + 2 < len(row_xs) and
                            row_xs[k + 2][0] - right_x < median_sx * MISSING_NEIGHBOR_DIST)
                if left_ok and right_ok:
                    mx = int((left_x + right_x) / 2 - box_size // 2)
                    my = int(row_y - box_size // 2)
                    # 十字邻域校验：过滤阵列外围孤立空白
                    if _cross_dirs_have_pads(mx + box_size // 2, my + box_size // 2):
                        missing.append((mx, my, box_size, box_size))

    # ---- 按 X 坐标聚类为列 ----
    sorted_xs = np.sort(xs)
    x_diffs = np.diff(sorted_xs)
    if len(x_diffs) == 0:
        return missing[:MISSING_MAX_COUNT]
    x_tol = np.median(x_diffs) * 0.5 if np.median(x_diffs) > 0 else avg_size * 0.5

    cols = []
    col_indices = [0]
    col_x = sorted_xs[0]
    for k, diff in enumerate(x_diffs):
        if diff > x_tol:
            cols.append((col_x, col_indices))
            col_indices = [k + 1]
            col_x = sorted_xs[k + 1]
        else:
            col_indices.append(k + 1)
    cols.append((col_x, col_indices))

    x_order = np.argsort(xs)
    cols_real = []
    for col_x, idxs in cols:
        real_idxs = [int(x_order[k]) for k in idxs]
        cols_real.append((col_x, real_idxs))

    # ---- 列内 Y 方向缺失检测 ----
    for col_x, idxs in cols_real:
        if len(idxs) < MISSING_ROW_MIN_PADS:
            continue
        col_ys = [(centers[k][1], k) for k in idxs]
        col_ys.sort(key=lambda t: t[0])

        spacings = [col_ys[k + 1][0] - col_ys[k][0]
                    for k in range(len(col_ys) - 1)]
        if not spacings:
            continue
        median_sy = np.median(spacings)
        if median_sy < 5:
            continue

        for k in range(len(col_ys) - 1):
            gap = col_ys[k + 1][0] - col_ys[k][0]
            if gap > median_sy * MISSING_GAP_FACTOR:
                # 网格间距校验：间隙须接近 1 倍网格间距
                gap_ratio = gap / (median_sy + 1e-5)
                if abs(gap_ratio - 2.0) > MISSING_GRID_TOL:
                    continue
                top_y = col_ys[k][0]
                bot_y = col_ys[k + 1][0]
                top_ok = (k > 0 and
                          top_y - col_ys[k - 1][0] < median_sy * MISSING_NEIGHBOR_DIST)
                bot_ok = (k + 2 < len(col_ys) and
                          col_ys[k + 2][0] - bot_y < median_sy * MISSING_NEIGHBOR_DIST)
                if top_ok and bot_ok:
                    mx = int(col_x - box_size // 2)
                    my = int((top_y + bot_y) / 2 - box_size // 2)
                    # 十字邻域校验：过滤阵列外围孤立空白
                    if _cross_dirs_have_pads(mx + box_size // 2, my + box_size // 2):
                        missing.append((mx, my, box_size, box_size))

    return missing[:MISSING_MAX_COUNT]
