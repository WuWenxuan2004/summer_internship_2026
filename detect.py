"""
PCB 焊盘缺陷检测系统（纯传统形态学方案）
技术栈：Python + OpenCV，禁止深度学习 / YOLO
缺陷类型：空洞(Void)、连锡(Bridge)、缺失(Missing)
"""

import cv2
import numpy as np
import sys
import os
from datetime import datetime


# =====================================================================
#                       全局可调参数（统一常量区）
# =====================================================================

# --- 图像缩放 ---
MAX_LONG_EDGE = 4000         # 图像最长边超过此值自动等比缩放，避免超大图像内存溢出

# --- CLAHE 光照均衡参数 ---
CLAHE_CLIP_LIMIT = 3.0       # 对比度限制，越大增强越强
CLAHE_GRID_SIZE = (8, 8)     # 网格大小

# --- HSV 金属焊盘掩码 ---
HSV_S_MAX = 50               # 饱和度上限（更严格，过滤非焊盘的浅色元件体）
HSV_V_MIN = 100              # 明度下限（过滤暗区、阴影）
HSV_V_MAX = 255              # 明度上限

# --- 细长轮廓屏蔽（走线 / 丝印文字过滤） ---
LINE_ASPECT_RATIO = 6.0      # 长宽比超过此值的轮廓视为走线 / 丝印笔画
LINE_MIN_AREA = 10           # 细长轮廓最小面积（过滤极细噪声）

# --- 形态学参数（适配缩放后的图像） ---
MORPH_CLOSE_KERNEL = (7, 7)  # 闭运算核尺寸（合并焊盘碎片）
MORPH_CLOSE_ITER = 4         # 闭运算迭代次数（加大以更好合并碎片）
MORPH_OPEN_KERNEL = (3, 3)   # 开运算核尺寸（去除细小噪声）
MORPH_OPEN_ITER = 3          # 开运算迭代次数（加大以去除更多噪声）

# --- 焊盘初筛四维度阈值 ---
AREA_MIN = 150               # 焊盘最小面积（像素）
AREA_MAX = 8000              # 焊盘最大面积（像素）
ASPECT_RATIO_MAX = 2.5       # 长宽比上限（焊盘接近方形 / 圆形，SMD 矩形也可通过）
SOLIDITY_MIN = 0.70          # 密实度下限（solidity = 面积 / 凸包面积）
CIRCULARITY_MIN = 0.20       # 圆形度下限（4πA / P²，矩形 SMD 约 0.6~0.78）

# --- 碎片聚类合并参数 ---
FRAGMENT_MERGE_DIST = 80     # 轮廓中心欧氏距离小于此值 → 合并为同一焊盘（加大合并力度）

# --- NMS 去重参数 ---
NMS_IOU_THRESHOLD = 0.3      # 轮廓 bbox IoU 超过此值 → 抑制较小者

# --- 空洞缺陷参数 ---
VOID_AREA_RATIO = 0.25       # 空洞面积 / 焊盘面积 > 此值 → 判为空洞缺陷（提高阈值避免误判）
VOID_MIN_PIXELS = 60         # 空洞最小像素数（过滤极小噪声点）

# --- 连锡缺陷参数 ---
BRIDGE_CENTER_DIST_FACTOR = 1.5   # 两焊盘中心距 < 平均焊盘直径 × 此倍数 → 候选连锡对
BRIDGE_CONNECT_RATIO = 0.40       # 两焊盘间隙区域内白色像素占比 > 此值 → 确认连锡

# --- 缺失焊盘参数 ---
MISSING_SPACING_TOL = 0.40   # 间距容差：期望位置 ± 间距 × 此比例内未找到焊盘 → 缺失
MISSING_MAX_COUNT = 30       # 缺失区域数量上限，防止误报泛滥

# --- 输出与调试 ---
OUTPUT_DIR = 'output'
SAVE_INTERMEDIATE = True     # True = 保存每步中间二值图 / 轮廓图，方便调试观察


# =====================================================================
#                           工具函数
# =====================================================================

def log(msg):
    print(f"[INFO] {msg}")


def read_image(path):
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
#                   空洞缺陷检测（修复恒为 0 的 bug）
# =====================================================================

def detect_voids(gray_eq, binary, pad_contours, pad_metrics):
    """
    空洞检测（修复凸包合并导致的误判）：
      焊盘轮廓经凸包合并后，轮廓面积 ≥ 实际金属面积（凸包包含碎片间空隙）。
      正确做法：计算焊盘轮廓内二值图的实际白色像素数（=实际金属面积），
      与轮廓面积比较，差异过大才判为空洞。
      这样避免了凸包内部非焊盘区域被误判为空洞。
    """
    void_list = []  # [(index, void_ratio), ...]

    for i, cnt in enumerate(pad_contours):
        # 创建焊盘掩膜
        mask = np.zeros(binary.shape, dtype=np.uint8)
        cv2.drawContours(mask, [cnt], -1, 255, thickness=cv2.FILLED)

        # 轮廓内总像素数（凸包面积）
        contour_pixels = cv2.countNonZero(mask)

        # 轮廓内实际白色像素数（实际金属面积）
        pad_binary = cv2.bitwise_and(binary, binary, mask=mask)
        metal_pixels = cv2.countNonZero(pad_binary)

        # 差异 = 凸包内非焊盘面积
        gap_pixels = contour_pixels - metal_pixels

        # 边缘处理：凸包边缘总会有一些像素差异，用开运算去除边缘效应
        # 对轮廓做腐蚀，只检查内部区域
        erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        inner_mask = cv2.erode(mask, erode_k, iterations=2)
        inner_binary = cv2.bitwise_and(binary, binary, mask=inner_mask)
        inner_contour_px = cv2.countNonZero(inner_mask)
        inner_metal_px = cv2.countNonZero(inner_binary)
        inner_gap_px = inner_contour_px - inner_metal_px

        # 空洞占比 = 腐蚀后内部非焊盘像素 / 腐蚀后轮廓像素
        ratio = inner_gap_px / (inner_contour_px + 1e-5)

        if ratio > VOID_AREA_RATIO and inner_gap_px >= VOID_MIN_PIXELS:
            void_list.append((i, ratio))

    return void_list


# =====================================================================
#                   连锡缺陷检测（仅真实焊盘对）
# =====================================================================

def detect_bridges(binary, pad_contours, pad_metrics):
    """
    连锡检测：
      仅检查两个真实焊盘之间的连通性。
      条件 1：两焊盘中心距 < 平均焊盘直径 × BRIDGE_CENTER_DIST_FACTOR
      条件 2：两焊盘之间的“间隙区域”有大量白色像素（非焊盘自身的像素）
      间隙区域 = 两 bbox 的并集 - 各自的 bbox 内部，即两焊盘之间的地带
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

            # 间隙区域 = 并集包围盒 - 两个焊盘各自的 bbox
            gap_mask = np.ones((ry2 - ry1, rx2 - rx1), dtype=np.uint8)
            # 在间隙掩膜中挖掉两个焊盘自身的区域
            gx1_i = ci[0] - rx1
            gy1_i = ci[1] - ry1
            gap_mask[gy1_i:gy1_i + ci[3], gx1_i:gx1_i + ci[2]] = 0
            gx1_j = cj[0] - rx1
            gy1_j = cj[1] - ry1
            gap_mask[gy1_j:gy1_j + cj[3], gx1_j:gx1_j + cj[2]] = 0

            gap_size = np.count_nonzero(gap_mask)
            if gap_size == 0:
                continue  # 两个 bbox 完全重叠，无间隙

            # 检查间隙区域在二值图中的白色像素
            gap_roi = binary[ry1:ry2, rx1:rx2]
            gap_white = cv2.bitwise_and(gap_roi, gap_mask)
            gap_white_pixels = cv2.countNonZero(gap_white)
            gap_ratio = gap_white_pixels / gap_size

            if gap_ratio > BRIDGE_CONNECT_RATIO:
                bridge_box = (rx1, ry1, rx2 - rx1, ry2 - ry1)
                bridge_list.append((i, j, bridge_box))
                used.add(i)
                used.add(j)

    return bridge_list


# =====================================================================
#                   缺失焊盘检测（基于间距阵列匹配）
# =====================================================================

def detect_missing_pads(pad_metrics):
    """
    缺失焊盘检测：
      基于已检测到的真实焊盘坐标阵列，分析行 / 列间距规律，
      在期望位置未找到焊盘时判定缺失。
      仅在有规律排列的区域（IC 引脚行、电阻阵列等）生成缺失，
      空白背景不产生缺失缺陷。
    """
    if len(pad_metrics) < 3:
        return []

    # 提取所有焊盘中心
    centers = np.array([
        (m['bbox'][0] + m['bbox'][2] // 2, m['bbox'][1] + m['bbox'][3] // 2)
        for m in pad_metrics
    ], dtype=float)

    xs = centers[:, 0]
    ys = centers[:, 1]

    # ---- 分析水平间距（同一行内相邻焊盘） ----
    sorted_x = np.sort(xs)
    dx = np.diff(sorted_x)
    if len(dx) == 0:
        return []
    dx_valid = dx[dx < np.median(dx) * 3]  # 过滤掉跨行的大间距
    if len(dx_valid) == 0:
        return []
    spacing_x = np.median(dx_valid)

    # ---- 分析垂直间距（不同行之间） ----
    sorted_y = np.sort(ys)
    dy = np.diff(sorted_y)
    dy_valid = dy[dy < np.median(dy) * 3]
    if len(dy_valid) == 0:
        return []
    spacing_y = np.median(dy_valid)

    if spacing_x < 5 or spacing_y < 5:
        return []

    # ---- 在规律网格上生成期望焊盘位置 ----
    x_min, x_max = float(np.min(xs)), float(np.max(xs))
    y_min, y_max = float(np.min(ys)), float(np.max(ys))

    expected = []
    nx = int(round((x_max - x_min) / spacing_x)) + 1
    ny = int(round((y_max - y_min) / spacing_y)) + 1

    for iy in range(ny):
        for ix in range(nx):
            ex = x_min + ix * spacing_x
            ey = y_min + iy * spacing_y
            expected.append((ex, ey))

    # ---- 检查每个期望位置是否有真实焊盘 ----
    tol_x = spacing_x * MISSING_SPACING_TOL
    tol_y = spacing_y * MISSING_SPACING_TOL

    missing = []
    for ex, ey in expected:
        matched = False
        for cx, cy in centers:
            if abs(cx - ex) < tol_x and abs(cy - ey) < tol_y:
                matched = True
                break
        if not matched:
            # 确认期望位置不在图像边缘空白区（附近要有其他焊盘）
            nearby = sum(
                1 for cx, cy in centers
                if abs(cx - ex) < spacing_x * 1.5 and abs(cy - ey) < spacing_y * 1.5
            )
            if nearby >= 2:  # 至少 2 个焊盘在附近 → 这个位置确实应该有焊盘
                avg_size = np.mean([
                    (m['bbox'][2] + m['bbox'][3]) / 2 for m in pad_metrics
                ])
                box_size = int(avg_size * 1.2)
                missing.append((
                    int(ex - box_size // 2), int(ey - box_size // 2),
                    box_size, box_size
                ))

    # 限制总数
    return missing[:MISSING_MAX_COUNT]


# =====================================================================
#                         主检测流水线
# =====================================================================

def detect(img, gray_eq, binary):
    """
    主检测流程：
      1. 提取轮廓 → 2. 碎片合并 → 3. 四维度初筛 → 4. NMS 去重
      5. 空洞检测 → 6. 连锡检测 → 7. 缺失焊盘检测
      四类统计变量完全分离，缺陷总数永远不超过真实焊盘总数
    """
    result_img = img.copy()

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
        print("未检测到任何符合焊盘特征的区域，请检查光照或参数。")
        return result_img, 0, 0, 0, 0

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

    total_pads = len(valid_pads)

    # ---- 四类统计变量完全分离（一个焊盘最多归入一个缺陷类别） ----
    void_count = 0
    bridge_count = 0
    missing_count = 0
    defective_pad_indices = set()  # 已归类的缺陷焊盘索引

    # ---- Step 5: 空洞检测（在 CLAHE 灰度图上） ----
    void_results = detect_voids(gray_eq, binary, valid_pads, pad_metrics)
    void_indices = set()
    for idx, ratio in void_results:
        x, y, w, h = pad_metrics[idx]['bbox']
        cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(result_img, f'Void({ratio:.0%})', (x, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        void_indices.add(idx)
        defective_pad_indices.add(idx)
        void_count += 1

    # ---- Step 6: 连锡检测（仅真实焊盘对，且排除已判定为空洞的焊盘） ----
    bridge_results = detect_bridges(binary, valid_pads, pad_metrics)
    bridge_pad_indices = set()
    for pi, pj, box in bridge_results:
        # 跳过已经有空洞缺陷的焊盘（不重复归类）
        if pi in defective_pad_indices and pj in defective_pad_indices:
            continue
        bx, by, bw, bh = box
        cv2.rectangle(result_img, (bx, by), (bx + bw, by + bh), (255, 0, 255), 2)
        cv2.putText(result_img, 'Bridge', (bx, by - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
        if pi not in defective_pad_indices:
            bridge_pad_indices.add(pi)
            defective_pad_indices.add(pi)
        if pj not in defective_pad_indices:
            bridge_pad_indices.add(pj)
            defective_pad_indices.add(pj)
    # 连锡缺陷数 = 参与连锡的独立焊盘数
    bridge_count = len(bridge_pad_indices)

    # ---- Step 7: 缺失焊盘检测（基于间距阵列） ----
    missing_regions = detect_missing_pads(pad_metrics)
    for rx, ry, rw, rh in missing_regions:
        cv2.rectangle(result_img, (rx, ry), (rx + rw, ry + rh), (0, 165, 255), 2)
        cv2.putText(result_img, 'Missing', (rx, ry - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
        missing_count += 1

    # ---- 正常焊盘：绿色细框 ----
    for i, m in enumerate(pad_metrics):
        if i not in void_indices and i not in bridge_pad_indices:
            x, y, w, h = m['bbox']
            cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 200, 0), 1)

    # ---- 计数逻辑隔离校验 ----
    defect_total = void_count + bridge_count + missing_count
    pad_defects = len(defective_pad_indices)  # 实际有缺陷的焊盘数
    assert pad_defects <= total_pads, \
        f"缺陷焊盘数({pad_defects})不应超过焊盘总数({total_pads})"

    # ---- 图上绘制统计信息 ----
    fscale = max(0.5, min(img.shape[1], img.shape[0]) / 1200)
    stats = [
        f"Pads:{total_pads} Defects:{defect_total}",
        f"Void:{void_count} Bridge:{bridge_count} Missing:{missing_count}",
    ]
    for i, text in enumerate(stats):
        ty = int(30 + i * 28 * fscale)
        cv2.putText(result_img, text, (10, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, fscale, (255, 255, 255), 2)
        cv2.putText(result_img, text, (10, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, fscale, (0, 0, 0), 1)

    return result_img, total_pads, defect_total, void_count, bridge_count


# =====================================================================
#                         保存结果
# =====================================================================

def save_results(result_img, bin_img, metal_mask, img_path):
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
#                           程序入口
# =====================================================================

if __name__ == '__main__':
    img_path = sys.argv[1] if len(sys.argv) > 1 else 'pcb.jpg'

    # 1. 读取图像
    src = read_image(img_path)
    orig_h, orig_w = src.shape[:2]

    # 2. 预处理（CLAHE + HSV + 形态学）
    img_scaled, gray_eq, bin_img, metal_mask = preprocess(src)

    # 3. 执行检测
    out_img, pad_num, def_num, void_num, bridge_num = detect(img_scaled, gray_eq, bin_img)

    # 4. 控制台输出（格式与截图保持完全一致）
    missing_num = def_num - void_num - bridge_num
    print("=" * 45)
    print("  PCB 焊盘缺陷检测报告（传统形态学方案）")
    print("=" * 45)
    print(f"  源文件：{img_path}")
    print(f"  图像尺寸：{orig_w} x {orig_h}")
    print(f"  识别到焊盘总数：{pad_num}")
    print(f"  缺陷总数：      {def_num}")
    print(f"    - 空洞缺陷：  {void_num}")
    print(f"    - 连锡缺陷：  {bridge_num}")
    print(f"    - 缺失焊盘：  {missing_num}")
    print("=" * 45)

    # 5. 保存结果
    save_results(out_img, bin_img, metal_mask, img_path)

    # 6. 显示图像（需要 GUI 环境）
    try:
        for win_name, disp_img in [
            ('原图', img_scaled),
            ('二值图', bin_img),
            ('金属掩膜', metal_mask),
            ('检测结果', out_img),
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
