import cv2
import numpy as np
import sys
import os
from datetime import datetime

# ==========================
# 所有可调参数都放在这里
# ==========================

# --- 颜色分割参数（HSV） ---
# PCB 焊盘呈银白色/金属色，在 HSV 中 S 通道很低（低饱和度）
# 而绿油背景 S 通道很高，丝印字符虽然也低饱和但通常面积很小或形状细长
HSV_S_MAX = 60             # 饱和度上限，过滤掉高饱和的绿色阻焊层
HSV_V_MIN = 100            # 明度下限，过滤掉暗区
HSV_V_MAX = 255            # 明度上限

# --- 形态学参数 ---
MORPH_CLOSE_KERNEL = (7, 7)  # 闭运算核尺寸（合并同一焊盘的碎片）
MORPH_CLOSE_ITER = 3         # 闭运算迭代次数
MORPH_OPEN_KERNEL = (3, 3)   # 开运算核尺寸（去除细小噪声）
MORPH_OPEN_ITER = 1          # 开运算迭代次数

# --- 焊盘初筛四维度参数 ---
AREA_MIN = 100               # 焊盘最小面积（像素）
AREA_MAX = 5000              # 焊盘最大面积（像素）
ASPECT_RATIO_MAX = 2.2       # 长宽比上限（焊盘接近方形/圆形）
SOLIDITY_MIN = 0.75          # 密实度下限（凸包面积比）
CIRCULARITY_MIN = 0.25       # 圆形度下限 4πA/P²（SMD焊盘多为矩形，阈值不宜过高）

# --- 连锡判定参数 ---
VOID_AREA_RATIO = 0.08       # 内部空洞面积占比超过此值判为空洞缺陷
BRIDGE_AREA_FACTOR = 1.8     # 面积超过正常焊盘中位数的多少倍视为连锡
BRIDGE_ASPECT_MIN = 2.5      # 连锡轮廓的长宽比下限（连锡通常被拉长）
BRIDGE_AREA_MAX_FACTOR = 8   # 连锡面积上限倍数（超过中位数×此值的视为IC等大元件，非连锡）

# --- 缺失焊盘检测参数 ---
MISSING_GRID_PAD_RATIO = 2.0 # 网格大小 = 平均焊盘直径 × 此系数
MISSING_DENSITY_RATIO = 0.5  # 网格焊盘数低于中位数×此比例视为缺失
MISSING_MAX_REGIONS = 50     # 缺失区域数量上限，防止误报泛滥

# --- 输出 ---
OUTPUT_DIR = 'output'


# ----------------------------------------
# 读取图片，失败直接退出
# ----------------------------------------
def read_image(path):
    img = cv2.imread(path)
    if img is None:
        print(f"读图失败，检查路径：{path}")
        sys.exit(1)
    return img


# ----------------------------------------
# 预处理：颜色分割 → 形态学
# 核心改进：用 HSV 颜色分割代替简单灰度二值化，
#           只保留低饱和度的金属色区域（焊盘），
#           直接过滤掉高饱和度的绿油背景和大部分丝印干扰
# 返回灰度图和处理后的二值图
# ----------------------------------------
def preprocess(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ---- 颜色分割：提取金属色/银白色区域 ----
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # 金属焊盘特征：低饱和度 + 中高明度
    # 绿油背景：高饱和度 → 被 S_MAX 过滤
    # 丝印字符：虽然也低饱和，但后续通过面积/形状过滤
    color_mask = cv2.inRange(hsv, (0, 0, HSV_V_MIN), (180, HSV_S_MAX, HSV_V_MAX))

    # ---- 形态学后处理 ----
    # 闭运算：合并同一焊盘被分割的碎片，填充内部缝隙
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, MORPH_CLOSE_KERNEL)
    closed = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, close_kernel, iterations=MORPH_CLOSE_ITER)

    # 开运算：去除细小噪声（丝印笔画碎片、细小走线）
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, MORPH_OPEN_KERNEL)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_kernel, iterations=MORPH_OPEN_ITER)

    return gray, opened


# ----------------------------------------
# 获取所有外层轮廓
# ----------------------------------------
def get_all_contours(binary):
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return contours


# ----------------------------------------
# 四维度焊盘初筛
# 通过 面积 + 长宽比 + 密实度 + 圆形度 四个维度
# 严格过滤，只保留真正的焊盘轮廓
# 返回 (通过筛选的轮廓列表, 每个轮廓的指标字典列表)
# ----------------------------------------
def filter_pad_contours(contours):
    valid_pads = []
    pad_metrics = []

    for cnt in contours:
        area = cv2.contourArea(cnt)

        # 维度1：面积过滤
        if area < AREA_MIN or area > AREA_MAX:
            continue

        x, y, w, h = cv2.boundingRect(cnt)

        # 维度2：长宽比过滤（焊盘接近方形/圆形，不走线那样细长）
        aspect = max(w, h) / (min(w, h) + 1e-5)
        if aspect > ASPECT_RATIO_MAX:
            continue

        # 维度3：密实度过滤（solidity = 轮廓面积 / 凸包面积）
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = area / (hull_area + 1e-5)
        if solidity < SOLIDITY_MIN:
            continue

        # 维度4：圆形度过滤（circularity = 4πA / P²）
        perimeter = cv2.arcLength(cnt, True)
        circularity = 4 * np.pi * area / (perimeter * perimeter + 1e-5)
        if circularity < CIRCULARITY_MIN:
            continue

        valid_pads.append(cnt)
        pad_metrics.append({
            'area': area,
            'aspect': aspect,
            'solidity': solidity,
            'circularity': circularity,
            'bbox': (x, y, w, h),
        })

    return valid_pads, pad_metrics


# ----------------------------------------
# 非极大值抑制（NMS）去重
# 对重叠度（IoU）过高的轮廓，只保留面积最大的那个
# 解决同一焊盘被拆成多个轮廓导致的重复计数问题
# ----------------------------------------
def nms_deduplicate(contours, metrics, iou_threshold=0.3):
    if len(contours) == 0:
        return [], []

    # 按面积从大到小排序
    indices = sorted(range(len(contours)), key=lambda i: metrics[i]['area'], reverse=True)

    keep = []
    suppressed = set()

    for i in indices:
        if i in suppressed:
            continue

        bbox_i = metrics[i]['bbox']
        keep.append(i)

        # 计算与后续所有轮廓的 IoU，重叠过高的标记为抑制
        for j in indices:
            if j <= i or j in suppressed:
                continue
            bbox_j = metrics[j]['bbox']

            # 计算两个 bbox 的 IoU
            x1 = max(bbox_i[0], bbox_j[0])
            y1 = max(bbox_i[1], bbox_j[1])
            x2 = min(bbox_i[0] + bbox_i[2], bbox_j[0] + bbox_j[2])
            y2 = min(bbox_i[1] + bbox_i[3], bbox_j[1] + bbox_j[3])

            if x2 <= x1 or y2 <= y1:
                continue  # 无重叠

            inter_area = (x2 - x1) * (y2 - y1)
            union_area = bbox_i[2] * bbox_i[3] + bbox_j[2] * bbox_j[3] - inter_area
            iou = inter_area / (union_area + 1e-5)

            if iou > iou_threshold:
                suppressed.add(j)

    kept_contours = [contours[i] for i in keep]
    kept_metrics = [metrics[i] for i in keep]
    return kept_contours, kept_metrics


# ----------------------------------------
# 在正常焊盘内部检测空洞
# binary: 预处理后的二值图（焊点白色）
# contour: 焊盘轮廓
# 返回 (是否有空洞缺陷, 空洞面积占比)
# ----------------------------------------
def check_void_inside(binary, contour):
    mask = np.zeros(binary.shape, dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)

    pad_region = cv2.bitwise_and(binary, binary, mask=mask)
    inv_pad = cv2.bitwise_not(pad_region)
    inv_pad = cv2.bitwise_and(inv_pad, inv_pad, mask=mask)

    void_contours, _ = cv2.findContours(inv_pad, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 过滤掉极小的噪声空洞（面积 < 3 像素的不计）
    total_void_area = sum(
        cv2.contourArea(vc) for vc in void_contours
        if cv2.contourArea(vc) >= 3
    )

    pad_area = cv2.contourArea(contour)
    void_ratio = total_void_area / (pad_area + 1e-5)

    return void_ratio > VOID_AREA_RATIO, void_ratio


# ----------------------------------------
# 检测缺失焊盘区域
# 思路：基于已筛选出的真实焊盘，划分网格统计密度，
#       仅标记"周围有焊盘但当前网格为空"的区域
# ----------------------------------------
def check_missing_pads(pad_contours, pad_metrics, img_shape):
    h, w = img_shape[:2]

    if len(pad_contours) == 0:
        return []

    # 用平均焊盘直径确定网格大小
    avg_diameter = np.mean([
        (m['bbox'][2] + m['bbox'][3]) / 2 for m in pad_metrics
    ])
    grid_size = max(int(avg_diameter * MISSING_GRID_PAD_RATIO), 20)

    grid_cols = (w + grid_size - 1) // grid_size
    grid_rows = (h + grid_size - 1) // grid_size
    grid_count = np.zeros((grid_rows, grid_cols), dtype=int)

    for m in pad_metrics:
        bx, by, bw, bh = m['bbox']
        cx, cy = bx + bw // 2, by + bh // 2
        gx = min(cx // grid_size, grid_cols - 1)
        gy = min(cy // grid_size, grid_rows - 1)
        grid_count[gy, gx] += 1

    # 只统计有焊盘的网格的密度中位数
    non_zero = grid_count[grid_count > 0]
    if len(non_zero) == 0:
        return []
    median_density = np.median(non_zero)

    missing_regions = []
    threshold = max(1, int(median_density * MISSING_DENSITY_RATIO))

    for gy in range(grid_rows):
        for gx in range(grid_cols):
            if grid_count[gy, gx] >= threshold:
                continue  # 密度正常，跳过

            # 严格条件：当前网格必须被有焊盘的网格直接包围（四邻域）
            # 而不是简单的3x3窗口求和，避免把元件之间的正常空白标为缺失
            four_neighbors = []
            if gy > 0:                four_neighbors.append(grid_count[gy-1, gx])
            if gy < grid_rows - 1:    four_neighbors.append(grid_count[gy+1, gx])
            if gx > 0:                four_neighbors.append(grid_count[gy, gx-1])
            if gx < grid_cols - 1:    four_neighbors.append(grid_count[gy, gx+1])

            # 四邻域中至少有2个方向有焊盘，且每个方向密度不低于中位数的50%
            high_density_neighbors = sum(
                1 for n in four_neighbors if n >= median_density * 0.5
            )
            if high_density_neighbors >= 2:
                rx = gx * grid_size
                ry = gy * grid_size
                missing_regions.append((rx, ry, grid_size, grid_size))

    # 按与最近焊盘的距离排序，只保留最靠近焊盘的区域（限制总数）
    if len(missing_regions) > MISSING_MAX_REGIONS:
        pad_centers = [
            (m['bbox'][0] + m['bbox'][2]//2, m['bbox'][1] + m['bbox'][3]//2)
            for m in pad_metrics
        ]
        def min_dist_to_pad(region):
            rx_c = region[0] + region[2]//2
            ry_c = region[1] + region[3]//2
            return min(
                (rx_c - px)**2 + (ry_c - py)**2
                for px, py in pad_centers
            )
        missing_regions.sort(key=min_dist_to_pad)
        missing_regions = missing_regions[:MISSING_MAX_REGIONS]

    return missing_regions


# ----------------------------------------
# 主检测逻辑
# 流程：轮廓提取 → 四维度初筛 → NMS去重 → 缺陷判定
# ----------------------------------------
def detect(img, binary):
    # 第一步：提取所有轮廓
    all_contours = get_all_contours(binary)

    # 第二步：四维度焊盘初筛（面积/长宽比/密实度/圆形度）
    valid_pads, pad_metrics = filter_pad_contours(all_contours)

    if len(valid_pads) == 0:
        print("未检测到任何符合焊盘特征的区域，请检查光照或参数。")
        return img, 0, 0, 0, 0

    # 第三步：NMS 去重，确保一个焊盘只计数一次
    valid_pads, pad_metrics = nms_deduplicate(valid_pads, pad_metrics)

    if len(valid_pads) == 0:
        print("NMS 去重后无有效焊盘，请调整参数。")
        return img, 0, 0, 0, 0

    # 计算正常焊盘面积中位数（用于连锡判定基准）
    areas = [m['area'] for m in pad_metrics]
    median_area = np.median(areas)

    # 存储检测结果
    result_img = img.copy()
    total_pads = len(valid_pads)
    defect_count = 0
    void_count = 0
    bridge_count = 0
    missing_count = 0

    # ---- 缺陷判定仅在筛选后的真实焊盘集合内进行 ----

    # 第四步：空洞检测
    for i, cnt in enumerate(valid_pads):
        x, y, w, h = pad_metrics[i]['bbox']
        has_void, void_ratio = check_void_inside(binary, cnt)
        if has_void:
            cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(result_img, f'Void({void_ratio:.0%})', (x, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            defect_count += 1
            void_count += 1
        else:
            # 正常焊盘：绿色细框
            cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 200, 0), 1)

    # 第五步：连锡检测
    # 在初筛未通过的轮廓中，找面积异常大且形状拉长的 → 连锡
    # 同时也在 valid_pads 中检查面积异常大的（可能是两个焊盘连在一起通过了初筛）
    bridge_candidates = []

    for cnt in all_contours:
        area = cv2.contourArea(cnt)
        if area < AREA_MIN:
            continue

        bbox = cv2.boundingRect(cnt)
        bx, by, bw, bh = bbox
        aspect = max(bw, bh) / (min(bw, bh) + 1e-5)

        # 连锡特征：面积远超中位数 且 形状明显拉长
        # 同时限制面积上限，避免把IC芯片等大元件误判为连锡
        if area > median_area * BRIDGE_AREA_FACTOR and aspect > BRIDGE_ASPECT_MIN:
            if area > median_area * BRIDGE_AREA_MAX_FACTOR:
                continue  # 面积过大，是IC等大元件，不是连锡
            # 检查是否与已确认的焊盘 bbox 高度重叠（避免重复标记）
            is_duplicate = False
            for m in pad_metrics:
                mx, my, mw, mh = m['bbox']
                # 计算重叠度
                ox1 = max(bx, mx)
                oy1 = max(by, my)
                ox2 = min(bx + bw, mx + mw)
                oy2 = min(by + bh, my + mh)
                if ox2 > ox1 and oy2 > oy1:
                    inter = (ox2 - ox1) * (oy2 - oy1)
                    union = bw * bh + mw * mh - inter
                    if inter / (union + 1e-5) > 0.5:
                        is_duplicate = True
                        break
            if not is_duplicate:
                bridge_candidates.append((bbox, area, aspect))

    # 对连锡候选也做 NMS 去重
    if bridge_candidates:
        bridge_candidates.sort(key=lambda x: x[1], reverse=True)
        kept_bridges = []
        suppressed = set()
        for idx_a, (bbox_a, area_a, aspect_a) in enumerate(bridge_candidates):
            if idx_a in suppressed:
                continue
            kept_bridges.append((bbox_a, area_a, aspect_a))
            for idx_b in range(idx_a + 1, len(bridge_candidates)):
                if idx_b in suppressed:
                    continue
                bbox_b = bridge_candidates[idx_b][0]
                ox1 = max(bbox_a[0], bbox_b[0])
                oy1 = max(bbox_a[1], bbox_b[1])
                ox2 = min(bbox_a[0] + bbox_a[2], bbox_b[0] + bbox_b[2])
                oy2 = min(bbox_a[1] + bbox_a[3], bbox_b[1] + bbox_b[3])
                if ox2 > ox1 and oy2 > oy1:
                    inter = (ox2 - ox1) * (oy2 - oy1)
                    union = bbox_a[2] * bbox_a[3] + bbox_b[2] * bbox_b[3] - inter
                    if inter / (union + 1e-5) > 0.3:
                        suppressed.add(idx_b)

        for (bx, by, bw, bh), area, aspect in kept_bridges:
            cv2.rectangle(result_img, (bx, by), (bx + bw, by + bh), (255, 0, 255), 2)
            cv2.putText(result_img, 'Bridge', (bx, by - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
            defect_count += 1
            bridge_count += 1

    # 第六步：缺失焊盘检测
    missing_regions = check_missing_pads(valid_pads, pad_metrics, img.shape)
    for (rx, ry, rw, rh) in missing_regions:
        cv2.rectangle(result_img, (rx, ry), (rx + rw, ry + rh), (0, 165, 255), 2)
        cv2.putText(result_img, 'Missing', (rx, ry - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
        missing_count += 1
        defect_count += 1

    # 安全校验：缺陷总数不得大于焊盘总数（缺失焊盘是区域级检测，单独统计）
    pad_level_defects = void_count + bridge_count
    assert pad_level_defects <= total_pads, \
        f"焊盘级缺陷数({pad_level_defects})不应超过焊盘总数({total_pads})"

    # 在图上绘制统计信息
    stats_text = [
        f"Pads: {total_pads}  Defects: {defect_count}",
        f"Void: {void_count}  Bridge: {bridge_count}  Missing: {missing_count}",
    ]
    for i, text in enumerate(stats_text):
        cv2.putText(result_img, text, (10, 30 + i * 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(result_img, text, (10, 30 + i * 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

    return result_img, total_pads, defect_count, void_count, bridge_count


# ----------------------------------------
# 保存检测结果
# ----------------------------------------
def save_result(result_img, bin_img, img_path):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(img_path))[0]
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    out_path = os.path.join(OUTPUT_DIR, f"{base_name}_result_{timestamp}.jpg")
    cv2.imwrite(out_path, result_img)
    print(f"检测结果已保存：{out_path}")

    bin_path = os.path.join(OUTPUT_DIR, f"{base_name}_binary_{timestamp}.jpg")
    cv2.imwrite(bin_path, bin_img)
    print(f"二值图已保存：{bin_path}")


# ==========================
# 程序入口
# ==========================
if __name__ == '__main__':
    img_path = sys.argv[1] if len(sys.argv) > 1 else 'pcb.jpg'

    # 1. 读取图像
    src = read_image(img_path)

    # 2. 预处理（颜色分割 + 形态学）
    gray, bin_img = preprocess(src)

    # 3. 执行检测
    out_img, pad_num, def_num, void_num, bridge_num = detect(src, bin_img)

    # 4. 控制台输出详细统计
    missing_num = def_num - void_num - bridge_num
    print("=" * 45)
    print("  PCB 焊盘缺陷检测报告（传统形态学方案）")
    print("=" * 45)
    print(f"  源文件：{img_path}")
    print(f"  图像尺寸：{src.shape[1]} x {src.shape[0]}")
    print(f"  识别到焊盘总数：{pad_num}")
    print(f"  缺陷总数：      {def_num}")
    print(f"    - 空洞缺陷：  {void_num}")
    print(f"    - 连锡缺陷：  {bridge_num}")
    print(f"    - 缺失焊盘：  {missing_num}")
    print("=" * 45)

    # 5. 保存结果
    save_result(out_img, bin_img, img_path)

    # 6. 显示三张图（需要 GUI 环境，无 GUI 时仅保存文件）
    try:
        for win_name, disp_img in [('原图', src), ('二值图(颜色分割)', bin_img), ('检测结果', out_img)]:
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
            h, w = disp_img.shape[:2]
            scale = 800 / max(w, h)
            new_w, new_h = int(w * scale), int(h * scale)
            cv2.resizeWindow(win_name, new_w, new_h)
            cv2.imshow(win_name, disp_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except cv2.error:
        print("(无 GUI 环境，已跳过窗口显示，结果已保存到 output/ 目录)")
