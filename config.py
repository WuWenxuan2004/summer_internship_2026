# -*- coding: utf-8 -*-
"""
config.py — PCB 焊盘缺陷检测系统 · 全局可调参数
所有阈值、形态学常量、尺寸参数统一集中管理，其余模块通过 import 调用。
技术栈：Python + OpenCV，禁止深度学习 / YOLO
"""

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
VOID_AREA_RATIO = 0.18       # 空洞总面积 / 焊盘内部面积 > 此值 → 判为空洞缺陷
VOID_MIN_AREA = 350          # 单个空洞轮廓最小面积（像素），过滤边缘微小光影噪点，只保留明显内部锡膏空洞
VOID_ADAPTIVE_BLOCK = 21     # 自适应阈值块大小（奇数），用于 ROI 内暗区提取
VOID_FILL_MIN = 0.45         # bbox 填充率下限，低于此值说明不是实心焊盘，跳过
VOID_EDGE_MARGIN = 5         # 空洞轮廓质心距焊盘 ROI 边缘最小像素距离，轻微收紧以过滤紧贴边框的细长暗缝
VOID_CIRCULARITY_MIN = 0.20  # 空洞轮廓圆形度下限（4πA/P²），小幅上调以剔除长条状光影，保留圆/椭圆孔洞

# --- 连锡缺陷参数 ---
BRIDGE_CENTER_DIST_FACTOR = 2.5   # 两焊盘中心距 < 平均焊盘直径 × 此倍数 → 候选连锡对
BRIDGE_CONNECT_RATIO = 0.25       # 间隙段白色像素占比 > 此值 → 确认锡膏短路连通
BRIDGE_SAMPLE_RADIUS = 2          # 中心线采样点邻域半径（像素），检查 (2r+1)×(2r+1) 区域白色像素

# --- 缺失焊盘参数 ---
MISSING_MAX_COUNT = 30       # 缺失区域数量上限，防止误报泛滥
MISSING_ROW_MIN_PADS = 3     # 行/列内最少焊盘数才进行缺失检测
MISSING_GAP_FACTOR = 1.8     # 相邻焊盘间距 > 行内中位间距 × 此倍数 → 怀疑缺失
MISSING_NEIGHBOR_DIST = 2.0  # 间隙两侧需有焊盘在正常间距内才确认缺失
MISSING_GRID_TOL = 0.9       # 间隙比须接近 2.0（允许 ±0.9 偏差），过滤非缺 1 个焊盘的虚假间隙
MISSING_CROSS_MIN = 1        # 十字邻域密度校验：缺失点位垂直/水平方向至少需有 1 个方向存在焊盘

# --- 输出与调试 ---
OUTPUT_DIR = 'output'        # 检测结果与中间图像输出目录
SAVE_INTERMEDIATE = True     # 是否保存每步中间处理结果（二值图、轮廓图等）

# --- 中文字体配置（用于结果图像中文标签绘制） ---
FONT_PATH = 'C:/Windows/Fonts/msyh.ttc'   # 中文 TTF/TTC 字体路径，微软雅黑
FONT_SIZE_LABEL = 18                        # 缺陷标签字号（空洞/连锡/缺失）
FONT_SIZE_STATS = 24                        # 左上角统计信息字号
