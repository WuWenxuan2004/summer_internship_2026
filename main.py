# -*- coding: utf-8 -*-
"""
main.py — PCB 焊盘缺陷检测系统 · 主入口
仅串联各模块流程，不包含任何算法实现代码。
运行方式：python main.py [图片路径]    默认 pcb.jpg
技术栈：Python + OpenCV，禁止深度学习 / YOLO
"""

import sys

from preprocess import read_image, preprocess
from contour_proc import extract_and_filter
from defect_judge import detect_voids, detect_bridges, detect_missing_pads
from visualize import draw_results, save_results, display_images
from report import print_report


def main():
    img_path = sys.argv[1] if len(sys.argv) > 1 else 'pcb.jpg'

    # 1. 读取图像
    src = read_image(img_path)
    orig_h, orig_w = src.shape[:2]

    # 2. 预处理（CLAHE + HSV + 形态学）
    img_scaled, gray_eq, bin_img, metal_mask = preprocess(src)

    # 3. 轮廓提取与筛选（提取 → 合并 → 初筛 → NMS）
    valid_pads, pad_metrics, _ = extract_and_filter(bin_img, img_scaled)

    if not valid_pads:
        print("未检测到任何符合焊盘特征的区域，请检查光照或参数。")
        return

    total_pads = len(valid_pads)

    # 4. 缺陷判定（三类独立，互不干扰）
    void_results = detect_voids(gray_eq, bin_img, valid_pads, pad_metrics)
    bridge_results = detect_bridges(bin_img, valid_pads, pad_metrics)
    missing_regions = detect_missing_pads(pad_metrics)

    # 5. 绘图标记
    void_indices = set()
    bridge_pad_indices = set()
    out_img, void_num, bridge_num, missing_num = draw_results(
        img_scaled, pad_metrics, void_results, bridge_results,
        missing_regions, void_indices, bridge_pad_indices
    )
    def_num = void_num + bridge_num + missing_num

    # 6. 终端报表
    print_report(img_path, orig_w, orig_h, total_pads, def_num,
                 void_num, bridge_num, missing_num)

    # 7. 保存结果
    save_results(out_img, bin_img, metal_mask, img_path)

    # 8. 显示图像（需要 GUI 环境）
    display_images(img_scaled, bin_img, metal_mask, out_img)


if __name__ == '__main__':
    main()
