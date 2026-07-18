# -*- coding: utf-8 -*-
"""
report.py — 终端报表打印模块
包含：控制台检测报告输出，格式与截图保持完全一致。
"""


def print_report(img_path, orig_w, orig_h, pad_num, def_num, void_num, bridge_num, missing_num):
    """
    控制台输出检测报告（格式与截图完全一致）
    """
    print("=" * 45)
    print("  PCB 焊盘缺陷检测报告（传统形态学方案）")
    print("=" * 45)
    print(f"  源文件：{img_path}")
    print(f"  图像尺寸：{orig_w} x {orig_h}")
    print(f"  识别到焊盘总数：{pad_num}")
    print(f"  缺陷总数：      {def_num}")
    print(f"      空洞缺陷：  {void_num}")
    print(f"      连锡缺陷：  {bridge_num}")
    print(f"      缺失焊盘：  {missing_num}")
    print("=" * 45)
