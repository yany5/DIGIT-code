#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
clean_digit_images.py
只删除 digit_image_*.png，不会误删任何其他文件。
运行后会统计删除数量并显示被删除的文件名。
"""

import os
import glob

def clean_digit_images(target_dir="."):
    pattern = os.path.join(target_dir, "digit_image_*.png")
    files = glob.glob(pattern)

    if not files:
        print("没有找到符合条件的文件（digit_image_*.png）")
        return

    print(f"找到 {len(files)} 个可删除的 PNG 文件：")
    for f in files:
        print(" -", f)

    confirm = input("\n确认删除这些文件吗？(y/N): ").strip().lower()
    if confirm != "y":
        print("已取消删除。")
        return

    # 执行删除
    deleted = 0
    for f in files:
        try:
            os.remove(f)
            deleted += 1
        except Exception as e:
            print(f"删除失败 {f}: {e}")

    print(f"\n删除完成，共删除 {deleted} 个文件。")

if __name__ == "__main__":
    clean_digit_images(".")  # "." 表示当前目录
