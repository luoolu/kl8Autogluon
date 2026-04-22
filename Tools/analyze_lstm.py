#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 4/16/26
# @Author  : luoolu
# @Github  : https://luoolu.github.io
# @Software: PyCharm
# @File    : analyze_lstm.py
import csv
import sys
import os
from collections import Counter, defaultdict


def analyze_lstm_predictions(file_path):
    if not os.path.exists(file_path):
        print(f"❌ 错误: 找不到文件 '{file_path}'")
        return

    number_counts = Counter()
    # 用于记录某个数字是被哪些模型预测出来的
    number_sources = defaultdict(list)
    total_rows = 0

    try:
        with open(file_path, mode='r', encoding='utf-8') as f:
            reader = csv.reader(f)
            header = next(reader)  # 跳过表头

            for row_num, row in enumerate(reader, start=2):
                if not row or len(row) < 2:
                    continue

                model_name = row[0].strip()
                try:
                    # 提取数字并去空格转为整数，使用 set 确保同一行内不会重复统计（虽然正常情况不应该有重复）
                    numbers = set([int(x.strip()) for x in row[1:] if x.strip()])
                except ValueError:
                    print(f"⚠️ 警告: 第 {row_num} 行数据解析失败，跳过。内容: {row}")
                    continue

                total_rows += 1
                for num in numbers:
                    number_counts[num] += 1
                    number_sources[num].append(model_name)

    except Exception as e:
        print(f"❌ 读取文件时发生错误: {e}")
        return

    if total_rows == 0:
        print("❌ 文件中没有有效的数据行。")
        return

    # --- 开始生成报告 ---
    print("=" * 60)
    print(f"📊 LSTM 模型预测数据深度分析报告")
    print(f"📄 数据源: {file_path}")
    print(f"⚙️  总计分析模型/超参数组合数量: {total_rows} 个")
    print("=" * 60 + "\n")

    # 1. 高共识号码分析
    print("🏆 【一、 高共识号码 (High Consensus)】")
    print("这些数字在不同超参数模型下表现出极强的稳定性。\n")

    threshold_extreme = int(total_rows * 0.75)
    threshold_high = int(total_rows * 0.60)

    extreme_consensus = {k: v for k, v in number_counts.items() if v >= threshold_extreme}
    high_consensus = {k: v for k, v in number_counts.items() if threshold_high <= v < threshold_extreme}

    print(f"🥇 极高共识区 (出现率 ≥ 75%，即出现 {threshold_extreme} 次及以上):")
    if extreme_consensus:
        for num, count in sorted(extreme_consensus.items(), key=lambda x: x[1], reverse=True):
            percent = (count / total_rows) * 100
            print(f"   ▶ 号码 {num:<3} : 出现 {count} 次 ({percent:.1f}%)")
    else:
        print("   (无符合条件的号码)")

    print(f"\n🥈 高共识区 (出现率 60% ~ 74%，即出现 {threshold_high} ~ {threshold_extreme - 1} 次):")
    if high_consensus:
        for num, count in sorted(high_consensus.items(), key=lambda x: x[1], reverse=True):
            percent = (count / total_rows) * 100
            print(f"   ▶ 号码 {num:<3} : 出现 {count} 次 ({percent:.1f}%)")
    else:
        print("   (无符合条件的号码)")

    # 2. 低频号码分析 (1次, 2次, 3次)
    print("\n\n🔍 【二、 极低频号码 (Low Consensus / 孤立预测)】")
    print("这些通常是复杂模型在特定窗口期捕获到的特异性波动（可能是局部特征或过拟合噪点）。\n")

    count_1 = {k: v for k, v in number_counts.items() if v == 1}
    count_2 = {k: v for k, v in number_counts.items() if v == 2}
    count_3 = {k: v for k, v in number_counts.items() if v == 3}

    def print_low_freq(freq_dict, times):
        print(f"📌 只出过 {times} 次的号码:")
        if not freq_dict:
            print("   (无)")
        else:
            # 按数字大小排序输出
            for num in sorted(freq_dict.keys()):
                sources = ", ".join(number_sources[num])
                print(f"   ▶ 号码 {num:<3} : 出自模型 [{sources}]")

    print_low_freq(count_1, 1)
    print()
    print_low_freq(count_2, 2)
    print()
    print_low_freq(count_3, 3)

    print("\n" + "=" * 60)
    print("💡 结论建议：")
    print("1. 基础选号建议从【极高共识区】中提取骨架号码，它们容错率最高。")
    print("2. 如果需要过滤异常离群值，可以直接剔除【只出过1~3次】的号码。")
    print("=" * 60)


if __name__ == "__main__":
    # 支持从命令行传入文件路径
    if len(sys.argv) > 1:
        csv_file = sys.argv[1]
    else:
        # 默认文件名
        csv_file = "/home/luolu/PycharmProjects/kl8Autogluon/Forecasted/kl8/2026-04-19/lstm_predictions.csv"
        print(f"未指定文件，默认尝试读取当前目录下的 '{csv_file}'\n")

    analyze_lstm_predictions(csv_file)