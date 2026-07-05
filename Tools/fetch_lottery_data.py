#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多彩种数据抓取工具
支持: kl8 (快乐8), dlt (大乐透), ssq (双色球)

用法:
    python Tools/fetch_lottery_data.py                # 默认抓取 kl8
    python Tools/fetch_lottery_data.py --lottery kl8   # 抓取快乐8
    python Tools/fetch_lottery_data.py --lottery dlt   # 抓取大乐透
    python Tools/fetch_lottery_data.py --lottery ssq   # 抓取双色球
    python Tools/fetch_lottery_data.py --lottery all   # 抓取全部
"""

import os
import sys
import csv
import argparse
import requests
import urllib3
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# 禁用 SSL 不安全请求警告
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ── 彩种配置 ──────────────────────────────────────────────

LOTTERY_CONFIGS = {
    "kl8": {
        "name": "快乐8",
        "url": "https://data.17500.cn/kl8_asc.txt",
        "csv_name": "kl8_data.csv",
        "parse_func": "parse_kl8",
        "num_cols": 20,
        "num_range": (1, 80),
    },
    "dlt": {
        "name": "大乐透",
        "url": "https://data.17500.cn/dlt_asc.txt",
        "csv_name": "dlt_data.csv",
        "parse_func": "parse_dlt",
        "num_cols": 7,  # front_1-5 + back_1-2
        "num_range": None,  # 分区验证
        "front_range": (1, 35),
        "back_range": (1, 12),
    },
    "ssq": {
        "name": "双色球",
        "url": "https://data.17500.cn/ssq_asc.txt",
        "csv_name": "ssq_data.csv",
        "parse_func": "parse_ssq",
        "num_cols": 7,  # red_1-6 + blue_1
        "num_range": None,  # 分区验证
        "red_range": (1, 33),
        "blue_range": (1, 16),
    },
}


def fetch_data(url):
    """从指定的 URL 获取数据"""
    print(f"正在从 {url} 获取数据...")
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }

    # 配置重试策略
    retry_strategy = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)

    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    # 禁用代理，直接连接（避免本地代理导致的 SSL 问题）
    proxies = {
        "http": None,
        "https": None,
    }

    # 尝试 HTTPS（禁用 SSL 验证和代理）
    try:
        response = session.get(
            url, headers=headers, timeout=30, verify=False, proxies=proxies
        )
        response.raise_for_status()
        response.encoding = "utf-8"
        print("成功获取数据")
        return response.text
    except requests.exceptions.RequestException as e:
        print(f"HTTPS 请求失败: {e}")

    # 尝试 HTTP 作为备选
    http_url = url.replace("https://", "http://")
    if http_url != url:
        print(f"尝试使用 HTTP 协议: {http_url}")
        try:
            response = session.get(
                http_url, headers=headers, timeout=30, proxies=proxies
            )
            response.raise_for_status()
            response.encoding = "utf-8"
            print("使用 HTTP 协议成功获取数据")
            return response.text
        except requests.exceptions.RequestException as e:
            print(f"HTTP 请求也失败: {e}")

    print("所有获取方式均失败")
    return None


# ── 解析函数 ──────────────────────────────────────────────


def parse_kl8(data):
    """解析快乐8数据: issue date num_1..num_20 [extra...]"""
    lines = data.strip().split("\n")
    header = ["issue", "date"] + [f"num_{i}" for i in range(1, 21)]
    # 补全额外列
    if lines:
        first_parts = lines[0].split()
        remaining = len(first_parts) - len(header)
        if remaining > 0:
            header += [f"extra_{i}" for i in range(1, remaining + 1)]

    rows = []
    for line in lines:
        parts = line.split()
        if parts:
            rows.append(parts)

    return header, rows


def parse_dlt(data):
    """
    解析大乐透数据:
    issue date front_1..front_5 back_1 back_2 - - - - - - - [prize data...]

    前区5个号码(1-35) + 后区2个号码(1-12)
    第10-16列为占位符'-'，之后为奖金数据
    """
    lines = data.strip().split("\n")
    header = [
        "issue",
        "date",
        "front_1",
        "front_2",
        "front_3",
        "front_4",
        "front_5",
        "back_1",
        "back_2",
    ]

    rows = []
    for line in lines:
        parts = line.split()
        if len(parts) < 9:
            continue
        # 提取: issue, date, front_1-5, back_1-2
        row = parts[:9]
        rows.append(row)

    return header, rows


def parse_ssq(data):
    """
    解析双色球数据:
    issue date red_1..red_6 blue_1 [duplicated_nums...] [zeros...]

    红球6个号码(1-33) + 蓝球1个号码(1-16)
    第10-15列为重复/排序号码（忽略），第16+列为零填充（忽略）
    """
    lines = data.strip().split("\n")
    header = [
        "issue",
        "date",
        "red_1",
        "red_2",
        "red_3",
        "red_4",
        "red_5",
        "red_6",
        "blue_1",
    ]

    rows = []
    for line in lines:
        parts = line.split()
        if len(parts) < 9:
            continue
        # 提取: issue, date, red_1-6, blue_1
        row = parts[:9]
        rows.append(row)

    return header, rows


# ── 保存与验证 ────────────────────────────────────────────


def save_to_csv(header, rows, output_path):
    """将解析后的数据保存为 CSV"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    try:
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for row in rows:
                writer.writerow(row)
        print(f"数据已成功保存到 {output_path} ({len(rows)} 行)")
    except Exception as e:
        print(f"保存 CSV 失败: {e}")


def validate_csv(output_path, lottery_type):
    """验证下载的CSV数据完整性"""
    if not os.path.exists(output_path):
        print("验证失败: 文件不存在")
        return False

    errors = []
    seen_issues = set()
    row_count = 0

    with open(output_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            errors.append("表头为空")
            print(f"验证失败: {'; '.join(errors)}")
            return False

        for i, row in enumerate(reader, start=2):
            row_count += 1
            issue = row[0]
            if issue in seen_issues:
                errors.append(f"行{i}: 重复期号 {issue}")
            seen_issues.add(issue)

            if lottery_type == "kl8":
                if len(row) < 22:
                    errors.append(f"行{i}: 列数不足({len(row)})")
                    continue
                try:
                    nums = [int(row[j]) for j in range(2, 22)]
                    for n in nums:
                        if n < 1 or n > 80:
                            errors.append(f"行{i}: 号码{n}超出1-80范围")
                            break
                except ValueError:
                    errors.append(f"行{i}: 非数字内容")

            elif lottery_type == "dlt":
                if len(row) < 9:
                    errors.append(f"行{i}: 列数不足({len(row)})")
                    continue
                try:
                    fronts = [int(row[j]) for j in range(2, 7)]
                    backs = [int(row[j]) for j in range(7, 9)]
                    for n in fronts:
                        if n < 1 or n > 35:
                            errors.append(f"行{i}: 前区号码{n}超出1-35范围")
                            break
                    for n in backs:
                        if n < 1 or n > 12:
                            errors.append(f"行{i}: 后区号码{n}超出1-12范围")
                            break
                except ValueError:
                    errors.append(f"行{i}: 非数字内容")

            elif lottery_type == "ssq":
                if len(row) < 9:
                    errors.append(f"行{i}: 列数不足({len(row)})")
                    continue
                try:
                    reds = [int(row[j]) for j in range(2, 8)]
                    blue = int(row[8])
                    for n in reds:
                        if n < 1 or n > 33:
                            errors.append(f"行{i}: 红球{n}超出1-33范围")
                            break
                    if blue < 1 or blue > 16:
                        errors.append(f"行{i}: 蓝球{blue}超出1-16范围")
                except ValueError:
                    errors.append(f"行{i}: 非数字内容")

            if len(errors) >= 10:
                errors.append("(更多错误已省略)")
                break

    if errors:
        print(f"验证发现 {len(errors)} 个问题:")
        for e in errors[:5]:
            print(f"  - {e}")
        return False

    print(f"验证通过: {row_count} 行数据, {len(seen_issues)} 个唯一期号")
    return True


def fetch_lottery(lottery_type):
    """抓取并保存指定彩种的数据"""
    config = LOTTERY_CONFIGS[lottery_type]
    print(f"\n{'=' * 50}")
    print(f"  抓取 {config['name']} ({lottery_type})")
    print(f"{'=' * 50}")

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_path = os.path.join(base_dir, "Data", config["csv_name"])

    data = fetch_data(config["url"])
    if not data:
        return False

    # 解析
    parse_funcs = {
        "kl8": parse_kl8,
        "dlt": parse_dlt,
        "ssq": parse_ssq,
    }
    header, rows = parse_funcs[lottery_type](data)

    # 保存
    save_to_csv(header, rows, output_path)

    # 验证
    return validate_csv(output_path, lottery_type)


def main():
    parser = argparse.ArgumentParser(description="多彩种数据抓取工具")
    parser.add_argument(
        "--lottery",
        type=str,
        default="kl8",
        choices=["kl8", "dlt", "ssq", "all"],
        help="彩种: kl8/dlt/ssq/all (默认: kl8)",
    )
    args = parser.parse_args()

    if args.lottery == "all":
        targets = ["kl8", "dlt", "ssq"]
    else:
        targets = [args.lottery]

    results = {}
    for lt in targets:
        results[lt] = fetch_lottery(lt)

    print(f"\n{'=' * 50}")
    print("  抓取结果汇总")
    print(f"{'=' * 50}")
    for lt, ok in results.items():
        status = "✓ 成功" if ok else "✗ 失败"
        print(f"  {LOTTERY_CONFIGS[lt]['name']}: {status}")

    # 关键: 任一彩种抓取失败时以非零退出码结束, 让 run_daily.py 等调用方能侦测到
    # 失败 (而非误判成功后用陈旧数据重复生成昨日报表).
    if not all(results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
