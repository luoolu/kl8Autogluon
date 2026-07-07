"""E118: 抓取 17500.cn 多彩种历史开奖数据.

数据源: https://data.17500.cn/{name}_asc.txt （空格分隔, 首列期号+日期+号码...）

彩种:
  qlc  (七乐彩 7lc_asc.txt): 30 选 7 + 特别号 —— 与 KL8 同为"无放回摇球"结构
  qxc  (七星彩 7xc_asc.txt): 7 位数字 0-9
  pl3  (排列3 pl3_asc.txt): 3 位数字 0-9
  pl5  (排列5 pl5_asc.txt): 5 位数字 0-9
  ssq / dlt 使用本地 Data/ssq_data.csv、Data/dlt_data.csv（同源 17500.cn）。

输出: experiments/e118_multi_lottery/data/{name}.csv
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

BASE = Path(__file__).parent
DATA_DIR = BASE / "data"
DATA_DIR.mkdir(exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Chrome/120.0"}

SOURCES = {
    "qlc": ("7lc_asc.txt", 8),  # 7 基本 + 1 特别
    "qxc": ("7xc_asc.txt", 7),
    "pl3": ("pl3_asc.txt", 3),
    "pl5": ("pl5_asc.txt", 5),
}


def fetch_one(name: str, filename: str, n_nums: int) -> pd.DataFrame:
    url = f"https://data.17500.cn/{filename}"
    resp = requests.get(url, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    rows = []
    for line in resp.text.splitlines():
        parts = line.split()
        if len(parts) < 2 + n_nums:
            continue
        try:
            issue, date = parts[0], parts[1]
            nums = [int(x) for x in parts[2 : 2 + n_nums]]
        except ValueError:
            continue
        rows.append([issue, date] + nums)
    cols = ["issue", "date"] + [f"num_{i + 1}" for i in range(n_nums)]
    df = pd.DataFrame(rows, columns=cols)
    df["date"] = pd.to_datetime(df["date"])
    df = (
        df.sort_values("date")
        .drop_duplicates("issue", keep="last")
        .reset_index(drop=True)
    )
    return df


def main() -> None:
    for name, (filename, n_nums) in SOURCES.items():
        df = fetch_one(name, filename, n_nums)
        out = DATA_DIR / f"{name}.csv"
        df.to_csv(out, index=False)
        print(
            f"{name}: {len(df)} draws ({df['date'].min().date()} ~ {df['date'].max().date()}) -> {out}"
        )


if __name__ == "__main__":
    main()
