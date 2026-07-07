"""E117: 抓取 17500.cn（图感觉）快乐8历史开奖出球顺序数据.

数据源: https://tb.tuganjue.com/api/kl8/getTbList?action=cqzs
返回 JSON 中 cqzs.winnum 为 20 个号码的真实出球顺序（"*" 前缀为图表标记, 需剥离）。

输出: experiments/e117_draw_order/draw_order.csv
列: issue, kjdate, pos_1..pos_20（出球顺序）, sorted_nums（升序集合, 便于校验）
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import requests

API = "https://tb.tuganjue.com/api/kl8/getTbList"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    ),
    "Referer": "https://tb.tuganjue.com/tgj-kl8-cqzs.html",
    "X-Requested-With": "XMLHttpRequest",
}
OUT = Path(__file__).parent / "draw_order.csv"
LIMIT = 300


def fetch_page(page: int, limit: int = LIMIT) -> dict:
    params = {
        "action": "cqzs",
        "page": page,
        "limit": limit,
        "orderby": "asc",
        "start_issue": 0,
        "end_issue": 0,
        "week": "all",
    }
    resp = requests.get(API, params=params, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return resp.json()


def parse_rows(payload: dict) -> list[dict]:
    rows = []
    for item in payload.get("data", {}).get("data", []):
        cqzs = item.get("cqzs") or {}
        order = [n.lstrip("*") for n in cqzs.get("winnum", [])]
        if len(order) != 20:
            continue
        nums = [int(n) for n in order]
        rows.append(
            {
                "issue": item["issue"],
                "kjdate": item.get("kjdate", ""),
                **{f"pos_{i + 1}": nums[i] for i in range(20)},
                "sorted_nums": " ".join(f"{n:02d}" for n in sorted(nums)),
            }
        )
    return rows


def main() -> None:
    all_rows: dict[int, dict] = {}
    page = 1
    while True:
        payload = fetch_page(page)
        rows = parse_rows(payload)
        if not rows:
            break
        for r in rows:
            all_rows[r["issue"]] = r
        total = payload.get("data", {}).get("total") or payload.get("count")
        print(f"page {page}: +{len(rows)} rows (cum {len(all_rows)}, total={total})")
        if len(rows) < LIMIT:
            break
        page += 1
        time.sleep(1.0)

    rows_sorted = [all_rows[k] for k in sorted(all_rows)]
    fieldnames = list(rows_sorted[0].keys())
    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_sorted)
    print(f"saved {len(rows_sorted)} draws -> {OUT}")


if __name__ == "__main__":
    main()
