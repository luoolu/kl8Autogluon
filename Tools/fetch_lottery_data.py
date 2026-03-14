import os
import csv
import requests
import urllib3
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# 禁用 SSL 不安全请求警告
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

def fetch_data(url):
    """从指定的 URL 获取数据"""
    print(f"正在从 {url} 获取数据...")
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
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
        'http': None,
        'https': None,
    }
    
    # 尝试 HTTPS（禁用 SSL 验证和代理）
    try:
        response = session.get(url, headers=headers, timeout=30, verify=False, proxies=proxies)
        response.raise_for_status()
        response.encoding = 'utf-8'
        print("成功获取数据")
        return response.text
    except requests.exceptions.RequestException as e:
        print(f"HTTPS 请求失败: {e}")
    
    # 尝试 HTTP 作为备选
    http_url = url.replace('https://', 'http://')
    if http_url != url:
        print(f"尝试使用 HTTP 协议: {http_url}")
        try:
            response = session.get(http_url, headers=headers, timeout=30, proxies=proxies)
            response.raise_for_status()
            response.encoding = 'utf-8'
            print("使用 HTTP 协议成功获取数据")
            return response.text
        except requests.exceptions.RequestException as e:
            print(f"HTTP 请求也失败: {e}")
    
    print("所有获取方式均失败")
    return None

def save_to_csv(data, output_path):
    """将文本数据解析并保存为 CSV"""
    if not data:
        return

    lines = data.strip().split('\n')
    if not lines:
        print("没有可用的数据")
        return

    # 生成表头
    header = ['issue', 'date'] + [f'num_{i}' for i in range(1, 21)]
    # 获取第一行的列数来补全剩余表头
    if lines:
        first_line_parts = lines[0].split()
        remaining_cols = len(first_line_parts) - len(header)
        if remaining_cols > 0:
            header += [f'extra_{i}' for i in range(1, remaining_cols + 1)]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    try:
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for line in lines:
                parts = line.split()
                if parts:
                    writer.writerow(parts)
        print(f"数据已成功保存到 {output_path}")
    except Exception as e:
        print(f"保存 CSV 失败: {e}")

def validate_csv(output_path):
    """v4.8.0: 验证下载的CSV数据完整性"""
    if not os.path.exists(output_path):
        print("验证失败: 文件不存在")
        return False

    errors = []
    seen_issues = set()
    row_count = 0

    with open(output_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header or len(header) < 22:
            errors.append(f"表头列数不足: {len(header) if header else 0} (需≥22)")
            print(f"验证失败: {'; '.join(errors)}")
            return False

        for i, row in enumerate(reader, start=2):
            row_count += 1
            if len(row) < 22:
                errors.append(f"行{i}: 列数不足({len(row)})")
                continue

            issue = row[0]
            if issue in seen_issues:
                errors.append(f"行{i}: 重复期号 {issue}")
            seen_issues.add(issue)

            # 检查20个号码在1-80范围内
            try:
                nums = [int(row[j]) for j in range(2, 22)]
                for n in nums:
                    if n < 1 or n > 80:
                        errors.append(f"行{i}: 号码{n}超出1-80范围")
                        break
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


def main():
    url = "https://data.17500.cn/kl8_asc.txt"
    # 获取当前文件所在目录的父目录，以确保 Data 目录创建在项目根目录下
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(base_dir, "Data")
    output_path = os.path.join(output_dir, "kl8_data.csv")

    data = fetch_data(url)
    if data:
        save_to_csv(data, output_path)
        validate_csv(output_path)

if __name__ == "__main__":
    main()
