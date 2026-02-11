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

def main():
    url = "https://data.17500.cn/kl8_asc.txt"
    # 获取当前文件所在目录的父目录，以确保 Data 目录创建在项目根目录下
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(base_dir, "Data")
    output_path = os.path.join(output_dir, "kl8_data.csv")
    
    data = fetch_data(url)
    if data:
        save_to_csv(data, output_path)

if __name__ == "__main__":
    main()
