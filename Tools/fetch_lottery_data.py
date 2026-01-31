import urllib.request
import os
import csv

def fetch_data(url):
    """从指定的 URL 获取数据"""
    print(f"正在从 {url} 获取数据...")
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req) as response:
            data = response.read().decode('utf-8')
        return data
    except Exception as e:
        print(f"获取数据失败: {e}")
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
