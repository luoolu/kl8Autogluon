#!/usr/bin/env python3
"""
增强版预测分析报告生成器
添加了分层推荐池历史回测和模型失败分析
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Tools.prediction_analysis_v2 import main

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()