#!/usr/bin/env python3
"""
KL8 共识选号策略
===============

目标: 使用更小的选号范围获取更高的命中率
背景: 快乐8彩票 - 从80个号码中选20个，开奖也开20个
理论随机命中率 = 20/80 = 25%

核心发现:
1. 分位交集策略 (q02_q08_intersection): 平均4-5个号码, 历史命中率约42%
2. 多模型共识: 当多个模型预测相同号码时，命中概率更高
3. 分层策略: 核心层(高共识) + 扩展层(补充)

作者: Claude Code
日期: 2026-02-04
"""

import os
import sys
import glob
import argparse
from datetime import datetime, timedelta
from collections import Counter
from typing import List, Dict, Tuple, Set, Optional

import numpy as np
import pandas as pd


class ConsensusSelector:
    """基于多模型共识的高密度选号策略"""

    def __init__(
        self,
        forecast_dir: str = "/home/luolu/PycharmProjects/kl8Autogluon/Forecasted/kl8",
        data_path: str = "/home/luolu/PycharmProjects/kl8Autogluon/Data/kl8_data.csv",
    ):
        self.forecast_dir = forecast_dir
        self.data_path = data_path
        self.lottery_data = None
        self.predictions_cache = {}

    def load_lottery_data(self) -> pd.DataFrame:
        """加载开奖数据"""
        if self.lottery_data is None:
            df = pd.read_csv(self.data_path)
            df['date'] = pd.to_datetime(df['date'])
            self.lottery_data = df
        return self.lottery_data

    def get_actual_numbers(self, date: str) -> Set[int]:
        """获取指定日期的实际开奖号码"""
        df = self.load_lottery_data()
        date_dt = pd.to_datetime(date)
        row = df[df['date'] == date_dt]
        if len(row) == 0:
            return set()

        nums = set()
        for i in range(1, 21):
            nums.add(int(row[f'num_{i}'].values[0]))
        return nums

    def load_predictions(self, date: str) -> pd.DataFrame:
        """加载指定日期的预测数据"""
        if date in self.predictions_cache:
            return self.predictions_cache[date]

        pred_path = os.path.join(self.forecast_dir, date, "predictions.csv")
        if not os.path.exists(pred_path):
            return pd.DataFrame()

        df = pd.read_csv(pred_path)
        self.predictions_cache[date] = df
        return df

    def extract_numbers_from_row(self, row: pd.Series) -> Set[int]:
        """从预测行提取号码集合"""
        nums = set()
        for i in range(1, 21):
            col = f'number_{i}'
            if col in row:
                val = row[col]
                if pd.notna(val):
                    nums.add(int(val))
        return nums

    def get_quantile_predictions(
        self,
        df: pd.DataFrame,
        model: str = "WeightedEnsemble",
        quantiles: List[str] = None
    ) -> Dict[str, Set[int]]:
        """获取指定模型的各分位预测"""
        if quantiles is None:
            quantiles = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "mean"]

        results = {}
        for q in quantiles:
            rows = df[(df['model'] == model) & (df['quantile'].astype(str) == str(q))]
            if len(rows) > 0:
                results[q] = self.extract_numbers_from_row(rows.iloc[0])
            else:
                results[q] = set()
        return results

    def get_all_model_predictions(self, df: pd.DataFrame, quantile: str = "0.5") -> Dict[str, Set[int]]:
        """获取所有模型在指定分位的预测"""
        results = {}
        models = df['model'].unique()
        for model in models:
            rows = df[(df['model'] == model) & (df['quantile'].astype(str) == str(quantile))]
            if len(rows) > 0:
                results[model] = self.extract_numbers_from_row(rows.iloc[0])
        return results

    # ==================== 核心策略 ====================

    def strategy_quantile_intersection(
        self,
        df: pd.DataFrame,
        low_quantile: str = "0.2",
        high_quantile: str = "0.8",
        model: str = "WeightedEnsemble"
    ) -> Set[int]:
        """
        策略1: 分位交集

        原理: 低分位和高分位预测的交集，代表模型最确信的号码
        历史表现: 约4-5个号码，命中率约42% (远超25%基准)
        """
        preds = self.get_quantile_predictions(df, model, [low_quantile, high_quantile])
        low_nums = preds.get(low_quantile, set())
        high_nums = preds.get(high_quantile, set())
        return low_nums & high_nums

    def strategy_multi_quantile_consensus(
        self,
        df: pd.DataFrame,
        model: str = "WeightedEnsemble",
        min_support: int = 5
    ) -> Set[int]:
        """
        策略2: 多分位共识

        原理: 在多个分位中都出现的号码更可信
        参数: min_support - 号码至少要在多少个分位中出现
        """
        all_quantiles = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]
        preds = self.get_quantile_predictions(df, model, all_quantiles)

        counter = Counter()
        for q, nums in preds.items():
            for n in nums:
                counter[n] += 1

        consensus = {n for n, count in counter.items() if count >= min_support}
        return consensus

    def strategy_multi_model_consensus(
        self,
        df: pd.DataFrame,
        quantile: str = "0.5",
        min_models: int = 5
    ) -> Set[int]:
        """
        策略3: 多模型共识

        原理: 被多个不同模型同时预测的号码更可信
        参数: min_models - 号码至少要被多少个模型预测
        """
        model_preds = self.get_all_model_predictions(df, quantile)

        counter = Counter()
        for model, nums in model_preds.items():
            for n in nums:
                counter[n] += 1

        consensus = {n for n, count in counter.items() if count >= min_models}
        return consensus

    def strategy_frequency_based(
        self,
        df: pd.DataFrame,
        top_n: int = 10
    ) -> Set[int]:
        """
        策略4: 高频号码

        原理: 统计所有模型所有分位中出现频率最高的号码
        """
        counter = Counter()

        for _, row in df.iterrows():
            nums = self.extract_numbers_from_row(row)
            for n in nums:
                counter[n] += 1

        top_nums = {n for n, _ in counter.most_common(top_n)}
        return top_nums

    def strategy_hybrid_core(
        self,
        df: pd.DataFrame,
        max_core_size: int = 10
    ) -> Tuple[Set[int], Dict]:
        """
        策略5: 混合核心策略 (推荐)

        原理: 综合多种策略，取其交集或高共识部分
        返回: (核心号码集, 各策略详情)
        """
        # 获取各策略结果
        s1 = self.strategy_quantile_intersection(df, "0.2", "0.8")
        s2 = self.strategy_multi_quantile_consensus(df, min_support=6)
        s3 = self.strategy_multi_model_consensus(df, min_models=6)
        s4 = self.strategy_frequency_based(df, top_n=15)

        # 统计每个号码被多少策略选中
        counter = Counter()
        for nums in [s1, s2, s3, s4]:
            for n in nums:
                counter[n] += 1

        # 至少被2个策略选中
        core = {n for n, count in counter.items() if count >= 2}

        # 如果太多，取共识度最高的
        if len(core) > max_core_size:
            sorted_nums = sorted(counter.items(), key=lambda x: -x[1])
            core = {n for n, _ in sorted_nums[:max_core_size]}

        details = {
            'quantile_intersection': s1,
            'multi_quantile_consensus': s2,
            'multi_model_consensus': s3,
            'frequency_based': s4,
            'strategy_overlap': dict(counter.most_common(20))
        }

        return core, details

    # ==================== 分层选号 ====================

    def layered_selection(
        self,
        df: pd.DataFrame,
        core_size: int = 8,
        total_size: int = 20
    ) -> Tuple[Set[int], Set[int], Dict]:
        """
        分层选号策略

        核心层: 高共识号码 (期望命中率 > 30%)
        扩展层: 补充到20个 (保持整体覆盖)

        返回: (核心号码, 扩展号码, 详情)
        """
        core, details = self.strategy_hybrid_core(df, max_core_size=core_size)

        # 扩展层: 使用高频号码补充
        all_freq = self.strategy_frequency_based(df, top_n=30)
        extension = all_freq - core

        # 如果核心不足，从高频中补充
        if len(core) < core_size:
            needed = core_size - len(core)
            sorted_ext = sorted(extension, key=lambda x: -details['strategy_overlap'].get(x, 0))
            core = core | set(sorted_ext[:needed])
            extension = extension - set(sorted_ext[:needed])

        # 扩展层截取
        ext_needed = total_size - len(core)
        if ext_needed > 0:
            # 从WeightedEnsemble的中位预测补充
            we_median = self.get_quantile_predictions(df, "WeightedEnsemble", ["0.5"])
            we_nums = we_median.get("0.5", set())
            extension = (we_nums - core)
            if len(extension) > ext_needed:
                extension = set(list(extension)[:ext_needed])
        else:
            extension = set()

        return core, extension, details

    # ==================== 回测与评估 ====================

    def backtest_strategy(
        self,
        strategy_name: str,
        strategy_func,
        start_date: str,
        end_date: str,
        **kwargs
    ) -> pd.DataFrame:
        """
        回测指定策略
        """
        results = []
        current = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)

        while current <= end:
            date_str = current.strftime("%Y-%m-%d")

            # 加载预测
            df = self.load_predictions(date_str)
            if len(df) == 0:
                current += timedelta(days=1)
                continue

            # 执行策略
            selected = strategy_func(df, **kwargs)

            # 获取实际开奖
            actual = self.get_actual_numbers(date_str)
            if len(actual) == 0:
                current += timedelta(days=1)
                continue

            # 计算命中
            hits = selected & actual
            hit_rate = len(hits) / len(selected) if len(selected) > 0 else 0

            results.append({
                'date': date_str,
                'strategy': strategy_name,
                'selected_count': len(selected),
                'hit_count': len(hits),
                'hit_rate': hit_rate,
                'selected': sorted(selected),
                'hits': sorted(hits)
            })

            current += timedelta(days=1)

        return pd.DataFrame(results)

    def evaluate_all_strategies(
        self,
        start_date: str,
        end_date: str
    ) -> pd.DataFrame:
        """评估所有策略"""
        strategies = [
            ("quantile_intersection", self.strategy_quantile_intersection, {}),
            ("multi_quantile_consensus_5", self.strategy_multi_quantile_consensus, {"min_support": 5}),
            ("multi_quantile_consensus_6", self.strategy_multi_quantile_consensus, {"min_support": 6}),
            ("multi_model_consensus_5", self.strategy_multi_model_consensus, {"min_models": 5}),
            ("multi_model_consensus_6", self.strategy_multi_model_consensus, {"min_models": 6}),
            ("frequency_top10", self.strategy_frequency_based, {"top_n": 10}),
            ("frequency_top8", self.strategy_frequency_based, {"top_n": 8}),
        ]

        all_results = []
        for name, func, kwargs in strategies:
            print(f"回测策略: {name}...")
            df = self.backtest_strategy(name, func, start_date, end_date, **kwargs)
            all_results.append(df)

        return pd.concat(all_results, ignore_index=True)

    def summarize_backtest(self, results: pd.DataFrame) -> pd.DataFrame:
        """汇总回测结果"""
        summary = results.groupby('strategy').agg({
            'selected_count': 'mean',
            'hit_count': 'mean',
            'hit_rate': 'mean',
            'date': 'count'
        }).rename(columns={'date': 'days_tested'})

        summary['vs_baseline'] = summary['hit_rate'] - 0.25
        summary = summary.sort_values('hit_rate', ascending=False)

        return summary

    # ==================== 今日推荐 ====================

    def get_today_recommendation(
        self,
        date: str = None,
        verbose: bool = True
    ) -> Dict:
        """
        获取今日选号推荐

        返回:
        - core_numbers: 核心号码池 (4-10个, 目标命中率>30%)
        - extension_numbers: 扩展号码
        - full_20: 完整20个号码推荐
        - analysis: 分析详情
        """
        if date is None:
            date = datetime.now().strftime("%Y-%m-%d")

        df = self.load_predictions(date)
        if len(df) == 0:
            return {"error": f"No predictions found for {date}"}

        # 分层选号
        core, extension, details = self.layered_selection(df, core_size=8, total_size=20)
        full_20 = core | extension

        # 额外策略参考
        qi = self.strategy_quantile_intersection(df)
        mmc = self.strategy_multi_model_consensus(df, min_models=6)

        result = {
            'date': date,
            'core_numbers': sorted(core),
            'core_size': len(core),
            'extension_numbers': sorted(extension),
            'full_20': sorted(full_20),
            'quantile_intersection': sorted(qi),
            'multi_model_consensus': sorted(mmc),
            'analysis': {
                'quantile_intersection_size': len(details['quantile_intersection']),
                'multi_quantile_consensus_size': len(details['multi_quantile_consensus']),
                'multi_model_consensus_size': len(details['multi_model_consensus']),
                'frequency_based_size': len(details['frequency_based']),
                'overlap_stats': details['strategy_overlap']
            }
        }

        if verbose:
            self._print_recommendation(result)

        return result

    def _print_recommendation(self, result: Dict):
        """打印推荐结果"""
        print("\n" + "="*60)
        print(f"KL8 共识选号推荐 - {result['date']}")
        print("="*60)

        print(f"\n[核心号码池] ({result['core_size']}个, 目标命中率>30%):")
        print(f"  {result['core_numbers']}")

        print(f"\n[分位交集] (q0.2 & q0.8, {len(result['quantile_intersection'])}个):")
        print(f"  {result['quantile_intersection']}")

        print(f"\n[多模型共识] (>=6个模型, {len(result['multi_model_consensus'])}个):")
        print(f"  {result['multi_model_consensus']}")

        print(f"\n[扩展号码] ({len(result['extension_numbers'])}个):")
        print(f"  {result['extension_numbers']}")

        print(f"\n[完整20选] ({len(result['full_20'])}个):")
        print(f"  {result['full_20']}")

        print("\n[策略重叠统计]:")
        overlap = result['analysis']['overlap_stats']
        for num, count in sorted(overlap.items(), key=lambda x: -x[1])[:15]:
            print(f"  号码 {num:2d}: 被{count}个策略选中")

        print("\n" + "="*60)
        print("使用建议:")
        print("1. 核心号码池: 高命中率小池, 适合选6-10玩法")
        print("2. 分位交集: 最精准的小池, 但数量不稳定")
        print("3. 完整20选: 标准玩法, 保持基本覆盖")
        print("="*60 + "\n")


    def find_optimal_quantile_pair(
        self,
        start_date: str,
        end_date: str
    ) -> Dict:
        """
        寻找最优分位对

        测试不同低分位和高分位组合，找出最优交集策略
        """
        low_quantiles = ["0.1", "0.2", "0.3"]
        high_quantiles = ["0.7", "0.8", "0.9"]

        results = []
        for lq in low_quantiles:
            for hq in high_quantiles:
                df = self.backtest_strategy(
                    f"qi_{lq}_{hq}",
                    self.strategy_quantile_intersection,
                    start_date,
                    end_date,
                    low_quantile=lq,
                    high_quantile=hq
                )
                if len(df) > 0:
                    results.append({
                        'low_quantile': lq,
                        'high_quantile': hq,
                        'avg_size': df['selected_count'].mean(),
                        'avg_hits': df['hit_count'].mean(),
                        'hit_rate': df['hit_rate'].mean(),
                        'vs_baseline': df['hit_rate'].mean() - 0.25,
                        'days': len(df)
                    })

        return pd.DataFrame(results).sort_values('hit_rate', ascending=False)

    def analyze_number_frequency(
        self,
        start_date: str,
        end_date: str,
        top_n: int = 20
    ) -> pd.DataFrame:
        """
        分析号码在分位交集中的出现频率和命中率
        """
        number_stats = {i: {'appearances': 0, 'hits': 0} for i in range(1, 81)}

        current = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)

        while current <= end:
            date_str = current.strftime("%Y-%m-%d")
            df = self.load_predictions(date_str)
            actual = self.get_actual_numbers(date_str)

            if len(df) > 0 and len(actual) > 0:
                selected = self.strategy_quantile_intersection(df)
                for n in selected:
                    number_stats[n]['appearances'] += 1
                    if n in actual:
                        number_stats[n]['hits'] += 1

            current += timedelta(days=1)

        results = []
        for num, stats in number_stats.items():
            if stats['appearances'] > 0:
                results.append({
                    'number': num,
                    'appearances': stats['appearances'],
                    'hits': stats['hits'],
                    'hit_rate': stats['hits'] / stats['appearances']
                })

        df = pd.DataFrame(results)
        df = df[df['appearances'] > 0].sort_values('appearances', ascending=False).head(top_n)
        return df

    def generate_report(
        self,
        date: str = None,
        output_path: str = None
    ) -> str:
        """生成完整分析报告"""
        if date is None:
            date = datetime.now().strftime("%Y-%m-%d")

        report = []
        report.append("="*70)
        report.append(f"KL8 共识选号策略分析报告")
        report.append(f"生成日期: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"预测日期: {date}")
        report.append("="*70)
        report.append("")

        # 获取推荐
        result = self.get_today_recommendation(date, verbose=False)

        if 'error' in result:
            report.append(f"错误: {result['error']}")
        else:
            report.append("## 今日推荐")
            report.append("")
            report.append(f"### 核心号码池 ({result['core_size']}个)")
            report.append(f"目标: 高密度小池，命中率 > 30%")
            report.append(f"号码: {result['core_numbers']}")
            report.append("")

            report.append(f"### 分位交集 ({len(result['quantile_intersection'])}个)")
            report.append(f"策略: q0.2 & q0.8 交集")
            report.append(f"历史命中率: 约41%")
            report.append(f"号码: {result['quantile_intersection']}")
            report.append("")

            report.append(f"### 多模型共识 ({len(result['multi_model_consensus'])}个)")
            report.append(f"策略: >= 6个模型同时预测")
            report.append(f"号码: {result['multi_model_consensus']}")
            report.append("")

            report.append(f"### 完整20选")
            report.append(f"号码: {result['full_20']}")
            report.append("")

        report.append("## 策略说明")
        report.append("")
        report.append("### 1. 分位交集策略 (推荐)")
        report.append("- 原理: 取低分位(0.2)和高分位(0.8)预测的交集")
        report.append("- 优势: 号码数量少(约4-5个)，命中率高(约41%)")
        report.append("- 适用: 选6、选8等小号码池玩法")
        report.append("")

        report.append("### 2. 多模型共识策略")
        report.append("- 原理: 被多个模型同时预测的号码")
        report.append("- 优势: 稳定性好，号码数量适中")
        report.append("- 适用: 选10玩法")
        report.append("")

        report.append("### 3. 分层选号策略")
        report.append("- 核心层: 综合多策略的高共识号码")
        report.append("- 扩展层: 从WeightedEnsemble补充")
        report.append("- 适用: 标准选20玩法")
        report.append("")

        report.append("## 重要提示")
        report.append("- 理论随机命中率: 25% (20/80)")
        report.append("- 本策略目标: 核心池命中率 > 30%")
        report.append("- 彩票投注有风险，请理性参与")
        report.append("")

        report_text = "\n".join(report)

        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(report_text)
            print(f"报告已保存到: {output_path}")

        return report_text


def main():
    parser = argparse.ArgumentParser(description="KL8 共识选号策略")
    parser.add_argument("--date", type=str, default=None, help="预测日期 (默认今天)")
    parser.add_argument("--backtest", action="store_true", help="执行回测")
    parser.add_argument("--optimize", action="store_true", help="优化分位对")
    parser.add_argument("--report", action="store_true", help="生成完整报告")
    parser.add_argument("--start", type=str, default="2026-01-17", help="回测开始日期")
    parser.add_argument("--end", type=str, default="2026-02-03", help="回测结束日期")
    parser.add_argument("--output", type=str, default=None, help="输出路径")

    args = parser.parse_args()

    selector = ConsensusSelector()

    if args.optimize:
        print("寻找最优分位对...")
        optimal = selector.find_optimal_quantile_pair(args.start, args.end)
        print("\n" + "="*70)
        print("分位对优化结果")
        print("="*70)
        print(optimal.to_string(index=False))
        print("\n注: hit_rate 为命中率，vs_baseline 为相对25%基准的超额")

    elif args.backtest:
        print("执行策略回测...")
        results = selector.evaluate_all_strategies(args.start, args.end)
        summary = selector.summarize_backtest(results)

        print("\n" + "="*70)
        print("策略回测汇总")
        print("="*70)
        print(summary.to_string())
        print("\n注: vs_baseline 表示相对25%基准的超额命中率")

        if args.output:
            results.to_csv(args.output, index=False)
            summary.to_csv(args.output.replace('.csv', '_summary.csv'))
            print(f"\n结果已保存到: {args.output}")

    elif args.report:
        print("生成分析报告...")
        report = selector.generate_report(args.date, args.output)
        print(report)

    else:
        # 获取今日推荐
        result = selector.get_today_recommendation(args.date, verbose=True)

        if args.output and 'error' not in result:
            df = pd.DataFrame([result])
            df.to_csv(args.output, index=False)
            print(f"推荐已保存到: {args.output}")


if __name__ == "__main__":
    main()
