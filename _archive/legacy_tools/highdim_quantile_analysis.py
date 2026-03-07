#!/usr/bin/env python3
"""
高维分位向量分析脚本
将WeightedEnsemble的9个分位预测(每个20个号码)编码为高维空间中的向量，
进行降维、聚类、流形分析、信息论分析、时序轨迹分析等。

分析维度：
1. 二进制编码：每分位→80维二进制向量，9分位→720维特征
2. PCA降维与主成分分析
3. SVD分解与奇异值谱分析
4. 时序轨迹分析（速度、加速度、曲率）
5. 聚类分析（K-Means, 层次聚类）
6. 信息论分析（熵、互信息、KL散度）
7. 与命中率的关联分析
8. 分位间几何关系分析
9. 号码热力学分析（频率稳定性）
"""

import sys
import json
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from collections import Counter, defaultdict
from scipy import stats
from scipy.spatial.distance import cosine, pdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, mutual_info_score
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path("/home/luolu/PycharmProjects/kl8Autogluon")
FORECASTED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
TOTAL_NUMBERS = 80
WINNING_COUNT = 20
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def load_lottery_data():
    """加载开奖数据"""
    df = pd.read_csv(DATA_FILE)
    df['date'] = pd.to_datetime(df['date'])
    num_cols = [f'num_{i}' for i in range(1, 21)]
    df['winning_numbers'] = df[num_cols].apply(
        lambda row: set(int(x) for x in row), axis=1
    )
    return df[['date', 'winning_numbers']]


def load_weighted_ensemble_predictions(start_date, end_date):
    """加载WeightedEnsemble的所有分位预测"""
    results = {}
    current = datetime.strptime(start_date, '%Y-%m-%d')
    end = datetime.strptime(end_date, '%Y-%m-%d')

    while current <= end:
        date_str = current.strftime('%Y-%m-%d')
        pred_file = FORECASTED_DIR / date_str / 'predictions.csv'

        if pred_file.exists():
            df = pd.read_csv(pred_file)
            we_df = df[(df['model'] == 'WeightedEnsemble') &
                       (df['quantile'] != 'mean')]

            if not we_df.empty:
                date_preds = {}
                num_cols = [f'number_{i}' for i in range(1, 21)]
                for _, row in we_df.iterrows():
                    q = float(row['quantile'])
                    numbers = set(int(x) for x in row[num_cols] if pd.notna(x) and 1 <= x <= 80)
                    date_preds[q] = sorted(numbers)
                if len(date_preds) == 9:
                    results[date_str] = date_preds

        current += timedelta(days=1)

    return results


def load_all_models_predictions(start_date, end_date):
    """加载全部模型的q=0.5预测数据（不仅WeightedEnsemble）
    返回 {date_str: {model_name: set_of_20_numbers}}
    """
    results = {}
    current = datetime.strptime(start_date, '%Y-%m-%d')
    end = datetime.strptime(end_date, '%Y-%m-%d')

    while current <= end:
        date_str = current.strftime('%Y-%m-%d')
        pred_file = FORECASTED_DIR / date_str / 'predictions.csv'

        if pred_file.exists():
            df = pd.read_csv(pred_file)
            # 只取q=0.5的预测（median）
            q05_df = df[df['quantile'] == '0.5']
            if q05_df.empty:
                q05_df = df[df['quantile'].astype(str) == '0.5']

            if not q05_df.empty:
                date_preds = {}
                num_cols = [f'number_{i}' for i in range(1, 21)]
                for _, row in q05_df.iterrows():
                    model = row['model']
                    if model == 'WeightedEnsemble':
                        continue  # WeightedEnsemble已在S1中使用，避免重复
                    numbers = set(int(x) for x in row[num_cols]
                                  if pd.notna(x) and 1 <= x <= 80)
                    if len(numbers) == 20:
                        date_preds[model] = numbers
                if date_preds:
                    results[date_str] = date_preds

        current += timedelta(days=1)

    return results


def numbers_to_binary(numbers, total=TOTAL_NUMBERS):
    """将号码集合编码为80维二进制向量"""
    vec = np.zeros(total, dtype=int)
    for n in numbers:
        if 1 <= n <= total:
            vec[n - 1] = 1
    return vec


def build_feature_matrices(predictions):
    """
    构建特征矩阵:
    - binary_per_quantile: {date: {quantile: 80-dim binary vector}}
    - flat_features: {date: 720-dim concatenated vector}
    - quantile_matrix: {date: 9x80 matrix}
    """
    dates = sorted(predictions.keys())
    binary_per_quantile = {}
    flat_features = {}
    quantile_matrices = {}

    for date in dates:
        preds = predictions[date]
        bq = {}
        rows = []
        for q in QUANTILES:
            bvec = numbers_to_binary(preds[q])
            bq[q] = bvec
            rows.append(bvec)
        binary_per_quantile[date] = bq
        quantile_matrices[date] = np.array(rows)  # 9x80
        flat_features[date] = np.concatenate(rows)  # 720-dim

    return dates, binary_per_quantile, flat_features, quantile_matrices


def analysis_pca(dates, flat_features):
    """PCA降维分析"""
    X = np.array([flat_features[d] for d in dates])
    pca = PCA(n_components=min(len(dates) - 1, 20))
    X_pca = pca.fit_transform(X)

    cumvar = np.cumsum(pca.explained_variance_ratio_)
    n90 = int(np.argmax(cumvar >= 0.90)) + 1 if np.any(cumvar >= 0.90) else len(cumvar)
    n95 = int(np.argmax(cumvar >= 0.95)) + 1 if np.any(cumvar >= 0.95) else len(cumvar)
    results = {
        'explained_variance_ratio': pca.explained_variance_ratio_.tolist(),
        'cumulative_variance': cumvar.tolist(),
        'n_components_90pct': n90,
        'n_components_95pct': n95,
        'pc_coordinates': {d: X_pca[i, :5].tolist() for i, d in enumerate(dates)},
    }

    # 分析主成分的含义：哪些号码在PC1/PC2上权重最大
    components = pca.components_[:3]  # 前3个主成分
    pc_interpretations = []
    for pc_idx, comp in enumerate(components):
        # 将720维分解回9x80，找到每个号码在所有分位上的总贡献
        comp_reshaped = comp.reshape(9, 80)
        number_importance = np.abs(comp_reshaped).sum(axis=0)  # 每个号码的重要性
        top_numbers = np.argsort(number_importance)[-10:][::-1] + 1  # top-10号码
        pc_interpretations.append({
            'pc': pc_idx + 1,
            'top_numbers': top_numbers.tolist(),
            'top_weights': number_importance[top_numbers - 1].tolist(),
            'quantile_variance': np.var(comp_reshaped, axis=1).tolist(),
        })
    results['pc_interpretations'] = pc_interpretations

    return results, X_pca, pca


def analysis_svd_per_date(dates, quantile_matrices):
    """每天的9x80矩阵进行SVD分解，分析奇异值谱"""
    svd_results = {}
    for date in dates:
        mat = quantile_matrices[date].astype(float)
        U, s, Vt = np.linalg.svd(mat, full_matrices=False)
        # 有效秩（奇异值>最大奇异值的10%）
        effective_rank = np.sum(s > s[0] * 0.1)
        # 奇异值集中度（top-1占比）
        concentration = s[0] / s.sum() if s.sum() > 0 else 0
        # 条件数
        cond_number = s[0] / s[-1] if s[-1] > 0 else float('inf')
        svd_results[date] = {
            'singular_values': s.tolist(),
            'effective_rank': int(effective_rank),
            'concentration': float(concentration),
            'condition_number': float(cond_number),
        }

    # 奇异值谱的时序变化
    ranks = [svd_results[d]['effective_rank'] for d in dates]
    concentrations = [svd_results[d]['concentration'] for d in dates]

    return {
        'per_date': svd_results,
        'avg_effective_rank': float(np.mean(ranks)),
        'std_effective_rank': float(np.std(ranks)),
        'avg_concentration': float(np.mean(concentrations)),
        'rank_trend': float(np.polyfit(range(len(ranks)), ranks, 1)[0]),
    }


def analysis_trajectory(dates, X_pca):
    """PCA空间中的时序轨迹分析"""
    # 使用前3个主成分
    coords = X_pca[:, :3]
    n = len(dates)

    # 步长（速度）
    velocities = np.linalg.norm(np.diff(coords, axis=0), axis=1)
    # 加速度
    accelerations = np.diff(velocities)
    # 曲率（方向变化率）
    if n >= 3:
        v_vectors = np.diff(coords, axis=0)
        curvatures = []
        for i in range(len(v_vectors) - 1):
            v1 = v_vectors[i]
            v2 = v_vectors[i + 1]
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10)
            cos_angle = np.clip(cos_angle, -1, 1)
            curvatures.append(float(np.arccos(cos_angle)))
        curvatures = np.array(curvatures)
    else:
        curvatures = np.array([])

    # 回归趋势检测（在PC1上）
    pc1_values = coords[:, 0]
    slope, intercept, r_value, p_value, std_err = stats.linregress(range(n), pc1_values)

    # 总路径长度 vs 位移
    total_path = float(np.sum(velocities))
    displacement = float(np.linalg.norm(coords[-1] - coords[0]))
    tortuosity = total_path / (displacement + 1e-10)  # 曲折度 >1越弯曲

    # 回归中心距离
    centroid = coords.mean(axis=0)
    distances_to_center = np.linalg.norm(coords - centroid, axis=1)

    return {
        'avg_velocity': float(np.mean(velocities)),
        'std_velocity': float(np.std(velocities)),
        'max_velocity_date': dates[np.argmax(velocities) + 1],
        'min_velocity_date': dates[np.argmin(velocities) + 1],
        'avg_curvature': float(np.mean(curvatures)) if len(curvatures) > 0 else 0,
        'tortuosity': float(tortuosity),
        'total_path_length': total_path,
        'displacement': displacement,
        'pc1_slope': float(slope),
        'pc1_r_squared': float(r_value ** 2),
        'pc1_p_value': float(p_value),
        'avg_distance_to_center': float(np.mean(distances_to_center)),
        'max_distance_date': dates[np.argmax(distances_to_center)],
        'velocity_by_date': {dates[i + 1]: float(velocities[i]) for i in range(len(velocities))},
        'distance_to_center_by_date': {dates[i]: float(distances_to_center[i]) for i in range(n)},
    }


def analysis_clustering(dates, X_pca, flat_features):
    """聚类分析"""
    X = np.array([flat_features[d] for d in dates])

    # 最优K搜索
    silhouettes = {}
    for k in range(2, min(8, len(dates))):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X)
        sil = silhouette_score(X, labels, metric='hamming')
        silhouettes[k] = float(sil)

    best_k = max(silhouettes, key=silhouettes.get)
    km = KMeans(n_clusters=best_k, n_init=10, random_state=42)
    labels = km.fit_predict(X)

    clusters = defaultdict(list)
    for i, d in enumerate(dates):
        clusters[int(labels[i])].append(d)

    # 层次聚类（使用Hamming距离）
    dist_matrix = pdist(X, metric='hamming')
    linkage_matrix = linkage(dist_matrix, method='ward')

    # 时间连续性：同一簇中日期是否连续
    temporal_coherence = {}
    for c, c_dates in clusters.items():
        c_dates_sorted = sorted(c_dates)
        if len(c_dates_sorted) > 1:
            gaps = []
            for j in range(1, len(c_dates_sorted)):
                d1 = datetime.strptime(c_dates_sorted[j - 1], '%Y-%m-%d')
                d2 = datetime.strptime(c_dates_sorted[j], '%Y-%m-%d')
                gaps.append((d2 - d1).days)
            temporal_coherence[c] = {
                'avg_gap': float(np.mean(gaps)),
                'max_gap': int(max(gaps)),
                'is_contiguous': all(g == 1 for g in gaps),
            }

    return {
        'optimal_k': best_k,
        'silhouette_scores': silhouettes,
        'best_silhouette': float(silhouettes[best_k]),
        'clusters': dict(clusters),
        'temporal_coherence': temporal_coherence,
    }


def analysis_information_theory(dates, binary_per_quantile, quantile_matrices):
    """信息论分析"""
    results = {}

    # 每天每分位的熵
    entropy_by_date = {}
    for date in dates:
        mat = quantile_matrices[date]
        # 每个号码在9个分位中被选中的频率
        freq = mat.sum(axis=0) / 9.0  # 每个号码的选中概率
        # Shannon熵（以bit计）
        freq_nonzero = freq[freq > 0]
        freq_complement = 1 - freq_nonzero
        freq_complement = freq_complement[freq_complement > 0]
        entropy = -np.sum(freq_nonzero * np.log2(freq_nonzero)) - np.sum(
            freq_complement * np.log2(freq_complement)) if len(freq_nonzero) > 0 else 0
        # 号码多样性
        n_unique = np.sum(freq > 0)
        n_consensus = np.sum(freq >= 7 / 9)  # 7+/9分位都选中的号码
        n_rare = np.sum((freq > 0) & (freq <= 2 / 9))  # 仅1-2个分位选中

        entropy_by_date[date] = {
            'entropy': float(entropy),
            'n_unique_numbers': int(n_unique),
            'n_consensus': int(n_consensus),
            'n_rare': int(n_rare),
            'diversity_ratio': float(n_unique / TOTAL_NUMBERS),
        }

    # 分位间互信息
    mi_matrix = np.zeros((9, 9))
    for date in dates:
        for i, q1 in enumerate(QUANTILES):
            for j, q2 in enumerate(QUANTILES):
                if i < j:
                    v1 = binary_per_quantile[date][q1]
                    v2 = binary_per_quantile[date][q2]
                    mi = mutual_info_score(v1, v2)
                    mi_matrix[i, j] += mi
                    mi_matrix[j, i] += mi
    mi_matrix /= len(dates)

    # KL散度：每天的号码分布 vs 均匀分布
    kl_divergences = {}
    for date in dates:
        mat = quantile_matrices[date]
        freq = mat.sum(axis=0) / 9.0
        # 归一化为概率分布
        freq_sum = freq.sum()
        if freq_sum > 0:
            p = freq / freq_sum
            q_uniform = np.ones(TOTAL_NUMBERS) / TOTAL_NUMBERS
            # KL(p||q)
            kl = float(np.sum(p[p > 0] * np.log(p[p > 0] / q_uniform[p > 0])))
        else:
            kl = 0
        kl_divergences[date] = kl

    results['entropy_by_date'] = entropy_by_date
    results['avg_entropy'] = float(np.mean([v['entropy'] for v in entropy_by_date.values()]))
    results['mi_matrix'] = mi_matrix.tolist()
    results['avg_kl_divergence'] = float(np.mean(list(kl_divergences.values())))
    results['kl_by_date'] = kl_divergences

    # 熵与多样性的时间趋势
    entropies = [entropy_by_date[d]['entropy'] for d in dates]
    diversities = [entropy_by_date[d]['n_unique_numbers'] for d in dates]
    slope_e, _, r_e, p_e, _ = stats.linregress(range(len(dates)), entropies)
    slope_d, _, r_d, p_d, _ = stats.linregress(range(len(dates)), diversities)
    results['entropy_trend'] = {'slope': float(slope_e), 'r_squared': float(r_e ** 2), 'p_value': float(p_e)}
    results['diversity_trend'] = {'slope': float(slope_d), 'r_squared': float(r_d ** 2), 'p_value': float(p_d)}

    return results


def analysis_quantile_geometry(dates, binary_per_quantile, quantile_matrices):
    """分位间的几何关系分析"""
    # 平均Jaccard距离矩阵
    jaccard_matrix = np.zeros((9, 9))
    cosine_matrix = np.zeros((9, 9))

    for date in dates:
        for i, q1 in enumerate(QUANTILES):
            for j, q2 in enumerate(QUANTILES):
                v1 = binary_per_quantile[date][q1]
                v2 = binary_per_quantile[date][q2]
                # Jaccard similarity
                intersection = np.sum(v1 & v2)
                union = np.sum(v1 | v2)
                jaccard_matrix[i, j] += intersection / union if union > 0 else 0
                # Cosine similarity
                cos_sim = 1 - cosine(v1, v2) if np.any(v1) and np.any(v2) else 0
                cosine_matrix[i, j] += cos_sim

    jaccard_matrix /= len(dates)
    cosine_matrix /= len(dates)

    # 分位嵌入空间分析（对每天的9x80矩阵做PCA）
    all_quantile_coords = {q: [] for q in QUANTILES}
    for date in dates:
        mat = quantile_matrices[date].astype(float)
        if mat.shape[0] >= 3:
            pca_q = PCA(n_components=3)
            coords = pca_q.fit_transform(mat)
            for i, q in enumerate(QUANTILES):
                all_quantile_coords[q].append(coords[i])

    # 分位在嵌入空间中的位置稳定性
    quantile_stability = {}
    for q in QUANTILES:
        coords = np.array(all_quantile_coords[q])
        if len(coords) > 1:
            centroid = coords.mean(axis=0)
            spread = np.mean(np.linalg.norm(coords - centroid, axis=1))
            quantile_stability[str(q)] = {
                'spread': float(spread),
                'centroid_std': float(np.std(coords, axis=0).mean()),
            }

    # 分位"跨度"：从q=0.1到q=0.9的Hamming距离
    quantile_span = []
    for date in dates:
        v_low = binary_per_quantile[date][0.1]
        v_high = binary_per_quantile[date][0.9]
        hamming_dist = np.sum(v_low != v_high) / TOTAL_NUMBERS
        quantile_span.append(float(hamming_dist))

    return {
        'jaccard_matrix': jaccard_matrix.tolist(),
        'cosine_matrix': cosine_matrix.tolist(),
        'quantile_stability': quantile_stability,
        'avg_quantile_span': float(np.mean(quantile_span)),
        'std_quantile_span': float(np.std(quantile_span)),
        'span_trend': float(np.polyfit(range(len(quantile_span)), quantile_span, 1)[0]),
    }


def analysis_hitrate_correlation(dates, flat_features, quantile_matrices,
                                  binary_per_quantile, predictions, lottery_df):
    """高维特征与命中率的关联分析"""
    # 计算每天的命中率
    hit_rates = {}
    for date in dates:
        date_dt = pd.to_datetime(date)
        lottery_row = lottery_df[lottery_df['date'] == date_dt]
        if lottery_row.empty:
            continue
        actual = lottery_row.iloc[0]['winning_numbers']

        # WeightedEnsemble 0.5分位（中位数）的命中率
        preds_05 = set(predictions[date][0.5])
        preds_05_valid = {x for x in preds_05 if 1 <= x <= 80}
        hits = len(preds_05_valid & actual)
        hit_rates[date] = hits / len(preds_05_valid) if preds_05_valid else 0

    valid_dates = [d for d in dates if d in hit_rates]
    if len(valid_dates) < 5:
        return {'error': 'insufficient data'}

    hr_values = np.array([hit_rates[d] for d in valid_dates])

    # 1. 熵与命中率的相关性
    entropies = []
    for d in valid_dates:
        mat = quantile_matrices[d]
        freq = mat.sum(axis=0) / 9.0
        n_unique = np.sum(freq > 0)
        entropies.append(n_unique)
    corr_entropy, p_entropy = stats.pearsonr(entropies, hr_values)

    # 2. 奇异值集中度与命中率
    concentrations = []
    for d in valid_dates:
        mat = quantile_matrices[d].astype(float)
        s = np.linalg.svd(mat, compute_uv=False)
        concentrations.append(s[0] / s.sum())
    corr_conc, p_conc = stats.pearsonr(concentrations, hr_values)

    # 3. PCA空间中的位置与命中率
    X = np.array([flat_features[d] for d in valid_dates])
    pca = PCA(n_components=5)
    X_pca = pca.fit_transform(X)
    pc_correlations = []
    for pc_i in range(min(5, X_pca.shape[1])):
        corr, p = stats.pearsonr(X_pca[:, pc_i], hr_values)
        pc_correlations.append({
            'pc': pc_i + 1,
            'correlation': float(corr),
            'p_value': float(p),
        })

    # 4. 分位共识度与命中率
    consensus_scores = []
    for d in valid_dates:
        mat = quantile_matrices[d]
        freq = mat.sum(axis=0) / 9.0
        consensus = np.mean(freq[freq > 0])  # 平均选中频率
        consensus_scores.append(consensus)
    corr_consensus, p_consensus = stats.pearsonr(consensus_scores, hr_values)

    # 5. 前一天到当天的速度与命中率
    velocities = []
    hr_vel = []
    for i in range(1, len(valid_dates)):
        v1 = flat_features[valid_dates[i - 1]]
        v2 = flat_features[valid_dates[i]]
        vel = float(np.sum(v1 != v2)) / len(v1)  # Hamming距离
        velocities.append(vel)
        hr_vel.append(hr_values[i])
    corr_vel, p_vel = stats.pearsonr(velocities, hr_vel) if len(velocities) >= 3 else (0, 1)

    # 6. 号码的"新鲜度"与命中率（当天预测中有多少是前一天没有的）
    freshness = []
    hr_fresh = []
    for i in range(1, len(valid_dates)):
        prev_all = set()
        curr_all = set()
        for q in QUANTILES:
            prev_all.update(predictions[valid_dates[i - 1]][q])
            curr_all.update(predictions[valid_dates[i]][q])
        new_numbers = curr_all - prev_all
        freshness.append(len(new_numbers) / len(curr_all) if curr_all else 0)
        hr_fresh.append(hr_values[i])
    corr_fresh, p_fresh = stats.pearsonr(freshness, hr_fresh) if len(freshness) >= 3 else (0, 1)

    # 7. 各分位命中率全景
    quantile_hitrates = {str(q): [] for q in QUANTILES}
    for d in valid_dates:
        date_dt = pd.to_datetime(d)
        lottery_row = lottery_df[lottery_df['date'] == date_dt]
        if lottery_row.empty:
            continue
        actual = lottery_row.iloc[0]['winning_numbers']
        for q in QUANTILES:
            preds = {x for x in predictions[d][q] if 1 <= x <= 80}
            hits = len(preds & actual)
            quantile_hitrates[str(q)].append(hits / len(preds) if preds else 0)

    avg_q_hr = {q: float(np.mean(hrs)) for q, hrs in quantile_hitrates.items() if hrs}

    return {
        'entropy_vs_hitrate': {'correlation': float(corr_entropy), 'p_value': float(p_entropy)},
        'concentration_vs_hitrate': {'correlation': float(corr_conc), 'p_value': float(p_conc)},
        'pc_correlations': pc_correlations,
        'consensus_vs_hitrate': {'correlation': float(corr_consensus), 'p_value': float(p_consensus)},
        'velocity_vs_hitrate': {'correlation': float(corr_vel), 'p_value': float(p_vel)},
        'freshness_vs_hitrate': {'correlation': float(corr_fresh), 'p_value': float(p_fresh)},
        'quantile_avg_hitrates': avg_q_hr,
        'overall_avg_hitrate': float(np.mean(hr_values)),
    }


def analysis_number_thermodynamics(dates, binary_per_quantile, quantile_matrices):
    """号码'热力学'分析 —— 把号码视为粒子，研究其在分位空间的行为"""
    n_dates = len(dates)

    # 每个号码在每天被多少个分位选中
    number_activity = np.zeros((n_dates, TOTAL_NUMBERS))
    for i, date in enumerate(dates):
        mat = quantile_matrices[date]
        number_activity[i] = mat.sum(axis=0)  # 0-9

    # "温度" - 号码活跃度的波动
    number_volatility = np.std(number_activity, axis=0)
    number_mean_activity = np.mean(number_activity, axis=0)

    # 号码分类（基于均值+标准差）
    mean_act = np.mean(number_mean_activity)
    std_act = np.std(number_mean_activity)
    hot_numbers = np.where(number_mean_activity >= mean_act + std_act)[0] + 1
    warm_numbers = np.where((number_mean_activity >= mean_act) &
                            (number_mean_activity < mean_act + std_act))[0] + 1
    cold_numbers = np.where((number_mean_activity > 0) &
                            (number_mean_activity < mean_act - std_act))[0] + 1
    frozen_numbers = np.where(number_mean_activity == 0)[0] + 1

    # 号码的"相变"——活跃度突变检测
    phase_transitions = {}
    for num in range(TOTAL_NUMBERS):
        activity = number_activity[:, num]
        # 检测大幅变化（前后差异>=4）
        diffs = np.diff(activity)
        big_changes = np.where(np.abs(diffs) >= 4)[0]
        if len(big_changes) > 0:
            phase_transitions[num + 1] = [
                {'date': dates[idx + 1], 'change': int(diffs[idx]),
                 'from': int(activity[idx]), 'to': int(activity[idx + 1])}
                for idx in big_changes
            ]

    # 号码对的共现分析
    cooccurrence = np.zeros((TOTAL_NUMBERS, TOTAL_NUMBERS))
    for date in dates:
        mat = quantile_matrices[date]
        # 在任意分位中都出现的号码
        present = mat.sum(axis=0) > 0
        for i in range(TOTAL_NUMBERS):
            for j in range(i + 1, TOTAL_NUMBERS):
                if present[i] and present[j]:
                    cooccurrence[i, j] += 1
                    cooccurrence[j, i] += 1
    cooccurrence /= n_dates

    # top-20号码对
    pairs = []
    for i in range(TOTAL_NUMBERS):
        for j in range(i + 1, TOTAL_NUMBERS):
            pairs.append((i + 1, j + 1, float(cooccurrence[i, j])))
    pairs.sort(key=lambda x: x[2], reverse=True)
    top_pairs = pairs[:20]

    # 号码"引力"——高频号码倾向于聚在一起吗？
    hot_set = set(hot_numbers.tolist())
    hot_pair_freq = np.mean([p[2] for p in pairs if p[0] in hot_set and p[1] in hot_set]) if hot_set else 0
    all_pair_freq = np.mean([p[2] for p in pairs])

    return {
        'hot_numbers': hot_numbers.tolist(),
        'warm_numbers': warm_numbers.tolist(),
        'cold_numbers': cold_numbers.tolist(),
        'frozen_numbers': frozen_numbers.tolist(),
        'number_volatility_top10': sorted(
            [(int(i + 1), float(number_volatility[i])) for i in range(TOTAL_NUMBERS)],
            key=lambda x: x[1], reverse=True
        )[:10],
        'phase_transitions': {str(k): v for k, v in phase_transitions.items()},
        'top_cooccurrence_pairs': [(p[0], p[1], round(p[2], 3)) for p in top_pairs],
        'hot_pair_gravity': float(hot_pair_freq),
        'all_pair_avg': float(all_pair_freq),
        'gravity_ratio': float(hot_pair_freq / all_pair_freq) if all_pair_freq > 0 else 0,
    }


def analysis_regime_detection(dates, X_pca, flat_features):
    """体制转换检测 - 检测预测模式的结构性变化"""
    n = len(dates)

    # 使用滑动窗口检测变点
    window = 7
    if n < 2 * window:
        return {'error': 'insufficient data for regime detection'}

    change_scores = []
    for i in range(window, n - window):
        left = np.array([flat_features[dates[j]] for j in range(i - window, i)])
        right = np.array([flat_features[dates[j]] for j in range(i, i + window)])

        # 两窗口的平均向量距离
        left_mean = left.mean(axis=0)
        right_mean = right.mean(axis=0)
        dist = np.sum(left_mean != right_mean) / len(left_mean)
        change_scores.append((dates[i], float(dist)))

    # 找变点（局部最大值 > 均值+1.5标准差）
    scores = np.array([s[1] for s in change_scores])
    threshold = np.mean(scores) + 1.5 * np.std(scores)
    change_points = [change_scores[i] for i in range(len(scores)) if scores[i] > threshold]

    # 基于变点分割时间段
    regimes = []
    cp_dates = [cp[0] for cp in change_points]
    boundaries = [dates[0]] + cp_dates + [dates[-1]]
    for i in range(len(boundaries) - 1):
        regime_dates = [d for d in dates if boundaries[i] <= d <= boundaries[i + 1]]
        if regime_dates:
            regime_features = np.array([flat_features[d] for d in regime_dates])
            regime_mean = regime_features.mean(axis=0)
            regime_std = np.std(regime_features, axis=0).mean()
            regimes.append({
                'start': regime_dates[0],
                'end': regime_dates[-1],
                'n_days': len(regime_dates),
                'avg_internal_variance': float(regime_std),
            })

    return {
        'change_points': change_points,
        'n_regimes': len(regimes),
        'regimes': regimes,
        'threshold': float(threshold),
    }


def analysis_predictive_geometry(dates, predictions, lottery_df):
    """
    预测几何分析 - 在80维空间中分析预测向量与实际开奖向量的几何关系
    """
    valid = []
    for date in dates:
        date_dt = pd.to_datetime(date)
        lottery_row = lottery_df[lottery_df['date'] == date_dt]
        if not lottery_row.empty:
            actual = lottery_row.iloc[0]['winning_numbers']
            actual_vec = numbers_to_binary(actual)
            valid.append((date, actual_vec))

    if len(valid) < 5:
        return {'error': 'insufficient data'}

    results = {}

    # 每个分位的预测向量与实际开奖向量的角度分布
    angle_distributions = {str(q): [] for q in QUANTILES}
    for date, actual_vec in valid:
        for q in QUANTILES:
            pred_vec = numbers_to_binary(predictions[date][q])
            cos_sim = np.dot(pred_vec, actual_vec) / (
                np.linalg.norm(pred_vec) * np.linalg.norm(actual_vec) + 1e-10)
            angle = np.arccos(np.clip(cos_sim, -1, 1)) * 180 / np.pi
            angle_distributions[str(q)].append(float(angle))

    # 哪个分位最接近实际开奖？
    avg_angles = {q: float(np.mean(angles)) for q, angles in angle_distributions.items()}
    best_quantile = min(avg_angles, key=avg_angles.get)

    # 实际开奖向量到9个分位构成的"分位超平面"的距离
    subspace_distances = []
    for date, actual_vec in valid:
        # 9个分位向量构成一个子空间
        Q_matrix = np.array([numbers_to_binary(predictions[date][q]).astype(float) for q in QUANTILES])
        # 投影到子空间
        try:
            Q_pinv = np.linalg.pinv(Q_matrix.T)
            projection = Q_matrix.T @ Q_pinv @ actual_vec.astype(float)
            residual = actual_vec.astype(float) - projection
            dist = float(np.linalg.norm(residual))
            subspace_distances.append(dist)
        except Exception:
            pass

    # "包围度"——实际开奖向量是否在分位凸包内
    # 简化：检查实际开奖号码中有多少被至少一个分位覆盖
    coverage_rates = []
    for date, actual_vec in valid:
        all_predicted = set()
        for q in QUANTILES:
            all_predicted.update(predictions[date][q])
        actual_set = {i + 1 for i in range(TOTAL_NUMBERS) if actual_vec[i] == 1}
        coverage = len(actual_set & all_predicted) / len(actual_set)
        coverage_rates.append(float(coverage))

    results['avg_angles'] = avg_angles
    results['best_quantile_angle'] = best_quantile
    results['avg_subspace_distance'] = float(np.mean(subspace_distances)) if subspace_distances else 0
    results['avg_coverage'] = float(np.mean(coverage_rates))
    results['std_coverage'] = float(np.std(coverage_rates))
    results['coverage_trend'] = float(np.polyfit(range(len(coverage_rates)), coverage_rates, 1)[0])

    return results


def analysis_historical_draws(lottery_df, n_recent=365):
    """
    历史开奖数据的高维空间分析
    将每期开奖(20个号码)编码为80维二进制向量，进行PCA/聚类/流形分析
    """
    # 取最近n_recent天的数据
    df = lottery_df.sort_values('date', ascending=False).head(n_recent).sort_values('date')
    dates = df['date'].dt.strftime('%Y-%m-%d').tolist()
    draws = df['winning_numbers'].tolist()

    # 编码为80维二进制向量
    X = np.array([numbers_to_binary(d) for d in draws])
    n = len(X)

    results = {}

    # 1. PCA降维
    pca = PCA(n_components=min(n - 1, 30))
    X_pca = pca.fit_transform(X)
    cumvar_h = np.cumsum(pca.explained_variance_ratio_)
    results['pca'] = {
        'explained_variance_ratio': pca.explained_variance_ratio_[:10].tolist(),
        'cumulative_variance': cumvar_h[:10].tolist(),
        'n_components_50pct': int(np.argmax(cumvar_h >= 0.50)) + 1 if np.any(cumvar_h >= 0.50) else len(cumvar_h),
        'n_components_90pct': int(np.argmax(cumvar_h >= 0.90)) + 1 if np.any(cumvar_h >= 0.90) else len(cumvar_h),
    }

    # 2. 号码频率分析
    number_freq = X.sum(axis=0) / n  # 每个号码的出现频率
    expected_freq = WINNING_COUNT / TOTAL_NUMBERS  # 理论频率=0.25
    freq_deviation = number_freq - expected_freq

    # 卡方检验：检验号码分布是否均匀
    observed = X.sum(axis=0)
    expected_counts = np.full(TOTAL_NUMBERS, n * expected_freq)
    chi2, chi2_p = stats.chisquare(observed, expected_counts)

    results['frequency'] = {
        'avg_freq': float(np.mean(number_freq)),
        'std_freq': float(np.std(number_freq)),
        'max_freq_number': int(np.argmax(number_freq)) + 1,
        'max_freq': float(np.max(number_freq)),
        'min_freq_number': int(np.argmin(number_freq)) + 1,
        'min_freq': float(np.min(number_freq)),
        'chi2_statistic': float(chi2),
        'chi2_p_value': float(chi2_p),
        'is_uniform': chi2_p > 0.05,
        'hot_numbers': (np.where(number_freq > expected_freq + 2 * np.std(number_freq))[0] + 1).tolist(),
        'cold_numbers': (np.where(number_freq < expected_freq - 2 * np.std(number_freq))[0] + 1).tolist(),
        'freq_by_number': {int(i + 1): float(number_freq[i]) for i in range(TOTAL_NUMBERS)},
    }

    # 3. 聚类分析（开奖是否有自然分组）
    silhouettes = {}
    for k in range(2, min(10, n)):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X)
        sil = silhouette_score(X, labels, metric='hamming')
        silhouettes[k] = float(sil)

    best_k = max(silhouettes, key=silhouettes.get)
    km_best = KMeans(n_clusters=best_k, n_init=10, random_state=42)
    labels = km_best.fit_predict(X)

    # 各簇的特征
    cluster_profiles = {}
    for c in range(best_k):
        mask = labels == c
        cluster_X = X[mask]
        cluster_freq = cluster_X.mean(axis=0)
        # 该簇的"代表性号码"（频率高于平均的号码）
        cluster_hot = np.where(cluster_freq > 0.35)[0] + 1
        cluster_profiles[c] = {
            'size': int(mask.sum()),
            'hot_numbers': cluster_hot.tolist(),
            'avg_internal_dist': float(np.mean(pdist(cluster_X, 'hamming'))),
        }
    results['clustering'] = {
        'optimal_k': best_k,
        'best_silhouette': float(silhouettes[best_k]),
        'silhouettes': silhouettes,
        'cluster_profiles': cluster_profiles,
    }

    # 4. 时序结构：自相关分析
    # 开奖向量之间的Hamming距离序列
    consecutive_dists = []
    for i in range(1, n):
        d = np.sum(X[i] != X[i - 1]) / TOTAL_NUMBERS
        consecutive_dists.append(d)

    # 自相关：lag-1到lag-7
    autocorrelations = {}
    for lag in range(1, min(8, n // 3)):
        if len(consecutive_dists) > lag:
            r, p = stats.pearsonr(consecutive_dists[:-lag], consecutive_dists[lag:])
            autocorrelations[lag] = {'correlation': float(r), 'p_value': float(p)}

    results['temporal'] = {
        'avg_consecutive_distance': float(np.mean(consecutive_dists)),
        'std_consecutive_distance': float(np.std(consecutive_dists)),
        'autocorrelations': autocorrelations,
    }

    # 5. 号码对共现网络
    cooccurrence = X.T @ X  # 80x80
    np.fill_diagonal(cooccurrence, 0)
    cooccurrence = cooccurrence / n

    # 期望共现（独立假设下）
    expected_cooccurrence = np.outer(number_freq, number_freq)

    # 超共现/欠共现
    excess = cooccurrence - expected_cooccurrence
    top_positive_pairs = []
    top_negative_pairs = []
    for i in range(TOTAL_NUMBERS):
        for j in range(i + 1, TOTAL_NUMBERS):
            top_positive_pairs.append((i + 1, j + 1, float(excess[i, j])))
            top_negative_pairs.append((i + 1, j + 1, float(excess[i, j])))

    top_positive_pairs.sort(key=lambda x: x[2], reverse=True)
    top_negative_pairs.sort(key=lambda x: x[2])

    results['cooccurrence'] = {
        'top_positive_pairs': [(p[0], p[1], round(p[2], 4)) for p in top_positive_pairs[:15]],
        'top_negative_pairs': [(p[0], p[1], round(p[2], 4)) for p in top_negative_pairs[:15]],
    }

    # 6. 区间分布特征
    zones = [(1, 20), (21, 40), (41, 60), (61, 80)]
    zone_stats = {}
    for lo, hi in zones:
        zone_counts = X[:, lo - 1:hi].sum(axis=1)  # 每期该区间的号码数
        zone_stats[f'{lo}-{hi}'] = {
            'mean': float(np.mean(zone_counts)),
            'std': float(np.std(zone_counts)),
            'min': int(np.min(zone_counts)),
            'max': int(np.max(zone_counts)),
        }
    results['zone_distribution'] = zone_stats

    # 7. 奇偶/大小分布
    odd_counts = []
    big_counts = []
    for draw in draws:
        odd_counts.append(sum(1 for n in draw if n % 2 == 1))
        big_counts.append(sum(1 for n in draw if n > 40))

    results['parity_size'] = {
        'avg_odd': float(np.mean(odd_counts)),
        'std_odd': float(np.std(odd_counts)),
        'avg_big': float(np.mean(big_counts)),
        'std_big': float(np.std(big_counts)),
    }

    return results, X, X_pca, pca, dates, draws


def analysis_joint_space(predictions, lottery_df, pred_dates):
    """
    将预测和开奖数据映射到同一个高维空间进行联合分析
    核心目标：找到能缩小选号池的几何约束
    """
    # 收集最近90天的开奖数据
    recent_lottery = lottery_df.sort_values('date', ascending=False).head(90).sort_values('date')
    draw_dates = recent_lottery['date'].dt.strftime('%Y-%m-%d').tolist()
    draw_vecs = np.array([numbers_to_binary(s) for s in recent_lottery['winning_numbers'].tolist()])

    # 收集预测数据（每天的q=0.5中位数预测）
    pred_vecs_q5 = []
    pred_date_list = []
    for d in pred_dates:
        if d in predictions:
            pred_vecs_q5.append(numbers_to_binary(predictions[d][0.5]))
            pred_date_list.append(d)
    pred_vecs_q5 = np.array(pred_vecs_q5)

    # 收集预测数据（所有9分位联合）
    pred_union_vecs = []
    for d in pred_dates:
        if d in predictions:
            all_nums = set()
            for q in QUANTILES:
                all_nums.update(predictions[d][q])
            pred_union_vecs.append(numbers_to_binary(all_nums))
    pred_union_vecs = np.array(pred_union_vecs)

    # 在同一PCA空间中降维
    all_vecs = np.vstack([draw_vecs, pred_vecs_q5])
    labels = ['draw'] * len(draw_vecs) + ['pred'] * len(pred_vecs_q5)
    pca = PCA(n_components=min(len(all_vecs) - 1, 10))
    all_pca = pca.fit_transform(all_vecs)

    draw_pca = all_pca[:len(draw_vecs)]
    pred_pca = all_pca[len(draw_vecs):]

    # 1. 开奖向量的"分布范围"
    draw_centroid = draw_pca.mean(axis=0)
    pred_centroid = pred_pca.mean(axis=0)
    centroid_distance = float(np.linalg.norm(draw_centroid - pred_centroid))

    # 2. 预测偏离度：预测中心到开奖分布中心的距离 vs 开奖分布的标准差
    draw_spread = float(np.mean(np.linalg.norm(draw_pca - draw_centroid, axis=1)))
    pred_to_draw_center = float(np.mean(np.linalg.norm(pred_pca - draw_centroid, axis=1)))
    bias_ratio = pred_to_draw_center / draw_spread if draw_spread > 0 else 0

    # 3. 最近邻分析：每个预测找最近的开奖
    nn_distances = []
    nn_indices = []
    for i in range(len(pred_pca)):
        dists = np.linalg.norm(draw_pca - pred_pca[i], axis=1)
        nn_idx = np.argmin(dists)
        nn_distances.append(float(dists[nn_idx]))
        nn_indices.append(nn_idx)

    # 4. 号码级别的"可达性"分析
    # 在历史开奖中，每个号码的出现频率
    draw_freq = draw_vecs.mean(axis=0)  # 每个号码在90期中的出现概率
    # 预测(q0.5)中每个号码的出现频率
    pred_freq = pred_vecs_q5.mean(axis=0)

    # 频率偏差：预测频率 - 历史频率
    freq_bias = pred_freq - draw_freq

    # 号码分类
    over_predicted = np.where(freq_bias > 0.15)[0] + 1  # 过度预测的号码
    under_predicted = np.where(freq_bias < -0.15)[0] + 1  # 预测不足的号码
    well_calibrated = np.where(np.abs(freq_bias) <= 0.05)[0] + 1  # 校准良好

    # 5. 缩小池子策略：基于高维几何
    # 策略A：基于历史开奖的"可达区域"
    # 找到历史开奖向量的PCA凸包，只保留落在凸包内的号码
    # 简化：使用号码频率+偏差来筛选
    # 频率较高(>0.20)且预测也选中的号码 = 高置信度候选
    high_confidence = set()
    for num in range(TOTAL_NUMBERS):
        if draw_freq[num] > 0.20 and pred_freq[num] > 0.3:
            high_confidence.add(num + 1)

    # 策略B：从预测联合集中去除"异常号码"
    # 异常号码 = 在预测中高频但在历史中低频，或反之
    anomaly_numbers = set()
    for num in range(TOTAL_NUMBERS):
        if pred_freq[num] > 0.5 and draw_freq[num] < 0.15:
            anomaly_numbers.add(num + 1)

    # 策略C：基于共现约束的筛选
    # 如果预测选了号码A，那么在历史中与A高频共现的号码应该加入
    pred_latest = predictions[pred_dates[-1]] if pred_dates[-1] in predictions else None
    recommended_additions = set()
    if pred_latest:
        latest_q5 = set(pred_latest[0.5])
        latest_all = set()
        for q in QUANTILES:
            latest_all.update(pred_latest[q])

        # 对latest_q5中每个号码，找历史共现最高的号码
        cooc = draw_vecs.T @ draw_vecs / len(draw_vecs)  # 80x80
        for num in latest_q5:
            if 1 <= num <= TOTAL_NUMBERS:
                row = cooc[num - 1].copy()
                row[num - 1] = 0
                top_cooc = np.argsort(row)[-5:][::-1] + 1
                for partner in top_cooc:
                    if partner not in latest_all and draw_freq[partner - 1] > 0.22:
                        recommended_additions.add(int(partner))

    # 6. 开奖向量的"惯性"分析
    # 前一期开奖是否影响下一期？
    repeat_rates = []
    new_rates = []
    for i in range(1, len(draw_vecs)):
        common = np.sum(draw_vecs[i] & draw_vecs[i - 1])
        repeat_rates.append(common / WINNING_COUNT)
        new_count = np.sum(draw_vecs[i] & ~draw_vecs[i - 1])
        new_rates.append(new_count / WINNING_COUNT)

    # 7. 预测与开奖在PC空间的夹角分布
    angles = []
    for d in pred_date_list:
        date_dt = pd.to_datetime(d)
        lottery_row = lottery_df[lottery_df['date'] == date_dt]
        if not lottery_row.empty:
            actual_vec = numbers_to_binary(lottery_row.iloc[0]['winning_numbers'])
            pred_vec = numbers_to_binary(predictions[d][0.5])
            cos_sim = np.dot(actual_vec, pred_vec) / (
                np.linalg.norm(actual_vec) * np.linalg.norm(pred_vec) + 1e-10)
            angles.append(float(np.arccos(np.clip(cos_sim, -1, 1)) * 180 / np.pi))

    # 8. 最新预测的最近邻开奖分析
    latest_pred_vec = pred_vecs_q5[-1] if len(pred_vecs_q5) > 0 else None
    nearest_draws = []
    if latest_pred_vec is not None:
        dists_to_draws = np.array([np.sum(latest_pred_vec != dv) for dv in draw_vecs])
        nearest_idx = np.argsort(dists_to_draws)[:5]
        for idx in nearest_idx:
            nearest_draws.append({
                'date': draw_dates[idx],
                'hamming_distance': int(dists_to_draws[idx]),
                'common_numbers': int(np.sum(latest_pred_vec & draw_vecs[idx])),
            })

    return {
        'centroid_distance': centroid_distance,
        'draw_spread': draw_spread,
        'pred_to_draw_center': pred_to_draw_center,
        'bias_ratio': bias_ratio,
        'avg_nn_distance': float(np.mean(nn_distances)),
        'over_predicted': sorted(over_predicted.tolist()),
        'under_predicted': sorted(under_predicted.tolist()),
        'well_calibrated': sorted(well_calibrated.tolist()),
        'high_confidence_pool': sorted(high_confidence),
        'anomaly_numbers': sorted(anomaly_numbers),
        'recommended_additions': sorted(recommended_additions),
        'avg_repeat_rate': float(np.mean(repeat_rates)),
        'avg_new_rate': float(np.mean(new_rates)),
        'avg_pred_draw_angle': float(np.mean(angles)) if angles else 0,
        'nearest_draws': nearest_draws,
        'freq_bias_top': sorted(
            [(int(i + 1), float(freq_bias[i])) for i in range(TOTAL_NUMBERS)],
            key=lambda x: abs(x[1]), reverse=True
        )[:15],
        'draw_freq': {int(i + 1): float(draw_freq[i]) for i in range(TOTAL_NUMBERS)},
        'pred_freq': {int(i + 1): float(pred_freq[i]) for i in range(TOTAL_NUMBERS)},
        'pca_explained': pca.explained_variance_ratio_[:5].tolist(),
    }


def analysis_pool_shrinking(predictions, lottery_df, pred_dates,
                             hist_results, joint_results,
                             multi_model_preds=None):
    """
    基于高维分析的选号池缩小策略
    综合历史开奖和预测数据，给出经过数据驱动筛选的缩小池
    multi_model_preds: {date: {model_name: set_of_20_numbers}} 全模型q=0.5预测
    """
    # 获取最新一天的预测
    latest_date = pred_dates[-1] if pred_dates else None
    if not latest_date or latest_date not in predictions:
        return {'error': 'no latest prediction'}

    latest_preds = predictions[latest_date]
    all_pred_numbers = set()
    for q in QUANTILES:
        all_pred_numbers.update(latest_preds[q])
    all_pred_numbers = {n for n in all_pred_numbers if 1 <= n <= TOTAL_NUMBERS}

    # 获取历史频率
    draw_freq = joint_results.get('draw_freq', {})
    pred_freq = joint_results.get('pred_freq', {})

    # 计算多模型共识（最新一天每个号码被多少个模型选中）
    latest_model_preds = multi_model_preds.get(latest_date, {}) if multi_model_preds else {}
    model_consensus = {}
    total_models = len(latest_model_preds)
    for num in range(1, TOTAL_NUMBERS + 1):
        count = sum(1 for m_nums in latest_model_preds.values() if num in m_nums)
        model_consensus[num] = count

    # 评分系统：每个候选号码打分
    scores = {}
    for num in range(1, TOTAL_NUMBERS + 1):
        score = 0.0
        reasons = []

        # S1: 预测覆盖度（在多少个分位中出现）
        quantile_count = sum(1 for q in QUANTILES if num in latest_preds[q])
        if quantile_count >= 7:
            score += 3.0
            reasons.append(f"高共识({quantile_count}/9分位)")
        elif quantile_count >= 4:
            score += 1.5
            reasons.append(f"中共识({quantile_count}/9分位)")
        elif quantile_count >= 1:
            score += 0.5
            reasons.append(f"低共识({quantile_count}/9分位)")

        # S2: 历史频率校准
        hist_f = draw_freq.get(num, 0.25)
        if hist_f > 0.30:
            score += 1.5
            reasons.append(f"历史高频({hist_f:.2f})")
        elif hist_f > 0.25:
            score += 0.5
            reasons.append(f"历史略高({hist_f:.2f})")
        elif hist_f < 0.18:
            score -= 1.0
            reasons.append(f"历史低频({hist_f:.2f})")

        # S3: 预测-历史频率一致性
        pred_f = pred_freq.get(num, 0)
        if pred_f > 0.3 and hist_f > 0.25:
            score += 1.0
            reasons.append("预测+历史双高")
        elif pred_f > 0.5 and hist_f < 0.18:
            score -= 1.5
            reasons.append("预测高但历史低(异常)")

        # S4: 在高置信度池中
        if num in joint_results.get('high_confidence_pool', []):
            score += 1.0
            reasons.append("高置信度池")

        # S5: 推荐补充号码
        if num in joint_results.get('recommended_additions', []):
            score += 0.5
            reasons.append("共现推荐")

        # S6: 异常扣分
        if num in joint_results.get('anomaly_numbers', []):
            score -= 2.0
            reasons.append("异常号码")

        # S7: 多模型共识（核心新因子）
        mc = model_consensus.get(num, 0)
        if total_models > 0:
            if mc >= 8:
                score += 3.0
                reasons.append(f"模型强共识({mc}/{total_models})")
            elif mc >= 5:
                score += 2.0
                reasons.append(f"模型中共识({mc}/{total_models})")
            elif mc >= 3:
                score += 1.0
                reasons.append(f"模型弱共识({mc}/{total_models})")
            elif mc == 0:
                score -= 1.5
                reasons.append(f"无模型支持(0/{total_models})")

        # S8: 模型-历史一致性
        if total_models > 0:
            if mc >= 5 and hist_f > 0.25:
                score += 1.0
                reasons.append("模型+历史双验证")
            elif mc <= 1 and hist_f > 0.30:
                score -= 1.0
                reasons.append("历史高频但模型不认可")

        scores[num] = {
            'score': float(score),
            'quantile_count': quantile_count,
            'model_consensus': mc,
            'reasons': reasons,
        }

    # 按分数排序
    ranked = sorted(scores.items(), key=lambda x: x[1]['score'], reverse=True)

    # 生成不同大小的池
    pool_15 = [r[0] for r in ranked[:15]]
    pool_20 = [r[0] for r in ranked[:20]]
    pool_25 = [r[0] for r in ranked[:25]]
    pool_30 = [r[0] for r in ranked[:30]]

    # 计算历史回测
    pools = {'15码池': pool_15, '20码池': pool_20, '25码池': pool_25, '30码池': pool_30}
    backtest = {}

    for pool_name, pool in pools.items():
        pool_set = set(pool)
        hits_list = []
        for d in pred_dates[:-1]:  # 不含最后一天（待验证）
            date_dt = pd.to_datetime(d)
            lottery_row = lottery_df[lottery_df['date'] == date_dt]
            if not lottery_row.empty:
                actual = lottery_row.iloc[0]['winning_numbers']
                hits = len(pool_set & actual)
                hits_list.append(hits)
        if hits_list:
            backtest[pool_name] = {
                'pool_size': len(pool),
                'avg_hits': float(np.mean(hits_list)),
                'hit_rate': float(np.mean(hits_list) / len(pool)),
                'max_hits': int(np.max(hits_list)),
                'min_hits': int(np.min(hits_list)),
                'std_hits': float(np.std(hits_list)),
            }

    return {
        'scores': {k: v for k, v in ranked[:40]},
        'pool_15': sorted(pool_15),
        'pool_20': sorted(pool_20),
        'pool_25': sorted(pool_25),
        'pool_30': sorted(pool_30),
        'backtest': backtest,
        'latest_date': latest_date,
        'model_consensus': model_consensus,
        'total_models': total_models,
    }


def greedy_pool_expansion(core_pool, predictions, lottery_df, pred_dates,
                          scores, max_size=35):
    """
    从已验证的核心池出发，贪心扩展到max_size码
    每次添加使回测命中率下降最小（或提升最大）的号码
    返回扩展过程记录和优化后的30码/35码池
    """
    core_set = set(core_pool)
    current_pool = set(core_pool)
    # 候选号码：按评分排序，排除已在核心池中的
    candidates = sorted(
        [(num, info['score']) for num, info in scores.items()
         if num not in core_set],
        key=lambda x: x[1], reverse=True
    )
    candidate_nums = [c[0] for c in candidates]

    # 预计算每天的开奖数据
    daily_actuals = []
    for d in pred_dates[:-1]:
        date_dt = pd.to_datetime(d)
        lottery_row = lottery_df[lottery_df['date'] == date_dt]
        if not lottery_row.empty:
            daily_actuals.append(lottery_row.iloc[0]['winning_numbers'])

    if not daily_actuals:
        return {'error': 'no backtest data'}

    def calc_hit_rate(pool_set):
        hits = [len(pool_set & actual) for actual in daily_actuals]
        return np.mean(hits) / len(pool_set)

    expansion_log = []
    base_hr = calc_hit_rate(current_pool)
    expansion_log.append({
        'step': 0, 'pool_size': len(current_pool),
        'added_number': None, 'hit_rate': float(base_hr),
        'marginal_change': 0.0,
    })

    while len(current_pool) < max_size and candidate_nums:
        best_num = None
        best_hr = -1.0

        for num in candidate_nums:
            trial_pool = current_pool | {num}
            hr = calc_hit_rate(trial_pool)
            if hr > best_hr:
                best_hr = hr
                best_num = num

        if best_num is None:
            break

        current_pool.add(best_num)
        candidate_nums.remove(best_num)
        marginal = best_hr - expansion_log[-1]['hit_rate']
        expansion_log.append({
            'step': len(current_pool) - len(core_pool),
            'pool_size': len(current_pool),
            'added_number': best_num,
            'hit_rate': float(best_hr),
            'marginal_change': float(marginal),
        })

    # 提取优化后的30码和35码池
    pool_30_opt = None
    pool_35_opt = None
    for entry in expansion_log:
        if entry['pool_size'] == 30:
            # 收集到此步为止所有号码
            pool_30_opt = sorted(core_pool + [e['added_number'] for e in expansion_log[1:]
                                              if e['added_number'] and e['pool_size'] <= 30])
        if entry['pool_size'] == 35:
            pool_35_opt = sorted(core_pool + [e['added_number'] for e in expansion_log[1:]
                                              if e['added_number'] and e['pool_size'] <= 35])

    # 如果核心池>30, 直接使用核心池
    if pool_30_opt is None:
        pool_30_opt = sorted(current_pool)[:30]
    if pool_35_opt is None:
        pool_35_opt = sorted(current_pool)[:35]

    # 回测优化池
    opt_backtest = {}
    for name, pool in [('30码优化池', pool_30_opt), ('35码优化池', pool_35_opt)]:
        pool_set = set(pool)
        hits_list = [len(pool_set & actual) for actual in daily_actuals]
        opt_backtest[name] = {
            'pool_size': len(pool),
            'avg_hits': float(np.mean(hits_list)),
            'hit_rate': float(np.mean(hits_list) / len(pool)),
            'max_hits': int(np.max(hits_list)),
            'min_hits': int(np.min(hits_list)),
            'std_hits': float(np.std(hits_list)),
        }

    return {
        'expansion_log': expansion_log,
        'pool_30_optimized': pool_30_opt,
        'pool_35_optimized': pool_35_opt,
        'optimized_backtest': opt_backtest,
    }


def generate_report_section_historical(hist_results, joint_results, pool_results, next_date_str,
                                        greedy_results=None):
    """生成历史开奖分析和联合分析的报告段落"""
    lines = []
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 13. 历史开奖高维空间分析与选号池优化")
    lines.append("")
    lines.append("> **方法论**: 将每期开奖的20个号码编码为80维二进制向量，映射到高维空间中。")
    lines.append("> 通过PCA降维、聚类分析、频率偏差检测、共现网络等方法，与预测向量在同一空间中比较，")
    lines.append("> 寻找能够缩小选号池的几何约束。")
    lines.append("")

    # 13.1 开奖向量的高维结构
    lines.append("### 13.1 开奖向量的高维结构")
    lines.append("")

    pca = hist_results['pca']
    lines.append("**PCA降维**（最近365期开奖数据）：")
    lines.append("")
    lines.append("| 主成分 | 解释方差比 | 累积方差 |")
    lines.append("|--------|-----------|---------|")
    for i in range(min(8, len(pca['explained_variance_ratio']))):
        lines.append(f"| PC{i + 1} | {pca['explained_variance_ratio'][i]:.4f} ({pca['explained_variance_ratio'][i] * 100:.1f}%) | {pca['cumulative_variance'][i] * 100:.1f}% |")
    lines.append("")
    lines.append(f"- **50%方差所需维度**: {pca['n_components_50pct']}个主成分")
    lines.append(f"- **90%方差所需维度**: {pca['n_components_90pct']}个主成分")
    lines.append("")

    if pca['n_components_90pct'] > 20:
        lines.append(f"> **洞见**: 历史开奖需要{pca['n_components_90pct']}维才能保留90%方差，")
        lines.append(f"> 说明开奖结果具有高维随机性，不存在低维流形结构——这符合随机抽取的预期。")
    else:
        lines.append(f"> **洞见**: 开奖数据{pca['n_components_90pct']}维即可保留90%方差，")
        lines.append(f"> 存在一定的低维结构，可能与号码球的物理特性有关。")
    lines.append("")

    # 13.2 频率分析
    lines.append("### 13.2 号码频率均匀性检验")
    lines.append("")
    freq = hist_results['frequency']
    lines.append(f"- **卡方检验**: χ²={freq['chi2_statistic']:.2f}, p={freq['chi2_p_value']:.4f}")
    lines.append(f"- **分布均匀?**: {'是 (p>{0.05})' if freq['is_uniform'] else '否 (p<0.05，存在频率偏差)'}")
    lines.append(f"- **最高频号码**: {freq['max_freq_number']} (频率={freq['max_freq']:.3f})")
    lines.append(f"- **最低频号码**: {freq['min_freq_number']} (频率={freq['min_freq']:.3f})")
    lines.append("")

    if freq['hot_numbers']:
        lines.append(f"- **统计显著高频号码** (>μ+2σ): {freq['hot_numbers']}")
    if freq['cold_numbers']:
        lines.append(f"- **统计显著低频号码** (<μ-2σ): {freq['cold_numbers']}")
    lines.append("")

    if freq['is_uniform']:
        lines.append("> **洞见**: 号码频率通过均匀性检验，说明1-80号码在统计意义上等概率出现。")
        lines.append("> 这意味着纯频率策略（追热/杀冷）在长期无优势，需结合模型预测。")
    else:
        lines.append("> **洞见**: 号码频率存在统计显著偏差！某些号码出现频率偏高/偏低，")
        lines.append("> 这可能是样本量不足的波动，也可能反映物理抽取过程的微小偏差。")
    lines.append("")

    # 13.3 开奖聚类
    lines.append("### 13.3 开奖向量聚类分析")
    lines.append("")
    clust = hist_results['clustering']
    lines.append(f"- **最优簇数**: K={clust['optimal_k']} (轮廓系数={clust['best_silhouette']:.4f})")
    lines.append("")

    if clust['best_silhouette'] < 0.1:
        lines.append("> **洞见**: 轮廓系数极低（<0.1），说明开奖数据没有自然的聚类结构，")
        lines.append("> 各期开奖在高维空间中近似均匀分布，不存在可利用的\"开奖模式\"。")
    else:
        lines.append(f"**各簇特征**：")
        lines.append("")
        lines.append("| 簇 | 样本数 | 特征号码 | 内部距离 |")
        lines.append("|-----|--------|---------|---------|")
        for c, profile in clust['cluster_profiles'].items():
            hot_str = str(profile['hot_numbers'][:8]) if profile['hot_numbers'] else "无"
            lines.append(f"| 簇{c} | {profile['size']} | {hot_str} | {profile['avg_internal_dist']:.4f} |")
        lines.append("")
    lines.append("")

    # 13.4 时序惯性
    lines.append("### 13.4 开奖时序惯性分析")
    lines.append("")
    temporal = hist_results['temporal']
    lines.append(f"- **连续两期平均Hamming距离**: {temporal['avg_consecutive_distance']:.4f}")
    lines.append(f"  (标准差={temporal['std_consecutive_distance']:.4f})")
    lines.append("")

    # 理论值：两个随机20/80选择的期望Hamming距离
    # P(both 1) = (20/80)^2 = 0.0625, P(both 0) = (60/80)^2 = 0.5625
    # P(different) = 1 - 0.0625 - 0.5625 = 0.375
    lines.append(f"  理论随机Hamming距离: 0.3750")
    diff = temporal['avg_consecutive_distance'] - 0.375
    lines.append(f"  实际偏差: {'+' if diff > 0 else ''}{diff:.4f}")
    lines.append("")

    joint_repeat = joint_results.get('avg_repeat_rate', 0)
    lines.append(f"- **连续两期平均重复号码数**: {joint_repeat * WINNING_COUNT:.1f}/{WINNING_COUNT}")
    lines.append(f"  (理论随机值: {(20/80)*20:.1f}/{WINNING_COUNT})")
    lines.append("")

    if temporal['autocorrelations']:
        lines.append("**距离序列自相关**：")
        lines.append("")
        lines.append("| 滞后 | 相关系数 | p值 | 显著? |")
        lines.append("|------|---------|------|-------|")
        for lag, ac in sorted(temporal['autocorrelations'].items()):
            sig = "是" if ac['p_value'] < 0.05 else "否"
            lines.append(f"| lag-{lag} | {ac['correlation']:.4f} | {ac['p_value']:.4f} | {sig} |")
        lines.append("")

    lines.append("")

    # 13.5 区间分布
    lines.append("### 13.5 区间分布特征")
    lines.append("")
    lines.append("| 区间 | 平均个数 | 标准差 | 最小 | 最大 | 理论均值 |")
    lines.append("|------|---------|-------|------|------|---------|")
    for zone, zs in hist_results['zone_distribution'].items():
        lines.append(f"| {zone} | {zs['mean']:.2f} | {zs['std']:.2f} | {zs['min']} | {zs['max']} | 5.00 |")
    lines.append("")

    ps = hist_results['parity_size']
    lines.append(f"- **奇偶分布**: 平均{ps['avg_odd']:.1f}奇/{20 - ps['avg_odd']:.1f}偶 "
                 f"(理论值: 10/10, 偏差: {abs(ps['avg_odd'] - 10):.1f})")
    lines.append(f"- **大小分布**: 平均{ps['avg_big']:.1f}大/{20 - ps['avg_big']:.1f}小 "
                 f"(理论值: 10/10, 偏差: {abs(ps['avg_big'] - 10):.1f})")
    lines.append("")

    # 13.6 共现网络
    lines.append("### 13.6 号码共现网络")
    lines.append("")
    cooc = hist_results['cooccurrence']
    lines.append("**超共现号码对**（共同出现远超独立期望）：")
    lines.append("")
    lines.append("| 号码对 | 超额共现 |")
    lines.append("|--------|---------|")
    for n1, n2, excess in cooc['top_positive_pairs'][:10]:
        lines.append(f"| ({n1}, {n2}) | +{excess:.4f} |")
    lines.append("")

    lines.append("**欠共现号码对**（共同出现远低于期望）：")
    lines.append("")
    lines.append("| 号码对 | 欠额共现 |")
    lines.append("|--------|---------|")
    for n1, n2, excess in cooc['top_negative_pairs'][:10]:
        lines.append(f"| ({n1}, {n2}) | {excess:.4f} |")
    lines.append("")

    # 13.7 预测-开奖联合空间
    lines.append("### 13.7 预测-开奖联合高维空间分析")
    lines.append("")
    lines.append("将预测向量和开奖向量映射到同一PCA空间进行比较：")
    lines.append("")
    lines.append(f"| 指标 | 值 | 含义 |")
    lines.append(f"|------|------|------|")
    lines.append(f"| 质心距离 | {joint_results['centroid_distance']:.4f} | 预测中心↔开奖中心距离 |")
    lines.append(f"| 开奖分布半径 | {joint_results['draw_spread']:.4f} | 开奖向量的分散程度 |")
    lines.append(f"| 偏置比 | {joint_results['bias_ratio']:.2f} | 预测偏离/开奖分散 (<1好) |")
    lines.append(f"| 平均最近邻距离 | {joint_results['avg_nn_distance']:.4f} | 每个预测到最近开奖的距离 |")
    lines.append(f"| 预测-开奖平均夹角 | {joint_results['avg_pred_draw_angle']:.1f}° | 80维空间夹角 |")
    lines.append("")

    if joint_results['bias_ratio'] < 1.0:
        lines.append("> **洞见**: 偏置比<1，预测中心落在开奖分布范围内，说明模型的整体\"指向\"较好。")
    else:
        lines.append(f"> **洞见**: 偏置比={joint_results['bias_ratio']:.2f}>1，预测中心偏离开奖分布中心，")
        lines.append(f"> 模型存在系统性偏差，需要校准。")
    lines.append("")

    # 13.8 频率偏差分析
    lines.append("### 13.8 预测-历史频率偏差分析")
    lines.append("")
    lines.append("预测(q=0.5)中各号码出现频率 vs 历史出现频率的偏差（TOP-15）：")
    lines.append("")
    lines.append("| 号码 | 预测频率 | 历史频率 | 偏差 | 判定 |")
    lines.append("|------|---------|---------|------|------|")
    for num, bias in joint_results['freq_bias_top']:
        pf = joint_results['pred_freq'].get(num, 0)
        hf = joint_results['draw_freq'].get(num, 0)
        judgment = "过度预测" if bias > 0.15 else "预测不足" if bias < -0.15 else "校准良好"
        lines.append(f"| {num} | {pf:.3f} | {hf:.3f} | {'+' if bias > 0 else ''}{bias:.3f} | {judgment} |")
    lines.append("")

    if joint_results['over_predicted']:
        lines.append(f"- **过度预测号码**: {joint_results['over_predicted']} — 模型偏好但历史不支持，建议降权")
    if joint_results['under_predicted']:
        lines.append(f"- **预测不足号码**: {joint_results['under_predicted']} — 历史支持但模型忽略，建议补充")
    lines.append("")

    # 13.9 最近邻开奖
    lines.append("### 13.9 最新预测的最近邻历史开奖")
    lines.append("")
    if joint_results['nearest_draws']:
        lines.append("在80维空间中，最新预测向量最相似的历史开奖：")
        lines.append("")
        lines.append("| 历史日期 | Hamming距离 | 共同号码数 |")
        lines.append("|---------|-----------|----------|")
        for nd in joint_results['nearest_draws']:
            lines.append(f"| {nd['date']} | {nd['hamming_distance']} | {nd['common_numbers']} |")
        lines.append("")
    lines.append("")

    # 13.10 缩小选号池
    lines.append(f"### 13.10 高维约束选号池（{next_date_str}）")
    lines.append("")
    lines.append("> 基于高维空间分析的选号池优化策略：综合分位共识度、历史频率校准、共现约束、异常检测等多个维度，")
    lines.append("> 对每个候选号码进行综合评分，生成经过数据驱动筛选的精简池。")
    lines.append("")

    if 'error' not in pool_results:
        # 评分规则说明
        lines.append("**评分规则**：")
        lines.append("")
        lines.append("| 因子 | 加分条件 | 扣分条件 |")
        lines.append("|------|---------|---------|")
        lines.append("| S1 分位共识度 | 7+/9分位选中=+3, 4-6=+1.5, 1-3=+0.5 | 0/9=不加分 |")
        lines.append("| S2 历史频率 | >0.30=+1.5, >0.25=+0.5 | <0.18=-1.0 |")
        lines.append("| S3 预测-历史一致性 | 双高=+1.0 | 预测高+历史低=-1.5 |")
        lines.append("| S4 高置信度池 | 命中=+1.0 | - |")
        lines.append("| S5 共现推荐 | 命中=+0.5 | - |")
        lines.append("| S6 异常检测 | - | 异常号码=-2.0 |")
        lines.append("| **S7 多模型共识** | **8+/11=+3, 5-7=+2, 3-4=+1** | **0/11=-1.5** |")
        lines.append("| **S8 模型-历史一致性** | **模型5+且历史>0.25=+1** | **模型≤1且历史>0.30=-1** |")
        lines.append("")

        # 显示TOP-30号码评分
        total_models = pool_results.get('total_models', 0)
        mc_header = f"模型共识(/{total_models})" if total_models > 0 else "模型共识"
        lines.append("**号码综合评分（TOP-30）**：")
        lines.append("")
        lines.append(f"| 排名 | 号码 | 综合分 | 分位共识 | {mc_header} | 关键因素 |")
        lines.append(f"|------|------|--------|---------|{'---------|' if True else ''}---------|")
        for rank, (num, info) in enumerate(pool_results['scores'].items(), 1):
            if rank > 30:
                break
            reasons_str = ", ".join(info['reasons'][:3]) if info['reasons'] else "-"
            mc = info.get('model_consensus', '-')
            lines.append(f"| {rank} | {num} | {info['score']:.1f} | {info['quantile_count']}/9 | {mc} | {reasons_str} |")
        lines.append("")

        # 各池大小
        lines.append(f"**推荐选号池（{next_date_str}）**：")
        lines.append("")
        lines.append(f"- **精选15码**: `{pool_results['pool_15']}`")
        lines.append(f"- **标准20码**: `{pool_results['pool_20']}`")
        lines.append(f"- **扩展25码**: `{pool_results['pool_25']}`")
        lines.append(f"- **保守30码**: `{pool_results['pool_30']}`")
        lines.append("")

        # 回测
        if pool_results['backtest']:
            lines.append("**回测验证**（使用评分系统的静态池 vs 历史开奖）：")
            lines.append("")
            lines.append("| 池 | 大小 | 平均命中 | 命中率 | 最高 | 最低 |")
            lines.append("|-----|------|---------|--------|------|------|")
            for pool_name, bt in sorted(pool_results['backtest'].items()):
                lines.append(f"| {pool_name} | {bt['pool_size']} | {bt['avg_hits']:.2f} | "
                             f"{bt['hit_rate'] * 100:.1f}% | {bt['max_hits']} | {bt['min_hits']} |")
            lines.append("")

        if joint_results.get('recommended_additions'):
            lines.append(f"- **共现推荐补充号码**: {joint_results['recommended_additions']}")
            lines.append(f"  (基于当前预测号码的历史共现伙伴，不在预测联合集中但历史频率>0.22)")
            lines.append("")

        if joint_results.get('anomaly_numbers'):
            lines.append(f"- **异常号码（建议排除）**: {joint_results['anomaly_numbers']}")
            lines.append(f"  (预测高频但历史低频，可能是模型偏差)")
            lines.append("")

        # 贪心扩展优化池
        if greedy_results and 'error' not in greedy_results:
            lines.append("")
            lines.append(f"### 13.10.1 贪心扩展优化（从15码核心池扩展到35码）")
            lines.append("")
            lines.append("> **方法**: 从回测最优的15码核心池出发，每步贪心添加使命中率下降最小的号码，")
            lines.append("> 逐步扩展到35码。这确保每个新增号码的边际贡献最大化。")
            lines.append("")

            # 边际贡献表
            log = greedy_results['expansion_log']
            lines.append("**扩展过程（每步边际贡献）**：")
            lines.append("")
            lines.append("| 步骤 | 池大小 | 新增号码 | 命中率 | 边际变化 |")
            lines.append("|------|--------|---------|--------|---------|")
            for entry in log:
                num_str = str(entry['added_number']) if entry['added_number'] else "-"
                mc_str = f"{entry['marginal_change']*100:+.2f}pp" if entry['step'] > 0 else "-"
                lines.append(f"| {entry['step']} | {entry['pool_size']} | "
                             f"{num_str} | {entry['hit_rate']*100:.1f}% | {mc_str} |")
            lines.append("")

            # 优化后的池
            lines.append(f"**贪心优化选号池（{next_date_str}）**：")
            lines.append("")
            lines.append(f"- **30码优化池**: `{greedy_results['pool_30_optimized']}`")
            lines.append(f"- **35码优化池**: `{greedy_results['pool_35_optimized']}`")
            lines.append("")

            # 优化池回测
            if greedy_results.get('optimized_backtest'):
                lines.append("**优化池回测**：")
                lines.append("")
                lines.append("| 池 | 大小 | 平均命中 | 命中率 | 最高 | 最低 | 标准差 |")
                lines.append("|-----|------|---------|--------|------|------|--------|")
                for pool_name, bt in greedy_results['optimized_backtest'].items():
                    lines.append(f"| {pool_name} | {bt['pool_size']} | {bt['avg_hits']:.2f} | "
                                 f"{bt['hit_rate']*100:.1f}% | {bt['max_hits']} | {bt['min_hits']} | "
                                 f"{bt['std_hits']:.2f} |")
                lines.append("")

                lines.append("> **对比**: 贪心优化通过精选边际贡献最大的号码，在扩大池时最大程度保持命中密度。")
                lines.append("")

    lines.append("")

    # 13.11 综合结论
    lines.append("### 13.11 历史开奖+预测联合分析综合结论")
    lines.append("")

    conclusions = []

    # 频率均匀性
    freq = hist_results['frequency']
    if freq['is_uniform']:
        conclusions.append("1. **频率均匀**: 历史开奖号码频率通过卡方检验（p>" +
                           f"{freq['chi2_p_value']:.3f}），1-80号码在统计上等概率出现，"
                           f"纯频率追踪策略长期无优势。")
    else:
        conclusions.append(f"1. **频率偏差**: 号码频率未通过均匀性检验（p={freq['chi2_p_value']:.4f}），"
                           f"存在可利用的频率偏差信号。")

    # 开奖聚类
    clust = hist_results['clustering']
    if clust['best_silhouette'] < 0.1:
        conclusions.append(f"2. **无聚类结构**: 开奖数据轮廓系数={clust['best_silhouette']:.4f}，"
                           f"不存在自然分组——开奖结果在高维空间中近似均匀分布。")
    else:
        conclusions.append(f"2. **存在聚类**: 开奖数据呈现{clust['optimal_k']}个自然簇"
                           f"（轮廓系数={clust['best_silhouette']:.3f}），可利用簇特征进行预测。")

    # PCA维度
    pca = hist_results['pca']
    conclusions.append(f"3. **有效维度**: 开奖数据需{pca['n_components_90pct']}维保留90%方差"
                       f"（预测仅需{pool_results.get('latest_date', '?')}），"
                       f"开奖远比预测\"自由\"，这是预测困难的根本原因。")

    # 预测偏差
    conclusions.append(f"4. **预测偏置**: 偏置比={joint_results['bias_ratio']:.2f}，"
                       + ("模型整体指向合理。" if joint_results['bias_ratio'] < 1.0
                          else "模型存在系统偏差，需要校准。"))

    # 缩池效果
    if pool_results.get('backtest'):
        best_pool = max(pool_results['backtest'].items(),
                        key=lambda x: x[1]['hit_rate'])
        conclusions.append(f"5. **最优缩池**: {best_pool[0]}命中率{best_pool[1]['hit_rate'] * 100:.1f}%"
                           f"（vs随机基准25%），通过高维约束筛选提升了预测密度。")

    for c in conclusions:
        lines.append(c)
        lines.append("")

    lines.append("> **核心发现**: 历史开奖在80维空间中高度随机（无低维流形），但预测存在系统性结构。")
    lines.append("> 通过预测-历史频率校准+异常检测+共现约束，可以有效缩小选号池并提升命中密度。")
    lines.append("> 关键不在于预测\"对\"的号码，而在于排除\"错\"的号码。")
    lines.append("")

    return "\n".join(lines)


def generate_report_section(all_results):
    """生成报告Markdown"""
    pca = all_results['pca']
    svd = all_results['svd']
    traj = all_results['trajectory']
    clust = all_results['clustering']
    info = all_results['information_theory']
    geom = all_results['quantile_geometry']
    hitcorr = all_results['hitrate_correlation']
    thermo = all_results['thermodynamics']
    regime = all_results['regime_detection']
    pred_geom = all_results['predictive_geometry']

    lines = []
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 12. 高维分位向量空间分析")
    lines.append("")
    lines.append("> **方法论**: 将WeightedEnsemble的9个分位预测（每个20个号码）编码为80维二进制向量，")
    lines.append("> 拼接为720维特征向量，映射到高维空间进行降维、聚类、流形分析、信息论分析和轨迹追踪。")
    lines.append("> 通过多种高阶数学工具揭示预测结构的深层模式。")
    lines.append("")

    # 12.1 PCA
    lines.append("### 12.1 主成分分析（PCA）降维")
    lines.append("")
    lines.append(f"720维特征空间经PCA降维后：")
    lines.append("")
    lines.append("| 主成分 | 解释方差比 | 累积方差 |")
    lines.append("|--------|-----------|---------|")
    for i in range(min(8, len(pca['explained_variance_ratio']))):
        lines.append(f"| PC{i + 1} | {pca['explained_variance_ratio'][i]:.4f} ({pca['explained_variance_ratio'][i] * 100:.1f}%) | {pca['cumulative_variance'][i] * 100:.1f}% |")
    lines.append("")
    lines.append(f"- **90%方差所需维度**: {pca['n_components_90pct']}个主成分")
    lines.append(f"- **95%方差所需维度**: {pca['n_components_95pct']}个主成分")
    lines.append("")

    # PC解释
    lines.append("**主成分语义解读**：")
    lines.append("")
    for interp in pca['pc_interpretations']:
        top_nums = interp['top_numbers'][:5]
        lines.append(f"- **PC{interp['pc']}**关键号码: {top_nums}，分位方差分布: "
                     f"低分位={interp['quantile_variance'][0]:.4f}, "
                     f"中分位={interp['quantile_variance'][4]:.4f}, "
                     f"高分位={interp['quantile_variance'][8]:.4f}")
    lines.append("")

    # 洞见
    if pca['n_components_90pct'] <= 5:
        lines.append(f"> **洞见**: 720维空间可有效压缩至{pca['n_components_90pct']}维（保留90%信息），")
        lines.append(f"> 说明9个分位的预测高度冗余，真正的\"自由度\"非常有限。")
    else:
        lines.append(f"> **洞见**: 需要{pca['n_components_90pct']}个主成分才能保留90%方差，")
        lines.append(f"> 说明分位间存在较丰富的差异化信息。")
    lines.append("")

    # 12.2 SVD
    lines.append("### 12.2 奇异值谱分析（SVD）")
    lines.append("")
    lines.append(f"对每天的9×80分位矩阵进行SVD分解：")
    lines.append("")
    lines.append(f"- **平均有效秩**: {svd['avg_effective_rank']:.2f} ± {svd['std_effective_rank']:.2f}")
    lines.append(f"- **平均奇异值集中度**: {svd['avg_concentration']:.4f} (top-1奇异值占比)")
    lines.append(f"- **有效秩时间趋势**: 斜率={svd['rank_trend']:.4f}/天")
    lines.append("")

    # 展示几个日期的奇异值
    sample_dates = sorted(svd['per_date'].keys())
    if len(sample_dates) >= 3:
        for d in [sample_dates[0], sample_dates[len(sample_dates) // 2], sample_dates[-1]]:
            sv = svd['per_date'][d]
            sv_str = ", ".join([f"{v:.2f}" for v in sv['singular_values'][:5]])
            lines.append(f"- {d}: 奇异值=[{sv_str}], 有效秩={sv['effective_rank']}, 条件数={sv['condition_number']:.1f}")
    lines.append("")

    if svd['avg_effective_rank'] < 4:
        lines.append(f"> **洞见**: 平均有效秩仅{svd['avg_effective_rank']:.1f}（满秩9），说明9个分位的预测本质上")
        lines.append(f"> 可以由{int(svd['avg_effective_rank'])}个独立\"基向量\"线性组合生成。分位间存在强线性依赖。")
    else:
        lines.append(f"> **洞见**: 有效秩{svd['avg_effective_rank']:.1f}/9较高，分位间有较好的独立性。")
    lines.append("")

    # 12.3 轨迹分析
    lines.append("### 12.3 PCA空间时序轨迹分析")
    lines.append("")
    lines.append(f"在前3个主成分构成的空间中追踪预测的逐日运动：")
    lines.append("")
    lines.append(f"| 指标 | 值 | 含义 |")
    lines.append(f"|------|------|------|")
    lines.append(f"| 平均移动速度 | {traj['avg_velocity']:.4f} | 每天预测变化幅度 |")
    lines.append(f"| 速度标准差 | {traj['std_velocity']:.4f} | 变化稳定性 |")
    lines.append(f"| 最大变化日 | {traj['max_velocity_date']} | 预测剧烈变化 |")
    lines.append(f"| 最小变化日 | {traj['min_velocity_date']} | 预测最稳定 |")
    lines.append(f"| 平均曲率 | {traj['avg_curvature']:.4f} rad | 轨迹弯曲程度 |")
    lines.append(f"| 曲折度 | {traj['tortuosity']:.2f} | 路径/位移比 (1=直线) |")
    lines.append(f"| PC1线性趋势 | 斜率={traj['pc1_slope']:.4f}, R²={traj['pc1_r_squared']:.4f} | 主方向漂移 |")
    lines.append("")

    if traj['tortuosity'] > 3:
        lines.append(f"> **洞见**: 曲折度={traj['tortuosity']:.1f}>>1，预测在高维空间中走的是\"之字形\"而非直线，")
        lines.append(f"> 说明模型不断在不同预测策略间震荡，缺乏稳定的长期趋势。")
    elif traj['tortuosity'] < 1.5:
        lines.append(f"> **洞见**: 曲折度={traj['tortuosity']:.1f}≈1，预测沿稳定方向漂移，存在结构性变化趋势。")
    else:
        lines.append(f"> **洞见**: 曲折度={traj['tortuosity']:.1f}，预测路径中度弯曲，存在阶段性方向转换。")
    lines.append("")

    # 12.4 聚类
    lines.append("### 12.4 时间聚类分析")
    lines.append("")
    lines.append(f"使用K-Means对37天的720维特征进行聚类：")
    lines.append("")
    lines.append(f"- **最优簇数**: K={clust['optimal_k']} (轮廓系数={clust['best_silhouette']:.4f})")
    lines.append("")
    lines.append("| K | 轮廓系数 |")
    lines.append("|---|---------|")
    for k, s in sorted(clust['silhouette_scores'].items()):
        marker = " ← 最优" if k == clust['optimal_k'] else ""
        lines.append(f"| {k} | {s:.4f}{marker} |")
    lines.append("")

    lines.append("**各簇日期分布**：")
    lines.append("")
    for c, c_dates in sorted(clust['clusters'].items()):
        coherence_info = ""
        if c in clust.get('temporal_coherence', {}):
            tc = clust['temporal_coherence'][c]
            coherence_info = f" (平均间距={tc['avg_gap']:.1f}天" + \
                             (", 连续" if tc['is_contiguous'] else ", 不连续") + ")"
        lines.append(f"- 簇{c}: {len(c_dates)}天{coherence_info}")
        # 显示日期，每行最多5个
        for i in range(0, len(c_dates), 5):
            chunk = c_dates[i:i + 5]
            lines.append(f"  - {', '.join(chunk)}")
    lines.append("")

    is_temporal = any(
        clust.get('temporal_coherence', {}).get(c, {}).get('is_contiguous', False)
        for c in clust['clusters']
    )
    if is_temporal:
        lines.append("> **洞见**: 聚类呈现时间连续性，说明预测模式随时间平滑演变，而非随机跳跃。")
    else:
        lines.append("> **洞见**: 聚类不完全按时间连续，说明存在预测模式的\"回访\"——")
        lines.append("> 某些天的预测结构会回到之前已见的模式。")
    lines.append("")

    # 12.5 信息论
    lines.append("### 12.5 信息论分析")
    lines.append("")
    lines.append(f"**号码选择多样性**：")
    lines.append("")
    # 展示几个日期的信息论指标
    entropy_data = info['entropy_by_date']
    sample_keys = sorted(entropy_data.keys())
    lines.append("| 日期 | Shannon熵 | 覆盖号码数 | 高共识号码 | 罕见号码 |")
    lines.append("|------|----------|-----------|-----------|---------|")
    for d in [sample_keys[0], sample_keys[len(sample_keys) // 4],
              sample_keys[len(sample_keys) // 2],
              sample_keys[3 * len(sample_keys) // 4], sample_keys[-1]]:
        e = entropy_data[d]
        lines.append(f"| {d} | {e['entropy']:.2f} | {e['n_unique_numbers']} | {e['n_consensus']} | {e['n_rare']} |")
    lines.append("")

    lines.append(f"- **平均Shannon熵**: {info['avg_entropy']:.2f} bits")
    lines.append(f"- **平均KL散度(vs均匀分布)**: {info['avg_kl_divergence']:.4f}")
    lines.append(f"- **熵时间趋势**: 斜率={info['entropy_trend']['slope']:.4f}, p={info['entropy_trend']['p_value']:.4f}")
    lines.append(f"- **多样性趋势**: 斜率={info['diversity_trend']['slope']:.4f}, p={info['diversity_trend']['p_value']:.4f}")
    lines.append("")

    # 互信息矩阵
    lines.append("**分位间互信息矩阵**（越大=越相似）：")
    lines.append("")
    header = "| | " + " | ".join([f"q{q}" for q in QUANTILES]) + " |"
    lines.append(header)
    lines.append("|" + "---|" * (len(QUANTILES) + 1))
    for i, q1 in enumerate(QUANTILES):
        row = f"| q{q1} |"
        for j, q2 in enumerate(QUANTILES):
            val = info['mi_matrix'][i][j]
            row += f" {val:.3f} |"
        lines.append(row)
    lines.append("")

    if info['entropy_trend']['p_value'] < 0.05:
        direction = "增加" if info['entropy_trend']['slope'] > 0 else "减少"
        lines.append(f"> **洞见**: 预测熵显著{direction}（p={info['entropy_trend']['p_value']:.4f}），")
        lines.append(f"> 说明模型的预测{'越来越分散' if info['entropy_trend']['slope'] > 0 else '越来越集中'}。")
    else:
        lines.append(f"> **洞见**: 预测熵无显著时间趋势（p={info['entropy_trend']['p_value']:.4f}），信息量保持稳定。")
    lines.append("")

    # 12.6 分位几何
    lines.append("### 12.6 分位间几何关系")
    lines.append("")
    lines.append("**Jaccard相似度矩阵**（分位间号码重叠度）：")
    lines.append("")
    header = "| | " + " | ".join([f"q{q}" for q in QUANTILES]) + " |"
    lines.append(header)
    lines.append("|" + "---|" * (len(QUANTILES) + 1))
    for i, q1 in enumerate(QUANTILES):
        row = f"| q{q1} |"
        for j, q2 in enumerate(QUANTILES):
            val = geom['jaccard_matrix'][i][j]
            row += f" {val:.3f} |"
        lines.append(row)
    lines.append("")

    lines.append(f"- **分位跨度**（q0.1↔q0.9 Hamming距离）: 均值={geom['avg_quantile_span']:.4f}, "
                 f"标准差={geom['std_quantile_span']:.4f}")
    lines.append(f"- **跨度时间趋势**: 斜率={geom['span_trend']:.6f}/天")
    lines.append("")

    # 分位嵌入稳定性
    lines.append("**各分位嵌入空间稳定性**：")
    lines.append("")
    lines.append("| 分位 | 位置散布度 | 质心标准差 |")
    lines.append("|------|-----------|-----------|")
    for q in QUANTILES:
        qk = str(q)
        if qk in geom['quantile_stability']:
            qs = geom['quantile_stability'][qk]
            lines.append(f"| q{q} | {qs['spread']:.4f} | {qs['centroid_std']:.4f} |")
    lines.append("")

    # 找最稳定和最不稳定分位
    stab = geom['quantile_stability']
    if stab:
        most_stable = min(stab, key=lambda k: stab[k]['spread'])
        least_stable = max(stab, key=lambda k: stab[k]['spread'])
        lines.append(f"> **洞见**: q{most_stable}最稳定（散布={stab[most_stable]['spread']:.4f}），")
        lines.append(f"> q{least_stable}最不稳定（散布={stab[least_stable]['spread']:.4f}）。")
        lines.append(f"> 极端分位(0.1/0.9)通常更不稳定，中间分位更稳定。")
    lines.append("")

    # 12.7 命中率关联
    lines.append("### 12.7 高维特征与命中率关联分析")
    lines.append("")
    if 'error' not in hitcorr:
        lines.append(f"**整体平均命中率**: {hitcorr['overall_avg_hitrate'] * 100:.2f}%")
        lines.append("")

        lines.append("**各分位平均命中率**：")
        lines.append("")
        lines.append("| 分位 | 平均命中率 | vs基准(25%) |")
        lines.append("|------|-----------|-----------|")
        for q in sorted(hitcorr['quantile_avg_hitrates'].keys()):
            hr = hitcorr['quantile_avg_hitrates'][q]
            diff = (hr - 0.25) * 100
            marker = "+" if diff > 0 else ""
            lines.append(f"| q{q} | {hr * 100:.2f}% | {marker}{diff:.2f}pp |")
        lines.append("")

        lines.append("**高维特征-命中率相关性**：")
        lines.append("")
        lines.append("| 特征 | Pearson相关系数 | p值 | 显著? |")
        lines.append("|------|---------------|------|-------|")

        correlations = [
            ("号码多样性(唯一号码数)", hitcorr['entropy_vs_hitrate']),
            ("SVD集中度", hitcorr['concentration_vs_hitrate']),
            ("分位共识度", hitcorr['consensus_vs_hitrate']),
            ("预测变化速度", hitcorr['velocity_vs_hitrate']),
            ("号码新鲜度", hitcorr['freshness_vs_hitrate']),
        ]
        for name, corr_data in correlations:
            sig = "**是**" if corr_data['p_value'] < 0.05 else "否"
            lines.append(f"| {name} | {corr_data['correlation']:.4f} | {corr_data['p_value']:.4f} | {sig} |")
        lines.append("")

        # PC与命中率
        lines.append("**主成分-命中率相关性**：")
        lines.append("")
        lines.append("| 主成分 | 相关系数 | p值 |")
        lines.append("|--------|---------|------|")
        for pc in hitcorr['pc_correlations']:
            lines.append(f"| PC{pc['pc']} | {pc['correlation']:.4f} | {pc['p_value']:.4f} |")
        lines.append("")

        # 找显著相关
        sig_corrs = [c for name, c in correlations if c['p_value'] < 0.1]
        sig_pcs = [pc for pc in hitcorr['pc_correlations'] if pc['p_value'] < 0.1]
        if sig_corrs or sig_pcs:
            lines.append("> **洞见**: 发现以下特征与命中率存在关联（p<0.1）：")
            for name, c in correlations:
                if c['p_value'] < 0.1:
                    direction = "正相关" if c['correlation'] > 0 else "负相关"
                    lines.append(f"> - {name}与命中率{direction}（r={c['correlation']:.3f}）")
            for pc in sig_pcs:
                direction = "正相关" if pc['correlation'] > 0 else "负相关"
                lines.append(f"> - PC{pc['pc']}与命中率{direction}（r={pc['correlation']:.3f}）")
        else:
            lines.append("> **洞见**: 未发现高维特征与命中率的显著线性关联，")
            lines.append("> 说明预测质量不取决于单一的结构性特征，而可能依赖更复杂的非线性组合。")
    else:
        lines.append("数据不足，无法进行关联分析。")
    lines.append("")

    # 12.8 号码热力学
    lines.append("### 12.8 号码热力学分析")
    lines.append("")
    lines.append("将号码视为\"粒子\"，研究其在9个分位空间中的活跃度和行为模式：")
    lines.append("")
    lines.append(f"- **热门号码**（平均6+/9分位选中）: {thermo['hot_numbers']}")
    lines.append(f"- **温和号码**（3-5/9分位选中）: {thermo['warm_numbers']}")
    lines.append(f"- **冷门号码**（1-2/9分位选中）: {thermo['cold_numbers']}")
    lines.append(f"- **冻结号码**（从未选中）: {thermo['frozen_numbers']}")
    lines.append("")

    lines.append("**波动最大的号码（高\"温度\"）**：")
    lines.append("")
    lines.append("| 号码 | 活跃度标准差 |")
    lines.append("|------|------------|")
    for num, vol in thermo['number_volatility_top10']:
        lines.append(f"| {num} | {vol:.3f} |")
    lines.append("")

    if thermo['phase_transitions']:
        lines.append("**号码\"相变\"事件**（活跃度突变≥4）：")
        lines.append("")
        for num, transitions in sorted(thermo['phase_transitions'].items(), key=lambda x: int(x[0])):
            for t in transitions:
                direction = "升温" if t['change'] > 0 else "降温"
                lines.append(f"- 号码{num}: {t['date']} {direction} ({t['from']}→{t['to']})")
        lines.append("")

    lines.append("**号码共现分析**（TOP-10高频共现对）：")
    lines.append("")
    lines.append("| 号码对 | 共现频率 |")
    lines.append("|--------|---------|")
    for n1, n2, freq in thermo['top_cooccurrence_pairs'][:10]:
        lines.append(f"| ({n1}, {n2}) | {freq:.3f} |")
    lines.append("")

    lines.append(f"- **热门号码\"引力\"**: 热门对共现频率={thermo['hot_pair_gravity']:.3f}, "
                 f"总体平均={thermo['all_pair_avg']:.3f}, "
                 f"引力比={thermo['gravity_ratio']:.2f}x")
    lines.append("")

    if thermo['gravity_ratio'] > 1.2:
        lines.append(f"> **洞见**: 热门号码引力比={thermo['gravity_ratio']:.2f}x>1.2，")
        lines.append(f"> 说明高频号码倾向于\"抱团出现\"——当一个热门号码被多个分位选中时，")
        lines.append(f"> 其他热门号码也更可能被选中。这反映了模型的系统性偏好。")
    elif thermo['gravity_ratio'] < 0.8:
        lines.append(f"> **洞见**: 热门号码引力比={thermo['gravity_ratio']:.2f}x<0.8，")
        lines.append(f"> 热门号码间存在\"排斥效应\"，说明分位倾向于分散选择号码。")
    lines.append("")

    # 12.9 体制转换
    lines.append("### 12.9 预测体制转换检测")
    lines.append("")
    if 'error' not in regime:
        lines.append(f"使用7天滑动窗口检测预测模式的结构性变化：")
        lines.append("")
        lines.append(f"- **检测到的体制数**: {regime['n_regimes']}")
        lines.append(f"- **变点阈值**: {regime['threshold']:.4f}")
        lines.append("")

        if regime['change_points']:
            lines.append("**检测到的变点**：")
            lines.append("")
            for cp in regime['change_points']:
                lines.append(f"- {cp[0]}: 变化强度={cp[1]:.4f}")
            lines.append("")

        lines.append("**各体制详情**：")
        lines.append("")
        lines.append("| 体制 | 起始 | 结束 | 天数 | 内部方差 |")
        lines.append("|------|------|------|------|---------|")
        for i, r in enumerate(regime['regimes']):
            lines.append(f"| R{i + 1} | {r['start']} | {r['end']} | {r['n_days']} | {r['avg_internal_variance']:.4f} |")
        lines.append("")

        if len(regime['change_points']) > 0:
            lines.append(f"> **洞见**: 检测到{len(regime['change_points'])}个变点，说明模型预测并非平稳过程，")
            lines.append(f"> 存在周期性的结构调整。在变点附近应特别注意策略切换。")
        else:
            lines.append("> **洞见**: 未检测到显著变点，预测模式在整个分析期间保持相对稳定。")
    else:
        lines.append("数据不足，无法进行体制检测。")
    lines.append("")

    # 12.10 预测几何
    lines.append("### 12.10 预测-开奖几何距离分析")
    lines.append("")
    if 'error' not in pred_geom:
        lines.append("在80维空间中分析预测向量与实际开奖向量的几何关系：")
        lines.append("")
        lines.append("**各分位与实际开奖的平均夹角**：")
        lines.append("")
        lines.append("| 分位 | 平均夹角(度) | 距离评级 |")
        lines.append("|------|------------|---------|")
        for q in sorted(pred_geom['avg_angles'].keys()):
            angle = pred_geom['avg_angles'][q]
            rating = "近" if angle < 60 else "中" if angle < 70 else "远"
            lines.append(f"| q{q} | {angle:.2f}° | {rating} |")
        lines.append("")

        lines.append(f"- **最接近实际开奖的分位**: q{pred_geom['best_quantile_angle']}")
        lines.append(f"- **分位子空间平均距离**: {pred_geom['avg_subspace_distance']:.4f}")
        lines.append(f"- **9分位联合覆盖率**: {pred_geom['avg_coverage'] * 100:.1f}% ± {pred_geom['std_coverage'] * 100:.1f}%")
        lines.append(f"- **覆盖率趋势**: 斜率={pred_geom['coverage_trend']:.6f}/天")
        lines.append("")

        lines.append(f"> **洞见**: 9个分位联合覆盖了实际开奖号码的{pred_geom['avg_coverage'] * 100:.1f}%，")
        if pred_geom['avg_coverage'] > 0.8:
            lines.append(f"> 这说明开奖号码主要落在分位预测的\"凸包\"内，模型具有较好的包围性。")
        elif pred_geom['avg_coverage'] > 0.6:
            lines.append(f"> 但仍有{(1 - pred_geom['avg_coverage']) * 100:.1f}%的号码完全在预测范围外，")
            lines.append(f"> 这部分\"盲区号码\"是模型改进的关键方向。")
        else:
            lines.append(f"> 覆盖不足，大量开奖号码在预测盲区。")
    else:
        lines.append("数据不足，无法进行几何分析。")
    lines.append("")

    # 12.11 综合结论
    lines.append("### 12.11 高维分析综合结论")
    lines.append("")
    lines.append("基于以上高阶分析，得出以下核心洞见：")
    lines.append("")

    conclusions = []

    # 结论1：维度压缩
    conclusions.append(
        f"1. **维度冗余**: 720维特征可压缩至{pca['n_components_90pct']}维（保留90%方差），"
        f"9个分位的预测存在大量冗余信息。有效自由度仅约{svd['avg_effective_rank']:.0f}维（SVD有效秩），"
        f"意味着大部分分位提供的是\"回声\"而非新信息。"
    )

    # 结论2：轨迹特征
    conclusions.append(
        f"2. **预测漂移**: 预测在高维空间中的曲折度={traj['tortuosity']:.1f}，"
        + ("轨迹高度蜿蜒，模型在不同策略间反复摇摆。" if traj['tortuosity'] > 3
           else "轨迹较为平滑，模型沿相对稳定方向演化。" if traj['tortuosity'] < 2
           else "轨迹中度弯曲，存在阶段性的方向调整。")
    )

    # 结论3：聚类发现
    conclusions.append(
        f"3. **模式聚类**: 37天的预测自然分为{clust['optimal_k']}个簇"
        f"（轮廓系数={clust['best_silhouette']:.3f}），"
        + ("簇内时间连续性强，预测模式按时间演变。" if is_temporal
           else "簇内时间不连续，存在模式的重复与回访。")
    )

    # 结论4：信息论
    conclusions.append(
        f"4. **信息结构**: 平均Shannon熵={info['avg_entropy']:.1f} bits，"
        f"KL散度={info['avg_kl_divergence']:.4f}。"
        + (f"熵随时间{'增加' if info['entropy_trend']['slope'] > 0 else '减少'}（显著），"
           f"模型预测的{'分散化' if info['entropy_trend']['slope'] > 0 else '集中化'}趋势明显。"
           if info['entropy_trend']['p_value'] < 0.05
           else "熵保持稳定，模型信息输出量无显著变化。")
    )

    # 结论5：热力学
    conclusions.append(
        f"5. **号码生态**: 热门号码{len(thermo['hot_numbers'])}个，冷门号码{len(thermo['cold_numbers'])}个，"
        f"冻结号码{len(thermo['frozen_numbers'])}个。热门号码引力比={thermo['gravity_ratio']:.2f}x，"
        + ("存在\"抱团效应\"。" if thermo['gravity_ratio'] > 1.2
           else "存在\"排斥效应\"。" if thermo['gravity_ratio'] < 0.8
           else "分布较为均匀。")
    )

    # 结论6：预测几何
    if 'error' not in pred_geom:
        conclusions.append(
            f"6. **预测几何**: 最优分位q{pred_geom['best_quantile_angle']}与实际开奖夹角最小，"
            f"9分位联合覆盖率={pred_geom['avg_coverage'] * 100:.1f}%。"
            + ("模型有良好的\"包围性\"。" if pred_geom['avg_coverage'] > 0.8
               else f"仍有{(1 - pred_geom['avg_coverage']) * 100:.1f}%的开奖号码在预测盲区。")
        )

    # 结论7：体制转换
    if 'error' not in regime and regime['change_points']:
        cp_dates_str = ", ".join([cp[0] for cp in regime['change_points']])
        conclusions.append(
            f"7. **体制转换**: 检测到{len(regime['change_points'])}个变点（{cp_dates_str}），"
            f"预测模式并非平稳，存在结构性跳变。在变点附近的预测质量可能波动较大。"
        )

    for c in conclusions:
        lines.append(c)
        lines.append("")

    # 策略建议
    lines.append("**策略建议**：")
    lines.append("")
    lines.append(f"- 由于分位冗余度高（有效秩~{svd['avg_effective_rank']:.0f}），建议仅使用2-3个\"独立性\"最高的分位组合，"
                 f"避免信息过拟合。")

    if 'error' not in pred_geom and pred_geom['avg_coverage'] < 0.85:
        lines.append(f"- 联合覆盖率{pred_geom['avg_coverage'] * 100:.1f}%意味着需要引入非WeightedEnsemble模型"
                     f"补充预测盲区。")

    if thermo['gravity_ratio'] > 1.2:
        lines.append(f"- 热门号码抱团效应明显，实际投注时应适当增加冷门号码的权重以提高覆盖面。")

    if 'error' not in regime and regime['change_points']:
        lines.append(f"- 关注体制转换信号，在变点附近适当降低仓位或切换策略。")

    # 找命中率最相关的特征
    if 'error' not in hitcorr:
        best_feature = None
        best_p = 1.0
        for name, c in [("号码多样性", hitcorr['entropy_vs_hitrate']),
                         ("SVD集中度", hitcorr['concentration_vs_hitrate']),
                         ("分位共识度", hitcorr['consensus_vs_hitrate']),
                         ("预测变化速度", hitcorr['velocity_vs_hitrate']),
                         ("号码新鲜度", hitcorr['freshness_vs_hitrate'])]:
            if c['p_value'] < best_p:
                best_p = c['p_value']
                best_feature = (name, c)
        if best_feature and best_p < 0.1:
            direction = "高" if best_feature[1]['correlation'] > 0 else "低"
            lines.append(f"- {best_feature[0]}与命中率最相关（r={best_feature[1]['correlation']:.3f}），"
                         f"{direction}{best_feature[0]}的日子更可能命中。")

    lines.append("")
    lines.append(f"> **核心发现**: 高维分析揭示WeightedEnsemble的9个分位预测本质上是一个低维流形（~{svd['avg_effective_rank']:.0f}维）上的运动，")
    lines.append(f"> 大部分分位提供冗余信息。最优策略是识别少数\"信息独立\"的分位，结合跨模型预测来覆盖盲区。")
    lines.append("")

    return "\n".join(lines)


def main():
    print("=" * 60)
    print("高维分位向量空间分析 + 历史开奖高维分析")
    print("=" * 60)

    # 加载数据
    print("\n[1/14] 加载数据...")
    lottery_df = load_lottery_data()
    predictions = load_weighted_ensemble_predictions('2026-01-02', '2026-02-08')
    print(f"  加载 {len(predictions)} 天的WeightedEnsemble预测")
    print(f"  开奖数据: {len(lottery_df)} 期")

    # 构建特征矩阵
    print("[2/14] 构建高维特征矩阵...")
    dates, binary_per_quantile, flat_features, quantile_matrices = build_feature_matrices(predictions)
    print(f"  特征维度: {len(flat_features[dates[0]])} (9分位 × 80号码)")

    # PCA分析
    print("[3/14] PCA降维分析...")
    pca_results, X_pca, pca_model = analysis_pca(dates, flat_features)
    print(f"  90%方差: {pca_results['n_components_90pct']}个PC, "
          f"PC1解释{pca_results['explained_variance_ratio'][0] * 100:.1f}%")

    # SVD分析
    print("[4/14] SVD奇异值谱分析...")
    svd_results = analysis_svd_per_date(dates, quantile_matrices)
    print(f"  平均有效秩: {svd_results['avg_effective_rank']:.2f}")

    # 轨迹分析
    print("[5/14] PCA空间轨迹分析...")
    traj_results = analysis_trajectory(dates, X_pca)
    print(f"  曲折度: {traj_results['tortuosity']:.2f}, "
          f"最大变化: {traj_results['max_velocity_date']}")

    # 聚类分析
    print("[6/14] 聚类分析...")
    clust_results = analysis_clustering(dates, X_pca, flat_features)
    print(f"  最优K={clust_results['optimal_k']}, "
          f"轮廓系数={clust_results['best_silhouette']:.4f}")

    # 信息论分析
    print("[7/14] 信息论分析...")
    info_results = analysis_information_theory(dates, binary_per_quantile, quantile_matrices)
    print(f"  平均熵: {info_results['avg_entropy']:.2f} bits")

    # 分位几何分析
    print("[8/14] 分位间几何关系分析...")
    geom_results = analysis_quantile_geometry(dates, binary_per_quantile, quantile_matrices)
    print(f"  平均分位跨度: {geom_results['avg_quantile_span']:.4f}")

    # 命中率关联
    print("[9/14] 高维特征-命中率关联分析...")
    hitcorr_results = analysis_hitrate_correlation(
        dates, flat_features, quantile_matrices,
        binary_per_quantile, predictions, lottery_df
    )
    if 'error' not in hitcorr_results:
        print(f"  整体平均命中率: {hitcorr_results['overall_avg_hitrate'] * 100:.2f}%")

    # 号码热力学
    print("[10/14] 号码热力学分析...")
    thermo_results = analysis_number_thermodynamics(dates, binary_per_quantile, quantile_matrices)
    print(f"  热门号码: {len(thermo_results['hot_numbers'])}个, "
          f"冻结号码: {len(thermo_results['frozen_numbers'])}个")

    # 体制检测
    print("[11/14] 体制转换检测...")
    regime_results = analysis_regime_detection(dates, X_pca, flat_features)
    if 'error' not in regime_results:
        print(f"  检测到{len(regime_results.get('change_points', []))}个变点")

    # 预测几何
    print("[12/14] 预测-开奖几何分析...")
    pred_geom_results = analysis_predictive_geometry(dates, predictions, lottery_df)
    if 'error' not in pred_geom_results:
        print(f"  最优分位: q{pred_geom_results['best_quantile_angle']}, "
              f"覆盖率: {pred_geom_results['avg_coverage'] * 100:.1f}%")

    # ========== 新增: 历史开奖高维分析 ==========
    print("[13/14] 历史开奖高维空间分析...")
    hist_results, hist_X, hist_X_pca, hist_pca, hist_dates, hist_draws = \
        analysis_historical_draws(lottery_df, n_recent=365)
    print(f"  分析 {len(hist_dates)} 期开奖")
    print(f"  PCA 90%方差: {hist_results['pca']['n_components_90pct']}个PC")
    print(f"  聚类: K={hist_results['clustering']['optimal_k']}, "
          f"轮廓={hist_results['clustering']['best_silhouette']:.4f}")
    freq = hist_results['frequency']
    print(f"  频率均匀性: χ²={freq['chi2_statistic']:.1f}, p={freq['chi2_p_value']:.4f}"
          f" ({'均匀' if freq['is_uniform'] else '不均匀'})")

    # 联合空间分析
    print("[13.5/14] 预测-开奖联合空间分析...")
    joint_results = analysis_joint_space(predictions, lottery_df, dates)
    print(f"  偏置比: {joint_results['bias_ratio']:.2f}")
    print(f"  过度预测号码: {joint_results['over_predicted']}")
    print(f"  高置信度池: {joint_results['high_confidence_pool']}")

    # 缩池策略
    print("[13.8/14] 加载多模型预测 & 选号池优化...")
    multi_model_preds = load_all_models_predictions('2026-01-02', '2026-02-08')
    print(f"  加载 {len(multi_model_preds)} 天的多模型预测")
    if multi_model_preds:
        sample_date = list(multi_model_preds.keys())[0]
        print(f"  模型数量: {len(multi_model_preds[sample_date])} (样例: {sample_date})")

    pool_results = analysis_pool_shrinking(predictions, lottery_df, dates,
                                            hist_results, joint_results,
                                            multi_model_preds=multi_model_preds)
    if 'error' not in pool_results:
        print(f"  精选15码: {pool_results['pool_15']}")
        print(f"  标准20码: {pool_results['pool_20']}")

    # 贪心扩展优化
    greedy_results = None
    if 'error' not in pool_results:
        print("[13.9/14] 贪心扩展优化池...")
        greedy_results = greedy_pool_expansion(
            pool_results['pool_15'], predictions, lottery_df, dates,
            pool_results['scores'], max_size=35
        )
        if 'error' not in greedy_results:
            print(f"  30码优化池: {greedy_results['pool_30_optimized']}")
            print(f"  35码优化池: {greedy_results['pool_35_optimized']}")
            for name, bt in greedy_results['optimized_backtest'].items():
                print(f"  {name}命中率: {bt['hit_rate']*100:.1f}%")

    # 生成报告
    print("\n[14/14] 生成报告...")
    all_results = {
        'pca': pca_results,
        'svd': svd_results,
        'trajectory': traj_results,
        'clustering': clust_results,
        'information_theory': info_results,
        'quantile_geometry': geom_results,
        'hitrate_correlation': hitcorr_results,
        'thermodynamics': thermo_results,
        'regime_detection': regime_results,
        'predictive_geometry': pred_geom_results,
    }

    # 确定下一期日期
    next_date_str = "2026-02-08"
    if dates:
        from datetime import datetime as dt
        last = dt.strptime(dates[-1], '%Y-%m-%d')
        next_date_str = (last + timedelta(days=1)).strftime('%Y-%m-%d')

    report_section_12 = generate_report_section(all_results)
    report_section_13 = generate_report_section_historical(
        hist_results, joint_results, pool_results, next_date_str,
        greedy_results=greedy_results
    )

    full_report = report_section_12 + "\n" + report_section_13

    # 保存JSON结果
    json_path = FORECASTED_DIR / "highdim_analysis_results.json"
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, set):
            return sorted(list(obj))
        return obj

    # 过滤掉不可序列化的内容，只保存关键结果
    safe_results = {
        'pca_summary': {
            'n_components_90pct': pca_results['n_components_90pct'],
            'explained_variance_ratio': pca_results['explained_variance_ratio'][:10],
        },
        'svd_summary': {
            'avg_effective_rank': svd_results['avg_effective_rank'],
            'avg_concentration': svd_results['avg_concentration'],
        },
        'trajectory_summary': {
            'tortuosity': traj_results['tortuosity'],
            'avg_velocity': traj_results['avg_velocity'],
        },
        'clustering_summary': {
            'optimal_k': clust_results['optimal_k'],
            'best_silhouette': clust_results['best_silhouette'],
        },
        'joint_summary': {
            'bias_ratio': joint_results['bias_ratio'],
            'over_predicted': joint_results['over_predicted'],
            'high_confidence_pool': joint_results['high_confidence_pool'],
        },
        'pool_results': {
            'pool_15': pool_results.get('pool_15', []),
            'pool_20': pool_results.get('pool_20', []),
            'pool_25': pool_results.get('pool_25', []),
            'pool_30': pool_results.get('pool_30', []),
            'backtest': pool_results.get('backtest', {}),
            'pool_30_optimized': greedy_results.get('pool_30_optimized', []) if greedy_results else [],
            'pool_35_optimized': greedy_results.get('pool_35_optimized', []) if greedy_results else [],
            'optimized_backtest': greedy_results.get('optimized_backtest', {}) if greedy_results else {},
        },
    }
    with open(json_path, 'w') as f:
        json.dump(safe_results, f, indent=2, default=convert, ensure_ascii=False)
    print(f"  JSON结果已保存: {json_path}")

    # 输出报告到stdout
    print("\n" + "=" * 60)
    print("报告内容：")
    print("=" * 60)
    print(full_report)

    # 保存报告片段
    report_path = FORECASTED_DIR / "HIGHDIM_ANALYSIS_SECTION.md"
    with open(report_path, 'w') as f:
        f.write(full_report)
    print(f"\n报告片段已保存: {report_path}")

    return full_report


if __name__ == '__main__':
    main()
