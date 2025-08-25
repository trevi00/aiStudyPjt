#!/usr/bin/env python3
"""
Day 20 실습: 통계적 추론과 신뢰구간
점추정, 구간추정, 부트스트랩 방법, 비모수 통계를 포함한 종합적 통계 추론 실습
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import norm, t, chi2, f
from sklearn.utils import resample
from sklearn.linear_model import LinearRegression
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.figsize'] = (12, 8)

class StatisticalInference:
    """통계적 추론 기법들"""
    
    @staticmethod
    def point_estimates(data):
        """점추정량들 계산"""
        estimates = {
            'mean': np.mean(data),
            'median': np.median(data),
            'mode': stats.mode(data)[0][0] if len(data) > 1 else data[0],
            'variance': np.var(data, ddof=1),
            'std': np.std(data, ddof=1),
            'trimmed_mean': stats.trim_mean(data, 0.1),  # 10% 절사평균
            'mad': stats.median_abs_deviation(data),  # 중위수 절대편차
            'iqr': stats.iqr(data)  # 사분위수 범위
        }
        return estimates
    
    @staticmethod
    def confidence_interval_mean(data, confidence=0.95, known_std=None):
        """평균의 신뢰구간"""
        n = len(data)
        mean = np.mean(data)
        alpha = 1 - confidence
        
        if known_std is not None:
            # σ가 알려진 경우 (z-분포)
            z_critical = norm.ppf(1 - alpha/2)
            margin_error = z_critical * known_std / np.sqrt(n)
            method = "Z-distribution (known σ)"
        else:
            # σ가 미지인 경우 (t-분포)
            std = np.std(data, ddof=1)
            t_critical = t.ppf(1 - alpha/2, df=n-1)
            margin_error = t_critical * std / np.sqrt(n)
            method = "t-distribution (unknown σ)"
        
        lower = mean - margin_error
        upper = mean + margin_error
        
        return {
            'lower': lower,
            'upper': upper,
            'mean': mean,
            'margin_error': margin_error,
            'method': method,
            'confidence': confidence
        }
    
    @staticmethod
    def confidence_interval_variance(data, confidence=0.95):
        """분산의 신뢰구간 (카이제곱분포)"""
        n = len(data)
        s2 = np.var(data, ddof=1)
        alpha = 1 - confidence
        df = n - 1
        
        chi2_lower = chi2.ppf(alpha/2, df)
        chi2_upper = chi2.ppf(1 - alpha/2, df)
        
        lower = df * s2 / chi2_upper
        upper = df * s2 / chi2_lower
        
        return {
            'lower': lower,
            'upper': upper,
            'variance': s2,
            'confidence': confidence
        }
    
    @staticmethod
    def confidence_interval_proportion(successes, trials, confidence=0.95, method='normal'):
        """비율의 신뢰구간"""
        p_hat = successes / trials
        alpha = 1 - confidence
        
        if method == 'normal':
            # 정규근사
            z_critical = norm.ppf(1 - alpha/2)
            se = np.sqrt(p_hat * (1 - p_hat) / trials)
            margin_error = z_critical * se
            lower = p_hat - margin_error
            upper = p_hat + margin_error
            
        elif method == 'wilson':
            # Wilson 신뢰구간 (더 정확)
            z = norm.ppf(1 - alpha/2)
            center = (p_hat + z**2 / (2*trials)) / (1 + z**2 / trials)
            width = z * np.sqrt(p_hat*(1-p_hat)/trials + z**2/(4*trials**2)) / (1 + z**2/trials)
            lower = center - width
            upper = center + width
        
        return {
            'lower': max(0, lower),
            'upper': min(1, upper),
            'proportion': p_hat,
            'method': method,
            'confidence': confidence
        }

class Bootstrap:
    """부트스트랩 방법들"""
    
    @staticmethod
    def bootstrap_samples(data, statistic_func, n_bootstrap=1000, seed=42):
        """부트스트랩 표본 생성"""
        np.random.seed(seed)
        bootstrap_stats = []
        
        for _ in range(n_bootstrap):
            # 복원추출로 부트스트랩 표본 생성
            bootstrap_sample = np.random.choice(data, size=len(data), replace=True)
            stat = statistic_func(bootstrap_sample)
            bootstrap_stats.append(stat)
        
        return np.array(bootstrap_stats)
    
    @staticmethod
    def bootstrap_confidence_interval(data, statistic_func=np.mean, confidence=0.95, 
                                    n_bootstrap=1000, method='percentile'):
        """부트스트랩 신뢰구간"""
        bootstrap_stats = Bootstrap.bootstrap_samples(data, statistic_func, n_bootstrap)
        
        alpha = 1 - confidence
        
        if method == 'percentile':
            # 백분위수 방법
            lower = np.percentile(bootstrap_stats, 100 * alpha/2)
            upper = np.percentile(bootstrap_stats, 100 * (1 - alpha/2))
            
        elif method == 'bias_corrected':
            # 편향보정 방법 (간단한 버전)
            original_stat = statistic_func(data)
            bias_correction = stats.norm.ppf(np.mean(bootstrap_stats < original_stat))
            
            z_alpha_2 = stats.norm.ppf(alpha/2)
            z_1_alpha_2 = stats.norm.ppf(1 - alpha/2)
            
            alpha_1 = stats.norm.cdf(2*bias_correction + z_alpha_2)
            alpha_2 = stats.norm.cdf(2*bias_correction + z_1_alpha_2)
            
            lower = np.percentile(bootstrap_stats, 100 * alpha_1)
            upper = np.percentile(bootstrap_stats, 100 * alpha_2)
        
        return {
            'lower': lower,
            'upper': upper,
            'bootstrap_stats': bootstrap_stats,
            'original_statistic': statistic_func(data),
            'method': method,
            'confidence': confidence
        }
    
    @staticmethod
    def bootstrap_hypothesis_test(data1, data2, statistic_func=lambda x, y: np.mean(x) - np.mean(y),
                                n_bootstrap=1000):
        """부트스트랩 가설검정"""
        # 관찰된 검정통계량
        observed_stat = statistic_func(data1, data2)
        
        # 귀무가설 하에서 부트스트랩 (pooled sample)
        pooled_data = np.concatenate([data1, data2])
        n1, n2 = len(data1), len(data2)
        
        bootstrap_stats = []
        for _ in range(n_bootstrap):
            # 부트스트랩 표본 생성
            bootstrap_pooled = np.random.choice(pooled_data, size=len(pooled_data), replace=True)
            boot_sample1 = bootstrap_pooled[:n1]
            boot_sample2 = bootstrap_pooled[n1:n1+n2]
            
            bootstrap_stats.append(statistic_func(boot_sample1, boot_sample2))
        
        bootstrap_stats = np.array(bootstrap_stats)
        
        # p-값 계산 (양측검정)
        p_value = 2 * min(np.mean(bootstrap_stats >= observed_stat),
                          np.mean(bootstrap_stats <= observed_stat))
        
        return {
            'observed_statistic': observed_stat,
            'bootstrap_stats': bootstrap_stats,
            'p_value': p_value
        }

class NonparametricTests:
    """비모수 검정들"""
    
    @staticmethod
    def sign_test(data, hypothesized_median=0):
        """부호 검정"""
        differences = data - hypothesized_median
        differences = differences[differences != 0]  # 0인 값 제거
        
        n = len(differences)
        if n == 0:
            return {'statistic': 0, 'p_value': 1.0, 'n': 0}
        
        # 양수인 개수
        s_plus = np.sum(differences > 0)
        
        # 이항분포로 p-값 계산
        p_value = 2 * min(stats.binom.cdf(s_plus, n, 0.5),
                          1 - stats.binom.cdf(s_plus-1, n, 0.5))
        
        return {
            'statistic': s_plus,
            'p_value': p_value,
            'n': n,
            'test': 'Sign Test'
        }
    
    @staticmethod
    def wilcoxon_signed_rank(data, hypothesized_median=0):
        """윌콕슨 부호순위 검정"""
        result = stats.wilcoxon(data - hypothesized_median, alternative='two-sided')
        
        return {
            'statistic': result.statistic,
            'p_value': result.pvalue,
            'test': 'Wilcoxon Signed-Rank Test'
        }
    
    @staticmethod
    def mann_whitney_u(data1, data2):
        """맨-휘트니 U 검정"""
        result = stats.mannwhitneyu(data1, data2, alternative='two-sided')
        
        return {
            'statistic': result.statistic,
            'p_value': result.pvalue,
            'test': 'Mann-Whitney U Test'
        }
    
    @staticmethod
    def kruskal_wallis(*groups):
        """크러스칼-월리스 검정"""
        result = stats.kruskal(*groups)
        
        return {
            'statistic': result.statistic,
            'p_value': result.pvalue,
            'test': 'Kruskal-Wallis Test'
        }
    
    @staticmethod
    def kolmogorov_smirnov_one_sample(data, distribution='norm'):
        """콜모고로프-스미르노프 일표본 검정"""
        if distribution == 'norm':
            # 정규분포와 비교 (표준화)
            data_std = (data - np.mean(data)) / np.std(data, ddof=1)
            result = stats.kstest(data_std, 'norm')
        
        return {
            'statistic': result.statistic,
            'p_value': result.pvalue,
            'test': 'Kolmogorov-Smirnov One-Sample Test'
        }
    
    @staticmethod
    def kolmogorov_smirnov_two_sample(data1, data2):
        """콜모고로프-스미르노프 이표본 검정"""
        result = stats.ks_2samp(data1, data2)
        
        return {
            'statistic': result.statistic,
            'p_value': result.pvalue,
            'test': 'Kolmogorov-Smirnov Two-Sample Test'
        }

class RobustStatistics:
    """견고 통계학"""
    
    @staticmethod
    def robust_location_estimates(data):
        """견고한 위치 추정량들"""
        estimates = {
            'mean': np.mean(data),
            'median': np.median(data),
            'trimmed_mean_10': stats.trim_mean(data, 0.1),
            'trimmed_mean_20': stats.trim_mean(data, 0.2),
            'winsorized_mean': stats.mstats.winsorize(data, limits=0.1).mean(),
            'huber_location': None  # 간단한 구현을 위해 생략
        }
        return estimates
    
    @staticmethod
    def robust_scale_estimates(data):
        """견고한 척도 추정량들"""
        estimates = {
            'std': np.std(data, ddof=1),
            'mad': stats.median_abs_deviation(data),
            'iqr': stats.iqr(data),
            'qn_estimator': None  # 간단한 구현을 위해 생략
        }
        return estimates
    
    @staticmethod
    def outlier_detection(data, method='iqr'):
        """이상치 탐지"""
        if method == 'iqr':
            Q1 = np.percentile(data, 25)
            Q3 = np.percentile(data, 75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outliers = (data < lower_bound) | (data > upper_bound)
            
        elif method == 'mad':
            median = np.median(data)
            mad = stats.median_abs_deviation(data)
            modified_z_scores = 0.6745 * (data - median) / mad
            outliers = np.abs(modified_z_scores) > 3.5
        
        return {
            'outliers': outliers,
            'outlier_indices': np.where(outliers)[0],
            'outlier_values': data[outliers],
            'method': method
        }

class MultipleComparisons:
    """다중 비교 보정"""
    
    @staticmethod
    def bonferroni_correction(p_values, alpha=0.05):
        """본페로니 보정"""
        m = len(p_values)
        corrected_alpha = alpha / m
        significant = p_values <= corrected_alpha
        
        return {
            'corrected_p_values': p_values * m,
            'corrected_alpha': corrected_alpha,
            'significant': significant,
            'method': 'Bonferroni'
        }
    
    @staticmethod
    def holm_correction(p_values, alpha=0.05):
        """홀름 보정"""
        m = len(p_values)
        sorted_indices = np.argsort(p_values)
        sorted_p_values = p_values[sorted_indices]
        
        significant = np.zeros(m, dtype=bool)
        
        for i, p in enumerate(sorted_p_values):
            corrected_alpha = alpha / (m - i)
            if p <= corrected_alpha:
                significant[sorted_indices[i]] = True
            else:
                break
        
        return {
            'corrected_alpha_values': [alpha / (m - i) for i in range(m)],
            'significant': significant,
            'method': 'Holm'
        }
    
    @staticmethod
    def benjamini_hochberg_correction(p_values, alpha=0.05):
        """벤자미니-호크버그 FDR 보정"""
        m = len(p_values)
        sorted_indices = np.argsort(p_values)
        sorted_p_values = p_values[sorted_indices]
        
        significant = np.zeros(m, dtype=bool)
        
        # 큰 p-값부터 확인
        for i in range(m-1, -1, -1):
            if sorted_p_values[i] <= (i + 1) / m * alpha:
                significant[sorted_indices[:i+1]] = True
                break
        
        return {
            'significant': significant,
            'method': 'Benjamini-Hochberg (FDR)'
        }

def demonstrate_point_estimation():
    """점추정 시연"""
    print("=== 점추정 (Point Estimation) ===\n")
    
    # 데이터 생성 (정규분포에서)
    np.random.seed(42)
    true_mean, true_std = 50, 10
    data = np.random.normal(true_mean, true_std, 100)
    
    # 이상치 추가
    data_with_outliers = np.concatenate([data, [100, 120, -10]])
    
    print(f"참 모수: μ = {true_mean}, σ = {true_std}")
    
    # 점추정량들 계산
    estimates_clean = StatisticalInference.point_estimates(data)
    estimates_outliers = StatisticalInference.point_estimates(data_with_outliers)
    
    print(f"\n{'추정량':<20} {'정상 데이터':<12} {'이상치 포함':<12} {'차이':<10}")
    print("-" * 60)
    
    for key in estimates_clean.keys():
        clean_val = estimates_clean[key]
        outlier_val = estimates_outliers[key]
        diff = abs(outlier_val - clean_val)
        print(f"{key:<20} {clean_val:<12.3f} {outlier_val:<12.3f} {diff:<10.3f}")
    
    # 시각화
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # 정상 데이터
    axes[0].hist(data, bins=30, density=True, alpha=0.7, color='skyblue', label='표본')
    axes[0].axvline(true_mean, color='red', linestyle='--', linewidth=2, label=f'참 평균: {true_mean}')
    axes[0].axvline(estimates_clean['mean'], color='blue', linestyle='-', linewidth=2, label=f'표본 평균: {estimates_clean["mean"]:.2f}')
    axes[0].axvline(estimates_clean['median'], color='green', linestyle='-', linewidth=2, label=f'중위수: {estimates_clean["median"]:.2f}')
    axes[0].set_title('정상 데이터의 점추정량들')
    axes[0].legend()
    
    # 이상치 포함 데이터
    axes[1].hist(data_with_outliers, bins=30, density=True, alpha=0.7, color='lightcoral', label='표본 (이상치 포함)')
    axes[1].axvline(true_mean, color='red', linestyle='--', linewidth=2, label=f'참 평균: {true_mean}')
    axes[1].axvline(estimates_outliers['mean'], color='blue', linestyle='-', linewidth=2, label=f'표본 평균: {estimates_outliers["mean"]:.2f}')
    axes[1].axvline(estimates_outliers['median'], color='green', linestyle='-', linewidth=2, label=f'중위수: {estimates_outliers["median"]:.2f}')
    axes[1].set_title('이상치 포함 데이터의 점추정량들')
    axes[1].legend()
    
    plt.tight_layout()
    plt.show()
    
    print(f"\n결론:")
    print(f"- 평균은 이상치에 민감 (차이: {abs(estimates_outliers['mean'] - estimates_clean['mean']):.3f})")
    print(f"- 중위수는 이상치에 견고 (차이: {abs(estimates_outliers['median'] - estimates_clean['median']):.3f})")

def demonstrate_confidence_intervals():
    """신뢰구간 시연"""
    print("\n=== 신뢰구간 (Confidence Intervals) ===\n")
    
    # 데이터 생성
    np.random.seed(42)
    true_mean = 75
    true_std = 15
    sample_sizes = [10, 30, 100, 300]
    
    results = []
    
    for n in sample_sizes:
        data = np.random.normal(true_mean, true_std, n)
        
        # 알려진 표준편차로 신뢰구간
        ci_known = StatisticalInference.confidence_interval_mean(data, confidence=0.95, known_std=true_std)
        
        # 미지 표준편차로 신뢰구간
        ci_unknown = StatisticalInference.confidence_interval_mean(data, confidence=0.95)
        
        results.append({
            'n': n,
            'sample_mean': ci_known['mean'],
            'ci_known': (ci_known['lower'], ci_known['upper']),
            'ci_unknown': (ci_unknown['lower'], ci_unknown['upper']),
            'width_known': ci_known['upper'] - ci_known['lower'],
            'width_unknown': ci_unknown['upper'] - ci_unknown['lower']
        })
    
    # 결과 출력
    print(f"{'표본크기':<8} {'표본평균':<10} {'95% CI (σ 알려짐)':<25} {'95% CI (σ 미지)':<25} {'폭 차이'}")
    print("-" * 85)
    
    for result in results:
        known_ci_str = f"[{result['ci_known'][0]:.2f}, {result['ci_known'][1]:.2f}]"
        unknown_ci_str = f"[{result['ci_unknown'][0]:.2f}, {result['ci_unknown'][1]:.2f}]"
        width_diff = result['width_unknown'] - result['width_known']
        
        print(f"{result['n']:<8} {result['sample_mean']:<10.2f} {known_ci_str:<25} {unknown_ci_str:<25} {width_diff:.2f}")
    
    # 신뢰구간 커버리지 시뮬레이션
    n_simulations = 1000
    n_sample = 50
    coverage_count = 0
    
    intervals = []
    
    for _ in range(n_simulations):
        data = np.random.normal(true_mean, true_std, n_sample)
        ci = StatisticalInference.confidence_interval_mean(data, confidence=0.95)
        
        # 참값이 구간에 포함되는지 확인
        if ci['lower'] <= true_mean <= ci['upper']:
            coverage_count += 1
        
        intervals.append((ci['lower'], ci['upper']))
    
    coverage_rate = coverage_count / n_simulations
    
    print(f"\n신뢰구간 커버리지 시뮬레이션 ({n_simulations}번 실험):")
    print(f"이론적 커버리지: 95%")
    print(f"실제 커버리지: {coverage_rate:.1%}")
    
    # 시각화: 처음 50개 신뢰구간
    plt.figure(figsize=(12, 8))
    
    show_intervals = intervals[:50]
    covers_true = []
    
    for i, (lower, upper) in enumerate(show_intervals):
        covers = lower <= true_mean <= upper
        covers_true.append(covers)
        color = 'green' if covers else 'red'
        plt.plot([lower, upper], [i, i], color=color, linewidth=2, alpha=0.7)
        plt.plot([lower, lower], [i-0.1, i+0.1], color=color, linewidth=2)
        plt.plot([upper, upper], [i-0.1, i+0.1], color=color, linewidth=2)
    
    plt.axvline(true_mean, color='blue', linestyle='--', linewidth=2, label=f'참 평균: {true_mean}')
    plt.xlabel('값')
    plt.ylabel('신뢰구간 번호')
    plt.title('95% 신뢰구간들 (녹색: 참값 포함, 빨간색: 참값 미포함)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    missed = np.sum(~np.array(covers_true))
    plt.text(0.02, 0.98, f'표시된 50개 중 {missed}개가 참값 미포함', 
             transform=plt.gca().transAxes, verticalalignment='top', 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.show()

def demonstrate_bootstrap():
    """부트스트랩 방법 시연"""
    print("\n=== 부트스트랩 방법 (Bootstrap Methods) ===\n")
    
    # 데이터 생성 (비대칭 분포)
    np.random.seed(42)
    data = np.concatenate([
        np.random.exponential(2, 80),  # 지수분포
        np.random.normal(10, 1, 20)    # 약간의 정규분포
    ])
    
    print(f"데이터 크기: {len(data)}")
    print(f"표본 평균: {np.mean(data):.3f}")
    print(f"표본 중위수: {np.median(data):.3f}")
    print(f"표본 표준편차: {np.std(data, ddof=1):.3f}")
    
    # 다양한 통계량에 대한 부트스트랩 신뢰구간
    statistics = {
        'Mean': np.mean,
        'Median': np.median,
        'Std': lambda x: np.std(x, ddof=1),
        'IQR': stats.iqr,
        '90th Percentile': lambda x: np.percentile(x, 90)
    }
    
    bootstrap_results = {}
    traditional_results = {}
    
    for stat_name, stat_func in statistics.items():
        # 부트스트랩 신뢰구간
        bootstrap_ci = Bootstrap.bootstrap_confidence_interval(
            data, stat_func, confidence=0.95, n_bootstrap=2000
        )
        bootstrap_results[stat_name] = bootstrap_ci
        
        # 전통적 방법 (평균만)
        if stat_name == 'Mean':
            traditional_ci = StatisticalInference.confidence_interval_mean(data, confidence=0.95)
            traditional_results[stat_name] = traditional_ci
    
    # 결과 비교
    print(f"\n{'통계량':<15} {'점추정':<10} {'부트스트랩 95% CI':<25} {'전통적 95% CI'}")
    print("-" * 70)
    
    for stat_name in statistics.keys():
        point_est = bootstrap_results[stat_name]['original_statistic']
        boot_ci = f"[{bootstrap_results[stat_name]['lower']:.3f}, {bootstrap_results[stat_name]['upper']:.3f}]"
        
        if stat_name in traditional_results:
            trad_ci = f"[{traditional_results[stat_name]['lower']:.3f}, {traditional_results[stat_name]['upper']:.3f}]"
        else:
            trad_ci = "N/A"
        
        print(f"{stat_name:<15} {point_est:<10.3f} {boot_ci:<25} {trad_ci}")
    
    # 부트스트랩 분포 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for i, (stat_name, stat_func) in enumerate(statistics.items()):
        boot_result = bootstrap_results[stat_name]
        boot_stats = boot_result['bootstrap_stats']
        original_stat = boot_result['original_statistic']
        
        # 히스토그램
        axes[i].hist(boot_stats, bins=50, density=True, alpha=0.7, color='skyblue')
        axes[i].axvline(original_stat, color='red', linestyle='--', linewidth=2, 
                       label=f'원래 통계량: {original_stat:.3f}')
        axes[i].axvline(boot_result['lower'], color='green', linestyle='-', linewidth=2, 
                       label=f'95% CI')
        axes[i].axvline(boot_result['upper'], color='green', linestyle='-', linewidth=2)
        axes[i].fill_between([boot_result['lower'], boot_result['upper']], 
                           [0, 0], [axes[i].get_ylim()[1], axes[i].get_ylim()[1]], 
                           alpha=0.2, color='green')
        
        axes[i].set_title(f'{stat_name} 부트스트랩 분포')
        axes[i].set_xlabel('값')
        axes[i].set_ylabel('밀도')
        axes[i].legend()
    
    # 마지막 subplot 제거
    fig.delaxes(axes[5])
    
    plt.tight_layout()
    plt.show()
    
    # 부트스트랩 가설검정 예시
    print(f"\n부트스트랩 가설검정 예시:")
    
    # 두 그룹 데이터 생성
    group1 = np.random.normal(50, 10, 30)
    group2 = np.random.normal(55, 12, 25)
    
    # 전통적 t-검정
    t_stat, t_pval = stats.ttest_ind(group1, group2)
    
    # 부트스트랩 검정
    boot_test = Bootstrap.bootstrap_hypothesis_test(group1, group2, n_bootstrap=2000)
    
    print(f"전통적 t-검정: t = {t_stat:.3f}, p = {t_pval:.3f}")
    print(f"부트스트랩 검정: 관찰 차이 = {boot_test['observed_statistic']:.3f}, p = {boot_test['p_value']:.3f}")

def demonstrate_nonparametric_tests():
    """비모수 검정 시연"""
    print("\n=== 비모수 검정 (Nonparametric Tests) ===\n")
    
    # 데이터 생성 (비정규분포)
    np.random.seed(42)
    
    # 단일 표본 데이터 (우편향 분포)
    data_single = np.random.gamma(2, 2, 50)
    hypothesized_median = 3.0
    
    print("단일 표본 비모수 검정:")
    print(f"가설: 중위수 = {hypothesized_median}")
    
    # 부호 검정
    sign_result = NonparametricTests.sign_test(data_single, hypothesized_median)
    print(f"부호 검정: 통계량 = {sign_result['statistic']}, p-값 = {sign_result['p_value']:.4f}")
    
    # 윌콕슨 부호순위 검정
    wilcoxon_result = NonparametricTests.wilcoxon_signed_rank(data_single, hypothesized_median)
    print(f"윌콕슨 부호순위 검정: 통계량 = {wilcoxon_result['statistic']:.1f}, p-값 = {wilcoxon_result['p_value']:.4f}")
    
    # 정규성 검정
    ks_result = NonparametricTests.kolmogorov_smirnov_one_sample(data_single)
    print(f"K-S 정규성 검정: 통계량 = {ks_result['statistic']:.4f}, p-값 = {ks_result['p_value']:.4f}")
    
    print(f"\n두 표본 비모수 검정:")
    
    # 두 그룹 데이터 (다른 분포)
    group1 = np.random.exponential(2, 40)
    group2 = np.random.exponential(2.5, 35)
    
    # 맨-휘트니 U 검정
    mw_result = NonparametricTests.mann_whitney_u(group1, group2)
    print(f"맨-휘트니 U 검정: 통계량 = {mw_result['statistic']:.1f}, p-값 = {mw_result['p_value']:.4f}")
    
    # 콜모고로프-스미르노프 이표본 검정
    ks2_result = NonparametricTests.kolmogorov_smirnov_two_sample(group1, group2)
    print(f"K-S 이표본 검정: 통계량 = {ks2_result['statistic']:.4f}, p-값 = {ks2_result['p_value']:.4f}")
    
    # 전통적 t-검정과 비교
    t_stat, t_pval = stats.ttest_ind(group1, group2)
    print(f"t-검정 (비교용): 통계량 = {t_stat:.3f}, p-값 = {t_pval:.4f}")
    
    print(f"\n다표본 비모수 검정:")
    
    # 세 그룹 데이터
    group_a = np.random.gamma(2, 1, 30)
    group_b = np.random.gamma(2, 1.2, 25)
    group_c = np.random.gamma(2, 1.5, 20)
    
    # 크러스칼-월리스 검정
    kw_result = NonparametricTests.kruskal_wallis(group_a, group_b, group_c)
    print(f"크러스칼-월리스 검정: 통계량 = {kw_result['statistic']:.3f}, p-값 = {kw_result['p_value']:.4f}")
    
    # 일원분산분석과 비교
    f_stat, f_pval = stats.f_oneway(group_a, group_b, group_c)
    print(f"일원분산분석 (비교용): 통계량 = {f_stat:.3f}, p-값 = {f_pval:.4f}")
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 단일 표본 데이터
    axes[0,0].hist(data_single, bins=20, density=True, alpha=0.7, color='skyblue')
    axes[0,0].axvline(np.median(data_single), color='red', linestyle='-', linewidth=2, 
                     label=f'표본 중위수: {np.median(data_single):.2f}')
    axes[0,0].axvline(hypothesized_median, color='green', linestyle='--', linewidth=2, 
                     label=f'가설 중위수: {hypothesized_median}')
    axes[0,0].set_title('단일 표본 데이터')
    axes[0,0].legend()
    
    # 두 표본 비교
    axes[0,1].hist(group1, bins=20, alpha=0.6, label='그룹 1', density=True)
    axes[0,1].hist(group2, bins=20, alpha=0.6, label='그룹 2', density=True)
    axes[0,1].set_title('두 표본 비교')
    axes[0,1].legend()
    
    # 상자그림으로 세 그룹 비교
    axes[1,0].boxplot([group_a, group_b, group_c], labels=['A', 'B', 'C'])
    axes[1,0].set_title('세 그룹 상자그림')
    axes[1,0].set_ylabel('값')
    
    # Q-Q 플롯 (정규성 확인)
    stats.probplot(data_single, dist="norm", plot=axes[1,1])
    axes[1,1].set_title('Q-Q 플롯 (정규성 확인)')
    
    plt.tight_layout()
    plt.show()

def demonstrate_robust_statistics():
    """견고 통계학 시연"""
    print("\n=== 견고 통계학 (Robust Statistics) ===\n")
    
    # 데이터 생성 (이상치 포함)
    np.random.seed(42)
    clean_data = np.random.normal(100, 15, 80)
    outliers = np.array([200, 220, 50, 30, 250])  # 극단적 이상치
    contaminated_data = np.concatenate([clean_data, outliers])
    
    print("데이터 정보:")
    print(f"정상 데이터 크기: {len(clean_data)}")
    print(f"이상치 개수: {len(outliers)}")
    print(f"오염률: {len(outliers)/len(contaminated_data)*100:.1f}%")
    
    # 견고한 위치 추정량들
    clean_location = RobustStatistics.robust_location_estimates(clean_data)
    contaminated_location = RobustStatistics.robust_location_estimates(contaminated_data)
    
    print(f"\n위치 추정량 비교:")
    print(f"{'추정량':<20} {'정상 데이터':<12} {'오염된 데이터':<12} {'차이':<10} {'영향도'}")
    print("-" * 70)
    
    for key in clean_location.keys():
        if clean_location[key] is not None and contaminated_location[key] is not None:
            clean_val = clean_location[key]
            contam_val = contaminated_location[key]
            diff = abs(contam_val - clean_val)
            influence = diff / clean_val * 100
            print(f"{key:<20} {clean_val:<12.2f} {contam_val:<12.2f} {diff:<10.2f} {influence:<8.1f}%")
    
    # 견고한 척도 추정량들
    clean_scale = RobustStatistics.robust_scale_estimates(clean_data)
    contaminated_scale = RobustStatistics.robust_scale_estimates(contaminated_data)
    
    print(f"\n척도 추정량 비교:")
    print(f"{'추정량':<20} {'정상 데이터':<12} {'오염된 데이터':<12} {'차이':<10} {'영향도'}")
    print("-" * 70)
    
    for key in clean_scale.keys():
        if clean_scale[key] is not None and contaminated_scale[key] is not None:
            clean_val = clean_scale[key]
            contam_val = contaminated_scale[key]
            diff = abs(contam_val - clean_val)
            influence = diff / clean_val * 100
            print(f"{key:<20} {clean_val:<12.2f} {contam_val:<12.2f} {diff:<10.2f} {influence:<8.1f}%")
    
    # 이상치 탐지
    outlier_iqr = RobustStatistics.outlier_detection(contaminated_data, method='iqr')
    outlier_mad = RobustStatistics.outlier_detection(contaminated_data, method='mad')
    
    print(f"\n이상치 탐지 결과:")
    print(f"IQR 방법으로 탐지된 이상치: {len(outlier_iqr['outlier_values'])}개")
    print(f"MAD 방법으로 탐지된 이상치: {len(outlier_mad['outlier_values'])}개")
    print(f"실제 이상치: {len(outliers)}개")
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 히스토그램 비교
    axes[0,0].hist(clean_data, bins=30, alpha=0.7, label='정상 데이터', density=True, color='skyblue')
    axes[0,0].hist(contaminated_data, bins=30, alpha=0.7, label='오염된 데이터', density=True, color='lightcoral')
    axes[0,0].axvline(np.mean(clean_data), color='blue', linestyle='--', label='정상 평균')
    axes[0,0].axvline(np.mean(contaminated_data), color='red', linestyle='--', label='오염 평균')
    axes[0,0].set_title('데이터 분포 비교')
    axes[0,0].legend()
    
    # 상자그림 비교
    box_data = [clean_data, contaminated_data]
    box_labels = ['정상', '오염됨']
    axes[0,1].boxplot(box_data, labels=box_labels)
    axes[0,1].set_title('상자그림 비교')
    axes[0,1].set_ylabel('값')
    
    # 견고성 비교 (breakdown point 시뮬레이션)
    n_contamination = range(1, 21)  # 1%~20% 오염
    mean_estimates = []
    median_estimates = []
    trimmed_estimates = []
    
    for n_outliers in n_contamination:
        # 오염된 데이터 생성
        outlier_values = np.full(n_outliers, 300)  # 극단적 값
        temp_data = np.concatenate([clean_data[:80-n_outliers], outlier_values])
        
        mean_estimates.append(np.mean(temp_data))
        median_estimates.append(np.median(temp_data))
        trimmed_estimates.append(stats.trim_mean(temp_data, 0.2))
    
    contamination_rates = np.array(n_contamination) / 80 * 100
    
    axes[1,0].plot(contamination_rates, mean_estimates, 'o-', label='평균', color='red')
    axes[1,0].plot(contamination_rates, median_estimates, 's-', label='중위수', color='green')
    axes[1,0].plot(contamination_rates, trimmed_estimates, '^-', label='20% 절사평균', color='blue')
    axes[1,0].axhline(y=np.mean(clean_data), color='black', linestyle='--', alpha=0.7, label='참값')
    axes[1,0].set_xlabel('오염률 (%)')
    axes[1,0].set_ylabel('추정값')
    axes[1,0].set_title('견고성 비교 (Breakdown Point)')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)
    
    # 이상치 탐지 시각화
    axes[1,1].scatter(range(len(contaminated_data)), contaminated_data, 
                     c=['red' if x else 'blue' for x in outlier_iqr['outliers']], 
                     alpha=0.7)
    axes[1,1].set_title('이상치 탐지 (IQR 방법)')
    axes[1,1].set_xlabel('인덱스')
    axes[1,1].set_ylabel('값')
    
    # 범례 추가
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='blue', label='정상값'), 
                      Patch(facecolor='red', label='이상치')]
    axes[1,1].legend(handles=legend_elements)
    
    plt.tight_layout()
    plt.show()

def demonstrate_multiple_comparisons():
    """다중 비교 보정 시연"""
    print("\n=== 다중 비교와 보정 (Multiple Comparisons) ===\n")
    
    # 시뮬레이션: 귀무가설이 참인 경우들
    np.random.seed(42)
    n_tests = 20
    alpha = 0.05
    
    # 모든 검정에서 귀무가설이 참 (차이 없음)
    p_values = []
    
    for i in range(n_tests):
        # 같은 분포에서 두 그룹 생성
        group1 = np.random.normal(0, 1, 30)
        group2 = np.random.normal(0, 1, 30)  # 실제로는 차이가 없음
        
        _, p_val = stats.ttest_ind(group1, group2)
        p_values.append(p_val)
    
    p_values = np.array(p_values)
    
    print(f"실시한 검정 수: {n_tests}")
    print(f"개별 유의수준: α = {alpha}")
    print(f"이론적 전체 오류율: {1 - (1-alpha)**n_tests:.3f}")
    
    # 보정 없이
    uncorrected_significant = np.sum(p_values < alpha)
    print(f"\n보정 없이 유의한 검정: {uncorrected_significant}개 ({uncorrected_significant/n_tests*100:.1f}%)")
    
    # 본페로니 보정
    bonf_result = MultipleComparisons.bonferroni_correction(p_values, alpha)
    bonf_significant = np.sum(bonf_result['significant'])
    print(f"본페로니 보정 후: {bonf_significant}개 ({bonf_significant/n_tests*100:.1f}%)")
    
    # 홀름 보정
    holm_result = MultipleComparisons.holm_correction(p_values, alpha)
    holm_significant = np.sum(holm_result['significant'])
    print(f"홀름 보정 후: {holm_significant}개 ({holm_significant/n_tests*100:.1f}%)")
    
    # FDR 보정
    fdr_result = MultipleComparisons.benjamini_hochberg_correction(p_values, alpha)
    fdr_significant = np.sum(fdr_result['significant'])
    print(f"FDR 보정 후: {fdr_significant}개 ({fdr_significant/n_tests*100:.1f}%)")
    
    # 검정력 비교 시뮬레이션 (일부 대립가설이 참인 경우)
    print(f"\n검정력 비교 (10개는 대립가설 참, 10개는 귀무가설 참):")
    
    n_simulations = 500
    results = {
        'uncorrected': {'true_positive': 0, 'false_positive': 0},
        'bonferroni': {'true_positive': 0, 'false_positive': 0},
        'holm': {'true_positive': 0, 'false_positive': 0},
        'fdr': {'true_positive': 0, 'false_positive': 0}
    }
    
    for sim in range(n_simulations):
        p_values_sim = []
        truth = np.concatenate([np.ones(10), np.zeros(10)])  # 첫 10개는 대립가설 참
        
        for i in range(n_tests):
            if truth[i]:  # 대립가설이 참
                group1 = np.random.normal(0, 1, 30)
                group2 = np.random.normal(0.5, 1, 30)  # 실제 차이 존재
            else:  # 귀무가설이 참
                group1 = np.random.normal(0, 1, 30)
                group2 = np.random.normal(0, 1, 30)  # 차이 없음
            
            _, p_val = stats.ttest_ind(group1, group2)
            p_values_sim.append(p_val)
        
        p_values_sim = np.array(p_values_sim)
        
        # 각 방법별 결과
        methods = {
            'uncorrected': p_values_sim < alpha,
            'bonferroni': MultipleComparisons.bonferroni_correction(p_values_sim, alpha)['significant'],
            'holm': MultipleComparisons.holm_correction(p_values_sim, alpha)['significant'],
            'fdr': MultipleComparisons.benjamini_hochberg_correction(p_values_sim, alpha)['significant']
        }
        
        for method_name, significant in methods.items():
            # True Positive: 대립가설이 참인데 기각한 경우
            results[method_name]['true_positive'] += np.sum(significant & truth.astype(bool))
            # False Positive: 귀무가설이 참인데 기각한 경우
            results[method_name]['false_positive'] += np.sum(significant & ~truth.astype(bool))
    
    print(f"\n{'방법':<15} {'검정력 (TPR)':<15} {'1종 오류율 (FPR)':<15}")
    print("-" * 50)
    
    for method_name in results.keys():
        power = results[method_name]['true_positive'] / (n_simulations * 10)  # 10개의 대립가설
        fpr = results[method_name]['false_positive'] / (n_simulations * 10)  # 10개의 귀무가설
        print(f"{method_name:<15} {power:<15.3f} {fpr:<15.3f}")
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # p-값 분포
    axes[0,0].hist(p_values, bins=20, density=True, alpha=0.7, color='skyblue')
    axes[0,0].axvline(alpha, color='red', linestyle='--', linewidth=2, label=f'α = {alpha}')
    axes[0,0].set_title('p-값 분포 (모든 귀무가설 참)')
    axes[0,0].set_xlabel('p-값')
    axes[0,0].set_ylabel('밀도')
    axes[0,0].legend()
    
    # 보정 방법별 유의성
    methods = ['보정 없음', '본페로니', '홀름', 'FDR']
    significant_counts = [uncorrected_significant, bonf_significant, holm_significant, fdr_significant]
    
    bars = axes[0,1].bar(methods, significant_counts, color=['red', 'orange', 'yellow', 'green'], alpha=0.7)
    axes[0,1].set_title('보정 방법별 유의한 검정 수')
    axes[0,1].set_ylabel('유의한 검정 수')
    axes[0,1].axhline(y=alpha*n_tests, color='blue', linestyle='--', 
                     label=f'기댓값 ({alpha*n_tests:.1f})')
    axes[0,1].legend()
    
    # 각 바 위에 값 표시
    for bar, count in zip(bars, significant_counts):
        height = bar.get_height()
        axes[0,1].text(bar.get_x() + bar.get_width()/2., height + 0.1,
                      f'{count}', ha='center', va='bottom')
    
    # 검정력 vs 1종 오류율 트레이드오프
    methods_short = ['보정없음', '본페로니', '홀름', 'FDR']
    powers = [results[method]['true_positive'] / (n_simulations * 10) 
              for method in ['uncorrected', 'bonferroni', 'holm', 'fdr']]
    fprs = [results[method]['false_positive'] / (n_simulations * 10) 
            for method in ['uncorrected', 'bonferroni', 'holm', 'fdr']]
    
    for i, method in enumerate(methods_short):
        axes[1,0].scatter(fprs[i], powers[i], s=100, label=method)
        axes[1,0].annotate(method, (fprs[i], powers[i]), xytext=(5, 5), 
                          textcoords='offset points')
    
    axes[1,0].set_xlabel('1종 오류율 (False Positive Rate)')
    axes[1,0].set_ylabel('검정력 (True Positive Rate)')
    axes[1,0].set_title('검정력 vs 1종 오류율 트레이드오프')
    axes[1,0].grid(True, alpha=0.3)
    
    # p-값들의 순서 플롯
    sorted_p = np.sort(p_values)
    axes[1,1].plot(range(1, n_tests+1), sorted_p, 'o-', label='관찰된 p-값')
    axes[1,1].plot(range(1, n_tests+1), [alpha/n_tests] * n_tests, 'r--', 
                  label='본페로니 기준선')
    
    # FDR 기준선
    fdr_lines = [(i+1) / n_tests * alpha for i in range(n_tests)]
    axes[1,1].plot(range(1, n_tests+1), fdr_lines, 'g--', label='FDR 기준선')
    
    axes[1,1].set_xlabel('p-값 순위')
    axes[1,1].set_ylabel('p-값')
    axes[1,1].set_title('정렬된 p-값과 기준선들')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def demonstrate_real_world_example():
    """실제 데이터 분석 예시"""
    print("\n=== 실제 데이터 분석 종합 예시 ===\n")
    
    # 가상의 A/B 테스트 데이터
    np.random.seed(42)
    
    # 컨트롤 그룹 (기존 방법)
    control_conversion_rate = 0.12
    control_size = 1000
    control_conversions = np.random.binomial(1, control_conversion_rate, control_size)
    
    # 테스트 그룹 (새 방법)
    treatment_conversion_rate = 0.14  # 실제로 2%p 더 높음
    treatment_size = 1000
    treatment_conversions = np.random.binomial(1, treatment_conversion_rate, treatment_size)
    
    print("A/B 테스트 데이터 분석")
    print(f"컨트롤 그룹: {control_size}명 중 {np.sum(control_conversions)}명 전환")
    print(f"테스트 그룹: {treatment_size}명 중 {np.sum(treatment_conversions)}명 전환")
    
    # 1. 점추정
    control_rate = np.mean(control_conversions)
    treatment_rate = np.mean(treatment_conversions)
    effect_size = treatment_rate - control_rate
    
    print(f"\n점추정:")
    print(f"컨트롤 전환율: {control_rate:.1%}")
    print(f"테스트 전환율: {treatment_rate:.1%}")
    print(f"효과 크기: {effect_size:.1%}p")
    
    # 2. 신뢰구간
    control_ci = StatisticalInference.confidence_interval_proportion(
        np.sum(control_conversions), control_size, method='wilson')
    treatment_ci = StatisticalInference.confidence_interval_proportion(
        np.sum(treatment_conversions), treatment_size, method='wilson')
    
    print(f"\n95% 신뢰구간:")
    print(f"컨트롤: [{control_ci['lower']:.1%}, {control_ci['upper']:.1%}]")
    print(f"테스트: [{treatment_ci['lower']:.1%}, {treatment_ci['upper']:.1%}]")
    
    # 3. 가설검정 (여러 방법)
    
    # 비율의 차이에 대한 z-검정
    pooled_rate = (np.sum(control_conversions) + np.sum(treatment_conversions)) / (control_size + treatment_size)
    se_diff = np.sqrt(pooled_rate * (1 - pooled_rate) * (1/control_size + 1/treatment_size))
    z_stat = effect_size / se_diff
    p_value_z = 2 * (1 - stats.norm.cdf(abs(z_stat)))
    
    # 피셔의 정확검정
    from scipy.stats import contingency
    table = np.array([[np.sum(control_conversions), control_size - np.sum(control_conversions)],
                     [np.sum(treatment_conversions), treatment_size - np.sum(treatment_conversions)]])
    chi2_stat, p_value_chi2, dof, expected = stats.chi2_contingency(table)
    
    # 부트스트랩 검정
    bootstrap_test = Bootstrap.bootstrap_hypothesis_test(
        treatment_conversions, control_conversions, 
        statistic_func=lambda x, y: np.mean(x) - np.mean(y),
        n_bootstrap=2000
    )
    
    print(f"\n가설검정 결과:")
    print(f"Z-검정: z = {z_stat:.3f}, p = {p_value_z:.4f}")
    print(f"카이제곱 검정: χ² = {chi2_stat:.3f}, p = {p_value_chi2:.4f}")
    print(f"부트스트랩 검정: p = {bootstrap_test['p_value']:.4f}")
    
    # 4. 베이지안 분석 (간단한 베타-이항 모델)
    # 사전분포: Beta(1, 1) - 균등분포
    alpha_prior, beta_prior = 1, 1
    
    # 사후분포
    control_alpha_post = alpha_prior + np.sum(control_conversions)
    control_beta_post = beta_prior + control_size - np.sum(control_conversions)
    treatment_alpha_post = alpha_prior + np.sum(treatment_conversions)
    treatment_beta_post = beta_prior + treatment_size - np.sum(treatment_conversions)
    
    # 사후 표본 생성
    n_samples = 10000
    control_posterior = np.random.beta(control_alpha_post, control_beta_post, n_samples)
    treatment_posterior = np.random.beta(treatment_alpha_post, treatment_beta_post, n_samples)
    effect_posterior = treatment_posterior - control_posterior
    
    # 베이지안 신용구간
    effect_ci = np.percentile(effect_posterior, [2.5, 97.5])
    prob_positive = np.mean(effect_posterior > 0)
    prob_meaningful = np.mean(effect_posterior > 0.01)  # 1%p 이상 개선
    
    print(f"\n베이지안 분석:")
    print(f"효과 크기 95% 신용구간: [{effect_ci[0]:.1%}p, {effect_ci[1]:.1%}p]")
    print(f"테스트가 더 좋을 확률: {prob_positive:.1%}")
    print(f"의미있는 개선(>1%p) 확률: {prob_meaningful:.1%}")
    
    # 5. 실용적 해석
    relative_improvement = effect_size / control_rate
    print(f"\n실용적 해석:")
    print(f"상대적 개선: {relative_improvement:.1%}")
    
    if prob_meaningful > 0.95:
        recommendation = "강력히 권장"
    elif prob_meaningful > 0.8:
        recommendation = "권장"
    elif prob_meaningful > 0.5:
        recommendation = "약한 증거"
    else:
        recommendation = "권장하지 않음"
    
    print(f"권장사항: {recommendation}")
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 전환율 비교
    rates = [control_rate, treatment_rate]
    labels = ['컨트롤', '테스트']
    colors = ['lightblue', 'lightcoral']
    
    bars = axes[0,0].bar(labels, rates, color=colors, alpha=0.7)
    
    # 신뢰구간 추가
    axes[0,0].errorbar(['컨트롤'], [control_rate], 
                      yerr=[[control_rate - control_ci['lower']], 
                            [control_ci['upper'] - control_rate]], 
                      fmt='none', color='blue', capsize=5, capthick=2)
    axes[0,0].errorbar(['테스트'], [treatment_rate], 
                      yerr=[[treatment_rate - treatment_ci['lower']], 
                            [treatment_ci['upper'] - treatment_rate]], 
                      fmt='none', color='red', capsize=5, capthick=2)
    
    axes[0,0].set_ylabel('전환율')
    axes[0,0].set_title('A/B 테스트 결과 (95% 신뢰구간 포함)')
    
    # 각 바 위에 값 표시
    for bar, rate in zip(bars, rates):
        axes[0,0].text(bar.get_x() + bar.get_width()/2., rate + 0.005,
                      f'{rate:.1%}', ha='center', va='bottom', fontweight='bold')
    
    # 사후분포 시각화
    axes[0,1].hist(control_posterior, bins=50, alpha=0.6, density=True, 
                  label='컨트롤', color='blue')
    axes[0,1].hist(treatment_posterior, bins=50, alpha=0.6, density=True, 
                  label='테스트', color='red')
    axes[0,1].set_xlabel('전환율')
    axes[0,1].set_ylabel('밀도')
    axes[0,1].set_title('사후분포 비교')
    axes[0,1].legend()
    
    # 효과 크기 사후분포
    axes[1,0].hist(effect_posterior, bins=50, alpha=0.7, density=True, color='green')
    axes[1,0].axvline(0, color='red', linestyle='--', linewidth=2, label='차이 없음')
    axes[1,0].axvline(effect_ci[0], color='orange', linestyle='-', linewidth=2, label='95% 신용구간')
    axes[1,0].axvline(effect_ci[1], color='orange', linestyle='-', linewidth=2)
    axes[1,0].fill_between([effect_ci[0], effect_ci[1]], 
                          [0, 0], [axes[1,0].get_ylim()[1], axes[1,0].get_ylim()[1]], 
                          alpha=0.2, color='orange')
    axes[1,0].set_xlabel('효과 크기 (전환율 차이)')
    axes[1,0].set_ylabel('밀도')
    axes[1,0].set_title('효과 크기의 사후분포')
    axes[1,0].legend()
    
    # 부트스트랩 분포
    axes[1,1].hist(bootstrap_test['bootstrap_stats'], bins=50, alpha=0.7, 
                  density=True, color='purple')
    axes[1,1].axvline(bootstrap_test['observed_statistic'], color='red', 
                     linestyle='--', linewidth=2, 
                     label=f'관찰된 차이: {bootstrap_test["observed_statistic"]:.3f}')
    axes[1,1].axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.7)
    axes[1,1].set_xlabel('전환율 차이')
    axes[1,1].set_ylabel('밀도')
    axes[1,1].set_title('부트스트랩 분포 (귀무가설 하에서)')
    axes[1,1].legend()
    
    plt.tight_layout()
    plt.show()

def main():
    """메인 실행 함수"""
    print("📊 Day 20: 통계적 추론과 신뢰구간 실습")
    print("=" * 60)
    
    # 점추정 시연
    demonstrate_point_estimation()
    
    # 신뢰구간 시연
    demonstrate_confidence_intervals()
    
    # 부트스트랩 방법
    demonstrate_bootstrap()
    
    # 비모수 검정
    demonstrate_nonparametric_tests()
    
    # 견고 통계학
    demonstrate_robust_statistics()
    
    # 다중 비교 보정
    demonstrate_multiple_comparisons()
    
    # 실제 데이터 분석 예시
    demonstrate_real_world_example()
    
    print("\n" + "=" * 60)
    print("🎯 실습 완료!")
    print("\n주요 학습 내용:")
    print("1. 점추정과 구간추정의 차이와 활용")
    print("2. 신뢰구간의 올바른 해석과 구성")
    print("3. 부트스트랩을 통한 분포 자유 추론")
    print("4. 비모수 검정의 활용과 장점")
    print("5. 견고 통계학과 이상치 처리")
    print("6. 다중 비교 문제와 보정 방법")
    print("7. 베이지안과 빈도주의 접근법 비교")
    
    print("\n💡 실무 핵심 포인트:")
    print("- 신뢰구간 = 방법의 신뢰성, 구간 자체의 확률이 아님")
    print("- 부트스트랩은 복잡한 통계량에 매우 유용")
    print("- 정규성 가정 위반 시 비모수 방법 고려")
    print("- 이상치 존재 시 견고한 방법 선택")
    print("- 다중 검정 시 반드시 보정 적용")
    print("- 통계적 유의성 ≠ 실용적 중요성")

if __name__ == "__main__":
    main()