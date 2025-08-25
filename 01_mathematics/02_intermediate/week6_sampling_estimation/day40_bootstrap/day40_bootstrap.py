"""
Day 40: 부트스트래핑과 신뢰구간 (Bootstrap and Confidence Intervals) - 구현
Bootstrap Methods and Confidence Intervals Implementation

이 파일은 다양한 부트스트랩 방법과 신뢰구간 추정 기법을 구현합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.optimize import minimize_scalar
import pandas as pd
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# 시각화 설정
plt.style.use('default')
sns.set_palette("husl")

class Bootstrap:
    """기본 부트스트랩 클래스"""
    
    def __init__(self, data, random_state=42):
        """
        Parameters:
        - data: 원본 데이터 (1차원 배열)
        - random_state: 난수 시드
        """
        self.data = np.array(data)
        self.n = len(data)
        self.random_state = random_state
        np.random.seed(random_state)
    
    def sample(self, size=None, replace=True):
        """부트스트랩 샘플 생성"""
        if size is None:
            size = self.n
        
        if replace:
            # 복원추출 (표준 부트스트랩)
            indices = np.random.choice(self.n, size=size, replace=True)
        else:
            # 서브샘플링
            indices = np.random.choice(self.n, size=size, replace=False)
        
        return self.data[indices]
    
    def bootstrap_statistic(self, statistic_func, n_bootstrap=1000, **kwargs):
        """통계량의 부트스트랩 분포 생성"""
        bootstrap_stats = []
        
        for _ in range(n_bootstrap):
            bootstrap_sample = self.sample(**kwargs)
            stat = statistic_func(bootstrap_sample)
            bootstrap_stats.append(stat)
        
        return np.array(bootstrap_stats)
    
    def confidence_interval_percentile(self, statistic_func, confidence_level=0.95, n_bootstrap=1000):
        """백분위수 방법 신뢰구간"""
        bootstrap_stats = self.bootstrap_statistic(statistic_func, n_bootstrap)
        
        alpha = 1 - confidence_level
        lower_percentile = 100 * (alpha / 2)
        upper_percentile = 100 * (1 - alpha / 2)
        
        lower_bound = np.percentile(bootstrap_stats, lower_percentile)
        upper_bound = np.percentile(bootstrap_stats, upper_percentile)
        
        return lower_bound, upper_bound, bootstrap_stats
    
    def confidence_interval_basic(self, statistic_func, confidence_level=0.95, n_bootstrap=1000):
        """기본 부트스트랩 신뢰구간"""
        bootstrap_stats = self.bootstrap_statistic(statistic_func, n_bootstrap)
        observed_stat = statistic_func(self.data)
        
        alpha = 1 - confidence_level
        lower_percentile = 100 * (alpha / 2)
        upper_percentile = 100 * (1 - alpha / 2)
        
        # T* - T의 분위수
        differences = bootstrap_stats - observed_stat
        
        lower_bound = observed_stat - np.percentile(differences, upper_percentile)
        upper_bound = observed_stat - np.percentile(differences, lower_percentile)
        
        return lower_bound, upper_bound, bootstrap_stats

class BCaBootstrap:
    """BCa (Bias-Corrected and Accelerated) 부트스트랩"""
    
    def __init__(self, data, random_state=42):
        self.data = np.array(data)
        self.n = len(data)
        self.random_state = random_state
        np.random.seed(random_state)
    
    def _bias_correction(self, bootstrap_stats, observed_stat):
        """편향 보정 매개변수 z0 계산"""
        # 부트스트랩 통계량이 관측값보다 작은 비율
        proportion = np.sum(bootstrap_stats < observed_stat) / len(bootstrap_stats)
        
        # 표준정규분포의 역함수
        if proportion == 0:
            z0 = -np.inf
        elif proportion == 1:
            z0 = np.inf
        else:
            z0 = stats.norm.ppf(proportion)
        
        return z0
    
    def _acceleration_constant(self, statistic_func):
        """가속 상수 계산 (잭나이프 방법)"""
        n = self.n
        jackknife_stats = []
        
        # 각 관측값을 하나씩 제거하며 통계량 계산
        for i in range(n):
            jackknife_sample = np.concatenate([self.data[:i], self.data[i+1:]])
            stat = statistic_func(jackknife_sample)
            jackknife_stats.append(stat)
        
        jackknife_stats = np.array(jackknife_stats)
        jackknife_mean = np.mean(jackknife_stats)
        
        # 가속 상수 계산
        numerator = np.sum((jackknife_mean - jackknife_stats)**3)
        denominator = 6 * (np.sum((jackknife_mean - jackknife_stats)**2))**(3/2)
        
        if denominator == 0:
            acceleration = 0
        else:
            acceleration = numerator / denominator
        
        return acceleration
    
    def confidence_interval(self, statistic_func, confidence_level=0.95, n_bootstrap=2000):
        """BCa 신뢰구간 계산"""
        # 부트스트랩 통계량들
        bootstrap_stats = []
        for _ in range(n_bootstrap):
            bootstrap_sample = np.random.choice(self.data, size=self.n, replace=True)
            stat = statistic_func(bootstrap_sample)
            bootstrap_stats.append(stat)
        
        bootstrap_stats = np.array(bootstrap_stats)
        observed_stat = statistic_func(self.data)
        
        # 편향 보정
        z0 = self._bias_correction(bootstrap_stats, observed_stat)
        
        # 가속 상수
        acceleration = self._acceleration_constant(statistic_func)
        
        # 조정된 백분위수 계산
        alpha = 1 - confidence_level
        z_alpha_half = stats.norm.ppf(alpha / 2)
        z_one_minus_alpha_half = stats.norm.ppf(1 - alpha / 2)
        
        # BCa 조정
        def adjusted_percentile(z_value):
            numerator = z0 + z_value
            denominator = 1 - acceleration * (z0 + z_value)
            
            if abs(denominator) < 1e-10:
                return 0.5  # 안전 장치
            
            adjusted_z = z0 + numerator / denominator
            return stats.norm.cdf(adjusted_z)
        
        lower_p = adjusted_percentile(z_alpha_half)
        upper_p = adjusted_percentile(z_one_minus_alpha_half)
        
        # 백분위수를 [0, 1] 범위로 제한
        lower_p = max(0, min(1, lower_p))
        upper_p = max(0, min(1, upper_p))
        
        # 신뢰구간
        lower_bound = np.percentile(bootstrap_stats, 100 * lower_p)
        upper_bound = np.percentile(bootstrap_stats, 100 * upper_p)
        
        return lower_bound, upper_bound, bootstrap_stats, z0, acceleration

class ParametricBootstrap:
    """매개변수적 부트스트랩"""
    
    def __init__(self, data, distribution='normal', random_state=42):
        """
        Parameters:
        - data: 원본 데이터
        - distribution: 가정할 분포 ('normal', 'exponential', 'poisson' 등)
        """
        self.data = np.array(data)
        self.distribution = distribution
        self.random_state = random_state
        np.random.seed(random_state)
        
        # 분포 매개변수 추정
        self.params = self._fit_distribution()
    
    def _fit_distribution(self):
        """최우추정법으로 분포 매개변수 추정"""
        if self.distribution == 'normal':
            return {'loc': np.mean(self.data), 'scale': np.std(self.data, ddof=1)}
        elif self.distribution == 'exponential':
            return {'scale': 1 / np.mean(self.data)}
        elif self.distribution == 'poisson':
            return {'mu': np.mean(self.data)}
        elif self.distribution == 'gamma':
            # 모멘트 방법으로 추정
            sample_mean = np.mean(self.data)
            sample_var = np.var(self.data, ddof=1)
            shape = sample_mean**2 / sample_var
            scale = sample_var / sample_mean
            return {'a': shape, 'scale': scale}
        else:
            raise ValueError(f"지원하지 않는 분포: {self.distribution}")
    
    def sample(self, size=None):
        """매개변수적 부트스트랩 샘플 생성"""
        if size is None:
            size = len(self.data)
        
        if self.distribution == 'normal':
            return np.random.normal(self.params['loc'], self.params['scale'], size)
        elif self.distribution == 'exponential':
            return np.random.exponential(self.params['scale'], size)
        elif self.distribution == 'poisson':
            return np.random.poisson(self.params['mu'], size)
        elif self.distribution == 'gamma':
            return np.random.gamma(self.params['a'], self.params['scale'], size)
    
    def bootstrap_statistic(self, statistic_func, n_bootstrap=1000):
        """매개변수적 부트스트랩 분포"""
        bootstrap_stats = []
        
        for _ in range(n_bootstrap):
            bootstrap_sample = self.sample()
            stat = statistic_func(bootstrap_sample)
            bootstrap_stats.append(stat)
        
        return np.array(bootstrap_stats)
    
    def confidence_interval(self, statistic_func, confidence_level=0.95, n_bootstrap=1000):
        """매개변수적 부트스트랩 신뢰구간"""
        bootstrap_stats = self.bootstrap_statistic(statistic_func, n_bootstrap)
        
        alpha = 1 - confidence_level
        lower_percentile = 100 * (alpha / 2)
        upper_percentile = 100 * (1 - alpha / 2)
        
        lower_bound = np.percentile(bootstrap_stats, lower_percentile)
        upper_bound = np.percentile(bootstrap_stats, upper_percentile)
        
        return lower_bound, upper_bound, bootstrap_stats

class BlockBootstrap:
    """블록 부트스트랩 (시계열용)"""
    
    def __init__(self, data, block_length=None, random_state=42):
        """
        Parameters:
        - data: 시계열 데이터
        - block_length: 블록 길이 (None이면 자동 설정)
        """
        self.data = np.array(data)
        self.n = len(data)
        self.random_state = random_state
        np.random.seed(random_state)
        
        # 최적 블록 길이 설정
        if block_length is None:
            self.block_length = max(1, int(self.n**(1/3)))
        else:
            self.block_length = block_length
    
    def moving_block_bootstrap(self, n_blocks=None):
        """이동 블록 부트스트랩"""
        if n_blocks is None:
            n_blocks = int(np.ceil(self.n / self.block_length))
        
        # 가능한 블록 시작 위치
        max_start = self.n - self.block_length + 1
        if max_start <= 0:
            # 블록 길이가 데이터보다 길면 전체 데이터 반환
            return self.data.copy()
        
        bootstrap_sample = []
        
        for _ in range(n_blocks):
            # 랜덤 시작 위치 선택
            start_idx = np.random.randint(0, max_start)
            block = self.data[start_idx:start_idx + self.block_length]
            bootstrap_sample.extend(block)
        
        # 원래 길이만큼 자르기
        return np.array(bootstrap_sample[:self.n])
    
    def circular_block_bootstrap(self):
        """순환 블록 부트스트랩"""
        # 데이터를 순환적으로 확장
        extended_data = np.concatenate([self.data, self.data])
        
        n_blocks = int(np.ceil(self.n / self.block_length))
        bootstrap_sample = []
        
        for _ in range(n_blocks):
            # 시작 위치 (순환 고려)
            start_idx = np.random.randint(0, self.n)
            block = extended_data[start_idx:start_idx + self.block_length]
            bootstrap_sample.extend(block)
        
        return np.array(bootstrap_sample[:self.n])
    
    def bootstrap_statistic(self, statistic_func, n_bootstrap=1000, method='moving'):
        """블록 부트스트랩 통계량 분포"""
        bootstrap_stats = []
        
        for _ in range(n_bootstrap):
            if method == 'moving':
                bootstrap_sample = self.moving_block_bootstrap()
            elif method == 'circular':
                bootstrap_sample = self.circular_block_bootstrap()
            else:
                raise ValueError("method는 'moving' 또는 'circular'이어야 합니다.")
            
            stat = statistic_func(bootstrap_sample)
            bootstrap_stats.append(stat)
        
        return np.array(bootstrap_stats)

class BayesianBootstrap:
    """베이지안 부트스트랩"""
    
    def __init__(self, data, random_state=42):
        self.data = np.array(data)
        self.n = len(data)
        self.random_state = random_state
        np.random.seed(random_state)
    
    def sample_weights(self):
        """디리클레 분포에서 가중치 샘플링"""
        # Dir(1, 1, ..., 1)에서 가중치 생성
        weights = np.random.exponential(1, size=self.n)
        weights = weights / np.sum(weights)
        return weights
    
    def weighted_statistic(self, statistic_func, weights):
        """가중 통계량 계산"""
        # 대부분의 통계량은 가중 버전이 필요
        # 여기서는 가중 평균을 예시로 구현
        if statistic_func.__name__ == 'mean' or 'mean' in str(statistic_func):
            return np.sum(weights * self.data)
        elif statistic_func.__name__ == 'var' or 'var' in str(statistic_func):
            weighted_mean = np.sum(weights * self.data)
            weighted_var = np.sum(weights * (self.data - weighted_mean)**2)
            return weighted_var
        else:
            # 일반적인 경우: 다항 샘플링으로 근사
            indices = np.random.choice(self.n, size=self.n, p=weights)
            pseudo_sample = self.data[indices]
            return statistic_func(pseudo_sample)
    
    def bootstrap_statistic(self, statistic_func, n_bootstrap=1000):
        """베이지안 부트스트랩 분포"""
        bootstrap_stats = []
        
        for _ in range(n_bootstrap):
            weights = self.sample_weights()
            stat = self.weighted_statistic(statistic_func, weights)
            bootstrap_stats.append(stat)
        
        return np.array(bootstrap_stats)

def demonstrate_basic_bootstrap():
    """기본 부트스트랩 데모"""
    print("=== 기본 부트스트랩 데모 ===")
    
    # 샘플 데이터 생성 (비대칭 분포)
    np.random.seed(42)
    # 감마 분포에서 샘플링
    data = np.random.gamma(2, 2, size=50)
    
    print(f"원본 데이터: n={len(data)}")
    print(f"표본 평균: {np.mean(data):.3f}")
    print(f"표본 중위수: {np.median(data):.3f}")
    print(f"표본 표준편차: {np.std(data, ddof=1):.3f}")
    
    # 부트스트랩 객체 생성
    bootstrap = Bootstrap(data)
    
    # 다양한 통계량에 대한 신뢰구간
    statistics = {
        'mean': np.mean,
        'median': np.median,
        'std': lambda x: np.std(x, ddof=1),
        '10th_percentile': lambda x: np.percentile(x, 10),
        '90th_percentile': lambda x: np.percentile(x, 90)
    }
    
    confidence_intervals = {}
    
    print(f"\n95% 신뢰구간 (백분위수 방법):")
    for name, func in statistics.items():
        lower, upper, bootstrap_dist = bootstrap.confidence_interval_percentile(
            func, confidence_level=0.95, n_bootstrap=2000
        )
        confidence_intervals[name] = {
            'observed': func(data),
            'ci_lower': lower,
            'ci_upper': upper,
            'bootstrap_dist': bootstrap_dist
        }
        
        print(f"{name}: {func(data):.3f} [{lower:.3f}, {upper:.3f}]")
    
    # 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.ravel()
    
    for i, (name, results) in enumerate(confidence_intervals.items()):
        if i >= 5:  # 5개만 시각화
            break
        
        # 부트스트랩 분포 히스토그램
        axes[i].hist(results['bootstrap_dist'], bins=50, density=True, 
                    alpha=0.7, color='skyblue', edgecolor='black', linewidth=0.5)
        
        # 관측값과 신뢰구간 표시
        axes[i].axvline(results['observed'], color='red', linewidth=2, 
                       linestyle='-', label=f"관측값: {results['observed']:.3f}")
        axes[i].axvline(results['ci_lower'], color='green', linewidth=2, 
                       linestyle='--', label=f"CI 하한: {results['ci_lower']:.3f}")
        axes[i].axvline(results['ci_upper'], color='green', linewidth=2, 
                       linestyle='--', label=f"CI 상한: {results['ci_upper']:.3f}")
        
        axes[i].set_title(f'{name.title()} 부트스트랩 분포')
        axes[i].set_xlabel('값')
        axes[i].set_ylabel('밀도')
        axes[i].legend(fontsize=8)
        axes[i].grid(True, alpha=0.3)
    
    # 마지막 subplot은 원본 데이터 히스토그램
    axes[5].hist(data, bins=15, density=True, alpha=0.7, color='lightcoral')
    axes[5].set_title('원본 데이터 분포')
    axes[5].set_xlabel('값')
    axes[5].set_ylabel('밀도')
    axes[5].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return data, confidence_intervals

def demonstrate_bca_bootstrap():
    """BCa 부트스트랩 데모"""
    print("\n=== BCa 부트스트랩 데모 ===")
    
    # 편향이 있는 통계량 예제: 상관계수
    np.random.seed(42)
    n = 30
    
    # 상관계수가 0.7인 이변량 정규분포
    rho_true = 0.7
    mean = [0, 0]
    cov = [[1, rho_true], [rho_true, 1]]
    
    bivariate_data = np.random.multivariate_normal(mean, cov, n)
    x = bivariate_data[:, 0]
    y = bivariate_data[:, 1]
    
    def correlation_coefficient(data_pair):
        """상관계수 계산 (data_pair는 2×n 배열)"""
        if len(data_pair.shape) == 1:
            # Bootstrap에서 1차원으로 전달되는 경우 처리
            return np.nan
        
        if data_pair.shape[0] == 2:
            x_data, y_data = data_pair[0], data_pair[1]
        else:
            x_data, y_data = data_pair[:, 0], data_pair[:, 1]
        
        return np.corrcoef(x_data, y_data)[0, 1]
    
    # 관측된 상관계수
    observed_corr = np.corrcoef(x, y)[0, 1]
    print(f"관측된 상관계수: {observed_corr:.4f} (실제값: {rho_true:.1f})")
    
    # 이변량 데이터를 위한 특별 부트스트랩
    data_combined = np.column_stack([x, y])
    
    class CorrelationBootstrap:
        def __init__(self, data):
            self.data = data
            self.n = len(data)
        
        def bootstrap_correlation(self, n_bootstrap=2000):
            bootstrap_corrs = []
            
            for _ in range(n_bootstrap):
                # 쌍을 유지하며 재샘플링
                indices = np.random.choice(self.n, size=self.n, replace=True)
                bootstrap_sample = self.data[indices]
                corr = np.corrcoef(bootstrap_sample[:, 0], bootstrap_sample[:, 1])[0, 1]
                bootstrap_corrs.append(corr)
            
            return np.array(bootstrap_corrs)
        
        def jackknife_correlation(self):
            """잭나이프 상관계수들"""
            jackknife_corrs = []
            
            for i in range(self.n):
                # i번째 관측값 제거
                jackknife_data = np.concatenate([self.data[:i], self.data[i+1:]])
                corr = np.corrcoef(jackknife_data[:, 0], jackknife_data[:, 1])[0, 1]
                jackknife_corrs.append(corr)
            
            return np.array(jackknife_corrs)
    
    corr_bootstrap = CorrelationBootstrap(data_combined)
    
    # 부트스트랩 분포
    bootstrap_corrs = corr_bootstrap.bootstrap_correlation(2000)
    
    # 잭나이프로 가속 상수 계산
    jackknife_corrs = corr_bootstrap.jackknife_correlation()
    jack_mean = np.mean(jackknife_corrs)
    
    # 가속 상수
    numerator = np.sum((jack_mean - jackknife_corrs)**3)
    denominator = 6 * (np.sum((jack_mean - jackknife_corrs)**2))**(3/2)
    acceleration = numerator / denominator if denominator != 0 else 0
    
    # 편향 보정
    proportion = np.mean(bootstrap_corrs < observed_corr)
    z0 = stats.norm.ppf(proportion) if 0 < proportion < 1 else 0
    
    print(f"편향 보정 매개변수 z0: {z0:.4f}")
    print(f"가속 상수: {acceleration:.4f}")
    
    # 다양한 신뢰구간 방법 비교
    alpha = 0.05
    
    # 1. 백분위수 방법
    percentile_lower = np.percentile(bootstrap_corrs, 100 * alpha/2)
    percentile_upper = np.percentile(bootstrap_corrs, 100 * (1 - alpha/2))
    
    # 2. BCa 방법
    z_alpha_2 = stats.norm.ppf(alpha/2)
    z_1_alpha_2 = stats.norm.ppf(1 - alpha/2)
    
    def bca_percentile(z_val):
        numerator = z0 + z_val
        denominator = 1 - acceleration * (z0 + z_val)
        
        if abs(denominator) < 1e-10:
            return 0.5
        
        adjusted_z = z0 + numerator / denominator
        return max(0, min(1, stats.norm.cdf(adjusted_z)))
    
    bca_lower_p = bca_percentile(z_alpha_2)
    bca_upper_p = bca_percentile(z_1_alpha_2)
    
    bca_lower = np.percentile(bootstrap_corrs, 100 * bca_lower_p)
    bca_upper = np.percentile(bootstrap_corrs, 100 * bca_upper_p)
    
    # 3. 이론적 신뢰구간 (Fisher's z-transformation)
    fisher_z = 0.5 * np.log((1 + observed_corr) / (1 - observed_corr))
    se_fisher_z = 1 / np.sqrt(n - 3)
    z_critical = stats.norm.ppf(1 - alpha/2)
    
    fisher_lower = fisher_z - z_critical * se_fisher_z
    fisher_upper = fisher_z + z_critical * se_fisher_z
    
    # 다시 상관계수로 변환
    theory_lower = (np.exp(2 * fisher_lower) - 1) / (np.exp(2 * fisher_lower) + 1)
    theory_upper = (np.exp(2 * fisher_upper) - 1) / (np.exp(2 * fisher_upper) + 1)
    
    print(f"\n95% 신뢰구간 비교:")
    print(f"백분위수:    [{percentile_lower:.4f}, {percentile_upper:.4f}]")
    print(f"BCa:         [{bca_lower:.4f}, {bca_upper:.4f}]")
    print(f"이론적:      [{theory_lower:.4f}, {theory_upper:.4f}]")
    
    # 시각화
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # 부트스트랩 분포
    axes[0].hist(bootstrap_corrs, bins=50, density=True, alpha=0.7, 
                color='lightblue', edgecolor='black')
    
    # 신뢰구간들 표시
    axes[0].axvline(observed_corr, color='red', linewidth=2, label=f'관측값: {observed_corr:.3f}')
    axes[0].axvline(percentile_lower, color='green', linestyle='--', label='백분위수')
    axes[0].axvline(percentile_upper, color='green', linestyle='--')
    axes[0].axvline(bca_lower, color='orange', linestyle=':', linewidth=2, label='BCa')
    axes[0].axvline(bca_upper, color='orange', linestyle=':', linewidth=2)
    axes[0].axvline(theory_lower, color='purple', linestyle='-.', label='이론적')
    axes[0].axvline(theory_upper, color='purple', linestyle='-.')
    
    axes[0].set_title('상관계수의 부트스트랩 분포')
    axes[0].set_xlabel('상관계수')
    axes[0].set_ylabel('밀도')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 원본 데이터 산점도
    axes[1].scatter(x, y, alpha=0.7, s=50)
    axes[1].set_xlabel('X')
    axes[1].set_ylabel('Y')
    axes[1].set_title(f'원본 데이터 (r = {observed_corr:.3f})')
    axes[1].grid(True, alpha=0.3)
    
    # 회귀선 추가
    z = np.polyfit(x, y, 1)
    p = np.poly1d(z)
    axes[1].plot(sorted(x), p(sorted(x)), "r--", alpha=0.8)
    
    plt.tight_layout()
    plt.show()
    
    return bootstrap_corrs, {
        'percentile': (percentile_lower, percentile_upper),
        'bca': (bca_lower, bca_upper),
        'theoretical': (theory_lower, theory_upper)
    }

def demonstrate_parametric_bootstrap():
    """매개변수적 부트스트랩 데모"""
    print("\n=== 매개변수적 부트스트랩 데모 ===")
    
    # 극값 문제: 최댓값의 분포
    np.random.seed(42)
    
    # 지수분포에서 샘플
    true_scale = 2.0
    n = 20
    data = np.random.exponential(true_scale, n)
    
    print(f"지수분포 데이터: n={n}, 실제 scale={true_scale}")
    print(f"표본 평균: {np.mean(data):.3f}")
    print(f"표본 최댓값: {np.max(data):.3f}")
    
    # 최댓값 통계량
    max_statistic = lambda x: np.max(x)
    
    # 1. 비매개변수적 부트스트랩
    nonparam_bootstrap = Bootstrap(data)
    nonparam_max_dist = nonparam_bootstrap.bootstrap_statistic(max_statistic, 2000)
    
    # 2. 매개변수적 부트스트랩 (지수분포 가정)
    param_bootstrap = ParametricBootstrap(data, distribution='exponential')
    param_max_dist = param_bootstrap.bootstrap_statistic(max_statistic, 2000)
    
    # 3. 이론적 최댓값 분포 (지수분포의 최댓값)
    # F_max(x) = [F(x)]^n = [1 - exp(-x/θ)]^n
    estimated_scale = np.mean(data)  # MLE for exponential
    
    def theoretical_max_cdf(x):
        return (1 - np.exp(-x / estimated_scale))**n
    
    def theoretical_max_pdf(x):
        cdf_val = 1 - np.exp(-x / estimated_scale)
        return n * (cdf_val**(n-1)) * np.exp(-x / estimated_scale) / estimated_scale
    
    # 신뢰구간 계산
    observed_max = np.max(data)
    
    nonparam_ci = np.percentile(nonparam_max_dist, [2.5, 97.5])
    param_ci = np.percentile(param_max_dist, [2.5, 97.5])
    
    # 이론적 신뢰구간 (수치적으로 계산)
    def find_quantile(p):
        from scipy.optimize import fsolve
        
        def equation(x):
            return theoretical_max_cdf(x) - p
        
        try:
            return fsolve(equation, observed_max)[0]
        except:
            return np.nan
    
    theory_lower = find_quantile(0.025)
    theory_upper = find_quantile(0.975)
    
    print(f"\n최댓값 분석:")
    print(f"관측 최댓값: {observed_max:.3f}")
    print(f"비매개변수 CI: [{nonparam_ci[0]:.3f}, {nonparam_ci[1]:.3f}]")
    print(f"매개변수 CI:   [{param_ci[0]:.3f}, {param_ci[1]:.3f}]")
    print(f"이론적 CI:     [{theory_lower:.3f}, {theory_upper:.3f}]")
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 원본 데이터
    axes[0, 0].hist(data, bins=10, density=True, alpha=0.7, color='lightcoral')
    x_range = np.linspace(0, max(data) * 1.2, 100)
    theoretical_pdf = (1 / estimated_scale) * np.exp(-x_range / estimated_scale)
    axes[0, 0].plot(x_range, theoretical_pdf, 'r-', linewidth=2, label='추정된 지수분포')
    axes[0, 0].set_title('원본 데이터와 추정 분포')
    axes[0, 0].set_xlabel('값')
    axes[0, 0].set_ylabel('밀도')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 부트스트랩 최댓값 분포 비교
    axes[0, 1].hist(nonparam_max_dist, bins=30, density=True, alpha=0.6, 
                   color='blue', label='비매개변수적', edgecolor='black')
    axes[0, 1].hist(param_max_dist, bins=30, density=True, alpha=0.6, 
                   color='green', label='매개변수적', edgecolor='black')
    
    # 이론적 PDF
    max_range = np.linspace(min(nonparam_max_dist), max(param_max_dist), 100)
    theory_pdf = [theoretical_max_pdf(x) for x in max_range]
    axes[0, 1].plot(max_range, theory_pdf, 'r-', linewidth=2, label='이론적')
    
    axes[0, 1].axvline(observed_max, color='black', linestyle='--', linewidth=2, label='관측값')
    axes[0, 1].set_title('최댓값의 부트스트랩 분포')
    axes[0, 1].set_xlabel('최댓값')
    axes[0, 1].set_ylabel('밀도')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Q-Q plot으로 분포 비교
    from scipy.stats import probplot
    
    axes[1, 0].scatter(np.sort(nonparam_max_dist), np.sort(param_max_dist), alpha=0.6)
    min_val = min(np.min(nonparam_max_dist), np.min(param_max_dist))
    max_val = max(np.max(nonparam_max_dist), np.max(param_max_dist))
    axes[1, 0].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
    axes[1, 0].set_xlabel('비매개변수적 부트스트랩')
    axes[1, 0].set_ylabel('매개변수적 부트스트랩')
    axes[1, 0].set_title('Q-Q Plot: 부트스트랩 방법 비교')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 신뢰구간 비교
    methods = ['비매개변수', '매개변수', '이론적']
    ci_lowers = [nonparam_ci[0], param_ci[0], theory_lower]
    ci_uppers = [nonparam_ci[1], param_ci[1], theory_upper]
    
    y_pos = np.arange(len(methods))
    axes[1, 1].errorbar([observed_max]*3, y_pos, 
                       xerr=[np.array(ci_uppers) - observed_max, observed_max - np.array(ci_lowers)],
                       fmt='o', capsize=5, capthick=2, linewidth=2)
    
    axes[1, 1].set_yticks(y_pos)
    axes[1, 1].set_yticklabels(methods)
    axes[1, 1].set_xlabel('최댓값')
    axes[1, 1].set_title('95% 신뢰구간 비교')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return {
        'nonparametric': nonparam_max_dist,
        'parametric': param_max_dist,
        'confidence_intervals': {
            'nonparametric': nonparam_ci,
            'parametric': param_ci,
            'theoretical': [theory_lower, theory_upper]
        }
    }

def demonstrate_block_bootstrap():
    """블록 부트스트랩 데모 (시계열)"""
    print("\n=== 블록 부트스트랩 데모 (시계열) ===")
    
    # AR(1) 시계열 생성
    np.random.seed(42)
    n = 200
    phi = 0.7  # 자기상관 계수
    sigma = 1.0
    
    # AR(1): X_t = φ * X_{t-1} + ε_t
    timeseries = np.zeros(n)
    timeseries[0] = np.random.normal(0, sigma / np.sqrt(1 - phi**2))  # 정상분포 초기값
    
    for t in range(1, n):
        timeseries[t] = phi * timeseries[t-1] + np.random.normal(0, sigma)
    
    print(f"AR(1) 시계열: n={n}, φ={phi}")
    print(f"표본 평균: {np.mean(timeseries):.3f}")
    print(f"표본 자기상관(lag=1): {np.corrcoef(timeseries[:-1], timeseries[1:])[0,1]:.3f}")
    
    # 자기상관 함수 계산
    def autocorr_function(x, max_lag=10):
        """표본 자기상관함수"""
        n = len(x)
        autocorrs = []
        
        for lag in range(max_lag + 1):
            if lag == 0:
                autocorrs.append(1.0)
            else:
                corr = np.corrcoef(x[:-lag], x[lag:])[0, 1]
                autocorrs.append(corr)
        
        return np.array(autocorrs)
    
    # 관측된 자기상관함수
    observed_acf = autocorr_function(timeseries, 10)
    
    # 평균의 표준오차 (시계열)
    def mean_statistic(x):
        return np.mean(x)
    
    # 1. 일반 부트스트랩 (부적절 - 자기상관 무시)
    regular_bootstrap = Bootstrap(timeseries)
    regular_means = regular_bootstrap.bootstrap_statistic(mean_statistic, 1000)
    
    # 2. 블록 부트스트랩
    block_lengths = [5, 10, 20]
    block_results = {}
    
    for block_length in block_lengths:
        block_bootstrap = BlockBootstrap(timeseries, block_length=block_length)
        
        # 이동 블록
        moving_means = block_bootstrap.bootstrap_statistic(mean_statistic, 1000, method='moving')
        
        # 순환 블록
        circular_means = block_bootstrap.bootstrap_statistic(mean_statistic, 1000, method='circular')
        
        block_results[block_length] = {
            'moving': moving_means,
            'circular': circular_means
        }
    
    # 이론적 표준오차 (AR(1)의 경우)
    # Var[X̄] ≈ σ²/n * (1 + 2φ/(1-φ)) for large n
    theoretical_var = (sigma**2 / n) * (1 + 2*phi / (1 - phi))
    theoretical_se = np.sqrt(theoretical_var)
    
    print(f"\n평균의 표준오차 비교:")
    print(f"일반 부트스트랩:     {np.std(regular_means):.4f}")
    
    for block_length in block_lengths:
        moving_se = np.std(block_results[block_length]['moving'])
        circular_se = np.std(block_results[block_length]['circular'])
        print(f"블록 길이 {block_length:2d} - 이동:  {moving_se:.4f}")
        print(f"블록 길이 {block_length:2d} - 순환:  {circular_se:.4f}")
    
    print(f"이론적 표준오차:      {theoretical_se:.4f}")
    
    # 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 원본 시계열
    axes[0, 0].plot(timeseries, linewidth=1, alpha=0.8)
    axes[0, 0].set_title('AR(1) 시계열')
    axes[0, 0].set_xlabel('시간')
    axes[0, 0].set_ylabel('값')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 자기상관함수
    lags = np.arange(len(observed_acf))
    axes[0, 1].bar(lags, observed_acf, alpha=0.7, color='skyblue')
    
    # 이론적 ACF
    theoretical_acf = [phi**lag for lag in lags]
    axes[0, 1].plot(lags, theoretical_acf, 'ro-', linewidth=2, label='이론적')
    
    axes[0, 1].set_title('자기상관함수')
    axes[0, 1].set_xlabel('Lag')
    axes[0, 1].set_ylabel('ACF')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 부트스트랩 평균 분포 비교
    axes[0, 2].hist(regular_means, bins=30, density=True, alpha=0.6, 
                   color='red', label='일반 부트스트랩')
    
    # 가장 좋은 블록 길이 선택 (이론적 SE에 가장 가까운)
    best_block_length = min(block_lengths, 
                           key=lambda bl: abs(np.std(block_results[bl]['moving']) - theoretical_se))
    
    axes[0, 2].hist(block_results[best_block_length]['moving'], bins=30, density=True, 
                   alpha=0.6, color='green', label=f'블록 부트스트랩 (l={best_block_length})')
    
    # 이론적 분포 (정규근사)
    x_range = np.linspace(np.min(regular_means), np.max(regular_means), 100)
    theoretical_pdf = stats.norm.pdf(x_range, np.mean(timeseries), theoretical_se)
    axes[0, 2].plot(x_range, theoretical_pdf, 'k-', linewidth=2, label='이론적')
    
    axes[0, 2].set_title('평균의 부트스트랩 분포')
    axes[0, 2].set_xlabel('표본 평균')
    axes[0, 2].set_ylabel('밀도')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # 블록 길이별 표준오차
    block_lengths_extended = list(range(2, 31))
    se_by_block_length = []
    
    for bl in block_lengths_extended:
        block_bootstrap_temp = BlockBootstrap(timeseries, block_length=bl)
        means_temp = block_bootstrap_temp.bootstrap_statistic(mean_statistic, 500, method='moving')
        se_by_block_length.append(np.std(means_temp))
    
    axes[1, 0].plot(block_lengths_extended, se_by_block_length, 'bo-', linewidth=2, markersize=4)
    axes[1, 0].axhline(y=theoretical_se, color='red', linestyle='--', linewidth=2, label='이론적 SE')
    axes[1, 0].axhline(y=np.std(regular_means), color='green', linestyle='--', linewidth=2, label='일반 부트스트랩 SE')
    axes[1, 0].set_xlabel('블록 길이')
    axes[1, 0].set_ylabel('표준오차')
    axes[1, 0].set_title('블록 길이에 따른 SE')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 블록 부트스트랩 샘플 예시
    block_bootstrap_example = BlockBootstrap(timeseries, block_length=10)
    example_sample = block_bootstrap_example.moving_block_bootstrap()
    
    axes[1, 1].plot(timeseries[:50], 'b-', linewidth=2, label='원본', alpha=0.8)
    axes[1, 1].plot(example_sample[:50], 'r-', linewidth=2, label='블록 부트스트랩', alpha=0.8)
    axes[1, 1].set_xlabel('시간')
    axes[1, 1].set_ylabel('값')
    axes[1, 1].set_title('블록 부트스트랩 샘플 예시 (첫 50개)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # 신뢰구간 폭 비교
    methods = ['일반', f'블록(l={best_block_length})', '이론적']
    
    # 95% 신뢰구간 계산
    regular_ci = np.percentile(regular_means, [2.5, 97.5])
    block_ci = np.percentile(block_results[best_block_length]['moving'], [2.5, 97.5])
    theoretical_ci = [np.mean(timeseries) - 1.96 * theoretical_se, 
                     np.mean(timeseries) + 1.96 * theoretical_se]
    
    ci_widths = [regular_ci[1] - regular_ci[0], 
                block_ci[1] - block_ci[0], 
                theoretical_ci[1] - theoretical_ci[0]]
    
    axes[1, 2].bar(methods, ci_widths, color=['red', 'green', 'blue'], alpha=0.7)
    axes[1, 2].set_ylabel('신뢰구간 폭')
    axes[1, 2].set_title('95% 신뢰구간 폭 비교')
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return {
        'timeseries': timeseries,
        'regular_bootstrap': regular_means,
        'block_bootstrap': block_results,
        'theoretical_se': theoretical_se,
        'best_block_length': best_block_length
    }

def main():
    """메인 실행 함수"""
    print("Day 40: 부트스트래핑과 신뢰구간 종합 실습")
    print("=" * 60)
    
    # 기본 부트스트랩
    basic_results = demonstrate_basic_bootstrap()
    
    # BCa 부트스트랩
    bca_results = demonstrate_bca_bootstrap()
    
    # 매개변수적 부트스트랩
    parametric_results = demonstrate_parametric_bootstrap()
    
    # 블록 부트스트랩
    block_results = demonstrate_block_bootstrap()
    
    print("\n" + "=" * 60)
    print("Day 40 부트스트래핑과 신뢰구간 실습 완료!")
    print("다양한 부트스트랩 방법들과 신뢰구간 추정을 성공적으로 구현했습니다.")
    
    # 핵심 결과 요약
    print("\n📊 주요 결과 요약:")
    
    data, basic_cis = basic_results
    print(f"- 기본 부트스트랩: 평균 CI [{basic_cis['mean']['ci_lower']:.3f}, {basic_cis['mean']['ci_upper']:.3f}]")
    
    bootstrap_corrs, ci_comparison = bca_results
    bca_ci = ci_comparison['bca']
    percentile_ci = ci_comparison['percentile']
    print(f"- BCa vs 백분위수: BCa [{bca_ci[0]:.3f}, {bca_ci[1]:.3f}] vs 백분위수 [{percentile_ci[0]:.3f}, {percentile_ci[1]:.3f}]")
    
    param_results = parametric_results
    nonparam_ci = param_results['confidence_intervals']['nonparametric']
    param_ci = param_results['confidence_intervals']['parametric']
    print(f"- 매개변수적 부트스트랩: 더 좁은 CI [{param_ci[0]:.3f}, {param_ci[1]:.3f}] vs [{nonparam_ci[0]:.3f}, {nonparam_ci[1]:.3f}]")
    
    block_data = block_results
    best_block = block_data['best_block_length']
    theoretical_se = block_data['theoretical_se']
    print(f"- 블록 부트스트랩: 최적 블록 길이 {best_block}, 이론적 SE {theoretical_se:.4f}")
    
    return {
        'basic': basic_results,
        'bca': bca_results,
        'parametric': parametric_results,
        'block': block_results
    }

if __name__ == "__main__":
    results = main()