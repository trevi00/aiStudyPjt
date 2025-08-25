"""
Day 36: 몬테카를로 방법 (Monte Carlo Methods) - 구현
Monte Carlo Methods Implementation

이 파일은 몬테카를로 방법의 다양한 기법들을 실제로 구현하고 시각화합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats, integrate
from scipy.optimize import minimize
import pandas as pd
from collections import defaultdict
import time
import warnings
warnings.filterwarnings('ignore')

# 시각화 설정
plt.style.use('default')
sns.set_palette("husl")

class MonteCarloIntegrator:
    """몬테카를로 적분 계산기"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        np.random.seed(random_state)
        self.history = defaultdict(list)
    
    def uniform_sampling_1d(self, func, a, b, n_samples, track_convergence=True):
        """1차원 균등 샘플링을 통한 적분"""
        # 균등분포에서 샘플링
        x_samples = np.random.uniform(a, b, n_samples)
        
        # 함수값 계산
        y_values = func(x_samples)
        
        # 몬테카를로 추정
        integral_estimate = (b - a) * np.mean(y_values)
        
        if track_convergence:
            # 수렴 과정 추적
            cumulative_estimates = []
            for i in range(1, n_samples + 1):
                current_estimate = (b - a) * np.mean(y_values[:i])
                cumulative_estimates.append(current_estimate)
            
            self.history['uniform_1d'] = {
                'estimates': cumulative_estimates,
                'samples': list(range(1, n_samples + 1)),
                'final_estimate': integral_estimate,
                'std_error': (b - a) * np.std(y_values) / np.sqrt(n_samples)
            }
        
        return integral_estimate
    
    def uniform_sampling_nd(self, func, bounds, n_samples):
        """다차원 균등 샘플링을 통한 적분"""
        dimension = len(bounds)
        
        # 다차원 균등 샘플링
        samples = np.random.uniform(
            [bound[0] for bound in bounds],
            [bound[1] for bound in bounds],
            (n_samples, dimension)
        )
        
        # 함수값 계산
        y_values = np.array([func(sample) for sample in samples])
        
        # 적분 영역의 부피
        volume = np.prod([bound[1] - bound[0] for bound in bounds])
        
        # 몬테카를로 추정
        integral_estimate = volume * np.mean(y_values)
        std_error = volume * np.std(y_values) / np.sqrt(n_samples)
        
        return integral_estimate, std_error
    
    def hit_or_miss_method(self, indicator_func, bounds, n_samples):
        """Hit-or-Miss 방법으로 영역의 면적/부피 계산"""
        dimension = len(bounds)
        
        # 경계 상자에서 균등 샘플링
        samples = np.random.uniform(
            [bound[0] for bound in bounds],
            [bound[1] for bound in bounds],
            (n_samples, dimension)
        )
        
        # 영역 내부 점 확인
        inside_points = 0
        for sample in samples:
            if indicator_func(sample):
                inside_points += 1
        
        # 경계 상자의 부피
        box_volume = np.prod([bound[1] - bound[0] for bound in bounds])
        
        # 영역의 부피 추정
        area_estimate = box_volume * inside_points / n_samples
        
        return area_estimate, inside_points / n_samples

class DistributionSampler:
    """다양한 확률분포에서의 샘플링"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        np.random.seed(random_state)
    
    def inverse_transform_sampling(self, inverse_cdf, n_samples):
        """역함수 변환을 통한 샘플링"""
        # 균등분포 샘플
        u_samples = np.random.uniform(0, 1, n_samples)
        
        # 역함수 변환
        x_samples = inverse_cdf(u_samples)
        
        return x_samples
    
    def exponential_sampling(self, lam, n_samples):
        """지수분포 샘플링 (역함수 변환 사용)"""
        u_samples = np.random.uniform(0, 1, n_samples)
        # F^(-1)(u) = -ln(1-u)/λ
        x_samples = -np.log(1 - u_samples) / lam
        return x_samples
    
    def rejection_sampling(self, target_pdf, proposal_sampler, proposal_pdf, M, n_samples):
        """거부 샘플링"""
        samples = []
        n_attempts = 0
        n_accepted = 0
        
        while len(samples) < n_samples:
            # 제안분포에서 샘플링
            x = proposal_sampler(1)[0]
            u = np.random.uniform(0, 1)
            
            n_attempts += 1
            
            # 수용/거부 결정
            if u <= target_pdf(x) / (M * proposal_pdf(x)):
                samples.append(x)
                n_accepted += 1
        
        acceptance_rate = n_accepted / n_attempts
        return np.array(samples), acceptance_rate
    
    def box_muller_transform(self, n_samples):
        """Box-Muller 변환으로 정규분포 샘플링"""
        # 짝수 개 샘플 생성을 위해 조정
        n_pairs = (n_samples + 1) // 2
        
        # 균등분포 샘플
        u1 = np.random.uniform(0, 1, n_pairs)
        u2 = np.random.uniform(0, 1, n_pairs)
        
        # Box-Muller 변환
        z1 = np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2)
        z2 = np.sqrt(-2 * np.log(u1)) * np.sin(2 * np.pi * u2)
        
        # 결합 및 필요한 개수만큼 반환
        samples = np.concatenate([z1, z2])[:n_samples]
        return samples

class VarianceReduction:
    """분산 감소 기법들"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        np.random.seed(random_state)
    
    def control_variates(self, target_func, control_func, control_mean, bounds, n_samples):
        """대조변수법"""
        # 샘플링
        x_samples = np.random.uniform(bounds[0], bounds[1], n_samples)
        
        # 함수값 계산
        f_values = target_func(x_samples)
        g_values = control_func(x_samples)
        
        # 최적 제어 계수 계산
        covariance = np.cov(f_values, g_values)[0, 1]
        variance_g = np.var(g_values)
        c_optimal = covariance / variance_g if variance_g > 0 else 0
        
        # 제어된 추정량
        controlled_values = f_values - c_optimal * (g_values - control_mean)
        
        # 표준 몬테카를로 추정
        standard_estimate = (bounds[1] - bounds[0]) * np.mean(f_values)
        standard_variance = (bounds[1] - bounds[0])**2 * np.var(f_values) / n_samples
        
        # 제어된 추정
        controlled_estimate = (bounds[1] - bounds[0]) * np.mean(controlled_values)
        controlled_variance = (bounds[1] - bounds[0])**2 * np.var(controlled_values) / n_samples
        
        return {
            'standard_estimate': standard_estimate,
            'controlled_estimate': controlled_estimate,
            'standard_variance': standard_variance,
            'controlled_variance': controlled_variance,
            'variance_reduction_ratio': controlled_variance / standard_variance,
            'optimal_c': c_optimal
        }
    
    def antithetic_variates(self, target_func, inverse_cdf, n_samples):
        """대척변수법"""
        # n_samples는 짝수여야 함
        n_pairs = n_samples // 2
        
        # 균등분포 샘플
        u_samples = np.random.uniform(0, 1, n_pairs)
        
        # 원본과 대척 샘플
        x1 = inverse_cdf(u_samples)
        x2 = inverse_cdf(1 - u_samples)  # 대척 변수
        
        # 함수값 계산
        f1_values = target_func(x1)
        f2_values = target_func(x2)
        
        # 표준 몬테카를로 (독립 샘플)
        independent_samples = inverse_cdf(np.random.uniform(0, 1, n_samples))
        standard_values = target_func(independent_samples)
        standard_estimate = np.mean(standard_values)
        standard_variance = np.var(standard_values) / n_samples
        
        # 대척변수 추정
        antithetic_values = 0.5 * (f1_values + f2_values)
        antithetic_estimate = np.mean(antithetic_values)
        antithetic_variance = np.var(antithetic_values) / n_pairs
        
        return {
            'standard_estimate': standard_estimate,
            'antithetic_estimate': antithetic_estimate,
            'standard_variance': standard_variance,
            'antithetic_variance': antithetic_variance,
            'variance_reduction_ratio': antithetic_variance / standard_variance
        }
    
    def stratified_sampling(self, target_func, bounds, n_strata, n_samples_per_stratum):
        """계층화 샘플링"""
        a, b = bounds
        stratum_width = (b - a) / n_strata
        
        estimates = []
        variances = []
        
        for i in range(n_strata):
            # 각 계층의 경계
            stratum_a = a + i * stratum_width
            stratum_b = a + (i + 1) * stratum_width
            
            # 계층 내 균등 샘플링
            x_samples = np.random.uniform(stratum_a, stratum_b, n_samples_per_stratum)
            
            # 함수값 계산
            f_values = target_func(x_samples)
            
            # 계층별 추정
            stratum_estimate = stratum_width * np.mean(f_values)
            stratum_variance = stratum_width**2 * np.var(f_values) / n_samples_per_stratum
            
            estimates.append(stratum_estimate)
            variances.append(stratum_variance)
        
        # 전체 추정 (각 계층의 가중치는 1/n_strata)
        stratified_estimate = np.sum(estimates)
        stratified_variance = np.sum(variances)
        
        # 비교를 위한 표준 몬테카를로
        total_samples = n_strata * n_samples_per_stratum
        standard_samples = np.random.uniform(a, b, total_samples)
        standard_values = target_func(standard_samples)
        standard_estimate = (b - a) * np.mean(standard_values)
        standard_variance = (b - a)**2 * np.var(standard_values) / total_samples
        
        return {
            'stratified_estimate': stratified_estimate,
            'standard_estimate': standard_estimate,
            'stratified_variance': stratified_variance,
            'standard_variance': standard_variance,
            'stratum_estimates': estimates,
            'variance_reduction_ratio': stratified_variance / standard_variance
        }

class ImportanceSampling:
    """중요도 샘플링"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        np.random.seed(random_state)
    
    def basic_importance_sampling(self, target_func, target_pdf, proposal_sampler, proposal_pdf, n_samples):
        """기본 중요도 샘플링"""
        # 제안분포에서 샘플링
        x_samples = proposal_sampler(n_samples)
        
        # 중요도 가중치 계산
        weights = target_pdf(x_samples) / proposal_pdf(x_samples)
        
        # 함수값 계산
        f_values = target_func(x_samples)
        
        # 중요도 샘플링 추정
        weighted_values = f_values * weights
        is_estimate = np.mean(weighted_values)
        
        # 유효 샘플 크기
        weight_sum_sq = np.sum(weights)**2
        weight_sq_sum = np.sum(weights**2)
        effective_sample_size = weight_sum_sq / weight_sq_sum
        
        return {
            'estimate': is_estimate,
            'weights': weights,
            'effective_sample_size': effective_sample_size,
            'weight_variance': np.var(weights)
        }
    
    def adaptive_importance_sampling(self, target_func, initial_proposal, n_samples, n_iterations=5):
        """적응적 중요도 샘플링"""
        estimates = []
        
        # 현재 제안분포 파라미터
        current_mean = initial_proposal['mean']
        current_std = initial_proposal['std']
        
        for iteration in range(n_iterations):
            # 현재 제안분포에서 샘플링
            x_samples = np.random.normal(current_mean, current_std, n_samples)
            
            # 함수값 계산
            f_values = target_func(x_samples)
            
            # 간단한 추정
            current_estimate = np.mean(f_values)
            estimates.append(current_estimate)
            
            # 제안분포 파라미터 업데이트 (간단한 방법)
            if iteration < n_iterations - 1:
                # 가중치 기반으로 평균과 분산 업데이트
                weights = np.abs(f_values)  # 단순화된 가중치
                if np.sum(weights) > 0:
                    weights = weights / np.sum(weights)
                    current_mean = np.sum(weights * x_samples)
                    current_std = np.sqrt(np.sum(weights * (x_samples - current_mean)**2))
        
        return {
            'estimates': estimates,
            'final_estimate': estimates[-1],
            'final_mean': current_mean,
            'final_std': current_std
        }

def demonstrate_basic_integration():
    """기본적인 몬테카를로 적분 데모"""
    print("=== 기본 몬테카를로 적분 데모 ===")
    
    # 적분할 함수들
    def f1(x):
        return np.sin(x)
    
    def f2(x):
        return np.exp(-x**2/2) / np.sqrt(2*np.pi)  # 표준정규분포 PDF
    
    def f3_2d(x):
        return x[0]**2 + x[1]**2
    
    integrator = MonteCarloIntegrator()
    
    # 1차원 적분: ∫[0,π] sin(x) dx = 2
    print("\n1. 1차원 적분: ∫[0,π] sin(x) dx")
    n_samples = 100000
    mc_result = integrator.uniform_sampling_1d(f1, 0, np.pi, n_samples)
    analytical_result = 2.0
    error = abs(mc_result - analytical_result)
    
    print(f"몬테카를로 추정: {mc_result:.6f}")
    print(f"해석적 해: {analytical_result:.6f}")
    print(f"절대 오차: {error:.6f}")
    print(f"표준 오차: {integrator.history['uniform_1d']['std_error']:.6f}")
    
    # 2차원 적분: ∫∫[0,1]×[0,1] (x² + y²) dxdy = 2/3
    print("\n2. 2차원 적분: ∫∫[0,1]×[0,1] (x² + y²) dxdy")
    bounds_2d = [(0, 1), (0, 1)]
    mc_result_2d, std_error_2d = integrator.uniform_sampling_nd(f3_2d, bounds_2d, n_samples)
    analytical_result_2d = 2/3
    error_2d = abs(mc_result_2d - analytical_result_2d)
    
    print(f"몬테카를로 추정: {mc_result_2d:.6f}")
    print(f"해석적 해: {analytical_result_2d:.6f}")
    print(f"절대 오차: {error_2d:.6f}")
    print(f"표준 오차: {std_error_2d:.6f}")

def demonstrate_pi_estimation():
    """π 추정 (Hit-or-Miss 방법)"""
    print("\n=== π 추정 데모 (Hit-or-Miss 방법) ===")
    
    # 단위원 지시함수
    def unit_circle(point):
        return point[0]**2 + point[1]**2 <= 1
    
    integrator = MonteCarloIntegrator()
    
    sample_sizes = [1000, 10000, 100000, 1000000]
    pi_estimates = []
    
    for n in sample_sizes:
        area_estimate, ratio = integrator.hit_or_miss_method(
            unit_circle, [(-1, 1), (-1, 1)], n
        )
        pi_estimate = area_estimate  # 단위원의 면적 = π
        pi_estimates.append(pi_estimate)
        
        error = abs(pi_estimate - np.pi)
        print(f"샘플 수: {n:>7}, π 추정: {pi_estimate:.6f}, 오차: {error:.6f}")
    
    return sample_sizes, pi_estimates

def demonstrate_distribution_sampling():
    """다양한 분포 샘플링 데모"""
    print("\n=== 분포 샘플링 데모 ===")
    
    sampler = DistributionSampler()
    
    # 1. 지수분포 샘플링
    print("\n1. 지수분포 샘플링 (λ=2)")
    lam = 2.0
    n_samples = 10000
    
    # 몬테카를로 샘플
    mc_samples = sampler.exponential_sampling(lam, n_samples)
    
    # NumPy 기본 샘플 (비교용)
    numpy_samples = np.random.exponential(1/lam, n_samples)
    
    print(f"MC 샘플 평균: {np.mean(mc_samples):.4f} (이론값: {1/lam:.4f})")
    print(f"NumPy 샘플 평균: {np.mean(numpy_samples):.4f}")
    
    # 2. Box-Muller 변환
    print("\n2. Box-Muller 변환으로 정규분포 생성")
    box_muller_samples = sampler.box_muller_transform(n_samples)
    numpy_normal_samples = np.random.standard_normal(n_samples)
    
    print(f"Box-Muller 평균: {np.mean(box_muller_samples):.4f} (이론값: 0)")
    print(f"Box-Muller 분산: {np.var(box_muller_samples):.4f} (이론값: 1)")
    print(f"NumPy 평균: {np.mean(numpy_normal_samples):.4f}")
    print(f"NumPy 분산: {np.var(numpy_normal_samples):.4f}")
    
    # 3. 거부 샘플링 - 베타분포 B(2,3)
    print("\n3. 거부 샘플링 - 베타분포 B(2,3)")
    
    def beta_pdf(x):
        if 0 <= x <= 1:
            return 12 * x * (1-x)**2  # Beta(2,3) PDF
        return 0
    
    def uniform_sampler(n):
        return np.random.uniform(0, 1, n)
    
    def uniform_pdf(x):
        return 1.0 if 0 <= x <= 1 else 0
    
    M = 12 * (1/3) * (2/3)**2  # 최댓값
    rejection_samples, acceptance_rate = sampler.rejection_sampling(
        beta_pdf, uniform_sampler, uniform_pdf, M, 1000
    )
    
    # 이론적 평균과 분산
    theoretical_mean = 2 / (2 + 3)  # α/(α+β)
    theoretical_var = (2 * 3) / ((2 + 3)**2 * (2 + 3 + 1))  # αβ/((α+β)²(α+β+1))
    
    print(f"거부 샘플링 평균: {np.mean(rejection_samples):.4f} (이론값: {theoretical_mean:.4f})")
    print(f"거부 샘플링 분산: {np.var(rejection_samples):.4f} (이론값: {theoretical_var:.4f})")
    print(f"수용률: {acceptance_rate:.4f} (이론값: {1/M:.4f})")
    
    return {
        'exponential': mc_samples,
        'normal': box_muller_samples,
        'beta': rejection_samples
    }

def demonstrate_variance_reduction():
    """분산 감소 기법 데모"""
    print("\n=== 분산 감소 기법 데모 ===")
    
    vr = VarianceReduction()
    
    # 대상 함수와 제어 함수
    def target_func(x):
        return np.exp(x)
    
    def control_func(x):
        return x  # 간단한 선형 함수
    
    # ∫[0,1] x dx = 1/2 (알려진 값)
    control_mean = 0.5
    bounds = (0, 1)
    n_samples = 10000
    
    # 1. 대조변수법
    print("\n1. 대조변수법")
    cv_results = vr.control_variates(target_func, control_func, control_mean, bounds, n_samples)
    
    print(f"표준 추정: {cv_results['standard_estimate']:.6f}")
    print(f"제어 추정: {cv_results['controlled_estimate']:.6f}")
    print(f"분산 감소 비율: {cv_results['variance_reduction_ratio']:.4f}")
    print(f"최적 c: {cv_results['optimal_c']:.4f}")
    
    # 해석적 해
    analytical = np.e - 1
    print(f"해석적 해: {analytical:.6f}")
    print(f"표준 오차: {abs(cv_results['standard_estimate'] - analytical):.6f}")
    print(f"제어 오차: {abs(cv_results['controlled_estimate'] - analytical):.6f}")
    
    # 2. 대척변수법
    print("\n2. 대척변수법")
    
    def inverse_cdf(u):
        return u  # 균등분포의 역함수
    
    av_results = vr.antithetic_variates(target_func, inverse_cdf, n_samples)
    
    print(f"표준 추정: {av_results['standard_estimate']:.6f}")
    print(f"대척변수 추정: {av_results['antithetic_estimate']:.6f}")
    print(f"분산 감소 비율: {av_results['variance_reduction_ratio']:.4f}")
    
    # 3. 계층화 샘플링
    print("\n3. 계층화 샘플링")
    
    n_strata = 5
    n_samples_per_stratum = 200
    
    st_results = vr.stratified_sampling(target_func, bounds, n_strata, n_samples_per_stratum)
    
    print(f"표준 추정: {st_results['standard_estimate']:.6f}")
    print(f"계층화 추정: {st_results['stratified_estimate']:.6f}")
    print(f"분산 감소 비율: {st_results['variance_reduction_ratio']:.4f}")
    
    return cv_results, av_results, st_results

def demonstrate_importance_sampling():
    """중요도 샘플링 데모"""
    print("\n=== 중요도 샘플링 데모 ===")
    
    is_sampler = ImportanceSampling()
    
    # 목표: E[X²]을 X ~ N(3, 1)에 대해 계산
    # 해석적 해: μ² + σ² = 9 + 1 = 10
    
    def target_func(x):
        return x**2
    
    def target_pdf(x):
        return stats.norm.pdf(x, 3, 1)
    
    def proposal_sampler(n):
        return np.random.normal(0, 1, n)  # 표준정규분포를 제안분포로
    
    def proposal_pdf(x):
        return stats.norm.pdf(x, 0, 1)
    
    n_samples = 10000
    
    # 기본 중요도 샘플링
    print("\n1. 기본 중요도 샘플링")
    is_results = is_sampler.basic_importance_sampling(
        target_func, target_pdf, proposal_sampler, proposal_pdf, n_samples
    )
    
    print(f"중요도 샘플링 추정: {is_results['estimate']:.4f}")
    print(f"유효 샘플 크기: {is_results['effective_sample_size']:.0f}/{n_samples}")
    print(f"가중치 분산: {is_results['weight_variance']:.4f}")
    
    # 직접 샘플링과 비교
    direct_samples = np.random.normal(3, 1, n_samples)
    direct_estimate = np.mean(direct_samples**2)
    print(f"직접 샘플링 추정: {direct_estimate:.4f}")
    print(f"해석적 해: 10.0000")
    
    # 적응적 중요도 샘플링
    print("\n2. 적응적 중요도 샘플링")
    adaptive_results = is_sampler.adaptive_importance_sampling(
        target_func, {'mean': 0, 'std': 1}, n_samples//5, 5
    )
    
    print(f"초기 추정: {adaptive_results['estimates'][0]:.4f}")
    print(f"최종 추정: {adaptive_results['final_estimate']:.4f}")
    print(f"적응된 평균: {adaptive_results['final_mean']:.4f}")
    print(f"적응된 표준편차: {adaptive_results['final_std']:.4f}")
    
    return is_results, adaptive_results

def visualize_monte_carlo_convergence():
    """몬테카를로 수렴 시각화"""
    print("\n=== 몬테카를로 수렴 시각화 ===")
    
    # π 추정의 수렴 과정
    def estimate_pi_convergence(max_samples=100000):
        """π 추정의 수렴 과정 추적"""
        samples_inside = 0
        sample_counts = []
        pi_estimates = []
        
        for i in range(1, max_samples + 1):
            # 단위원 내부 점 생성
            x, y = np.random.uniform(-1, 1, 2)
            if x**2 + y**2 <= 1:
                samples_inside += 1
            
            # 주기적으로 추정값 저장
            if i % 1000 == 0:
                pi_estimate = 4 * samples_inside / i
                sample_counts.append(i)
                pi_estimates.append(pi_estimate)
        
        return sample_counts, pi_estimates
    
    # 수렴 데이터 생성
    counts, estimates = estimate_pi_convergence(100000)
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. π 추정의 수렴
    axes[0, 0].plot(counts, estimates, 'b-', alpha=0.7, linewidth=2)
    axes[0, 0].axhline(y=np.pi, color='r', linestyle='--', linewidth=2, label='참값 π')
    axes[0, 0].set_xlabel('샘플 수')
    axes[0, 0].set_ylabel('π 추정값')
    axes[0, 0].set_title('π 추정의 수렴 과정')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 오차의 변화
    errors = [abs(est - np.pi) for est in estimates]
    theoretical_error = [1.96 / np.sqrt(n) for n in counts]  # 95% 신뢰구간 근사
    
    axes[0, 1].loglog(counts, errors, 'b-', label='실제 오차', linewidth=2)
    axes[0, 1].loglog(counts, theoretical_error, 'r--', label='이론적 오차 O(1/√N)', linewidth=2)
    axes[0, 1].set_xlabel('샘플 수')
    axes[0, 1].set_ylabel('절대 오차')
    axes[0, 1].set_title('오차의 수렴률 (로그-로그 스케일)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 다양한 함수의 적분 수렴
    def f1(x): return np.sin(x)
    def f2(x): return x**2
    def f3(x): return np.exp(-x)
    
    functions = [f1, f2, f3]
    bounds = [(0, np.pi), (0, 1), (0, 2)]
    true_values = [2.0, 1/3, 1 - np.exp(-2)]
    labels = ['sin(x)', 'x²', 'e^(-x)']
    colors = ['blue', 'green', 'orange']
    
    sample_sizes = np.logspace(2, 5, 50).astype(int)
    
    for func, bound, true_val, label, color in zip(functions, bounds, true_values, labels, colors):
        estimates = []
        for n in sample_sizes:
            x_samples = np.random.uniform(bound[0], bound[1], n)
            y_values = func(x_samples)
            estimate = (bound[1] - bound[0]) * np.mean(y_values)
            estimates.append(estimate)
        
        axes[1, 0].semilogx(sample_sizes, estimates, color=color, label=f'{label} (참값: {true_val:.3f})', linewidth=2)
        axes[1, 0].axhline(y=true_val, color=color, linestyle='--', alpha=0.5)
    
    axes[1, 0].set_xlabel('샘플 수')
    axes[1, 0].set_ylabel('적분 추정값')
    axes[1, 0].set_title('다양한 함수의 적분 수렴')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 분산 감소 기법 비교
    def compare_variance_reduction():
        """분산 감소 기법들의 분산 비교"""
        def target(x):
            return np.exp(x)
        
        sample_sizes = [100, 500, 1000, 5000, 10000]
        methods = ['Standard', 'Control Variates', 'Antithetic', 'Stratified']
        variances = {method: [] for method in methods}
        
        vr = VarianceReduction()
        
        for n in sample_sizes:
            # 여러 번 실험하여 분산 추정
            estimates = {method: [] for method in methods}
            
            for _ in range(50):  # 50번 반복
                # 표준 몬테카를로
                x = np.random.uniform(0, 1, n)
                std_est = np.mean(target(x))
                estimates['Standard'].append(std_est)
                
                # 대조변수법 (간단화)
                control_mean = 0.5
                cv_result = vr.control_variates(target, lambda x: x, control_mean, (0, 1), n)
                estimates['Control Variates'].append(cv_result['controlled_estimate'])
                
                # 대척변수법
                av_result = vr.antithetic_variates(target, lambda u: u, n)
                estimates['Antithetic'].append(av_result['antithetic_estimate'])
                
                # 계층화 샘플링
                n_strata = min(10, n//10)
                if n_strata > 0:
                    st_result = vr.stratified_sampling(target, (0, 1), n_strata, n//n_strata)
                    estimates['Stratified'].append(st_result['stratified_estimate'])
                else:
                    estimates['Stratified'].append(std_est)
            
            # 각 방법의 분산 계산
            for method in methods:
                var = np.var(estimates[method])
                variances[method].append(var)
        
        return sample_sizes, variances
    
    sizes, vars_dict = compare_variance_reduction()
    
    for method, variances in vars_dict.items():
        axes[1, 1].loglog(sizes, variances, 'o-', label=method, linewidth=2, markersize=6)
    
    axes[1, 1].set_xlabel('샘플 수')
    axes[1, 1].set_ylabel('분산')
    axes[1, 1].set_title('분산 감소 기법들의 효과')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return counts, estimates

def demonstrate_monte_carlo_applications():
    """몬테카를로 방법의 실제 응용"""
    print("\n=== 몬테카를로 방법의 실제 응용 ===")
    
    # 1. 옵션 가격 결정 (Black-Scholes)
    print("\n1. 유럽형 콜옵션 가격 결정")
    
    def price_european_call(S0, K, r, T, sigma, n_simulations):
        """몬테카를로를 이용한 유럽형 콜옵션 가격 계산"""
        # 기하 브라운 운동 시뮬레이션
        Z = np.random.standard_normal(n_simulations)
        ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
        
        # 옵션 페이오프
        payoffs = np.maximum(ST - K, 0)
        
        # 현재가치로 할인
        option_price = np.exp(-r * T) * np.mean(payoffs)
        
        return option_price, payoffs
    
    # 옵션 파라미터
    S0 = 100    # 현재 주가
    K = 105     # 행사가격
    r = 0.05    # 무위험 이자율
    T = 0.25    # 만기 (3개월)
    sigma = 0.2 # 변동성
    n_simulations = 100000
    
    mc_price, payoffs = price_european_call(S0, K, r, T, sigma, n_simulations)
    
    # Black-Scholes 해석적 해
    from scipy.stats import norm
    
    d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    bs_price = S0*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
    
    print(f"몬테카를로 옵션 가격: ${mc_price:.4f}")
    print(f"Black-Scholes 가격: ${bs_price:.4f}")
    print(f"절대 오차: ${abs(mc_price - bs_price):.4f}")
    print(f"표준 오차: ${np.std(np.exp(-r*T) * payoffs) / np.sqrt(n_simulations):.4f}")
    
    # 2. 베이지안 추론 - 동전 던지기
    print("\n2. 베이지안 추론 - 동전의 공정성")
    
    def bayesian_coin_analysis(heads, tails, n_simulations):
        """베이지안 분석을 통한 동전 공정성 추정"""
        # 사전분포: Beta(1, 1) = Uniform(0, 1)
        # 사후분포: Beta(1 + heads, 1 + tails)
        
        # 몬테카를로 샘플링
        theta_samples = np.random.beta(1 + heads, 1 + tails, n_simulations)
        
        # 신뢰구간 계산
        ci_lower = np.percentile(theta_samples, 2.5)
        ci_upper = np.percentile(theta_samples, 97.5)
        
        # 가설 검정: H0: θ = 0.5
        prob_fair = np.mean((theta_samples >= 0.45) & (theta_samples <= 0.55))
        
        return theta_samples, ci_lower, ci_upper, prob_fair
    
    # 관측 데이터
    heads, tails = 60, 40
    theta_samples, ci_low, ci_high, p_fair = bayesian_coin_analysis(heads, tails, 100000)
    
    posterior_mean = np.mean(theta_samples)
    print(f"관측 데이터: 앞면 {heads}회, 뒷면 {tails}회")
    print(f"사후 평균: {posterior_mean:.4f}")
    print(f"95% 신뢰구간: [{ci_low:.4f}, {ci_high:.4f}]")
    print(f"공정한 동전일 확률 (0.45 ≤ θ ≤ 0.55): {p_fair:.4f}")
    
    # 3. 포트폴리오 VaR (Value at Risk) 계산
    print("\n3. 포트폴리오 VaR 계산")
    
    def calculate_portfolio_var(returns, weights, confidence_level=0.05, n_simulations=100000):
        """몬테카를로를 이용한 포트폴리오 VaR 계산"""
        n_assets = len(weights)
        
        # 수익률의 공분산 행렬 추정
        cov_matrix = np.cov(returns.T)
        mean_returns = np.mean(returns, axis=0)
        
        # 다변량 정규분포에서 미래 수익률 시뮬레이션
        future_returns = np.random.multivariate_normal(mean_returns, cov_matrix, n_simulations)
        
        # 포트폴리오 수익률 계산
        portfolio_returns = np.sum(future_returns * weights, axis=1)
        
        # VaR 계산 (손실 관점에서)
        var = -np.percentile(portfolio_returns, confidence_level * 100)
        
        return var, portfolio_returns
    
    # 가상의 3자산 포트폴리오
    np.random.seed(42)
    n_days = 252
    returns_data = np.random.multivariate_normal(
        [0.001, 0.0005, 0.0015],  # 일일 평균 수익률
        [[0.0004, 0.0001, 0.0002],  # 공분산 행렬
         [0.0001, 0.0009, 0.0001],
         [0.0002, 0.0001, 0.0016]],
        n_days
    )
    
    portfolio_weights = np.array([0.4, 0.35, 0.25])
    var_5, port_returns = calculate_portfolio_var(returns_data, portfolio_weights)
    
    print(f"포트폴리오 가중치: {portfolio_weights}")
    print(f"5% VaR (일일): {var_5:.4f} ({var_5*100:.2f}%)")
    print(f"예상 단기 손실 (ES): {-np.mean(port_returns[port_returns <= -var_5]):.4f}")
    
    return {
        'option_price': mc_price,
        'bayesian_samples': theta_samples,
        'portfolio_var': var_5,
        'portfolio_returns': port_returns
    }

def main():
    """메인 실행 함수"""
    print("Day 36: 몬테카를로 방법 종합 실습")
    print("=" * 60)
    
    # 기본 기능 데모
    demonstrate_basic_integration()
    demonstrate_pi_estimation()
    
    # 분포 샘플링
    sampling_results = demonstrate_distribution_sampling()
    
    # 분산 감소 기법
    variance_reduction_results = demonstrate_variance_reduction()
    
    # 중요도 샘플링
    importance_sampling_results = demonstrate_importance_sampling()
    
    # 수렴 시각화
    convergence_data = visualize_monte_carlo_convergence()
    
    # 실제 응용 사례
    application_results = demonstrate_monte_carlo_applications()
    
    print("\n" + "=" * 60)
    print("Day 36 몬테카를로 방법 실습 완료!")
    print("다양한 몬테카를로 기법들을 성공적으로 구현하고 분석했습니다.")
    
    # 결과 요약
    print("\n📊 주요 결과 요약:")
    print(f"- π 추정 정확도: 다양한 샘플 크기에서 안정적 수렴")
    print(f"- 분산 감소: 대조변수법으로 최대 {1/variance_reduction_results[0]['variance_reduction_ratio']:.1f}배 효율성 향상")
    print(f"- 옵션 가격: MC ${application_results['option_price']:.4f} (높은 정확도)")
    print(f"- 포트폴리오 VaR: {application_results['portfolio_var']*100:.2f}% (일일 5% 위험)")
    
    return {
        'sampling': sampling_results,
        'variance_reduction': variance_reduction_results,
        'importance_sampling': importance_sampling_results,
        'applications': application_results,
        'convergence': convergence_data
    }

if __name__ == "__main__":
    results = main()