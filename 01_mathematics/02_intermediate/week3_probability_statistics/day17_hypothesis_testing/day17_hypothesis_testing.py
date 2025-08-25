"""
Day 17: 가설 검정과 p-값 실습
=============================

이 모듈은 가설 검정의 핵심 개념들을 구현하고 시각화합니다.
p-값의 올바른 해석, 다중 비교 문제, 검정력 분석 등을 실습을 통해 학습합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
import seaborn as sns
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import ttest_power
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

class HypothesisTestingBasics:
    """가설 검정 기초 개념을 구현하는 클래스"""
    
    def __init__(self):
        """초기화"""
        self.rng = np.random.RandomState(42)
        
    def demonstrate_type_i_ii_errors(self):
        """제1종, 제2종 오류 시연"""
        print("=== 제1종, 제2종 오류 시연 ===")
        
        # 설정
        mu0 = 50  # 귀무가설: μ = 50
        mu1 = 52  # 실제 모평균 (대립가설이 참)
        sigma = 5  # 모표준편차
        n = 25    # 표본크기
        alpha = 0.05  # 유의수준
        
        # 표본평균의 분포
        se = sigma / np.sqrt(n)  # 표준오차
        
        # 임계값 계산 (양쪽 검정)
        critical_value = stats.norm.ppf(1 - alpha/2) * se + mu0
        
        print(f"귀무가설: μ = {mu0}")
        print(f"실제 모평균: μ = {mu1}")
        print(f"표준오차: {se:.3f}")
        print(f"임계값: {critical_value:.3f}")
        
        # 시뮬레이션
        n_simulations = 10000
        
        # 귀무가설이 참인 경우 (μ = μ0)
        null_samples = self.rng.normal(mu0, se, n_simulations)
        type_i_errors = np.sum(np.abs(null_samples - mu0) > critical_value - mu0)
        type_i_rate = type_i_errors / n_simulations
        
        # 대립가설이 참인 경우 (μ = μ1)  
        alt_samples = self.rng.normal(mu1, se, n_simulations)
        correct_rejections = np.sum(np.abs(alt_samples - mu0) > critical_value - mu0)
        power = correct_rejections / n_simulations
        type_ii_errors = n_simulations - correct_rejections
        type_ii_rate = type_ii_errors / n_simulations
        
        print(f"\n시뮬레이션 결과 (n={n_simulations}):")
        print(f"제1종 오류율: {type_i_rate:.4f} (이론값: {alpha})")
        print(f"제2종 오류율: {type_ii_rate:.4f}")
        print(f"검정력: {power:.4f}")
        
        # 시각화
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 귀무분포와 대립분포
        x = np.linspace(45, 57, 1000)
        null_dist = stats.norm.pdf(x, mu0, se)
        alt_dist = stats.norm.pdf(x, mu1, se)
        
        ax1.plot(x, null_dist, 'b-', linewidth=2, label=f'H₀: μ={mu0}')
        ax1.plot(x, alt_dist, 'r-', linewidth=2, label=f'H₁: μ={mu1}')
        
        # 기각역 표시
        rejection_region_left = x[x <= mu0 - (critical_value - mu0)]
        rejection_region_right = x[x >= critical_value]
        
        ax1.fill_between(rejection_region_left, 0, stats.norm.pdf(rejection_region_left, mu0, se), 
                        alpha=0.3, color='red', label='Rejection Region')
        ax1.fill_between(rejection_region_right, 0, stats.norm.pdf(rejection_region_right, mu0, se), 
                        alpha=0.3, color='red')
        
        ax1.axvline(critical_value, color='black', linestyle='--', alpha=0.7, label='Critical Value')
        ax1.axvline(mu0 - (critical_value - mu0), color='black', linestyle='--', alpha=0.7)
        
        ax1.set_xlabel('Sample Mean')
        ax1.set_ylabel('Density')
        ax1.set_title('Null and Alternative Distributions')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. 제1종 오류 시각화
        ax2.hist(null_samples, bins=50, density=True, alpha=0.7, color='blue', 
                label='Samples under H₀')
        ax2.axvline(critical_value, color='red', linestyle='--', linewidth=2, 
                   label=f'Critical Value')
        ax2.axvline(mu0 - (critical_value - mu0), color='red', linestyle='--', linewidth=2)
        
        # 제1종 오류 영역 표시
        type_i_samples = null_samples[np.abs(null_samples - mu0) > critical_value - mu0]
        ax2.hist(type_i_samples, bins=20, density=True, alpha=0.8, color='red', 
                label=f'Type I Errors ({type_i_rate:.3f})')
        
        ax2.set_xlabel('Sample Mean')
        ax2.set_ylabel('Density')
        ax2.set_title('Type I Error Simulation')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 제2종 오류 시각화
        ax3.hist(alt_samples, bins=50, density=True, alpha=0.7, color='green', 
                label='Samples under H₁')
        ax3.axvline(critical_value, color='red', linestyle='--', linewidth=2, 
                   label='Critical Value')
        ax3.axvline(mu0 - (critical_value - mu0), color='red', linestyle='--', linewidth=2)
        
        # 제2종 오류 영역 표시
        type_ii_samples = alt_samples[np.abs(alt_samples - mu0) <= critical_value - mu0]
        ax3.hist(type_ii_samples, bins=20, density=True, alpha=0.8, color='orange', 
                label=f'Type II Errors ({type_ii_rate:.3f})')
        
        ax3.set_xlabel('Sample Mean')
        ax3.set_ylabel('Density')
        ax3.set_title('Type II Error Simulation')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. 오류 행렬
        # 혼동 행렬 형태로 표시
        true_null = n_simulations
        true_alt = n_simulations
        
        correct_accept_null = true_null - type_i_errors
        false_reject_null = type_i_errors
        false_accept_null = type_ii_errors  
        correct_reject_null = correct_rejections
        
        confusion_matrix = np.array([[correct_accept_null, false_reject_null],
                                   [false_accept_null, correct_reject_null]])
        
        sns.heatmap(confusion_matrix, annot=True, fmt='d', cmap='Blues', ax=ax4,
                   xticklabels=['Accept H₀', 'Reject H₀'],
                   yticklabels=['H₀ True', 'H₁ True'])
        ax4.set_title('Error Matrix')
        ax4.set_xlabel('Decision')
        ax4.set_ylabel('Reality')
        
        plt.tight_layout()
        plt.show()
        
    def power_analysis_demo(self):
        """검정력 분석 시연"""
        print("\n=== 검정력 분석 시연 ===")
        
        # 기본 설정
        mu0 = 100
        sigma = 15
        alpha = 0.05
        
        # 다양한 요인들의 영향 분석
        
        # 1. 효과크기의 영향
        effect_sizes = np.linspace(0, 1.5, 50)
        n_fixed = 30
        
        powers_effect = []
        for d in effect_sizes:
            mu1 = mu0 + d * sigma
            power = ttest_power(d, n_fixed, alpha, alternative='two-sided')
            powers_effect.append(power)
        
        # 2. 표본크기의 영향
        sample_sizes = np.arange(5, 101, 2)
        d_fixed = 0.5
        
        powers_sample = []
        for n in sample_sizes:
            power = ttest_power(d_fixed, n, alpha, alternative='two-sided')
            powers_sample.append(power)
        
        # 3. 유의수준의 영향
        alphas = np.linspace(0.01, 0.10, 50)
        
        powers_alpha = []
        for a in alphas:
            power = ttest_power(d_fixed, n_fixed, a, alternative='two-sided')
            powers_alpha.append(power)
        
        print(f"기본 설정: μ₀={mu0}, σ={sigma}, α={alpha}")
        print(f"효과크기 d=0.5, n=30일 때 검정력: {ttest_power(0.5, 30, 0.05):.3f}")
        
        # 필요한 표본크기 계산
        desired_power = 0.8
        required_n = stats.power.tt_solve_power(effect_size=0.5, power=desired_power, 
                                               alpha=alpha, alternative='two-sided')
        print(f"검정력 0.8을 위한 필요 표본크기 (d=0.5): {required_n:.1f}")
        
        # 시각화
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))
        
        # 효과크기 vs 검정력
        ax1.plot(effect_sizes, powers_effect, 'b-', linewidth=2)
        ax1.axhline(0.8, color='red', linestyle='--', alpha=0.7, label='Power = 0.8')
        ax1.axhline(0.5, color='orange', linestyle='--', alpha=0.7, label='Power = 0.5')
        ax1.set_xlabel('Effect Size (Cohen\'s d)')
        ax1.set_ylabel('Statistical Power')
        ax1.set_title(f'Power vs Effect Size (n={n_fixed}, α={alpha})')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # 표본크기 vs 검정력
        ax2.plot(sample_sizes, powers_sample, 'g-', linewidth=2)
        ax2.axhline(0.8, color='red', linestyle='--', alpha=0.7, label='Power = 0.8')
        ax2.axvline(required_n, color='red', linestyle=':', alpha=0.7, 
                   label=f'Required n ≈ {required_n:.0f}')
        ax2.set_xlabel('Sample Size')
        ax2.set_ylabel('Statistical Power')
        ax2.set_title(f'Power vs Sample Size (d={d_fixed}, α={alpha})')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        # 유의수준 vs 검정력
        ax3.plot(alphas, powers_alpha, 'purple', linewidth=2)
        ax3.axvline(0.05, color='red', linestyle='--', alpha=0.7, label='α = 0.05')
        ax3.set_xlabel('Significance Level (α)')
        ax3.set_ylabel('Statistical Power')
        ax3.set_title(f'Power vs Significance Level (d={d_fixed}, n={n_fixed})')
        ax3.grid(True, alpha=0.3)
        ax3.legend()
        
        plt.tight_layout()
        plt.show()

class PValueAnalysis:
    """p-값 분석과 해석을 위한 클래스"""
    
    def __init__(self):
        """초기화"""
        self.rng = np.random.RandomState(42)
        
    def p_value_distribution_demo(self):
        """p-값 분포 시연"""
        print("\n=== p-값 분포 시연 ===")
        
        n_simulations = 5000
        n_sample = 30
        mu0 = 0
        sigma = 1
        
        # Case 1: 귀무가설이 참인 경우
        p_values_null = []
        for _ in range(n_simulations):
            sample = self.rng.normal(mu0, sigma, n_sample)
            t_stat = np.mean(sample) / (np.std(sample, ddof=1) / np.sqrt(n_sample))
            p_val = 2 * (1 - stats.t.cdf(abs(t_stat), n_sample - 1))
            p_values_null.append(p_val)
        
        p_values_null = np.array(p_values_null)
        
        # Case 2: 대립가설이 참인 경우 (다양한 효과크기)
        effect_sizes = [0.0, 0.3, 0.6, 0.9]
        p_values_alt = {}
        
        for d in effect_sizes:
            mu1 = mu0 + d * sigma
            p_vals = []
            for _ in range(n_simulations):
                sample = self.rng.normal(mu1, sigma, n_sample)
                t_stat = (np.mean(sample) - mu0) / (np.std(sample, ddof=1) / np.sqrt(n_sample))
                p_val = 2 * (1 - stats.t.cdf(abs(t_stat), n_sample - 1))
                p_vals.append(p_val)
            p_values_alt[d] = np.array(p_vals)
        
        # 귀무가설 하에서 p-값의 균등성 검정
        ks_stat, ks_p = stats.kstest(p_values_null, 'uniform')
        print(f"귀무가설 하에서 p-값의 균등성 검정:")
        print(f"Kolmogorov-Smirnov 검정: D={ks_stat:.4f}, p={ks_p:.4f}")
        
        # Type I error rate 확인
        alpha_levels = [0.01, 0.05, 0.10]
        print(f"\n제1종 오류율 확인:")
        for alpha in alpha_levels:
            error_rate = np.mean(p_values_null < alpha)
            print(f"α={alpha}: 관측된 오류율={error_rate:.4f}")
        
        # 시각화
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 귀무가설 하에서 p-값 분포
        ax1.hist(p_values_null, bins=50, density=True, alpha=0.7, color='blue',
                edgecolor='black', label='Observed p-values')
        ax1.axhline(1, color='red', linestyle='--', linewidth=2, label='Uniform(0,1)')
        ax1.set_xlabel('p-value')
        ax1.set_ylabel('Density')
        ax1.set_title('p-value Distribution under H₀')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Q-Q plot (균등분포와의 비교)
        uniform_quantiles = np.linspace(0, 1, len(p_values_null))
        sorted_p_values = np.sort(p_values_null)
        
        ax2.scatter(uniform_quantiles, sorted_p_values, alpha=0.6, s=2)
        ax2.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect Uniform')
        ax2.set_xlabel('Theoretical Quantiles (Uniform)')
        ax2.set_ylabel('Sample Quantiles (p-values)')
        ax2.set_title('Q-Q Plot vs Uniform Distribution')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 다양한 효과크기에서의 p-값 분포
        colors = ['blue', 'green', 'orange', 'red']
        for i, (d, p_vals) in enumerate(p_values_alt.items()):
            ax3.hist(p_vals, bins=50, density=True, alpha=0.6, color=colors[i],
                    label=f'd={d}', edgecolor='black')
        
        ax3.set_xlabel('p-value')
        ax3.set_ylabel('Density')
        ax3.set_title('p-value Distributions for Different Effect Sizes')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. 검정력 vs 효과크기 (p < 0.05 기준)
        effect_sizes_range = np.linspace(0, 1.2, 25)
        power_empirical = []
        
        for d in effect_sizes_range:
            mu1 = mu0 + d * sigma
            p_vals_temp = []
            for _ in range(1000):  # 빠른 계산을 위해 적은 시뮬레이션
                sample = self.rng.normal(mu1, sigma, n_sample)
                t_stat = (np.mean(sample) - mu0) / (np.std(sample, ddof=1) / np.sqrt(n_sample))
                p_val = 2 * (1 - stats.t.cdf(abs(t_stat), n_sample - 1))
                p_vals_temp.append(p_val)
            
            power = np.mean(np.array(p_vals_temp) < 0.05)
            power_empirical.append(power)
        
        # 이론적 검정력과 비교
        power_theoretical = [ttest_power(d, n_sample, 0.05, alternative='two-sided') 
                           for d in effect_sizes_range]
        
        ax4.plot(effect_sizes_range, power_empirical, 'bo-', linewidth=2, markersize=4,
                label='Empirical Power')
        ax4.plot(effect_sizes_range, power_theoretical, 'r-', linewidth=2,
                label='Theoretical Power')
        ax4.set_xlabel('Effect Size (Cohen\'s d)')
        ax4.set_ylabel('Statistical Power')
        ax4.set_title('Power Curve Comparison')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
    def p_value_interpretation_demo(self):
        """p-값 해석 시연"""
        print("\n=== p-값 해석 시연 ===")
        
        # 시나리오: 새로운 치료법의 효과
        # 기존 치료법: 평균 회복 시간 14일
        # 새로운 치료법: 평균 회복 시간 12일
        
        mu_control = 14
        mu_treatment = 12
        sigma = 4
        n = 30
        
        # 데이터 생성
        control_group = self.rng.normal(mu_control, sigma, n)
        treatment_group = self.rng.normal(mu_treatment, sigma, n)
        
        # t-검정 수행
        t_stat, p_value = stats.ttest_ind(treatment_group, control_group)
        
        # 효과크기 계산
        pooled_std = np.sqrt((np.var(treatment_group, ddof=1) + np.var(control_group, ddof=1)) / 2)
        cohens_d = (np.mean(treatment_group) - np.mean(control_group)) / pooled_std
        
        # 신뢰구간 계산
        se_diff = np.sqrt(np.var(treatment_group, ddof=1)/n + np.var(control_group, ddof=1)/n)
        diff_means = np.mean(treatment_group) - np.mean(control_group)
        ci_lower = diff_means - 1.96 * se_diff
        ci_upper = diff_means + 1.96 * se_diff
        
        print(f"연구 결과:")
        print(f"통제군 평균: {np.mean(control_group):.2f} ± {np.std(control_group, ddof=1):.2f}")
        print(f"치료군 평균: {np.mean(treatment_group):.2f} ± {np.std(treatment_group, ddof=1):.2f}")
        print(f"평균 차이: {diff_means:.2f} 95% CI [{ci_lower:.2f}, {ci_upper:.2f}]")
        print(f"t-검정: t={t_stat:.3f}, p={p_value:.4f}")
        print(f"효과크기 (Cohen's d): {cohens_d:.3f}")
        
        # p-값 해석
        print(f"\np-값 해석:")
        print(f"✅ 올바른 해석:")
        print(f"   - 귀무가설(두 그룹 평균이 같음)이 참일 때,")
        print(f"     현재 관측된 것만큼 극단적인 결과가 나올 확률은 {p_value:.4f}")
        print(f"   - 데이터가 '차이가 없다'는 가설과 양립하기 어려운 정도: {p_value:.4f}")
        
        print(f"\n❌ 잘못된 해석들:")
        print(f"   - '두 그룹 평균이 같을 확률이 {p_value:.4f}' (이것은 P(H₀|data))")
        print(f"   - '치료 효과가 우연일 확률이 {p_value:.4f}'")
        print(f"   - '결과가 재현될 확률이 {1-p_value:.4f}'")
        
        # 베이지안 해석과의 비교 (간단한 예시)
        # 사전분포: 효과 크기에 대한 약정보적 사전분포 N(0, 1)
        # 간단한 근사적 베이지안 계산
        prior_mean, prior_sd = 0, 1
        likelihood_sd = se_diff
        
        # 사후분포 계산 (정규-정규 켤합성)
        posterior_precision = 1/prior_sd**2 + 1/likelihood_sd**2
        posterior_sd = 1/np.sqrt(posterior_precision)
        posterior_mean = posterior_sd**2 * (prior_mean/prior_sd**2 + diff_means/likelihood_sd**2)
        
        # P(차이 < 0 | 데이터) 계산
        prob_no_effect = stats.norm.cdf(0, posterior_mean, posterior_sd)
        
        print(f"\n베이지안 해석 (근사):")
        print(f"   - '치료 효과가 없거나 해로울 확률': {prob_no_effect:.4f}")
        print(f"   - '치료 효과가 있을 확률': {1-prob_no_effect:.4f}")
        
        # 시각화
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 두 그룹 분포 비교
        ax1.hist(control_group, bins=15, alpha=0.7, label='Control', color='red', density=True)
        ax1.hist(treatment_group, bins=15, alpha=0.7, label='Treatment', color='blue', density=True)
        ax1.axvline(np.mean(control_group), color='red', linestyle='--', 
                   label=f'Control Mean: {np.mean(control_group):.2f}')
        ax1.axvline(np.mean(treatment_group), color='blue', linestyle='--',
                   label=f'Treatment Mean: {np.mean(treatment_group):.2f}')
        ax1.set_xlabel('Recovery Time (days)')
        ax1.set_ylabel('Density')
        ax1.set_title('Distribution Comparison')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. t-검정 분포와 관측값
        df = 2*n - 2
        x_t = np.linspace(-4, 4, 1000)
        t_pdf = stats.t.pdf(x_t, df)
        
        ax2.plot(x_t, t_pdf, 'b-', linewidth=2, label='t-distribution')
        ax2.axvline(t_stat, color='red', linewidth=2, label=f't-stat = {t_stat:.3f}')
        ax2.axvline(-abs(t_stat), color='red', linewidth=2)
        
        # p-값 영역 표시
        t_extreme = x_t[np.abs(x_t) >= abs(t_stat)]
        t_pdf_extreme = stats.t.pdf(t_extreme, df)
        ax2.fill_between(t_extreme, t_pdf_extreme, alpha=0.3, color='red',
                        label=f'p-value = {p_value:.4f}')
        
        ax2.set_xlabel('t-statistic')
        ax2.set_ylabel('Probability Density')
        ax2.set_title('t-test and p-value')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 효과크기 해석
        effect_categories = ['Negligible\n(0.0-0.2)', 'Small\n(0.2-0.5)', 'Medium\n(0.5-0.8)', 'Large\n(0.8+)']
        effect_boundaries = [0, 0.2, 0.5, 0.8, 2.0]
        
        ax3.bar(range(len(effect_categories)), [0.2, 0.3, 0.3, 1.2], alpha=0.3,
               color=['gray', 'yellow', 'orange', 'red'])
        ax3.axhline(abs(cohens_d), color='blue', linewidth=3, 
                   label=f'Observed d = {cohens_d:.3f}')
        ax3.set_xticks(range(len(effect_categories)))
        ax3.set_xticklabels(effect_categories)
        ax3.set_ylabel('Effect Size (|Cohen\'s d|)')
        ax3.set_title('Effect Size Interpretation')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. 베이지안 vs 빈도주의 비교
        x_diff = np.linspace(-6, 2, 1000)
        
        # 빈도주의: 샘플링 분포 (귀무가설 하에서)
        sampling_dist = stats.norm.pdf(x_diff, 0, se_diff)
        
        # 베이지안: 사후분포
        posterior_dist = stats.norm.pdf(x_diff, posterior_mean, posterior_sd)
        
        ax4.plot(x_diff, sampling_dist, 'r--', linewidth=2, 
                label='Frequentist: Sampling Dist. under H₀')
        ax4.plot(x_diff, posterior_dist, 'b-', linewidth=2,
                label='Bayesian: Posterior Distribution')
        
        ax4.axvline(diff_means, color='green', linewidth=2, label='Observed Difference')
        ax4.axvline(0, color='black', linestyle=':', alpha=0.7, label='No Effect')
        
        ax4.set_xlabel('Treatment Effect (days)')
        ax4.set_ylabel('Density')
        ax4.set_title('Frequentist vs Bayesian Perspective')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

class MultipleComparisons:
    """다중 비교 문제를 다루는 클래스"""
    
    def __init__(self):
        """초기화"""
        self.rng = np.random.RandomState(42)
        
    def multiple_testing_demo(self):
        """다중 검정 문제 시연"""
        print("\n=== 다중 검정 문제 시연 ===")
        
        # 시나리오: 20개의 독립적인 가설 검정
        # 모든 귀무가설이 참인 상황
        n_tests = 20
        n_sample = 30
        alpha = 0.05
        
        print(f"시나리오: {n_tests}개의 독립적인 t-검정")
        print(f"모든 귀무가설이 참 (실제 차이 없음)")
        print(f"각 검정의 유의수준: α = {alpha}")
        
        # 이론적 FWER
        fwer_theory = 1 - (1 - alpha)**n_tests
        print(f"이론적 FWER: {fwer_theory:.4f}")
        
        # 시뮬레이션
        n_simulations = 1000
        fwer_counts = 0
        p_values_all = []
        
        for sim in range(n_simulations):
            p_values_sim = []
            
            # 20개의 t-검정 수행
            for test in range(n_tests):
                # 두 그룹 모두 같은 분포에서 생성 (H0 참)
                group1 = self.rng.normal(0, 1, n_sample)
                group2 = self.rng.normal(0, 1, n_sample)
                
                t_stat, p_val = stats.ttest_ind(group1, group2)
                p_values_sim.append(p_val)
            
            p_values_all.append(p_values_sim)
            
            # 적어도 하나의 유의한 결과가 있는지 확인
            if np.any(np.array(p_values_sim) < alpha):
                fwer_counts += 1
        
        fwer_empirical = fwer_counts / n_simulations
        print(f"시뮬레이션 FWER: {fwer_empirical:.4f}")
        
        # 평균 유의한 검정 개수
        avg_significant = np.mean([np.sum(np.array(p_vals) < alpha) for p_vals in p_values_all])
        print(f"평균 유의한 검정 개수: {avg_significant:.2f} (기대값: {n_tests * alpha})")
        
        # 다중 비교 보정 방법들 적용
        p_values_example = p_values_all[0]  # 첫 번째 시뮬레이션 사용
        
        methods = {
            'None': (p_values_example, alpha),
            'Bonferroni': multipletests(p_values_example, method='bonferroni', alpha=alpha)[1:3],
            'Holm': multipletests(p_values_example, method='holm', alpha=alpha)[1:3],
            'BH (FDR)': multipletests(p_values_example, method='fdr_bh', alpha=alpha)[1:3],
            'BY': multipletests(p_values_example, method='fdr_by', alpha=alpha)[1:3]
        }
        
        print(f"\n보정 방법별 결과 (첫 번째 시뮬레이션):")
        print(f"원래 p-값들: {[f'{p:.4f}' for p in p_values_example[:5]]}...")  # 처음 5개만 표시
        
        for method_name, (corrected_p, threshold) in methods.items():
            if method_name == 'None':
                n_significant = np.sum(np.array(corrected_p) < threshold)
            else:
                n_significant = np.sum(np.array(corrected_p) < alpha)
            print(f"{method_name:12}: {n_significant:2d}개 유의함")
        
        # 시각화
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. FWER 시뮬레이션 결과
        test_counts = np.arange(1, 21)
        fwer_theoretical = [1 - (1 - alpha)**m for m in test_counts]
        
        # 각 m에 대한 시뮬레이션 (간략화)
        fwer_empirical_by_m = []
        for m in test_counts:
            fwer_count = 0
            for _ in range(200):  # 빠른 시뮬레이션
                p_vals = []
                for _ in range(m):
                    group1 = self.rng.normal(0, 1, n_sample)
                    group2 = self.rng.normal(0, 1, n_sample)
                    _, p_val = stats.ttest_ind(group1, group2)
                    p_vals.append(p_val)
                
                if np.any(np.array(p_vals) < alpha):
                    fwer_count += 1
            
            fwer_empirical_by_m.append(fwer_count / 200)
        
        ax1.plot(test_counts, fwer_theoretical, 'b-', linewidth=2, label='Theoretical')
        ax1.plot(test_counts, fwer_empirical_by_m, 'ro-', markersize=4, label='Simulation')
        ax1.axhline(alpha, color='red', linestyle='--', alpha=0.7, label=f'α = {alpha}')
        ax1.set_xlabel('Number of Tests')
        ax1.set_ylabel('Family-wise Error Rate')
        ax1.set_title('FWER vs Number of Tests')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. p-값 분포 (첫 번째 시뮬레이션)
        ax2.hist(p_values_example, bins=20, density=True, alpha=0.7, color='blue',
                edgecolor='black', label='Observed p-values')
        ax2.axhline(1, color='red', linestyle='--', linewidth=2, label='Uniform(0,1)')
        ax2.axvline(alpha, color='orange', linestyle='--', alpha=0.7, label=f'α = {alpha}')
        ax2.set_xlabel('p-value')
        ax2.set_ylabel('Density')
        ax2.set_title('p-value Distribution (Single Experiment)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 보정 방법 비교
        method_names = list(methods.keys())
        n_significant_by_method = []
        
        for method_name, (corrected_p, threshold) in methods.items():
            if method_name == 'None':
                n_sig = np.sum(np.array(corrected_p) < threshold)
            else:
                n_sig = np.sum(np.array(corrected_p) < alpha)
            n_significant_by_method.append(n_sig)
        
        colors = ['red', 'orange', 'green', 'blue', 'purple']
        bars = ax3.bar(method_names, n_significant_by_method, color=colors, alpha=0.7)
        
        # 값 표시
        for bar, count in zip(bars, n_significant_by_method):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{count}', ha='center', va='bottom')
        
        ax3.set_ylabel('Number of Significant Tests')
        ax3.set_title('Correction Methods Comparison')
        ax3.grid(True, alpha=0.3)
        plt.setp(ax3.get_xticklabels(), rotation=45, ha='right')
        
        # 4. 보정된 p-값 비교
        x_pos = np.arange(len(p_values_example))
        
        ax4.scatter(x_pos, p_values_example, color='blue', alpha=0.7, s=30, label='Original')
        
        # 본페로니 보정
        bonf_corrected = methods['Bonferroni'][0]
        ax4.scatter(x_pos, bonf_corrected, color='red', alpha=0.7, s=20, label='Bonferroni')
        
        # BH 보정
        bh_corrected = methods['BH (FDR)'][0]
        ax4.scatter(x_pos, bh_corrected, color='green', alpha=0.7, s=15, label='BH (FDR)')
        
        ax4.axhline(alpha, color='orange', linestyle='--', alpha=0.7, label=f'α = {alpha}')
        ax4.set_xlabel('Test Index')
        ax4.set_ylabel('p-value')
        ax4.set_title('Original vs Corrected p-values')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
    def fdr_control_demo(self):
        """FDR 제어 시연"""
        print("\n=== FDR 제어 시연 ===")
        
        # 시나리오: 일부 가설은 참, 일부는 거짓
        n_tests = 100
        n_true_null = 80  # 80개는 귀무가설이 참
        n_false_null = 20  # 20개는 대립가설이 참
        
        effect_size = 0.8  # 실제 효과가 있는 경우의 효과 크기
        n_sample = 25
        alpha = 0.05
        
        print(f"시나리오: 총 {n_tests}개 가설")
        print(f"- 귀무가설이 참: {n_true_null}개")
        print(f"- 대립가설이 참: {n_false_null}개 (효과크기 = {effect_size})")
        
        # 데이터 생성 및 검정
        p_values = []
        true_nulls = []  # 실제로 귀무가설이 참인지 표시
        
        # 귀무가설이 참인 경우들
        for i in range(n_true_null):
            group1 = self.rng.normal(0, 1, n_sample)
            group2 = self.rng.normal(0, 1, n_sample)
            _, p_val = stats.ttest_ind(group1, group2)
            p_values.append(p_val)
            true_nulls.append(True)
        
        # 대립가설이 참인 경우들
        for i in range(n_false_null):
            group1 = self.rng.normal(0, 1, n_sample)
            group2 = self.rng.normal(effect_size, 1, n_sample)
            _, p_val = stats.ttest_ind(group1, group2)
            p_values.append(p_val)
            true_nulls.append(False)
        
        # 인덱스 섞기
        indices = list(range(n_tests))
        self.rng.shuffle(indices)
        p_values = [p_values[i] for i in indices]
        true_nulls = [true_nulls[i] for i in indices]
        
        # 다양한 방법으로 보정
        methods = {
            'No correction': (p_values, [alpha] * n_tests),
            'Bonferroni': multipletests(p_values, method='bonferroni', alpha=alpha),
            'BH (FDR)': multipletests(p_values, method='fdr_bh', alpha=alpha),
        }
        
        results = {}
        for method_name, result in methods.items():
            if method_name == 'No correction':
                rejected = np.array(result[0]) < alpha
                corrected_p = result[0]
            else:
                rejected = result[0]
                corrected_p = result[1]
            
            # 혼동 행렬 계산
            true_positives = np.sum([r and not tn for r, tn in zip(rejected, true_nulls)])
            false_positives = np.sum([r and tn for r, tn in zip(rejected, true_nulls)])
            true_negatives = np.sum([not r and tn for r, tn in zip(rejected, true_nulls)])
            false_negatives = np.sum([not r and not tn for r, tn in zip(rejected, true_nulls)])
            
            total_discoveries = true_positives + false_positives
            fdr = false_positives / total_discoveries if total_discoveries > 0 else 0
            power = true_positives / n_false_null
            
            results[method_name] = {
                'TP': true_positives,
                'FP': false_positives,
                'TN': true_negatives,
                'FN': false_negatives,
                'FDR': fdr,
                'Power': power,
                'Total_discoveries': total_discoveries
            }
        
        # 결과 출력
        print(f"\n방법별 결과:")
        print(f"{'Method':15} {'Discoveries':12} {'TP':4} {'FP':4} {'FDR':8} {'Power':8}")
        print("-" * 60)
        for method, res in results.items():
            print(f"{method:15} {res['Total_discoveries']:12d} {res['TP']:4d} {res['FP']:4d} "
                  f"{res['FDR']:8.3f} {res['Power']:8.3f}")
        
        # 시각화
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. p-값 분포 (혼합)
        p_true_nulls = [p for p, tn in zip(p_values, true_nulls) if tn]
        p_false_nulls = [p for p, tn in zip(p_values, true_nulls) if not tn]
        
        ax1.hist(p_true_nulls, bins=20, alpha=0.7, label=f'True Nulls (n={len(p_true_nulls)})',
                color='blue', density=True)
        ax1.hist(p_false_nulls, bins=20, alpha=0.7, label=f'False Nulls (n={len(p_false_nulls)})',
                color='red', density=True)
        ax1.axhline(1, color='black', linestyle='--', alpha=0.5, label='Uniform')
        ax1.axvline(alpha, color='orange', linestyle='--', alpha=0.7, label=f'α = {alpha}')
        ax1.set_xlabel('p-value')
        ax1.set_ylabel('Density')
        ax1.set_title('p-value Distribution by Truth')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. 발견 vs FDR 트레이드오프
        method_names = list(results.keys())
        discoveries = [results[m]['Total_discoveries'] for m in method_names]
        fdrs = [results[m]['FDR'] for m in method_names]
        powers = [results[m]['Power'] for m in method_names]
        
        colors = ['red', 'orange', 'green']
        for i, (method, disc, fdr) in enumerate(zip(method_names, discoveries, fdrs)):
            ax2.scatter(disc, fdr, s=100, color=colors[i], alpha=0.7, label=method)
        
        ax2.axhline(alpha, color='blue', linestyle='--', alpha=0.7, label=f'Target FDR = {alpha}')
        ax2.set_xlabel('Total Discoveries')
        ax2.set_ylabel('False Discovery Rate')
        ax2.set_title('Discoveries vs FDR Trade-off')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 혼동 행렬들
        for i, (method, res) in enumerate(results.items()):
            confusion_matrix = np.array([[res['TN'], res['FP']],
                                       [res['FN'], res['TP']]])
            
            if i == 0:
                im = ax3.imshow(confusion_matrix, cmap='Blues', alpha=0.7)
                ax3.set_title('No Correction')
            elif i == 1:
                continue  # 본페로니는 스킵 (공간 절약)
            else:  # BH
                im = ax4.imshow(confusion_matrix, cmap='Blues', alpha=0.7)
                ax4.set_title('BH (FDR)')
                
                # 값 표시
                for ax, cm in [(ax3, confusion_matrix), (ax4, confusion_matrix)]:
                    for (j, k), val in np.ndenumerate(cm):
                        if ax == ax3 or ax == ax4:
                            ax.text(k, j, f'{val}', ha='center', va='center', fontsize=12)
                    
                    ax.set_xticks([0, 1])
                    ax.set_yticks([0, 1])
                    ax.set_xticklabels(['Null True', 'Null False'])
                    ax.set_yticklabels(['Accept', 'Reject'])
                    ax.set_xlabel('Reality')
                    ax.set_ylabel('Decision')
        
        # BH 혼동 행렬
        bh_res = results['BH (FDR)']
        bh_confusion = np.array([[bh_res['TN'], bh_res['FP']],
                               [bh_res['FN'], bh_res['TP']]])
        
        for (j, k), val in np.ndenumerate(bh_confusion):
            ax4.text(k, j, f'{val}', ha='center', va='center', fontsize=12)
        
        plt.tight_layout()
        plt.show()

def main():
    """메인 실행 함수"""
    print("Day 17: 가설 검정과 p-값 실습")
    print("=" * 50)
    
    # 1. 가설 검정 기초
    basics = HypothesisTestingBasics()
    basics.demonstrate_type_i_ii_errors()
    basics.power_analysis_demo()
    
    # 2. p-값 분석
    p_analysis = PValueAnalysis()
    p_analysis.p_value_distribution_demo()
    p_analysis.p_value_interpretation_demo()
    
    # 3. 다중 비교
    multiple = MultipleComparisons()
    multiple.multiple_testing_demo()
    multiple.fdr_control_demo()
    
    print("\n" + "=" * 50)
    print("Day 17 실습 완료!")
    print("가설 검정과 p-값의 핵심 개념들을 실습을 통해 학습했습니다:")
    print("- 제1종, 제2종 오류와 검정력의 관계")
    print("- p-값의 올바른 정의와 해석")
    print("- 다중 비교 문제와 보정 방법들")
    print("- FDR 제어와 발견-정확성 트레이드오프")
    print("- 베이지안 관점과의 차이점")
    print("다음은 Day 18: 베이지안 vs 빈도주의 통계입니다.")

if __name__ == "__main__":
    main()