"""
Day 18: 베이지안 vs 빈도주의 통계 실습
======================================

이 모듈은 베이지안과 빈도주의 통계의 차이점을 구현하고 시각화합니다.
실제 데이터를 통해 두 접근법의 철학적 차이와 실무적 의미를 비교합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
import seaborn as sns
from scipy.optimize import minimize
import pandas as pd
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

class PhilosophicalDifferences:
    """두 패러다임의 철학적 차이를 시연하는 클래스"""
    
    def __init__(self):
        """초기화"""
        self.rng = np.random.RandomState(42)
        
    def probability_interpretation_demo(self):
        """확률 해석의 차이 시연"""
        print("=== 확률 해석의 차이 시연 ===")
        
        # 시나리오: 동전 던지기 실험
        true_p = 0.6  # 실제 성공 확률 (모름)
        experiments = [10, 50, 100, 500, 1000]
        
        print(f"실제 동전의 성공 확률: {true_p} (알 수 없다고 가정)")
        
        # 빈도주의 결과들
        freq_results = []
        for n in experiments:
            successes = self.rng.binomial(n, true_p)
            p_hat = successes / n
            
            # 신뢰구간 (정규근사)
            se = np.sqrt(p_hat * (1 - p_hat) / n)
            ci_lower = max(0, p_hat - 1.96 * se)
            ci_upper = min(1, p_hat + 1.96 * se)
            
            freq_results.append({
                'n': n,
                'successes': successes,
                'p_hat': p_hat,
                'ci': [ci_lower, ci_upper],
                'ci_width': ci_upper - ci_lower
            })
        
        # 베이지안 결과들 (Beta-Binomial 모델)
        # 사전분포: Beta(1, 1) = Uniform(0, 1)
        alpha_prior, beta_prior = 1, 1
        
        bayes_results = []
        cumulative_successes = 0
        cumulative_trials = 0
        
        for i, result in enumerate(freq_results):
            cumulative_successes += result['successes']
            cumulative_trials += result['n'] - (cumulative_trials if i > 0 else 0)
            
            # 실제로는 이번 실험까지의 누적 데이터 사용
            total_trials = result['n'] if i == 0 else sum(r['n'] for r in freq_results[:i+1])
            total_successes = sum(r['successes'] for r in freq_results[:i+1])
            
            # 사후분포
            alpha_post = alpha_prior + total_successes
            beta_post = beta_prior + total_trials - total_successes
            
            posterior_mean = alpha_post / (alpha_post + beta_post)
            
            # 95% 신용구간
            credible_lower = stats.beta.ppf(0.025, alpha_post, beta_post)
            credible_upper = stats.beta.ppf(0.975, alpha_post, beta_post)
            
            bayes_results.append({
                'n': total_trials,
                'posterior_mean': posterior_mean,
                'credible_interval': [credible_lower, credible_upper],
                'ci_width': credible_upper - credible_lower,
                'alpha_post': alpha_post,
                'beta_post': beta_post
            })
        
        # 결과 출력
        print(f"\n{'N':>5} {'빈도주의':>15} {'95% 신뢰구간':>20} {'베이지안':>15} {'95% 신용구간':>20}")
        print("-" * 80)
        for freq, bayes in zip(freq_results, bayes_results):
            print(f"{freq['n']:>5} {freq['p_hat']:>13.3f} "
                  f"[{freq['ci'][0]:.3f}, {freq['ci'][1]:.3f}] "
                  f"{bayes['posterior_mean']:>13.3f} "
                  f"[{bayes['credible_interval'][0]:.3f}, {bayes['credible_interval'][1]:.3f}]")
        
        # 해석 차이 설명
        print(f"\n해석의 차이:")
        print(f"빈도주의 95% 신뢰구간:")
        print(f"  - '이런 방법으로 구간을 만들면 장기적으로 95%가 참값 {true_p}을 포함'")
        print(f"  - 구간은 랜덤, 매개변수는 고정")
        
        print(f"베이지안 95% 신용구간:")
        print(f"  - '이 데이터를 본 후 매개변수가 이 구간에 있을 확률이 95%'")
        print(f"  - 구간은 고정, 매개변수는 랜덤")
        
        # 시각화
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 추정값 수렴 과정
        n_values = [r['n'] for r in freq_results]
        freq_estimates = [r['p_hat'] for r in freq_results]
        bayes_estimates = [r['posterior_mean'] for r in bayes_results]
        
        ax1.plot(n_values, freq_estimates, 'bo-', linewidth=2, markersize=6, 
                label='Frequentist (MLE)')
        ax1.plot(n_values, bayes_estimates, 'ro-', linewidth=2, markersize=6, 
                label='Bayesian (Posterior Mean)')
        ax1.axhline(true_p, color='green', linestyle='--', linewidth=2, 
                   label=f'True p = {true_p}')
        
        ax1.set_xlabel('Sample Size')
        ax1.set_ylabel('Estimate')
        ax1.set_title('Convergence of Estimates')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. 구간 폭의 변화
        freq_widths = [r['ci_width'] for r in freq_results]
        bayes_widths = [r['ci_width'] for r in bayes_results]
        
        ax2.plot(n_values, freq_widths, 'bo-', linewidth=2, markersize=6, 
                label='Confidence Interval')
        ax2.plot(n_values, bayes_widths, 'ro-', linewidth=2, markersize=6, 
                label='Credible Interval')
        
        ax2.set_xlabel('Sample Size')
        ax2.set_ylabel('Interval Width')
        ax2.set_title('Interval Width vs Sample Size')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 마지막 실험의 분포들
        last_freq = freq_results[-1]
        last_bayes = bayes_results[-1]
        
        # 빈도주의: 샘플링 분포
        p_range = np.linspace(0, 1, 1000)
        
        # MLE의 점근적 분포 (정규근사)
        mle_mean = last_freq['p_hat']
        mle_se = np.sqrt(mle_mean * (1 - mle_mean) / last_freq['n'])
        mle_dist = stats.norm.pdf(p_range, mle_mean, mle_se)
        
        ax3.plot(p_range, mle_dist, 'b-', linewidth=2, label='Sampling Distribution (MLE)')
        ax3.axvline(mle_mean, color='blue', linestyle='--', alpha=0.7, 
                   label=f'MLE = {mle_mean:.3f}')
        
        # 베이지안: 사후분포
        posterior_dist = stats.beta.pdf(p_range, last_bayes['alpha_post'], 
                                       last_bayes['beta_post'])
        ax3.plot(p_range, posterior_dist, 'r-', linewidth=2, label='Posterior Distribution')
        ax3.axvline(last_bayes['posterior_mean'], color='red', linestyle='--', alpha=0.7,
                   label=f'Posterior Mean = {last_bayes["posterior_mean"]:.3f}')
        ax3.axvline(true_p, color='green', linestyle=':', linewidth=2, 
                   label=f'True p = {true_p}')
        
        ax3.set_xlabel('p')
        ax3.set_ylabel('Density')
        ax3.set_title(f'Distributions (n = {last_freq["n"]})')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. 신뢰구간 vs 신용구간 해석
        # 신뢰구간의 커버리지 시뮬레이션
        n_simulations = 1000
        coverage_freq = 0
        coverage_bayes = 0
        
        for _ in range(n_simulations):
            # 새로운 데이터 생성
            sim_successes = self.rng.binomial(last_freq['n'], true_p)
            sim_p_hat = sim_successes / last_freq['n']
            
            # 빈도주의 신뢰구간
            sim_se = np.sqrt(sim_p_hat * (1 - sim_p_hat) / last_freq['n'])
            sim_ci_lower = max(0, sim_p_hat - 1.96 * sim_se)
            sim_ci_upper = min(1, sim_p_hat + 1.96 * sim_se)
            
            if sim_ci_lower <= true_p <= sim_ci_upper:
                coverage_freq += 1
            
            # 베이지안 신용구간 (동일한 사전분포)
            sim_alpha_post = alpha_prior + sim_successes
            sim_beta_post = beta_prior + last_freq['n'] - sim_successes
            sim_cred_lower = stats.beta.ppf(0.025, sim_alpha_post, sim_beta_post)
            sim_cred_upper = stats.beta.ppf(0.975, sim_alpha_post, sim_beta_post)
            
            if sim_cred_lower <= true_p <= sim_cred_upper:
                coverage_bayes += 1
        
        coverage_freq_rate = coverage_freq / n_simulations
        coverage_bayes_rate = coverage_bayes / n_simulations
        
        # 커버리지 결과 표시
        categories = ['Confidence\nInterval', 'Credible\nInterval']
        coverage_rates = [coverage_freq_rate, coverage_bayes_rate]
        colors = ['blue', 'red']
        
        bars = ax4.bar(categories, coverage_rates, color=colors, alpha=0.7)
        ax4.axhline(0.95, color='black', linestyle='--', alpha=0.7, label='Target = 0.95')
        
        # 값 표시
        for bar, rate in zip(bars, coverage_rates):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{rate:.3f}', ha='center', va='bottom', fontsize=12)
        
        ax4.set_ylabel('Coverage Probability')
        ax4.set_title(f'95% Interval Coverage ({n_simulations} simulations)')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        print(f"\n커버리지 확률 (실제 매개변수를 포함하는 구간의 비율):")
        print(f"95% 신뢰구간: {coverage_freq_rate:.3f}")
        print(f"95% 신용구간: {coverage_bayes_rate:.3f}")

class HypothesisTestingComparison:
    """가설 검정에서의 두 접근법 비교"""
    
    def __init__(self):
        """초기화"""
        self.rng = np.random.RandomState(42)
        
    def two_sample_comparison(self):
        """두 표본 비교에서의 접근법 차이"""
        print("\n=== 두 표본 비교: 빈도주의 vs 베이지안 ===")
        
        # 시나리오: 새로운 치료법의 효과
        mu_control = 100  # 기존 치료법
        mu_treatment = 105  # 새로운 치료법 (5점 개선)
        sigma = 15
        n_each = 30
        
        # 데이터 생성
        control_group = self.rng.normal(mu_control, sigma, n_each)
        treatment_group = self.rng.normal(mu_treatment, sigma, n_each)
        
        print(f"시나리오: 새로운 치료법의 효과 검증")
        print(f"통제군 평균: {np.mean(control_group):.2f} ± {np.std(control_group, ddof=1):.2f}")
        print(f"치료군 평균: {np.mean(treatment_group):.2f} ± {np.std(treatment_group, ddof=1):.2f}")
        print(f"차이: {np.mean(treatment_group) - np.mean(control_group):.2f}")
        
        # 1. 빈도주의 t-검정
        t_stat, p_value = stats.ttest_ind(treatment_group, control_group)
        
        # 효과크기 (Cohen's d)
        pooled_std = np.sqrt((np.var(treatment_group, ddof=1) + np.var(control_group, ddof=1)) / 2)
        cohens_d = (np.mean(treatment_group) - np.mean(control_group)) / pooled_std
        
        # 신뢰구간
        n1, n2 = len(treatment_group), len(control_group)
        s1, s2 = np.std(treatment_group, ddof=1), np.std(control_group, ddof=1)
        se_diff = np.sqrt(s1**2/n1 + s2**2/n2)
        
        # Welch's t-test degrees of freedom
        df = (s1**2/n1 + s2**2/n2)**2 / (s1**4/(n1**2*(n1-1)) + s2**4/(n2**2*(n2-1)))
        t_crit = stats.t.ppf(0.975, df)
        
        diff_mean = np.mean(treatment_group) - np.mean(control_group)
        ci_lower = diff_mean - t_crit * se_diff
        ci_upper = diff_mean + t_crit * se_diff
        
        print(f"\n빈도주의 결과:")
        print(f"t-통계량: {t_stat:.3f}")
        print(f"p-값: {p_value:.4f}")
        print(f"효과크기 (Cohen's d): {cohens_d:.3f}")
        print(f"95% 신뢰구간: [{ci_lower:.2f}, {ci_upper:.2f}]")
        
        if p_value < 0.05:
            print("결론: 5% 수준에서 통계적으로 유의한 차이가 있다.")
        else:
            print("결론: 5% 수준에서 통계적으로 유의한 차이가 없다.")
        
        # 2. 베이지안 분석
        # 약정보적 사전분포 사용: 차이 ~ N(0, 10^2)
        prior_mean_diff = 0
        prior_sd_diff = 10
        
        # 우도에서의 차이 추정
        likelihood_mean_diff = diff_mean
        likelihood_sd_diff = se_diff
        
        # 정규-정규 켤합성
        posterior_precision = 1/prior_sd_diff**2 + 1/likelihood_sd_diff**2
        posterior_sd_diff = 1/np.sqrt(posterior_precision)
        posterior_mean_diff = posterior_sd_diff**2 * (
            prior_mean_diff/prior_sd_diff**2 + likelihood_mean_diff/likelihood_sd_diff**2)
        
        # 베이즈 팩터 (간단한 근사)
        # H0: 차이 = 0 vs H1: 차이 ≠ 0
        marginal_likelihood_h0 = stats.norm.pdf(0, posterior_mean_diff, posterior_sd_diff)
        marginal_likelihood_h1 = 1  # 정규화 상수로 사용
        bayes_factor_10 = marginal_likelihood_h1 / marginal_likelihood_h0
        
        # 사후확률들
        prob_positive_effect = 1 - stats.norm.cdf(0, posterior_mean_diff, posterior_sd_diff)
        prob_meaningful_effect = 1 - stats.norm.cdf(3, posterior_mean_diff, posterior_sd_diff)  # 3점 이상 개선
        
        # 신용구간
        credible_lower = posterior_mean_diff - 1.96 * posterior_sd_diff
        credible_upper = posterior_mean_diff + 1.96 * posterior_sd_diff
        
        print(f"\n베이지안 결과:")
        print(f"사후 평균 차이: {posterior_mean_diff:.2f}")
        print(f"사후 표준편차: {posterior_sd_diff:.2f}")
        print(f"95% 신용구간: [{credible_lower:.2f}, {credible_upper:.2f}]")
        print(f"치료 효과가 양수일 확률: {prob_positive_effect:.3f}")
        print(f"치료 효과가 3점 이상일 확률: {prob_meaningful_effect:.3f}")
        print(f"베이즈 팩터 (H1/H0): {bayes_factor_10:.2f}")
        
        # 베이즈 팩터 해석
        if bayes_factor_10 > 10:
            bf_interpretation = "H1에 대한 강한 증거"
        elif bayes_factor_10 > 3:
            bf_interpretation = "H1에 대한 적당한 증거"
        elif bayes_factor_10 > 1:
            bf_interpretation = "H1에 대한 약한 증거"
        else:
            bf_interpretation = "H0에 대한 증거"
        
        print(f"베이즈 팩터 해석: {bf_interpretation}")
        
        # 시각화
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 데이터 분포
        ax1.hist(control_group, bins=15, alpha=0.7, label='Control', color='blue', density=True)
        ax1.hist(treatment_group, bins=15, alpha=0.7, label='Treatment', color='red', density=True)
        ax1.axvline(np.mean(control_group), color='blue', linestyle='--', 
                   label=f'Control Mean: {np.mean(control_group):.1f}')
        ax1.axvline(np.mean(treatment_group), color='red', linestyle='--',
                   label=f'Treatment Mean: {np.mean(treatment_group):.1f}')
        ax1.set_xlabel('Score')
        ax1.set_ylabel('Density')
        ax1.set_title('Data Distributions')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. t-검정 분포와 p-값
        x_t = np.linspace(-4, 4, 1000)
        t_pdf = stats.t.pdf(x_t, df)
        
        ax2.plot(x_t, t_pdf, 'b-', linewidth=2, label='t-distribution')
        ax2.axvline(t_stat, color='red', linewidth=2, label=f't-stat = {t_stat:.3f}')
        ax2.axvline(-abs(t_stat), color='red', linewidth=2)
        
        # p-값 영역
        t_extreme_right = x_t[x_t >= abs(t_stat)]
        t_extreme_left = x_t[x_t <= -abs(t_stat)]
        ax2.fill_between(t_extreme_right, stats.t.pdf(t_extreme_right, df), 
                        alpha=0.3, color='red', label=f'p-value = {p_value:.4f}')
        ax2.fill_between(t_extreme_left, stats.t.pdf(t_extreme_left, df), 
                        alpha=0.3, color='red')
        
        ax2.set_xlabel('t-statistic')
        ax2.set_ylabel('Probability Density')
        ax2.set_title('Frequentist t-test')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 베이지안 분석: 사전분포 vs 사후분포
        x_diff = np.linspace(-15, 25, 1000)
        prior_dist = stats.norm.pdf(x_diff, prior_mean_diff, prior_sd_diff)
        likelihood_dist = stats.norm.pdf(x_diff, likelihood_mean_diff, likelihood_sd_diff)
        posterior_dist = stats.norm.pdf(x_diff, posterior_mean_diff, posterior_sd_diff)
        
        ax3.plot(x_diff, prior_dist, 'g--', linewidth=2, label='Prior')
        ax3.plot(x_diff, likelihood_dist, 'orange', linewidth=2, label='Likelihood')
        ax3.plot(x_diff, posterior_dist, 'purple', linewidth=2, label='Posterior')
        ax3.axvline(0, color='black', linestyle=':', alpha=0.7, label='No Effect')
        ax3.axvline(posterior_mean_diff, color='purple', linestyle='--', alpha=0.7,
                   label=f'Posterior Mean: {posterior_mean_diff:.2f}')
        
        ax3.set_xlabel('Treatment Effect')
        ax3.set_ylabel('Density')
        ax3.set_title('Bayesian Analysis')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. 확률적 진술들
        categories = ['P(Effect > 0)', 'P(Effect > 3)', 'P(Effect > 5)']
        probabilities = [
            prob_positive_effect,
            prob_meaningful_effect,
            1 - stats.norm.cdf(5, posterior_mean_diff, posterior_sd_diff)
        ]
        
        bars = ax4.bar(categories, probabilities, color='purple', alpha=0.7)
        
        # 값 표시
        for bar, prob in zip(bars, probabilities):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{prob:.3f}', ha='center', va='bottom', fontsize=12)
        
        ax4.set_ylabel('Posterior Probability')
        ax4.set_title('Bayesian Probabilistic Statements')
        ax4.set_ylim(0, 1.1)
        ax4.grid(True, alpha=0.3)
        plt.setp(ax4.get_xticklabels(), rotation=45, ha='right')
        
        plt.tight_layout()
        plt.show()
        
        # 해석 차이 설명
        print(f"\n해석의 차이:")
        print(f"빈도주의:")
        print(f"  - p-값 {p_value:.4f}: 귀무가설이 참일 때 이정도 극단적 결과가 나올 확률")
        print(f"  - 신뢰구간: 이런 방법으로 구간을 만들면 95%가 참값을 포함")
        print(f"  - 결론: 기각/채택의 이분법적 판단")
        
        print(f"베이지안:")
        print(f"  - 치료 효과가 양수일 확률: {prob_positive_effect:.3f}")
        print(f"  - 신용구간: 차이가 이 구간에 있을 확률이 95%")
        print(f"  - 결론: 연속적인 믿음의 정도")

class ABTestComparison:
    """A/B 테스트에서의 두 접근법 비교"""
    
    def __init__(self):
        """초기화"""
        self.rng = np.random.RandomState(42)
        
    def ab_test_comparison(self):
        """A/B 테스트: 빈도주의 vs 베이지안"""
        print("\n=== A/B 테스트: 빈도주의 vs 베이지안 ===")
        
        # 시나리오: 웹사이트 전환율 개선
        p_control = 0.10    # 기존 전환율 10%
        p_treatment = 0.12  # 새로운 버전 전환율 12% (20% 상대 개선)
        
        # 순차적 데이터 수집 시뮬레이션
        sample_sizes = [100, 200, 500, 1000, 2000, 3000]
        alpha = 0.05
        
        results = {
            'n': [],
            'freq_p_value': [],
            'freq_significant': [],
            'bayes_prob_better': [],
            'bayes_stop': []
        }
        
        print(f"실제 전환율: Control = {p_control:.1%}, Treatment = {p_treatment:.1%}")
        print(f"상대적 개선: {(p_treatment/p_control - 1)*100:.1f}%")
        
        # 베이지안 사전분포 (약정보적)
        # Control: Beta(1, 9) -> 평균 0.1
        # Treatment: Beta(1, 9) -> 평균 0.1
        alpha_control_prior, beta_control_prior = 1, 9
        alpha_treatment_prior, beta_treatment_prior = 1, 9
        
        cumulative_control_success = 0
        cumulative_control_total = 0
        cumulative_treatment_success = 0
        cumulative_treatment_total = 0
        
        print(f"\n{'N':>6} {'빈도주의':>15} {'p-값':>8} {'베이지안':>15} {'P(B>A)':>8} {'결정':>8}")
        print("-" * 70)
        
        for n in sample_sizes:
            # 새로운 데이터 생성
            new_n = n - cumulative_control_total if cumulative_control_total > 0 else n
            
            control_successes = self.rng.binomial(new_n, p_control)
            treatment_successes = self.rng.binomial(new_n, p_treatment)
            
            cumulative_control_success += control_successes
            cumulative_control_total += new_n
            cumulative_treatment_success += treatment_successes
            cumulative_treatment_total += new_n
            
            # 빈도주의 z-검정
            p_control_hat = cumulative_control_success / cumulative_control_total
            p_treatment_hat = cumulative_treatment_success / cumulative_treatment_total
            
            p_pooled = (cumulative_control_success + cumulative_treatment_success) / (
                cumulative_control_total + cumulative_treatment_total)
            
            se_pooled = np.sqrt(p_pooled * (1 - p_pooled) * (
                1/cumulative_control_total + 1/cumulative_treatment_total))
            
            z_stat = (p_treatment_hat - p_control_hat) / se_pooled
            p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
            
            freq_significant = p_value < alpha
            
            # 베이지안 분석
            # 사후분포
            alpha_control_post = alpha_control_prior + cumulative_control_success
            beta_control_post = beta_control_prior + cumulative_control_total - cumulative_control_success
            
            alpha_treatment_post = alpha_treatment_prior + cumulative_treatment_success
            beta_treatment_post = beta_treatment_prior + cumulative_treatment_total - cumulative_treatment_success
            
            # 몬테카를로 시뮬레이션으로 P(p_treatment > p_control) 계산
            n_mc = 10000
            control_samples = self.rng.beta(alpha_control_post, beta_control_post, n_mc)
            treatment_samples = self.rng.beta(alpha_treatment_post, beta_treatment_post, n_mc)
            
            prob_treatment_better = np.mean(treatment_samples > control_samples)
            
            # 베이지안 결정 규칙: P(treatment > control) > 0.95
            bayes_stop = prob_treatment_better > 0.95
            
            # 결과 저장
            results['n'].append(n)
            results['freq_p_value'].append(p_value)
            results['freq_significant'].append(freq_significant)
            results['bayes_prob_better'].append(prob_treatment_better)
            results['bayes_stop'].append(bayes_stop)
            
            freq_decision = "Stop" if freq_significant else "Continue"
            bayes_decision = "Stop" if bayes_stop else "Continue"
            
            print(f"{n:>6} {p_treatment_hat:.3f} > {p_control_hat:.3f} "
                  f"{p_value:>8.4f} {prob_treatment_better:.3f} > {p_control_hat:.3f} "
                  f"{prob_treatment_better:>8.3f} {freq_decision:>8}")
        
        # 결과 요약
        print(f"\n결과 요약:")
        
        freq_first_significant = next((i for i, sig in enumerate(results['freq_significant']) if sig), None)
        bayes_first_stop = next((i for i, stop in enumerate(results['bayes_stop']) if stop), None)
        
        if freq_first_significant is not None:
            print(f"빈도주의: N={results['n'][freq_first_significant]}에서 처음 유의 (p={results['freq_p_value'][freq_first_significant]:.4f})")
        else:
            print(f"빈도주의: 최대 N={max(results['n'])}까지도 유의하지 않음")
        
        if bayes_first_stop is not None:
            print(f"베이지안: N={results['n'][bayes_first_stop]}에서 처음 중단 (P(B>A)={results['bayes_prob_better'][bayes_first_stop]:.3f})")
        else:
            print(f"베이지안: 최대 N={max(results['n'])}까지도 중단 기준 미달성")
        
        # 시각화
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 전환율 추정값 변화
        control_rates = []
        treatment_rates = []
        cum_control_succ = 0
        cum_treatment_succ = 0
        
        for i, n in enumerate(results['n']):
            if i == 0:
                cum_control_succ = self.rng.binomial(n, p_control)
                cum_treatment_succ = self.rng.binomial(n, p_treatment)
            else:
                new_n = n - results['n'][i-1]
                cum_control_succ += self.rng.binomial(new_n, p_control)
                cum_treatment_succ += self.rng.binomial(new_n, p_treatment)
            
            control_rates.append(cum_control_succ / n)
            treatment_rates.append(cum_treatment_succ / n)
        
        ax1.plot(results['n'], control_rates, 'b-o', linewidth=2, label='Control')
        ax1.plot(results['n'], treatment_rates, 'r-o', linewidth=2, label='Treatment')
        ax1.axhline(p_control, color='blue', linestyle='--', alpha=0.7, label='True Control')
        ax1.axhline(p_treatment, color='red', linestyle='--', alpha=0.7, label='True Treatment')
        
        ax1.set_xlabel('Sample Size')
        ax1.set_ylabel('Conversion Rate')
        ax1.set_title('Conversion Rate Estimates')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. p-값 변화
        ax2.plot(results['n'], results['freq_p_value'], 'b-o', linewidth=2, markersize=4)
        ax2.axhline(alpha, color='red', linestyle='--', alpha=0.7, 
                   label=f'α = {alpha}')
        ax2.set_xlabel('Sample Size')
        ax2.set_ylabel('p-value')
        ax2.set_title('Frequentist p-value Evolution')
        ax2.set_yscale('log')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 베이지안 확률 변화
        ax3.plot(results['n'], results['bayes_prob_better'], 'r-o', linewidth=2, markersize=4)
        ax3.axhline(0.95, color='green', linestyle='--', alpha=0.7, 
                   label='Decision Threshold = 0.95')
        ax3.axhline(0.5, color='black', linestyle=':', alpha=0.7, 
                   label='No difference = 0.5')
        ax3.set_xlabel('Sample Size')
        ax3.set_ylabel('P(Treatment > Control)')
        ax3.set_title('Bayesian Probability Evolution')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. 의사결정 비교
        decision_data = pd.DataFrame({
            'Sample Size': results['n'],
            'Frequentist': ['Stop' if sig else 'Continue' for sig in results['freq_significant']],
            'Bayesian': ['Stop' if stop else 'Continue' for stop in results['bayes_stop']]
        })
        
        # 결정 시점 표시
        colors = {'Stop': 'red', 'Continue': 'lightblue'}
        
        freq_colors = [colors[decision] for decision in decision_data['Frequentist']]
        bayes_colors = [colors[decision] for decision in decision_data['Bayesian']]
        
        x_pos = np.arange(len(results['n']))
        width = 0.35
        
        ax4.bar(x_pos - width/2, [1]*len(results['n']), width, 
               color=freq_colors, alpha=0.7, label='Frequentist')
        ax4.bar(x_pos + width/2, [1]*len(results['n']), width, 
               color=bayes_colors, alpha=0.7, label='Bayesian')
        
        ax4.set_xlabel('Sample Size')
        ax4.set_ylabel('Decision')
        ax4.set_title('Decision Timeline')
        ax4.set_xticks(x_pos)
        ax4.set_xticklabels(results['n'])
        ax4.set_yticks([])
        
        # 범례
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='red', alpha=0.7, label='Stop'),
                          Patch(facecolor='lightblue', alpha=0.7, label='Continue')]
        ax4.legend(handles=legend_elements, loc='upper right')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # 장단점 비교
        print(f"\n빈도주의 A/B 테스트:")
        print(f"장점:")
        print(f"  - 제1종 오류율 엄격 통제")
        print(f"  - 표준화된 절차")
        print(f"  - 규제 승인에 적합")
        print(f"단점:")
        print(f"  - 경직된 실험 설계 (표본크기 사전 고정)")
        print(f"  - 중간 분석의 어려움")
        print(f"  - 비즈니스 의미와 통계적 유의성의 괴리")
        
        print(f"\n베이지안 A/B 테스트:")
        print(f"장점:")
        print(f"  - 유연한 중단 규칙")
        print(f"  - 직관적 해석 ('B가 더 좋을 확률')")
        print(f"  - 비즈니스 가치 연계 용이")
        print(f"단점:")
        print(f"  - 사전분포 선택의 주관성")
        print(f"  - 계산 복잡성")
        print(f"  - 표준화 부족")

def main():
    """메인 실행 함수"""
    print("Day 18: 베이지안 vs 빈도주의 통계 실습")
    print("=" * 50)
    
    # 1. 철학적 차이
    philosophy = PhilosophicalDifferences()
    philosophy.probability_interpretation_demo()
    
    # 2. 가설 검정 비교
    hypothesis = HypothesisTestingComparison()
    hypothesis.two_sample_comparison()
    
    # 3. A/B 테스트 비교
    ab_test = ABTestComparison()
    ab_test.ab_test_comparison()
    
    print("\n" + "=" * 50)
    print("Day 18 실습 완료!")
    print("베이지안과 빈도주의 통계의 핵심 차이점들을 실습을 통해 학습했습니다:")
    print("- 확률 해석의 철학적 차이")
    print("- 신뢰구간 vs 신용구간의 의미")
    print("- p-값 vs 베이즈 팩터의 해석")
    print("- A/B 테스트에서의 실무적 차이점")
    print("- 각 접근법의 장단점과 적용 상황")
    print("다음은 Day 19: 몬테카를로 방법과 MCMC입니다.")

if __name__ == "__main__":
    main()