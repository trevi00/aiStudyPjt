"""
Day 16: 베이지안 추론 기초 실습
==============================

이 모듈은 베이지안 추론의 핵심 개념들을 구현하고 시각화합니다.
사전분포, 사후분포, 켤레성, 베이지안 추정 등을 실습을 통해 학습합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
import seaborn as sns
from scipy.special import beta, gamma
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

class BayesianBasics:
    """베이지안 추론 기초 개념을 구현하는 클래스"""
    
    def __init__(self):
        """초기화"""
        self.rng = np.random.RandomState(42)
        
    def prior_to_posterior_demo(self):
        """사전분포에서 사후분포로의 변화 시연"""
        print("=== 사전분포 → 사후분포 변화 시연 ===")
        
        # 동전 던지기 시나리오
        true_p = 0.7  # 실제 성공 확률
        
        # 사전분포: Beta(2, 2) - 약간 공정하다고 믿음
        alpha_prior, beta_prior = 2, 2
        
        # 데이터 시뮬레이션
        n_experiments = [0, 5, 20, 100]
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        
        x = np.linspace(0, 1, 1000)
        
        for i, n in enumerate(n_experiments):
            if n == 0:
                # 사전분포만
                prior = stats.beta(alpha_prior, beta_prior)
                axes[i].plot(x, prior.pdf(x), 'b-', linewidth=3, label='Prior')
                axes[i].set_title('Prior Distribution (no data)')
            else:
                # 데이터 생성
                successes = self.rng.binomial(n, true_p)
                
                # 사후분포 계산 (베타-이항 켤합성)
                alpha_post = alpha_prior + successes
                beta_post = beta_prior + n - successes
                
                # 분포 그리기
                prior = stats.beta(alpha_prior, beta_prior)
                posterior = stats.beta(alpha_post, beta_post)
                
                axes[i].plot(x, prior.pdf(x), 'b--', linewidth=2, alpha=0.7, label='Prior')
                axes[i].plot(x, posterior.pdf(x), 'r-', linewidth=3, label='Posterior')
                axes[i].axvline(true_p, color='green', linestyle=':', linewidth=2, label='True p')
                
                # 통계량 출력
                post_mean = alpha_post / (alpha_post + beta_post)
                post_var = (alpha_post * beta_post) / ((alpha_post + beta_post)**2 * (alpha_post + beta_post + 1))
                
                axes[i].set_title(f'n={n}, successes={successes}\nPosterior mean={post_mean:.3f}')
                
                print(f"n={n}, successes={successes}:")
                print(f"  사후 평균: {post_mean:.4f}")
                print(f"  사후 분산: {post_var:.4f}")
                print(f"  95% 신용구간: [{posterior.ppf(0.025):.3f}, {posterior.ppf(0.975):.3f}]")
            
            axes[i].set_xlabel('p (success probability)')
            axes[i].set_ylabel('Density')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
    def conjugate_families_demo(self):
        """켤합 분포족 시연"""
        print("\n=== 켤합 분포족 시연 ===")
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 베타-이항 켤합성
        print("1. 베타-이항 켤합성")
        alpha, beta_param = 3, 7
        n, k = 20, 12
        
        x = np.linspace(0, 1, 1000)
        prior_beta = stats.beta(alpha, beta_param)
        posterior_beta = stats.beta(alpha + k, beta_param + n - k)
        
        ax1.plot(x, prior_beta.pdf(x), 'b-', linewidth=2, label=f'Prior: Beta({alpha}, {beta_param})')
        ax1.plot(x, posterior_beta.pdf(x), 'r-', linewidth=2, 
                label=f'Posterior: Beta({alpha + k}, {beta_param + n - k})')
        ax1.set_title('Beta-Binomial Conjugacy')
        ax1.set_xlabel('θ')
        ax1.set_ylabel('Density')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. 감마-포아송 켤합성
        print("2. 감마-포아송 켤합성")
        alpha_gamma, beta_gamma = 2, 1
        data_poisson = [3, 5, 2, 4, 6, 1, 3, 7, 2, 4]
        n_obs = len(data_poisson)
        sum_x = sum(data_poisson)
        
        x_gamma = np.linspace(0, 10, 1000)
        prior_gamma = stats.gamma(alpha_gamma, scale=1/beta_gamma)
        posterior_gamma = stats.gamma(alpha_gamma + sum_x, scale=1/(beta_gamma + n_obs))
        
        ax2.plot(x_gamma, prior_gamma.pdf(x_gamma), 'b-', linewidth=2, 
                label=f'Prior: Gamma({alpha_gamma}, {beta_gamma})')
        ax2.plot(x_gamma, posterior_gamma.pdf(x_gamma), 'r-', linewidth=2,
                label=f'Posterior: Gamma({alpha_gamma + sum_x}, {beta_gamma + n_obs})')
        ax2.set_title('Gamma-Poisson Conjugacy')
        ax2.set_xlabel('λ')
        ax2.set_ylabel('Density')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 정규-정규 켤합성 (분산 알려짐)
        print("3. 정규-정규 켤합성")
        mu_prior, tau_prior = 0, 2
        sigma = 1  # 알려진 분산
        data_normal = self.rng.normal(3, sigma, 10)
        n_normal = len(data_normal)
        x_bar = np.mean(data_normal)
        
        # 사후분포 계산
        tau_post = 1 / (1/tau_prior**2 + n_normal/sigma**2)
        mu_post = tau_post**2 * (mu_prior/tau_prior**2 + n_normal*x_bar/sigma**2)
        
        x_normal = np.linspace(-3, 6, 1000)
        prior_normal = stats.norm(mu_prior, tau_prior)
        posterior_normal = stats.norm(mu_post, np.sqrt(tau_post))
        
        ax3.plot(x_normal, prior_normal.pdf(x_normal), 'b-', linewidth=2,
                label=f'Prior: N({mu_prior}, {tau_prior:.1f}²)')
        ax3.plot(x_normal, posterior_normal.pdf(x_normal), 'r-', linewidth=2,
                label=f'Posterior: N({mu_post:.2f}, {np.sqrt(tau_post):.2f}²)')
        ax3.axvline(x_bar, color='green', linestyle='--', label=f'Sample mean: {x_bar:.2f}')
        ax3.set_title('Normal-Normal Conjugacy')
        ax3.set_xlabel('μ')
        ax3.set_ylabel('Density')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. 켤합성의 장점: 순차적 업데이트
        print("4. 순차적 베이지안 업데이트")
        # 동전 던지기를 하나씩 관측
        alpha_seq, beta_seq = 1, 1  # 균등 사전분포
        results = [1, 1, 0, 1, 0, 1, 1, 0, 1, 1]  # 관측 결과
        
        x_seq = np.linspace(0, 1, 1000)
        colors = plt.cm.viridis(np.linspace(0, 1, len(results) + 1))
        
        # 사전분포
        prior_seq = stats.beta(alpha_seq, beta_seq)
        ax4.plot(x_seq, prior_seq.pdf(x_seq), color=colors[0], linewidth=2, 
                label='Prior', alpha=0.7)
        
        # 순차적 업데이트
        for i, result in enumerate(results):
            if result == 1:
                alpha_seq += 1
            else:
                beta_seq += 1
            
            posterior_seq = stats.beta(alpha_seq, beta_seq)
            if i == len(results) - 1:  # 마지막만 진하게
                ax4.plot(x_seq, posterior_seq.pdf(x_seq), color=colors[i+1], 
                        linewidth=3, label=f'Final Posterior')
            else:
                ax4.plot(x_seq, posterior_seq.pdf(x_seq), color=colors[i+1], 
                        linewidth=1, alpha=0.5)
        
        ax4.set_title('Sequential Bayesian Update')
        ax4.set_xlabel('p')
        ax4.set_ylabel('Density')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # 켤합성 결과 출력
        print(f"\n베타-이항: 사후 평균 = {(alpha + k)/(alpha + k + beta_param + n - k):.4f}")
        print(f"감마-포아송: 사후 평균 = {(alpha_gamma + sum_x)/(beta_gamma + n_obs):.4f}")
        print(f"정규-정규: 사후 평균 = {mu_post:.4f}")
        print(f"순차적 업데이트: 최종 평균 = {alpha_seq/(alpha_seq + beta_seq):.4f}")

class BayesianEstimation:
    """베이지안 추정 방법들을 구현하는 클래스"""
    
    def __init__(self):
        """초기화"""
        self.rng = np.random.RandomState(42)
        
    def point_estimation_comparison(self):
        """점추정 방법 비교"""
        print("\n=== 베이지안 점추정 방법 비교 ===")
        
        # 비대칭 베타 분포 사용
        alpha, beta_param = 7, 3
        posterior = stats.beta(alpha, beta_param)
        
        # 점추정값들 계산
        posterior_mean = alpha / (alpha + beta_param)
        posterior_mode = (alpha - 1) / (alpha + beta_param - 2) if alpha > 1 and beta_param > 1 else None
        posterior_median = posterior.ppf(0.5)
        
        print(f"사후분포: Beta({alpha}, {beta_param})")
        print(f"사후 평균 (Posterior Mean): {posterior_mean:.4f}")
        if posterior_mode is not None:
            print(f"사후 최빈값 (MAP): {posterior_mode:.4f}")
        print(f"사후 중위수 (Median): {posterior_median:.4f}")
        
        # 시각화
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # 사후분포와 점추정값들
        x = np.linspace(0, 1, 1000)
        pdf_values = posterior.pdf(x)
        
        ax1.plot(x, pdf_values, 'b-', linewidth=3, label='Posterior Distribution')
        ax1.axvline(posterior_mean, color='red', linestyle='-', linewidth=2, 
                   label=f'Mean: {posterior_mean:.3f}')
        if posterior_mode is not None:
            ax1.axvline(posterior_mode, color='green', linestyle='--', linewidth=2,
                       label=f'Mode (MAP): {posterior_mode:.3f}')
        ax1.axvline(posterior_median, color='orange', linestyle=':', linewidth=2,
                   label=f'Median: {posterior_median:.3f}')
        
        ax1.set_xlabel('θ')
        ax1.set_ylabel('Density')
        ax1.set_title('Bayesian Point Estimates')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 손실함수에 따른 최적 추정량
        theta_true = 0.6
        theta_estimates = np.linspace(0, 1, 1000)
        
        # 제곱오차 손실
        squared_loss = [(theta_true - est)**2 for est in theta_estimates]
        # 절대오차 손실  
        absolute_loss = [abs(theta_true - est) for est in theta_estimates]
        # 0-1 손실 (근사)
        zero_one_loss = [1 if abs(theta_true - est) > 0.1 else 0 for est in theta_estimates]
        
        ax2.plot(theta_estimates, squared_loss, 'r-', label='Squared Loss')
        ax2.plot(theta_estimates, absolute_loss, 'g-', label='Absolute Loss')
        ax2.plot(theta_estimates, zero_one_loss, 'b-', label='0-1 Loss (approx)')
        
        ax2.axvline(theta_true, color='black', linestyle='--', alpha=0.7, label='True θ')
        ax2.axvline(posterior_mean, color='red', linestyle=':', alpha=0.7, label='Optimal for Squared')
        ax2.axvline(posterior_median, color='orange', linestyle=':', alpha=0.7, label='Optimal for Absolute')
        
        ax2.set_xlabel('Estimate')
        ax2.set_ylabel('Loss')
        ax2.set_title(f'Loss Functions (True θ = {theta_true})')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
    def credible_intervals_demo(self):
        """신용구간 시연"""
        print("\n=== 베이지안 신용구간 시연 ===")
        
        # 베타 분포 사용
        alpha, beta_param = 8, 4
        posterior = stats.beta(alpha, beta_param)
        
        # 다양한 신뢰수준의 신용구간
        confidence_levels = [0.5, 0.8, 0.9, 0.95, 0.99]
        
        print("등꼬리 신용구간 (Equal-tailed Credible Intervals):")
        for level in confidence_levels:
            alpha_tail = (1 - level) / 2
            lower = posterior.ppf(alpha_tail)
            upper = posterior.ppf(1 - alpha_tail)
            print(f"{level*100:4.0f}% CI: [{lower:.4f}, {upper:.4f}] (width: {upper-lower:.4f})")
        
        # HPD 구간 계산 (수치적)
        def hpd_interval(dist, alpha=0.05):
            """최고사후밀도구간 계산"""
            def interval_width(lower_tail):
                lower = dist.ppf(lower_tail)
                upper = dist.ppf(lower_tail + 1 - alpha)
                return upper - lower
            
            # 최적화로 최소 폭 찾기
            result = minimize(interval_width, 0, bounds=[(0, alpha)], method='L-BFGS-B')
            optimal_lower_tail = result.x[0]
            
            lower = dist.ppf(optimal_lower_tail)
            upper = dist.ppf(optimal_lower_tail + 1 - alpha)
            return lower, upper
        
        print("\n최고사후밀도구간 (HPD Intervals):")
        for level in confidence_levels:
            try:
                lower_hpd, upper_hpd = hpd_interval(posterior, 1-level)
                print(f"{level*100:4.0f}% HPD: [{lower_hpd:.4f}, {upper_hpd:.4f}] (width: {upper_hpd-lower_hpd:.4f})")
            except:
                print(f"{level*100:4.0f}% HPD: 계산 실패")
        
        # 시각화
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        x = np.linspace(0, 1, 1000)
        pdf_values = posterior.pdf(x)
        
        # 등꼬리 구간 시각화
        level = 0.95
        alpha_tail = (1 - level) / 2
        lower_et = posterior.ppf(alpha_tail)
        upper_et = posterior.ppf(1 - alpha_tail)
        
        ax1.plot(x, pdf_values, 'b-', linewidth=2, label='Posterior')
        
        # 신용구간 영역 채우기
        x_interval = x[(x >= lower_et) & (x <= upper_et)]
        pdf_interval = posterior.pdf(x_interval)
        ax1.fill_between(x_interval, pdf_interval, alpha=0.3, color='red', 
                        label=f'{level*100:.0f}% Equal-tailed CI')
        
        ax1.axvline(lower_et, color='red', linestyle='--', alpha=0.7)
        ax1.axvline(upper_et, color='red', linestyle='--', alpha=0.7)
        
        ax1.set_xlabel('θ')
        ax1.set_ylabel('Density')
        ax1.set_title('Equal-tailed Credible Interval')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # HPD 구간 시각화
        try:
            lower_hpd, upper_hpd = hpd_interval(posterior, 1-level)
            
            ax2.plot(x, pdf_values, 'b-', linewidth=2, label='Posterior')
            
            x_hpd = x[(x >= lower_hpd) & (x <= upper_hpd)]
            pdf_hpd = posterior.pdf(x_hpd)
            ax2.fill_between(x_hpd, pdf_hpd, alpha=0.3, color='green',
                            label=f'{level*100:.0f}% HPD Interval')
            
            ax2.axvline(lower_hpd, color='green', linestyle='--', alpha=0.7)
            ax2.axvline(upper_hpd, color='green', linestyle='--', alpha=0.7)
            
            ax2.set_xlabel('θ')
            ax2.set_ylabel('Density')
            ax2.set_title('Highest Posterior Density Interval')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        except:
            ax2.text(0.5, 0.5, 'HPD 계산 실패', ha='center', va='center', transform=ax2.transAxes)
        
        plt.tight_layout()
        plt.show()

class BayesianPrediction:
    """베이지안 예측을 구현하는 클래스"""
    
    def __init__(self):
        """초기화"""
        self.rng = np.random.RandomState(42)
        
    def posterior_predictive_demo(self):
        """사후 예측분포 시연"""
        print("\n=== 사후 예측분포 시연 ===")
        
        # 베타-이항 모델
        # 관측된 데이터
        n_observed = 10
        k_observed = 7
        
        # 사전분포
        alpha_prior, beta_prior = 2, 2
        
        # 사후분포
        alpha_post = alpha_prior + k_observed
        beta_post = beta_prior + n_observed - k_observed
        
        print(f"관측된 데이터: {k_observed}/{n_observed} 성공")
        print(f"사후분포: Beta({alpha_post}, {beta_post})")
        
        # 새로운 실험에 대한 예측 (n_new = 5)
        n_new = 5
        
        # 방법 1: 해석적 계산 (베타-이항 분포)
        # p(X*|D) = BetaBinomial(n_new, alpha_post, beta_post)
        from scipy.special import comb
        
        def beta_binomial_pmf(k, n, alpha, beta):
            """베타-이항 분포 PMF"""
            return (comb(n, k) * beta(k + alpha, n - k + beta) / beta(alpha, beta))
        
        k_values = np.arange(n_new + 1)
        analytical_pmf = [beta_binomial_pmf(k, n_new, alpha_post, beta_post) for k in k_values]
        
        # 방법 2: 몬테카를로 시뮬레이션
        n_simulations = 10000
        
        # Step 1: 사후분포에서 θ 샘플링
        theta_samples = self.rng.beta(alpha_post, beta_post, n_simulations)
        
        # Step 2: 각 θ에 대해 새로운 관측 시뮬레이션
        predictive_samples = []
        for theta in theta_samples:
            x_new = self.rng.binomial(n_new, theta)
            predictive_samples.append(x_new)
        
        predictive_samples = np.array(predictive_samples)
        
        # 시뮬레이션 PMF 계산
        simulation_pmf = []
        for k in k_values:
            simulation_pmf.append(np.mean(predictive_samples == k))
        
        print(f"\n새로운 실험 ({n_new}번 시행) 예측:")
        print("k    해석적    시뮬레이션")
        for k, anal, sim in zip(k_values, analytical_pmf, simulation_pmf):
            print(f"{k}    {anal:.4f}    {sim:.4f}")
        
        # 시각화
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # 사후분포
        x_theta = np.linspace(0, 1, 1000)
        posterior = stats.beta(alpha_post, beta_post)
        ax1.plot(x_theta, posterior.pdf(x_theta), 'b-', linewidth=2)
        ax1.set_xlabel('θ')
        ax1.set_ylabel('Density')
        ax1.set_title('Posterior Distribution')
        ax1.grid(True, alpha=0.3)
        
        # 사후 예측분포 비교
        width = 0.35
        x_pos = np.arange(len(k_values))
        
        ax2.bar(x_pos - width/2, analytical_pmf, width, label='Analytical', alpha=0.7)
        ax2.bar(x_pos + width/2, simulation_pmf, width, label='Simulation', alpha=0.7)
        ax2.set_xlabel('Number of Successes')
        ax2.set_ylabel('Probability')
        ax2.set_title('Posterior Predictive Distribution')
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(k_values)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 점 추정 vs 베이지안 예측 비교
        # 점 추정: θ̂ = 사후 평균 사용
        theta_point = alpha_post / (alpha_post + beta_post)
        point_pmf = [stats.binom.pmf(k, n_new, theta_point) for k in k_values]
        
        ax3.bar(x_pos - width/2, point_pmf, width, label='Point Estimate', alpha=0.7)
        ax3.bar(x_pos + width/2, analytical_pmf, width, label='Bayesian Prediction', alpha=0.7)
        ax3.set_xlabel('Number of Successes')
        ax3.set_ylabel('Probability')
        ax3.set_title('Point Estimate vs Bayesian Prediction')
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels(k_values)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 예측 구간
        # 95% 예측 구간 계산
        predictive_samples_sorted = np.sort(predictive_samples)
        lower_bound = predictive_samples_sorted[int(0.025 * n_simulations)]
        upper_bound = predictive_samples_sorted[int(0.975 * n_simulations)]
        
        ax4.hist(predictive_samples, bins=np.arange(n_new + 2) - 0.5, 
                density=True, alpha=0.7, edgecolor='black')
        ax4.axvline(lower_bound, color='red', linestyle='--', 
                   label=f'95% Prediction Interval: [{lower_bound}, {upper_bound}]')
        ax4.axvline(upper_bound, color='red', linestyle='--')
        ax4.set_xlabel('Number of Successes')
        ax4.set_ylabel('Probability')
        ax4.set_title('Posterior Predictive Distribution')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        print(f"\n95% 예측 구간: [{lower_bound}, {upper_bound}]")
        
    def model_checking_demo(self):
        """사후 예측 검사 시연"""
        print("\n=== 사후 예측 검사 시연 ===")
        
        # 실제 데이터 생성 (포아송 분포)
        true_lambda = 3.5
        n_obs = 50
        observed_data = self.rng.poisson(true_lambda, n_obs)
        
        print(f"관측된 데이터 개수: {n_obs}")
        print(f"표본 평균: {np.mean(observed_data):.3f}")
        print(f"표본 분산: {np.var(observed_data):.3f}")
        
        # 포아송 모델 적합
        # 사전분포: Gamma(1, 1) - 약정보적
        alpha_prior, beta_prior = 1, 1
        
        # 사후분포: Gamma(alpha_prior + sum(X), beta_prior + n)
        sum_x = np.sum(observed_data)
        alpha_post = alpha_prior + sum_x
        beta_post = beta_prior + n_obs
        
        print(f"\n포아송 모델:")
        print(f"사후분포: Gamma({alpha_post}, {beta_post})")
        print(f"사후 평균: {alpha_post/beta_post:.3f}")
        
        # 사후 예측 검사
        n_replications = 1000
        
        # Step 1: 사후분포에서 λ 샘플링
        lambda_samples = self.rng.gamma(alpha_post, 1/beta_post, n_replications)
        
        # Step 2: 각 λ에 대해 복제 데이터 생성
        replicated_data = []
        test_statistics = []
        
        for lam in lambda_samples:
            # 복제 데이터 생성
            rep_data = self.rng.poisson(lam, n_obs)
            replicated_data.append(rep_data)
            
            # 검정 통계량 계산 (평균과 분산의 비율)
            # 포아송 분포에서는 평균 = 분산이어야 함
            if np.var(rep_data) > 0:
                test_stat = np.mean(rep_data) / np.var(rep_data)
            else:
                test_stat = 1
            test_statistics.append(test_stat)
        
        # 관측된 데이터의 검정 통계량
        observed_test_stat = np.mean(observed_data) / np.var(observed_data) if np.var(observed_data) > 0 else 1
        
        # p-값 계산
        p_value = np.mean(np.array(test_statistics) >= observed_test_stat)
        
        print(f"\n사후 예측 검사:")
        print(f"검정 통계량 (평균/분산): {observed_test_stat:.3f}")
        print(f"사후 예측 p-값: {p_value:.3f}")
        
        if p_value < 0.05 or p_value > 0.95:
            print("모델이 데이터를 잘 설명하지 못할 수 있습니다.")
        else:
            print("모델이 데이터를 합리적으로 설명합니다.")
        
        # 시각화
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # 관측된 데이터 히스토그램
        ax1.hist(observed_data, bins=np.arange(max(observed_data) + 2) - 0.5, 
                density=True, alpha=0.7, edgecolor='black', label='Observed Data')
        ax1.set_xlabel('Value')
        ax1.set_ylabel('Probability')
        ax1.set_title('Observed Data Distribution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 사후분포
        x_lambda = np.linspace(0, 8, 1000)
        posterior_gamma = stats.gamma(alpha_post, scale=1/beta_post)
        ax2.plot(x_lambda, posterior_gamma.pdf(x_lambda), 'b-', linewidth=2)
        ax2.axvline(true_lambda, color='red', linestyle='--', label=f'True λ = {true_lambda}')
        ax2.axvline(alpha_post/beta_post, color='green', linestyle=':', 
                   label=f'Posterior mean = {alpha_post/beta_post:.3f}')
        ax2.set_xlabel('λ')
        ax2.set_ylabel('Density')
        ax2.set_title('Posterior Distribution')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 복제 데이터 예시
        rep_examples = replicated_data[:5]
        for i, rep_data in enumerate(rep_examples):
            ax3.hist(rep_data, bins=np.arange(max(max(observed_data), max(rep_data)) + 2) - 0.5,
                    density=True, alpha=0.3, label=f'Replication {i+1}')
        
        ax3.hist(observed_data, bins=np.arange(max(observed_data) + 2) - 0.5,
                density=True, alpha=0.8, edgecolor='black', linewidth=2, 
                color='red', label='Observed')
        ax3.set_xlabel('Value')
        ax3.set_ylabel('Probability')
        ax3.set_title('Observed vs Replicated Data')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 검정 통계량 분포
        ax4.hist(test_statistics, bins=50, density=True, alpha=0.7, 
                edgecolor='black', label='Replicated Statistics')
        ax4.axvline(observed_test_stat, color='red', linestyle='--', linewidth=2,
                   label=f'Observed = {observed_test_stat:.3f}')
        ax4.set_xlabel('Test Statistic (Mean/Variance)')
        ax4.set_ylabel('Density')
        ax4.set_title(f'Posterior Predictive Check (p-value = {p_value:.3f})')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

class BayesianComparison:
    """베이지안 모델 비교를 구현하는 클래스"""
    
    def __init__(self):
        """초기화"""
        self.rng = np.random.RandomState(42)
        
    def bayes_factor_demo(self):
        """베이즈 팩터 시연"""
        print("\n=== 베이즈 팩터를 이용한 모델 비교 ===")
        
        # 두 개의 경쟁 모델
        # Model 1: 동전이 공정함 (θ = 0.5)
        # Model 2: 동전이 공정하지 않음 (θ ~ Beta(1,1))
        
        # 관측된 데이터
        n_trials = 20
        n_heads = 14
        
        print(f"관측된 데이터: {n_heads}/{n_trials} 앞면")
        
        # Model 1: θ = 0.5 (점 가설)
        likelihood_M1 = stats.binom.pmf(n_heads, n_trials, 0.5)
        marginal_likelihood_M1 = likelihood_M1  # 사전확률이 점질량이므로
        
        # Model 2: θ ~ Beta(1,1) = Uniform(0,1)
        # 주변우도 계산: p(D|M2) = B(n_heads+1, n_trials-n_heads+1) / B(1,1) * C(n,k)
        from scipy.special import comb
        marginal_likelihood_M2 = (beta(n_heads + 1, n_trials - n_heads + 1) / 
                                  beta(1, 1) * comb(n_trials, n_heads))
        
        # 베이즈 팩터 계산
        bayes_factor_21 = marginal_likelihood_M2 / marginal_likelihood_M1
        bayes_factor_12 = 1 / bayes_factor_21
        
        print(f"\n주변우도:")
        print(f"Model 1 (θ=0.5): {marginal_likelihood_M1:.6f}")
        print(f"Model 2 (θ~Uniform): {marginal_likelihood_M2:.6f}")
        
        print(f"\n베이즈 팩터:")
        print(f"BF₂₁ = {bayes_factor_21:.3f}")
        print(f"BF₁₂ = {bayes_factor_12:.3f}")
        
        # 베이즈 팩터 해석
        if bayes_factor_12 > 10:
            interpretation = "Model 1에 대한 강한 증거"
        elif bayes_factor_12 > 3:
            interpretation = "Model 1에 대한 적당한 증거"
        elif bayes_factor_12 > 1:
            interpretation = "Model 1에 대한 약한 증거"
        elif bayes_factor_21 > 10:
            interpretation = "Model 2에 대한 강한 증거"
        elif bayes_factor_21 > 3:
            interpretation = "Model 2에 대한 적당한 증거"
        elif bayes_factor_21 > 1:
            interpretation = "Model 2에 대한 약한 증거"
        else:
            interpretation = "증거 불충분"
        
        print(f"해석: {interpretation}")
        
        # 다양한 관측값에 대한 베이즈 팩터 계산
        k_values = np.arange(0, n_trials + 1)
        bf_values = []
        
        for k in k_values:
            lh_m1 = stats.binom.pmf(k, n_trials, 0.5)
            lh_m2 = beta(k + 1, n_trials - k + 1) / beta(1, 1) * comb(n_trials, k)
            bf = lh_m2 / lh_m1
            bf_values.append(bf)
        
        # 시각화
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # Model 1: 점 가설
        ax1.axvline(0.5, color='blue', linewidth=5, alpha=0.7, label='θ = 0.5')
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        ax1.set_xlabel('θ')
        ax1.set_ylabel('Prior Density')
        ax1.set_title('Model 1: Point Hypothesis')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Model 2: 연속 사전분포
        x_theta = np.linspace(0, 1, 1000)
        prior_uniform = np.ones_like(x_theta)
        posterior_beta = stats.beta(n_heads + 1, n_trials - n_heads + 1)
        
        ax2.plot(x_theta, prior_uniform, 'b-', linewidth=2, label='Prior: Uniform')
        ax2.plot(x_theta, posterior_beta.pdf(x_theta), 'r-', linewidth=2, label='Posterior: Beta')
        ax2.axvline(0.5, color='green', linestyle='--', alpha=0.7, label='θ = 0.5')
        ax2.set_xlabel('θ')
        ax2.set_ylabel('Density')
        ax2.set_title('Model 2: Continuous Prior')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 베이즈 팩터 vs 관측값
        ax3.plot(k_values, bf_values, 'bo-', linewidth=2, markersize=4)
        ax3.axhline(1, color='red', linestyle='--', alpha=0.7, label='BF = 1 (equal evidence)')
        ax3.axhline(3, color='orange', linestyle=':', alpha=0.7, label='BF = 3 (moderate)')
        ax3.axhline(10, color='green', linestyle=':', alpha=0.7, label='BF = 10 (strong)')
        ax3.axvline(n_heads, color='purple', linestyle='-', alpha=0.7, 
                   label=f'Observed k = {n_heads}')
        ax3.set_xlabel('Number of Heads (k)')
        ax3.set_ylabel('Bayes Factor (M2/M1)')
        ax3.set_title('Bayes Factor vs Observations')
        ax3.set_yscale('log')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 사후 확률 (동일한 사전확률 가정)
        prior_M1 = prior_M2 = 0.5
        
        post_M1_values = []
        post_M2_values = []
        
        for k in k_values:
            lh_m1 = stats.binom.pmf(k, n_trials, 0.5)
            lh_m2 = beta(k + 1, n_trials - k + 1) / beta(1, 1) * comb(n_trials, k)
            
            marginal = lh_m1 * prior_M1 + lh_m2 * prior_M2
            post_m1 = (lh_m1 * prior_M1) / marginal
            post_m2 = (lh_m2 * prior_M2) / marginal
            
            post_M1_values.append(post_m1)
            post_M2_values.append(post_m2)
        
        ax4.plot(k_values, post_M1_values, 'b-', linewidth=2, label='P(M1|data)')
        ax4.plot(k_values, post_M2_values, 'r-', linewidth=2, label='P(M2|data)')
        ax4.axvline(n_heads, color='purple', linestyle='--', alpha=0.7, 
                   label=f'Observed k = {n_heads}')
        ax4.set_xlabel('Number of Heads (k)')
        ax4.set_ylabel('Posterior Probability')
        ax4.set_title('Model Posterior Probabilities')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # 관측된 데이터에서의 사후확률
        lh_m1_obs = stats.binom.pmf(n_heads, n_trials, 0.5)
        lh_m2_obs = marginal_likelihood_M2
        marginal_obs = lh_m1_obs * prior_M1 + lh_m2_obs * prior_M2
        
        post_M1_obs = (lh_m1_obs * prior_M1) / marginal_obs
        post_M2_obs = (lh_m2_obs * prior_M2) / marginal_obs
        
        print(f"\n관측된 데이터에서의 모델 사후확률:")
        print(f"P(M1|data) = {post_M1_obs:.4f}")
        print(f"P(M2|data) = {post_M2_obs:.4f}")

def main():
    """메인 실행 함수"""
    print("Day 16: 베이지안 추론 기초 실습")
    print("=" * 50)
    
    # 1. 베이지안 기초
    basics = BayesianBasics()
    basics.prior_to_posterior_demo()
    basics.conjugate_families_demo()
    
    # 2. 베이지안 추정
    estimation = BayesianEstimation()
    estimation.point_estimation_comparison()
    estimation.credible_intervals_demo()
    
    # 3. 베이지안 예측
    prediction = BayesianPrediction()
    prediction.posterior_predictive_demo()
    prediction.model_checking_demo()
    
    # 4. 모델 비교
    comparison = BayesianComparison()
    comparison.bayes_factor_demo()
    
    print("\n" + "=" * 50)
    print("Day 16 실습 완료!")
    print("베이지안 추론의 핵심 개념들을 실습을 통해 학습했습니다:")
    print("- 사전분포와 사후분포의 관계")
    print("- 켤합 분포족의 활용")
    print("- 베이지안 점추정과 구간추정")
    print("- 사후 예측분포와 모델 검증")
    print("- 베이즈 팩터를 이용한 모델 비교")
    print("다음은 Day 17: 가설 검정과 p-값입니다.")

if __name__ == "__main__":
    main()