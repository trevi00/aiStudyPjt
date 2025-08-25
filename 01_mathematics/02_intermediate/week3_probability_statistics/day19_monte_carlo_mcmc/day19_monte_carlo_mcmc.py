#!/usr/bin/env python3
"""
Day 19 실습: 몬테카를로 방법과 MCMC (Markov Chain Monte Carlo)
몬테카를로 시뮬레이션, 메트로폴리스-헤이스팅스, 깁스 샘플링을 포함한 포괄적 실습
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import multivariate_normal, gamma, beta, norm
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.figsize'] = (12, 8)

class BasicMonteCarlo:
    """기본 몬테카를로 방법들"""
    
    @staticmethod
    def estimate_pi(n_samples=10000):
        """원주율 추정 - 단위원 내부 점의 비율"""
        x = np.random.uniform(-1, 1, n_samples)
        y = np.random.uniform(-1, 1, n_samples)
        inside_circle = (x**2 + y**2) <= 1
        pi_estimate = 4 * np.mean(inside_circle)
        
        return pi_estimate, x, y, inside_circle
    
    @staticmethod
    def numerical_integration(func, a, b, n_samples=10000):
        """몬테카를로 수치적분"""
        x = np.random.uniform(a, b, n_samples)
        y = func(x)
        integral = (b - a) * np.mean(y)
        std_error = (b - a) * np.std(y) / np.sqrt(n_samples)
        
        return integral, std_error
    
    @staticmethod
    def inverse_transform_sampling():
        """역변환 방법으로 지수분포 생성"""
        u = np.random.uniform(0, 1, 1000)
        lambda_param = 2.0
        x = -np.log(1 - u) / lambda_param
        
        return x, lambda_param
    
    @staticmethod
    def rejection_sampling(n_samples=1000):
        """기각 샘플링으로 베타분포 생성"""
        alpha, beta_param = 2, 5
        M = 2.5  # 상한
        
        samples = []
        n_trials = 0
        
        while len(samples) < n_samples:
            # 제안분포에서 샘플링 (uniform)
            x = np.random.uniform(0, 1)
            y = np.random.uniform(0, M)
            
            # 목표 함수값 계산
            target_value = stats.beta.pdf(x, alpha, beta_param)
            
            n_trials += 1
            if y <= target_value:
                samples.append(x)
        
        acceptance_rate = len(samples) / n_trials
        return np.array(samples), acceptance_rate, alpha, beta_param

class MetropolisHastings:
    """메트로폴리스-헤이스팅스 알고리즘"""
    
    def __init__(self, log_target, proposal_std=1.0):
        self.log_target = log_target
        self.proposal_std = proposal_std
        self.samples = []
        self.acceptance_rate = 0
    
    def sample(self, n_samples, initial_value, burn_in=1000):
        """MCMC 샘플링 실행"""
        all_samples = []
        current = initial_value
        n_accepted = 0
        
        total_iterations = n_samples + burn_in
        
        for i in range(total_iterations):
            # 제안 생성
            if np.isscalar(current):
                proposal = np.random.normal(current, self.proposal_std)
            else:
                proposal = np.random.multivariate_normal(
                    current, self.proposal_std**2 * np.eye(len(current))
                )
            
            # 채택 확률 계산
            try:
                log_alpha = self.log_target(proposal) - self.log_target(current)
                alpha = min(1, np.exp(log_alpha))
            except:
                alpha = 0
            
            # 채택/기각 결정
            if np.random.rand() < alpha:
                current = proposal
                n_accepted += 1
            
            all_samples.append(current)
        
        self.acceptance_rate = n_accepted / total_iterations
        self.samples = np.array(all_samples[burn_in:])
        
        return self.samples, self.acceptance_rate

class GibbsSampler:
    """깁스 샘플링 알고리즘"""
    
    def __init__(self, conditional_samplers):
        self.conditional_samplers = conditional_samplers
        self.samples = None
    
    def sample(self, n_samples, initial_values, burn_in=1000):
        """깁스 샘플링 실행"""
        n_vars = len(initial_values)
        all_samples = np.zeros((n_samples + burn_in, n_vars))
        current = np.array(initial_values)
        
        for i in range(n_samples + burn_in):
            for j in range(n_vars):
                current[j] = self.conditional_samplers[j](current)
            
            all_samples[i] = current.copy()
        
        self.samples = all_samples[burn_in:]
        return self.samples

class MCMCDiagnostics:
    """MCMC 수렴 진단 도구들"""
    
    @staticmethod
    def autocorrelation(x, max_lag=50):
        """자기상관함수 계산"""
        n = len(x)
        x_centered = x - np.mean(x)
        
        autocorr = np.zeros(max_lag + 1)
        for lag in range(max_lag + 1):
            if lag < n:
                autocorr[lag] = np.mean(x_centered[:-lag or None] * x_centered[lag:]) / np.var(x)
        
        return autocorr
    
    @staticmethod
    def effective_sample_size(x, max_lag=None):
        """유효 표본크기 (ESS) 계산"""
        if max_lag is None:
            max_lag = min(len(x) // 4, 200)
        
        autocorr = MCMCDiagnostics.autocorrelation(x, max_lag)
        
        # 첫 번째 음수가 나타나는 지점 찾기
        negative_idx = np.where(autocorr < 0)[0]
        if len(negative_idx) > 0:
            cutoff = negative_idx[0]
        else:
            cutoff = len(autocorr)
        
        # ESS 계산
        tau = 1 + 2 * np.sum(autocorr[1:cutoff])
        ess = len(x) / tau
        
        return ess, tau
    
    @staticmethod
    def gelman_rubin_statistic(chains):
        """겔만-루빈 통계량 (R-hat) 계산"""
        m, n = chains.shape  # m개 체인, n개 표본
        
        # 체인별 평균과 전체 평균
        chain_means = np.mean(chains, axis=1)
        overall_mean = np.mean(chain_means)
        
        # 체인 내 분산 (W)
        W = np.mean(np.var(chains, axis=1, ddof=1))
        
        # 체인 간 분산 (B)
        B = n * np.var(chain_means, ddof=1)
        
        # 분산 추정량
        var_plus = ((n - 1) / n) * W + (1 / n) * B
        
        # R-hat 계산
        R_hat = np.sqrt(var_plus / W)
        
        return R_hat, W, B

class BayesianExamples:
    """베이지안 추론 실습 예제들"""
    
    @staticmethod
    def bayesian_linear_regression(X, y, n_samples=5000):
        """베이지안 선형회귀"""
        n, p = X.shape
        
        # 사전분포 설정
        beta_prior_mean = np.zeros(p)
        beta_prior_cov = 10 * np.eye(p)
        sigma_prior_a = 1
        sigma_prior_b = 1
        
        def log_posterior(params):
            """로그 사후확률 계산"""
            beta = params[:-1]
            log_sigma = params[-1]
            sigma = np.exp(log_sigma)
            
            # 우도
            y_pred = X @ beta
            log_likelihood = -n/2 * np.log(2*np.pi) - n * log_sigma - \
                           np.sum((y - y_pred)**2) / (2 * sigma**2)
            
            # 사전분포
            log_prior_beta = -0.5 * (beta - beta_prior_mean).T @ \
                           np.linalg.inv(beta_prior_cov) @ (beta - beta_prior_mean)
            log_prior_sigma = (sigma_prior_a - 1) * log_sigma - sigma_prior_b / sigma
            
            return log_likelihood + log_prior_beta + log_prior_sigma
        
        # MCMC 샘플링
        mh = MetropolisHastings(log_posterior, proposal_std=0.1)
        initial_params = np.concatenate([np.zeros(p), [0]])  # log_sigma = 0 -> sigma = 1
        
        samples, acceptance_rate = mh.sample(n_samples, initial_params, burn_in=1000)
        
        return samples, acceptance_rate
    
    @staticmethod
    def bivariate_normal_gibbs(mu, Sigma, n_samples=5000):
        """이변량 정규분포에서 깁스 샘플링"""
        mu1, mu2 = mu
        sigma11, sigma12, sigma22 = Sigma[0,0], Sigma[0,1], Sigma[1,1]
        
        def sample_x1_given_x2(state):
            """x2가 주어졌을 때 x1의 조건부 분포에서 샘플링"""
            x2 = state[1]
            # 조건부 평균과 분산
            cond_mean = mu1 + sigma12/sigma22 * (x2 - mu2)
            cond_var = sigma11 - sigma12**2/sigma22
            return np.random.normal(cond_mean, np.sqrt(cond_var))
        
        def sample_x2_given_x1(state):
            """x1이 주어졌을 때 x2의 조건부 분포에서 샘플링"""
            x1 = state[0]
            # 조건부 평균과 분산
            cond_mean = mu2 + sigma12/sigma11 * (x1 - mu1)
            cond_var = sigma22 - sigma12**2/sigma11
            return np.random.normal(cond_mean, np.sqrt(cond_var))
        
        gibbs = GibbsSampler([sample_x1_given_x2, sample_x2_given_x1])
        samples = gibbs.sample(n_samples, [0, 0], burn_in=1000)
        
        return samples

def demonstrate_basic_monte_carlo():
    """기본 몬테카를로 방법들 시연"""
    print("=== 기본 몬테카를로 방법들 ===\n")
    
    # 1. 원주율 추정
    pi_est, x, y, inside = BasicMonteCarlo.estimate_pi(10000)
    print(f"1. 원주율 추정: {pi_est:.6f} (실제값: {np.pi:.6f}, 오차: {abs(pi_est - np.pi):.6f})")
    
    # 2. 수치적분
    func = lambda x: x**2
    integral, error = BasicMonteCarlo.numerical_integration(func, 0, 2, 10000)
    exact = 8/3
    print(f"2. ∫₀² x² dx 추정: {integral:.6f} ± {error:.6f} (실제값: {exact:.6f})")
    
    # 3. 역변환 샘플링
    exp_samples, lambda_param = BasicMonteCarlo.inverse_transform_sampling()
    print(f"3. 지수분포 샘플 평균: {np.mean(exp_samples):.4f} (이론값: {1/lambda_param:.4f})")
    
    # 4. 기각 샘플링
    beta_samples, acc_rate, alpha, beta_p = BasicMonteCarlo.rejection_sampling(1000)
    print(f"4. 기각 샘플링 채택률: {acc_rate:.4f}")
    print(f"   베타분포 샘플 평균: {np.mean(beta_samples):.4f} (이론값: {alpha/(alpha+beta_p):.4f})")
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 원주율 추정 시각화
    axes[0,0].scatter(x[inside], y[inside], c='red', s=1, alpha=0.6, label='Inside')
    axes[0,0].scatter(x[~inside], y[~inside], c='blue', s=1, alpha=0.6, label='Outside')
    circle = plt.Circle((0, 0), 1, fill=False, color='black', linewidth=2)
    axes[0,0].add_patch(circle)
    axes[0,0].set_xlim(-1.1, 1.1)
    axes[0,0].set_ylim(-1.1, 1.1)
    axes[0,0].set_aspect('equal')
    axes[0,0].set_title(f'원주율 추정: π ≈ {pi_est:.4f}')
    axes[0,0].legend()
    
    # 수치적분 시각화
    x_plot = np.linspace(0, 2, 100)
    y_plot = x_plot**2
    axes[0,1].plot(x_plot, y_plot, 'b-', linewidth=2, label='f(x) = x²')
    axes[0,1].fill_between(x_plot, y_plot, alpha=0.3)
    axes[0,1].set_title(f'수치적분: ∫₀² x² dx ≈ {integral:.4f}')
    axes[0,1].set_xlabel('x')
    axes[0,1].set_ylabel('f(x)')
    axes[0,1].legend()
    
    # 역변환 샘플링 - 지수분포
    axes[1,0].hist(exp_samples, bins=50, density=True, alpha=0.7, color='skyblue', label='샘플')
    x_exp = np.linspace(0, 4, 100)
    y_exp = lambda_param * np.exp(-lambda_param * x_exp)
    axes[1,0].plot(x_exp, y_exp, 'r-', linewidth=2, label=f'이론 PDF (λ={lambda_param})')
    axes[1,0].set_title('역변환 방법: 지수분포')
    axes[1,0].set_xlabel('x')
    axes[1,0].set_ylabel('Density')
    axes[1,0].legend()
    
    # 기각 샘플링 - 베타분포
    axes[1,1].hist(beta_samples, bins=50, density=True, alpha=0.7, color='lightgreen', label='샘플')
    x_beta = np.linspace(0, 1, 100)
    y_beta = stats.beta.pdf(x_beta, alpha, beta_p)
    axes[1,1].plot(x_beta, y_beta, 'r-', linewidth=2, label=f'이론 PDF (α={alpha}, β={beta_p})')
    axes[1,1].set_title(f'기각 샘플링: 베타분포 (채택률: {acc_rate:.3f})')
    axes[1,1].set_xlabel('x')
    axes[1,1].set_ylabel('Density')
    axes[1,1].legend()
    
    plt.tight_layout()
    plt.show()

def demonstrate_metropolis_hastings():
    """메트로폴리스-헤이스팅스 알고리즘 시연"""
    print("\n=== 메트로폴리스-헤이스팅스 알고리즘 ===\n")
    
    # 목표분포: 혼합 정규분포
    def log_target(x):
        """로그 목표분포 (혼합 정규분포)"""
        return np.log(0.3 * norm.pdf(x, -2, 0.5) + 0.7 * norm.pdf(x, 1, 1))
    
    # 여러 제안분포 표준편차로 실험
    std_values = [0.1, 0.5, 1.0, 3.0]
    results = {}
    
    for std in std_values:
        mh = MetropolisHastings(log_target, proposal_std=std)
        samples, acc_rate = mh.sample(5000, initial_value=0, burn_in=1000)
        results[std] = (samples, acc_rate)
        print(f"제안분포 표준편차 {std}: 채택률 {acc_rate:.3f}")
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()
    
    x_true = np.linspace(-5, 4, 1000)
    y_true = 0.3 * norm.pdf(x_true, -2, 0.5) + 0.7 * norm.pdf(x_true, 1, 1)
    
    for i, std in enumerate(std_values):
        samples, acc_rate = results[std]
        
        # 히스토그램과 이론분포 비교
        axes[i].hist(samples, bins=50, density=True, alpha=0.7, 
                    color=f'C{i}', label=f'MCMC 샘플')
        axes[i].plot(x_true, y_true, 'k-', linewidth=2, label='목표분포')
        axes[i].set_title(f'σ = {std}, 채택률 = {acc_rate:.3f}')
        axes[i].set_xlabel('x')
        axes[i].set_ylabel('Density')
        axes[i].legend()
    
    plt.suptitle('메트로폴리스-헤이스팅스: 제안분포 표준편차의 영향', fontsize=16)
    plt.tight_layout()
    plt.show()
    
    # 트레이스 플롯
    best_std = 1.0  # 적절한 채택률을 가진 경우
    samples, _ = results[best_std]
    
    plt.figure(figsize=(15, 8))
    
    plt.subplot(2, 2, 1)
    plt.plot(samples[:1000])
    plt.title('트레이스 플롯 (첫 1000개 샘플)')
    plt.xlabel('Iteration')
    plt.ylabel('Value')
    
    plt.subplot(2, 2, 2)
    autocorr = MCMCDiagnostics.autocorrelation(samples, max_lag=100)
    plt.plot(autocorr)
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.5)
    plt.title('자기상관함수')
    plt.xlabel('Lag')
    plt.ylabel('Autocorrelation')
    
    plt.subplot(2, 2, 3)
    running_mean = np.cumsum(samples) / np.arange(1, len(samples) + 1)
    plt.plot(running_mean)
    true_mean = -2 * 0.3 + 1 * 0.7
    plt.axhline(y=true_mean, color='r', linestyle='--', label=f'이론 평균: {true_mean:.3f}')
    plt.title('러닝 평균')
    plt.xlabel('Iteration')
    plt.ylabel('Cumulative Mean')
    plt.legend()
    
    plt.subplot(2, 2, 4)
    ess, tau = MCMCDiagnostics.effective_sample_size(samples)
    plt.hist(samples, bins=50, density=True, alpha=0.7, color='lightblue')
    plt.plot(x_true, y_true, 'k-', linewidth=2)
    plt.title(f'최종 분포 (ESS: {ess:.1f})')
    plt.xlabel('x')
    plt.ylabel('Density')
    
    plt.tight_layout()
    plt.show()
    
    print(f"유효 표본크기 (ESS): {ess:.1f}")
    print(f"자기상관 시간 (τ): {tau:.2f}")

def demonstrate_gibbs_sampling():
    """깁스 샘플링 시연"""
    print("\n=== 깁스 샘플링 ===\n")
    
    # 이변량 정규분포 설정
    mu = np.array([1, -1])
    correlation = 0.8
    Sigma = np.array([[1, correlation], [correlation, 1]])
    
    print(f"목표분포: 이변량 정규분포")
    print(f"평균: {mu}")
    print(f"공분산 행렬:\n{Sigma}")
    
    # 깁스 샘플링
    gibbs_samples = BayesianExamples.bivariate_normal_gibbs(mu, Sigma, n_samples=5000)
    
    # 직접 샘플링 (비교용)
    direct_samples = np.random.multivariate_normal(mu, Sigma, 5000)
    
    # 통계 비교
    gibbs_mean = np.mean(gibbs_samples, axis=0)
    gibbs_cov = np.cov(gibbs_samples.T)
    direct_mean = np.mean(direct_samples, axis=0)
    direct_cov = np.cov(direct_samples.T)
    
    print(f"\n깁스 샘플링 결과:")
    print(f"평균: {gibbs_mean}")
    print(f"공분산:\n{gibbs_cov}")
    
    print(f"\n직접 샘플링 결과:")
    print(f"평균: {direct_mean}")
    print(f"공분산:\n{direct_cov}")
    
    # 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 트레이스 플롯
    axes[0,0].plot(gibbs_samples[:1000, 0])
    axes[0,0].set_title('X₁ 트레이스 플롯')
    axes[0,0].set_xlabel('Iteration')
    axes[0,0].set_ylabel('X₁')
    
    axes[0,1].plot(gibbs_samples[:1000, 1])
    axes[0,1].set_title('X₂ 트레이스 플롯')
    axes[0,1].set_xlabel('Iteration')
    axes[0,1].set_ylabel('X₂')
    
    # 결합분포 비교
    axes[0,2].scatter(gibbs_samples[::10, 0], gibbs_samples[::10, 1], 
                     alpha=0.6, s=20, label='깁스 샘플링')
    axes[0,2].scatter(direct_samples[::10, 0], direct_samples[::10, 1], 
                     alpha=0.6, s=20, label='직접 샘플링')
    axes[0,2].set_title('결합분포 비교')
    axes[0,2].set_xlabel('X₁')
    axes[0,2].set_ylabel('X₂')
    axes[0,2].legend()
    axes[0,2].axis('equal')
    
    # 주변분포 비교
    axes[1,0].hist(gibbs_samples[:, 0], bins=50, density=True, alpha=0.7, 
                  label='깁스 샘플링', color='blue')
    axes[1,0].hist(direct_samples[:, 0], bins=50, density=True, alpha=0.7, 
                  label='직접 샘플링', color='red')
    x_range = np.linspace(-3, 5, 100)
    axes[1,0].plot(x_range, norm.pdf(x_range, mu[0], np.sqrt(Sigma[0,0])), 
                  'k-', linewidth=2, label='이론분포')
    axes[1,0].set_title('X₁ 주변분포')
    axes[1,0].set_xlabel('X₁')
    axes[1,0].set_ylabel('Density')
    axes[1,0].legend()
    
    axes[1,1].hist(gibbs_samples[:, 1], bins=50, density=True, alpha=0.7, 
                  label='깁스 샘플링', color='blue')
    axes[1,1].hist(direct_samples[:, 1], bins=50, density=True, alpha=0.7, 
                  label='직접 샘플링', color='red')
    y_range = np.linspace(-5, 3, 100)
    axes[1,1].plot(y_range, norm.pdf(y_range, mu[1], np.sqrt(Sigma[1,1])), 
                  'k-', linewidth=2, label='이론분포')
    axes[1,1].set_title('X₂ 주변분포')
    axes[1,1].set_xlabel('X₂')
    axes[1,1].set_ylabel('Density')
    axes[1,1].legend()
    
    # 자기상관함수
    autocorr_x1 = MCMCDiagnostics.autocorrelation(gibbs_samples[:, 0], max_lag=100)
    autocorr_x2 = MCMCDiagnostics.autocorrelation(gibbs_samples[:, 1], max_lag=100)
    
    axes[1,2].plot(autocorr_x1, label='X₁', color='blue')
    axes[1,2].plot(autocorr_x2, label='X₂', color='red')
    axes[1,2].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    axes[1,2].set_title('자기상관함수')
    axes[1,2].set_xlabel('Lag')
    axes[1,2].set_ylabel('Autocorrelation')
    axes[1,2].legend()
    
    plt.tight_layout()
    plt.show()
    
    # ESS 계산
    ess_x1, _ = MCMCDiagnostics.effective_sample_size(gibbs_samples[:, 0])
    ess_x2, _ = MCMCDiagnostics.effective_sample_size(gibbs_samples[:, 1])
    
    print(f"\n유효 표본크기:")
    print(f"X₁: {ess_x1:.1f}")
    print(f"X₂: {ess_x2:.1f}")

def demonstrate_convergence_diagnostics():
    """MCMC 수렴 진단 시연"""
    print("\n=== MCMC 수렴 진단 ===\n")
    
    # 목표분포: 정규분포
    def log_target(x):
        return -0.5 * x**2  # N(0,1)의 로그 PDF (상수 제외)
    
    # 여러 체인 실행 (다른 시작값)
    n_chains = 4
    n_samples = 2000
    initial_values = [-3, -1, 1, 3]
    
    chains = np.zeros((n_chains, n_samples))
    acceptance_rates = []
    
    for i in range(n_chains):
        mh = MetropolisHastings(log_target, proposal_std=1.0)
        samples, acc_rate = mh.sample(n_samples, initial_values[i], burn_in=500)
        chains[i] = samples
        acceptance_rates.append(acc_rate)
        print(f"체인 {i+1}: 초기값 {initial_values[i]}, 채택률 {acc_rate:.3f}")
    
    # R-hat 계산
    R_hat, W, B = MCMCDiagnostics.gelman_rubin_statistic(chains)
    print(f"\n겔만-루빈 통계량 (R̂): {R_hat:.4f}")
    print(f"체인 내 분산 (W): {W:.4f}")
    print(f"체인 간 분산 (B): {B:.4f}")
    
    if R_hat < 1.1:
        print("✓ 수렴 기준 만족 (R̂ < 1.1)")
    else:
        print("✗ 수렴 기준 불만족 (R̂ ≥ 1.1)")
    
    # 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 트레이스 플롯 (모든 체인)
    colors = ['blue', 'red', 'green', 'orange']
    for i in range(n_chains):
        axes[0,0].plot(chains[i], color=colors[i], alpha=0.7, label=f'체인 {i+1}')
    axes[0,0].set_title('트레이스 플롯 (모든 체인)')
    axes[0,0].set_xlabel('Iteration')
    axes[0,0].set_ylabel('Value')
    axes[0,0].legend()
    
    # 러닝 평균
    for i in range(n_chains):
        running_mean = np.cumsum(chains[i]) / np.arange(1, len(chains[i]) + 1)
        axes[0,1].plot(running_mean, color=colors[i], alpha=0.7, label=f'체인 {i+1}')
    axes[0,1].axhline(y=0, color='k', linestyle='--', alpha=0.5, label='이론 평균')
    axes[0,1].set_title('러닝 평균')
    axes[0,1].set_xlabel('Iteration')
    axes[0,1].set_ylabel('Cumulative Mean')
    axes[0,1].legend()
    
    # R-hat의 시간 경과
    window_size = 100
    r_hat_evolution = []
    windows = []
    
    for end in range(window_size, n_samples, 50):
        window_chains = chains[:, :end]
        r_hat_window, _, _ = MCMCDiagnostics.gelman_rubin_statistic(window_chains)
        r_hat_evolution.append(r_hat_window)
        windows.append(end)
    
    axes[0,2].plot(windows, r_hat_evolution, 'b-', linewidth=2)
    axes[0,2].axhline(y=1.1, color='r', linestyle='--', alpha=0.7, label='수렴 기준')
    axes[0,2].axhline(y=1.0, color='g', linestyle='-', alpha=0.7, label='완전 수렴')
    axes[0,2].set_title('R̂ 시간 경과')
    axes[0,2].set_xlabel('Iteration')
    axes[0,2].set_ylabel('R̂')
    axes[0,2].legend()
    axes[0,2].set_ylim(0.95, max(2.0, max(r_hat_evolution) * 1.1))
    
    # 자기상관함수 (대표 체인)
    autocorr = MCMCDiagnostics.autocorrelation(chains[0], max_lag=100)
    axes[1,0].plot(autocorr, 'b-', linewidth=2)
    axes[1,0].axhline(y=0, color='r', linestyle='--', alpha=0.5)
    axes[1,0].axhline(y=0.1, color='orange', linestyle='--', alpha=0.5, label='경계선 (0.1)')
    axes[1,0].set_title('자기상관함수 (체인 1)')
    axes[1,0].set_xlabel('Lag')
    axes[1,0].set_ylabel('Autocorrelation')
    axes[1,0].legend()
    
    # 유효 표본크기
    ess_values = []
    for i in range(n_chains):
        ess, _ = MCMCDiagnostics.effective_sample_size(chains[i])
        ess_values.append(ess)
    
    axes[1,1].bar(range(1, n_chains+1), ess_values, color=colors)
    axes[1,1].axhline(y=n_samples, color='k', linestyle='--', alpha=0.5, label='총 샘플수')
    axes[1,1].set_title('유효 표본크기 (ESS)')
    axes[1,1].set_xlabel('체인')
    axes[1,1].set_ylabel('ESS')
    axes[1,1].legend()
    
    # 최종 분포 (모든 체인 합쳐서)
    all_samples = chains.flatten()
    axes[1,2].hist(all_samples, bins=50, density=True, alpha=0.7, color='lightblue', label='MCMC 샘플')
    x_range = np.linspace(-4, 4, 100)
    axes[1,2].plot(x_range, norm.pdf(x_range, 0, 1), 'k-', linewidth=2, label='이론분포')
    axes[1,2].set_title('최종 분포')
    axes[1,2].set_xlabel('x')
    axes[1,2].set_ylabel('Density')
    axes[1,2].legend()
    
    plt.tight_layout()
    plt.show()
    
    # 수치적 요약
    print(f"\n유효 표본크기:")
    for i, ess in enumerate(ess_values):
        print(f"체인 {i+1}: {ess:.1f} ({ess/n_samples*100:.1f}%)")
    
    total_ess = sum(ess_values)
    print(f"전체 유효 표본크기: {total_ess:.1f}")

def demonstrate_bayesian_regression():
    """베이지안 선형회귀 실습"""
    print("\n=== 베이지안 선형회귀 ===\n")
    
    # 데이터 생성
    np.random.seed(42)
    n = 50
    true_beta = np.array([2, -1, 0.5])  # 절편, 기울기들
    true_sigma = 0.5
    
    X = np.column_stack([np.ones(n), np.random.randn(n), np.random.randn(n)])
    y = X @ true_beta + np.random.normal(0, true_sigma, n)
    
    print(f"데이터: {n}개 관측값, {X.shape[1]}개 회귀계수")
    print(f"참 회귀계수: {true_beta}")
    print(f"참 오차 표준편차: {true_sigma}")
    
    # 베이지안 회귀 실행
    samples, acceptance_rate = BayesianExamples.bayesian_linear_regression(X, y, n_samples=5000)
    print(f"\nMCMC 샘플링 완료 (채택률: {acceptance_rate:.3f})")
    
    # 결과 분석
    beta_samples = samples[:, :-1]  # 회귀계수들
    sigma_samples = np.exp(samples[:, -1])  # 오차 표준편차
    
    # 사후 통계
    beta_mean = np.mean(beta_samples, axis=0)
    beta_std = np.std(beta_samples, axis=0)
    sigma_mean = np.mean(sigma_samples)
    sigma_std = np.std(sigma_samples)
    
    print(f"\n사후 추정:")
    for i, (true_val, est_mean, est_std) in enumerate(zip(true_beta, beta_mean, beta_std)):
        print(f"β_{i}: {est_mean:.3f} ± {est_std:.3f} (참값: {true_val:.3f})")
    print(f"σ: {sigma_mean:.3f} ± {sigma_std:.3f} (참값: {true_sigma:.3f})")
    
    # 신뢰구간
    beta_quantiles = np.percentile(beta_samples, [2.5, 97.5], axis=0)
    sigma_quantiles = np.percentile(sigma_samples, [2.5, 97.5])
    
    print(f"\n95% 신뢰구간:")
    for i, (true_val, lower, upper) in enumerate(zip(true_beta, beta_quantiles[0], beta_quantiles[1])):
        in_interval = lower <= true_val <= upper
        print(f"β_{i}: [{lower:.3f}, {upper:.3f}] {'✓' if in_interval else '✗'}")
    in_interval_sigma = sigma_quantiles[0] <= true_sigma <= sigma_quantiles[1]
    print(f"σ: [{sigma_quantiles[0]:.3f}, {sigma_quantiles[1]:.3f}] {'✓' if in_interval_sigma else '✗'}")
    
    # 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 트레이스 플롯 (회귀계수들)
    for i in range(len(true_beta)):
        axes[0,i].plot(beta_samples[:, i])
        axes[0,i].axhline(y=true_beta[i], color='r', linestyle='--', alpha=0.7, label='참값')
        axes[0,i].set_title(f'β_{i} 트레이스 플롯')
        axes[0,i].set_xlabel('Iteration')
        axes[0,i].set_ylabel(f'β_{i}')
        axes[0,i].legend()
    
    # 사후분포 (회귀계수들)
    for i in range(len(true_beta)):
        axes[1,i].hist(beta_samples[:, i], bins=50, density=True, alpha=0.7, 
                      color=f'C{i}', label='사후분포')
        axes[1,i].axvline(x=true_beta[i], color='r', linestyle='--', linewidth=2, label='참값')
        axes[1,i].axvline(x=beta_mean[i], color='b', linestyle='-', linewidth=2, label='사후평균')
        axes[1,i].set_title(f'β_{i} 사후분포')
        axes[1,i].set_xlabel(f'β_{i}')
        axes[1,i].set_ylabel('Density')
        axes[1,i].legend()
    
    plt.tight_layout()
    plt.show()
    
    # 예측 시각화 (1차원 회귀의 경우만)
    if X.shape[1] == 2:  # 절편 + 1개 예측변수
        plt.figure(figsize=(12, 8))
        
        x_pred = np.linspace(X[:, 1].min(), X[:, 1].max(), 100)
        X_pred = np.column_stack([np.ones(len(x_pred)), x_pred])
        
        # 예측구간 계산
        n_pred_samples = 500
        y_pred_samples = np.zeros((n_pred_samples, len(x_pred)))
        
        indices = np.random.choice(len(beta_samples), n_pred_samples)
        for i, idx in enumerate(indices):
            mean_pred = X_pred @ beta_samples[idx]
            y_pred_samples[i] = np.random.normal(mean_pred, sigma_samples[idx])
        
        y_pred_mean = np.mean(y_pred_samples, axis=0)
        y_pred_lower = np.percentile(y_pred_samples, 2.5, axis=0)
        y_pred_upper = np.percentile(y_pred_samples, 97.5, axis=0)
        
        # 그래프
        plt.scatter(X[:, 1], y, alpha=0.6, color='black', label='관측 데이터')
        plt.plot(x_pred, X_pred @ true_beta, 'r-', linewidth=2, label='참 회귀선')
        plt.plot(x_pred, y_pred_mean, 'b-', linewidth=2, label='예측 평균')
        plt.fill_between(x_pred, y_pred_lower, y_pred_upper, alpha=0.3, 
                        color='blue', label='95% 예측구간')
        
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.title('베이지안 선형회귀 결과')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()

def main():
    """메인 실행 함수"""
    print("📊 Day 19: 몬테카를로 방법과 MCMC 실습")
    print("=" * 60)
    
    # 기본 몬테카를로 방법들
    demonstrate_basic_monte_carlo()
    
    # 메트로폴리스-헤이스팅스 알고리즘
    demonstrate_metropolis_hastings()
    
    # 깁스 샘플링
    demonstrate_gibbs_sampling()
    
    # MCMC 수렴 진단
    demonstrate_convergence_diagnostics()
    
    # 베이지안 회귀분석
    demonstrate_bayesian_regression()
    
    print("\n" + "=" * 60)
    print("🎯 실습 완료!")
    print("\n주요 학습 내용:")
    print("1. 기본 몬테카를로 방법 (원주율 추정, 수치적분, 역변환, 기각샘플링)")
    print("2. 메트로폴리스-헤이스팅스 알고리즘과 제안분포 튜닝")
    print("3. 깁스 샘플링을 통한 다변량 분포 샘플링")
    print("4. MCMC 수렴 진단 (R-hat, ESS, 자기상관)")
    print("5. 베이지안 선형회귀 실습")
    
    print("\n💡 추가 탐구 주제:")
    print("- 해밀토니언 몬테카를로 (HMC) 구현")
    print("- 병렬 tempering으로 다중모드 분포 샘플링")
    print("- 변분 베이즈와 MCMC 비교")
    print("- 베이지안 신경망 학습")

if __name__ == "__main__":
    main()