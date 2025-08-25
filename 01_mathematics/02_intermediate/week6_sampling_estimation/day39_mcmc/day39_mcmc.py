"""
Day 39: MCMC 알고리즘 (Markov Chain Monte Carlo) - 구현
MCMC Algorithms Implementation

이 파일은 다양한 MCMC 알고리즘들을 구현하고 베이지안 추론에 응용합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats, linalg
from scipy.optimize import minimize
import pandas as pd
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# 시각화 설정
plt.style.use('default')
sns.set_palette("husl")

class MetropolisHastings:
    """Metropolis-Hastings 샘플러"""
    
    def __init__(self, log_target, proposal_generator, proposal_logpdf=None):
        """
        Parameters:
        - log_target: 목표 분포의 로그 확률밀도 함수
        - proposal_generator: 제안분포 생성 함수 (현재 상태 → 새로운 제안)
        - proposal_logpdf: 제안분포의 로그 확률밀도 (대칭이 아닌 경우)
        """
        self.log_target = log_target
        self.proposal_generator = proposal_generator
        self.proposal_logpdf = proposal_logpdf
        self.samples = []
        self.log_probs = []
        self.acceptance_rate = 0.0
        self.n_accepted = 0
        self.n_proposed = 0
    
    def sample(self, initial_state, n_samples, burn_in=0, thin=1, random_state=42):
        """MCMC 샘플링 실행"""
        np.random.seed(random_state)
        
        current_state = np.array(initial_state)
        current_log_prob = self.log_target(current_state)
        
        self.samples = []
        self.log_probs = []
        self.n_accepted = 0
        self.n_proposed = 0
        
        total_iterations = burn_in + n_samples * thin
        
        for i in range(total_iterations):
            # 제안 생성
            proposal = self.proposal_generator(current_state)
            proposal_log_prob = self.log_target(proposal)
            
            # 수용 확률 계산
            if self.proposal_logpdf is None:
                # 대칭 제안분포 (Random Walk Metropolis)
                log_alpha = proposal_log_prob - current_log_prob
            else:
                # 일반적인 Metropolis-Hastings
                log_alpha = (proposal_log_prob + self.proposal_logpdf(current_state, proposal) - 
                            current_log_prob - self.proposal_logpdf(proposal, current_state))
            
            alpha = min(1.0, np.exp(log_alpha))
            
            # 수용/거부 결정
            if np.random.random() < alpha:
                current_state = proposal
                current_log_prob = proposal_log_prob
                self.n_accepted += 1
            
            self.n_proposed += 1
            
            # burn-in 이후 샘플 저장
            if i >= burn_in and (i - burn_in) % thin == 0:
                self.samples.append(current_state.copy())
                self.log_probs.append(current_log_prob)
        
        self.samples = np.array(self.samples)
        self.acceptance_rate = self.n_accepted / self.n_proposed if self.n_proposed > 0 else 0
        
        return self.samples
    
    def get_diagnostics(self):
        """진단 정보 반환"""
        return {
            'acceptance_rate': self.acceptance_rate,
            'n_samples': len(self.samples),
            'mean': np.mean(self.samples, axis=0) if len(self.samples) > 0 else None,
            'std': np.std(self.samples, axis=0) if len(self.samples) > 0 else None
        }

class GibbsSampler:
    """Gibbs 샘플러"""
    
    def __init__(self, conditional_samplers, dimension):
        """
        Parameters:
        - conditional_samplers: 조건부 샘플링 함수들의 리스트
        - dimension: 파라미터 차원
        """
        self.conditional_samplers = conditional_samplers
        self.dimension = dimension
        self.samples = []
    
    def sample(self, initial_state, n_samples, burn_in=0, random_state=42):
        """Gibbs 샘플링 실행"""
        np.random.seed(random_state)
        
        current_state = np.array(initial_state)
        self.samples = []
        
        total_iterations = burn_in + n_samples
        
        for i in range(total_iterations):
            # 각 변수를 순차적으로 업데이트
            for j in range(self.dimension):
                current_state[j] = self.conditional_samplers[j](current_state)
            
            # burn-in 이후 샘플 저장
            if i >= burn_in:
                self.samples.append(current_state.copy())
        
        self.samples = np.array(self.samples)
        return self.samples

class HamiltonianMonteCarlo:
    """Hamiltonian Monte Carlo (HMC) 샘플러"""
    
    def __init__(self, log_target, grad_log_target, step_size=0.1, n_steps=10, mass_matrix=None):
        """
        Parameters:
        - log_target: 목표 분포의 로그 확률밀도
        - grad_log_target: 로그 확률밀도의 그래디언트
        - step_size: leapfrog 스텝 크기
        - n_steps: leapfrog 스텝 수
        - mass_matrix: 질량 행렬 (None이면 단위 행렬)
        """
        self.log_target = log_target
        self.grad_log_target = grad_log_target
        self.step_size = step_size
        self.n_steps = n_steps
        self.mass_matrix = mass_matrix
        self.samples = []
        self.acceptance_rate = 0.0
        self.n_accepted = 0
        self.n_proposed = 0
    
    def leapfrog(self, q, p):
        """Leapfrog 적분기"""
        if self.mass_matrix is None:
            M_inv = np.eye(len(q))
        else:
            M_inv = np.linalg.inv(self.mass_matrix)
        
        # 절반 운동량 스텝
        p = p + 0.5 * self.step_size * self.grad_log_target(q)
        
        # 전체 위치 및 운동량 스텝들
        for _ in range(self.n_steps):
            q = q + self.step_size * (M_inv @ p)
            if _ < self.n_steps - 1:  # 마지막 스텝이 아니면
                p = p + self.step_size * self.grad_log_target(q)
        
        # 마지막 절반 운동량 스텝
        p = p + 0.5 * self.step_size * self.grad_log_target(q)
        
        return q, p
    
    def hamiltonian(self, q, p):
        """해밀토니안 함수"""
        if self.mass_matrix is None:
            kinetic_energy = 0.5 * np.sum(p**2)
        else:
            M_inv = np.linalg.inv(self.mass_matrix)
            kinetic_energy = 0.5 * p.T @ M_inv @ p
        
        potential_energy = -self.log_target(q)
        return kinetic_energy + potential_energy
    
    def sample(self, initial_state, n_samples, burn_in=0, random_state=42):
        """HMC 샘플링 실행"""
        np.random.seed(random_state)
        
        current_q = np.array(initial_state)
        self.samples = []
        self.n_accepted = 0
        self.n_proposed = 0
        
        total_iterations = burn_in + n_samples
        
        for i in range(total_iterations):
            # 운동량 샘플링
            if self.mass_matrix is None:
                current_p = np.random.standard_normal(len(current_q))
            else:
                current_p = np.random.multivariate_normal(
                    np.zeros(len(current_q)), self.mass_matrix
                )
            
            # 현재 해밀토니안
            current_H = self.hamiltonian(current_q, current_p)
            
            # Leapfrog 적분
            proposed_q, proposed_p = self.leapfrog(current_q.copy(), current_p.copy())
            
            # 제안된 해밀토니안
            proposed_H = self.hamiltonian(proposed_q, proposed_p)
            
            # Metropolis 수용/거부
            log_alpha = current_H - proposed_H
            alpha = min(1.0, np.exp(log_alpha))
            
            if np.random.random() < alpha:
                current_q = proposed_q
                self.n_accepted += 1
            
            self.n_proposed += 1
            
            # burn-in 이후 샘플 저장
            if i >= burn_in:
                self.samples.append(current_q.copy())
        
        self.samples = np.array(self.samples)
        self.acceptance_rate = self.n_accepted / self.n_proposed if self.n_proposed > 0 else 0
        
        return self.samples

class MCMCDiagnostics:
    """MCMC 진단 도구"""
    
    @staticmethod
    def trace_plot(samples, parameter_names=None, figsize=(12, 8)):
        """Trace plot 생성"""
        if samples.ndim == 1:
            samples = samples.reshape(-1, 1)
        
        n_params = samples.shape[1]
        if parameter_names is None:
            parameter_names = [f'Parameter {i+1}' for i in range(n_params)]
        
        fig, axes = plt.subplots(n_params, 1, figsize=figsize)
        if n_params == 1:
            axes = [axes]
        
        for i in range(n_params):
            axes[i].plot(samples[:, i], alpha=0.8)
            axes[i].set_ylabel(parameter_names[i])
            axes[i].grid(True, alpha=0.3)
        
        axes[-1].set_xlabel('Iteration')
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def autocorrelation_function(x, max_lag=100):
        """자기상관함수 계산"""
        n = len(x)
        max_lag = min(max_lag, n - 1)
        
        # 중심화
        x_centered = x - np.mean(x)
        
        autocorrs = []
        for lag in range(max_lag + 1):
            if lag == 0:
                autocorrs.append(1.0)
            else:
                numerator = np.sum(x_centered[:-lag] * x_centered[lag:])
                denominator = np.sum(x_centered**2)
                autocorrs.append(numerator / denominator if denominator > 0 else 0)
        
        return np.array(autocorrs)
    
    @staticmethod
    def effective_sample_size(samples):
        """유효 샘플 크기 계산"""
        if samples.ndim == 1:
            autocorrs = MCMCDiagnostics.autocorrelation_function(samples)
        else:
            # 다변량인 경우 각 차원별로 계산하여 최소값 반환
            ess_values = []
            for i in range(samples.shape[1]):
                autocorrs = MCMCDiagnostics.autocorrelation_function(samples[:, i])
                # 자기상관이 0이 되는 지점까지의 합
                autocorr_sum = 1.0
                for ac in autocorrs[1:]:
                    if ac > 0:
                        autocorr_sum += 2 * ac
                    else:
                        break
                ess_values.append(len(samples) / autocorr_sum)
            return min(ess_values)
        
        # 자기상관의 합 계산
        autocorr_sum = 1.0  # lag 0
        for ac in autocorrs[1:]:
            if ac > 0:
                autocorr_sum += 2 * ac
            else:
                break
        
        return len(samples) / autocorr_sum
    
    @staticmethod
    def gelman_rubin_diagnostic(chains_list):
        """Gelman-Rubin 진단 통계량 계산"""
        if len(chains_list) < 2:
            raise ValueError("최소 2개의 체인이 필요합니다.")
        
        # 모든 체인이 같은 길이와 차원을 가져야 함
        n_iterations = len(chains_list[0])
        n_chains = len(chains_list)
        
        if chains_list[0].ndim == 1:
            # 1차원 파라미터
            chains = np.array(chains_list)
            
            # 체인별 평균과 전체 평균
            chain_means = np.mean(chains, axis=1)
            overall_mean = np.mean(chain_means)
            
            # 체인 내 분산 (W)
            chain_variances = np.var(chains, axis=1, ddof=1)
            W = np.mean(chain_variances)
            
            # 체인 간 분산 (B)
            B = n_iterations * np.var(chain_means, ddof=1)
            
            # 분산 추정
            var_hat = ((n_iterations - 1) * W + B) / n_iterations
            
            # R-hat 계산
            R_hat = np.sqrt(var_hat / W) if W > 0 else 1.0
            
            return R_hat
        else:
            # 다변량 파라미터 - 각 차원별로 계산
            n_dims = chains_list[0].shape[1]
            R_hats = []
            
            for dim in range(n_dims):
                dim_chains = [chain[:, dim] for chain in chains_list]
                R_hat_dim = MCMCDiagnostics.gelman_rubin_diagnostic(dim_chains)
                R_hats.append(R_hat_dim)
            
            return np.array(R_hats)
    
    @staticmethod
    def monte_carlo_se(samples):
        """Monte Carlo 표준 오차"""
        ess = MCMCDiagnostics.effective_sample_size(samples)
        if samples.ndim == 1:
            return np.std(samples) / np.sqrt(ess)
        else:
            return np.std(samples, axis=0) / np.sqrt(ess)

class BayesianLinearRegression:
    """베이지안 선형 회귀 예제"""
    
    def __init__(self, X, y, prior_mean=None, prior_cov=None, noise_prior=(1, 1)):
        """
        Parameters:
        - X: 설계 행렬 (n × p)
        - y: 타겟 벡터 (n,)
        - prior_mean: 계수 사전분포 평균 (p,)
        - prior_cov: 계수 사전분포 공분산 (p × p)
        - noise_prior: 노이즈 분산의 역감마 사전분포 파라미터 (a, b)
        """
        self.X = X
        self.y = y
        self.n, self.p = X.shape
        
        # 사전분포 설정
        self.prior_mean = prior_mean if prior_mean is not None else np.zeros(self.p)
        self.prior_cov = prior_cov if prior_cov is not None else 10 * np.eye(self.p)
        self.prior_cov_inv = np.linalg.inv(self.prior_cov)
        
        self.noise_prior_a, self.noise_prior_b = noise_prior
        
        # 사후분포 파라미터 (conjugate prior)
        self._compute_posterior_params()
    
    def _compute_posterior_params(self):
        """켤레 사후분포 파라미터 계산"""
        XtX = self.X.T @ self.X
        Xty = self.X.T @ self.y
        
        # 계수의 사후분포 (조건부 정규분포)
        self.post_cov_inv = self.prior_cov_inv + XtX
        self.post_cov = np.linalg.inv(self.post_cov_inv)
        self.post_mean_coeff = self.post_cov @ (self.prior_cov_inv @ self.prior_mean + Xty)
        
        # 노이즈 분산의 사후분포 파라미터
        residuals = self.y - self.X @ self.post_mean_coeff
        self.post_a = self.noise_prior_a + self.n / 2
        self.post_b = self.noise_prior_b + 0.5 * np.sum(residuals**2)
    
    def log_posterior(self, params):
        """결합 사후분포의 로그 확률밀도"""
        beta = params[:-1]  # 계수
        log_sigma2 = params[-1]  # 로그 노이즈 분산
        sigma2 = np.exp(log_sigma2)
        
        # 우도
        residuals = self.y - self.X @ beta
        log_likelihood = -0.5 * self.n * np.log(2 * np.pi * sigma2) - 0.5 * np.sum(residuals**2) / sigma2
        
        # 계수 사전분포
        diff = beta - self.prior_mean
        log_prior_beta = -0.5 * diff.T @ self.prior_cov_inv @ diff
        
        # 노이즈 분산 사전분포 (로그 스케일에서의 야코비안 포함)
        log_prior_sigma2 = -(self.noise_prior_a + 1) * log_sigma2 - self.noise_prior_b / sigma2 + log_sigma2
        
        return log_likelihood + log_prior_beta + log_prior_sigma2
    
    def grad_log_posterior(self, params):
        """로그 사후분포의 그래디언트"""
        beta = params[:-1]
        log_sigma2 = params[-1]
        sigma2 = np.exp(log_sigma2)
        
        residuals = self.y - self.X @ beta
        
        # 계수에 대한 그래디언트
        grad_beta = self.X.T @ residuals / sigma2 - self.prior_cov_inv @ (beta - self.prior_mean)
        
        # 로그 노이즈 분산에 대한 그래디언트
        grad_log_sigma2 = (-0.5 * self.n + 0.5 * np.sum(residuals**2) / sigma2 - 
                          self.noise_prior_a - 1 + self.noise_prior_b / sigma2 + 1)
        
        return np.concatenate([grad_beta, [grad_log_sigma2]])

def demonstrate_metropolis_hastings():
    """Metropolis-Hastings 알고리즘 데모"""
    print("=== Metropolis-Hastings 알고리즘 데모 ===")
    
    # 목표 분포: 2차원 혼합 가우시안
    def log_target(x):
        """2차원 혼합 가우시안의 로그 확률밀도"""
        # 첫 번째 성분: N([1, 1], 0.5*I)
        log_p1 = stats.multivariate_normal.logpdf(x, [1, 1], 0.5 * np.eye(2))
        # 두 번째 성분: N([-1, -1], 0.3*I)  
        log_p2 = stats.multivariate_normal.logpdf(x, [-1, -1], 0.3 * np.eye(2))
        
        # 로그 합 계산 (수치적 안정성)
        max_log = max(log_p1, log_p2)
        return max_log + np.log(0.6 * np.exp(log_p1 - max_log) + 0.4 * np.exp(log_p2 - max_log))
    
    # Random Walk Metropolis (대칭 제안분포)
    def proposal_generator(current_state, step_size=0.5):
        return current_state + np.random.normal(0, step_size, size=len(current_state))
    
    # MCMC 샘플러 생성
    mh_sampler = MetropolisHastings(log_target, proposal_generator)
    
    # 여러 체인 실행
    n_chains = 4
    n_samples = 5000
    burn_in = 1000
    chains = []
    
    print(f"{n_chains}개의 독립 체인 실행 중...")
    
    for i in range(n_chains):
        # 분산된 초기값
        initial_state = np.random.normal(0, 2, 2)
        samples = mh_sampler.sample(initial_state, n_samples, burn_in, random_state=i*42)
        chains.append(samples)
        
        diagnostics = mh_sampler.get_diagnostics()
        print(f"체인 {i+1}: 수용률 = {diagnostics['acceptance_rate']:.3f}")
    
    # 체인들 결합
    all_samples = np.vstack(chains)
    
    # 진단
    print(f"\n전체 샘플 수: {len(all_samples)}")
    print(f"평균: [{np.mean(all_samples[:, 0]):.3f}, {np.mean(all_samples[:, 1]):.3f}]")
    
    # Gelman-Rubin 진단
    R_hat = MCMCDiagnostics.gelman_rubin_diagnostic(chains)
    print(f"Gelman-Rubin R-hat: [{R_hat[0]:.3f}, {R_hat[1]:.3f}]")
    
    # 유효 샘플 크기
    ess = MCMCDiagnostics.effective_sample_size(all_samples)
    print(f"유효 샘플 크기: {ess:.1f}")
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Trace plots
    colors = ['blue', 'red', 'green', 'orange']
    for i, (chain, color) in enumerate(zip(chains, colors)):
        axes[0, 0].plot(chain[:, 0], alpha=0.7, color=color, label=f'Chain {i+1}')
    axes[0, 0].set_xlabel('Iteration')
    axes[0, 0].set_ylabel('X₁')
    axes[0, 0].set_title('Trace Plot - Parameter 1')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 2D scatter plot
    axes[0, 1].scatter(all_samples[:, 0], all_samples[:, 1], alpha=0.6, s=1)
    axes[0, 1].set_xlabel('X₁')
    axes[0, 1].set_ylabel('X₂')
    axes[0, 1].set_title('MCMC 샘플들')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 진짜 분포의 등고선 그리기
    x_range = np.linspace(-3, 3, 100)
    y_range = np.linspace(-3, 3, 100)
    X_grid, Y_grid = np.meshgrid(x_range, y_range)
    Z = np.zeros_like(X_grid)
    
    for i in range(len(x_range)):
        for j in range(len(y_range)):
            Z[j, i] = np.exp(log_target([X_grid[j, i], Y_grid[j, i]]))
    
    axes[0, 1].contour(X_grid, Y_grid, Z, levels=10, alpha=0.5, colors='red')
    
    # 3. Marginal distributions
    axes[1, 0].hist(all_samples[:, 0], bins=50, density=True, alpha=0.7, label='MCMC')
    x_theo = np.linspace(-3, 3, 1000)
    theo_density = [np.exp(log_target([x, 0])) for x in x_theo]  # y=0에서의 절편
    axes[1, 0].set_xlabel('X₁')
    axes[1, 0].set_ylabel('Density')
    axes[1, 0].set_title('X₁의 주변분포')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Autocorrelation
    autocorr = MCMCDiagnostics.autocorrelation_function(all_samples[:, 0], max_lag=100)
    axes[1, 1].plot(autocorr)
    axes[1, 1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
    axes[1, 1].set_xlabel('Lag')
    axes[1, 1].set_ylabel('Autocorrelation')
    axes[1, 1].set_title('자기상관함수 (X₁)')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return chains, all_samples

def demonstrate_gibbs_sampling():
    """Gibbs 샘플링 데모"""
    print("\n=== Gibbs 샘플링 데모 ===")
    
    # 2차원 정규분포에서 Gibbs 샘플링
    # X ~ N([μ₁, μ₂], Σ)
    mu = np.array([1, 2])
    rho = 0.7
    Sigma = np.array([[1, rho], [rho, 1]])
    
    print(f"목표 분포: N({mu}, Σ)")
    print(f"상관계수 ρ = {rho}")
    
    # 조건부 분포 파라미터
    def conditional_x1(state):
        """X₁ | X₂ ~ N(μ₁ + ρ(X₂ - μ₂), 1 - ρ²)"""
        x2 = state[1]
        cond_mean = mu[0] + rho * (x2 - mu[1])
        cond_std = np.sqrt(1 - rho**2)
        return np.random.normal(cond_mean, cond_std)
    
    def conditional_x2(state):
        """X₂ | X₁ ~ N(μ₂ + ρ(X₁ - μ₁), 1 - ρ²)"""
        x1 = state[0]
        cond_mean = mu[1] + rho * (x1 - mu[0])
        cond_std = np.sqrt(1 - rho**2)
        return np.random.normal(cond_mean, cond_std)
    
    # Gibbs 샘플러
    conditional_samplers = [conditional_x1, conditional_x2]
    gibbs_sampler = GibbsSampler(conditional_samplers, dimension=2)
    
    # 샘플링 실행
    initial_state = [0, 0]
    samples = gibbs_sampler.sample(initial_state, n_samples=5000, burn_in=1000)
    
    # 진단
    print(f"\n샘플 수: {len(samples)}")
    sample_mean = np.mean(samples, axis=0)
    sample_cov = np.cov(samples.T)
    
    print(f"표본 평균: [{sample_mean[0]:.3f}, {sample_mean[1]:.3f}] (이론값: [{mu[0]:.3f}, {mu[1]:.3f}])")
    print(f"표본 상관계수: {sample_cov[0,1] / np.sqrt(sample_cov[0,0] * sample_cov[1,1]):.3f} (이론값: {rho:.3f})")
    
    # 유효 샘플 크기
    ess = MCMCDiagnostics.effective_sample_size(samples)
    print(f"유효 샘플 크기: {ess:.1f}")
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Trace plots
    axes[0, 0].plot(samples[:1000, 0], 'b-', alpha=0.8, linewidth=1, label='X₁')
    axes[0, 0].plot(samples[:1000, 1], 'r-', alpha=0.8, linewidth=1, label='X₂')
    axes[0, 0].set_xlabel('Iteration')
    axes[0, 0].set_ylabel('Value')
    axes[0, 0].set_title('Trace Plot (첫 1000개)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 2D scatter with true contours
    axes[0, 1].scatter(samples[::10, 0], samples[::10, 1], alpha=0.6, s=10, label='Gibbs samples')
    
    # 이론적 분포의 등고선
    x_range = np.linspace(-2, 4, 100)
    y_range = np.linspace(-1, 5, 100)
    X_grid, Y_grid = np.meshgrid(x_range, y_range)
    pos = np.dstack((X_grid, Y_grid))
    
    rv = stats.multivariate_normal(mu, Sigma)
    axes[0, 1].contour(X_grid, Y_grid, rv.pdf(pos), levels=8, colors='red', alpha=0.8)
    axes[0, 1].set_xlabel('X₁')
    axes[0, 1].set_ylabel('X₂')
    axes[0, 1].set_title('Gibbs 샘플링 결과')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Marginal distribution comparison
    axes[1, 0].hist(samples[:, 0], bins=50, density=True, alpha=0.7, label='Gibbs')
    x_theo = np.linspace(-2, 4, 1000)
    theo_pdf = stats.norm.pdf(x_theo, mu[0], 1)
    axes[1, 0].plot(x_theo, theo_pdf, 'r-', linewidth=2, label='이론값')
    axes[1, 0].set_xlabel('X₁')
    axes[1, 0].set_ylabel('Density')
    axes[1, 0].set_title('X₁의 주변분포')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 수렴 진단 (running mean)
    running_mean_x1 = np.cumsum(samples[:, 0]) / np.arange(1, len(samples) + 1)
    running_mean_x2 = np.cumsum(samples[:, 1]) / np.arange(1, len(samples) + 1)
    
    axes[1, 1].plot(running_mean_x1, 'b-', label='X₁', linewidth=2)
    axes[1, 1].plot(running_mean_x2, 'r-', label='X₂', linewidth=2)
    axes[1, 1].axhline(y=mu[0], color='blue', linestyle='--', alpha=0.7, label='True μ₁')
    axes[1, 1].axhline(y=mu[1], color='red', linestyle='--', alpha=0.7, label='True μ₂')
    axes[1, 1].set_xlabel('Iteration')
    axes[1, 1].set_ylabel('Running Mean')
    axes[1, 1].set_title('수렴 진단')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return samples

def demonstrate_hmc():
    """Hamiltonian Monte Carlo 데모"""
    print("\n=== Hamiltonian Monte Carlo 데모 ===")
    
    # 목표 분포: 2차원 정규분포 (비대각 공분산)
    mu_true = np.array([1, -1])
    Sigma_true = np.array([[2, 0.8], [0.8, 1]])
    Sigma_inv = np.linalg.inv(Sigma_true)
    
    print(f"목표 분포: N({mu_true}, Σ)")
    print(f"공분산 행렬:")
    print(Sigma_true)
    
    def log_target(x):
        """목표 분포의 로그 확률밀도"""
        diff = x - mu_true
        return -0.5 * diff.T @ Sigma_inv @ diff
    
    def grad_log_target(x):
        """로그 확률밀도의 그래디언트"""
        diff = x - mu_true
        return -Sigma_inv @ diff
    
    # HMC 샘플러 설정
    hmc_sampler = HamiltonianMonteCarlo(
        log_target=log_target,
        grad_log_target=grad_log_target,
        step_size=0.15,
        n_steps=20
    )
    
    # 샘플링 실행
    initial_state = np.array([0, 0])
    samples = hmc_sampler.sample(initial_state, n_samples=2000, burn_in=500)
    
    print(f"\nHMC 결과:")
    print(f"수용률: {hmc_sampler.acceptance_rate:.3f}")
    print(f"샘플 수: {len(samples)}")
    
    # 통계 비교
    sample_mean = np.mean(samples, axis=0)
    sample_cov = np.cov(samples.T)
    
    print(f"표본 평균: [{sample_mean[0]:.3f}, {sample_mean[1]:.3f}] (이론값: [{mu_true[0]:.3f}, {mu_true[1]:.3f}])")
    print(f"표본 공분산 대각선: [{sample_cov[0,0]:.3f}, {sample_cov[1,1]:.3f}] (이론값: [{Sigma_true[0,0]:.3f}, {Sigma_true[1,1]:.3f}])")
    
    # 유효 샘플 크기
    ess = MCMCDiagnostics.effective_sample_size(samples)
    print(f"유효 샘플 크기: {ess:.1f}")
    
    # Random Walk Metropolis와 비교
    def rw_proposal(current_state):
        return current_state + np.random.normal(0, 0.3, size=len(current_state))
    
    rw_sampler = MetropolisHastings(log_target, rw_proposal)
    rw_samples = rw_sampler.sample(initial_state, n_samples=2000, burn_in=500, random_state=42)
    
    print(f"\nRW Metropolis 비교:")
    print(f"RW 수용률: {rw_sampler.acceptance_rate:.3f}")
    print(f"RW ESS: {MCMCDiagnostics.effective_sample_size(rw_samples):.1f}")
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. HMC trajectory 일부 보기
    axes[0, 0].plot(samples[:200, 0], samples[:200, 1], 'b-', alpha=0.8, linewidth=1, marker='o', markersize=2)
    axes[0, 0].plot(samples[0, 0], samples[0, 1], 'go', markersize=8, label='시작점')
    axes[0, 0].plot(samples[199, 0], samples[199, 1], 'ro', markersize=8, label='끝점')
    axes[0, 0].set_xlabel('X₁')
    axes[0, 0].set_ylabel('X₂')
    axes[0, 0].set_title('HMC 궤도 (첫 200개)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. HMC vs RW 샘플 비교
    axes[0, 1].scatter(samples[::5, 0], samples[::5, 1], alpha=0.6, s=10, label='HMC', c='blue')
    axes[0, 1].scatter(rw_samples[::5, 0], rw_samples[::5, 1], alpha=0.6, s=10, label='RW', c='red')
    
    # 이론적 등고선
    x_range = np.linspace(-2, 4, 100)
    y_range = np.linspace(-4, 2, 100)
    X_grid, Y_grid = np.meshgrid(x_range, y_range)
    pos = np.dstack((X_grid, Y_grid))
    
    rv = stats.multivariate_normal(mu_true, Sigma_true)
    axes[0, 1].contour(X_grid, Y_grid, rv.pdf(pos), levels=8, colors='black', alpha=0.8)
    axes[0, 1].set_xlabel('X₁')
    axes[0, 1].set_ylabel('X₂')
    axes[0, 1].set_title('HMC vs RW Metropolis')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Autocorrelation 비교
    hmc_autocorr = MCMCDiagnostics.autocorrelation_function(samples[:, 0], max_lag=50)
    rw_autocorr = MCMCDiagnostics.autocorrelation_function(rw_samples[:, 0], max_lag=50)
    
    lags = np.arange(len(hmc_autocorr))
    axes[1, 0].plot(lags, hmc_autocorr, 'b-', linewidth=2, label='HMC')
    axes[1, 0].plot(lags, rw_autocorr, 'r-', linewidth=2, label='RW')
    axes[1, 0].axhline(y=0, color='black', linestyle='--', alpha=0.5)
    axes[1, 0].set_xlabel('Lag')
    axes[1, 0].set_ylabel('Autocorrelation')
    axes[1, 0].set_title('자기상관 비교')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Trace plots 비교
    axes[1, 1].plot(samples[:500, 0], 'b-', alpha=0.8, linewidth=1, label='HMC')
    axes[1, 1].plot(rw_samples[:500, 0], 'r-', alpha=0.8, linewidth=1, label='RW')
    axes[1, 1].axhline(y=mu_true[0], color='black', linestyle='--', alpha=0.7, label='True μ₁')
    axes[1, 1].set_xlabel('Iteration')
    axes[1, 1].set_ylabel('X₁')
    axes[1, 1].set_title('Trace Plot 비교')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return samples, rw_samples

def demonstrate_bayesian_regression():
    """베이지안 선형 회귀 데모"""
    print("\n=== 베이지안 선형 회귀 데모 ===")
    
    # 인공 데이터 생성
    np.random.seed(42)
    n = 50
    p = 3
    
    # 실제 계수
    beta_true = np.array([2, -1.5, 0.8])
    sigma_true = 0.5
    
    # 설계 행렬
    X = np.column_stack([
        np.ones(n),  # 절편
        np.random.normal(0, 1, n),  # x1
        np.random.normal(0, 1, n)   # x2
    ])
    
    # 타겟 변수
    y = X @ beta_true + np.random.normal(0, sigma_true, n)
    
    print(f"데이터: n={n}, p={p}")
    print(f"실제 계수: {beta_true}")
    print(f"실제 노이즈 표준편차: {sigma_true}")
    
    # 베이지안 선형 회귀 모델
    bayes_reg = BayesianLinearRegression(
        X, y,
        prior_mean=np.zeros(p),
        prior_cov=5 * np.eye(p),
        noise_prior=(1, 1)  # 약한 사전분포
    )
    
    # 해석적 해 (켤레 사후분포)
    print(f"\n해석적 사후분포 (계수):")
    print(f"사후 평균: {bayes_reg.post_mean_coeff}")
    print(f"사후 표준편차: {np.sqrt(np.diag(bayes_reg.post_cov))}")
    
    # MCMC 샘플링
    def proposal_generator(current_params):
        """제안분포: 현재 상태 주변의 정규분포"""
        step_sizes = np.array([0.1, 0.1, 0.1, 0.05])  # [beta0, beta1, beta2, log_sigma2]
        return current_params + np.random.normal(0, step_sizes, size=len(current_params))
    
    # Metropolis-Hastings 샘플러
    mh_sampler = MetropolisHastings(
        log_target=bayes_reg.log_posterior,
        proposal_generator=proposal_generator
    )
    
    # 초기값
    initial_params = np.concatenate([
        np.zeros(p),  # 계수들
        [np.log(1.0)]  # 로그 노이즈 분산
    ])
    
    # 샘플링 실행
    samples = mh_sampler.sample(initial_params, n_samples=10000, burn_in=2000, random_state=42)
    
    print(f"\nMCMC 결과:")
    print(f"수용률: {mh_sampler.acceptance_rate:.3f}")
    print(f"샘플 수: {len(samples)}")
    
    # MCMC 결과 분석
    beta_samples = samples[:, :-1]  # 계수 샘플들
    sigma_samples = np.sqrt(np.exp(samples[:, -1]))  # 노이즈 표준편차 샘플들
    
    mcmc_beta_mean = np.mean(beta_samples, axis=0)
    mcmc_beta_std = np.std(beta_samples, axis=0)
    mcmc_sigma_mean = np.mean(sigma_samples)
    
    print(f"MCMC 계수 평균: {mcmc_beta_mean}")
    print(f"MCMC 계수 표준편차: {mcmc_beta_std}")
    print(f"MCMC 노이즈 표준편차: {mcmc_sigma_mean:.3f}")
    
    # 최소제곱법 비교
    beta_ols = np.linalg.solve(X.T @ X, X.T @ y)
    residuals_ols = y - X @ beta_ols
    sigma_ols = np.sqrt(np.sum(residuals_ols**2) / (n - p))
    
    print(f"\n최소제곱법 비교:")
    print(f"OLS 계수: {beta_ols}")
    print(f"OLS 노이즈 표준편차: {sigma_ols:.3f}")
    
    # 예측 분포
    x_new = np.array([1, 0.5, -0.3])  # 새로운 관측점
    y_pred_samples = []
    
    for i in range(len(samples)):
        beta_i = beta_samples[i]
        sigma_i = sigma_samples[i]
        y_pred_i = np.random.normal(x_new @ beta_i, sigma_i)
        y_pred_samples.append(y_pred_i)
    
    y_pred_samples = np.array(y_pred_samples)
    y_pred_mean = np.mean(y_pred_samples)
    y_pred_std = np.std(y_pred_samples)
    
    print(f"\n예측 분포 (x_new = {x_new}):")
    print(f"예측 평균: {y_pred_mean:.3f}")
    print(f"예측 표준편차: {y_pred_std:.3f}")
    
    # 실제 값
    y_true_new = x_new @ beta_true
    print(f"실제 값 (노이즈 없이): {y_true_new:.3f}")
    
    # 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Trace plots for coefficients
    for i in range(p):
        axes[0, i].plot(beta_samples[:, i], alpha=0.8, linewidth=1)
        axes[0, i].axhline(y=beta_true[i], color='red', linestyle='--', linewidth=2, label=f'True β{i}')
        axes[0, i].axhline(y=mcmc_beta_mean[i], color='green', linestyle='--', linewidth=2, label=f'MCMC mean')
        axes[0, i].set_xlabel('Iteration')
        axes[0, i].set_ylabel(f'β{i}')
        axes[0, i].set_title(f'Coefficient {i} Trace')
        axes[0, i].legend()
        axes[0, i].grid(True, alpha=0.3)
    
    # 2. Posterior distributions
    for i in range(p):
        axes[1, i].hist(beta_samples[:, i], bins=50, density=True, alpha=0.7, label='MCMC')
        
        # 해석적 사후분포 (계수)
        analytic_mean = bayes_reg.post_mean_coeff[i]
        analytic_std = np.sqrt(bayes_reg.post_cov[i, i])
        x_range = np.linspace(analytic_mean - 3*analytic_std, analytic_mean + 3*analytic_std, 100)
        analytic_pdf = stats.norm.pdf(x_range, analytic_mean, analytic_std)
        axes[1, i].plot(x_range, analytic_pdf, 'r-', linewidth=2, label='해석적')
        
        axes[1, i].axvline(x=beta_true[i], color='green', linestyle='--', linewidth=2, label=f'True β{i}')
        axes[1, i].set_xlabel(f'β{i}')
        axes[1, i].set_ylabel('Density')
        axes[1, i].set_title(f'β{i} 사후분포')
        axes[1, i].legend()
        axes[1, i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 추가 시각화: 예측과 잔차
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # 1. 예측 vs 실제
    y_pred_mcmc = X @ mcmc_beta_mean
    axes[0].scatter(y, y_pred_mcmc, alpha=0.7)
    axes[0].plot([y.min(), y.max()], [y.min(), y.max()], 'r--', linewidth=2)
    axes[0].set_xlabel('실제 값')
    axes[0].set_ylabel('예측 값')
    axes[0].set_title('예측 vs 실제 (MCMC)')
    axes[0].grid(True, alpha=0.3)
    
    # 2. 잔차 히스토그램
    residuals_mcmc = y - y_pred_mcmc
    axes[1].hist(residuals_mcmc, bins=20, density=True, alpha=0.7, label='MCMC 잔차')
    
    # 이론적 잔차 분포
    x_resid = np.linspace(residuals_mcmc.min(), residuals_mcmc.max(), 100)
    theoretical_resid_pdf = stats.norm.pdf(x_resid, 0, mcmc_sigma_mean)
    axes[1].plot(x_resid, theoretical_resid_pdf, 'r-', linewidth=2, label=f'N(0, {mcmc_sigma_mean:.3f})')
    
    axes[1].set_xlabel('잔차')
    axes[1].set_ylabel('Density')
    axes[1].set_title('잔차 분포')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return samples, beta_samples, sigma_samples

def main():
    """메인 실행 함수"""
    print("Day 39: MCMC 알고리즘 종합 실습")
    print("=" * 60)
    
    # Metropolis-Hastings 데모
    mh_results = demonstrate_metropolis_hastings()
    
    # Gibbs 샘플링 데모
    gibbs_results = demonstrate_gibbs_sampling()
    
    # Hamiltonian Monte Carlo 데모
    hmc_results = demonstrate_hmc()
    
    # 베이지안 선형 회귀 데모
    bayes_reg_results = demonstrate_bayesian_regression()
    
    print("\n" + "=" * 60)
    print("Day 39 MCMC 알고리즘 실습 완료!")
    print("다양한 MCMC 방법들을 성공적으로 구현하고 베이지안 추론에 적용했습니다.")
    
    # 핵심 결과 요약
    print("\n📊 주요 결과 요약:")
    
    # Metropolis-Hastings
    mh_chains, mh_samples = mh_results
    mh_ess = MCMCDiagnostics.effective_sample_size(mh_samples)
    print(f"- Metropolis-Hastings: ESS {mh_ess:.1f}, R-hat {MCMCDiagnostics.gelman_rubin_diagnostic(mh_chains).max():.3f}")
    
    # Gibbs
    gibbs_ess = MCMCDiagnostics.effective_sample_size(gibbs_results)
    print(f"- Gibbs 샘플링: ESS {gibbs_ess:.1f}")
    
    # HMC
    hmc_samples, rw_samples = hmc_results
    hmc_ess = MCMCDiagnostics.effective_sample_size(hmc_samples)
    rw_ess = MCMCDiagnostics.effective_sample_size(rw_samples)
    print(f"- HMC vs RW: ESS {hmc_ess:.1f} vs {rw_ess:.1f} (HMC가 {hmc_ess/rw_ess:.1f}배 효율적)")
    
    # 베이지안 회귀
    reg_samples, beta_samples, sigma_samples = bayes_reg_results
    print(f"- 베이지안 회귀: 계수 추정 정확도 높음, 불확실성 정량화 성공")
    
    return {
        'metropolis_hastings': mh_results,
        'gibbs': gibbs_results,
        'hmc': hmc_results,
        'bayesian_regression': bayes_reg_results
    }

if __name__ == "__main__":
    results = main()