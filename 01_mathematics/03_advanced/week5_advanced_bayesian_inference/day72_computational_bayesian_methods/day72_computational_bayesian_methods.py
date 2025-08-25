"""
Day 72: 계산 베이즈 방법론 (Computational Bayesian Methods)
고급 수학 과정 - Week 5, Day 72

MCMC, 변분 베이즈, HMC 등 베이즈 추론의 핵심 계산 방법론을 구현합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats, optimize, linalg
from scipy.special import loggamma, digamma
import seaborn as sns
from typing import Callable, List, Tuple, Union, Optional, Dict, Any
from dataclasses import dataclass
import pandas as pd
from abc import ABC, abstractmethod
import warnings
warnings.filterwarnings('ignore')


class MCMCDiagnostics:
    """MCMC 진단 도구들"""
    
    @staticmethod
    def gelman_rubin_statistic(chains: List[np.ndarray]) -> float:
        """Gelman-Rubin 통계량 계산"""
        m = len(chains)  # 체인 수
        n = len(chains[0])  # 각 체인의 길이
        
        # 각 체인의 평균
        chain_means = [np.mean(chain) for chain in chains]
        
        # 전체 평균
        overall_mean = np.mean(chain_means)
        
        # 체인 내 분산 (W)
        W = np.mean([np.var(chain, ddof=1) for chain in chains])
        
        # 체인 간 분산 (B)
        B = n * np.var(chain_means, ddof=1)
        
        # 분산 추정량
        var_est = ((n-1)/n) * W + (1/n) * B
        
        # Gelman-Rubin 통계량
        R_hat = np.sqrt(var_est / W)
        
        return R_hat
    
    @staticmethod
    def effective_sample_size(chain: np.ndarray, max_lag: Optional[int] = None) -> float:
        """유효 표본 크기 계산"""
        n = len(chain)
        if max_lag is None:
            max_lag = min(n//4, 200)
        
        # 자기상관함수 계산
        autocorr = []
        chain_centered = chain - np.mean(chain)
        
        for lag in range(max_lag):
            if lag == 0:
                autocorr.append(1.0)
            else:
                c0 = np.mean(chain_centered[:-lag] * chain_centered[lag:])
                c_lag = np.var(chain_centered)
                autocorr.append(c0 / c_lag if c_lag > 0 else 0)
        
        # 적분 자기상관시간 계산
        integrated_time = 1.0
        for i in range(1, len(autocorr)):
            if autocorr[i] <= 0:
                break
            integrated_time += 2 * autocorr[i]
        
        return n / integrated_time
    
    @staticmethod
    def geweke_diagnostic(chain: np.ndarray, first_frac: float = 0.1, 
                         last_frac: float = 0.5) -> dict:
        """Geweke 진단"""
        n = len(chain)
        
        # 첫 번째 부분과 마지막 부분
        n_first = int(n * first_frac)
        n_last = int(n * last_frac)
        
        first_part = chain[:n_first]
        last_part = chain[-n_last:]
        
        # 평균과 분산
        mean_first = np.mean(first_part)
        mean_last = np.mean(last_part)
        
        var_first = np.var(first_part, ddof=1)
        var_last = np.var(last_part, ddof=1)
        
        # Z 통계량
        z_score = (mean_first - mean_last) / np.sqrt(var_first/n_first + var_last/n_last)
        p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))
        
        return {
            'z_score': z_score,
            'p_value': p_value,
            'converged': p_value > 0.05
        }


class MetropolisHastings:
    """메트로폴리스-헤이스팅스 알고리즘"""
    
    def __init__(self, log_posterior: Callable, proposal_cov: np.ndarray):
        self.log_posterior = log_posterior
        self.proposal_cov = proposal_cov
        self.dimension = len(proposal_cov)
        
    def sample(self, n_samples: int, initial_state: np.ndarray, 
              adapt: bool = True, adapt_interval: int = 100) -> dict:
        """메트로폴리스-헤이스팅스 샘플링"""
        
        samples = np.zeros((n_samples, self.dimension))
        log_probs = np.zeros(n_samples)
        
        current_state = initial_state.copy()
        current_log_prob = self.log_posterior(current_state)
        
        n_accepted = 0
        acceptance_rates = []
        
        # 적응적 조정을 위한 변수들
        cov_matrix = self.proposal_cov.copy()
        empirical_mean = current_state.copy()
        empirical_cov = self.proposal_cov.copy()
        
        for i in range(n_samples):
            # 제안 상태 생성
            proposal = np.random.multivariate_normal(current_state, cov_matrix)
            proposal_log_prob = self.log_posterior(proposal)
            
            # 수용 확률 계산
            log_alpha = proposal_log_prob - current_log_prob
            alpha = min(1.0, np.exp(log_alpha))
            
            # 수용/거부 결정
            if np.random.random() < alpha:
                current_state = proposal
                current_log_prob = proposal_log_prob
                n_accepted += 1
            
            samples[i] = current_state
            log_probs[i] = current_log_prob
            
            # 적응적 조정
            if adapt and i > 0 and (i + 1) % adapt_interval == 0:
                acceptance_rate = n_accepted / (i + 1)
                acceptance_rates.append(acceptance_rate)
                
                # Roberts-Rosenthal 적응
                if i >= 2 * self.dimension:
                    # 경험적 공분산 업데이트
                    batch_samples = samples[max(0, i-adapt_interval+1):i+1]
                    if len(batch_samples) > self.dimension:
                        empirical_cov = np.cov(batch_samples.T) + 1e-6 * np.eye(self.dimension)
                        
                        # 스케일링 조정
                        if acceptance_rate < 0.2:
                            cov_matrix = 0.5 * cov_matrix
                        elif acceptance_rate > 0.3:
                            cov_matrix = 1.5 * cov_matrix
                        else:
                            cov_matrix = 2.38**2 / self.dimension * empirical_cov
        
        final_acceptance_rate = n_accepted / n_samples
        
        return {
            'samples': samples,
            'log_probabilities': log_probs,
            'acceptance_rate': final_acceptance_rate,
            'acceptance_history': acceptance_rates,
            'final_covariance': cov_matrix,
            'n_accepted': n_accepted
        }


class GibbsSampler:
    """깁스 샘플링"""
    
    def __init__(self, conditional_samplers: List[Callable]):
        self.conditional_samplers = conditional_samplers
        self.dimension = len(conditional_samplers)
    
    def sample(self, n_samples: int, initial_state: np.ndarray) -> dict:
        """깁스 샘플링 실행"""
        
        samples = np.zeros((n_samples, self.dimension))
        current_state = initial_state.copy()
        
        for i in range(n_samples):
            # 각 성분을 순차적으로 업데이트
            for j in range(self.dimension):
                # j번째 성분의 조건부 분포에서 샘플링
                current_state[j] = self.conditional_samplers[j](current_state, j)
            
            samples[i] = current_state.copy()
        
        return {
            'samples': samples,
            'final_state': current_state
        }


class HamiltonianMonteCarlo:
    """해밀토니안 몬테카를로"""
    
    def __init__(self, log_posterior: Callable, grad_log_posterior: Callable,
                 mass_matrix: Optional[np.ndarray] = None):
        self.log_posterior = log_posterior
        self.grad_log_posterior = grad_log_posterior
        self.mass_matrix = mass_matrix
        
    def leapfrog_step(self, position: np.ndarray, momentum: np.ndarray, 
                     step_size: float) -> Tuple[np.ndarray, np.ndarray]:
        """리프롱 적분 단계"""
        
        # 반스텝 momentum 업데이트
        momentum_half = momentum + 0.5 * step_size * self.grad_log_posterior(position)
        
        # 전스텝 position 업데이트
        if self.mass_matrix is not None:
            position_new = position + step_size * np.linalg.solve(self.mass_matrix, momentum_half)
        else:
            position_new = position + step_size * momentum_half
        
        # 반스텝 momentum 업데이트
        momentum_new = momentum_half + 0.5 * step_size * self.grad_log_posterior(position_new)
        
        return position_new, momentum_new
    
    def sample(self, n_samples: int, initial_position: np.ndarray,
              step_size: float = 0.1, n_leapfrog: int = 10) -> dict:
        """HMC 샘플링"""
        
        dimension = len(initial_position)
        samples = np.zeros((n_samples, dimension))
        energies = np.zeros(n_samples)
        
        current_position = initial_position.copy()
        n_accepted = 0
        
        for i in range(n_samples):
            # 초기 momentum 샘플링
            if self.mass_matrix is not None:
                momentum = np.random.multivariate_normal(np.zeros(dimension), self.mass_matrix)
            else:
                momentum = np.random.standard_normal(dimension)
            
            # 현재 에너지
            current_kinetic = 0.5 * np.sum(momentum**2)
            current_potential = -self.log_posterior(current_position)
            current_energy = current_kinetic + current_potential
            
            # 리프롱 적분으로 궤도 시뮬레이션
            new_position = current_position.copy()
            new_momentum = momentum.copy()
            
            for _ in range(n_leapfrog):
                new_position, new_momentum = self.leapfrog_step(
                    new_position, new_momentum, step_size
                )
            
            # 새로운 에너지
            new_kinetic = 0.5 * np.sum(new_momentum**2)
            new_potential = -self.log_posterior(new_position)
            new_energy = new_kinetic + new_potential
            
            # 메트로폴리스 수용/거부
            delta_energy = new_energy - current_energy
            alpha = min(1.0, np.exp(-delta_energy))
            
            if np.random.random() < alpha:
                current_position = new_position
                current_energy = new_energy
                n_accepted += 1
            
            samples[i] = current_position
            energies[i] = current_energy
        
        return {
            'samples': samples,
            'energies': energies,
            'acceptance_rate': n_accepted / n_samples
        }


class VariationalBayes:
    """변분 베이즈 추론"""
    
    def __init__(self, log_joint: Callable, variational_family: str = 'normal'):
        self.log_joint = log_joint
        self.variational_family = variational_family
    
    def mean_field_normal(self, data: np.ndarray, n_iterations: int = 1000,
                         learning_rate: float = 0.01) -> dict:
        """평균장 정규분포 변분 추론"""
        
        # 초기 변분 매개변수
        dimension = len(data) if hasattr(data, '__len__') else 1
        mu = np.random.randn(dimension)
        log_sigma = np.random.randn(dimension)
        
        elbo_history = []
        
        for iteration in range(n_iterations):
            # 현재 변분 분포에서 샘플링
            n_samples = 100
            epsilon = np.random.standard_normal((n_samples, dimension))
            samples = mu + np.exp(log_sigma) * epsilon
            
            # ELBO 계산
            log_joint_vals = np.array([self.log_joint(sample, data) for sample in samples])
            log_q_vals = np.sum(stats.norm.logpdf(epsilon), axis=1)  # 표준정규분포
            
            elbo = np.mean(log_joint_vals - log_q_vals)
            elbo_history.append(elbo)
            
            # 기울기 계산 (수치적)
            def elbo_func(params):
                mu_temp, log_sigma_temp = params[:dimension], params[dimension:]
                epsilon_temp = np.random.standard_normal((50, dimension))
                samples_temp = mu_temp + np.exp(log_sigma_temp) * epsilon_temp
                
                log_joint_temp = np.array([self.log_joint(s, data) for s in samples_temp])
                log_q_temp = np.sum(stats.norm.logpdf(epsilon_temp), axis=1)
                
                return -np.mean(log_joint_temp - log_q_temp)  # 음수 (최소화)
            
            # 수치적 기울기
            current_params = np.concatenate([mu, log_sigma])
            
            # 간단한 기울기 상승
            h = 1e-5
            grad = np.zeros_like(current_params)
            
            for i in range(len(current_params)):
                params_plus = current_params.copy()
                params_minus = current_params.copy()
                params_plus[i] += h
                params_minus[i] -= h
                
                grad[i] = (elbo_func(params_minus) - elbo_func(params_plus)) / (2 * h)
            
            # 매개변수 업데이트
            mu += learning_rate * grad[:dimension]
            log_sigma += learning_rate * grad[dimension:]
            
            # 수렴 체크
            if iteration > 10 and abs(elbo_history[-1] - elbo_history[-2]) < 1e-6:
                break
        
        return {
            'variational_mean': mu,
            'variational_log_std': log_sigma,
            'variational_std': np.exp(log_sigma),
            'elbo_history': elbo_history,
            'final_elbo': elbo_history[-1],
            'converged': iteration < n_iterations - 1
        }


class ApproximateBayesianComputation:
    """근사 베이즈 계산 (ABC)"""
    
    def __init__(self, simulator: Callable, distance_func: Callable, 
                 summary_stats: Callable):
        self.simulator = simulator
        self.distance_func = distance_func
        self.summary_stats = summary_stats
    
    def abc_rejection(self, observed_data: np.ndarray, prior_sampler: Callable,
                     tolerance: float, n_samples: int = 10000) -> dict:
        """ABC 거부 샘플링"""
        
        accepted_params = []
        distances = []
        n_simulations = 0
        
        observed_summary = self.summary_stats(observed_data)
        
        while len(accepted_params) < n_samples:
            # 사전분포에서 매개변수 샘플링
            theta = prior_sampler()
            
            # 시뮬레이션 데이터 생성
            simulated_data = self.simulator(theta)
            simulated_summary = self.summary_stats(simulated_data)
            
            # 거리 계산
            distance = self.distance_func(observed_summary, simulated_summary)
            distances.append(distance)
            n_simulations += 1
            
            # 수용/거부
            if distance <= tolerance:
                accepted_params.append(theta)
            
            # 너무 많은 시도 방지
            if n_simulations > n_samples * 1000:
                break
        
        acceptance_rate = len(accepted_params) / n_simulations
        
        return {
            'accepted_parameters': np.array(accepted_params),
            'acceptance_rate': acceptance_rate,
            'n_simulations': n_simulations,
            'distances': distances,
            'tolerance': tolerance
        }
    
    def abc_mcmc(self, observed_data: np.ndarray, prior_log_density: Callable,
                proposal_cov: np.ndarray, initial_theta: np.ndarray,
                tolerance: float, n_samples: int = 1000) -> dict:
        """ABC-MCMC"""
        
        samples = []
        current_theta = initial_theta.copy()
        
        # 현재 상태의 시뮬레이션
        observed_summary = self.summary_stats(observed_data)
        current_sim = self.simulator(current_theta)
        current_summary = self.summary_stats(current_sim)
        current_distance = self.distance_func(observed_summary, current_summary)
        
        n_accepted = 0
        
        for i in range(n_samples):
            # 제안 매개변수
            proposal_theta = np.random.multivariate_normal(current_theta, proposal_cov)
            
            # 시뮬레이션
            proposal_sim = self.simulator(proposal_theta)
            proposal_summary = self.summary_stats(proposal_sim)
            proposal_distance = self.distance_func(observed_summary, proposal_summary)
            
            # 수용 여부 결정
            if proposal_distance <= tolerance:
                # 사전분포 비율
                log_prior_ratio = (prior_log_density(proposal_theta) - 
                                 prior_log_density(current_theta))
                alpha = min(1.0, np.exp(log_prior_ratio))
                
                if np.random.random() < alpha:
                    current_theta = proposal_theta
                    current_distance = proposal_distance
                    n_accepted += 1
            
            samples.append(current_theta.copy())
        
        return {
            'samples': np.array(samples),
            'acceptance_rate': n_accepted / n_samples,
            'final_distance': current_distance
        }


class BayesianLinearRegression:
    """베이즈 선형회귀 (깁스 샘플링 예제)"""
    
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = X
        self.y = y
        self.n, self.p = X.shape
    
    def gibbs_sampling(self, n_samples: int = 5000, 
                      alpha_prior: float = 1.0, beta_prior: float = 1.0) -> dict:
        """깁스 샘플링으로 베이즈 선형회귀"""
        
        # 초기값
        sigma2 = 1.0
        beta = np.zeros(self.p)
        
        # 저장할 샘플들
        beta_samples = np.zeros((n_samples, self.p))
        sigma2_samples = np.zeros(n_samples)
        
        # 사전분포 매개변수
        V0_inv = np.eye(self.p)  # 사전분포 정밀도
        
        for i in range(n_samples):
            # β 업데이트 (조건부: σ² 주어짐)
            V_n_inv = V0_inv + (1/sigma2) * self.X.T @ self.X
            V_n = np.linalg.inv(V_n_inv)
            m_n = (1/sigma2) * V_n @ self.X.T @ self.y
            
            beta = np.random.multivariate_normal(m_n, V_n)
            
            # σ² 업데이트 (조건부: β 주어짐)
            residuals = self.y - self.X @ beta
            alpha_n = alpha_prior + self.n / 2
            beta_n = beta_prior + 0.5 * np.sum(residuals**2)
            
            sigma2 = 1 / np.random.gamma(alpha_n, 1/beta_n)
            
            # 샘플 저장
            beta_samples[i] = beta
            sigma2_samples[i] = sigma2
        
        return {
            'beta_samples': beta_samples,
            'sigma2_samples': sigma2_samples,
            'posterior_mean_beta': np.mean(beta_samples, axis=0),
            'posterior_std_beta': np.std(beta_samples, axis=0),
            'posterior_mean_sigma2': np.mean(sigma2_samples),
            'posterior_std_sigma2': np.std(sigma2_samples)
        }


def demonstrate_computational_bayesian_methods():
    """계산 베이즈 방법론의 종합 데모"""
    print("=== 계산 베이즈 방법론 데모 ===\n")
    
    # 1. 메트로폴리스-헤이스팅스
    print("1. 메트로폴리스-헤이스팅스 샘플링")
    
    # 이변수 정규분포 타겟
    def log_posterior_2d(theta):
        mu = np.array([1.0, -0.5])
        cov = np.array([[1.0, 0.7], [0.7, 1.0]])
        diff = theta - mu
        return -0.5 * diff.T @ np.linalg.inv(cov) @ diff
    
    proposal_cov = 0.5 * np.eye(2)
    mh = MetropolisHastings(log_posterior_2d, proposal_cov)
    
    mh_result = mh.sample(n_samples=5000, initial_state=np.array([0.0, 0.0]))
    
    print(f"MH 수용률: {mh_result['acceptance_rate']:.3f}")
    print(f"사후 평균: {np.mean(mh_result['samples'], axis=0)}")
    print(f"사후 표준편차: {np.std(mh_result['samples'], axis=0)}")
    
    # Gelman-Rubin 진단 (다중 체인)
    chains = []
    for _ in range(4):
        initial = np.random.randn(2)
        chain_result = mh.sample(n_samples=2000, initial_state=initial, adapt=False)
        chains.append(chain_result['samples'][:, 0])  # 첫 번째 성분만
    
    r_hat = MCMCDiagnostics.gelman_rubin_statistic(chains)
    print(f"Gelman-Rubin R̂: {r_hat:.4f}")
    
    # 2. 깁스 샘플링 (베이즈 선형회귀)
    print("\n2. 깁스 샘플링 - 베이즈 선형회귀")
    
    # 예제 데이터 생성
    np.random.seed(42)
    n, p = 100, 3
    X = np.column_stack([np.ones(n), np.random.randn(n, p-1)])
    true_beta = np.array([1.0, 2.0, -1.5])
    y = X @ true_beta + 0.5 * np.random.randn(n)
    
    blr = BayesianLinearRegression(X, y)
    gibbs_result = blr.gibbs_sampling(n_samples=3000)
    
    print(f"실제 β: {true_beta}")
    print(f"사후 평균 β: {gibbs_result['posterior_mean_beta']}")
    print(f"사후 표준편차 β: {gibbs_result['posterior_std_beta']}")
    print(f"사후 평균 σ²: {gibbs_result['posterior_mean_sigma2']:.4f}")
    
    # 3. 해밀토니안 몬테카를로
    print("\n3. 해밀토니안 몬테카를로")
    
    def grad_log_posterior_2d(theta):
        mu = np.array([1.0, -0.5])
        cov = np.array([[1.0, 0.7], [0.7, 1.0]])
        diff = theta - mu
        return -np.linalg.inv(cov) @ diff
    
    hmc = HamiltonianMonteCarlo(log_posterior_2d, grad_log_posterior_2d)
    hmc_result = hmc.sample(n_samples=2000, initial_position=np.array([0.0, 0.0]),
                           step_size=0.1, n_leapfrog=20)
    
    print(f"HMC 수용률: {hmc_result['acceptance_rate']:.3f}")
    print(f"HMC 사후 평균: {np.mean(hmc_result['samples'], axis=0)}")
    
    # 유효 표본 크기 비교
    mh_ess = MCMCDiagnostics.effective_sample_size(mh_result['samples'][:, 0])
    hmc_ess = MCMCDiagnostics.effective_sample_size(hmc_result['samples'][:, 0])
    
    print(f"MH 유효 표본 크기: {mh_ess:.0f}")
    print(f"HMC 유효 표본 크기: {hmc_ess:.0f}")
    
    # 4. 변분 베이즈
    print("\n4. 변분 베이즈")
    
    # 단순한 베이즈 추론 문제
    observed_data = np.random.normal(2.0, 1.0, 50)
    
    def log_joint_normal(theta, data):
        mu, log_sigma = theta
        sigma = np.exp(log_sigma)
        # 우도 + 사전분포
        log_likelihood = np.sum(stats.norm.logpdf(data, mu, sigma))
        log_prior_mu = stats.norm.logpdf(mu, 0, 10)
        log_prior_sigma = stats.norm.logpdf(log_sigma, 0, 1)
        return log_likelihood + log_prior_mu + log_prior_sigma
    
    vb = VariationalBayes(log_joint_normal)
    vb_result = vb.mean_field_normal(observed_data, n_iterations=500)
    
    print(f"변분 평균: {vb_result['variational_mean']}")
    print(f"변분 표준편차: {vb_result['variational_std']}")
    print(f"최종 ELBO: {vb_result['final_elbo']:.2f}")
    
    # 5. ABC (근사 베이즈 계산)
    print("\n5. 근사 베이즈 계산 (ABC)")
    
    # 간단한 예제: 정규분포의 평균 추정
    observed_abc = np.random.normal(3.0, 1.0, 20)
    
    def simulator_normal(theta):
        mu = theta[0]
        return np.random.normal(mu, 1.0, 20)
    
    def distance_euclidean(x, y):
        return np.linalg.norm(x - y)
    
    def summary_mean(data):
        return np.array([np.mean(data)])
    
    def prior_sampler_normal():
        return np.array([np.random.normal(0, 5)])
    
    abc = ApproximateBayesianComputation(simulator_normal, distance_euclidean, summary_mean)
    abc_result = abc.abc_rejection(observed_abc, prior_sampler_normal, 
                                  tolerance=0.5, n_samples=1000)
    
    print(f"ABC 수용률: {abc_result['acceptance_rate']:.4f}")
    print(f"ABC 사후 평균: {np.mean(abc_result['accepted_parameters']):.3f}")
    print(f"관측 데이터 평균: {np.mean(observed_abc):.3f}")
    
    return {
        'metropolis_hastings': mh_result,
        'gibbs_sampling': gibbs_result,
        'hamiltonian_mc': hmc_result,
        'variational_bayes': vb_result,
        'abc': abc_result,
        'diagnostics': {
            'gelman_rubin': r_hat,
            'effective_sample_sizes': {'mh': mh_ess, 'hmc': hmc_ess}
        }
    }


def visualization_computational_methods():
    """계산 베이즈 방법론 시각화"""
    fig, axes = plt.subplots(3, 3, figsize=(18, 15))
    
    # 1. 메트로폴리스-헤이스팅스 트레이스 플롯
    def log_posterior_2d(theta):
        mu = np.array([1.0, -0.5])
        cov = np.array([[1.0, 0.7], [0.7, 1.0]])
        diff = theta - mu
        return -0.5 * diff.T @ np.linalg.inv(cov) @ diff
    
    mh = MetropolisHastings(log_posterior_2d, 0.5 * np.eye(2))
    mh_result = mh.sample(n_samples=3000, initial_state=np.array([0.0, 0.0]))
    
    axes[0, 0].plot(mh_result['samples'][:, 0])
    axes[0, 0].set_title('MH 트레이스 플롯 (θ₁)')
    axes[0, 0].set_xlabel('반복')
    axes[0, 0].set_ylabel('θ₁')
    axes[0, 0].grid(True)
    
    # 2. MH vs HMC 비교
    def grad_log_posterior_2d(theta):
        mu = np.array([1.0, -0.5])
        cov = np.array([[1.0, 0.7], [0.7, 1.0]])
        return -np.linalg.inv(cov) @ (theta - mu)
    
    hmc = HamiltonianMonteCarlo(log_posterior_2d, grad_log_posterior_2d)
    hmc_result = hmc.sample(n_samples=1000, initial_position=np.array([0.0, 0.0]))
    
    axes[0, 1].scatter(mh_result['samples'][::10, 0], mh_result['samples'][::10, 1], 
                      alpha=0.5, s=1, label='MH')
    axes[0, 1].scatter(hmc_result['samples'][:, 0], hmc_result['samples'][:, 1], 
                      alpha=0.5, s=1, label='HMC')
    axes[0, 1].set_title('MH vs HMC 샘플 비교')
    axes[0, 1].set_xlabel('θ₁')
    axes[0, 1].set_ylabel('θ₂')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # 3. 수용률 히스토리
    if mh_result['acceptance_history']:
        axes[0, 2].plot(mh_result['acceptance_history'])
        axes[0, 2].axhline(y=0.234, color='r', linestyle='--', label='이론적 최적값')
        axes[0, 2].set_title('MH 수용률 변화')
        axes[0, 2].set_xlabel('적응 구간')
        axes[0, 2].set_ylabel('수용률')
        axes[0, 2].legend()
        axes[0, 2].grid(True)
    
    # 4. 깁스 샘플링 - 베이즈 선형회귀
    np.random.seed(42)
    n, p = 100, 3
    X = np.column_stack([np.ones(n), np.random.randn(n, p-1)])
    true_beta = np.array([1.0, 2.0, -1.5])
    y = X @ true_beta + 0.5 * np.random.randn(n)
    
    blr = BayesianLinearRegression(X, y)
    gibbs_result = blr.gibbs_sampling(n_samples=2000)
    
    axes[1, 0].plot(gibbs_result['beta_samples'][:, 1])
    axes[1, 0].axhline(y=true_beta[1], color='r', linestyle='--', label='참값')
    axes[1, 0].set_title('깁스 샘플링: β₁ 트레이스')
    axes[1, 0].set_xlabel('반복')
    axes[1, 0].set_ylabel('β₁')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # 5. 사후분포 비교
    axes[1, 1].hist(gibbs_result['beta_samples'][:, 1], bins=50, alpha=0.7, 
                   density=True, label='사후분포')
    axes[1, 1].axvline(x=true_beta[1], color='r', linestyle='--', label='참값')
    axes[1, 1].axvline(x=np.mean(gibbs_result['beta_samples'][:, 1]), 
                      color='g', linestyle=':', label='사후 평균')
    axes[1, 1].set_title('β₁ 사후분포')
    axes[1, 1].set_xlabel('β₁')
    axes[1, 1].set_ylabel('밀도')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    # 6. HMC 에너지 플롯
    axes[1, 2].plot(hmc_result['energies'])
    axes[1, 2].set_title('HMC 해밀토니안 에너지')
    axes[1, 2].set_xlabel('반복')
    axes[1, 2].set_ylabel('에너지')
    axes[1, 2].grid(True)
    
    # 7. 변분 베이즈 ELBO
    observed_data = np.random.normal(2.0, 1.0, 50)
    
    def log_joint_normal(theta, data):
        mu, log_sigma = theta
        sigma = np.exp(log_sigma)
        log_likelihood = np.sum(stats.norm.logpdf(data, mu, sigma))
        log_prior_mu = stats.norm.logpdf(mu, 0, 10)
        log_prior_sigma = stats.norm.logpdf(log_sigma, 0, 1)
        return log_likelihood + log_prior_mu + log_prior_sigma
    
    vb = VariationalBayes(log_joint_normal)
    vb_result = vb.mean_field_normal(observed_data, n_iterations=300)
    
    axes[2, 0].plot(vb_result['elbo_history'])
    axes[2, 0].set_title('변분 베이즈 ELBO 수렴')
    axes[2, 0].set_xlabel('반복')
    axes[2, 0].set_ylabel('ELBO')
    axes[2, 0].grid(True)
    
    # 8. 자기상관함수
    def autocorrelation(x, max_lag=100):
        n = len(x)
        x_centered = x - np.mean(x)
        autocorr = []
        
        for lag in range(max_lag):
            if lag == 0:
                autocorr.append(1.0)
            else:
                c_lag = np.mean(x_centered[:-lag] * x_centered[lag:])
                c_0 = np.var(x_centered)
                autocorr.append(c_lag / c_0 if c_0 > 0 else 0)
        
        return autocorr
    
    mh_autocorr = autocorrelation(mh_result['samples'][:, 0])
    hmc_autocorr = autocorrelation(hmc_result['samples'][:, 0])
    
    lags = range(len(mh_autocorr))
    axes[2, 1].plot(lags, mh_autocorr, label='MH')
    axes[2, 1].plot(lags, hmc_autocorr, label='HMC')
    axes[2, 1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    axes[2, 1].set_title('자기상관함수 비교')
    axes[2, 1].set_xlabel('지연 (lag)')
    axes[2, 1].set_ylabel('자기상관')
    axes[2, 1].legend()
    axes[2, 1].grid(True)
    
    # 9. ABC 거리 분포
    observed_abc = np.random.normal(3.0, 1.0, 20)
    
    def simulator_normal(theta):
        return np.random.normal(theta[0], 1.0, 20)
    
    def distance_euclidean(x, y):
        return np.linalg.norm(x - y)
    
    def summary_mean(data):
        return np.array([np.mean(data)])
    
    def prior_sampler_normal():
        return np.array([np.random.normal(0, 5)])
    
    abc = ApproximateBayesianComputation(simulator_normal, distance_euclidean, summary_mean)
    abc_result = abc.abc_rejection(observed_abc, prior_sampler_normal, 
                                  tolerance=1.0, n_samples=500)
    
    if len(abc_result['accepted_parameters']) > 0:
        axes[2, 2].hist(abc_result['accepted_parameters'][:, 0], bins=30, 
                       alpha=0.7, density=True, label='ABC 사후')
        axes[2, 2].axvline(x=np.mean(observed_abc), color='r', 
                          linestyle='--', label='관측 평균')
        axes[2, 2].set_title('ABC 사후분포')
        axes[2, 2].set_xlabel('μ')
        axes[2, 2].set_ylabel('밀도')
        axes[2, 2].legend()
        axes[2, 2].grid(True)
    
    plt.tight_layout()
    plt.savefig('day72_computational_bayesian_methods_visualization.png', 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    return "시각화 완료: day72_computational_bayesian_methods_visualization.png"


if __name__ == "__main__":
    print("Day 72: 계산 베이즈 방법론")
    print("="*60)
    
    # 종합 데모 실행
    results = demonstrate_computational_bayesian_methods()
    
    print("\n=== 계산 베이즈 방법론 요약 ===")
    print("✓ 메트로폴리스-헤이스팅스: 일반적 MCMC 방법")
    print("✓ 깁스 샘플링: 조건부 분포 활용")
    print("✓ 해밀토니안 몬테카를로: 효율적 고차원 샘플링")
    print("✓ 변분 베이즈: 빠른 근사 추론")
    print("✓ ABC: 우도가 없는 상황에서의 추론")
    print("✓ MCMC 진단: 수렴성과 혼합 평가")
    
    # 시각화 생성
    visualization_result = visualization_computational_methods()
    print(f"\n{visualization_result}")
    
    print("\n=== 계산 방법론 선택 가이드 ===")
    print("• 저차원 + 표준적 문제 → 메트로폴리스-헤이스팅스")
    print("• 조건부 분포가 알려진 경우 → 깁스 샘플링")
    print("• 고차원 + 연속 매개변수 → HMC/NUTS")
    print("• 대규모 데이터 + 속도 중시 → 변분 베이즈")
    print("• 복잡한 모델 + 우도 계산 불가 → ABC")
    
    print("\n다음: Day 73 - 베이즈 모델링과 계층적 모델")