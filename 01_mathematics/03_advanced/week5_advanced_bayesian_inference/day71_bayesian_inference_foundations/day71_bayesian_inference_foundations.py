"""
Day 71: 베이즈 추론의 이론적 기초 (Foundations of Bayesian Inference)
고급 수학 과정 - Week 5, Day 71

베이즈 추론의 이론적 기초를 구현하고 다양한 베이즈 방법론을 탐구합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats, integrate, optimize
from scipy.special import gamma, digamma, polygamma, beta as beta_func
import seaborn as sns
from typing import Callable, List, Tuple, Union, Optional, Dict
from dataclasses import dataclass
import pandas as pd
from abc import ABC, abstractmethod
import warnings
warnings.filterwarnings('ignore')


class BayesianInference:
    """베이즈 추론의 기본 클래스"""
    
    def __init__(self, seed: int = 42):
        np.random.seed(seed)
        
    def bayes_theorem_continuous(self, likelihood_func: Callable, 
                                prior_func: Callable, 
                                data: np.ndarray,
                                theta_range: np.ndarray) -> dict:
        """연속형 베이즈 정리 구현"""
        
        # 우도함수 계산
        likelihood_values = np.array([likelihood_func(theta, data) for theta in theta_range])
        
        # 사전분포 계산
        prior_values = np.array([prior_func(theta) for theta in theta_range])
        
        # 분자: 우도 × 사전분포
        numerator = likelihood_values * prior_values
        
        # 분모: 주변우도 (수치적분)
        marginal_likelihood = integrate.trapz(numerator, theta_range)
        
        # 사후분포
        posterior_values = numerator / marginal_likelihood
        
        # 사후 통계량들
        posterior_mean = integrate.trapz(theta_range * posterior_values, theta_range)
        posterior_var = integrate.trapz((theta_range - posterior_mean)**2 * posterior_values, theta_range)
        
        # MAP 추정량
        map_index = np.argmax(posterior_values)
        map_estimate = theta_range[map_index]
        
        return {
            'theta_range': theta_range,
            'likelihood': likelihood_values,
            'prior': prior_values,
            'posterior': posterior_values,
            'marginal_likelihood': marginal_likelihood,
            'posterior_mean': posterior_mean,
            'posterior_var': posterior_var,
            'posterior_std': np.sqrt(posterior_var),
            'map_estimate': map_estimate
        }
    
    def sequential_bayesian_update(self, initial_prior: Callable,
                                  likelihood_func: Callable,
                                  data_sequence: List[np.ndarray],
                                  theta_range: np.ndarray) -> dict:
        """순차적 베이즈 업데이트"""
        
        updates = []
        current_prior = initial_prior
        
        for i, data_point in enumerate(data_sequence):
            # 현재 데이터에 대한 베이즈 업데이트
            result = self.bayes_theorem_continuous(
                likelihood_func, current_prior, data_point, theta_range
            )
            
            updates.append({
                'step': i + 1,
                'data': data_point,
                'prior': result['prior'],
                'likelihood': result['likelihood'],
                'posterior': result['posterior'],
                'posterior_mean': result['posterior_mean'],
                'posterior_std': result['posterior_std']
            })
            
            # 다음 스텝을 위해 사후분포를 사전분포로 설정
            posterior_values = result['posterior']
            
            def new_prior(theta):
                # 선형 보간을 사용한 근사
                return np.interp(theta, theta_range, posterior_values)
            
            current_prior = new_prior
        
        return {
            'updates': updates,
            'final_posterior': updates[-1]['posterior'] if updates else None,
            'theta_range': theta_range,
            'convergence_analysis': self._analyze_convergence(updates)
        }
    
    def _analyze_convergence(self, updates: List[dict]) -> dict:
        """수렴성 분석"""
        if len(updates) < 2:
            return {'converged': False, 'reason': 'insufficient_data'}
        
        means = [update['posterior_mean'] for update in updates]
        stds = [update['posterior_std'] for update in updates]
        
        # 평균의 변화율
        mean_changes = [abs(means[i] - means[i-1]) for i in range(1, len(means))]
        
        # 표준편차의 변화율
        std_changes = [abs(stds[i] - stds[i-1]) for i in range(1, len(stds))]
        
        # 수렴 기준
        mean_threshold = 0.01
        std_threshold = 0.01
        
        converged = (
            len(mean_changes) >= 3 and
            all(change < mean_threshold for change in mean_changes[-3:]) and
            all(change < std_threshold for change in std_changes[-3:])
        )
        
        return {
            'converged': converged,
            'mean_changes': mean_changes,
            'std_changes': std_changes,
            'final_mean': means[-1],
            'final_std': stds[-1]
        }


class ConjugatePriors:
    """켤레 사전분포 분석"""
    
    def beta_binomial_conjugate(self, alpha_prior: float, beta_prior: float,
                               successes: int, trials: int) -> dict:
        """베타-이항 켤레 분석"""
        
        # 사전분포
        prior_alpha, prior_beta = alpha_prior, beta_prior
        
        # 사후분포 매개변수
        posterior_alpha = prior_alpha + successes
        posterior_beta = prior_beta + trials - successes
        
        # 사전분포 통계량
        prior_mean = prior_alpha / (prior_alpha + prior_beta)
        prior_var = (prior_alpha * prior_beta) / ((prior_alpha + prior_beta)**2 * (prior_alpha + prior_beta + 1))
        
        # 사후분포 통계량
        posterior_mean = posterior_alpha / (posterior_alpha + posterior_beta)
        posterior_var = (posterior_alpha * posterior_beta) / ((posterior_alpha + posterior_beta)**2 * (posterior_alpha + posterior_beta + 1))
        
        # 신용구간 (95%)
        credible_interval = stats.beta.interval(0.95, posterior_alpha, posterior_beta)
        
        # 예측분포 (다음 시행에서 성공할 확률)
        predictive_prob = posterior_alpha / (posterior_alpha + posterior_beta)
        
        return {
            'prior_parameters': (prior_alpha, prior_beta),
            'posterior_parameters': (posterior_alpha, posterior_beta),
            'prior_mean': prior_mean,
            'prior_var': prior_var,
            'posterior_mean': posterior_mean,
            'posterior_var': posterior_var,
            'posterior_std': np.sqrt(posterior_var),
            'credible_interval': credible_interval,
            'predictive_probability': predictive_prob,
            'data': {'successes': successes, 'trials': trials}
        }
    
    def gamma_poisson_conjugate(self, alpha_prior: float, beta_prior: float,
                               observations: np.ndarray) -> dict:
        """감마-푸아송 켤레 분석"""
        
        n = len(observations)
        sum_x = np.sum(observations)
        
        # 사후분포 매개변수
        posterior_alpha = alpha_prior + sum_x
        posterior_beta = beta_prior + n
        
        # 사전분포 통계량
        prior_mean = alpha_prior / beta_prior
        prior_var = alpha_prior / (beta_prior**2)
        
        # 사후분포 통계량
        posterior_mean = posterior_alpha / posterior_beta
        posterior_var = posterior_alpha / (posterior_beta**2)
        
        # 신용구간
        credible_interval = stats.gamma.interval(0.95, posterior_alpha, scale=1/posterior_beta)
        
        # 예측분포 (음이항분포)
        # 다음 관측값의 예측 평균
        predictive_mean = posterior_mean
        predictive_var = posterior_mean + posterior_var
        
        return {
            'prior_parameters': (alpha_prior, beta_prior),
            'posterior_parameters': (posterior_alpha, posterior_beta),
            'prior_mean': prior_mean,
            'prior_var': prior_var,
            'posterior_mean': posterior_mean,
            'posterior_var': posterior_var,
            'posterior_std': np.sqrt(posterior_var),
            'credible_interval': credible_interval,
            'predictive_mean': predictive_mean,
            'predictive_var': predictive_var,
            'data': {'observations': observations, 'n': n, 'sum': sum_x}
        }
    
    def normal_normal_conjugate(self, mu_prior: float, tau2_prior: float,
                               observations: np.ndarray, sigma2_known: float) -> dict:
        """정규-정규 켤레 분석 (알려진 분산)"""
        
        n = len(observations)
        x_bar = np.mean(observations)
        
        # 정밀도 (precision) = 1/분산
        precision_prior = 1 / tau2_prior
        precision_likelihood = n / sigma2_known
        
        # 사후분포 매개변수
        precision_posterior = precision_prior + precision_likelihood
        tau2_posterior = 1 / precision_posterior
        
        mu_posterior = (precision_prior * mu_prior + precision_likelihood * x_bar) / precision_posterior
        
        # 신용구간
        credible_interval = stats.norm.interval(0.95, mu_posterior, np.sqrt(tau2_posterior))
        
        # 예측분포
        predictive_var = sigma2_known + tau2_posterior
        predictive_interval = stats.norm.interval(0.95, mu_posterior, np.sqrt(predictive_var))
        
        return {
            'prior_parameters': (mu_prior, tau2_prior),
            'posterior_parameters': (mu_posterior, tau2_posterior),
            'posterior_mean': mu_posterior,
            'posterior_var': tau2_posterior,
            'posterior_std': np.sqrt(tau2_posterior),
            'credible_interval': credible_interval,
            'predictive_mean': mu_posterior,
            'predictive_var': predictive_var,
            'predictive_interval': predictive_interval,
            'data': {'observations': observations, 'n': n, 'mean': x_bar, 'known_variance': sigma2_known}
        }


class NonInformativePriors:
    """비정보적 사전분포"""
    
    def jeffreys_prior_binomial(self, p_range: np.ndarray) -> dict:
        """이항분포의 제프리스 사전분포"""
        
        # Fisher 정보: I(p) = n/(p(1-p))
        # 제프리스 사전분포: π(p) ∝ sqrt(I(p)) ∝ p^(-1/2)(1-p)^(-1/2)
        # 이는 Beta(1/2, 1/2)와 같음
        
        jeffreys_prior = stats.beta(0.5, 0.5)
        prior_values = jeffreys_prior.pdf(p_range)
        
        # 균등 사전분포와 비교
        uniform_prior = np.ones_like(p_range)
        
        return {
            'p_range': p_range,
            'jeffreys_prior': prior_values,
            'uniform_prior': uniform_prior,
            'jeffreys_parameters': (0.5, 0.5),
            'interpretation': 'Beta(1/2, 1/2) - arc-sine distribution'
        }
    
    def jeffreys_prior_poisson(self, lambda_range: np.ndarray) -> dict:
        """푸아송분포의 제프리스 사전분포"""
        
        # Fisher 정보: I(λ) = 1/λ
        # 제프리스 사전분포: π(λ) ∝ 1/sqrt(λ)
        
        jeffreys_prior = 1 / np.sqrt(lambda_range + 1e-10)  # 0에서의 발산 방지
        jeffreys_prior = jeffreys_prior / integrate.trapz(jeffreys_prior, lambda_range)
        
        # 균등 사전분포와 비교
        uniform_prior = np.ones_like(lambda_range)
        uniform_prior = uniform_prior / integrate.trapz(uniform_prior, lambda_range)
        
        return {
            'lambda_range': lambda_range,
            'jeffreys_prior': jeffreys_prior,
            'uniform_prior': uniform_prior,
            'fisher_information': 1 / (lambda_range + 1e-10),
            'interpretation': 'Improper prior ∝ λ^(-1/2)'
        }
    
    def jeffreys_prior_normal(self, theta_range: np.ndarray, known_variance: bool = True) -> dict:
        """정규분포의 제프리스 사전분포"""
        
        if known_variance:
            # 분산이 알려진 경우: 평균에 대한 제프리스 사전분포는 균등분포
            jeffreys_prior = np.ones_like(theta_range)
            jeffreys_prior = jeffreys_prior / integrate.trapz(jeffreys_prior, theta_range)
            
            interpretation = "Uniform prior on μ when σ² is known"
            
        else:
            # 분산이 미지인 경우는 더 복잡하므로 단순화된 버전 제시
            # 실제로는 π(μ, σ²) ∝ 1/σ²
            jeffreys_prior = np.ones_like(theta_range)  # μ에 대해서는 균등
            jeffreys_prior = jeffreys_prior / integrate.trapz(jeffreys_prior, theta_range)
            
            interpretation = "Simplified: uniform on μ, 1/σ² on variance"
        
        return {
            'theta_range': theta_range,
            'jeffreys_prior': jeffreys_prior,
            'known_variance': known_variance,
            'interpretation': interpretation
        }
    
    def reference_prior_example(self, model_type: str = 'normal') -> dict:
        """참조 사전분포 예시"""
        
        if model_type == 'normal':
            # 정규분포의 경우 제프리스 사전분포와 참조 사전분포가 같음
            result = {
                'model': 'Normal distribution',
                'reference_prior': 'Same as Jeffreys prior',
                'form': 'π(μ, σ²) ∝ 1/σ²',
                'properties': [
                    'Invariant under location transformations',
                    'Proper marginal for μ given data',
                    'Improper marginal for σ²'
                ]
            }
        elif model_type == 'exponential':
            # 지수분포의 참조 사전분포
            result = {
                'model': 'Exponential distribution',
                'reference_prior': 'π(λ) ∝ 1/λ',
                'form': 'Same as Jeffreys prior',
                'properties': [
                    'Scale invariant',
                    'Improper prior',
                    'Leads to proper posterior with data'
                ]
            }
        
        return result


class BayesianModelSelection:
    """베이즈 모델 선택"""
    
    def bayes_factor_calculation(self, data: np.ndarray, 
                                model1_params: dict, 
                                model2_params: dict) -> dict:
        """베이즈 인자 계산"""
        
        # 모델 1: 정규분포
        if model1_params['type'] == 'normal':
            mu1, sigma1 = model1_params['mu'], model1_params['sigma']
            log_likelihood1 = np.sum(stats.norm.logpdf(data, mu1, sigma1))
            
        # 모델 2: t-분포
        elif model2_params['type'] == 't':
            df2, loc2, scale2 = model2_params['df'], model2_params['loc'], model2_params['scale']
            log_likelihood2 = np.sum(stats.t.logpdf(data, df2, loc2, scale2))
        
        # 단순화된 베이즈 인자 (동등한 사전분포 가정)
        if 'normal' in [model1_params.get('type'), model2_params.get('type')]:
            # 실제로는 주변우도를 계산해야 하지만 여기서는 단순화
            
            # 모델 1 (정규분포)에 대한 BIC 근사
            n = len(data)
            k1 = 2  # 매개변수 개수
            k2 = 3  # 매개변수 개수
            
            if model1_params['type'] == 'normal':
                # MLE 계산
                mu1_mle = np.mean(data)
                sigma1_mle = np.std(data, ddof=1)
                log_lik1 = np.sum(stats.norm.logpdf(data, mu1_mle, sigma1_mle))
                bic1 = -2 * log_lik1 + k1 * np.log(n)
            
            if model2_params['type'] == 't':
                # t-분포에 대한 MLE는 복잡하므로 근사
                df_est = 5  # 가정
                loc_est = np.mean(data)
                scale_est = np.std(data, ddof=1)
                log_lik2 = np.sum(stats.t.logpdf(data, df_est, loc_est, scale_est))
                bic2 = -2 * log_lik2 + k2 * np.log(n)
            
            # BIC 기반 근사 베이즈 인자
            log_bf = (bic2 - bic1) / 2
            bayes_factor = np.exp(log_bf)
            
        return {
            'bayes_factor_12': bayes_factor,
            'log_bayes_factor': log_bf,
            'bic1': bic1,
            'bic2': bic2,
            'interpretation': self._interpret_bayes_factor(bayes_factor),
            'evidence_strength': self._bf_evidence_strength(bayes_factor)
        }
    
    def _interpret_bayes_factor(self, bf: float) -> str:
        """베이즈 인자 해석"""
        if bf > 100:
            return "Very strong evidence for Model 1"
        elif bf > 30:
            return "Strong evidence for Model 1"
        elif bf > 10:
            return "Substantial evidence for Model 1"
        elif bf > 3:
            return "Weak evidence for Model 1"
        elif bf > 1:
            return "Barely worth mentioning evidence for Model 1"
        elif bf > 1/3:
            return "Barely worth mentioning evidence for Model 2"
        elif bf > 1/10:
            return "Weak evidence for Model 2"
        elif bf > 1/30:
            return "Substantial evidence for Model 2"
        elif bf > 1/100:
            return "Strong evidence for Model 2"
        else:
            return "Very strong evidence for Model 2"
    
    def _bf_evidence_strength(self, bf: float) -> str:
        """증거 강도 분류"""
        log_bf = np.log10(bf)
        if abs(log_bf) < 0.5:
            return "Inconclusive"
        elif abs(log_bf) < 1:
            return "Weak"
        elif abs(log_bf) < 1.5:
            return "Substantial"
        elif abs(log_bf) < 2:
            return "Strong"
        else:
            return "Very strong"
    
    def posterior_model_probabilities(self, bayes_factors: List[float], 
                                    prior_probs: Optional[List[float]] = None) -> dict:
        """사후 모델 확률 계산"""
        
        n_models = len(bayes_factors) + 1  # 기준 모델 + 나머지 모델들
        
        if prior_probs is None:
            prior_probs = [1/n_models] * n_models
        
        # 모델 1을 기준으로 한 베이즈 인자들
        # posterior_odds_i = BF_i1 * prior_odds_i
        
        unnormalized_probs = [prior_probs[0]]  # 기준 모델
        for i, bf in enumerate(bayes_factors):
            unnormalized_probs.append(bf * prior_probs[i+1])
        
        # 정규화
        total = sum(unnormalized_probs)
        posterior_probs = [prob / total for prob in unnormalized_probs]
        
        return {
            'posterior_probabilities': posterior_probs,
            'prior_probabilities': prior_probs,
            'most_probable_model': np.argmax(posterior_probs),
            'model_odds': unnormalized_probs
        }


class BayesianEstimation:
    """베이즈 추정"""
    
    def credible_intervals(self, posterior_samples: np.ndarray, 
                          alpha: float = 0.05) -> dict:
        """신용구간 계산"""
        
        # 등꼬리 신용구간
        equal_tailed = np.percentile(posterior_samples, [100*alpha/2, 100*(1-alpha/2)])
        
        # HPD 구간 (근사)
        hpd_interval = self._compute_hpd(posterior_samples, alpha)
        
        # 기본 통계량
        posterior_mean = np.mean(posterior_samples)
        posterior_median = np.median(posterior_samples)
        posterior_mode = self._compute_mode(posterior_samples)
        
        return {
            'equal_tailed_interval': equal_tailed,
            'hpd_interval': hpd_interval,
            'posterior_mean': posterior_mean,
            'posterior_median': posterior_median,
            'posterior_mode': posterior_mode,
            'coverage_probability': 1 - alpha
        }
    
    def _compute_hpd(self, samples: np.ndarray, alpha: float) -> Tuple[float, float]:
        """HPD 구간 계산 (근사)"""
        sorted_samples = np.sort(samples)
        n = len(sorted_samples)
        
        # 신용구간에 포함될 표본 개수
        n_in_interval = int((1 - alpha) * n)
        
        # 가능한 모든 구간의 길이 계산
        interval_lengths = []
        for i in range(n - n_in_interval + 1):
            length = sorted_samples[i + n_in_interval - 1] - sorted_samples[i]
            interval_lengths.append((length, i))
        
        # 가장 짧은 구간 선택
        shortest_length, start_idx = min(interval_lengths)
        
        hpd_lower = sorted_samples[start_idx]
        hpd_upper = sorted_samples[start_idx + n_in_interval - 1]
        
        return (hpd_lower, hpd_upper)
    
    def _compute_mode(self, samples: np.ndarray) -> float:
        """사후 최빈값 계산 (커널 밀도 추정 사용)"""
        from scipy.stats import gaussian_kde
        
        kde = gaussian_kde(samples)
        x_range = np.linspace(np.min(samples), np.max(samples), 1000)
        density = kde(x_range)
        
        mode_idx = np.argmax(density)
        return x_range[mode_idx]
    
    def loss_functions(self, posterior_samples: np.ndarray, 
                      true_value: Optional[float] = None) -> dict:
        """다양한 손실함수에 대한 베이즈 추정량"""
        
        # 제곱 손실 -> 사후 평균
        squared_loss_estimate = np.mean(posterior_samples)
        
        # 절댓값 손실 -> 사후 중위수
        absolute_loss_estimate = np.median(posterior_samples)
        
        # 0-1 손실 -> 사후 최빈값
        zero_one_loss_estimate = self._compute_mode(posterior_samples)
        
        estimates = {
            'squared_loss': squared_loss_estimate,
            'absolute_loss': absolute_loss_estimate,
            'zero_one_loss': zero_one_loss_estimate
        }
        
        # 만약 참값이 주어졌다면 실제 손실 계산
        if true_value is not None:
            actual_losses = {
                'squared_loss': (squared_loss_estimate - true_value)**2,
                'absolute_loss': abs(absolute_loss_estimate - true_value),
                'zero_one_loss': 0 if zero_one_loss_estimate == true_value else 1
            }
            estimates['actual_losses'] = actual_losses
        
        return estimates


def demonstrate_bayesian_foundations():
    """베이즈 추론 기초의 종합 데모"""
    print("=== 베이즈 추론의 이론적 기초 데모 ===\n")
    
    # 1. 기본 베이즈 추론
    bi = BayesianInference()
    
    print("1. 연속형 베이즈 정리 - 정규분포 예제")
    
    # 데이터 생성
    np.random.seed(42)
    true_mu = 2.5
    observed_data = np.random.normal(true_mu, 1, 20)
    
    # 우도함수 (정규분포, 알려진 분산)
    def likelihood(mu, data):
        return np.prod(stats.norm.pdf(data, mu, 1))
    
    # 사전분포 (정규분포)
    def prior(mu):
        return stats.norm.pdf(mu, 0, 2)
    
    theta_range = np.linspace(-3, 6, 1000)
    
    bayes_result = bi.bayes_theorem_continuous(likelihood, prior, observed_data, theta_range)
    print(f"사후 평균: {bayes_result['posterior_mean']:.4f}")
    print(f"사후 표준편차: {bayes_result['posterior_std']:.4f}")
    print(f"MAP 추정량: {bayes_result['map_estimate']:.4f}")
    print(f"주변우도: {bayes_result['marginal_likelihood']:.6f}")
    
    # 2. 순차적 베이즈 업데이트
    print("\n2. 순차적 베이즈 업데이트")
    
    # 데이터를 여러 배치로 나누기
    data_batches = [observed_data[:5], observed_data[5:10], observed_data[10:15], observed_data[15:]]
    
    sequential_result = bi.sequential_bayesian_update(prior, likelihood, data_batches, theta_range)
    
    print(f"최종 사후 평균: {sequential_result['updates'][-1]['posterior_mean']:.4f}")
    print(f"수렴 여부: {sequential_result['convergence_analysis']['converged']}")
    
    # 3. 켤레 사전분포 분석
    cp = ConjugatePriors()
    
    print("\n3. 베타-이항 켤레 분석")
    beta_binom_result = cp.beta_binomial_conjugate(
        alpha_prior=2, beta_prior=2, successes=7, trials=10
    )
    
    print(f"사전 평균: {beta_binom_result['prior_mean']:.4f}")
    print(f"사후 평균: {beta_binom_result['posterior_mean']:.4f}")
    print(f"95% 신용구간: ({beta_binom_result['credible_interval'][0]:.4f}, {beta_binom_result['credible_interval'][1]:.4f})")
    
    print("\n4. 감마-푸아송 켤레 분석")
    poisson_data = np.random.poisson(3, 50)
    gamma_poisson_result = cp.gamma_poisson_conjugate(
        alpha_prior=1, beta_prior=1, observations=poisson_data
    )
    
    print(f"사전 평균: {gamma_poisson_result['prior_mean']:.4f}")
    print(f"사후 평균: {gamma_poisson_result['posterior_mean']:.4f}")
    print(f"실제 데이터 평균: {np.mean(poisson_data):.4f}")
    
    # 4. 비정보적 사전분포
    nip = NonInformativePriors()
    
    print("\n5. 제프리스 사전분포")
    p_range = np.linspace(0.01, 0.99, 100)
    jeffreys_binomial = nip.jeffreys_prior_binomial(p_range)
    print(f"이항분포의 제프리스 사전분포: {jeffreys_binomial['interpretation']}")
    
    lambda_range = np.linspace(0.1, 10, 100)
    jeffreys_poisson = nip.jeffreys_prior_poisson(lambda_range)
    print(f"푸아송분포의 제프리스 사전분포: {jeffreys_poisson['interpretation']}")
    
    # 5. 베이즈 모델 선택
    bms = BayesianModelSelection()
    
    print("\n6. 베이즈 인자와 모델 선택")
    # 정규분포 vs t-분포 데이터 생성
    model_data = np.random.normal(0, 1, 100)
    
    bf_result = bms.bayes_factor_calculation(
        model_data,
        {'type': 'normal', 'mu': 0, 'sigma': 1},
        {'type': 't', 'df': 5, 'loc': 0, 'scale': 1}
    )
    
    print(f"베이즈 인자 (정규/t): {bf_result['bayes_factor_12']:.4f}")
    print(f"해석: {bf_result['interpretation']}")
    print(f"증거 강도: {bf_result['evidence_strength']}")
    
    # 6. 베이즈 추정
    be = BayesianEstimation()
    
    print("\n7. 베이즈 추정과 신용구간")
    # 사후 샘플 생성 (정규분포에서)
    posterior_samples = np.random.normal(bayes_result['posterior_mean'], 
                                       bayes_result['posterior_std'], 10000)
    
    credible_result = be.credible_intervals(posterior_samples)
    print(f"등꼬리 95% 신용구간: ({credible_result['equal_tailed_interval'][0]:.4f}, {credible_result['equal_tailed_interval'][1]:.4f})")
    print(f"HPD 95% 신용구간: ({credible_result['hpd_interval'][0]:.4f}, {credible_result['hpd_interval'][1]:.4f})")
    
    loss_result = be.loss_functions(posterior_samples, true_mu)
    print(f"제곱 손실 추정량 (사후 평균): {loss_result['squared_loss']:.4f}")
    print(f"절댓값 손실 추정량 (사후 중위수): {loss_result['absolute_loss']:.4f}")
    
    return {
        'basic_bayes': bayes_result,
        'sequential_update': sequential_result,
        'conjugate_analysis': {
            'beta_binomial': beta_binom_result,
            'gamma_poisson': gamma_poisson_result
        },
        'noninformative_priors': {
            'jeffreys_binomial': jeffreys_binomial,
            'jeffreys_poisson': jeffreys_poisson
        },
        'model_selection': bf_result,
        'bayesian_estimation': {
            'credible_intervals': credible_result,
            'loss_functions': loss_result
        }
    }


def visualization_bayesian_foundations():
    """베이즈 추론 기초의 시각화"""
    fig, axes = plt.subplots(3, 3, figsize=(18, 15))
    
    # 1. 베이즈 정리 시각화
    np.random.seed(42)
    true_mu = 2.0
    data = np.random.normal(true_mu, 1, 15)
    
    theta_range = np.linspace(-2, 6, 1000)
    
    def likelihood(mu, data):
        return np.prod(stats.norm.pdf(data, mu, 1))
    
    def prior(mu):
        return stats.norm.pdf(mu, 0, 2)
    
    bi = BayesianInference()
    result = bi.bayes_theorem_continuous(likelihood, prior, data, theta_range)
    
    axes[0, 0].plot(theta_range, result['prior'], label='사전분포', linestyle='--')
    axes[0, 0].plot(theta_range, result['likelihood']/np.max(result['likelihood']), label='우도 (정규화)')
    axes[0, 0].plot(theta_range, result['posterior'], label='사후분포', linewidth=2)
    axes[0, 0].axvline(true_mu, color='red', linestyle=':', label='참값')
    axes[0, 0].axvline(result['posterior_mean'], color='green', linestyle=':', label='사후 평균')
    axes[0, 0].set_title('베이즈 정리: 사전분포 → 사후분포')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # 2. 순차적 업데이트
    data_batches = [data[:5], data[5:10], data[10:]]
    sequential = bi.sequential_bayesian_update(prior, likelihood, data_batches, theta_range)
    
    for i, update in enumerate(sequential['updates']):
        axes[0, 1].plot(theta_range, update['posterior'], 
                       label=f'업데이트 {i+1}', alpha=0.7)
    
    axes[0, 1].axvline(true_mu, color='red', linestyle=':', label='참값')
    axes[0, 1].set_title('순차적 베이즈 업데이트')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # 3. 켤레 사전분포 - 베타분포
    cp = ConjugatePriors()
    beta_result = cp.beta_binomial_conjugate(2, 2, 7, 10)
    
    p_range = np.linspace(0, 1, 1000)
    prior_beta = stats.beta.pdf(p_range, 2, 2)
    posterior_beta = stats.beta.pdf(p_range, beta_result['posterior_parameters'][0], 
                                   beta_result['posterior_parameters'][1])
    
    axes[0, 2].plot(p_range, prior_beta, label='사전분포 Beta(2,2)', linestyle='--')
    axes[0, 2].plot(p_range, posterior_beta, label=f'사후분포 Beta({beta_result["posterior_parameters"][0]},{beta_result["posterior_parameters"][1]})')
    axes[0, 2].axvline(7/10, color='red', linestyle=':', label='표본 비율')
    axes[0, 2].set_title('베타-이항 켤레 분석')
    axes[0, 2].legend()
    axes[0, 2].grid(True)
    
    # 4. 제프리스 사전분포
    nip = NonInformativePriors()
    jeffreys_result = nip.jeffreys_prior_binomial(p_range)
    
    axes[1, 0].plot(p_range, jeffreys_result['jeffreys_prior'], label='제프리스 사전분포')
    axes[1, 0].plot(p_range, jeffreys_result['uniform_prior'], label='균등 사전분포', linestyle='--')
    axes[1, 0].set_title('제프리스 vs 균등 사전분포')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # 5. 신용구간 비교
    be = BayesianEstimation()
    posterior_samples = np.random.normal(result['posterior_mean'], result['posterior_std'], 10000)
    credible = be.credible_intervals(posterior_samples)
    
    axes[1, 1].hist(posterior_samples, bins=50, density=True, alpha=0.7, label='사후 샘플')
    axes[1, 1].axvline(credible['equal_tailed_interval'][0], color='blue', 
                      linestyle='--', label='등꼬리 구간')
    axes[1, 1].axvline(credible['equal_tailed_interval'][1], color='blue', linestyle='--')
    axes[1, 1].axvline(credible['hpd_interval'][0], color='red', 
                      linestyle=':', label='HPD 구간')
    axes[1, 1].axvline(credible['hpd_interval'][1], color='red', linestyle=':')
    axes[1, 1].set_title('신용구간 비교')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    # 6. 베이즈 인자 시각화
    # 다양한 효과 크기에 대한 베이즈 인자
    effect_sizes = np.linspace(0, 2, 20)
    bayes_factors = []
    
    for effect in effect_sizes:
        # 단순화된 베이즈 인자 계산 (해석적)
        # H0: μ=0 vs H1: μ=effect
        # 정규 사전분포와 정규 우도 가정
        bf = np.exp(-0.5 * effect**2)  # 단순화된 계산
        bayes_factors.append(bf)
    
    axes[1, 2].plot(effect_sizes, bayes_factors)
    axes[1, 2].axhline(y=1, color='red', linestyle='--', label='BF=1 (무차별)')
    axes[1, 2].axhline(y=1/3, color='orange', linestyle=':', label='약한 증거')
    axes[1, 2].axhline(y=1/10, color='green', linestyle=':', label='강한 증거')
    axes[1, 2].set_title('효과 크기 vs 베이즈 인자')
    axes[1, 2].set_xlabel('효과 크기')
    axes[1, 2].set_ylabel('베이즈 인자 (H1/H0)')
    axes[1, 2].legend()
    axes[1, 2].grid(True)
    axes[1, 2].set_yscale('log')
    
    # 7. 감마-푸아송 켤레
    lambda_true = 3
    poisson_data = np.random.poisson(lambda_true, 30)
    gamma_result = cp.gamma_poisson_conjugate(1, 1, poisson_data)
    
    lambda_range = np.linspace(0.1, 8, 1000)
    prior_gamma = stats.gamma.pdf(lambda_range, 1, scale=1)
    posterior_gamma = stats.gamma.pdf(lambda_range, 
                                    gamma_result['posterior_parameters'][0],
                                    scale=1/gamma_result['posterior_parameters'][1])
    
    axes[2, 0].plot(lambda_range, prior_gamma, label='사전분포 Gamma(1,1)', linestyle='--')
    axes[2, 0].plot(lambda_range, posterior_gamma, label='사후분포')
    axes[2, 0].axvline(np.mean(poisson_data), color='red', linestyle=':', label='표본 평균')
    axes[2, 0].axvline(lambda_true, color='green', linestyle=':', label='참값')
    axes[2, 0].set_title('감마-푸아송 켤레 분석')
    axes[2, 0].legend()
    axes[2, 0].grid(True)
    
    # 8. 사후 분포의 수렴성
    sample_sizes = [5, 10, 20, 50, 100]
    posterior_means = []
    posterior_stds = []
    
    for n in sample_sizes:
        temp_data = np.random.normal(true_mu, 1, n)
        temp_result = bi.bayes_theorem_continuous(likelihood, prior, temp_data, theta_range)
        posterior_means.append(temp_result['posterior_mean'])
        posterior_stds.append(temp_result['posterior_std'])
    
    axes[2, 1].plot(sample_sizes, posterior_means, 'o-', label='사후 평균')
    axes[2, 1].axhline(true_mu, color='red', linestyle='--', label='참값')
    axes[2, 1].fill_between(sample_sizes, 
                          np.array(posterior_means) - np.array(posterior_stds),
                          np.array(posterior_means) + np.array(posterior_stds),
                          alpha=0.3, label='±1 표준편차')
    axes[2, 1].set_title('표본 크기와 사후분포 수렴')
    axes[2, 1].set_xlabel('표본 크기')
    axes[2, 1].set_ylabel('사후 평균')
    axes[2, 1].legend()
    axes[2, 1].grid(True)
    
    # 9. 손실함수별 추정량
    loss_functions = ['제곱 손실\n(평균)', '절댓값 손실\n(중위수)', '0-1 손실\n(최빈값)']
    estimates = [credible['posterior_mean'], credible['posterior_median'], credible['posterior_mode']]
    
    axes[2, 2].bar(loss_functions, estimates, alpha=0.7)
    axes[2, 2].axhline(true_mu, color='red', linestyle='--', label='참값')
    axes[2, 2].set_title('손실함수별 베이즈 추정량')
    axes[2, 2].set_ylabel('추정값')
    axes[2, 2].legend()
    axes[2, 2].grid(True, axis='y')
    
    plt.tight_layout()
    plt.savefig('day71_bayesian_foundations_visualization.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return "시각화 완료: day71_bayesian_foundations_visualization.png"


if __name__ == "__main__":
    print("Day 71: 베이즈 추론의 이론적 기초")
    print("="*60)
    
    # 종합 데모 실행
    results = demonstrate_bayesian_foundations()
    
    print("\n=== 베이즈 추론 기초 요약 ===")
    print("✓ 베이즈 정리의 일반화와 연속형 적용")
    print("✓ 순차적 베이즈 업데이트와 수렴성")
    print("✓ 켤레 사전분포의 해석적 장점")
    print("✓ 제프리스 사전분포와 객관적 베이즈")
    print("✓ 베이즈 인자와 모델 선택")
    print("✓ 베이즈 추정과 신용구간")
    print("✓ 손실함수와 최적 의사결정")
    
    # 시각화 생성
    visualization_result = visualization_bayesian_foundations()
    print(f"\n{visualization_result}")
    
    print("\n=== 베이즈 추론의 핵심 통찰 ===")
    print("• 사전 지식과 데이터의 논리적 결합")
    print("• 불확실성의 확률적 정량화")  
    print("• 순차적 학습과 지식 업데이트")
    print("• 모델 불확실성까지 고려한 추론")
    
    print("\n다음: Day 72 - 계산 베이즈 방법론 (MCMC, 변분추론)")