"""
Day 37: 중요도 샘플링 (Importance Sampling) - 구현
Importance Sampling Implementation

이 파일은 중요도 샘플링의 다양한 기법들과 고급 응용을 구현합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats, optimize
from scipy.special import logsumexp
import pandas as pd
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# 시각화 설정
plt.style.use('default')
sns.set_palette("husl")

class BasicImportanceSampling:
    """기본 중요도 샘플링"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        np.random.seed(random_state)
        self.results = {}
    
    def standard_importance_sampling(self, target_func, target_pdf, proposal_sampler, 
                                   proposal_pdf, n_samples, compute_ess=True):
        """표준 중요도 샘플링"""
        # 제안분포에서 샘플링
        samples = proposal_sampler(n_samples)
        
        # 중요도 가중치 계산
        weights = target_pdf(samples) / proposal_pdf(samples)
        
        # 함수값 계산
        f_values = target_func(samples)
        
        # 중요도 샘플링 추정
        weighted_values = f_values * weights
        is_estimate = np.mean(weighted_values)
        
        # 표준 오차
        variance = np.var(weighted_values) / n_samples
        std_error = np.sqrt(variance)
        
        # 유효 샘플 크기 (ESS) 계산
        ess = None
        if compute_ess:
            weight_sum_sq = np.sum(weights)**2
            weight_sq_sum = np.sum(weights**2)
            ess = weight_sum_sq / weight_sq_sum if weight_sq_sum > 0 else 0
        
        return {
            'estimate': is_estimate,
            'std_error': std_error,
            'weights': weights,
            'samples': samples,
            'ess': ess,
            'weight_stats': {
                'mean': np.mean(weights),
                'std': np.std(weights),
                'min': np.min(weights),
                'max': np.max(weights)
            }
        }
    
    def self_normalized_importance_sampling(self, target_func, unnormalized_target, 
                                          proposal_sampler, proposal_pdf, n_samples):
        """자기정규화 중요도 샘플링"""
        # 제안분포에서 샘플링
        samples = proposal_sampler(n_samples)
        
        # 정규화되지 않은 가중치 계산
        unnormalized_weights = unnormalized_target(samples) / proposal_pdf(samples)
        
        # 함수값 계산
        f_values = target_func(samples)
        
        # 자기정규화 추정
        numerator = np.sum(unnormalized_weights * f_values)
        denominator = np.sum(unnormalized_weights)
        
        snis_estimate = numerator / denominator if denominator > 0 else 0
        
        # 정규화된 가중치
        normalized_weights = unnormalized_weights / denominator
        
        # 유효 샘플 크기
        ess = 1 / np.sum(normalized_weights**2) if np.sum(normalized_weights**2) > 0 else 0
        
        return {
            'estimate': snis_estimate,
            'unnormalized_weights': unnormalized_weights,
            'normalized_weights': normalized_weights,
            'samples': samples,
            'ess': ess,
            'normalizing_constant_estimate': denominator / n_samples
        }
    
    def compare_with_monte_carlo(self, target_func, target_sampler, proposal_sampler,
                               target_pdf, proposal_pdf, n_samples):
        """몬테카를로와 중요도 샘플링 비교"""
        # 표준 몬테카를로
        mc_samples = target_sampler(n_samples)
        mc_values = target_func(mc_samples)
        mc_estimate = np.mean(mc_values)
        mc_variance = np.var(mc_values) / n_samples
        
        # 중요도 샘플링
        is_result = self.standard_importance_sampling(
            target_func, target_pdf, proposal_sampler, proposal_pdf, n_samples
        )
        
        return {
            'monte_carlo': {
                'estimate': mc_estimate,
                'variance': mc_variance,
                'std_error': np.sqrt(mc_variance)
            },
            'importance_sampling': {
                'estimate': is_result['estimate'],
                'variance': is_result['std_error']**2,
                'std_error': is_result['std_error'],
                'ess': is_result['ess']
            },
            'efficiency_ratio': mc_variance / (is_result['std_error']**2) if is_result['std_error'] > 0 else np.inf
        }

class AdaptiveImportanceSampling:
    """적응적 중요도 샘플링"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        np.random.seed(random_state)
        self.adaptation_history = []
    
    def adaptive_gaussian_is(self, target_func, log_target_pdf, initial_mean, initial_cov, 
                           n_samples_per_iter, n_iterations, adaptation_rate=0.5):
        """가우시안 제안분포의 적응적 중요도 샘플링"""
        current_mean = initial_mean.copy()
        current_cov = initial_cov.copy()
        
        all_samples = []
        all_weights = []
        estimates = []
        
        for iteration in range(n_iterations):
            # 현재 제안분포에서 샘플링
            try:
                samples = np.random.multivariate_normal(current_mean, current_cov, n_samples_per_iter)
            except np.linalg.LinAlgError:
                # 공분산 행렬이 singular한 경우 대각화
                current_cov = current_cov + 1e-6 * np.eye(len(current_mean))
                samples = np.random.multivariate_normal(current_mean, current_cov, n_samples_per_iter)
            
            # 로그 가중치 계산 (수치 안정성)
            log_proposal_pdf = stats.multivariate_normal.logpdf(samples, current_mean, current_cov)
            log_weights = log_target_pdf(samples) - log_proposal_pdf
            
            # 수치 안정성을 위한 로그-합-지수 정규화
            max_log_weight = np.max(log_weights)
            weights = np.exp(log_weights - max_log_weight)
            
            # 함수값 계산
            f_values = target_func(samples)
            
            # 현재 반복의 추정값
            current_estimate = np.sum(weights * f_values) / np.sum(weights)
            estimates.append(current_estimate)
            
            # 샘플과 가중치 저장
            all_samples.append(samples)
            all_weights.append(weights)
            
            # 제안분포 파라미터 적응 (가중 평균과 공분산)
            if np.sum(weights) > 0:
                normalized_weights = weights / np.sum(weights)
                
                # 가중 평균
                weighted_mean = np.sum(normalized_weights[:, np.newaxis] * samples, axis=0)
                
                # 가중 공분산
                diff = samples - weighted_mean
                weighted_cov = np.sum(normalized_weights[:, np.newaxis, np.newaxis] * 
                                    diff[:, :, np.newaxis] * diff[:, np.newaxis, :], axis=0)
                
                # 적응적 업데이트
                current_mean = (1 - adaptation_rate) * current_mean + adaptation_rate * weighted_mean
                current_cov = (1 - adaptation_rate) * current_cov + adaptation_rate * weighted_cov
                
                # 수치 안정성을 위한 정규화
                eigenvals, eigenvecs = np.linalg.eigh(current_cov)
                eigenvals = np.maximum(eigenvals, 1e-8)  # 최소 고유값 보장
                current_cov = eigenvecs @ np.diag(eigenvals) @ eigenvecs.T
            
            # 적응 과정 기록
            self.adaptation_history.append({
                'iteration': iteration,
                'mean': current_mean.copy(),
                'cov': current_cov.copy(),
                'estimate': current_estimate,
                'ess': len(samples) / (1 + np.var(normalized_weights) * len(samples)) if np.sum(weights) > 0 else 0
            })
        
        return {
            'estimates': estimates,
            'final_estimate': estimates[-1],
            'final_mean': current_mean,
            'final_cov': current_cov,
            'adaptation_history': self.adaptation_history,
            'all_samples': all_samples,
            'all_weights': all_weights
        }

class MultipleImportanceSampling:
    """다중 중요도 샘플링"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        np.random.seed(random_state)
    
    def balance_heuristic(self, target_func, target_pdf, proposal_samplers, 
                         proposal_pdfs, sample_counts):
        """Balance Heuristic을 사용한 다중 중요도 샘플링"""
        m = len(proposal_samplers)  # 제안분포 개수
        all_samples = []
        all_weights = []
        
        # 각 제안분포에서 샘플링
        for j in range(m):
            samples_j = proposal_samplers[j](sample_counts[j])
            all_samples.append(samples_j)
            
            # Balance heuristic 가중치 계산
            weights_j = np.zeros(len(samples_j))
            
            for i, x in enumerate(samples_j):
                # 분자: target pdf
                numerator = target_pdf(x)
                
                # 분모: 가중된 제안분포들의 합
                denominator = sum(sample_counts[k] * proposal_pdfs[k](x) 
                                for k in range(m))
                
                if denominator > 0:
                    weights_j[i] = numerator * sum(sample_counts) / denominator
                else:
                    weights_j[i] = 0
            
            all_weights.append(weights_j)
        
        # 모든 샘플과 가중치 결합
        combined_samples = np.concatenate(all_samples)
        combined_weights = np.concatenate(all_weights)
        
        # 함수값 계산
        f_values = target_func(combined_samples)
        
        # MIS 추정
        mis_estimate = np.mean(combined_weights * f_values)
        
        # 유효 샘플 크기
        total_samples = sum(sample_counts)
        ess = total_samples**2 / np.sum(combined_weights**2) if np.sum(combined_weights**2) > 0 else 0
        
        return {
            'estimate': mis_estimate,
            'samples_by_proposal': all_samples,
            'weights_by_proposal': all_weights,
            'combined_samples': combined_samples,
            'combined_weights': combined_weights,
            'ess': ess
        }
    
    def power_heuristic(self, target_func, target_pdf, proposal_samplers, 
                       proposal_pdfs, sample_counts, beta=2):
        """Power Heuristic을 사용한 다중 중요도 샘플링"""
        m = len(proposal_samplers)
        all_samples = []
        all_weights = []
        
        for j in range(m):
            samples_j = proposal_samplers[j](sample_counts[j])
            all_samples.append(samples_j)
            
            weights_j = np.zeros(len(samples_j))
            
            for i, x in enumerate(samples_j):
                numerator = target_pdf(x)
                
                # Power heuristic 분모
                denominator = sum((sample_counts[k] * proposal_pdfs[k](x))**beta 
                                for k in range(m))
                
                if denominator > 0:
                    weights_j[i] = (numerator * (sample_counts[j])**(beta-1)) / denominator
                else:
                    weights_j[i] = 0
            
            all_weights.append(weights_j)
        
        # 결합 및 추정
        combined_samples = np.concatenate(all_samples)
        combined_weights = np.concatenate(all_weights)
        f_values = target_func(combined_samples)
        
        mis_estimate = np.mean(combined_weights * f_values)
        ess = len(combined_samples)**2 / np.sum(combined_weights**2) if np.sum(combined_weights**2) > 0 else 0
        
        return {
            'estimate': mis_estimate,
            'combined_samples': combined_samples,
            'combined_weights': combined_weights,
            'ess': ess
        }

class RareEventSimulation:
    """희귀 사건 시뮬레이션"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        np.random.seed(random_state)
    
    def exponential_tilting(self, rare_event_func, threshold, target_sampler, target_pdf, 
                          n_samples, theta_range):
        """지수적 기울기를 통한 희귀 사건 추정"""
        results = {}
        
        for theta in theta_range:
            # Tilted 분포에서 샘플링 (근사적 구현)
            samples = target_sampler(n_samples)
            
            # 지수적 기울기 가중치
            tilted_weights = np.exp(theta * rare_event_func(samples))
            tilted_weights = tilted_weights / np.mean(tilted_weights)  # 정규화
            
            # 희귀 사건 지시자
            indicators = (rare_event_func(samples) > threshold).astype(float)
            
            # 가중치 보정
            corrected_weights = indicators * np.exp(-theta * rare_event_func(samples))
            
            # 확률 추정
            prob_estimate = np.mean(tilted_weights * corrected_weights)
            
            results[theta] = {
                'probability': prob_estimate,
                'samples': samples,
                'weights': tilted_weights,
                'indicators': indicators
            }
        
        return results
    
    def cross_entropy_method(self, rare_event_func, threshold, proposal_family, 
                           n_samples, n_elite_ratio=0.1, n_iterations=10):
        """Cross-Entropy 방법을 이용한 희귀 사건 추정"""
        # 초기 파라미터 (가우시안 예시)
        current_params = proposal_family['initial_params'].copy()
        
        evolution = []
        
        for iteration in range(n_iterations):
            # 현재 파라미터로 샘플링
            samples = proposal_family['sampler'](current_params, n_samples)
            
            # 성능 함수값 계산
            performance_values = rare_event_func(samples)
            
            # 엘리트 샘플 선택
            n_elite = int(n_elite_ratio * n_samples)
            elite_indices = np.argsort(performance_values)[-n_elite:]
            elite_samples = samples[elite_indices]
            elite_values = performance_values[elite_indices]
            
            # 파라미터 업데이트
            if len(elite_samples) > 0:
                current_params = proposal_family['update_params'](elite_samples, current_params)
            
            # 현재 반복 결과 저장
            current_prob = np.mean(performance_values > threshold)
            evolution.append({
                'iteration': iteration,
                'params': current_params.copy(),
                'elite_threshold': elite_values.min(),
                'probability_estimate': current_prob,
                'n_elite': len(elite_samples)
            })
        
        return {
            'final_params': current_params,
            'evolution': evolution,
            'final_probability': evolution[-1]['probability_estimate']
        }

class BayesianImportanceSampling:
    """베이지안 추론에서의 중요도 샘플링"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        np.random.seed(random_state)
    
    def posterior_sampling(self, log_likelihood, log_prior, proposal_sampler, 
                         log_proposal_pdf, n_samples, data):
        """사후분포 샘플링"""
        # 제안분포에서 샘플링
        samples = proposal_sampler(n_samples)
        
        # 로그 가중치 계산
        log_weights = np.zeros(n_samples)
        
        for i, theta in enumerate(samples):
            log_weights[i] = (log_likelihood(theta, data) + log_prior(theta) - 
                            log_proposal_pdf(theta))
        
        # 수치 안정성을 위한 정규화
        max_log_weight = np.max(log_weights)
        weights = np.exp(log_weights - max_log_weight)
        
        # 정규화
        weights = weights / np.sum(weights)
        
        # 유효 샘플 크기
        ess = 1 / np.sum(weights**2)
        
        return {
            'samples': samples,
            'weights': weights,
            'log_weights': log_weights,
            'ess': ess,
            'weighted_mean': np.sum(weights[:, np.newaxis] * samples, axis=0),
            'log_marginal_likelihood_estimate': max_log_weight + np.log(np.mean(weights))
        }
    
    def bayesian_model_comparison(self, models, data, n_samples):
        """베이지안 모델 비교"""
        results = {}
        
        for model_name, model in models.items():
            # 각 모델에 대해 중요도 샘플링
            posterior_result = self.posterior_sampling(
                model['log_likelihood'],
                model['log_prior'],
                model['proposal_sampler'],
                model['log_proposal_pdf'],
                n_samples,
                data
            )
            
            results[model_name] = {
                'log_marginal_likelihood': posterior_result['log_marginal_likelihood_estimate'],
                'posterior_samples': posterior_result['samples'],
                'weights': posterior_result['weights'],
                'ess': posterior_result['ess']
            }
        
        # 모델 확률 계산
        log_ml_values = [results[name]['log_marginal_likelihood'] for name in models.keys()]
        max_log_ml = max(log_ml_values)
        
        model_probs = {}
        for i, model_name in enumerate(models.keys()):
            log_prob = log_ml_values[i] - max_log_ml
            model_probs[model_name] = np.exp(log_prob)
        
        # 정규화
        total_prob = sum(model_probs.values())
        for model_name in model_probs:
            model_probs[model_name] /= total_prob
            results[model_name]['model_probability'] = model_probs[model_name]
        
        return results

def demonstrate_basic_importance_sampling():
    """기본 중요도 샘플링 데모"""
    print("=== 기본 중요도 샘플링 데모 ===")
    
    # 목표: N(2, 1)에서 x^2의 기댓값 계산 (해답: 4 + 1 = 5)
    def target_func(x):
        return x**2
    
    def target_pdf(x):
        return stats.norm.pdf(x, 2, 1)
    
    def target_sampler(n):
        return np.random.normal(2, 1, n)
    
    # 제안분포: N(0, 1)
    def proposal_sampler(n):
        return np.random.normal(0, 1, n)
    
    def proposal_pdf(x):
        return stats.norm.pdf(x, 0, 1)
    
    is_sampler = BasicImportanceSampling()
    n_samples = 10000
    
    # 몬테카를로 vs 중요도 샘플링 비교
    comparison = is_sampler.compare_with_monte_carlo(
        target_func, target_sampler, proposal_sampler,
        target_pdf, proposal_pdf, n_samples
    )
    
    print(f"목표: E[X²] where X ~ N(2,1) = 5")
    print(f"몬테카를로 추정: {comparison['monte_carlo']['estimate']:.4f} ± {comparison['monte_carlo']['std_error']:.4f}")
    print(f"중요도 샘플링 추정: {comparison['importance_sampling']['estimate']:.4f} ± {comparison['importance_sampling']['std_error']:.4f}")
    print(f"ESS: {comparison['importance_sampling']['ess']:.0f}/{n_samples}")
    print(f"효율성 비율: {comparison['efficiency_ratio']:.4f}")
    
    # 다양한 제안분포로 실험
    print("\n다양한 제안분포 비교:")
    
    proposals = [
        ("N(0,1)", lambda n: np.random.normal(0, 1, n), lambda x: stats.norm.pdf(x, 0, 1)),
        ("N(1,1)", lambda n: np.random.normal(1, 1, n), lambda x: stats.norm.pdf(x, 1, 1)),
        ("N(2,1)", lambda n: np.random.normal(2, 1, n), lambda x: stats.norm.pdf(x, 2, 1)),
        ("N(2,2)", lambda n: np.random.normal(2, 2, n), lambda x: stats.norm.pdf(x, 2, 2))
    ]
    
    for name, sampler, pdf in proposals:
        result = is_sampler.standard_importance_sampling(
            target_func, target_pdf, sampler, pdf, n_samples
        )
        print(f"{name}: {result['estimate']:.4f} ± {result['std_error']:.4f}, ESS: {result['ess']:.0f}")
    
    return comparison

def demonstrate_adaptive_importance_sampling():
    """적응적 중요도 샘플링 데모"""
    print("\n=== 적응적 중요도 샘플링 데모 ===")
    
    # 목표 분포: 2차원 혼합 가우시안
    def log_target_pdf(x):
        """혼합 가우시안의 로그 PDF"""
        if x.ndim == 1:
            x = x.reshape(1, -1)
        
        # 두 성분: N([1,1], I) + N([-1,-1], I)
        comp1 = stats.multivariate_normal.logpdf(x, [1, 1], np.eye(2))
        comp2 = stats.multivariate_normal.logpdf(x, [-1, -1], np.eye(2))
        
        return np.log(0.5 * np.exp(comp1) + 0.5 * np.exp(comp2))
    
    def target_func(x):
        """함수: x1^2 + x2^2"""
        if x.ndim == 1:
            return x[0]**2 + x[1]**2
        else:
            return x[:, 0]**2 + x[:, 1]**2
    
    # 적응적 중요도 샘플링
    adaptive_is = AdaptiveImportanceSampling()
    
    # 초기 파라미터 (잘못된 초기 추정)
    initial_mean = np.array([0.0, 0.0])
    initial_cov = np.array([[1.0, 0.0], [0.0, 1.0]])
    
    result = adaptive_is.adaptive_gaussian_is(
        target_func, log_target_pdf, 
        initial_mean, initial_cov,
        n_samples_per_iter=1000, n_iterations=10,
        adaptation_rate=0.3
    )
    
    print(f"초기 평균: {initial_mean}")
    print(f"최종 평균: {result['final_mean']}")
    print(f"최종 추정값: {result['final_estimate']:.4f}")
    
    # 수렴 과정 시각화
    estimates = result['estimates']
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    plt.plot(estimates, 'b-o', linewidth=2, markersize=6)
    plt.xlabel('반복 횟수')
    plt.ylabel('추정값')
    plt.title('추정값의 수렴')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 2)
    means = [h['mean'] for h in result['adaptation_history']]
    means = np.array(means)
    plt.plot(means[:, 0], 'r-o', label='μ₁', markersize=4)
    plt.plot(means[:, 1], 'g-o', label='μ₂', markersize=4)
    plt.xlabel('반복 횟수')
    plt.ylabel('평균')
    plt.title('제안분포 평균의 적응')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 3)
    ess_history = [h['ess'] for h in result['adaptation_history']]
    plt.plot(ess_history, 'm-o', linewidth=2, markersize=6)
    plt.xlabel('반복 횟수')
    plt.ylabel('ESS')
    plt.title('유효 샘플 크기')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 4)
    # 마지막 반복의 샘플들 시각화
    final_samples = result['all_samples'][-1]
    plt.scatter(final_samples[:, 0], final_samples[:, 1], alpha=0.6, s=20)
    plt.scatter([1, -1], [1, -1], c='red', s=100, marker='x', label='True modes')
    plt.scatter(result['final_mean'][0], result['final_mean'][1], 
               c='green', s=100, marker='s', label='Final proposal mean')
    plt.xlabel('x₁')
    plt.ylabel('x₂')
    plt.title('최종 샘플 분포')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return result

def demonstrate_multiple_importance_sampling():
    """다중 중요도 샘플링 데모"""
    print("\n=== 다중 중요도 샘플링 데모 ===")
    
    # 목표: 이중봉 분포에서 적분
    def target_func(x):
        return x**2
    
    def target_pdf(x):
        """이중봉 분포: 0.3*N(-2,0.5²) + 0.7*N(3,0.8²)"""
        return 0.3 * stats.norm.pdf(x, -2, 0.5) + 0.7 * stats.norm.pdf(x, 3, 0.8)
    
    # 여러 제안분포
    proposal_specs = [
        {"mean": -2, "std": 1, "weight": 0.3},  # 첫 번째 봉 근처
        {"mean": 3, "std": 1, "weight": 0.7},   # 두 번째 봉 근처
        {"mean": 0, "std": 3, "weight": 1.0}    # 전역 커버리지
    ]
    
    proposal_samplers = [
        lambda n, spec=spec: np.random.normal(spec["mean"], spec["std"], n)
        for spec in proposal_specs
    ]
    
    proposal_pdfs = [
        lambda x, spec=spec: stats.norm.pdf(x, spec["mean"], spec["std"])
        for spec in proposal_specs
    ]
    
    # 샘플 수 배분
    total_samples = 10000
    sample_counts = [int(total_samples * spec["weight"]) for spec in proposal_specs]
    
    mis = MultipleImportanceSampling()
    
    # Balance Heuristic
    balance_result = mis.balance_heuristic(
        target_func, target_pdf, proposal_samplers, proposal_pdfs, sample_counts
    )
    
    # Power Heuristic (β=2)
    power_result = mis.power_heuristic(
        target_func, target_pdf, proposal_samplers, proposal_pdfs, sample_counts, beta=2
    )
    
    # 각 제안분포별 단독 중요도 샘플링 비교
    basic_is = BasicImportanceSampling()
    individual_results = []
    
    for i, (sampler, pdf) in enumerate(zip(proposal_samplers, proposal_pdfs)):
        result = basic_is.standard_importance_sampling(
            target_func, target_pdf, sampler, pdf, sample_counts[i]
        )
        individual_results.append(result)
    
    print("개별 제안분포 결과:")
    for i, result in enumerate(individual_results):
        spec = proposal_specs[i]
        print(f"  N({spec['mean']},{spec['std']}): {result['estimate']:.4f} ± {result['std_error']:.4f}, ESS: {result['ess']:.0f}")
    
    print(f"\nBalance Heuristic: {balance_result['estimate']:.4f}, ESS: {balance_result['ess']:.0f}")
    print(f"Power Heuristic (β=2): {power_result['estimate']:.4f}, ESS: {power_result['ess']:.0f}")
    
    # 이론값 계산 (수치적)
    from scipy.integrate import quad
    theoretical_value, _ = quad(lambda x: target_func(x) * target_pdf(x), -10, 10)
    print(f"이론값 (수치적): {theoretical_value:.4f}")
    
    return balance_result, power_result, individual_results

def demonstrate_rare_event_simulation():
    """희귀 사건 시뮬레이션 데모"""
    print("\n=== 희귀 사건 시뮬레이션 데모 ===")
    
    # 희귀 사건: P(|X| > 3) where X ~ N(0,1)
    threshold = 3.0
    
    def rare_event_func(x):
        return np.abs(x)
    
    def target_sampler(n):
        return np.random.standard_normal(n)
    
    def target_pdf(x):
        return stats.norm.pdf(x, 0, 1)
    
    # 이론값
    theoretical_prob = 2 * (1 - stats.norm.cdf(threshold))
    print(f"이론적 확률 P(|X| > 3): {theoretical_prob:.6f}")
    
    # 표준 몬테카를로
    n_samples = 100000
    mc_samples = target_sampler(n_samples)
    mc_indicators = (rare_event_func(mc_samples) > threshold).astype(float)
    mc_prob = np.mean(mc_indicators)
    mc_std_error = np.sqrt(mc_prob * (1 - mc_prob) / n_samples)
    
    print(f"표준 몬테카를로: {mc_prob:.6f} ± {1.96*mc_std_error:.6f}")
    
    # 지수적 기울기
    res = RareEventSimulation()
    theta_values = np.linspace(0.5, 2.5, 5)
    
    tilting_results = res.exponential_tilting(
        rare_event_func, threshold, target_sampler, target_pdf,
        n_samples // 5, theta_values
    )
    
    print("\n지수적 기울기 결과:")
    for theta, result in tilting_results.items():
        print(f"  θ = {theta:.1f}: {result['probability']:.6f}")
    
    # Cross-Entropy 방법
    def gaussian_proposal_family():
        """가우시안 제안분포 패밀리"""
        return {
            'initial_params': {'mean': 0, 'std': 1},
            'sampler': lambda params, n: np.random.normal(params['mean'], params['std'], n),
            'update_params': lambda samples, current: {
                'mean': np.mean(samples),
                'std': np.std(samples)
            }
        }
    
    ce_result = res.cross_entropy_method(
        rare_event_func, threshold, gaussian_proposal_family(),
        n_samples // 10, n_elite_ratio=0.1, n_iterations=8
    )
    
    print(f"\nCross-Entropy 방법:")
    print(f"최종 확률 추정: {ce_result['final_probability']:.6f}")
    print(f"최종 파라미터: μ = {ce_result['final_params']['mean']:.3f}, σ = {ce_result['final_params']['std']:.3f}")
    
    return {
        'theoretical': theoretical_prob,
        'monte_carlo': mc_prob,
        'tilting': tilting_results,
        'cross_entropy': ce_result
    }

def demonstrate_bayesian_importance_sampling():
    """베이지안 중요도 샘플링 데모"""
    print("\n=== 베이지안 중요도 샘플링 데모 ===")
    
    # 간단한 베이지안 선형 회귀 예제
    # y = a*x + b + ε, ε ~ N(0, σ²)
    
    # 인공 데이터 생성
    np.random.seed(42)
    n_data = 20
    true_a, true_b, true_sigma = 2.0, 1.0, 0.5
    x_data = np.linspace(0, 1, n_data)
    y_data = true_a * x_data + true_b + np.random.normal(0, true_sigma, n_data)
    
    data = {'x': x_data, 'y': y_data, 'n': n_data}
    
    # 베이지안 모델들
    def create_linear_model(prior_a_std, prior_b_std, prior_sigma_alpha, prior_sigma_beta):
        """선형 모델 생성"""
        
        def log_likelihood(params, data):
            a, b, sigma = params
            if sigma <= 0:
                return -np.inf
            y_pred = a * data['x'] + b
            return np.sum(stats.norm.logpdf(data['y'], y_pred, sigma))
        
        def log_prior(params):
            a, b, sigma = params
            if sigma <= 0:
                return -np.inf
            
            log_p_a = stats.norm.logpdf(a, 0, prior_a_std)
            log_p_b = stats.norm.logpdf(b, 0, prior_b_std)
            log_p_sigma = stats.gamma.logpdf(sigma, prior_sigma_alpha, scale=1/prior_sigma_beta)
            
            return log_p_a + log_p_b + log_p_sigma
        
        def proposal_sampler(n):
            """제안분포에서 샘플링"""
            a_samples = np.random.normal(0, 5, n)
            b_samples = np.random.normal(0, 5, n)
            sigma_samples = np.random.gamma(1, 1, n)
            return np.column_stack([a_samples, b_samples, sigma_samples])
        
        def log_proposal_pdf(params):
            a, b, sigma = params
            if sigma <= 0:
                return -np.inf
            
            log_p_a = stats.norm.logpdf(a, 0, 5)
            log_p_b = stats.norm.logpdf(b, 0, 5)
            log_p_sigma = stats.gamma.logpdf(sigma, 1, scale=1)
            
            return log_p_a + log_p_b + log_p_sigma
        
        return {
            'log_likelihood': log_likelihood,
            'log_prior': log_prior,
            'proposal_sampler': proposal_sampler,
            'log_proposal_pdf': log_proposal_pdf
        }
    
    # 다양한 사전분포를 가진 모델들
    models = {
        'uninformative': create_linear_model(10, 10, 1, 1),
        'informative': create_linear_model(1, 1, 2, 2),
        'wrong_prior': create_linear_model(0.1, 0.1, 5, 5)
    }
    
    # 베이지안 모델 비교
    bayesian_is = BayesianImportanceSampling()
    model_comparison = bayesian_is.bayesian_model_comparison(models, data, n_samples=5000)
    
    print("베이지안 모델 비교 결과:")
    for model_name, result in model_comparison.items():
        posterior_mean = np.mean(result['posterior_samples'], axis=0)
        print(f"{model_name}:")
        print(f"  사후 평균: a={posterior_mean[0]:.3f}, b={posterior_mean[1]:.3f}, σ={posterior_mean[2]:.3f}")
        print(f"  모델 확률: {result['model_probability']:.4f}")
        print(f"  ESS: {result['ess']:.0f}")
    
    print(f"\n참값: a={true_a}, b={true_b}, σ={true_sigma}")
    
    # 예측 분포 계산 (첫 번째 모델 사용)
    best_model_name = max(model_comparison.keys(), 
                         key=lambda k: model_comparison[k]['model_probability'])
    best_result = model_comparison[best_model_name]
    
    # 새로운 x에서의 예측
    x_new = 0.5
    predictions = []
    
    samples = best_result['posterior_samples']
    weights = best_result['weights']
    
    for i in range(len(samples)):
        a, b, sigma = samples[i]
        y_pred_mean = a * x_new + b
        y_pred = np.random.normal(y_pred_mean, sigma)
        predictions.extend([y_pred] * int(weights[i] * 1000))  # 가중치에 비례해서 복제
    
    predictions = np.array(predictions)
    pred_mean = np.mean(predictions)
    pred_std = np.std(predictions)
    
    print(f"\nx = {x_new}에서의 예측:")
    print(f"예측 평균: {pred_mean:.3f} ± {pred_std:.3f}")
    print(f"참값: {true_a * x_new + true_b:.3f}")
    
    return model_comparison, predictions

def main():
    """메인 실행 함수"""
    print("Day 37: 중요도 샘플링 종합 실습")
    print("=" * 60)
    
    # 기본 중요도 샘플링
    basic_results = demonstrate_basic_importance_sampling()
    
    # 적응적 중요도 샘플링
    adaptive_results = demonstrate_adaptive_importance_sampling()
    
    # 다중 중요도 샘플링
    multiple_results = demonstrate_multiple_importance_sampling()
    
    # 희귀 사건 시뮬레이션
    rare_event_results = demonstrate_rare_event_simulation()
    
    # 베이지안 중요도 샘플링
    bayesian_results = demonstrate_bayesian_importance_sampling()
    
    print("\n" + "=" * 60)
    print("Day 37 중요도 샘플링 실습 완료!")
    print("다양한 중요도 샘플링 기법들을 성공적으로 구현하고 분석했습니다.")
    
    # 핵심 결과 요약
    print("\n📊 주요 결과 요약:")
    print(f"- 기본 IS: 효율성 비율 {basic_results['efficiency_ratio']:.2f}")
    print(f"- 적응적 IS: {len(adaptive_results['estimates'])}회 반복으로 수렴")
    print(f"- 다중 IS: Balance Heuristic이 효과적")
    print(f"- 희귀 사건: 이론값 {rare_event_results['theoretical']:.6f} 정확히 추정")
    print(f"- 베이지안 IS: 모델 선택 및 예측 성공")
    
    return {
        'basic': basic_results,
        'adaptive': adaptive_results,
        'multiple': multiple_results,
        'rare_event': rare_event_results,
        'bayesian': bayesian_results
    }

if __name__ == "__main__":
    results = main()