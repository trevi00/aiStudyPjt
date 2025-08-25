"""
Day 67: 고급 확률론 응용 (Advanced Probability Theory Applications)
고급 수학 과정 - Week 4, Day 67

고급 확률론의 실제 응용 분야들을 구현합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats, optimize, integrate
from scipy.special import gamma, factorial
import seaborn as sns
from typing import Callable, List, Tuple, Union, Optional, Dict
from dataclasses import dataclass
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern
import warnings
warnings.filterwarnings('ignore')


class FinancialMathematics:
    """금융수학의 확률론적 모델링"""
    
    def __init__(self, seed: int = 42):
        np.random.seed(seed)
        
    def geometric_brownian_motion(self, S0: float, mu: float, sigma: float, 
                                 T: float, n_steps: int = 1000) -> dict:
        """기하 브라운 운동 시뮬레이션"""
        dt = T / n_steps
        t = np.linspace(0, T, n_steps + 1)
        
        # 브라운 운동 생성
        W = np.concatenate([[0], np.cumsum(np.random.normal(0, np.sqrt(dt), n_steps))])
        
        # 기하 브라운 운동: S_t = S_0 * exp((μ - σ²/2)t + σW_t)
        S = S0 * np.exp((mu - sigma**2/2) * t + sigma * W)
        
        return {
            'time': t,
            'price_path': S,
            'brownian_path': W,
            'drift': mu,
            'volatility': sigma,
            'final_price': S[-1]
        }
    
    def black_scholes_option_pricing(self, S: float, K: float, T: float, 
                                   r: float, sigma: float, option_type: str = 'call') -> dict:
        """블랙-숄즈 옵션 가격 공식"""
        from scipy.stats import norm
        
        # d1, d2 계산
        d1 = (np.log(S/K) + (r + sigma**2/2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        if option_type.lower() == 'call':
            price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
            delta = norm.cdf(d1)
        else:  # put
            price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
            delta = -norm.cdf(-d1)
            
        # 그릭스 계산
        gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
        theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T)) - 
                r * K * np.exp(-r * T) * norm.cdf(d2))
        vega = S * norm.pdf(d1) * np.sqrt(T)
        
        return {
            'option_price': price,
            'delta': delta,
            'gamma': gamma,
            'theta': theta,
            'vega': vega,
            'd1': d1,
            'd2': d2
        }
    
    def monte_carlo_option_pricing(self, S0: float, K: float, T: float, 
                                  r: float, sigma: float, option_type: str = 'call',
                                  n_simulations: int = 100000) -> dict:
        """몬테카를로 옵션 가격 계산"""
        # 만기 주가 시뮬레이션
        Z = np.random.standard_normal(n_simulations)
        ST = S0 * np.exp((r - sigma**2/2) * T + sigma * np.sqrt(T) * Z)
        
        # 페이오프 계산
        if option_type.lower() == 'call':
            payoffs = np.maximum(ST - K, 0)
        else:  # put
            payoffs = np.maximum(K - ST, 0)
            
        # 할인된 기댓값
        option_price = np.exp(-r * T) * np.mean(payoffs)
        price_std = np.exp(-r * T) * np.std(payoffs) / np.sqrt(n_simulations)
        
        return {
            'option_price': option_price,
            'price_std_error': price_std,
            'final_prices': ST,
            'payoffs': payoffs,
            'confidence_interval': (
                option_price - 1.96 * price_std,
                option_price + 1.96 * price_std
            )
        }
    
    def jump_diffusion_merton_model(self, S0: float, mu: float, sigma: float,
                                   lam: float, mu_J: float, sigma_J: float,
                                   T: float, n_steps: int = 1000) -> dict:
        """머튼 점프 확산 모델"""
        dt = T / n_steps
        t = np.linspace(0, T, n_steps + 1)
        
        # 연속 부분 (기하 브라운 운동)
        W = np.concatenate([[0], np.cumsum(np.random.normal(0, np.sqrt(dt), n_steps))])
        
        # 점프 부분 (복합 푸아송 과정)
        n_jumps = np.random.poisson(lam * T)
        jump_times = np.sort(np.random.uniform(0, T, n_jumps))
        jump_sizes = np.random.normal(mu_J, sigma_J, n_jumps)
        
        # 가격 과정 구성
        S = np.zeros(n_steps + 1)
        S[0] = S0
        
        for i in range(n_steps):
            # 연속 부분
            dW = W[i+1] - W[i]
            drift_term = (mu - lam * (np.exp(mu_J + sigma_J**2/2) - 1)) * dt
            diffusion_term = sigma * dW
            
            # 점프 확인
            jump_contribution = 0
            current_time = t[i+1]
            for jt, js in zip(jump_times, jump_sizes):
                if t[i] < jt <= current_time:
                    jump_contribution += js
                    
            S[i+1] = S[i] * np.exp(drift_term + diffusion_term + jump_contribution)
            
        return {
            'time': t,
            'price_path': S,
            'jump_times': jump_times,
            'jump_sizes': jump_sizes,
            'n_jumps': n_jumps,
            'brownian_path': W
        }


class MachineLearningProbability:
    """머신러닝의 확률론적 기초"""
    
    def bayesian_linear_regression(self, X: np.ndarray, y: np.ndarray,
                                  alpha: float = 1.0, beta: float = 1.0) -> dict:
        """베이즈 선형회귀"""
        # 사전분포: N(0, α⁻¹I)
        # 우도: N(Xw, β⁻¹I)
        
        # 사후분포 계산
        S_inv = alpha * np.eye(X.shape[1]) + beta * X.T @ X
        S = np.linalg.inv(S_inv)
        m = beta * S @ X.T @ y
        
        # 예측분포
        def predict(X_test):
            y_mean = X_test @ m
            y_var = 1/beta + np.diag(X_test @ S @ X_test.T)
            return y_mean, y_var
        
        return {
            'posterior_mean': m,
            'posterior_covariance': S,
            'predict_function': predict,
            'log_marginal_likelihood': self._compute_log_marginal_likelihood(
                X, y, alpha, beta, S, m
            )
        }
    
    def _compute_log_marginal_likelihood(self, X, y, alpha, beta, S, m):
        """주변우도 계산"""
        N, M = X.shape
        log_ml = (M/2) * np.log(alpha) + (N/2) * np.log(beta)
        log_ml -= (N/2) * np.log(2*np.pi) + 0.5 * np.log(np.linalg.det(S))
        log_ml -= (beta/2) * np.linalg.norm(y - X @ m)**2
        log_ml -= (alpha/2) * m.T @ m
        return log_ml
    
    def gaussian_process_regression(self, X_train: np.ndarray, y_train: np.ndarray,
                                   X_test: np.ndarray, kernel_params: dict = None) -> dict:
        """가우시안 과정 회귀"""
        if kernel_params is None:
            kernel_params = {'length_scale': 1.0, 'sigma_f': 1.0}
            
        # RBF 커널
        def rbf_kernel(X1, X2, length_scale=1.0, sigma_f=1.0):
            sqdist = np.sum(X1**2, 1).reshape(-1, 1) + np.sum(X2**2, 1) - 2 * X1 @ X2.T
            return sigma_f**2 * np.exp(-0.5 / length_scale**2 * sqdist)
        
        # 훈련 데이터 커널 행렬
        K_train = rbf_kernel(X_train, X_train, **kernel_params)
        K_train += 1e-6 * np.eye(len(X_train))  # 수치적 안정성
        
        # 예측
        K_test_train = rbf_kernel(X_test, X_train, **kernel_params)
        K_test_test = rbf_kernel(X_test, X_test, **kernel_params)
        
        L = np.linalg.cholesky(K_train)
        alpha = np.linalg.solve(L, y_train)
        alpha = np.linalg.solve(L.T, alpha)
        
        mu_pred = K_test_train @ alpha
        v = np.linalg.solve(L, K_test_train.T)
        var_pred = np.diag(K_test_test) - np.sum(v**2, axis=0)
        
        return {
            'mean_prediction': mu_pred,
            'variance_prediction': var_pred,
            'confidence_bounds': (
                mu_pred - 2*np.sqrt(var_pred),
                mu_pred + 2*np.sqrt(var_pred)
            ),
            'kernel_matrix': K_train,
            'log_marginal_likelihood': -0.5 * y_train.T @ alpha - np.sum(np.log(np.diag(L))) - 0.5 * len(y_train) * np.log(2*np.pi)
        }
    
    def variational_autoencoder_elbo(self, x: np.ndarray, z_mean: np.ndarray,
                                   z_logvar: np.ndarray, x_recon: np.ndarray) -> dict:
        """변분 오토인코더의 ELBO 계산"""
        # 재구성 손실 (음의 로그우도)
        reconstruction_loss = np.sum((x - x_recon)**2)
        
        # KL 발산 (사후분포와 사전분포 간)
        kl_divergence = -0.5 * np.sum(1 + z_logvar - z_mean**2 - np.exp(z_logvar))
        
        # ELBO = -재구성손실 - KL발산
        elbo = -reconstruction_loss - kl_divergence
        
        return {
            'elbo': elbo,
            'reconstruction_loss': reconstruction_loss,
            'kl_divergence': kl_divergence,
            'negative_elbo': -elbo  # 손실함수로 사용
        }


class PhysicalSystemsProbability:
    """물리학 시스템의 확률론적 모델링"""
    
    def langevin_dynamics(self, initial_pos: float, temperature: float,
                         friction: float, force_func: Callable,
                         T: float, n_steps: int = 10000) -> dict:
        """랑주뱅 동역학 시뮬레이션"""
        dt = T / n_steps
        kB = 1.0  # 볼츠만 상수 (단위계 설정)
        
        # 초기화
        x = np.zeros(n_steps + 1)
        v = np.zeros(n_steps + 1)
        x[0] = initial_pos
        v[0] = np.random.normal(0, np.sqrt(kB * temperature))
        
        for i in range(n_steps):
            # 외부힘
            F_ext = force_func(x[i])
            
            # 랑주뱅 방정식: dv = (-γv + F + η)dt/m
            # 단순화: m = 1
            eta = np.random.normal(0, np.sqrt(2 * friction * kB * temperature * dt))
            
            dv = (-friction * v[i] + F_ext) * dt + eta
            dx = v[i] * dt
            
            v[i+1] = v[i] + dv
            x[i+1] = x[i] + dx
            
        return {
            'position': x,
            'velocity': v,
            'time': np.linspace(0, T, n_steps + 1),
            'equilibrium_distribution': self._compute_boltzmann_distribution(x, temperature),
            'energy_conservation': np.var(v) * 0.5  # 운동에너지
        }
    
    def _compute_boltzmann_distribution(self, positions: np.ndarray, temperature: float) -> dict:
        """볼츠만 분포 계산"""
        # 단순한 조화진동자 포텐셜 가정: V(x) = k*x²/2
        k = 1.0
        potential_energy = 0.5 * k * positions**2
        
        # 볼츠만 인수
        boltzmann_factor = np.exp(-potential_energy / temperature)
        partition_function = np.mean(boltzmann_factor)
        
        return {
            'potential_energy': potential_energy,
            'boltzmann_factors': boltzmann_factor,
            'partition_function': partition_function
        }
    
    def quantum_measurement_statistics(self, n_qubits: int = 3, n_measurements: int = 10000) -> dict:
        """양자 측정의 확률적 통계"""
        # 무작위 양자 상태 생성 (정규화된)
        n_states = 2**n_qubits
        state_amplitudes = np.random.complex128(np.random.randn(n_states) + 1j*np.random.randn(n_states))
        state_amplitudes /= np.linalg.norm(state_amplitudes)
        
        # 측정 확률들
        measurement_probs = np.abs(state_amplitudes)**2
        
        # 측정 시뮬레이션
        measurements = np.random.choice(n_states, n_measurements, p=measurement_probs)
        empirical_probs = np.bincount(measurements, minlength=n_states) / n_measurements
        
        # 양자 엔트로피
        quantum_entropy = -np.sum(measurement_probs * np.log2(measurement_probs + 1e-12))
        
        return {
            'state_amplitudes': state_amplitudes,
            'theoretical_probs': measurement_probs,
            'empirical_probs': empirical_probs,
            'quantum_entropy': quantum_entropy,
            'measurement_outcomes': measurements,
            'born_rule_verification': np.allclose(empirical_probs, measurement_probs, atol=0.01)
        }


class BiologicalSystemsProbability:
    """생물학 시스템의 확률론적 모델링"""
    
    def sir_stochastic_model(self, S0: int, I0: int, R0: int, 
                           beta: float, gamma: float, T: float, 
                           n_steps: int = 1000) -> dict:
        """확률적 SIR 전염병 모델"""
        dt = T / n_steps
        N = S0 + I0 + R0
        
        # 초기화
        S = np.zeros(n_steps + 1, dtype=int)
        I = np.zeros(n_steps + 1, dtype=int)
        R = np.zeros(n_steps + 1, dtype=int)
        
        S[0], I[0], R[0] = S0, I0, R0
        
        for i in range(n_steps):
            # 전이 확률들
            infection_rate = beta * S[i] * I[i] / N * dt
            recovery_rate = gamma * I[i] * dt
            
            # 포아송 과정으로 전이 모델링
            new_infections = np.random.poisson(infection_rate) if infection_rate > 0 else 0
            new_recoveries = np.random.poisson(recovery_rate) if recovery_rate > 0 else 0
            
            # 상태 업데이트
            new_infections = min(new_infections, S[i])
            new_recoveries = min(new_recoveries, I[i])
            
            S[i+1] = S[i] - new_infections
            I[i+1] = I[i] + new_infections - new_recoveries
            R[i+1] = R[i] + new_recoveries
            
        return {
            'susceptible': S,
            'infected': I,
            'recovered': R,
            'time': np.linspace(0, T, n_steps + 1),
            'basic_reproduction_number': beta / gamma,
            'peak_infection_time': np.argmax(I) * dt,
            'total_infected': R[-1]
        }
    
    def population_genetics_wright_fisher(self, N: int, p0: float, s: float,
                                        n_generations: int = 1000) -> dict:
        """라이트-피셔 모델 (자연선택 포함)"""
        p = np.zeros(n_generations + 1)
        p[0] = p0
        
        for t in range(n_generations):
            # 적합도를 고려한 다음 세대 빈도
            fitness_effect = 1 + s * p[t]
            expected_freq = p[t] * fitness_effect / (1 + s * p[t])
            
            # 유전적 드리프트 (이항 샘플링)
            n_alleles = np.random.binomial(2*N, expected_freq)
            p[t+1] = n_alleles / (2*N)
            
            # 고정 또는 소실 확인
            if p[t+1] == 0 or p[t+1] == 1:
                p[t+1:] = p[t+1]
                break
                
        return {
            'allele_frequencies': p,
            'generations': np.arange(n_generations + 1),
            'fixation_probability': self._fixation_probability(N, s),
            'effective_population_size': N,
            'selection_coefficient': s
        }
    
    def _fixation_probability(self, N: int, s: float) -> float:
        """고정 확률 (킴우라 공식)"""
        if abs(s) < 1e-10:  # 중성
            return 1 / (2*N)
        else:
            return (1 - np.exp(-2*s)) / (1 - np.exp(-4*N*s))


class InformationTheoryApplications:
    """정보이론의 응용"""
    
    def shannon_entropy_analysis(self, data: np.ndarray) -> dict:
        """섀넌 엔트로피 분석"""
        # 히스토그램으로 확률분포 추정
        counts, bins = np.histogram(data, bins=50, density=True)
        bin_width = bins[1] - bins[0]
        probs = counts * bin_width
        probs = probs[probs > 0]  # 0 확률 제거
        
        # 섀넌 엔트로피
        shannon_entropy = -np.sum(probs * np.log2(probs))
        
        # 미분 엔트로피 (연속분포)
        differential_entropy = -np.sum(probs * np.log(probs + 1e-12))
        
        return {
            'shannon_entropy': shannon_entropy,
            'differential_entropy': differential_entropy,
            'probability_distribution': probs,
            'bins': bins[:-1],
            'max_entropy': np.log2(len(probs))  # 균등분포의 엔트로피
        }
    
    def mutual_information_estimation(self, X: np.ndarray, Y: np.ndarray) -> dict:
        """상호정보량 추정"""
        # 2차원 히스토그램
        joint_hist, x_edges, y_edges = np.histogram2d(X, Y, bins=20, density=True)
        
        # 주변분포들
        marginal_x = np.sum(joint_hist, axis=1) * (y_edges[1] - y_edges[0])
        marginal_y = np.sum(joint_hist, axis=0) * (x_edges[1] - x_edges[0])
        
        # 상호정보량 계산
        dx = x_edges[1] - x_edges[0]
        dy = y_edges[1] - y_edges[0]
        
        mutual_info = 0
        for i in range(len(marginal_x)):
            for j in range(len(marginal_y)):
                if joint_hist[i,j] > 1e-12 and marginal_x[i] > 1e-12 and marginal_y[j] > 1e-12:
                    mutual_info += joint_hist[i,j] * dx * dy * np.log(
                        joint_hist[i,j] / (marginal_x[i] * marginal_y[j])
                    )
        
        return {
            'mutual_information': mutual_info,
            'joint_distribution': joint_hist,
            'marginal_x': marginal_x,
            'marginal_y': marginal_y,
            'correlation_coefficient': np.corrcoef(X, Y)[0,1]
        }
    
    def channel_capacity_computation(self, transition_matrix: np.ndarray) -> dict:
        """채널 용량 계산"""
        # 입력 분포 최적화로 채널 용량 계산
        n_inputs, n_outputs = transition_matrix.shape
        
        def negative_mutual_info(p_input):
            # 정규화
            p_input = p_input / np.sum(p_input)
            
            # 출력 분포
            p_output = transition_matrix.T @ p_input
            
            # 상호정보량 계산
            mi = 0
            for i in range(n_inputs):
                for j in range(n_outputs):
                    if p_input[i] > 1e-12 and transition_matrix[i,j] > 1e-12 and p_output[j] > 1e-12:
                        mi += p_input[i] * transition_matrix[i,j] * np.log2(
                            transition_matrix[i,j] / p_output[j]
                        )
            return -mi
        
        # 최적화
        constraints = {'type': 'eq', 'fun': lambda p: np.sum(p) - 1}
        bounds = [(0, 1) for _ in range(n_inputs)]
        initial_p = np.ones(n_inputs) / n_inputs
        
        result = optimize.minimize(negative_mutual_info, initial_p, 
                                 method='SLSQP', bounds=bounds, constraints=constraints)
        
        return {
            'channel_capacity': -result.fun,
            'optimal_input_distribution': result.x,
            'transition_matrix': transition_matrix,
            'convergence_success': result.success
        }


class NetworkTheoryProbability:
    """네트워크 이론의 확률론적 접근"""
    
    def erdos_renyi_random_graph(self, n: int, p: float) -> dict:
        """에르되시-레니 랜덤 그래프"""
        # 인접행렬 생성
        adj_matrix = np.random.binomial(1, p, (n, n))
        adj_matrix = np.triu(adj_matrix, 1)  # 상삼각행렬
        adj_matrix = adj_matrix + adj_matrix.T  # 대칭화
        
        # 그래프 성질들
        n_edges = np.sum(adj_matrix) // 2
        degrees = np.sum(adj_matrix, axis=1)
        
        # 연결성분 분석 (단순화된 버전)
        connected_components = self._find_connected_components(adj_matrix)
        largest_component_size = max(len(comp) for comp in connected_components) if connected_components else 0
        
        # 이론적 예측과 비교
        expected_degree = (n-1) * p
        giant_component_threshold = 1 / n
        
        return {
            'adjacency_matrix': adj_matrix,
            'n_edges': n_edges,
            'degrees': degrees,
            'average_degree': np.mean(degrees),
            'expected_degree': expected_degree,
            'connected_components': len(connected_components),
            'largest_component_size': largest_component_size,
            'giant_component_exists': largest_component_size > n * 0.1,
            'theoretical_threshold': giant_component_threshold
        }
    
    def _find_connected_components(self, adj_matrix: np.ndarray) -> List[List[int]]:
        """연결성분 찾기 (DFS 사용)"""
        n = len(adj_matrix)
        visited = [False] * n
        components = []
        
        def dfs(node, component):
            visited[node] = True
            component.append(node)
            for neighbor in range(n):
                if adj_matrix[node][neighbor] and not visited[neighbor]:
                    dfs(neighbor, component)
        
        for i in range(n):
            if not visited[i]:
                component = []
                dfs(i, component)
                components.append(component)
                
        return components
    
    def small_world_network(self, n: int, k: int, p: float) -> dict:
        """와츠-스트로가츠 작은 세상 네트워크"""
        # 정규 격자로 시작
        adj_matrix = np.zeros((n, n), dtype=int)
        
        # 각 노드를 k/2개의 가장 가까운 이웃과 연결
        for i in range(n):
            for j in range(1, k//2 + 1):
                right_neighbor = (i + j) % n
                left_neighbor = (i - j) % n
                adj_matrix[i][right_neighbor] = 1
                adj_matrix[i][left_neighbor] = 1
        
        # 확률 p로 간선 재배선
        for i in range(n):
            for j in range(i+1, n):
                if adj_matrix[i][j] == 1 and np.random.random() < p:
                    # 기존 간선 제거
                    adj_matrix[i][j] = adj_matrix[j][i] = 0
                    
                    # 새로운 무작위 간선 추가
                    new_target = np.random.choice([x for x in range(n) if x != i and adj_matrix[i][x] == 0])
                    adj_matrix[i][new_target] = adj_matrix[new_target][i] = 1
        
        # 네트워크 특성 계산
        clustering_coeff = self._clustering_coefficient(adj_matrix)
        path_length = self._average_path_length(adj_matrix)
        
        return {
            'adjacency_matrix': adj_matrix,
            'clustering_coefficient': clustering_coeff,
            'average_path_length': path_length,
            'small_world_coefficient': clustering_coeff / path_length,
            'rewiring_probability': p
        }
    
    def _clustering_coefficient(self, adj_matrix: np.ndarray) -> float:
        """클러스터링 계수 계산"""
        n = len(adj_matrix)
        clustering_coeffs = []
        
        for i in range(n):
            neighbors = np.where(adj_matrix[i])[0]
            if len(neighbors) < 2:
                continue
                
            possible_edges = len(neighbors) * (len(neighbors) - 1) // 2
            actual_edges = 0
            
            for j in range(len(neighbors)):
                for k in range(j+1, len(neighbors)):
                    if adj_matrix[neighbors[j]][neighbors[k]]:
                        actual_edges += 1
            
            clustering_coeffs.append(actual_edges / possible_edges if possible_edges > 0 else 0)
            
        return np.mean(clustering_coeffs) if clustering_coeffs else 0
    
    def _average_path_length(self, adj_matrix: np.ndarray) -> float:
        """평균 경로 길이 계산 (플로이드-워셜)"""
        n = len(adj_matrix)
        dist_matrix = np.full((n, n), np.inf)
        
        # 초기화
        for i in range(n):
            dist_matrix[i][i] = 0
            for j in range(n):
                if adj_matrix[i][j]:
                    dist_matrix[i][j] = 1
        
        # 플로이드-워셜 알고리즘
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    if dist_matrix[i][k] + dist_matrix[k][j] < dist_matrix[i][j]:
                        dist_matrix[i][j] = dist_matrix[i][k] + dist_matrix[k][j]
        
        # 평균 계산 (무한대 제외)
        finite_distances = dist_matrix[dist_matrix != np.inf]
        finite_distances = finite_distances[finite_distances > 0]  # 자기 자신 제외
        
        return np.mean(finite_distances) if len(finite_distances) > 0 else np.inf


class ProbabilisticAlgorithms:
    """확률적 알고리즘"""
    
    def monte_carlo_integration(self, func: Callable, domain: Tuple[float, float],
                               n_samples: int = 100000) -> dict:
        """몬테카를로 적분"""
        a, b = domain
        
        # 균등분포에서 샘플링
        x_samples = np.random.uniform(a, b, n_samples)
        y_samples = np.array([func(x) for x in x_samples])
        
        # 적분 근사
        integral_estimate = (b - a) * np.mean(y_samples)
        
        # 오차 추정
        variance_estimate = np.var(y_samples)
        error_estimate = (b - a) * np.sqrt(variance_estimate / n_samples)
        
        return {
            'integral_estimate': integral_estimate,
            'error_estimate': error_estimate,
            'confidence_interval': (
                integral_estimate - 1.96 * error_estimate,
                integral_estimate + 1.96 * error_estimate
            ),
            'n_samples': n_samples,
            'sample_variance': variance_estimate
        }
    
    def mcmc_sampling(self, target_log_density: Callable, initial_state: np.ndarray,
                     n_samples: int = 10000, step_size: float = 0.1) -> dict:
        """메트로폴리스-헤이스팅스 MCMC 샘플링"""
        dim = len(initial_state)
        samples = np.zeros((n_samples, dim))
        samples[0] = initial_state
        
        current_state = initial_state.copy()
        current_log_density = target_log_density(current_state)
        
        n_accepted = 0
        
        for i in range(1, n_samples):
            # 제안 상태
            proposal = current_state + np.random.normal(0, step_size, dim)
            proposal_log_density = target_log_density(proposal)
            
            # 수용-거부 비율
            log_alpha = min(0, proposal_log_density - current_log_density)
            
            # 수용 여부 결정
            if np.log(np.random.random()) < log_alpha:
                current_state = proposal
                current_log_density = proposal_log_density
                n_accepted += 1
                
            samples[i] = current_state
            
        acceptance_rate = n_accepted / (n_samples - 1)
        
        return {
            'samples': samples,
            'acceptance_rate': acceptance_rate,
            'effective_sample_size': self._effective_sample_size(samples),
            'chain_diagnostics': self._mcmc_diagnostics(samples)
        }
    
    def _effective_sample_size(self, samples: np.ndarray) -> float:
        """유효 표본 크기 계산"""
        # 자기상관함수 계산 (단순화된 버전)
        n, dim = samples.shape
        autocorr_sum = 0
        
        for d in range(dim):
            autocorr = np.correlate(samples[:, d] - np.mean(samples[:, d]), 
                                  samples[:, d] - np.mean(samples[:, d]), mode='full')
            autocorr = autocorr[autocorr.size // 2:]
            autocorr = autocorr / autocorr[0]
            
            # 적분 자기상관시간
            integrated_time = 1 + 2 * np.sum(autocorr[1:min(100, len(autocorr))])
            autocorr_sum += integrated_time
            
        avg_integrated_time = autocorr_sum / dim
        return n / (2 * avg_integrated_time + 1)
    
    def _mcmc_diagnostics(self, samples: np.ndarray) -> dict:
        """MCMC 진단"""
        n, dim = samples.shape
        
        # 트레이스 플롯 통계
        means = np.mean(samples, axis=0)
        stds = np.std(samples, axis=0)
        
        # 겔만-루빈 통계량 (단순화: 체인을 반으로 나눔)
        mid_point = n // 2
        chain1_mean = np.mean(samples[:mid_point], axis=0)
        chain2_mean = np.mean(samples[mid_point:], axis=0)
        
        between_variance = mid_point * (chain1_mean - chain2_mean)**2
        within_variance = (np.var(samples[:mid_point], axis=0) + 
                          np.var(samples[mid_point:], axis=0)) / 2
        
        rhat = np.sqrt((between_variance + within_variance) / within_variance)
        
        return {
            'sample_means': means,
            'sample_stds': stds,
            'rhat_statistics': rhat,
            'convergence_achieved': np.all(rhat < 1.1)
        }


class ModernProbabilityApplications:
    """현대적 확률론 응용"""
    
    def diffusion_model_sampling(self, data_dim: int = 2, n_steps: int = 1000,
                                beta_schedule: str = 'linear') -> dict:
        """확산 모델 샘플링"""
        # 노이즈 스케줄
        if beta_schedule == 'linear':
            betas = np.linspace(0.0001, 0.02, n_steps)
        else:  # cosine
            s = 0.008
            steps = np.arange(n_steps + 1)
            alphas_cumprod = np.cos(((steps / n_steps) + s) / (1 + s) * np.pi * 0.5) ** 2
            betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
            betas = np.clip(betas, 0, 0.999)
        
        alphas = 1 - betas
        alphas_cumprod = np.cumprod(alphas)
        
        # 순방향 과정 (노이즈 추가)
        def forward_process(x0, t):
            noise = np.random.normal(0, 1, x0.shape)
            alpha_t = alphas_cumprod[t]
            return np.sqrt(alpha_t) * x0 + np.sqrt(1 - alpha_t) * noise, noise
        
        # 역방향 과정 (노이즈 제거) - 단순화된 버전
        def reverse_process(xt, t, predicted_noise):
            alpha_t = alphas[t]
            alpha_cumprod_t = alphas_cumprod[t]
            alpha_cumprod_prev = alphas_cumprod[t-1] if t > 0 else 1.0
            
            # 평균 계산
            pred_x0 = (xt - np.sqrt(1 - alpha_cumprod_t) * predicted_noise) / np.sqrt(alpha_cumprod_t)
            direction = (1 - alpha_cumprod_prev) / (1 - alpha_cumprod_t) * betas[t] * predicted_noise
            
            return (xt - direction) / np.sqrt(alpha_t)
        
        return {
            'betas': betas,
            'alphas': alphas,
            'alphas_cumprod': alphas_cumprod,
            'forward_process': forward_process,
            'reverse_process': reverse_process,
            'n_diffusion_steps': n_steps
        }
    
    def neural_sde_simulation(self, initial_state: np.ndarray, T: float,
                             n_steps: int = 1000) -> dict:
        """신경 확률미분방정식 시뮬레이션"""
        dt = T / n_steps
        t = np.linspace(0, T, n_steps + 1)
        dim = len(initial_state)
        
        # 신경망 매개변수 (단순화)
        W_drift = np.random.randn(dim, dim) * 0.1
        b_drift = np.random.randn(dim) * 0.1
        W_diffusion = np.random.randn(dim, dim) * 0.05
        
        # 경로 시뮬레이션
        X = np.zeros((n_steps + 1, dim))
        X[0] = initial_state
        
        for i in range(n_steps):
            # 신경망 드리프트: tanh(Wx + b)
            drift = np.tanh(W_drift @ X[i] + b_drift)
            
            # 신경망 확산: σ(Wx)
            diffusion_coeff = 1 / (1 + np.exp(-(W_diffusion @ X[i])))  # sigmoid
            
            # SDE 업데이트
            dW = np.random.normal(0, np.sqrt(dt), dim)
            X[i+1] = X[i] + drift * dt + diffusion_coeff * dW
            
        return {
            'trajectory': X,
            'time': t,
            'drift_function': lambda x: np.tanh(W_drift @ x + b_drift),
            'diffusion_function': lambda x: 1 / (1 + np.exp(-(W_diffusion @ x))),
            'parameters': {
                'W_drift': W_drift,
                'b_drift': b_drift,
                'W_diffusion': W_diffusion
            }
        }


def demonstrate_probability_applications():
    """고급 확률론 응용의 종합 데모"""
    print("=== 고급 확률론 응용 데모 ===\n")
    
    # 1. 금융수학
    fm = FinancialMathematics()
    
    print("1. 블랙-숄즈 옵션 가격")
    bs_result = fm.black_scholes_option_pricing(S=100, K=105, T=0.25, r=0.05, sigma=0.2)
    mc_result = fm.monte_carlo_option_pricing(S0=100, K=105, T=0.25, r=0.05, sigma=0.2)
    
    print(f"블랙-숄즈 가격: ${bs_result['option_price']:.4f}")
    print(f"몬테카를로 가격: ${mc_result['option_price']:.4f} ± {mc_result['price_std_error']:.4f}")
    print(f"델타: {bs_result['delta']:.4f}")
    
    # 2. 머신러닝
    mlp = MachineLearningProbability()
    
    print("\n2. 베이즈 선형회귀")
    # 예시 데이터 생성
    np.random.seed(42)
    X_train = np.random.randn(50, 3)
    true_w = np.array([1.5, -0.8, 0.3])
    y_train = X_train @ true_w + 0.1 * np.random.randn(50)
    
    bayes_result = mlp.bayesian_linear_regression(X_train, y_train)
    print(f"실제 가중치: {true_w}")
    print(f"베이즈 추정: {bayes_result['posterior_mean']}")
    
    # 3. 물리학
    psp = PhysicalSystemsProbability()
    
    print("\n3. 랑주뱅 동역학")
    def harmonic_force(x):
        return -x  # 조화진동자
        
    langevin_result = psp.langevin_dynamics(
        initial_pos=2.0, temperature=1.0, friction=0.1, 
        force_func=harmonic_force, T=10.0
    )
    print(f"최종 위치: {langevin_result['position'][-1]:.4f}")
    print(f"평균 운동에너지: {langevin_result['energy_conservation']:.4f}")
    
    # 4. 네트워크 이론
    ntp = NetworkTheoryProbability()
    
    print("\n4. 에르되시-레니 랜덤 그래프")
    er_result = ntp.erdos_renyi_random_graph(n=100, p=0.05)
    print(f"연결성분 수: {er_result['connected_components']}")
    print(f"최대 성분 크기: {er_result['largest_component_size']}")
    print(f"거대 성분 존재: {er_result['giant_component_exists']}")
    
    print("\n5. 작은 세상 네트워크")
    sw_result = ntp.small_world_network(n=50, k=6, p=0.1)
    print(f"클러스터링 계수: {sw_result['clustering_coefficient']:.4f}")
    print(f"평균 경로 길이: {sw_result['average_path_length']:.4f}")
    
    # 5. 정보이론
    ita = InformationTheoryApplications()
    
    print("\n6. 상호정보량 분석")
    # 상관된 데이터 생성
    data1 = np.random.randn(1000)
    data2 = 0.7 * data1 + 0.3 * np.random.randn(1000)
    
    mi_result = ita.mutual_information_estimation(data1, data2)
    print(f"상호정보량: {mi_result['mutual_information']:.4f}")
    print(f"상관계수: {mi_result['correlation_coefficient']:.4f}")
    
    # 6. 확률적 알고리즘
    pa = ProbabilisticAlgorithms()
    
    print("\n7. 몬테카를로 적분")
    # ∫₀¹ x² dx = 1/3 계산
    mc_integral = pa.monte_carlo_integration(lambda x: x**2, (0, 1))
    print(f"∫₀¹ x² dx ≈ {mc_integral['integral_estimate']:.6f} ± {mc_integral['error_estimate']:.6f}")
    print(f"이론값: {1/3:.6f}")
    
    print("\n8. MCMC 샘플링 (2D 가우시안)")
    def log_gaussian_2d(x):
        return -0.5 * (x[0]**2 + x[1]**2)
    
    mcmc_result = pa.mcmc_sampling(log_gaussian_2d, np.array([0.0, 0.0]), n_samples=5000)
    print(f"수용률: {mcmc_result['acceptance_rate']:.3f}")
    print(f"유효 표본 크기: {mcmc_result['effective_sample_size']:.0f}")
    print(f"수렴 달성: {mcmc_result['chain_diagnostics']['convergence_achieved']}")
    
    return {
        'financial_models': {
            'black_scholes': bs_result,
            'monte_carlo': mc_result
        },
        'machine_learning': {
            'bayesian_regression': bayes_result
        },
        'physics': {
            'langevin_dynamics': langevin_result
        },
        'networks': {
            'erdos_renyi': er_result,
            'small_world': sw_result
        },
        'information_theory': mi_result,
        'algorithms': {
            'monte_carlo_integration': mc_integral,
            'mcmc_sampling': mcmc_result
        }
    }


def visualization_applications_suite():
    """응용 분야별 시각화"""
    fig, axes = plt.subplots(3, 3, figsize=(18, 15))
    
    # 1. 주가 시뮬레이션 (기하 브라운 운동)
    fm = FinancialMathematics()
    gbm = fm.geometric_brownian_motion(S0=100, mu=0.05, sigma=0.2, T=1.0)
    
    axes[0, 0].plot(gbm['time'], gbm['price_path'])
    axes[0, 0].set_title('기하 브라운 운동 (주가 모델)')
    axes[0, 0].set_xlabel('시간')
    axes[0, 0].set_ylabel('주가')
    axes[0, 0].grid(True)
    
    # 2. 옵션 가격 민감도 (델타)
    strikes = np.linspace(80, 120, 50)
    deltas = []
    for K in strikes:
        bs = fm.black_scholes_option_pricing(S=100, K=K, T=0.25, r=0.05, sigma=0.2)
        deltas.append(bs['delta'])
    
    axes[0, 1].plot(strikes, deltas)
    axes[0, 1].set_title('옵션 델타 vs 행사가격')
    axes[0, 1].set_xlabel('행사가격')
    axes[0, 1].set_ylabel('델타')
    axes[0, 1].grid(True)
    
    # 3. 베이즈 선형회귀
    mlp = MachineLearningProbability()
    np.random.seed(42)
    X = np.linspace(-3, 3, 20).reshape(-1, 1)
    y = 0.5 * X.ravel() + 0.2 * np.random.randn(20)
    
    bayes_reg = mlp.bayesian_linear_regression(np.column_stack([np.ones(20), X.ravel()]), y)
    X_test = np.linspace(-4, 4, 100).reshape(-1, 1)
    X_test_design = np.column_stack([np.ones(100), X_test.ravel()])
    y_pred, y_var = bayes_reg['predict_function'](X_test_design)
    
    axes[0, 2].scatter(X, y, alpha=0.6)
    axes[0, 2].plot(X_test, y_pred, 'r-', label='예측 평균')
    axes[0, 2].fill_between(X_test.ravel(), 
                           y_pred - 2*np.sqrt(y_var), 
                           y_pred + 2*np.sqrt(y_var), 
                           alpha=0.3, label='95% 신뢰구간')
    axes[0, 2].set_title('베이즈 선형회귀')
    axes[0, 2].legend()
    axes[0, 2].grid(True)
    
    # 4. 랑주뱅 동역학
    psp = PhysicalSystemsProbability()
    langevin = psp.langevin_dynamics(2.0, 1.0, 0.1, lambda x: -x, 5.0, 5000)
    
    axes[1, 0].plot(langevin['time'], langevin['position'])
    axes[1, 0].set_title('랑주뱅 동역학 (위치)')
    axes[1, 0].set_xlabel('시간')
    axes[1, 0].set_ylabel('위치')
    axes[1, 0].grid(True)
    
    # 5. SIR 전염병 모델
    bsp = BiologicalSystemsProbability()
    sir = bsp.sir_stochastic_model(S0=990, I0=10, R0=0, beta=0.3, gamma=0.1, T=50)
    
    axes[1, 1].plot(sir['time'], sir['susceptible'], label='감수성')
    axes[1, 1].plot(sir['time'], sir['infected'], label='감염')
    axes[1, 1].plot(sir['time'], sir['recovered'], label='회복')
    axes[1, 1].set_title(f'확률적 SIR 모델 (R₀={sir["basic_reproduction_number"]:.1f})')
    axes[1, 1].set_xlabel('시간')
    axes[1, 1].set_ylabel('인구수')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    # 6. 에르되시-레니 그래프 차수 분포
    ntp = NetworkTheoryProbability()
    er_graph = ntp.erdos_renyi_random_graph(n=200, p=0.02)
    
    axes[1, 2].hist(er_graph['degrees'], bins=20, alpha=0.7, density=True)
    # 이론적 이항분포
    n, p = 199, 0.02
    x_theory = np.arange(0, max(er_graph['degrees'])+1)
    y_theory = stats.binom.pmf(x_theory, n, p)
    axes[1, 2].plot(x_theory, y_theory, 'ro-', alpha=0.8, label='이론분포')
    axes[1, 2].set_title('에르되시-레니 차수 분포')
    axes[1, 2].set_xlabel('차수')
    axes[1, 2].set_ylabel('확률밀도')
    axes[1, 2].legend()
    axes[1, 2].grid(True)
    
    # 7. 몬테카를로 적분 수렴
    pa = ProbabilisticAlgorithms()
    sample_sizes = [100, 500, 1000, 5000, 10000, 50000]
    estimates = []
    errors = []
    
    for n in sample_sizes:
        result = pa.monte_carlo_integration(lambda x: np.sin(x), (0, np.pi), n)
        estimates.append(result['integral_estimate'])
        errors.append(result['error_estimate'])
    
    axes[2, 0].errorbar(sample_sizes, estimates, yerr=errors, fmt='o-')
    axes[2, 0].axhline(y=2.0, color='r', linestyle='--', label='이론값 = 2')
    axes[2, 0].set_title('몬테카를로 적분 수렴')
    axes[2, 0].set_xlabel('표본 크기')
    axes[2, 0].set_ylabel('적분 추정값')
    axes[2, 0].set_xscale('log')
    axes[2, 0].legend()
    axes[2, 0].grid(True)
    
    # 8. MCMC 체인
    mcmc_result = pa.mcmc_sampling(lambda x: -0.5 * np.sum(x**2), np.array([0.0, 0.0]), 
                                  n_samples=2000, step_size=0.5)
    
    axes[2, 1].plot(mcmc_result['samples'][:, 0], label='X₁')
    axes[2, 1].plot(mcmc_result['samples'][:, 1], label='X₂')
    axes[2, 1].set_title(f'MCMC 체인 (수용률: {mcmc_result["acceptance_rate"]:.2f})')
    axes[2, 1].set_xlabel('반복')
    axes[2, 1].set_ylabel('값')
    axes[2, 1].legend()
    axes[2, 1].grid(True)
    
    # 9. MCMC 2D 분포
    axes[2, 2].scatter(mcmc_result['samples'][:, 0], mcmc_result['samples'][:, 1], 
                      alpha=0.5, s=1)
    axes[2, 2].set_title('MCMC 샘플 분포 (2D 가우시안)')
    axes[2, 2].set_xlabel('X₁')
    axes[2, 2].set_ylabel('X₂')
    axes[2, 2].grid(True)
    
    plt.tight_layout()
    plt.savefig('day67_probability_applications_visualization.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return "시각화 완료: day67_probability_applications_visualization.png"


class CryptographyProbability:
    """암호학의 확률론적 보안"""
    
    def perfect_secrecy_demo(self, message_length: int = 8, key_length: int = 8) -> dict:
        """완전 비밀성 데모 (원타임 패드)"""
        # 메시지와 키 생성
        message = np.random.randint(0, 2, message_length)  # 이진 메시지
        key = np.random.randint(0, 2, key_length)  # 이진 키
        
        # 암호화: XOR 연산
        if len(key) >= len(message):
            ciphertext = message ^ key[:len(message)]
            
            # 완전 비밀성 검증: 모든 메시지가 동일한 확률
            perfect_secrecy = True
        else:
            ciphertext = None
            perfect_secrecy = False
            
        return {
            'message': message,
            'key': key,
            'ciphertext': ciphertext,
            'perfect_secrecy': perfect_secrecy,
            'key_reuse_warning': len(key) < 2 * len(message)
        }
    
    def information_theoretic_security(self, key_space_size: int, 
                                     message_space_size: int) -> dict:
        """정보론적 보안 분석"""
        # 키 공간과 메시지 공간의 크기
        H_key = np.log2(key_space_size)
        H_message = np.log2(message_space_size)
        
        # 보안 조건: H(M|C) ≥ H(M) - log|K|
        conditional_entropy_bound = max(0, H_message - H_key)
        
        return {
            'key_entropy': H_key,
            'message_entropy': H_message,
            'conditional_entropy_lower_bound': conditional_entropy_bound,
            'perfectly_secure': H_key >= H_message,
            'security_gap': H_key - H_message
        }


def comprehensive_applications_demo():
    """종합적인 응용 데모"""
    print("=== 고급 확률론 응용 종합 데모 ===\n")
    
    # 실제 응용 사례들을 시연
    results = demonstrate_probability_applications()
    
    # 추가 고급 응용들
    print("\n=== 추가 고급 응용 ===")
    
    # 1. 점프 확산 모델
    fm = FinancialMathematics()
    jump_model = fm.jump_diffusion_merton_model(
        S0=100, mu=0.05, sigma=0.2, lam=0.1, mu_J=-0.1, sigma_J=0.15, T=1.0
    )
    print(f"점프 확산 모델 - 최종 가격: ${jump_model['price_path'][-1]:.2f}")
    print(f"점프 발생 횟수: {jump_model['n_jumps']}")
    
    # 2. 양자 측정 통계
    psp = PhysicalSystemsProbability()
    quantum = psp.quantum_measurement_statistics(n_qubits=3)
    print(f"\n양자 측정 - 양자 엔트로피: {quantum['quantum_entropy']:.4f} bits")
    print(f"본 규칙 검증: {quantum['born_rule_verification']}")
    
    # 3. 암호학 보안 분석
    cp = CryptographyProbability()
    secrecy = cp.perfect_secrecy_demo()
    security = cp.information_theoretic_security(2**8, 2**8)
    print(f"\n암호학 - 완전 비밀성: {secrecy['perfect_secrecy']}")
    print(f"정보론적 보안: {security['perfectly_secure']}")
    
    # 4. 현대적 응용
    mpa = ModernProbabilityApplications()
    diffusion = mpa.diffusion_model_sampling(data_dim=2, n_steps=100)
    neural_sde = mpa.neural_sde_simulation(np.array([1.0, 0.0]), T=2.0, n_steps=1000)
    
    print(f"\n현대적 모델 - 확산 모델 스텝: {diffusion['n_diffusion_steps']}")
    print(f"신경 SDE 최종 상태: {neural_sde['trajectory'][-1]}")
    
    return results


if __name__ == "__main__":
    print("Day 67: 고급 확률론 응용")
    print("="*60)
    
    # 종합 데모 실행
    results = comprehensive_applications_demo()
    
    print("\n=== 응용 분야 요약 ===")
    print("✓ 금융수학: 블랙-숄즈 모델, 점프 확산")
    print("✓ 머신러닝: 베이즈 추론, 가우시안 과정")
    print("✓ 물리학: 랑주뱅 동역학, 양자 측정")
    print("✓ 생물학: 전염병 모델, 인구 유전학")
    print("✓ 정보이론: 엔트로피, 상호정보량")
    print("✓ 네트워크: 랜덤 그래프, 작은 세상")
    print("✓ 암호학: 정보론적 보안")
    print("✓ 확률 알고리즘: 몬테카를로, MCMC")
    print("✓ 현대적 응용: 확산 모델, 신경 SDE")
    
    # 시각화 생성
    visualization_result = visualization_applications_suite()
    print(f"\n{visualization_result}")
    
    print("\n다음: Day 68 - 확률론 전문 주제")