# Day 32 실습: 정보 기하학 완전 구현

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from scipy import stats
from scipy.optimize import minimize, solve_ivp
from scipy.linalg import inv, det, eigvals
from sklearn.datasets import make_classification, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# ================================
# 1. Fisher 정보 행렬 계산
# ================================

class FisherInformation:
    """Fisher 정보 행렬 계산과 분석"""
    
    @staticmethod
    def gaussian_fisher_info(mu, sigma2):
        """가우시안 분포의 Fisher 정보 행렬"""
        I = np.array([[1/sigma2, 0],
                     [0, 1/(2*sigma2**2)]])
        return I
    
    @staticmethod
    def bernoulli_fisher_info(p):
        """베르누이 분포의 Fisher 정보"""
        if p <= 0 or p >= 1:
            return np.inf
        return 1 / (p * (1 - p))
    
    @staticmethod
    def logistic_fisher_info(theta):
        """로지스틱 매개변수의 Fisher 정보"""
        return 0.25  # 상수!
    
    @staticmethod
    def multinomial_fisher_info(p):
        """다항분포의 Fisher 정보 행렬"""
        k = len(p)
        I = np.zeros((k-1, k-1))
        
        for i in range(k-1):
            for j in range(k-1):
                if i == j:
                    I[i, j] = 1/p[i] + 1/p[-1]
                else:
                    I[i, j] = 1/p[-1]
        
        return I
    
    @staticmethod
    def empirical_fisher_info(log_likelihood_func, theta, data, epsilon=1e-6):
        """경험적 Fisher 정보 행렬 계산"""
        n_params = len(theta)
        I_emp = np.zeros((n_params, n_params))
        
        # 수치적 미분으로 score 계산
        scores = []
        for x in data:
            score = np.zeros(n_params)
            for i in range(n_params):
                theta_plus = theta.copy()
                theta_minus = theta.copy()
                theta_plus[i] += epsilon
                theta_minus[i] -= epsilon
                
                score[i] = (log_likelihood_func(theta_plus, x) - 
                           log_likelihood_func(theta_minus, x)) / (2 * epsilon)
            scores.append(score)
        
        scores = np.array(scores)
        I_emp = np.cov(scores.T) * len(data)
        
        return I_emp
    
    @staticmethod
    def condition_number(fisher_matrix):
        """Fisher 정보 행렬의 조건수"""
        eigenvals = eigvals(fisher_matrix)
        eigenvals = eigenvals[eigenvals > 1e-12]  # 수치적으로 0인 고유값 제거
        
        if len(eigenvals) == 0:
            return np.inf
        
        return np.max(eigenvals) / np.min(eigenvals)

# ================================
# 2. 자연 그래디언트 최적화
# ================================

class NaturalGradientOptimizer:
    """자연 그래디언트 최적화기"""
    
    def __init__(self, learning_rate=0.01, damping=1e-6):
        self.learning_rate = learning_rate
        self.damping = damping
        self.history = {'params': [], 'loss': [], 'grad_norm': [], 'nat_grad_norm': []}
    
    def compute_natural_gradient(self, gradient, fisher_info):
        """자연 그래디언트 계산"""
        # 정규화된 Fisher 정보 (수치 안정성)
        regularized_fisher = fisher_info + self.damping * np.eye(len(fisher_info))
        
        try:
            natural_grad = inv(regularized_fisher) @ gradient
        except np.linalg.LinAlgError:
            # 특이행렬인 경우 의사역행렬 사용
            natural_grad = np.linalg.pinv(regularized_fisher) @ gradient
        
        return natural_grad
    
    def update(self, params, gradient, fisher_info, loss):
        """매개변수 업데이트"""
        # 자연 그래디언트 계산
        nat_gradient = self.compute_natural_gradient(gradient, fisher_info)
        
        # 매개변수 업데이트
        new_params = params - self.learning_rate * nat_gradient
        
        # 기록
        self.history['params'].append(params.copy())
        self.history['loss'].append(loss)
        self.history['grad_norm'].append(np.linalg.norm(gradient))
        self.history['nat_grad_norm'].append(np.linalg.norm(nat_gradient))
        
        return new_params, nat_gradient
    
    def optimize(self, objective_func, gradient_func, fisher_info_func, 
                initial_params, max_iter=1000, tolerance=1e-6):
        """최적화 실행"""
        params = initial_params.copy()
        
        for i in range(max_iter):
            # 현재 손실과 그래디언트
            loss = objective_func(params)
            gradient = gradient_func(params)
            fisher_info = fisher_info_func(params)
            
            # 업데이트
            new_params, nat_grad = self.update(params, gradient, fisher_info, loss)
            
            # 수렴 체크
            if np.linalg.norm(new_params - params) < tolerance:
                print(f"수렴함: {i}번째 반복")
                break
            
            params = new_params
            
            if i % 100 == 0:
                print(f"반복 {i}: 손실 = {loss:.6f}, 그래디언트 크기 = {np.linalg.norm(gradient):.6f}")
        
        return params

# ================================
# 3. 통계적 다양체와 좌표계
# ================================

class StatisticalManifold:
    """통계적 다양체의 기하학적 구조"""
    
    def __init__(self, family='exponential'):
        self.family = family
    
    def exponential_coordinates(self, natural_params):
        """자연 매개변수 (θ-좌표)"""
        return natural_params
    
    def expectation_coordinates(self, natural_params):
        """기댓값 매개변수 (η-좌표)"""
        if self.family == 'gaussian':
            theta1, theta2 = natural_params
            mu = -theta1 / (2 * theta2)
            sigma2 = -1 / (2 * theta2)
            return np.array([mu, mu**2 + sigma2])
        
        elif self.family == 'bernoulli':
            theta = natural_params[0]
            p = 1 / (1 + np.exp(-theta))
            return np.array([p])
        
        return natural_params  # 일반적인 경우
    
    def log_partition_function(self, natural_params):
        """로그 분할 함수 ψ(θ)"""
        if self.family == 'gaussian':
            theta1, theta2 = natural_params
            if theta2 >= 0:
                return np.inf
            return -theta1**2 / (4 * theta2) - 0.5 * np.log(-2 * theta2)
        
        elif self.family == 'bernoulli':
            theta = natural_params[0]
            return np.log(1 + np.exp(theta))
        
        return 0
    
    def fisher_metric(self, natural_params):
        """Fisher 계량 (Hessian of log partition function)"""
        epsilon = 1e-6
        k = len(natural_params)
        hessian = np.zeros((k, k))
        
        for i in range(k):
            for j in range(k):
                # 수치적 헤시안
                theta_pp = natural_params.copy()
                theta_pm = natural_params.copy()
                theta_mp = natural_params.copy()
                theta_mm = natural_params.copy()
                
                theta_pp[i] += epsilon
                theta_pp[j] += epsilon
                theta_pm[i] += epsilon
                theta_pm[j] -= epsilon
                theta_mp[i] -= epsilon
                theta_mp[j] += epsilon
                theta_mm[i] -= epsilon
                theta_mm[j] -= epsilon
                
                hessian[i, j] = (self.log_partition_function(theta_pp) -
                               self.log_partition_function(theta_pm) -
                               self.log_partition_function(theta_mp) +
                               self.log_partition_function(theta_mm)) / (4 * epsilon**2)
        
        return hessian
    
    def geodesic_equation(self, t, y):
        """측지선 미분방정식"""
        n = len(y) // 2
        position = y[:n]
        velocity = y[n:]
        
        # Christoffel 기호 계산 (수치적)
        christoffel = self.christoffel_symbols(position)
        
        # 가속도 = -Γ(v,v)
        acceleration = np.zeros(n)
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    acceleration[i] -= christoffel[i, j, k] * velocity[j] * velocity[k]
        
        return np.concatenate([velocity, acceleration])
    
    def christoffel_symbols(self, position, epsilon=1e-6):
        """Christoffel 기호 계산"""
        n = len(position)
        gamma = np.zeros((n, n, n))
        
        # 수치적 계산 (복잡하므로 간단한 근사)
        fisher = self.fisher_metric(position)
        
        try:
            fisher_inv = inv(fisher)
        except:
            fisher_inv = np.linalg.pinv(fisher)
        
        # 간단한 근사: 평평한 공간으로 가정
        return gamma

# ================================
# 4. α-연결과 쌍대 구조
# ================================

class DualConnection:
    """α-연결과 쌍대 구조"""
    
    def __init__(self, alpha=0):
        self.alpha = alpha
    
    def connection_coefficients(self, manifold, position):
        """α-연결의 연결 계수"""
        # 실제 구현은 매우 복잡하므로 개념적 구조만 제시
        n = len(position)
        gamma_alpha = np.zeros((n, n, n))
        
        if abs(self.alpha - 1) < 1e-10:
            # e-연결 (지수적 연결)
            return self.exponential_connection(manifold, position)
        elif abs(self.alpha + 1) < 1e-10:
            # m-연결 (혼합 연결)
            return self.mixture_connection(manifold, position)
        else:
            # 일반 α-연결
            return self.general_alpha_connection(manifold, position)
        
        return gamma_alpha
    
    def exponential_connection(self, manifold, position):
        """지수적 연결 (α=1)"""
        n = len(position)
        return np.zeros((n, n, n))  # 자연 매개변수에서 평평
    
    def mixture_connection(self, manifold, position):
        """혼합 연결 (α=-1)"""
        n = len(position)
        return np.zeros((n, n, n))  # 기댓값 매개변수에서 평평
    
    def general_alpha_connection(self, manifold, position):
        """일반 α-연결"""
        n = len(position)
        gamma_0 = manifold.christoffel_symbols(position)  # Levi-Civita 연결
        
        # α-연결 = Levi-Civita + α-보정항
        # 실제 계산은 복잡하므로 구조만 제시
        return gamma_0

# ================================
# 5. 정보 기하학적 최적화 응용
# ================================

class InformationGeometricOptimization:
    """정보 기하학적 최적화의 실제 응용"""
    
    def __init__(self):
        self.history = {}
    
    def gaussian_mixture_em(self, X, n_components, max_iter=100, tolerance=1e-6):
        """정보 기하학적 EM 알고리즘"""
        n_samples, n_features = X.shape
        
        # 초기화
        weights = np.ones(n_components) / n_components
        means = X[np.random.choice(n_samples, n_components, replace=False)]
        covariances = [np.eye(n_features) for _ in range(n_components)]
        
        log_likelihood_history = []
        
        for iteration in range(max_iter):
            # E-step: m-사영 (혼합 사영)
            responsibilities = self.e_step(X, weights, means, covariances)
            
            # M-step: e-사영 (지수적 사영)
            old_params = (weights.copy(), [m.copy() for m in means], 
                         [c.copy() for c in covariances])
            
            weights, means, covariances = self.m_step(X, responsibilities)
            
            # 로그 우도 계산
            log_likelihood = self.compute_log_likelihood(X, weights, means, covariances)
            log_likelihood_history.append(log_likelihood)
            
            # 수렴 체크
            new_params = (weights, means, covariances)
            if self.check_convergence(old_params, new_params, tolerance):
                break
        
        self.history['log_likelihood'] = log_likelihood_history
        return weights, means, covariances
    
    def e_step(self, X, weights, means, covariances):
        """E-step: 사후 확률 계산 (m-사영)"""
        n_samples, n_features = X.shape
        n_components = len(weights)
        responsibilities = np.zeros((n_samples, n_components))
        
        for i in range(n_components):
            responsibilities[:, i] = weights[i] * stats.multivariate_normal.pdf(
                X, means[i], covariances[i])
        
        # 정규화
        responsibilities /= responsibilities.sum(axis=1, keepdims=True)
        
        return responsibilities
    
    def m_step(self, X, responsibilities):
        """M-step: 매개변수 업데이트 (e-사영)"""
        n_samples, n_features = X.shape
        n_components = responsibilities.shape[1]
        
        # 유효한 샘플 수
        N_k = responsibilities.sum(axis=0)
        
        # 가중치 업데이트
        weights = N_k / n_samples
        
        # 평균 업데이트
        means = []
        for k in range(n_components):
            mean_k = np.sum(responsibilities[:, k:k+1] * X, axis=0) / N_k[k]
            means.append(mean_k)
        
        # 공분산 업데이트
        covariances = []
        for k in range(n_components):
            diff = X - means[k]
            cov_k = np.sum(responsibilities[:, k:k+1] * diff[:, :, np.newaxis] * 
                          diff[:, np.newaxis, :], axis=0) / N_k[k]
            # 정규화 추가
            cov_k += 1e-6 * np.eye(n_features)
            covariances.append(cov_k)
        
        return weights, means, covariances
    
    def compute_log_likelihood(self, X, weights, means, covariances):
        """로그 우도 계산"""
        n_samples = X.shape[0]
        n_components = len(weights)
        
        log_likelihood = 0
        for i in range(n_samples):
            sample_likelihood = 0
            for k in range(n_components):
                sample_likelihood += weights[k] * stats.multivariate_normal.pdf(
                    X[i], means[k], covariances[k])
            log_likelihood += np.log(sample_likelihood)
        
        return log_likelihood
    
    def check_convergence(self, old_params, new_params, tolerance):
        """수렴 체크"""
        old_weights, old_means, old_covs = old_params
        new_weights, new_means, new_covs = new_params
        
        # 가중치 변화
        weight_diff = np.linalg.norm(new_weights - old_weights)
        
        # 평균 변화
        mean_diff = 0
        for old_m, new_m in zip(old_means, new_means):
            mean_diff += np.linalg.norm(new_m - old_m)
        
        return weight_diff < tolerance and mean_diff < tolerance

# ================================
# 6. K-FAC 자연 그래디언트
# ================================

class KFACOptimizer:
    """K-FAC (Kronecker-Factored Approximation) 구현"""
    
    def __init__(self, learning_rate=0.01, damping=1e-3, update_freq=10):
        self.learning_rate = learning_rate
        self.damping = damping
        self.update_freq = update_freq
        
        # Kronecker 인수들
        self.A_factors = {}  # 활성화 공분산
        self.S_factors = {}  # 그래디언트 공분산
        
        # 업데이트 카운터
        self.step_count = 0
    
    def update_factors(self, layer_name, activations, gradients):
        """Kronecker 인수 업데이트"""
        # 활성화 공분산 A
        if activations.ndim == 2:
            # FC layer: [batch_size, input_dim]
            A = np.cov(activations.T)  # [input_dim, input_dim]
        else:
            # Conv layer의 경우 더 복잡한 처리 필요
            A = np.cov(activations.reshape(-1, activations.shape[-1]).T)
        
        # 그래디언트 공분산 S
        if gradients.ndim == 2:
            S = np.cov(gradients.T)  # [output_dim, output_dim]
        else:
            S = np.cov(gradients.reshape(-1, gradients.shape[-1]).T)
        
        # 지수 이동 평균 업데이트
        if layer_name in self.A_factors:
            self.A_factors[layer_name] = 0.95 * self.A_factors[layer_name] + 0.05 * A
            self.S_factors[layer_name] = 0.95 * self.S_factors[layer_name] + 0.05 * S
        else:
            self.A_factors[layer_name] = A
            self.S_factors[layer_name] = S
    
    def compute_natural_gradient(self, layer_name, weight_gradient):
        """K-FAC 자연 그래디언트 계산"""
        if layer_name not in self.A_factors:
            return weight_gradient
        
        A = self.A_factors[layer_name]
        S = self.S_factors[layer_name]
        
        # 정규화
        A_reg = A + self.damping * np.eye(A.shape[0])
        S_reg = S + self.damping * np.eye(S.shape[0])
        
        try:
            # A^{-1} @ G @ S^{-1}
            A_inv = inv(A_reg)
            S_inv = inv(S_reg)
            
            if weight_gradient.ndim == 2:
                natural_grad = A_inv @ weight_gradient @ S_inv
            else:
                natural_grad = weight_gradient  # 벡터인 경우
                
        except np.linalg.LinAlgError:
            natural_grad = weight_gradient
        
        return natural_grad
    
    def step(self, layer_gradients, layer_activations, layer_outputs):
        """K-FAC 업데이트 스텝"""
        self.step_count += 1
        natural_gradients = {}
        
        # 각 레이어에 대해
        for layer_name in layer_gradients:
            # Kronecker 인수 업데이트 (주기적으로)
            if self.step_count % self.update_freq == 0:
                self.update_factors(layer_name, 
                                  layer_activations[layer_name],
                                  layer_outputs[layer_name])
            
            # 자연 그래디언트 계산
            nat_grad = self.compute_natural_gradient(layer_name, 
                                                   layer_gradients[layer_name])
            natural_gradients[layer_name] = nat_grad
        
        return natural_gradients

# ================================
# 7. 시각화 도구들
# ================================

class InformationGeometryVisualization:
    """정보 기하학 시각화 도구"""
    
    def __init__(self):
        self.fig_size = (12, 8)
    
    def plot_fisher_information_surface(self, distribution='gaussian', param_ranges=None):
        """Fisher 정보 행렬의 표면 시각화"""
        if distribution == 'gaussian':
            if param_ranges is None:
                mu_range = np.linspace(-2, 2, 30)
                sigma_range = np.linspace(0.5, 3, 30)
            else:
                mu_range, sigma_range = param_ranges
            
            MU, SIGMA = np.meshgrid(mu_range, sigma_range)
            
            # Fisher 정보 행렬식
            fisher_det = np.zeros_like(MU)
            condition_numbers = np.zeros_like(MU)
            
            for i in range(MU.shape[0]):
                for j in range(MU.shape[1]):
                    mu = MU[i, j]
                    sigma2 = SIGMA[i, j]**2
                    
                    fisher = FisherInformation.gaussian_fisher_info(mu, sigma2)
                    fisher_det[i, j] = det(fisher)
                    condition_numbers[i, j] = FisherInformation.condition_number(fisher)
            
            # 3D 표면 플롯
            fig = plt.figure(figsize=(15, 5))
            
            # Fisher 정보 행렬식
            ax1 = fig.add_subplot(131, projection='3d')
            surf1 = ax1.plot_surface(MU, SIGMA, fisher_det, cmap='viridis', alpha=0.8)
            ax1.set_xlabel('평균 μ')
            ax1.set_ylabel('표준편차 σ')
            ax1.set_zlabel('Fisher 정보 행렬식')
            ax1.set_title('Fisher 정보 행렬식')
            
            # 조건수
            ax2 = fig.add_subplot(132, projection='3d')
            surf2 = ax2.plot_surface(MU, SIGMA, np.log(condition_numbers), cmap='plasma', alpha=0.8)
            ax2.set_xlabel('평균 μ')
            ax2.set_ylabel('표준편차 σ')
            ax2.set_zlabel('log(조건수)')
            ax2.set_title('조건수 (로그 스케일)')
            
            # 등고선 플롯
            ax3 = fig.add_subplot(133)
            contour = ax3.contour(MU, SIGMA, fisher_det, levels=20)
            ax3.clabel(contour, inline=True, fontsize=8)
            ax3.set_xlabel('평균 μ')
            ax3.set_ylabel('표준편차 σ')
            ax3.set_title('Fisher 정보 등고선')
            ax3.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
    
    def plot_optimization_trajectory(self, optimizer_history, title="최적화 궤적"):
        """최적화 궤적 시각화"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 매개변수 궤적
        params_history = np.array(optimizer_history['params'])
        if params_history.shape[1] >= 2:
            axes[0, 0].plot(params_history[:, 0], params_history[:, 1], 'b.-', alpha=0.7)
            axes[0, 0].plot(params_history[0, 0], params_history[0, 1], 'go', markersize=8, label='시작점')
            axes[0, 0].plot(params_history[-1, 0], params_history[-1, 1], 'ro', markersize=8, label='끝점')
            axes[0, 0].set_xlabel('θ₁')
            axes[0, 0].set_ylabel('θ₂')
            axes[0, 0].set_title('매개변수 공간에서의 궤적')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
        
        # 손실 함수
        axes[0, 1].plot(optimizer_history['loss'], 'b-', linewidth=2)
        axes[0, 1].set_xlabel('반복 횟수')
        axes[0, 1].set_ylabel('손실값')
        axes[0, 1].set_title('손실 함수 수렴')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].set_yscale('log')
        
        # 그래디언트 크기
        axes[1, 0].plot(optimizer_history['grad_norm'], 'r-', label='일반 그래디언트', linewidth=2)
        if 'nat_grad_norm' in optimizer_history:
            axes[1, 0].plot(optimizer_history['nat_grad_norm'], 'g-', label='자연 그래디언트', linewidth=2)
        axes[1, 0].set_xlabel('반복 횟수')
        axes[1, 0].set_ylabel('그래디언트 크기')
        axes[1, 0].set_title('그래디언트 크기 변화')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].set_yscale('log')
        
        # 각 매개변수별 변화
        axes[1, 1].plot(params_history)
        axes[1, 1].set_xlabel('반복 횟수')
        axes[1, 1].set_ylabel('매개변수 값')
        axes[1, 1].set_title('매개변수 개별 변화')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        plt.show()
    
    def plot_statistical_manifold(self, manifold_type='simplex'):
        """통계적 다양체 시각화"""
        if manifold_type == 'simplex':
            # 2-심플렉스 (삼각형)
            fig, ax = plt.subplots(figsize=self.fig_size)
            
            # 심플렉스 경계
            triangle = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3)/2], [0, 0]])
            ax.plot(triangle[:, 0], triangle[:, 1], 'k-', linewidth=2)
            
            # 격자점들
            n_points = 20
            for i in range(n_points + 1):
                for j in range(n_points + 1 - i):
                    k = n_points - i - j
                    if i + j + k == n_points:
                        # 베리센터 좌표 → 데카르트 좌표
                        x = (j + 0.5 * k) / n_points
                        y = (np.sqrt(3) * k) / (2 * n_points)
                        ax.plot(x, y, 'b.', markersize=3, alpha=0.6)
            
            ax.set_xlim(-0.1, 1.1)
            ax.set_ylim(-0.1, 1)
            ax.set_aspect('equal')
            ax.set_title('확률 심플렉스 (2-simplex)')
            ax.set_xlabel('p₁ + 0.5p₂')
            ax.set_ylabel('(√3/2)p₂')
            
            # 모서리 레이블
            ax.text(-0.05, 0, 'p₀=1', fontsize=12, ha='right')
            ax.text(1.05, 0, 'p₁=1', fontsize=12, ha='left')
            ax.text(0.5, np.sqrt(3)/2 + 0.05, 'p₂=1', fontsize=12, ha='center')
            
            plt.grid(True, alpha=0.3)
            plt.show()
    
    def plot_geodesics(self, manifold, start_points, end_points):
        """측지선 시각화"""
        fig, ax = plt.subplots(figsize=self.fig_size)
        
        for i, (start, end) in enumerate(zip(start_points, end_points)):
            # 측지선 계산 (단순화된 버전)
            t = np.linspace(0, 1, 100)
            geodesic = np.outer(1-t, start) + np.outer(t, end)
            
            ax.plot(geodesic[:, 0], geodesic[:, 1], linewidth=2, 
                   label=f'측지선 {i+1}', alpha=0.8)
            ax.plot(start[0], start[1], 'go', markersize=8)
            ax.plot(end[0], end[1], 'ro', markersize=8)
        
        ax.set_xlabel('θ₁')
        ax.set_ylabel('θ₂')
        ax.set_title('통계적 다양체에서의 측지선')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.show()
    
    def plot_em_convergence(self, log_likelihood_history):
        """EM 알고리즘 수렴 시각화"""
        plt.figure(figsize=self.fig_size)
        
        plt.plot(log_likelihood_history, 'b-', linewidth=2, marker='o', markersize=4)
        plt.xlabel('반복 횟수')
        plt.ylabel('로그 우도')
        plt.title('EM 알고리즘 수렴 (정보 기하학적 해석)')
        plt.grid(True, alpha=0.3)
        
        # 수렴률 분석
        if len(log_likelihood_history) > 5:
            recent_improvements = np.diff(log_likelihood_history[-10:])
            avg_improvement = np.mean(recent_improvements)
            plt.text(0.7, 0.2, f'최근 평균 개선: {avg_improvement:.2e}', 
                    transform=plt.gca().transAxes, 
                    bbox=dict(boxstyle='round', facecolor='wheat'))
        
        plt.show()

# ================================
# 8. 종합 실습 예제들
# ================================

def comprehensive_examples():
    """종합적인 실습 예제들"""
    
    print("=" * 60)
    print("Day 32: 정보 기하학 종합 실습")
    print("=" * 60)
    
    # 1. Fisher 정보 행렬 분석
    print("\n1. Fisher 정보 행렬 분석")
    print("-" * 40)
    
    # 다양한 분포들의 Fisher 정보
    print("가우시안 분포 (μ=0, σ²=1):")
    fisher_gauss = FisherInformation.gaussian_fisher_info(0, 1)
    print(f"Fisher 정보 행렬:\n{fisher_gauss}")
    print(f"조건수: {FisherInformation.condition_number(fisher_gauss):.2f}")
    
    print("\n베르누이 분포 (p=0.5):")
    fisher_bern = FisherInformation.bernoulli_fisher_info(0.5)
    print(f"Fisher 정보: {fisher_bern:.2f}")
    
    print("\n로지스틱 매개변수:")
    fisher_logit = FisherInformation.logistic_fisher_info(0)
    print(f"Fisher 정보: {fisher_logit:.2f}")
    
    # 다항 분포
    p_multi = np.array([0.3, 0.4, 0.3])
    fisher_multi = FisherInformation.multinomial_fisher_info(p_multi)
    print(f"\n다항 분포 Fisher 정보:\n{fisher_multi}")
    
    # 2. 자연 그래디언트 최적화
    print("\n2. 자연 그래디언트 최적화")
    print("-" * 40)
    
    # 간단한 이차 함수 최적화
    def quadratic_objective(x):
        A = np.array([[10, 1], [1, 1]])
        return 0.5 * x.T @ A @ x
    
    def quadratic_gradient(x):
        A = np.array([[10, 1], [1, 1]])
        return A @ x
    
    def quadratic_fisher(x):
        # Fisher 정보를 Hessian으로 근사
        return np.array([[10, 1], [1, 1]])
    
    # 최적화 실행
    nat_optimizer = NaturalGradientOptimizer(learning_rate=0.1)
    initial_params = np.array([2.0, 2.0])
    
    optimal_params = nat_optimizer.optimize(
        quadratic_objective, quadratic_gradient, quadratic_fisher,
        initial_params, max_iter=50)
    
    print(f"최적 매개변수: {optimal_params}")
    print(f"최종 손실: {quadratic_objective(optimal_params):.6f}")
    
    # 3. 통계적 다양체 분석
    print("\n3. 통계적 다양체 분석")
    print("-" * 40)
    
    # 가우시안 다양체
    gaussian_manifold = StatisticalManifold('gaussian')
    
    # 자연 매개변수
    natural_params = np.array([1.0, -0.5])  # θ₁ = μ/σ², θ₂ = -1/(2σ²)
    
    # 기댓값 매개변수로 변환
    expectation_params = gaussian_manifold.expectation_coordinates(natural_params)
    print(f"자연 매개변수: {natural_params}")
    print(f"기댓값 매개변수: {expectation_params}")
    
    # Fisher 계량
    fisher_metric = gaussian_manifold.fisher_metric(natural_params)
    print(f"Fisher 계량:\n{fisher_metric}")
    
    # 4. 가우시안 혼합 모델 EM
    print("\n4. 정보 기하학적 EM 알고리즘")
    print("-" * 40)
    
    # 가상 데이터 생성
    np.random.seed(42)
    n_samples = 300
    X1 = np.random.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], n_samples//3)
    X2 = np.random.multivariate_normal([3, 3], [[1, -0.3], [-0.3, 1]], n_samples//3)
    X3 = np.random.multivariate_normal([-2, 2], [[0.5, 0], [0, 2]], n_samples//3)
    X = np.vstack([X1, X2, X3])
    
    # EM 알고리즘 실행
    ig_optimizer = InformationGeometricOptimization()
    weights, means, covariances = ig_optimizer.gaussian_mixture_em(X, n_components=3)
    
    print("추정된 가중치:", weights)
    print("추정된 평균:")
    for i, mean in enumerate(means):
        print(f"  성분 {i}: {mean}")
    
    # 5. K-FAC 자연 그래디언트 (개념적)
    print("\n5. K-FAC 자연 그래디언트")
    print("-" * 40)
    
    # 간단한 신경망 레이어 시뮬레이션
    kfac = KFACOptimizer()
    
    # 가상의 활성화와 그래디언트
    layer_activations = {
        'layer1': np.random.randn(32, 10),  # [batch_size, input_dim]
    }
    layer_outputs = {
        'layer1': np.random.randn(32, 5),   # [batch_size, output_dim]
    }
    layer_gradients = {
        'layer1': np.random.randn(10, 5)    # [input_dim, output_dim]
    }
    
    # K-FAC 업데이트
    natural_grads = kfac.step(layer_gradients, layer_activations, layer_outputs)
    
    print(f"원래 그래디언트 크기: {np.linalg.norm(layer_gradients['layer1']):.4f}")
    print(f"자연 그래디언트 크기: {np.linalg.norm(natural_grads['layer1']):.4f}")
    
    # 6. 시각화
    print("\n6. 시각화 생성 중...")
    print("-" * 40)
    
    viz = InformationGeometryVisualization()
    
    # Fisher 정보 표면
    viz.plot_fisher_information_surface('gaussian')
    
    # 최적화 궤적
    viz.plot_optimization_trajectory(nat_optimizer.history, "자연 그래디언트 최적화")
    
    # 통계적 다양체
    viz.plot_statistical_manifold('simplex')
    
    # EM 수렴
    viz.plot_em_convergence(ig_optimizer.history['log_likelihood'])
    
    print("\n종합 실습 완료!")
    print("=" * 60)

# ================================
# 9. 고급 응용 예제
# ================================

def advanced_applications():
    """고급 응용 사례들"""
    
    print("\n고급 응용: 실제 문제에서의 정보 기하학")
    print("=" * 40)
    
    # 1. 신경망에서의 자연 그래디언트 효과
    print("1. 신경망에서의 자연 그래디언트 효과 분석")
    
    # 간단한 분류 문제
    X, y = make_classification(n_samples=1000, n_features=20, n_informative=10, 
                              n_classes=2, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 표준화
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # 간단한 로지스틱 회귀 구현
    class LogisticRegression:
        def __init__(self, use_natural_gradient=False):
            self.use_natural_gradient = use_natural_gradient
            self.w = None
            self.history = {'loss': [], 'accuracy': []}
        
        def sigmoid(self, z):
            return 1 / (1 + np.exp(-np.clip(z, -250, 250)))
        
        def fit(self, X, y, epochs=100, lr=0.01):
            n_samples, n_features = X.shape
            self.w = np.random.randn(n_features) * 0.01
            
            for epoch in range(epochs):
                # 순전파
                z = X @ self.w
                p = self.sigmoid(z)
                
                # 손실
                loss = -np.mean(y * np.log(p + 1e-15) + (1-y) * np.log(1-p + 1e-15))
                
                # 그래디언트
                gradient = X.T @ (p - y) / n_samples
                
                # 업데이트
                if self.use_natural_gradient:
                    # Fisher 정보 행렬 (로지스틱 회귀는 0.25 * X^T X)
                    fisher_info = 0.25 * (X.T @ X) / n_samples
                    fisher_info += 1e-6 * np.eye(n_features)  # 정규화
                    
                    try:
                        natural_grad = inv(fisher_info) @ gradient
                        self.w -= lr * natural_grad
                    except:
                        self.w -= lr * gradient
                else:
                    self.w -= lr * gradient
                
                # 기록
                accuracy = np.mean((p > 0.5) == y)
                self.history['loss'].append(loss)
                self.history['accuracy'].append(accuracy)
    
    # 비교 실험
    models = {
        'SGD': LogisticRegression(use_natural_gradient=False),
        'Natural Gradient': LogisticRegression(use_natural_gradient=True)
    }
    
    for name, model in models.items():
        model.fit(X_train, y_train, epochs=200, lr=0.1)
        final_accuracy = model.history['accuracy'][-1]
        print(f"{name} 최종 정확도: {final_accuracy:.4f}")
    
    # 수렴 속도 비교
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    for name, model in models.items():
        plt.plot(model.history['loss'], label=name, linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('손실')
    plt.title('손실 함수 수렴 비교')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    
    plt.subplot(1, 3, 2)
    for name, model in models.items():
        plt.plot(model.history['accuracy'], label=name, linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('정확도')
    plt.title('정확도 개선 비교')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 매개변수 공간에서의 궤적 (2D 투영)
    plt.subplot(1, 3, 3)
    for name, model in models.items():
        # 첫 두 매개변수만 시각화
        weights_history = []  # 실제로는 각 epoch의 가중치를 저장해야 함
        # 여기서는 개념적 시각화만 수행
    
    plt.title('매개변수 공간 궤적')
    plt.xlabel('w₁')
    plt.ylabel('w₂')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 2. 변분 베이즈에서의 자연 그래디언트
    print("\n2. 변분 베이즈에서의 자연 그래디언트")
    
    # 베이지안 선형 회귀 예제
    class BayesianLinearRegression:
        def __init__(self):
            self.mu_q = None
            self.sigma_q = None
            self.history = {'elbo': []}
        
        def variational_inference(self, X, y, n_iter=100):
            n_features = X.shape[1]
            
            # 초기화
            self.mu_q = np.zeros(n_features)
            self.sigma_q = np.eye(n_features)
            
            # 사전분포 매개변수
            mu_0 = np.zeros(n_features)
            sigma_0 = np.eye(n_features)
            noise_precision = 1.0
            
            for i in range(n_iter):
                # ELBO 계산
                elbo = self.compute_elbo(X, y, mu_0, sigma_0, noise_precision)
                self.history['elbo'].append(elbo)
                
                # 자연 그래디언트 업데이트 (해석적 해)
                precision_q = inv(sigma_0) + noise_precision * (X.T @ X)
                self.sigma_q = inv(precision_q)
                self.mu_q = self.sigma_q @ (inv(sigma_0) @ mu_0 + noise_precision * X.T @ y)
        
        def compute_elbo(self, X, y, mu_0, sigma_0, noise_precision):
            # 간단한 ELBO 계산
            prediction_error = np.sum((y - X @ self.mu_q)**2)
            kl_divergence = 0.5 * (
                np.trace(inv(sigma_0) @ self.sigma_q) +
                (self.mu_q - mu_0).T @ inv(sigma_0) @ (self.mu_q - mu_0) -
                len(mu_0) + np.log(det(sigma_0) / det(self.sigma_q))
            )
            
            elbo = -0.5 * noise_precision * prediction_error - kl_divergence
            return elbo
    
    # 가상 회귀 데이터
    np.random.seed(42)
    n_samples, n_features = 100, 5
    X_reg = np.random.randn(n_samples, n_features)
    true_w = np.random.randn(n_features)
    y_reg = X_reg @ true_w + 0.1 * np.random.randn(n_samples)
    
    # 베이지안 추론
    bayes_lr = BayesianLinearRegression()
    bayes_lr.variational_inference(X_reg, y_reg)
    
    print(f"실제 가중치: {true_w[:3]}")
    print(f"추정 가중치: {bayes_lr.mu_q[:3]}")
    print(f"추정 불확실성 (대각선): {np.diag(bayes_lr.sigma_q)[:3]}")
    
    # ELBO 수렴 시각화
    plt.figure(figsize=(10, 6))
    plt.plot(bayes_lr.history['elbo'], 'b-', linewidth=2)
    plt.xlabel('반복 횟수')
    plt.ylabel('ELBO')
    plt.title('변분 베이즈 ELBO 수렴')
    plt.grid(True, alpha=0.3)
    plt.show()
    
    # 3. 정보 기하학적 최적화의 장점 분석
    print("\n3. 정보 기하학적 최적화의 장점 분석")
    
    # ill-conditioned 문제에서의 성능 비교
    def create_ill_conditioned_problem(condition_number=100):
        """조건수가 큰 이차 문제 생성"""
        eigenvals = np.logspace(0, np.log10(condition_number), 5)
        Q = np.random.randn(5, 5)
        Q, _ = np.linalg.qr(Q)  # 직교 행렬
        A = Q @ np.diag(eigenvals) @ Q.T
        return A
    
    # 다양한 조건수에서 테스트
    condition_numbers = [1, 10, 100, 1000]
    convergence_rates = {'SGD': [], 'Natural': []}
    
    for cond_num in condition_numbers:
        A = create_ill_conditioned_problem(cond_num)
        
        def objective(x):
            return 0.5 * x.T @ A @ x
        
        def gradient(x):
            return A @ x
        
        def fisher_info(x):
            return A
        
        # SGD
        x = np.ones(5)
        sgd_losses = []
        for _ in range(100):
            loss = objective(x)
            grad = gradient(x)
            x -= 0.01 * grad
            sgd_losses.append(loss)
        
        # Natural Gradient
        x = np.ones(5)
        nat_losses = []
        for _ in range(100):
            loss = objective(x)
            grad = gradient(x)
            fisher = fisher_info(x)
            nat_grad = inv(fisher + 1e-8 * np.eye(5)) @ grad
            x -= 0.01 * nat_grad
            nat_losses.append(loss)
        
        # 수렴 속도 계산 (손실이 초기값의 1%가 되는 데 걸리는 반복 수)
        target = sgd_losses[0] * 0.01
        
        sgd_conv = len(sgd_losses)
        for i, loss in enumerate(sgd_losses):
            if loss < target:
                sgd_conv = i
                break
        
        nat_conv = len(nat_losses)
        for i, loss in enumerate(nat_losses):
            if loss < target:
                nat_conv = i
                break
        
        convergence_rates['SGD'].append(sgd_conv)
        convergence_rates['Natural'].append(nat_conv)
        
        print(f"조건수 {cond_num:4d}: SGD {sgd_conv:3d}회, Natural {nat_conv:3d}회")
    
    # 수렴 속도 시각화
    plt.figure(figsize=(10, 6))
    plt.semilogx(condition_numbers, convergence_rates['SGD'], 'r-o', 
                linewidth=2, markersize=8, label='SGD')
    plt.semilogx(condition_numbers, convergence_rates['Natural'], 'b-s', 
                linewidth=2, markersize=8, label='Natural Gradient')
    plt.xlabel('조건수')
    plt.ylabel('수렴까지 반복 횟수')
    plt.title('조건수에 따른 수렴 속도 비교')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    
    print("고급 응용 실습 완료!")

# ================================
# 메인 실행
# ================================

if __name__ == "__main__":
    print("Day 32: 정보 기하학 실습을 시작합니다!")
    print("이 실습에서는 Fisher 정보 행렬, 자연 그래디언트, 통계적 다양체를 실제로 구현합니다.")
    
    # 종합 실습 실행
    comprehensive_examples()
    
    # 고급 응용 실행
    advanced_applications()
    
    print("\n🎉 Day 32 실습이 완료되었습니다!")
    print("정보 기하학의 아름다운 수학과 실제 응용을 완전히 마스터했습니다.")
    print("\n다음은 Day 33: 최대 엔트로피 원리입니다.")