# Day 33 실습: 최대 엔트로피 원리 완전 구현

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from scipy import stats
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp, gamma, digamma
from sklearn.datasets import make_classification, fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# ================================
# 1. 기본 최대 엔트로피 분포들
# ================================

class MaximumEntropyDistributions:
    """제약 조건에 따른 최대 엔트로피 분포들"""
    
    @staticmethod
    def uniform_on_interval(a, b, n_points=1000):
        """구간 [a,b]에서의 최대 엔트로피: 균등분포"""
        x = np.linspace(a, b, n_points)
        density = np.ones_like(x) / (b - a)
        entropy = np.log(b - a)
        
        return {
            'x': x,
            'density': density,
            'entropy': entropy,
            'distribution': 'Uniform',
            'parameters': {'a': a, 'b': b}
        }
    
    @staticmethod
    def exponential_with_mean(mean, n_points=1000):
        """평균이 주어진 양수에서의 최대 엔트로피: 지수분포"""
        x = np.linspace(0, mean * 5, n_points)
        lam = 1 / mean
        density = lam * np.exp(-lam * x)
        entropy = 1 + np.log(mean)
        
        return {
            'x': x,
            'density': density,
            'entropy': entropy,
            'distribution': 'Exponential',
            'parameters': {'lambda': lam, 'mean': mean}
        }
    
    @staticmethod
    def gaussian_with_moments(mean, variance, n_points=1000):
        """평균과 분산이 주어진 실수에서의 최대 엔트로피: 가우시안"""
        std = np.sqrt(variance)
        x = np.linspace(mean - 4*std, mean + 4*std, n_points)
        density = stats.norm.pdf(x, mean, std)
        entropy = 0.5 * np.log(2 * np.pi * np.e * variance)
        
        return {
            'x': x,
            'density': density,
            'entropy': entropy,
            'distribution': 'Gaussian',
            'parameters': {'mean': mean, 'variance': variance}
        }
    
    @staticmethod
    def gamma_with_mean_log_mean(mean, log_mean, n_points=1000):
        """평균과 로그 평균이 주어진 양수에서의 최대 엔트로피: 감마분포"""
        # E[X] = mean, E[log X] = log_mean
        # 수치적으로 매개변수 찾기
        
        def find_gamma_params(mean, log_mean):
            def equations(params):
                alpha, beta = params
                eq1 = alpha / beta - mean  # E[X] = α/β
                eq2 = digamma(alpha) - np.log(beta) - log_mean  # E[log X] = ψ(α) - log(β)
                return [eq1, eq2]
            
            from scipy.optimize import fsolve
            alpha_init = mean**2 / (mean - np.exp(log_mean))**2
            beta_init = mean / (mean - np.exp(log_mean))**2
            
            try:
                alpha, beta = fsolve(equations, [alpha_init, beta_init])
                if alpha > 0 and beta > 0:
                    return alpha, beta
            except:
                pass
            
            # 근사적 해
            psi = log_mean - np.log(mean)
            alpha = (3 - psi + np.sqrt((psi - 3)**2 + 24*psi)) / (12*psi)
            beta = alpha / mean
            return alpha, beta
        
        alpha, beta = find_gamma_params(mean, log_mean)
        
        x = np.linspace(0, mean * 4, n_points)
        density = stats.gamma.pdf(x, alpha, scale=1/beta)
        entropy = alpha - np.log(beta) + np.log(gamma(alpha)) + (1-alpha)*digamma(alpha)
        
        return {
            'x': x,
            'density': density,
            'entropy': entropy,
            'distribution': 'Gamma',
            'parameters': {'alpha': alpha, 'beta': beta, 'mean': mean, 'log_mean': log_mean}
        }

# ================================
# 2. 제약 조건 하 최대 엔트로피 솔버
# ================================

class MaxEntropyConstrainedSolver:
    """일반적인 제약 조건 하에서 최대 엔트로피 분포 계산"""
    
    def __init__(self, support, n_points=100):
        """
        support: 지지집합 (튜플) (a, b) 또는 이산값들의 리스트
        n_points: 연속인 경우 점의 개수
        """
        self.support = support
        self.n_points = n_points
        
        if isinstance(support, (list, np.ndarray)):
            # 이산 지지집합
            self.discrete = True
            self.states = np.array(support)
            self.n_states = len(support)
        else:
            # 연속 지지집합
            self.discrete = False
            self.states = np.linspace(support[0], support[1], n_points)
            self.n_states = n_points
            self.dx = (support[1] - support[0]) / (n_points - 1)
    
    def solve(self, constraint_functions, constraint_values, method='SLSQP', max_iter=1000):
        """
        제약 조건 하에서 최대 엔트로피 분포 계산
        
        constraint_functions: 제약 함수들의 리스트 [f1, f2, ...]
        constraint_values: 제약 값들 [c1, c2, ...]
        """
        n_constraints = len(constraint_functions)
        
        def objective(lagrange_multipliers):
            """음의 엔트로피 (최소화 목적함수)"""
            # 로그 확률 계산
            log_probs = np.zeros(self.n_states)
            for i, f in enumerate(constraint_functions):
                feature_values = np.array([f(state) for state in self.states])
                log_probs -= lagrange_multipliers[i] * feature_values
            
            # 정규화
            if self.discrete:
                log_Z = logsumexp(log_probs)
                probs = np.exp(log_probs - log_Z)
            else:
                log_Z = logsumexp(log_probs) + np.log(self.dx)
                probs = np.exp(log_probs - log_Z)
            
            # 엔트로피
            entropy = -np.sum(probs * (log_probs - log_Z))
            return -entropy  # 최대화를 위해 음수
        
        def constraint_violations(lagrange_multipliers):
            """제약 조건 위반량"""
            # 확률 분포 계산
            log_probs = np.zeros(self.n_states)
            for i, f in enumerate(constraint_functions):
                feature_values = np.array([f(state) for state in self.states])
                log_probs -= lagrange_multipliers[i] * feature_values
            
            if self.discrete:
                log_Z = logsumexp(log_probs)
                probs = np.exp(log_probs - log_Z)
                normalization = 1.0
            else:
                log_Z = logsumexp(log_probs) + np.log(self.dx)
                probs = np.exp(log_probs - log_Z)
                normalization = self.dx
            
            # 제약 조건 기댓값 계산
            violations = []
            for i, (f, target) in enumerate(zip(constraint_functions, constraint_values)):
                feature_values = np.array([f(state) for state in self.states])
                expected_value = np.sum(probs * feature_values) * normalization
                violations.append(expected_value - target)
            
            return violations
        
        # 제약 조건 설정
        constraints = {'type': 'eq', 'fun': constraint_violations}
        
        # 최적화
        result = minimize(
            objective,
            x0=np.zeros(n_constraints),
            method=method,
            constraints=constraints,
            options={'maxiter': max_iter}
        )
        
        if not result.success:
            print(f"최적화 실패: {result.message}")
        
        # 최적 분포 계산
        optimal_lambdas = result.x
        log_probs = np.zeros(self.n_states)
        for i, f in enumerate(constraint_functions):
            feature_values = np.array([f(state) for state in self.states])
            log_probs -= optimal_lambdas[i] * feature_values
        
        if self.discrete:
            log_Z = logsumexp(log_probs)
            optimal_probs = np.exp(log_probs - log_Z)
        else:
            log_Z = logsumexp(log_probs) + np.log(self.dx)
            optimal_probs = np.exp(log_probs - log_Z)
        
        # 엔트로피 계산
        entropy = -np.sum(optimal_probs * (log_probs - log_Z))
        
        return {
            'states': self.states,
            'probabilities': optimal_probs,
            'entropy': entropy,
            'lagrange_multipliers': optimal_lambdas,
            'optimization_result': result,
            'constraint_violations': constraint_violations(optimal_lambdas)
        }

# ================================
# 3. 최대 엔트로피 텍스트 분류기
# ================================

class MaxEntropyTextClassifier:
    """최대 엔트로피 원리 기반 텍스트 분류기"""
    
    def __init__(self, max_iter=1000, tolerance=1e-6, regularization=0.01):
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.regularization = regularization
        
        self.feature_functions = []
        self.feature_names = []
        self.classes = None
        self.n_classes = 0
        self.weights = None
        self.training_history = {'log_likelihood': [], 'gradient_norm': []}
    
    def add_feature_function(self, func, name):
        """특성 함수 추가"""
        self.feature_functions.append(func)
        self.feature_names.append(name)
    
    def compute_features(self, X, y=None):
        """특성 행렬 계산"""
        n_samples = len(X)
        n_features = len(self.feature_functions)
        
        if y is not None:
            # 훈련 시: (샘플, 클래스) 쌍에 대한 특성
            feature_matrix = np.zeros((n_samples * self.n_classes, n_features))
            
            for i, x in enumerate(X):
                for j, cls in enumerate(self.classes):
                    idx = i * self.n_classes + j
                    for k, feature_func in enumerate(self.feature_functions):
                        feature_matrix[idx, k] = feature_func(x, cls)
        else:
            # 예측 시: 각 샘플에 대한 특성
            feature_matrix = np.zeros((n_samples, self.n_classes, n_features))
            
            for i, x in enumerate(X):
                for j, cls in enumerate(self.classes):
                    for k, feature_func in enumerate(self.feature_functions):
                        feature_matrix[i, j, k] = feature_func(x, cls)
        
        return feature_matrix
    
    def fit(self, X, y):
        """최대 엔트로피 모델 훈련"""
        self.classes = np.unique(y)
        self.n_classes = len(self.classes)
        n_features = len(self.feature_functions)
        
        # 특성 행렬 계산
        feature_matrix = self.compute_features(X, y)
        
        # 경험적 특성 기댓값
        empirical_counts = np.zeros(n_features)
        for i, x in enumerate(X):
            y_class = np.where(self.classes == y[i])[0][0]
            idx = i * self.n_classes + y_class
            empirical_counts += feature_matrix[idx]
        
        empirical_means = empirical_counts / len(X)
        
        # 가중치 초기화
        self.weights = np.zeros(n_features)
        
        # 반복적 스케일링 (IIS) 또는 L-BFGS
        for iteration in range(self.max_iter):
            # 모델 확률 계산
            log_probs = self.compute_log_probabilities(X, self.weights)
            probs = np.exp(log_probs)
            
            # 모델 특성 기댓값
            model_means = np.zeros(n_features)
            for i, x in enumerate(X):
                for j, cls in enumerate(self.classes):
                    idx = i * self.n_classes + j
                    model_means += probs[i, j] * feature_matrix[idx]
            model_means /= len(X)
            
            # 그래디언트
            gradient = empirical_means - model_means - self.regularization * self.weights
            
            # 로그 우도
            log_likelihood = 0
            for i, x in enumerate(X):
                y_class = np.where(self.classes == y[i])[0][0]
                log_likelihood += log_probs[i, y_class]
            log_likelihood -= 0.5 * self.regularization * np.sum(self.weights**2)
            
            # 기록
            self.training_history['log_likelihood'].append(log_likelihood)
            self.training_history['gradient_norm'].append(np.linalg.norm(gradient))
            
            # 수렴 체크
            if np.linalg.norm(gradient) < self.tolerance:
                print(f"수렴함: {iteration}번째 반복")
                break
            
            # 가중치 업데이트 (간단한 그래디언트 상승법)
            learning_rate = 0.01
            self.weights += learning_rate * gradient
            
            if iteration % 100 == 0:
                print(f"반복 {iteration}: 로그 우도 = {log_likelihood:.4f}, "
                      f"그래디언트 크기 = {np.linalg.norm(gradient):.6f}")
    
    def compute_log_probabilities(self, X, weights):
        """각 샘플에 대한 클래스별 로그 확률 계산"""
        n_samples = len(X)
        log_probs = np.zeros((n_samples, self.n_classes))
        
        for i, x in enumerate(X):
            for j, cls in enumerate(self.classes):
                # 특성값들과 가중치의 내적
                score = 0
                for k, feature_func in enumerate(self.feature_functions):
                    score += weights[k] * feature_func(x, cls)
                log_probs[i, j] = score
        
        # 소프트맥스 정규화
        log_probs = log_probs - logsumexp(log_probs, axis=1, keepdims=True)
        
        return log_probs
    
    def predict_proba(self, X):
        """확률 예측"""
        log_probs = self.compute_log_probabilities(X, self.weights)
        return np.exp(log_probs)
    
    def predict(self, X):
        """클래스 예측"""
        probs = self.predict_proba(X)
        return self.classes[np.argmax(probs, axis=1)]

# ================================
# 4. 물리학에서의 최대 엔트로피
# ================================

class StatisticalMechanicsMaxEnt:
    """통계역학에서의 최대 엔트로피 응용"""
    
    @staticmethod
    def canonical_ensemble(energies, temperature):
        """정준 앙상블: 고정 온도에서의 볼츠만 분포"""
        k_B = 1.0  # 볼츠만 상수 (단위 설정)
        beta = 1 / (k_B * temperature)
        
        # 볼츠만 분포
        log_probs = -beta * energies
        log_Z = logsumexp(log_probs)
        probabilities = np.exp(log_probs - log_Z)
        
        # 분할함수와 열역학량들
        Z = np.exp(log_Z)
        free_energy = -k_B * temperature * log_Z
        internal_energy = np.sum(probabilities * energies)
        entropy = k_B * (log_Z + beta * internal_energy)
        
        return {
            'probabilities': probabilities,
            'partition_function': Z,
            'free_energy': free_energy,
            'internal_energy': internal_energy,
            'entropy': entropy,
            'temperature': temperature
        }
    
    @staticmethod
    def grand_canonical_ensemble(energies, particle_numbers, temperature, chemical_potential):
        """거대정준 앙상블: 고정 온도와 화학 퍼텐셜"""
        k_B = 1.0
        beta = 1 / (k_B * temperature)
        
        # 거대정준 분포
        log_probs = -beta * (energies - chemical_potential * particle_numbers)
        log_Z = logsumexp(log_probs)
        probabilities = np.exp(log_probs - log_Z)
        
        # 열역학량들
        grand_potential = -k_B * temperature * log_Z
        internal_energy = np.sum(probabilities * energies)
        particle_number = np.sum(probabilities * particle_numbers)
        entropy = k_B * (log_Z + beta * (internal_energy - chemical_potential * particle_number))
        
        return {
            'probabilities': probabilities,
            'grand_partition_function': np.exp(log_Z),
            'grand_potential': grand_potential,
            'internal_energy': internal_energy,
            'particle_number': particle_number,
            'entropy': entropy
        }

# ================================
# 5. 베이지안 추론에서의 최대 엔트로피
# ================================

class MaxEntropyBayesian:
    """베이지안 추론에서의 최대 엔트로피 사전분포"""
    
    @staticmethod
    def jeffreys_prior_gaussian(n_points=1000):
        """가우시안 분포에 대한 Jeffreys 사전분포"""
        # Fisher 정보 행렬 기반
        # 가우시안 N(μ, σ²)에 대해 Jeffrey's prior: p(μ, σ) ∝ 1/σ
        
        mu_range = np.linspace(-5, 5, n_points)
        sigma_range = np.linspace(0.1, 5, n_points)
        
        MU, SIGMA = np.meshgrid(mu_range, sigma_range)
        
        # Jeffrey's prior density (unnormalized)
        prior_density = 1 / SIGMA
        
        return {
            'mu_range': mu_range,
            'sigma_range': sigma_range,
            'prior_density': prior_density,
            'type': 'Jeffreys Prior for Gaussian'
        }
    
    @staticmethod
    def max_entropy_prior_positive(constraint_mean, n_points=1000):
        """양수에서 평균 제약이 있는 최대 엔트로피 사전분포"""
        # 지수분포가 최대 엔트로피
        x = np.linspace(0.01, constraint_mean * 5, n_points)
        lam = 1 / constraint_mean
        density = lam * np.exp(-lam * x)
        
        return {
            'x': x,
            'density': density,
            'mean': constraint_mean,
            'type': 'Maximum Entropy Prior (Exponential)'
        }
    
    @staticmethod
    def max_entropy_prior_simplex(n_categories, n_points=100):
        """심플렉스에서의 최대 엔트로피 사전분포 (균등분포)"""
        if n_categories == 2:
            # 베타 분포 Beta(1,1) = 균등분포
            p = np.linspace(0, 1, n_points)
            density = np.ones_like(p)  # 균등분포
            
            return {
                'p': p,
                'density': density,
                'type': 'Maximum Entropy Prior on [0,1] (Uniform)'
            }
        
        elif n_categories == 3:
            # 2-심플렉스에서의 균등분포
            # 베리센터 좌표 시각화
            n_grid = 50
            points = []
            densities = []
            
            for i in range(n_grid):
                for j in range(n_grid):
                    p1 = i / n_grid
                    p2 = j / n_grid
                    p3 = 1 - p1 - p2
                    
                    if p3 >= 0 and p3 <= 1:
                        points.append([p1, p2, p3])
                        densities.append(1.0)  # 균등분포
            
            return {
                'points': np.array(points),
                'densities': np.array(densities),
                'type': f'Maximum Entropy Prior on {n_categories-1}-simplex'
            }

# ================================
# 6. 머신러닝에서의 정규화로서 최대 엔트로피
# ================================

class MaxEntropyRegularization:
    """최대 엔트로피를 정규화로 사용하는 기법들"""
    
    @staticmethod
    def entropy_regularized_logistic_regression(X, y, lambda_entropy=0.01, max_iter=1000):
        """엔트로피 정규화된 로지스틱 회귀"""
        n_samples, n_features = X.shape
        w = np.zeros(n_features)
        
        history = {'loss': [], 'accuracy': []}
        
        for iteration in range(max_iter):
            # 예측
            z = X @ w
            p = 1 / (1 + np.exp(-z))
            
            # 손실 (음의 로그 우도 + 엔트로피 정규화)
            log_likelihood = np.sum(y * np.log(p + 1e-15) + (1-y) * np.log(1-p + 1e-15))
            
            # 엔트로피 정규화: 가중치 분포의 엔트로피 최대화
            weight_entropy = -np.sum(np.abs(w) * np.log(np.abs(w) + 1e-15))
            
            loss = -log_likelihood - lambda_entropy * weight_entropy
            
            # 그래디언트
            ll_gradient = X.T @ (y - p)
            entropy_gradient = -lambda_entropy * (np.log(np.abs(w) + 1e-15) + 1) * np.sign(w)
            
            gradient = ll_gradient + entropy_gradient
            
            # 업데이트
            learning_rate = 0.01
            w += learning_rate * gradient
            
            # 기록
            accuracy = np.mean((p > 0.5) == y)
            history['loss'].append(loss)
            history['accuracy'].append(accuracy)
            
            if iteration % 100 == 0:
                print(f"반복 {iteration}: 손실 = {loss:.4f}, 정확도 = {accuracy:.4f}")
        
        return w, history
    
    @staticmethod
    def max_entropy_feature_selection(X, y, n_features_select=10):
        """최대 엔트로피 원리 기반 특성 선택"""
        n_samples, n_features = X.shape
        selected_features = []
        
        for step in range(n_features_select):
            best_feature = None
            best_entropy = -np.inf
            
            for feature_idx in range(n_features):
                if feature_idx in selected_features:
                    continue
                
                # 현재 특성을 추가했을 때의 특성 집합
                candidate_features = selected_features + [feature_idx]
                X_subset = X[:, candidate_features]
                
                # 특성 벡터들을 이산화
                X_discrete = np.zeros_like(X_subset, dtype=int)
                for i in range(len(candidate_features)):
                    X_discrete[:, i] = pd.cut(X_subset[:, i], bins=5, labels=False)
                
                # 결합 엔트로피 계산
                joint_entropy = 0
                for label in np.unique(y):
                    label_mask = (y == label)
                    if np.sum(label_mask) > 0:
                        X_label = X_discrete[label_mask]
                        
                        # 고유 패턴과 빈도
                        unique_patterns, counts = np.unique(X_label, axis=0, return_counts=True)
                        probs = counts / np.sum(counts)
                        
                        # 엔트로피
                        entropy_label = -np.sum(probs * np.log(probs + 1e-15))
                        joint_entropy += (np.sum(label_mask) / n_samples) * entropy_label
                
                if joint_entropy > best_entropy:
                    best_entropy = joint_entropy
                    best_feature = feature_idx
            
            if best_feature is not None:
                selected_features.append(best_feature)
                print(f"단계 {step+1}: 특성 {best_feature} 선택 (엔트로피: {best_entropy:.4f})")
        
        return selected_features

# ================================
# 7. 시각화 도구들
# ================================

class MaxEntropyVisualization:
    """최대 엔트로피 관련 시각화"""
    
    def __init__(self):
        self.fig_size = (12, 8)
    
    def plot_maxent_distributions(self):
        """다양한 제약 조건에서의 최대 엔트로피 분포 비교"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. 구간 제약: 균등분포
        uniform_dist = MaximumEntropyDistributions.uniform_on_interval(0, 1)
        axes[0, 0].plot(uniform_dist['x'], uniform_dist['density'], 'b-', linewidth=2)
        axes[0, 0].set_title(f'구간 [0,1] 제약\n균등분포 (H={uniform_dist["entropy"]:.3f})')
        axes[0, 0].set_xlabel('x')
        axes[0, 0].set_ylabel('확률밀도')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. 평균 제약 (양수): 지수분포
        exp_dist = MaximumEntropyDistributions.exponential_with_mean(2.0)
        axes[0, 1].plot(exp_dist['x'], exp_dist['density'], 'r-', linewidth=2)
        axes[0, 1].set_title(f'평균=2.0, x≥0 제약\n지수분포 (H={exp_dist["entropy"]:.3f})')
        axes[0, 1].set_xlabel('x')
        axes[0, 1].set_ylabel('확률밀도')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. 평균+분산 제약: 가우시안
        gauss_dist = MaximumEntropyDistributions.gaussian_with_moments(0, 1)
        axes[0, 2].plot(gauss_dist['x'], gauss_dist['density'], 'g-', linewidth=2)
        axes[0, 2].set_title(f'평균=0, 분산=1 제약\n가우시안 (H={gauss_dist["entropy"]:.3f})')
        axes[0, 2].set_xlabel('x')
        axes[0, 2].set_ylabel('확률밀도')
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. 엔트로피 vs 제약 조건 (가우시안 분산)
        variances = np.linspace(0.1, 5, 100)
        entropies = [0.5 * np.log(2 * np.pi * np.e * var) for var in variances]
        
        axes[1, 0].plot(variances, entropies, 'purple', linewidth=2)
        axes[1, 0].set_title('가우시안 분포: 분산 vs 엔트로피')
        axes[1, 0].set_xlabel('분산')
        axes[1, 0].set_ylabel('엔트로피')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. 지수분포의 평균 vs 엔트로피
        means = np.linspace(0.1, 5, 100)
        entropies_exp = [1 + np.log(mean) for mean in means]
        
        axes[1, 1].plot(means, entropies_exp, 'orange', linewidth=2)
        axes[1, 1].set_title('지수분포: 평균 vs 엔트로피')
        axes[1, 1].set_xlabel('평균')
        axes[1, 1].set_ylabel('엔트로피')
        axes[1, 1].grid(True, alpha=0.3)
        
        # 6. 이산 분포의 균등성 vs 엔트로피
        n_states = range(2, 21)
        max_entropies = [np.log(n) for n in n_states]
        
        axes[1, 2].plot(n_states, max_entropies, 'brown', linewidth=2, marker='o')
        axes[1, 2].set_title('이산 균등분포: 상태수 vs 최대 엔트로피')
        axes[1, 2].set_xlabel('상태 수')
        axes[1, 2].set_ylabel('최대 엔트로피')
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_constraint_space_exploration(self):
        """제약 조건 공간에서의 엔트로피 탐색"""
        # 2차원 제약 조건 공간에서 엔트로피 변화
        solver = MaxEntropyConstrainedSolver(support=(0, 5), n_points=100)
        
        # 제약 1: 평균, 제약 2: 2차 모멘트
        means = np.linspace(1, 4, 20)
        second_moments = np.linspace(2, 20, 20)
        
        MEANS, SECOND_MOMENTS = np.meshgrid(means, second_moments)
        entropies = np.zeros_like(MEANS)
        
        for i in range(len(means)):
            for j in range(len(second_moments)):
                mean_val = MEANS[i, j]
                second_moment_val = SECOND_MOMENTS[i, j]
                
                # 분산 = E[X²] - (E[X])²
                variance = second_moment_val - mean_val**2
                
                if variance > 0:  # 유효한 제약 조건
                    # 가우시안 근사로 엔트로피 계산
                    entropies[i, j] = 0.5 * np.log(2 * np.pi * np.e * variance)
                else:
                    entropies[i, j] = np.nan
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # 3D 표면
        ax1 = fig.add_subplot(121, projection='3d')
        valid_mask = ~np.isnan(entropies)
        surf = ax1.plot_surface(MEANS[valid_mask], SECOND_MOMENTS[valid_mask], 
                               entropies[valid_mask], cmap='viridis', alpha=0.8)
        ax1.set_xlabel('평균 제약')
        ax1.set_ylabel('2차 모멘트 제약')
        ax1.set_zlabel('엔트로피')
        ax1.set_title('제약 조건 공간에서의 엔트로피')
        
        # 등고선
        ax2 = axes[1] if len(axes) > 1 else axes
        contour = ax2.contour(MEANS, SECOND_MOMENTS, entropies, levels=15)
        ax2.clabel(contour, inline=True, fontsize=8)
        ax2.set_xlabel('평균 제약')
        ax2.set_ylabel('2차 모멘트 제약')
        ax2.set_title('엔트로피 등고선')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_physical_ensemble_comparison(self):
        """통계역학 앙상블들의 비교"""
        # 간단한 2레벨 시스템
        energies = np.array([0, 1, 2, 3, 4])  # 에너지 레벨들
        
        temperatures = [0.5, 1.0, 2.0, 5.0]
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, temp in enumerate(temperatures):
            result = StatisticalMechanicsMaxEnt.canonical_ensemble(energies, temp)
            
            axes[i].bar(range(len(energies)), result['probabilities'], 
                       alpha=0.7, color=f'C{i}')
            axes[i].set_title(f'온도 T = {temp}\n'
                            f'엔트로피 = {result["entropy"]:.3f}\n'
                            f'내부 에너지 = {result["internal_energy"]:.3f}')
            axes[i].set_xlabel('에너지 레벨')
            axes[i].set_ylabel('확률')
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_bayesian_prior_comparison(self):
        """베이지안 사전분포들의 비교"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. 양수에서의 최대 엔트로피 사전분포
        maxent_prior = MaxEntropyBayesian.max_entropy_prior_positive(2.0)
        axes[0, 0].plot(maxent_prior['x'], maxent_prior['density'], 'b-', linewidth=2)
        axes[0, 0].set_title('양수에서 평균=2 제약\n최대 엔트로피 사전분포 (지수분포)')
        axes[0, 0].set_xlabel('θ')
        axes[0, 0].set_ylabel('밀도')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. [0,1]에서의 최대 엔트로피 사전분포
        uniform_prior = MaxEntropyBayesian.max_entropy_prior_simplex(2)
        axes[0, 1].plot(uniform_prior['p'], uniform_prior['density'], 'r-', linewidth=2)
        axes[0, 1].set_title('[0,1]에서의 최대 엔트로피\n사전분포 (균등분포)')
        axes[0, 1].set_xlabel('p')
        axes[0, 1].set_ylabel('밀도')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Jeffrey's 사전분포 (가우시안)
        jeffreys = MaxEntropyBayesian.jeffreys_prior_gaussian()
        im = axes[1, 0].contour(jeffreys['mu_range'], jeffreys['sigma_range'], 
                               jeffreys['prior_density'], levels=10)
        axes[1, 0].set_xlabel('μ')
        axes[1, 0].set_ylabel('σ')
        axes[1, 0].set_title('가우시안에 대한 Jeffrey\'s 사전분포')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. 다양한 지수분포의 비교
        means = [0.5, 1.0, 2.0, 4.0]
        x = np.linspace(0, 10, 1000)
        
        for mean_val in means:
            lam = 1 / mean_val
            density = lam * np.exp(-lam * x)
            axes[1, 1].plot(x, density, linewidth=2, label=f'평균={mean_val}')
        
        axes[1, 1].set_title('다양한 평균 제약에서의\n최대 엔트로피 분포 (지수분포)')
        axes[1, 1].set_xlabel('x')
        axes[1, 1].set_ylabel('밀도')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

# ================================
# 8. 종합 실습 예제들
# ================================

def comprehensive_examples():
    """종합적인 실습 예제들"""
    
    print("=" * 60)
    print("Day 33: 최대 엔트로피 원리 종합 실습")
    print("=" * 60)
    
    # 1. 기본 최대 엔트로피 분포들
    print("\n1. 기본 최대 엔트로피 분포들")
    print("-" * 40)
    
    # 다양한 제약 조건에서의 최대 엔트로피 분포
    distributions = []
    
    # 구간 제약
    uniform = MaximumEntropyDistributions.uniform_on_interval(-1, 1)
    distributions.append(("균등분포 [-1,1]", uniform))
    print(f"구간 [-1,1] 제약 → 균등분포, 엔트로피: {uniform['entropy']:.4f}")
    
    # 평균 제약 (양수)
    exponential = MaximumEntropyDistributions.exponential_with_mean(2.0)
    distributions.append(("지수분포 (평균=2)", exponential))
    print(f"평균=2, x≥0 제약 → 지수분포, 엔트로피: {exponential['entropy']:.4f}")
    
    # 평균+분산 제약
    gaussian = MaximumEntropyDistributions.gaussian_with_moments(0, 4)
    distributions.append(("가우시안 (μ=0, σ²=4)", gaussian))
    print(f"평균=0, 분산=4 제약 → 가우시안, 엔트로피: {gaussian['entropy']:.4f}")
    
    # 2. 제약 조건 하 최대 엔트로피 솔버
    print("\n2. 사용자 정의 제약 조건 하 최대 엔트로피")
    print("-" * 40)
    
    # 예시: [0, 4] 구간에서 평균=2, 3차 모멘트=12 제약
    solver = MaxEntropyConstrainedSolver(support=(0, 4), n_points=200)
    
    # 제약 함수들
    mean_func = lambda x: x
    third_moment_func = lambda x: x**3
    
    constraint_functions = [mean_func, third_moment_func]
    constraint_values = [2.0, 12.0]
    
    try:
        result = solver.solve(constraint_functions, constraint_values)
        print(f"최적 엔트로피: {result['entropy']:.4f}")
        print(f"제약 조건 위반: {result['constraint_violations']}")
        print(f"라그랑주 승수: {result['lagrange_multipliers']}")
    except Exception as e:
        print(f"최적화 실패: {e}")
    
    # 3. 물리학에서의 응용
    print("\n3. 통계역학에서의 최대 엔트로피")
    print("-" * 40)
    
    # 5레벨 시스템
    energies = np.array([0, 1, 2, 3, 4])
    temperatures = [0.5, 1.0, 2.0]
    
    print("정준 앙상블 (고정 온도):")
    for temp in temperatures:
        result = StatisticalMechanicsMaxEnt.canonical_ensemble(energies, temp)
        print(f"  T={temp}: 엔트로피={result['entropy']:.3f}, "
              f"내부에너지={result['internal_energy']:.3f}")
    
    # 거대정준 앙상블
    particle_numbers = np.array([0, 1, 2, 3, 4])
    grand_result = StatisticalMechanicsMaxEnt.grand_canonical_ensemble(
        energies, particle_numbers, temperature=2.0, chemical_potential=1.0)
    
    print(f"\n거대정준 앙상블 (T=2.0, μ=1.0):")
    print(f"  엔트로피: {grand_result['entropy']:.3f}")
    print(f"  평균 입자수: {grand_result['particle_number']:.3f}")
    
    # 4. 텍스트 분류에서의 최대 엔트로피
    print("\n4. 최대 엔트로피 텍스트 분류")
    print("-" * 40)
    
    # 간단한 가상 데이터
    texts = [
        "good movie great acting",
        "bad film terrible plot", 
        "excellent story wonderful",
        "awful movie poor quality",
        "amazing film fantastic",
        "horrible story bad acting"
    ]
    labels = [1, 0, 1, 0, 1, 0]  # 1: 긍정, 0: 부정
    
    # 간단한 특성 함수들
    def contains_good(text, label):
        return 1.0 if ('good' in text or 'great' in text or 'excellent' in text or 
                      'wonderful' in text or 'amazing' in text or 'fantastic' in text) and label == 1 else 0.0
    
    def contains_bad(text, label):
        return 1.0 if ('bad' in text or 'terrible' in text or 'awful' in text or 
                      'poor' in text or 'horrible' in text) and label == 0 else 0.0
    
    # 최대 엔트로피 분류기 훈련
    maxent_classifier = MaxEntropyTextClassifier(max_iter=100, tolerance=1e-4)
    maxent_classifier.add_feature_function(contains_good, "contains_positive_words")
    maxent_classifier.add_feature_function(contains_bad, "contains_negative_words")
    
    try:
        maxent_classifier.fit(texts, labels)
        
        # 예측
        test_texts = ["good story", "bad acting"]
        predictions = maxent_classifier.predict(test_texts)
        probabilities = maxent_classifier.predict_proba(test_texts)
        
        print("테스트 예측:")
        for i, text in enumerate(test_texts):
            print(f"  '{text}' → {predictions[i]} (확률: {probabilities[i]})")
    
    except Exception as e:
        print(f"분류기 훈련 실패: {e}")
    
    # 5. 베이지안 추론에서의 최대 엔트로피
    print("\n5. 베이지안 사전분포")
    print("-" * 40)
    
    # 다양한 최대 엔트로피 사전분포들
    
    # 양수 매개변수
    exp_prior = MaxEntropyBayesian.max_entropy_prior_positive(3.0)
    print(f"양수 매개변수 (평균=3 제약) → 지수분포 사전분포")
    
    # 확률 매개변수
    uniform_prior = MaxEntropyBayesian.max_entropy_prior_simplex(2)
    print(f"확률 매개변수 [0,1] → 균등분포 사전분포")
    
    # Jeffrey's 사전분포
    jeffreys_prior = MaxEntropyBayesian.jeffreys_prior_gaussian()
    print(f"가우시안 매개변수 → Jeffrey's 사전분포 (p(μ,σ) ∝ 1/σ)")
    
    # 6. 머신러닝에서의 정규화
    print("\n6. 최대 엔트로피 정규화")
    print("-" * 40)
    
    # 간단한 분류 데이터 생성
    np.random.seed(42)
    X_simple = np.random.randn(100, 5)
    y_simple = (X_simple[:, 0] + X_simple[:, 1] > 0).astype(int)
    
    # 엔트로피 정규화 로지스틱 회귀
    try:
        w_regular, history = MaxEntropyRegularization.entropy_regularized_logistic_regression(
            X_simple, y_simple, lambda_entropy=0.1, max_iter=200)
        
        print(f"엔트로피 정규화 로지스틱 회귀:")
        print(f"  최종 정확도: {history['accuracy'][-1]:.4f}")
        print(f"  가중치 L2 노름: {np.linalg.norm(w_regular):.4f}")
    
    except Exception as e:
        print(f"정규화 회귀 실패: {e}")
    
    # 7. 시각화
    print("\n7. 시각화 생성 중...")
    print("-" * 40)
    
    viz = MaxEntropyVisualization()
    
    # 다양한 최대 엔트로피 분포들
    viz.plot_maxent_distributions()
    
    # 제약 조건 공간 탐색
    viz.plot_constraint_space_exploration()
    
    # 물리학 앙상블 비교
    viz.plot_physical_ensemble_comparison()
    
    # 베이지안 사전분포 비교
    viz.plot_bayesian_prior_comparison()
    
    print("\n종합 실습 완료!")
    print("=" * 60)

# ================================
# 9. 고급 응용 예제
# ================================

def advanced_applications():
    """고급 응용 사례들"""
    
    print("\n고급 응용: 실제 문제에서의 최대 엔트로피")
    print("=" * 40)
    
    # 1. 정보 이론적 특성 선택
    print("1. 최대 엔트로피 특성 선택")
    
    # 가상의 고차원 데이터
    np.random.seed(42)
    n_samples, n_features = 200, 20
    
    # 일부 특성은 타겟과 관련, 일부는 노이즈
    X_informative = np.random.randn(n_samples, 5)
    X_noise = np.random.randn(n_samples, 15) * 0.1
    X_high_dim = np.column_stack([X_informative, X_noise])
    
    # 타겟은 처음 5개 특성에 의존
    y_high_dim = (np.sum(X_informative, axis=1) > 0).astype(int)
    
    # 최대 엔트로피 특성 선택
    try:
        selected_features = MaxEntropyRegularization.max_entropy_feature_selection(
            X_high_dim, y_high_dim, n_features_select=8)
        
        print(f"선택된 특성들: {selected_features}")
        print(f"실제 정보성 특성들: [0, 1, 2, 3, 4]")
        
        # 겹치는 특성 수
        overlap = len(set(selected_features) & set(range(5)))
        print(f"올바르게 선택된 특성 수: {overlap}/5")
    
    except Exception as e:
        print(f"특성 선택 실패: {e}")
    
    # 2. 온라인 학습에서의 최대 엔트로피
    print("\n2. 온라인 최대 엔트로피 학습")
    
    # 시간에 따라 변하는 데이터 스트림
    n_timesteps = 100
    online_accuracies = []
    
    # 초기 모델
    w_online = np.random.randn(3) * 0.01
    learning_rate = 0.01
    
    for t in range(n_timesteps):
        # 시간에 따라 변하는 데이터 분포
        shift = 0.1 * np.sin(t / 10)
        x_t = np.random.randn(3) + shift
        y_t = (np.sum(x_t) > 0).astype(int)
        
        # 예측
        z_t = np.dot(w_online, x_t)
        p_t = 1 / (1 + np.exp(-z_t))
        
        # 온라인 업데이트 (SGD + 엔트로피 정규화)
        grad_ll = (y_t - p_t) * x_t
        
        # 엔트로피 정규화 그래디언트 (가중치 분산 최대화)
        grad_entropy = -0.01 * 2 * w_online  # -λ∇||w||²
        
        # 업데이트
        w_online += learning_rate * (grad_ll + grad_entropy)
        
        # 정확도 기록 (이동 평균)
        if t > 10:
            accuracy = (p_t > 0.5) == y_t
            online_accuracies.append(float(accuracy))
    
    avg_accuracy = np.mean(online_accuracies)
    print(f"온라인 학습 평균 정확도: {avg_accuracy:.4f}")
    
    # 3. 다중 모달 분포의 최대 엔트로피 모델링
    print("\n3. 다중 모달 분포 모델링")
    
    # 복잡한 제약 조건들
    solver_complex = MaxEntropyConstrainedSolver(support=(-5, 5), n_points=500)
    
    # 제약: 평균=0, 분산=4, 4차 모멘트=60 (정규화된 kurtosis > 3)
    mean_constraint = lambda x: x
    variance_constraint = lambda x: x**2
    fourth_moment_constraint = lambda x: x**4
    
    constraint_funcs = [mean_constraint, variance_constraint, fourth_moment_constraint]
    constraint_vals = [0.0, 4.0, 60.0]  # E[X⁴]=60은 높은 kurtosis
    
    try:
        complex_result = solver_complex.solve(constraint_funcs, constraint_vals)
        
        print(f"복잡한 제약 조건 하 최대 엔트로피:")
        print(f"  엔트로피: {complex_result['entropy']:.4f}")
        print(f"  제약 위반: {[f'{v:.6f}' for v in complex_result['constraint_violations']]}")
        
        # 가우시안과 비교
        gaussian_entropy = 0.5 * np.log(2 * np.pi * np.e * 4.0)
        print(f"  가우시안 엔트로피 (참고): {gaussian_entropy:.4f}")
        
        # 분포 모양 확인
        states = complex_result['states']
        probs = complex_result['probabilities']
        
        # 모달 개수 추정 (지역 최대값)
        from scipy.signal import find_peaks
        peaks, _ = find_peaks(probs, height=np.max(probs)*0.1)
        print(f"  추정 모달 수: {len(peaks)}")
    
    except Exception as e:
        print(f"복잡한 최적화 실패: {e}")
    
    # 4. 최대 엔트로피와 인과 추론
    print("\n4. 최대 엔트로피와 인과 추론")
    
    # 간단한 인과 그래프: X → Y → Z
    np.random.seed(42)
    n_causal = 300
    
    # 인과 데이터 생성
    X_causal = np.random.normal(0, 1, n_causal)
    Y_causal = 0.8 * X_causal + np.random.normal(0, 0.5, n_causal)
    Z_causal = 0.6 * Y_causal + np.random.normal(0, 0.4, n_causal)
    
    # 최대 엔트로피 원리로 조건부 독립성 테스트
    # H(Z|X,Y) vs H(Z|Y): X가 주어졌을 때 Y를 추가로 아는 것의 정보량
    
    def compute_conditional_entropy_discrete(target, *conditions):
        """이산화를 통한 조건부 엔트로피 근사"""
        # 이산화
        target_disc = pd.cut(target, bins=10, labels=False)
        conditions_disc = [pd.cut(cond, bins=10, labels=False) for cond in conditions]
        
        # 조건부 엔트로피 계산
        total_entropy = 0
        n_samples = len(target)
        
        # 조건 변수들의 모든 조합
        if len(conditions_disc) == 1:
            cond_values = np.unique(conditions_disc[0])
            for cond_val in cond_values:
                mask = (conditions_disc[0] == cond_val)
                if np.sum(mask) > 0:
                    target_subset = target_disc[mask]
                    
                    # 조건부 분포의 엔트로피
                    unique_vals, counts = np.unique(target_subset, return_counts=True)
                    probs = counts / np.sum(counts)
                    entropy_subset = -np.sum(probs * np.log(probs + 1e-15))
                    
                    # 가중 평균
                    weight = np.sum(mask) / n_samples
                    total_entropy += weight * entropy_subset
        
        return total_entropy
    
    h_z_given_y = compute_conditional_entropy_discrete(Z_causal, Y_causal)
    h_z_given_xy = compute_conditional_entropy_discrete(Z_causal, X_causal, Y_causal)
    
    information_gain = h_z_given_y - h_z_given_xy
    print(f"조건부 엔트로피 H(Z|Y): {h_z_given_y:.4f}")
    print(f"조건부 엔트로피 H(Z|X,Y): {h_z_given_xy:.4f}")
    print(f"정보 획득량 I(Z;X|Y): {information_gain:.4f}")
    
    if information_gain < 0.1:
        print("→ X와 Z는 Y가 주어졌을 때 조건부 독립 (인과 구조 지지)")
    else:
        print("→ X가 Z에 직접적 영향 (더 복잡한 인과 구조)")
    
    # 5. 시각화: 복잡한 결과들
    print("\n5. 고급 결과 시각화")
    
    if 'complex_result' in locals() and complex_result is not None:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 복잡한 제약 조건 하 최대 엔트로피 분포
        axes[0, 0].plot(complex_result['states'], complex_result['probabilities'], 
                       'b-', linewidth=2, label='MaxEnt 분포')
        
        # 비교: 가우시안
        gaussian_compare = stats.norm.pdf(complex_result['states'], 0, 2)
        gaussian_compare /= np.trapz(gaussian_compare, complex_result['states'])
        axes[0, 0].plot(complex_result['states'], gaussian_compare, 
                       'r--', linewidth=2, alpha=0.7, label='가우시안 (σ=2)')
        
        axes[0, 0].set_title('고차 모멘트 제약 하 최대 엔트로피 분포')
        axes[0, 0].set_xlabel('x')
        axes[0, 0].set_ylabel('확률밀도')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 온라인 학습 정확도
        if online_accuracies:
            axes[0, 1].plot(online_accuracies, 'g-', linewidth=2)
            axes[0, 1].set_title('온라인 최대 엔트로피 학습')
            axes[0, 1].set_xlabel('시간 단계')
            axes[0, 1].set_ylabel('정확도')
            axes[0, 1].grid(True, alpha=0.3)
        
        # 인과 데이터 산점도
        axes[1, 0].scatter(X_causal, Y_causal, alpha=0.6, label='X vs Y')
        axes[1, 0].scatter(Y_causal, Z_causal, alpha=0.6, label='Y vs Z')
        axes[1, 0].set_title('인과 관계 데이터')
        axes[1, 0].set_xlabel('원인 변수')
        axes[1, 0].set_ylabel('결과 변수')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 특성 선택 결과
        if 'selected_features' in locals():
            feature_importance = np.zeros(n_features)
            feature_importance[selected_features] = 1
            
            axes[1, 1].bar(range(n_features), feature_importance, 
                          color=['red' if i < 5 else 'blue' for i in range(n_features)],
                          alpha=0.7)
            axes[1, 1].set_title('최대 엔트로피 특성 선택 결과')
            axes[1, 1].set_xlabel('특성 인덱스')
            axes[1, 1].set_ylabel('선택됨 (1) / 선택안됨 (0)')
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    print("고급 응용 실습 완료!")

# ================================
# 메인 실행
# ================================

if __name__ == "__main__":
    print("Day 33: 최대 엔트로피 원리 실습을 시작합니다!")
    print("이 실습에서는 제약 조건 하에서 가장 편향되지 않은 분포를 찾는 원리를 구현합니다.")
    
    # 종합 실습 실행
    comprehensive_examples()
    
    # 고급 응용 실행
    advanced_applications()
    
    print("\n🎉 Day 33 실습이 완료되었습니다!")
    print("최대 엔트로피 원리의 아름다운 철학과 실제 응용을 완전히 마스터했습니다.")
    print("\n다음은 Day 34: 정보 이론과 머신러닝입니다.")