"""
Day 80: 정보 기하학적 최적화 구현
Information Geometric Optimization Implementation

자연 그래디언트, 미러 하강법, 정보기하학적 최적화 방법들을 Python으로 구현합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize, linalg, stats
from scipy.special import softmax, logsumexp
import seaborn as sns
from typing import Callable, Tuple, Optional, List, Dict
import warnings
warnings.filterwarnings('ignore')

class InformationGeometricOptimizer:
    """정보기하학적 최적화의 기본 클래스"""
    
    def __init__(self, learning_rate: float = 0.01, regularization: float = 1e-6):
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.history = {'loss': [], 'params': []}
    
    def fisher_information_matrix(self, params: np.ndarray, 
                                data: Optional[np.ndarray] = None) -> np.ndarray:
        """피셔 정보 행렬 계산"""
        raise NotImplementedError
    
    def gradient(self, params: np.ndarray, data: np.ndarray) -> np.ndarray:
        """그래디언트 계산"""
        raise NotImplementedError
    
    def natural_gradient(self, params: np.ndarray, data: np.ndarray) -> np.ndarray:
        """자연 그래디언트 계산"""
        grad = self.gradient(params, data)
        fisher = self.fisher_information_matrix(params, data)
        
        # 정규화로 수치 안정성 확보
        fisher_reg = fisher + self.regularization * np.eye(len(params))
        
        try:
            nat_grad = linalg.solve(fisher_reg, grad)
        except:
            nat_grad = linalg.pinv(fisher_reg) @ grad
            
        return nat_grad
    
    def update_params(self, params: np.ndarray, data: np.ndarray, 
                     method: str = 'natural') -> np.ndarray:
        """매개변수 업데이트"""
        if method == 'natural':
            direction = self.natural_gradient(params, data)
        elif method == 'standard':
            direction = self.gradient(params, data)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return params - self.learning_rate * direction

class LogisticRegressionIG(InformationGeometricOptimizer):
    """정보기하학적 로지스틱 회귀"""
    
    def __init__(self, learning_rate: float = 0.01, regularization: float = 1e-6):
        super().__init__(learning_rate, regularization)
        
    def sigmoid(self, z: np.ndarray) -> np.ndarray:
        """시그모이드 함수"""
        # 수치 안정성을 위한 clipping
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def log_likelihood(self, params: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
        """로그 우도"""
        z = X @ params
        p = self.sigmoid(z)
        # 수치 안정성을 위한 clipping
        p = np.clip(p, 1e-15, 1-1e-15)
        return np.sum(y * np.log(p) + (1-y) * np.log(1-p))
    
    def gradient(self, params: np.ndarray, data: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        """그래디언트 계산"""
        X, y = data
        z = X @ params
        p = self.sigmoid(z)
        return X.T @ (p - y)
    
    def fisher_information_matrix(self, params: np.ndarray, 
                                data: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> np.ndarray:
        """피셔 정보 행렬"""
        if data is not None:
            X, _ = data
        else:
            raise ValueError("Data required for Fisher information calculation")
            
        z = X @ params
        p = self.sigmoid(z)
        W = np.diag(p * (1 - p))
        
        return X.T @ W @ X
    
    def fit(self, X: np.ndarray, y: np.ndarray, n_iterations: int = 100, 
           method: str = 'natural', verbose: bool = False) -> np.ndarray:
        """모델 훈련"""
        # 절편을 위한 상수 항 추가
        if X.shape[1] == len(y):
            X_ext = np.column_stack([np.ones(len(X)), X])
        else:
            X_ext = X
            
        # 초기 매개변수
        params = np.random.normal(0, 0.1, X_ext.shape[1])
        
        self.history = {'loss': [], 'params': []}
        
        for i in range(n_iterations):
            # 손실 계산
            loss = -self.log_likelihood(params, X_ext, y)
            self.history['loss'].append(loss)
            self.history['params'].append(params.copy())
            
            # 매개변수 업데이트
            params = self.update_params(params, (X_ext, y), method)
            
            if verbose and i % 20 == 0:
                print(f"Iteration {i}, Loss: {loss:.6f}")
        
        return params

class SoftmaxRegressionIG(InformationGeometricOptimizer):
    """정보기하학적 소프트맥스 회귀 (다항 로지스틱 회귀)"""
    
    def __init__(self, n_classes: int, learning_rate: float = 0.01, 
                 regularization: float = 1e-6):
        super().__init__(learning_rate, regularization)
        self.n_classes = n_classes
    
    def softmax_stable(self, z: np.ndarray) -> np.ndarray:
        """안정적인 소프트맥스"""
        z_shifted = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z_shifted)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)
    
    def log_likelihood(self, params: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
        """로그 우도"""
        W = params.reshape(-1, self.n_classes)
        z = X @ W
        log_probs = z - logsumexp(z, axis=1, keepdims=True)
        return np.sum(y * log_probs)
    
    def gradient(self, params: np.ndarray, data: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        """그래디언트 계산"""
        X, y = data
        W = params.reshape(-1, self.n_classes)
        z = X @ W
        p = self.softmax_stable(z)
        
        grad_W = X.T @ (p - y)
        return grad_W.flatten()
    
    def fisher_information_matrix(self, params: np.ndarray, 
                                data: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> np.ndarray:
        """피셔 정보 행렬 (블록 대각 근사)"""
        if data is not None:
            X, _ = data
        else:
            raise ValueError("Data required for Fisher information calculation")
            
        W = params.reshape(-1, self.n_classes)
        z = X @ W
        p = self.softmax_stable(z)
        
        n_features = X.shape[1]
        fisher = np.zeros((len(params), len(params)))
        
        for i in range(len(X)):
            # 각 샘플에 대한 기여
            p_i = p[i]
            x_i = X[i]
            
            # 정보 행렬의 블록
            H_i = np.diag(p_i) - np.outer(p_i, p_i)
            
            # Kronecker 곱으로 확장
            fisher_i = np.kron(H_i, np.outer(x_i, x_i))
            fisher += fisher_i
            
        return fisher

class MirrorDescent:
    """미러 하강법 구현"""
    
    def __init__(self, mirror_function: str = 'entropy', learning_rate: float = 0.1):
        self.mirror_function = mirror_function
        self.learning_rate = learning_rate
        
    def bregman_divergence(self, x: np.ndarray, y: np.ndarray) -> float:
        """브레그만 발산"""
        if self.mirror_function == 'entropy':
            # 엔트로피 정규화: F(x) = sum(x*log(x))
            return np.sum(x * np.log(x/y) - x + y)
        elif self.mirror_function == 'squared':
            # 제곱 정규화: F(x) = 0.5*||x||²
            return 0.5 * np.sum((x - y)**2)
        else:
            raise ValueError(f"Unknown mirror function: {self.mirror_function}")
    
    def mirror_map(self, gradient: np.ndarray, current_point: np.ndarray) -> np.ndarray:
        """미러 맵 (프록시멀 연산자)"""
        if self.mirror_function == 'entropy':
            # 심플렉스 제약에서의 엔트로피 정규화
            # θ_new = argmin_θ {η⟨g, θ⟩ + D_ent(θ, θ_old)}
            log_update = np.log(current_point) - self.learning_rate * gradient
            unnormalized = np.exp(log_update)
            return unnormalized / np.sum(unnormalized)
        elif self.mirror_function == 'squared':
            # 유클리드 공간에서의 제곱 정규화
            return current_point - self.learning_rate * gradient
        else:
            raise ValueError(f"Unknown mirror function: {self.mirror_function}")
    
    def optimize(self, objective_func: Callable, gradient_func: Callable,
                initial_point: np.ndarray, n_iterations: int = 100,
                constraint_set: Optional[str] = None) -> List[np.ndarray]:
        """미러 하강법 최적화"""
        trajectory = [initial_point.copy()]
        current_point = initial_point.copy()
        
        for i in range(n_iterations):
            # 그래디언트 계산
            grad = gradient_func(current_point)
            
            # 미러 업데이트
            current_point = self.mirror_map(grad, current_point)
            
            # 제약 조건 투영 (필요한 경우)
            if constraint_set == 'simplex':
                # 심플렉스 투영
                current_point = np.maximum(current_point, 0)
                current_point = current_point / np.sum(current_point)
            
            trajectory.append(current_point.copy())
        
        return trajectory

class AdaptivePreconditioner:
    """적응적 전처리 방법들"""
    
    def __init__(self, method: str = 'adagrad', beta1: float = 0.9, 
                 beta2: float = 0.999, eps: float = 1e-8):
        self.method = method
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.reset()
    
    def reset(self):
        """상태 리셋"""
        self.t = 0
        self.m = None  # 1차 모멘트
        self.v = None  # 2차 모멘트
        self.G = None  # 누적 그래디언트 제곱
    
    def update(self, gradient: np.ndarray) -> np.ndarray:
        """적응적 그래디언트 계산"""
        self.t += 1
        
        if self.method == 'adagrad':
            if self.G is None:
                self.G = np.zeros_like(gradient)
            
            self.G += gradient**2
            adapted_grad = gradient / (np.sqrt(self.G) + self.eps)
            
        elif self.method == 'adam':
            if self.m is None:
                self.m = np.zeros_like(gradient)
                self.v = np.zeros_like(gradient)
            
            # 모멘트 업데이트
            self.m = self.beta1 * self.m + (1 - self.beta1) * gradient
            self.v = self.beta2 * self.v + (1 - self.beta2) * gradient**2
            
            # 편향 보정
            m_hat = self.m / (1 - self.beta1**self.t)
            v_hat = self.v / (1 - self.beta2**self.t)
            
            adapted_grad = m_hat / (np.sqrt(v_hat) + self.eps)
            
        elif self.method == 'rmsprop':
            if self.v is None:
                self.v = np.zeros_like(gradient)
            
            self.v = self.beta2 * self.v + (1 - self.beta2) * gradient**2
            adapted_grad = gradient / (np.sqrt(self.v) + self.eps)
            
        else:
            raise ValueError(f"Unknown method: {self.method}")
        
        return adapted_grad

class NaturalEvolutionStrategy:
    """자연 진화 전략 (Natural Evolution Strategy)"""
    
    def __init__(self, population_size: int = 50, learning_rate: float = 0.1):
        self.population_size = population_size
        self.learning_rate = learning_rate
    
    def sample_population(self, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
        """개체군 샘플링"""
        return np.random.multivariate_normal(mean, cov, self.population_size)
    
    def natural_gradient_estimate(self, population: np.ndarray, fitness: np.ndarray,
                                mean: np.ndarray, cov: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """자연 그래디언트 추정"""
        # 적합도에 따른 순위 계산
        ranks = stats.rankdata(-fitness)  # 높은 적합도가 낮은 순위
        utilities = np.maximum(0, np.log(self.population_size/2 + 1) - np.log(ranks))
        utilities = utilities / np.sum(utilities) - 1/self.population_size
        
        # 자연 그래디언트 계산
        deviations = population - mean
        
        # 평균에 대한 그래디언트
        grad_mean = np.sum(utilities[:, np.newaxis] * deviations, axis=0)
        
        # 공분산에 대한 그래디언트 (대각 근사)
        cov_inv = np.linalg.inv(cov)
        grad_cov = np.zeros_like(cov)
        
        for i in range(self.population_size):
            deviation = deviations[i]
            grad_cov += utilities[i] * (np.outer(deviation, deviation) - cov)
        
        grad_cov = 0.5 * cov_inv @ grad_cov @ cov_inv
        
        return grad_mean, grad_cov
    
    def optimize(self, objective_func: Callable, initial_mean: np.ndarray,
                initial_cov: np.ndarray, n_generations: int = 100) -> List[Dict]:
        """NES 최적화"""
        mean = initial_mean.copy()
        cov = initial_cov.copy()
        history = []
        
        for gen in range(n_generations):
            # 개체군 샘플링
            population = self.sample_population(mean, cov)
            
            # 적합도 평가
            fitness = np.array([objective_func(individual) for individual in population])
            
            # 자연 그래디언트 계산
            grad_mean, grad_cov = self.natural_gradient_estimate(
                population, fitness, mean, cov)
            
            # 매개변수 업데이트
            mean += self.learning_rate * grad_mean
            cov += self.learning_rate * grad_cov
            
            # 공분산 행렬의 양정치성 보장
            eigenvals, eigenvecs = np.linalg.eigh(cov)
            eigenvals = np.maximum(eigenvals, 1e-6)
            cov = eigenvecs @ np.diag(eigenvals) @ eigenvecs.T
            
            # 기록
            history.append({
                'generation': gen,
                'mean': mean.copy(),
                'cov': cov.copy(),
                'fitness_mean': np.mean(fitness),
                'fitness_best': np.max(fitness)
            })
        
        return history

def demonstrate_logistic_regression():
    """로지스틱 회귀에서 자연 그래디언트 vs 일반 그래디언트"""
    print("=== 로지스틱 회귀: 자연 그래디언트 vs 일반 그래디언트 ===")
    
    # 데이터 생성
    np.random.seed(42)
    n_samples = 1000
    n_features = 2
    
    # 선형 분리 가능한 데이터
    X = np.random.randn(n_samples, n_features)
    true_weights = np.array([2.0, -1.5])
    true_bias = 0.5
    
    z = X @ true_weights + true_bias + 0.1 * np.random.randn(n_samples)
    y = (z > 0).astype(float)
    
    # 모델 훈련
    model = LogisticRegressionIG(learning_rate=0.1)
    
    # 일반 그래디언트
    print("일반 그래디언트로 훈련...")
    params_sgd = model.fit(X, y, n_iterations=100, method='standard', verbose=False)
    loss_history_sgd = model.history['loss']
    
    # 자연 그래디언트
    print("자연 그래디언트로 훈련...")
    model_ng = LogisticRegressionIG(learning_rate=0.1)
    params_ng = model_ng.fit(X, y, n_iterations=100, method='natural', verbose=False)
    loss_history_ng = model_ng.history['loss']
    
    # 결과 시각화
    plt.figure(figsize=(15, 10))
    
    # 손실 함수 수렴
    plt.subplot(2, 3, 1)
    plt.plot(loss_history_sgd, 'b-', label='일반 그래디언트', linewidth=2)
    plt.plot(loss_history_ng, 'r-', label='자연 그래디언트', linewidth=2)
    plt.xlabel('반복횟수')
    plt.ylabel('음의 로그우도')
    plt.title('수렴 비교')
    plt.legend()
    plt.grid(True)
    plt.yscale('log')
    
    # 결정 경계
    plt.subplot(2, 3, 2)
    
    # 데이터 포인트
    colors = ['red' if label == 0 else 'blue' for label in y]
    plt.scatter(X[:, 0], X[:, 1], c=colors, alpha=0.6, s=20)
    
    # 결정 경계 그리기
    x_min, x_max = X[:, 0].min()-1, X[:, 0].max()+1
    y_min, y_max = X[:, 1].min()-1, X[:, 1].max()+1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 50),
                        np.linspace(y_min, y_max, 50))
    
    # 일반 그래디언트 결정 경계
    X_grid = np.column_stack([np.ones(xx.ravel().shape), xx.ravel(), yy.ravel()])
    Z_sgd = model.sigmoid(X_grid @ params_sgd).reshape(xx.shape)
    plt.contour(xx, yy, Z_sgd, levels=[0.5], colors='blue', linestyles='--', linewidths=2)
    
    # 자연 그래디언트 결정 경계
    Z_ng = model_ng.sigmoid(X_grid @ params_ng).reshape(xx.shape)
    plt.contour(xx, yy, Z_ng, levels=[0.5], colors='red', linestyles='-', linewidths=2)
    
    plt.xlabel('X1')
    plt.ylabel('X2')
    plt.title('결정 경계 비교')
    plt.legend(['일반 GD', '자연 GD'])
    
    # 매개변수 궤적
    plt.subplot(2, 3, 3)
    params_history_sgd = np.array(model.history['params'])
    params_history_ng = np.array(model_ng.history['params'])
    
    plt.plot(params_history_sgd[:, 1], params_history_sgd[:, 2], 'b-', alpha=0.7, label='일반 GD')
    plt.plot(params_history_ng[:, 1], params_history_ng[:, 2], 'r-', alpha=0.7, label='자연 GD')
    plt.scatter([true_weights[0]], [true_weights[1]], color='green', s=100, 
               marker='*', label='실제 값', zorder=5)
    plt.xlabel('w1')
    plt.ylabel('w2')
    plt.title('매개변수 공간에서의 궤적')
    plt.legend()
    plt.grid(True)
    
    # 피셔 정보 행렬의 고유값
    plt.subplot(2, 3, 4)
    fisher_eigenvals = []
    
    for params in params_history_ng[::5]:  # 5개마다 샘플링
        X_ext = np.column_stack([np.ones(len(X)), X])
        fisher = model_ng.fisher_information_matrix(params, (X_ext, y))
        eigenvals = np.linalg.eigvals(fisher)
        fisher_eigenvals.append(eigenvals)
    
    fisher_eigenvals = np.array(fisher_eigenvals)
    iterations_sampled = range(0, len(params_history_ng), 5)
    
    plt.plot(iterations_sampled, fisher_eigenvals[:, 0], 'r-', label='최대 고유값')
    plt.plot(iterations_sampled, fisher_eigenvals[:, -1], 'b-', label='최소 고유값')
    plt.xlabel('반복횟수')
    plt.ylabel('고유값')
    plt.title('피셔 정보 행렬의 고유값')
    plt.legend()
    plt.grid(True)
    plt.yscale('log')
    
    # 조건수
    plt.subplot(2, 3, 5)
    condition_numbers = fisher_eigenvals[:, 0] / fisher_eigenvals[:, -1]
    plt.plot(iterations_sampled, condition_numbers, 'purple', linewidth=2)
    plt.xlabel('반복횟수')
    plt.ylabel('조건수')
    plt.title('피셔 정보 행렬의 조건수')
    plt.grid(True)
    plt.yscale('log')
    
    # 그래디언트 노름 비교
    plt.subplot(2, 3, 6)
    grad_norms_sgd = []
    grad_norms_ng = []
    
    X_ext = np.column_stack([np.ones(len(X)), X])
    for i in range(0, len(params_history_sgd), 5):
        # 일반 그래디언트 노름
        grad_sgd = model.gradient(params_history_sgd[i], (X_ext, y))
        grad_norms_sgd.append(np.linalg.norm(grad_sgd))
        
        # 자연 그래디언트 노름
        grad_ng = model_ng.natural_gradient(params_history_ng[i], (X_ext, y))
        grad_norms_ng.append(np.linalg.norm(grad_ng))
    
    plt.plot(iterations_sampled, grad_norms_sgd, 'b-', label='일반 그래디언트')
    plt.plot(iterations_sampled, grad_norms_ng, 'r-', label='자연 그래디언트')
    plt.xlabel('반복횟수')
    plt.ylabel('그래디언트 노름')
    plt.title('그래디언트 크기 비교')
    plt.legend()
    plt.grid(True)
    plt.yscale('log')
    
    plt.tight_layout()
    plt.show()
    
    print(f"최종 매개변수 (일반): {params_sgd}")
    print(f"최종 매개변수 (자연): {params_ng}")
    print(f"실제 매개변수: [{true_bias}, {true_weights[0]}, {true_weights[1]}]")

def demonstrate_mirror_descent():
    """미러 하강법 시연"""
    print("\n=== 미러 하강법 시연 ===")
    
    # 심플렉스에서의 최적화 문제
    # min <c, x> subject to x ∈ Δ (심플렉스)
    np.random.seed(42)
    n_dim = 5
    c = np.random.randn(n_dim)  # 선형 목적함수 계수
    
    def objective(x):
        return np.dot(c, x)
    
    def gradient(x):
        return c
    
    # 초기점 (심플렉스 내부)
    initial_point = np.ones(n_dim) / n_dim
    
    # 미러 하강법 (엔트로피 정규화)
    mirror_opt = MirrorDescent(mirror_function='entropy', learning_rate=0.1)
    trajectory_mirror = mirror_opt.optimize(
        objective, gradient, initial_point, n_iterations=100, constraint_set='simplex')
    
    # 비교: 표준 그래디언트 하강법 (투영)
    def projected_gd(x, grad, lr):
        # 그래디언트 스텝
        x_new = x - lr * grad
        # 심플렉스 투영
        x_new = np.maximum(x_new, 0)
        x_new = x_new / np.sum(x_new) if np.sum(x_new) > 0 else x
        return x_new
    
    trajectory_pgd = [initial_point.copy()]
    current_pgd = initial_point.copy()
    lr = 0.1
    
    for _ in range(100):
        grad = gradient(current_pgd)
        current_pgd = projected_gd(current_pgd, grad, lr)
        trajectory_pgd.append(current_pgd.copy())
    
    # 결과 시각화
    plt.figure(figsize=(15, 10))
    
    # 목적함수 값 진화
    plt.subplot(2, 3, 1)
    obj_values_mirror = [objective(x) for x in trajectory_mirror]
    obj_values_pgd = [objective(x) for x in trajectory_pgd]
    
    plt.plot(obj_values_mirror, 'r-', linewidth=2, label='미러 하강법')
    plt.plot(obj_values_pgd, 'b-', linewidth=2, label='투영 그래디언트 하강법')
    plt.xlabel('반복횟수')
    plt.ylabel('목적함수 값')
    plt.title('수렴 비교')
    plt.legend()
    plt.grid(True)
    
    # 심플렉스 제약 만족도
    plt.subplot(2, 3, 2)
    constraint_violation_mirror = [abs(np.sum(x) - 1) for x in trajectory_mirror]
    constraint_violation_pgd = [abs(np.sum(x) - 1) for x in trajectory_pgd]
    
    plt.plot(constraint_violation_mirror, 'r-', linewidth=2, label='미러 하강법')
    plt.plot(constraint_violation_pgd, 'b-', linewidth=2, label='투영 그래디언트 하강법')
    plt.xlabel('반복횟수')
    plt.ylabel('제약 위반도')
    plt.title('제약 조건 만족')
    plt.legend()
    plt.grid(True)
    plt.yscale('log')
    
    # 각 차원의 진화
    plt.subplot(2, 3, 3)
    trajectory_mirror_array = np.array(trajectory_mirror)
    for i in range(min(3, n_dim)):  # 처음 3개 차원만 표시
        plt.plot(trajectory_mirror_array[:, i], label=f'x_{i+1}', alpha=0.7)
    plt.xlabel('반복횟수')
    plt.ylabel('확률')
    plt.title('미러 하강법: 확률 진화')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(2, 3, 4)
    trajectory_pgd_array = np.array(trajectory_pgd)
    for i in range(min(3, n_dim)):
        plt.plot(trajectory_pgd_array[:, i], label=f'x_{i+1}', alpha=0.7)
    plt.xlabel('반복횟수')
    plt.ylabel('확률')
    plt.title('투영 GD: 확률 진화')
    plt.legend()
    plt.grid(True)
    
    # 브레그만 발산 진화
    plt.subplot(2, 3, 5)
    bregman_distances = []
    for i in range(1, len(trajectory_mirror)):
        dist = mirror_opt.bregman_divergence(trajectory_mirror[i], trajectory_mirror[i-1])
        bregman_distances.append(dist)
    
    plt.plot(bregman_distances, 'purple', linewidth=2)
    plt.xlabel('반복횟수')
    plt.ylabel('브레그만 발산')
    plt.title('스텝 간 브레그만 발산')
    plt.grid(True)
    plt.yscale('log')
    
    # 최종 해의 분포
    plt.subplot(2, 3, 6)
    final_mirror = trajectory_mirror[-1]
    final_pgd = trajectory_pgd[-1]
    
    indices = range(n_dim)
    width = 0.35
    
    plt.bar([i - width/2 for i in indices], final_mirror, width, 
           label='미러 하강법', alpha=0.7, color='red')
    plt.bar([i + width/2 for i in indices], final_pgd, width, 
           label='투영 GD', alpha=0.7, color='blue')
    
    # 최적해 (해석적)
    optimal_solution = np.zeros(n_dim)
    optimal_solution[np.argmin(c)] = 1.0
    plt.plot(indices, optimal_solution, 'go', markersize=8, label='최적해')
    
    plt.xlabel('차원')
    plt.ylabel('확률')
    plt.title('최종 해')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    print(f"미러 하강법 최종해: {final_mirror}")
    print(f"투영 GD 최종해: {final_pgd}")
    print(f"해석적 최적해: {optimal_solution}")

def demonstrate_adaptive_methods():
    """적응적 최적화 방법 비교"""
    print("\n=== 적응적 최적화 방법 비교 ===")
    
    # 목적함수: 로젠브록 함수
    def rosenbrock(x):
        return 100 * (x[1] - x[0]**2)**2 + (1 - x[0])**2
    
    def rosenbrock_grad(x):
        grad = np.zeros_like(x)
        grad[0] = -400 * x[0] * (x[1] - x[0]**2) - 2 * (1 - x[0])
        grad[1] = 200 * (x[1] - x[0]**2)
        return grad
    
    # 초기점
    x0 = np.array([-1.0, 1.0])
    n_iterations = 1000
    learning_rate = 0.001
    
    # 다양한 최적화 방법
    methods = ['sgd', 'adagrad', 'rmsprop', 'adam']
    trajectories = {}
    
    for method in methods:
        if method == 'sgd':
            # 표준 SGD
            trajectory = [x0.copy()]
            x = x0.copy()
            
            for _ in range(n_iterations):
                grad = rosenbrock_grad(x)
                x = x - learning_rate * grad
                trajectory.append(x.copy())
                
        else:
            # 적응적 방법들
            preconditioner = AdaptivePreconditioner(method=method)
            trajectory = [x0.copy()]
            x = x0.copy()
            
            for _ in range(n_iterations):
                grad = rosenbrock_grad(x)
                adapted_grad = preconditioner.update(grad)
                x = x - learning_rate * adapted_grad
                trajectory.append(x.copy())
        
        trajectories[method] = np.array(trajectory)
    
    # 결과 시각화
    plt.figure(figsize=(15, 10))
    
    # 로젠브록 함수 등고선
    x_range = np.linspace(-2, 2, 100)
    y_range = np.linspace(-1, 3, 100)
    X, Y = np.meshgrid(x_range, y_range)
    Z = 100 * (Y - X**2)**2 + (1 - X)**2
    
    plt.subplot(2, 3, 1)
    contour = plt.contour(X, Y, Z, levels=np.logspace(0, 3, 20), colors='gray', alpha=0.5)
    
    colors = ['blue', 'red', 'green', 'orange']
    for i, method in enumerate(methods):
        traj = trajectories[method]
        plt.plot(traj[:, 0], traj[:, 1], color=colors[i], 
                linewidth=2, label=method.upper(), alpha=0.8)
        plt.scatter(traj[0, 0], traj[0, 1], color=colors[i], s=100, marker='o')
        plt.scatter(traj[-1, 0], traj[-1, 1], color=colors[i], s=100, marker='s')
    
    plt.scatter(1, 1, color='black', s=200, marker='*', label='최적점')
    plt.xlabel('x1')
    plt.ylabel('x2')
    plt.title('최적화 궤적')
    plt.legend()
    plt.grid(True)
    
    # 목적함수 값 진화
    plt.subplot(2, 3, 2)
    for i, method in enumerate(methods):
        traj = trajectories[method]
        obj_values = [rosenbrock(x) for x in traj]
        plt.plot(obj_values, color=colors[i], linewidth=2, label=method.upper())
    
    plt.xlabel('반복횟수')
    plt.ylabel('목적함수 값')
    plt.title('수렴 비교')
    plt.legend()
    plt.grid(True)
    plt.yscale('log')
    
    # 최적점으로부터의 거리
    plt.subplot(2, 3, 3)
    optimal_point = np.array([1.0, 1.0])
    
    for i, method in enumerate(methods):
        traj = trajectories[method]
        distances = [np.linalg.norm(x - optimal_point) for x in traj]
        plt.plot(distances, color=colors[i], linewidth=2, label=method.upper())
    
    plt.xlabel('반복횟수')
    plt.ylabel('최적점으로부터의 거리')
    plt.title('수렴 속도')
    plt.legend()
    plt.grid(True)
    plt.yscale('log')
    
    # 그래디언트 노름
    plt.subplot(2, 3, 4)
    for i, method in enumerate(methods):
        traj = trajectories[method]
        grad_norms = [np.linalg.norm(rosenbrock_grad(x)) for x in traj]
        plt.plot(grad_norms, color=colors[i], linewidth=2, label=method.upper())
    
    plt.xlabel('반복횟수')
    plt.ylabel('그래디언트 노름')
    plt.title('그래디언트 크기')
    plt.legend()
    plt.grid(True)
    plt.yscale('log')
    
    # 스텝 크기 (각 차원별)
    plt.subplot(2, 3, 5)
    for i, method in enumerate(methods):
        if method != 'sgd':
            traj = trajectories[method]
            step_sizes = []
            for j in range(1, len(traj)):
                step = np.linalg.norm(traj[j] - traj[j-1])
                step_sizes.append(step)
            plt.plot(step_sizes, color=colors[i], linewidth=2, label=method.upper())
    
    plt.xlabel('반복횟수')
    plt.ylabel('스텝 크기')
    plt.title('적응적 스텝 크기')
    plt.legend()
    plt.grid(True)
    plt.yscale('log')
    
    # 최종 성능 비교
    plt.subplot(2, 3, 6)
    final_errors = []
    final_iterations = []
    
    tolerance = 1e-6
    for method in methods:
        traj = trajectories[method]
        distances = [np.linalg.norm(x - optimal_point) for x in traj]
        
        # 수렴 반복 횟수
        converged_iter = next((i for i, d in enumerate(distances) if d < tolerance), len(distances))
        final_iterations.append(converged_iter)
        
        # 최종 오차
        final_errors.append(distances[-1])
    
    x_pos = np.arange(len(methods))
    
    plt.bar(x_pos, final_iterations, alpha=0.7, color=colors[:len(methods)])
    plt.xlabel('방법')
    plt.ylabel('수렴 반복 횟수')
    plt.title('수렴 속도 비교')
    plt.xticks(x_pos, [m.upper() for m in methods])
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    # 성능 통계
    print("\n성능 비교:")
    for i, method in enumerate(methods):
        traj = trajectories[method]
        final_point = traj[-1]
        final_error = np.linalg.norm(final_point - optimal_point)
        final_obj = rosenbrock(final_point)
        
        print(f"{method.upper()}:")
        print(f"  최종점: [{final_point[0]:.6f}, {final_point[1]:.6f}]")
        print(f"  최종 오차: {final_error:.6e}")
        print(f"  최종 목적함수: {final_obj:.6e}")
        print(f"  수렴 반복 횟수: {final_iterations[i]}")
        print()

def demonstrate_natural_evolution_strategy():
    """자연 진화 전략 시연"""
    print("\n=== 자연 진화 전략 (NES) ===")
    
    # 목적함수: 구형 함수 (sphere function)
    def sphere_function(x):
        return -np.sum(x**2)  # 최대화 문제로 변환
    
    # 초기 매개변수
    dimension = 5
    initial_mean = np.zeros(dimension)
    initial_cov = np.eye(dimension)
    
    # NES 최적화
    nes = NaturalEvolutionStrategy(population_size=50, learning_rate=0.1)
    history = nes.optimize(sphere_function, initial_mean, initial_cov, n_generations=50)
    
    # 결과 시각화
    plt.figure(figsize=(15, 8))
    
    # 적합도 진화
    plt.subplot(2, 3, 1)
    generations = [h['generation'] for h in history]
    fitness_mean = [h['fitness_mean'] for h in history]
    fitness_best = [h['fitness_best'] for h in history]
    
    plt.plot(generations, fitness_mean, 'b-', linewidth=2, label='평균 적합도')
    plt.plot(generations, fitness_best, 'r-', linewidth=2, label='최고 적합도')
    plt.xlabel('세대')
    plt.ylabel('적합도')
    plt.title('적합도 진화')
    plt.legend()
    plt.grid(True)
    
    # 평균 벡터 진화
    plt.subplot(2, 3, 2)
    mean_evolution = np.array([h['mean'] for h in history])
    
    for i in range(min(3, dimension)):
        plt.plot(generations, mean_evolution[:, i], label=f'μ_{i+1}', linewidth=2)
    
    plt.xlabel('세대')
    plt.ylabel('평균')
    plt.title('평균 벡터 진화')
    plt.legend()
    plt.grid(True)
    
    # 공분산 대각 원소 진화
    plt.subplot(2, 3, 3)
    cov_diag_evolution = np.array([np.diag(h['cov']) for h in history])
    
    for i in range(min(3, dimension)):
        plt.plot(generations, cov_diag_evolution[:, i], label=f'σ²_{i+1}', linewidth=2)
    
    plt.xlabel('세대')
    plt.ylabel('분산')
    plt.title('분산 진화')
    plt.legend()
    plt.grid(True)
    plt.yscale('log')
    
    # 공분산 행렬의 조건수
    plt.subplot(2, 3, 4)
    condition_numbers = []
    
    for h in history:
        eigenvals = np.linalg.eigvals(h['cov'])
        cond_num = np.max(eigenvals) / np.min(eigenvals)
        condition_numbers.append(cond_num)
    
    plt.plot(generations, condition_numbers, 'purple', linewidth=2)
    plt.xlabel('세대')
    plt.ylabel('조건수')
    plt.title('공분산 행렬 조건수')
    plt.grid(True)
    plt.yscale('log')
    
    # 개체군 분포 (2D 투영)
    plt.subplot(2, 3, 5)
    
    # 초기와 최종 분포 비교
    initial_samples = nes.sample_population(initial_mean, initial_cov)
    final_mean = history[-1]['mean']
    final_cov = history[-1]['cov']
    final_samples = nes.sample_population(final_mean, final_cov)
    
    plt.scatter(initial_samples[:, 0], initial_samples[:, 1], 
               alpha=0.6, color='blue', s=20, label='초기 개체군')
    plt.scatter(final_samples[:, 0], final_samples[:, 1], 
               alpha=0.6, color='red', s=20, label='최종 개체군')
    plt.scatter(0, 0, color='black', s=100, marker='*', label='최적점')
    
    plt.xlabel('x1')
    plt.ylabel('x2')
    plt.title('개체군 분포 (2D 투영)')
    plt.legend()
    plt.grid(True)
    
    # 적응도 분포
    plt.subplot(2, 3, 6)
    initial_fitness = [sphere_function(x) for x in initial_samples]
    final_fitness = [sphere_function(x) for x in final_samples]
    
    plt.hist(initial_fitness, bins=20, alpha=0.6, color='blue', 
            density=True, label='초기')
    plt.hist(final_fitness, bins=20, alpha=0.6, color='red', 
            density=True, label='최종')
    
    plt.xlabel('적합도')
    plt.ylabel('밀도')
    plt.title('적합도 분포')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    print(f"초기 평균: {initial_mean}")
    print(f"최종 평균: {final_mean}")
    print(f"최적점: {np.zeros(dimension)}")
    print(f"최종 오차: {np.linalg.norm(final_mean):.6e}")

def main():
    """메인 실행 함수"""
    print("Day 80: 정보 기하학적 최적화")
    print("=" * 50)
    
    # 로지스틱 회귀 비교
    demonstrate_logistic_regression()
    
    # 미러 하강법
    demonstrate_mirror_descent()
    
    # 적응적 최적화 방법
    demonstrate_adaptive_methods()
    
    # 자연 진화 전략
    demonstrate_natural_evolution_strategy()
    
    print("\n정보 기하학적 최적화 학습 완료!")
    print("다양한 최적화 방법의 기하학적 원리를 이해했습니다.")

if __name__ == "__main__":
    main()