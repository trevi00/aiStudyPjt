"""
머신러닝 응용 과정 - Week 6: 베이지안 머신러닝
=========================================

학습 내용:
- 베이지안 선형 회귀
- 가우시안 과정
- 베이지안 최적화
- 변분 추론

실습 과제:
- 불확실성을 고려한 예측
- 하이퍼파라미터 최적화
- 능동 학습 전략
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import multivariate_normal
from scipy.optimize import minimize
from sklearn.datasets import make_regression, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel, ConstantKernel as C
from sklearn.ensemble import RandomForestRegressor
import warnings
warnings.filterwarnings('ignore')

# 베이지안 최적화 라이브러리
try:
    from skopt import gp_minimize
    from skopt.space import Real, Integer
    from skopt.utils import use_named_args
    from skopt.acquisition import gaussian_ei
    SKOPT_AVAILABLE = True
except ImportError:
    SKOPT_AVAILABLE = False
    print("scikit-optimize가 설치되지 않았습니다. 일부 기능이 제한됩니다.")

# 한글 폰트 설정
plt.rcParams['font.family'] = ['DejaVu Sans', 'Malgun Gothic', 'AppleGothic']
plt.rcParams['axes.unicode_minus'] = False

print("="*60)
print("Week 6: 베이지안 머신러닝")
print("="*60)

# 1. 베이지안 선형 회귀
print("\n1. 베이지안 선형 회귀")
print("-" * 50)

class BayesianLinearRegression:
    """베이지안 선형 회귀 클래스"""
    
    def __init__(self, alpha=1.0, beta=1.0):
        """
        alpha: 가중치의 정밀도 (precision)
        beta: 노이즈의 정밀도
        """
        self.alpha = alpha  # 가중치 prior precision
        self.beta = beta    # 노이즈 precision
        self.mean = None    # 가중치 posterior 평균
        self.cov = None     # 가중치 posterior 공분산
        self.X_train = None
        self.y_train = None
    
    def fit(self, X, y):
        """베이지안 선형 회귀 학습"""
        # Design matrix에 bias term 추가
        X_with_bias = np.column_stack([np.ones(len(X)), X])
        
        # Prior: w ~ N(0, (1/alpha) * I)
        S_inv = self.alpha * np.eye(X_with_bias.shape[1])
        
        # Posterior 계산
        # S_inv = alpha * I + beta * X^T * X
        S_inv += self.beta * X_with_bias.T @ X_with_bias
        self.cov = np.linalg.inv(S_inv)
        
        # 평균: S * beta * X^T * y
        self.mean = self.beta * self.cov @ X_with_bias.T @ y
        
        self.X_train = X
        self.y_train = y
        
        return self
    
    def predict(self, X, return_std=False):
        """예측 (불확실성 포함)"""
        X_with_bias = np.column_stack([np.ones(len(X)), X])
        
        # 예측 평균
        y_mean = X_with_bias @ self.mean
        
        if return_std:
            # 예측 분산 = 1/beta + x^T * S * x
            y_var = 1/self.beta + np.sum((X_with_bias @ self.cov) * X_with_bias, axis=1)
            y_std = np.sqrt(y_var)
            return y_mean, y_std
        
        return y_mean
    
    def sample_posterior(self, n_samples=100):
        """가중치 posterior에서 샘플링"""
        return np.random.multivariate_normal(self.mean, self.cov, n_samples)
    
    def predictive_distribution(self, X, n_samples=100):
        """예측 분포 샘플링"""
        X_with_bias = np.column_stack([np.ones(len(X)), X])
        
        # 가중치 샘플링
        w_samples = self.sample_posterior(n_samples)
        
        # 각 가중치 샘플에 대한 예측
        predictions = []
        for w in w_samples:
            y_pred = X_with_bias @ w
            # 노이즈 추가
            y_pred += np.random.normal(0, 1/np.sqrt(self.beta), len(X))
            predictions.append(y_pred)
        
        return np.array(predictions)

def demonstrate_bayesian_regression():
    """베이지안 선형 회귀 시연"""
    # 데이터 생성
    np.random.seed(42)
    n_samples = 50
    X = np.linspace(0, 1, n_samples)
    true_w = [0.5, -2, 3]  # [bias, w1, w2]
    X_poly = np.column_stack([X, X**2])  # 다항식 특성
    y = true_w[0] + true_w[1] * X + true_w[2] * X**2 + np.random.normal(0, 0.3, n_samples)
    
    # 베이지안 회귀 모델
    models = {
        'High Precision (α=10, β=10)': BayesianLinearRegression(alpha=10, beta=10),
        'Medium Precision (α=1, β=1)': BayesianLinearRegression(alpha=1, beta=1),
        'Low Precision (α=0.1, β=0.1)': BayesianLinearRegression(alpha=0.1, beta=0.1)
    }
    
    # 테스트 데이터
    X_test = np.linspace(-0.2, 1.2, 100)
    X_test_poly = np.column_stack([X_test, X_test**2])
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.ravel()
    
    for idx, (name, model) in enumerate(models.items()):
        # 모델 학습
        model.fit(X_poly, y)
        
        # 예측
        y_pred, y_std = model.predict(X_test_poly, return_std=True)
        
        # 예측 분포 샘플
        pred_samples = model.predictive_distribution(X_test_poly, n_samples=50)
        
        # 플롯
        ax = axes[idx]
        
        # 학습 데이터
        ax.scatter(X, y, alpha=0.7, color='black', s=50, label='학습 데이터')
        
        # 예측 평균
        ax.plot(X_test, y_pred, 'r-', linewidth=2, label='예측 평균')
        
        # 신뢰구간
        ax.fill_between(X_test, y_pred - 2*y_std, y_pred + 2*y_std, 
                       alpha=0.3, color='red', label='95% 신뢰구간')
        
        # 예측 분포 샘플 (일부만)
        for i in range(min(10, len(pred_samples))):
            ax.plot(X_test, pred_samples[i], 'b-', alpha=0.1, linewidth=0.5)
        
        ax.set_title(name)
        ax.legend()
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
    
    # 가중치 posterior 분포 (마지막 모델)
    ax = axes[3]
    w_samples = models['Medium Precision (α=1, β=1)'].sample_posterior(1000)
    
    ax.hist(w_samples[:, 0], alpha=0.5, bins=30, label='bias')
    ax.hist(w_samples[:, 1], alpha=0.5, bins=30, label='w1 (linear)')
    ax.hist(w_samples[:, 2], alpha=0.5, bins=30, label='w2 (quadratic)')
    ax.axvline(true_w[0], color='black', linestyle='--', alpha=0.8, label='true bias')
    ax.axvline(true_w[1], color='blue', linestyle='--', alpha=0.8, label='true w1')
    ax.axvline(true_w[2], color='orange', linestyle='--', alpha=0.8, label='true w2')
    ax.set_title('가중치 Posterior 분포')
    ax.legend()
    ax.set_xlabel('값')
    ax.set_ylabel('빈도')
    
    plt.tight_layout()
    plt.show()
    
    return models

# 베이지안 선형 회귀 시연
print("1.1 베이지안 선형 회귀 시연")
bayesian_models = demonstrate_bayesian_regression()

# 2. 가우시안 과정 (Gaussian Process)
print("\n\n2. 가우시안 과정 (Gaussian Process)")
print("-" * 50)

class CustomGaussianProcess:
    """커스텀 가우시안 과정 구현"""
    
    def __init__(self, kernel=None, noise=1e-6):
        if kernel is None:
            # RBF 커널 (기본값)
            self.kernel = lambda x1, x2, l=1.0, sigma=1.0: sigma**2 * np.exp(-0.5 * np.sum((x1[:, None] - x2[None, :])**2, axis=2) / l**2)
        else:
            self.kernel = kernel
        
        self.noise = noise
        self.X_train = None
        self.y_train = None
        self.K_inv = None
    
    def fit(self, X, y, length_scale=1.0, sigma=1.0):
        """가우시안 과정 학습"""
        self.X_train = X
        self.y_train = y
        self.length_scale = length_scale
        self.sigma = sigma
        
        # 커널 행렬 계산
        K = self.kernel(X, X, self.length_scale, self.sigma)
        K += self.noise * np.eye(len(X))  # 노이즈 추가
        
        # 역행렬 계산 (수치적 안정성을 위해 Cholesky 분해 사용)
        try:
            L = np.linalg.cholesky(K)
            self.K_inv = np.linalg.inv(L) @ np.linalg.inv(L).T
        except np.linalg.LinAlgError:
            # Cholesky 분해 실패 시 일반 역행렬 사용
            self.K_inv = np.linalg.inv(K)
        
        return self
    
    def predict(self, X_test, return_std=False):
        """예측"""
        # 테스트 데이터와 학습 데이터 간 커널
        K_star = self.kernel(self.X_train, X_test, self.length_scale, self.sigma)
        
        # 예측 평균
        mu = K_star.T @ self.K_inv @ self.y_train
        
        if return_std:
            # 테스트 데이터 간 커널
            K_star_star = self.kernel(X_test, X_test, self.length_scale, self.sigma)
            
            # 예측 분산
            var = np.diag(K_star_star) - np.diag(K_star.T @ self.K_inv @ K_star)
            std = np.sqrt(np.maximum(var, 0))  # 수치적 안정성
            
            return mu, std
        
        return mu
    
    def sample_posterior(self, X_test, n_samples=5):
        """posterior에서 함수 샘플링"""
        mu, std = self.predict(X_test, return_std=True)
        
        # 테스트 점들 간 공분산 행렬
        K_star_star = self.kernel(X_test, X_test, self.length_scale, self.sigma)
        K_star = self.kernel(self.X_train, X_test, self.length_scale, self.sigma)
        
        # Posterior 공분산
        cov = K_star_star - K_star.T @ self.K_inv @ K_star
        
        # 샘플링
        samples = np.random.multivariate_normal(mu, cov + 1e-6*np.eye(len(X_test)), n_samples)
        
        return samples

def demonstrate_gaussian_process():
    """가우시안 과정 시연"""
    # 데이터 생성
    def true_function(x):
        return 0.5 * np.sin(3 * x) + 0.3 * np.cos(5 * x) + 0.1 * x
    
    np.random.seed(42)
    X_train = np.array([0.1, 0.3, 0.5, 0.6, 0.8]).reshape(-1, 1)
    y_train = true_function(X_train.ravel()) + 0.1 * np.random.randn(len(X_train))
    
    X_test = np.linspace(0, 1, 100).reshape(-1, 1)
    y_true = true_function(X_test.ravel())
    
    # 다양한 커널로 가우시안 과정 비교
    kernels = {
        'RBF (l=0.1)': (RBF(length_scale=0.1), 'blue'),
        'RBF (l=0.3)': (RBF(length_scale=0.3), 'red'),
        'RBF (l=1.0)': (RBF(length_scale=1.0), 'green'),
        'Matern (ν=1.5)': (Matern(length_scale=0.3, nu=1.5), 'orange'),
        'RBF + Noise': (RBF(length_scale=0.3) + WhiteKernel(noise_level=0.1), 'purple')
    }
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.ravel()
    
    for idx, (name, (kernel, color)) in enumerate(kernels.items()):
        if idx >= len(axes):
            break
        
        # 가우시안 과정 모델
        gp = GaussianProcessRegressor(kernel=kernel, random_state=42)
        gp.fit(X_train, y_train)
        
        # 예측
        y_pred, y_std = gp.predict(X_test, return_std=True)
        
        # 플롯
        ax = axes[idx]
        
        # 학습 데이터
        ax.scatter(X_train, y_train, c='black', s=100, zorder=10, 
                  edgecolors='white', linewidth=2, label='학습 데이터')
        
        # 실제 함수
        ax.plot(X_test, y_true, 'k--', alpha=0.7, label='실제 함수')
        
        # 예측
        ax.plot(X_test, y_pred, color=color, linewidth=2, label='GP 예측')
        
        # 신뢰구간
        ax.fill_between(X_test.ravel(), y_pred - 1.96*y_std, y_pred + 1.96*y_std,
                       alpha=0.3, color=color, label='95% 신뢰구간')
        
        # Prior 샘플 (학습 전)
        gp_prior = GaussianProcessRegressor(kernel=kernel)
        X_prior = np.linspace(0, 1, 50).reshape(-1, 1)
        y_samples = gp_prior.sample_y(X_prior, n_samples=3, random_state=42)
        for i, sample in enumerate(y_samples.T):
            ax.plot(X_prior, sample, '--', alpha=0.5, color='gray',
                   linewidth=1, label='Prior 샘플' if i == 0 else '')
        
        ax.set_title(f'{name}')
        ax.legend(fontsize=8)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.grid(True, alpha=0.3)
    
    # 커널 함수 시각화
    ax = axes[5]
    X_kernel = np.linspace(0, 2, 100)
    kernels_to_plot = [RBF(0.1), RBF(0.5), RBF(1.0), Matern(0.5, nu=1.5)]
    kernel_names = ['RBF(0.1)', 'RBF(0.5)', 'RBF(1.0)', 'Matérn(0.5, ν=1.5)']
    
    for kernel, name in zip(kernels_to_plot, kernel_names):
        # 0을 중심으로 한 커널 함수
        K_plot = kernel(np.array([[0]]), X_kernel.reshape(-1, 1))
        ax.plot(X_kernel, K_plot.ravel(), label=name, linewidth=2)
    
    ax.set_title('커널 함수 비교')
    ax.set_xlabel('Distance')
    ax.set_ylabel('Kernel Value')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

# 가우시안 과정 시연
print("2.1 가우시안 과정 시연")
demonstrate_gaussian_process()

# 3. 베이지안 최적화
print("\n\n3. 베이지안 최적화")
print("-" * 50)

if SKOPT_AVAILABLE:
    class BayesianOptimization:
        """베이지안 최적화 클래스"""
        
        def __init__(self):
            self.X_samples = []
            self.y_samples = []
            self.gp = None
        
        def objective_function(self, x):
            """최적화할 목적 함수 (예: 하이퍼파라미터 튜닝)"""
            # 가상의 ML 모델 성능 함수
            # 실제로는 모델 학습 후 검증 성능을 반환
            return -(x[0]**2 + x[1]**2) + 0.1*np.sin(10*x[0]) + 0.1*np.cos(10*x[1]) + np.random.normal(0, 0.01)
        
        def optimize_with_visualization(self, n_calls=20):
            """시각화를 포함한 베이지안 최적화"""
            # 검색 공간 정의
            dimensions = [Real(-2, 2, name='x1'), Real(-2, 2, name='x2')]
            
            # 최적화 실행
            result = gp_minimize(
                func=self.objective_function,
                dimensions=dimensions,
                n_calls=n_calls,
                random_state=42,
                acq_func='EI'  # Expected Improvement
            )
            
            return result
        
        def plot_optimization_progress(self, result):
            """최적화 과정 시각화"""
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            
            # 1. 수렴 곡선
            axes[0, 0].plot(result.func_vals, 'b.-', linewidth=2, markersize=8)
            axes[0, 0].axhline(y=result.fun, color='r', linestyle='--', 
                              label=f'최적값: {result.fun:.3f}')
            axes[0, 0].set_title('목적 함수값 변화')
            axes[0, 0].set_xlabel('Iteration')
            axes[0, 0].set_ylabel('Function Value')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
            
            # 2. 최적값까지의 거리
            best_so_far = []
            current_best = -np.inf
            for val in result.func_vals:
                if val > current_best:
                    current_best = val
                best_so_far.append(current_best)
            
            axes[0, 1].plot(best_so_far, 'g.-', linewidth=2, markersize=8)
            axes[0, 1].set_title('현재까지 최고값')
            axes[0, 1].set_xlabel('Iteration')
            axes[0, 1].set_ylabel('Best Value So Far')
            axes[0, 1].grid(True, alpha=0.3)
            
            # 3. 샘플링 포인트 분포
            X_samples = np.array(result.x_iters)
            axes[1, 0].scatter(X_samples[:, 0], X_samples[:, 1], 
                              c=result.func_vals, cmap='viridis', s=100, alpha=0.7)
            axes[1, 0].scatter(result.x[0], result.x[1], 
                              c='red', s=200, marker='*', 
                              edgecolors='black', linewidth=2, label='최적점')
            axes[1, 0].set_title('샘플링 포인트')
            axes[1, 0].set_xlabel('x1')
            axes[1, 0].set_ylabel('x2')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
            
            # 4. 획득 함수 (Acquisition Function) 시각화
            # 이는 간단화된 버전입니다
            x1_range = np.linspace(-2, 2, 20)
            x2_range = np.linspace(-2, 2, 20)
            X1, X2 = np.meshgrid(x1_range, x2_range)
            
            # 실제 함수값 계산 (노이즈 제거)
            Z = np.zeros_like(X1)
            for i in range(len(x1_range)):
                for j in range(len(x2_range)):
                    x = [X1[i, j], X2[i, j]]
                    Z[i, j] = -(x[0]**2 + x[1]**2) + 0.1*np.sin(10*x[0]) + 0.1*np.cos(10*x[1])
            
            contour = axes[1, 1].contourf(X1, X2, Z, levels=20, cmap='viridis', alpha=0.7)
            axes[1, 1].scatter(X_samples[:, 0], X_samples[:, 1], 
                              c='white', s=50, edgecolors='black', alpha=0.8)
            axes[1, 1].scatter(result.x[0], result.x[1], 
                              c='red', s=200, marker='*', 
                              edgecolors='black', linewidth=2)
            axes[1, 1].set_title('목적 함수 지형도')
            axes[1, 1].set_xlabel('x1')
            axes[1, 1].set_ylabel('x2')
            plt.colorbar(contour, ax=axes[1, 1])
            
            plt.tight_layout()
            plt.show()
            
            return result

    # 베이지안 최적화 시연
    print("3.1 베이지안 최적화 시연")
    
    bayes_opt = BayesianOptimization()
    optimization_result = bayes_opt.optimize_with_visualization(n_calls=30)
    
    print(f"최적 파라미터: x1={optimization_result.x[0]:.3f}, x2={optimization_result.x[1]:.3f}")
    print(f"최적 함수값: {optimization_result.fun:.3f}")
    print(f"함수 호출 횟수: {len(optimization_result.func_vals)}")
    
    bayes_opt.plot_optimization_progress(optimization_result)

# 4. 실제 하이퍼파라미터 최적화 예시
print("\n\n4. 실제 하이퍼파라미터 최적화")
print("-" * 50)

def hyperparameter_optimization_example():
    """실제 ML 모델의 하이퍼파라미터 최적화"""
    # 데이터 준비
    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 스케일링
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    if SKOPT_AVAILABLE:
        # 베이지안 최적화를 이용한 하이퍼파라미터 튜닝
        space = [
            Integer(10, 200, name='n_estimators'),
            Integer(1, 20, name='max_depth'),
            Real(0.01, 0.3, name='min_samples_split'),
            Real(0.01, 0.5, name='min_samples_leaf')
        ]
        
        @use_named_args(space)
        def objective(**params):
            model = RandomForestRegressor(
                n_estimators=params['n_estimators'],
                max_depth=params['max_depth'],
                min_samples_split=params['min_samples_split'],
                min_samples_leaf=params['min_samples_leaf'],
                random_state=42
            )
            
            # 교차 검증 점수
            from sklearn.model_selection import cross_val_score
            scores = cross_val_score(model, X_train_scaled, y_train, 
                                   cv=5, scoring='neg_mean_squared_error')
            
            return np.mean(scores)  # 최소화하므로 음수 값 반환
        
        print("베이지안 최적화 실행 중...")
        result = gp_minimize(objective, space, n_calls=50, random_state=42)
        
        print(f"최적 하이퍼파라미터:")
        print(f"n_estimators: {result.x[0]}")
        print(f"max_depth: {result.x[1]}")
        print(f"min_samples_split: {result.x[2]:.3f}")
        print(f"min_samples_leaf: {result.x[3]:.3f}")
        print(f"최고 CV 점수: {-result.fun:.3f}")
        
        # 최적 모델로 테스트
        best_model = RandomForestRegressor(
            n_estimators=result.x[0],
            max_depth=result.x[1],
            min_samples_split=result.x[2],
            min_samples_leaf=result.x[3],
            random_state=42
        )
        best_model.fit(X_train_scaled, y_train)
        test_score = best_model.score(X_test_scaled, y_test)
        print(f"테스트 R² 점수: {test_score:.3f}")
        
        # 최적화 과정 시각화
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 수렴 곡선
        axes[0, 0].plot(result.func_vals, 'b.-')
        axes[0, 0].set_title('하이퍼파라미터 최적화 수렴')
        axes[0, 0].set_xlabel('Iteration')
        axes[0, 0].set_ylabel('Negative CV Score')
        
        # 각 하이퍼파라미터의 중요도
        param_names = ['n_estimators', 'max_depth', 'min_samples_split', 'min_samples_leaf']
        param_values = np.array(result.x_iters)
        
        for i, name in enumerate(param_names):
            if i < 4:
                row, col = i // 2, i % 2
                if i == 0:
                    continue  # 이미 사용됨
                ax_idx = [0, 1, 1, 1][i]
                axes[ax_idx, 1 if i >= 2 else 0].scatter(param_values[:, i], result.func_vals, alpha=0.6)
                axes[ax_idx, 1 if i >= 2 else 0].set_xlabel(name)
                axes[ax_idx, 1 if i >= 2 else 0].set_ylabel('CV Score')
                axes[ax_idx, 1 if i >= 2 else 0].set_title(f'{name} vs Performance')
        
        plt.tight_layout()
        plt.show()
        
        return best_model, result
    
    else:
        print("scikit-optimize가 필요합니다. 기본 모델로 대체합니다.")
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train_scaled, y_train)
        test_score = model.score(X_test_scaled, y_test)
        print(f"기본 모델 테스트 R² 점수: {test_score:.3f}")
        return model, None

# 하이퍼파라미터 최적화 실행
best_model, opt_result = hyperparameter_optimization_example()

# 5. 능동 학습 (Active Learning)
print("\n\n5. 능동 학습 (Active Learning)")
print("-" * 50)

class ActiveLearning:
    """베이지안 기반 능동 학습 클래스"""
    
    def __init__(self, initial_samples=5):
        self.initial_samples = initial_samples
        self.labeled_indices = []
        self.unlabeled_indices = []
    
    def initialize(self, X, y):
        """초기 샘플 선택"""
        np.random.seed(42)
        n_samples = len(X)
        
        # 초기 라벨된 샘플 (랜덤)
        self.labeled_indices = np.random.choice(n_samples, self.initial_samples, replace=False)
        self.unlabeled_indices = list(set(range(n_samples)) - set(self.labeled_indices))
        
        return self.labeled_indices, self.unlabeled_indices
    
    def uncertainty_sampling(self, X, y, X_unlabeled, query_strategy='entropy'):
        """불확실성 기반 샘플링"""
        # 가우시안 과정으로 불확실성 추정
        gp = GaussianProcessRegressor(
            kernel=RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1),
            random_state=42
        )
        
        # 현재 라벨된 데이터로 학습
        X_labeled = X[self.labeled_indices]
        y_labeled = y[self.labeled_indices]
        gp.fit(X_labeled, y_labeled)
        
        # 라벨되지 않은 데이터에 대한 예측
        y_pred, y_std = gp.predict(X_unlabeled, return_std=True)
        
        if query_strategy == 'uncertainty':
            # 가장 불확실한 샘플 선택
            query_idx = np.argmax(y_std)
        elif query_strategy == 'variance':
            # 분산이 가장 큰 샘플 선택
            query_idx = np.argmax(y_std**2)
        else:
            # 기본값: 불확실성
            query_idx = np.argmax(y_std)
        
        return query_idx, y_std
    
    def simulate_active_learning(self, X, y, n_queries=20):
        """능동 학습 시뮬레이션"""
        # 초기화
        self.initialize(X, y)
        
        # 결과 저장
        results = {
            'n_labeled': [],
            'mse': [],
            'r2': [],
            'uncertainties': []
        }
        
        # 테스트 세트 (전체 데이터의 30%)
        n_test = int(0.3 * len(X))
        test_indices = np.random.choice(len(X), n_test, replace=False)
        X_test = X[test_indices]
        y_test = y[test_indices]
        
        for iteration in range(n_queries):
            # 현재 상태 평가
            X_labeled = X[self.labeled_indices]
            y_labeled = y[self.labeled_indices]
            X_unlabeled = X[self.unlabeled_indices]
            
            # 모델 학습 및 평가
            gp = GaussianProcessRegressor(
                kernel=RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1),
                random_state=42
            )
            gp.fit(X_labeled, y_labeled)
            
            # 테스트 성능
            y_pred = gp.predict(X_test)
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            # 불확실성 정보
            if len(self.unlabeled_indices) > 0:
                _, uncertainties = self.uncertainty_sampling(X, y, X_unlabeled)
                avg_uncertainty = np.mean(uncertainties)
            else:
                avg_uncertainty = 0
            
            # 결과 저장
            results['n_labeled'].append(len(self.labeled_indices))
            results['mse'].append(mse)
            results['r2'].append(r2)
            results['uncertainties'].append(avg_uncertainty)
            
            # 다음 쿼리할 샘플 선택
            if len(self.unlabeled_indices) > 0:
                query_idx, _ = self.uncertainty_sampling(X, y, X_unlabeled)
                
                # 선택된 샘플을 라벨된 집합에 추가
                actual_idx = self.unlabeled_indices[query_idx]
                self.labeled_indices.append(actual_idx)
                self.unlabeled_indices.remove(actual_idx)
        
        return results

def demonstrate_active_learning():
    """능동 학습 시연"""
    # 데이터 생성
    X, y = make_regression(n_samples=200, n_features=2, noise=0.1, random_state=42)
    
    # 능동 학습 vs 랜덤 샘플링 비교
    al = ActiveLearning(initial_samples=5)
    
    # 능동 학습 실행
    al_results = al.simulate_active_learning(X, y, n_queries=30)
    
    # 랜덤 샘플링 비교
    np.random.seed(42)
    random_results = {'n_labeled': [], 'mse': [], 'r2': []}
    
    # 테스트 세트
    n_test = int(0.3 * len(X))
    test_indices = np.random.choice(len(X), n_test, replace=False)
    X_test = X[test_indices]
    y_test = y[test_indices]
    
    for n_samples in al_results['n_labeled']:
        # 랜덤하게 n_samples개 선택
        random_indices = np.random.choice(len(X), n_samples, replace=False)
        X_train_random = X[random_indices]
        y_train_random = y[random_indices]
        
        # 모델 학습
        gp_random = GaussianProcessRegressor(
            kernel=RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1),
            random_state=42
        )
        gp_random.fit(X_train_random, y_train_random)
        
        # 평가
        y_pred_random = gp_random.predict(X_test)
        mse_random = mean_squared_error(y_test, y_pred_random)
        r2_random = r2_score(y_test, y_pred_random)
        
        random_results['n_labeled'].append(n_samples)
        random_results['mse'].append(mse_random)
        random_results['r2'].append(r2_random)
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # MSE 비교
    axes[0, 0].plot(al_results['n_labeled'], al_results['mse'], 
                   'b.-', linewidth=2, label='능동 학습')
    axes[0, 0].plot(random_results['n_labeled'], random_results['mse'], 
                   'r.-', linewidth=2, label='랜덤 샘플링')
    axes[0, 0].set_xlabel('라벨된 샘플 수')
    axes[0, 0].set_ylabel('MSE')
    axes[0, 0].set_title('평균 제곱 오차 비교')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # R² 비교
    axes[0, 1].plot(al_results['n_labeled'], al_results['r2'], 
                   'b.-', linewidth=2, label='능동 학습')
    axes[0, 1].plot(random_results['n_labeled'], random_results['r2'], 
                   'r.-', linewidth=2, label='랜덤 샘플링')
    axes[0, 1].set_xlabel('라벨된 샘플 수')
    axes[0, 1].set_ylabel('R²')
    axes[0, 1].set_title('R² 점수 비교')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 불확실성 변화
    axes[1, 0].plot(al_results['n_labeled'], al_results['uncertainties'], 
                   'g.-', linewidth=2)
    axes[1, 0].set_xlabel('라벨된 샘플 수')
    axes[1, 0].set_ylabel('평균 불확실성')
    axes[1, 0].set_title('능동 학습 불확실성 감소')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 데이터 분포 (첫 10개 vs 마지막 10개)
    initial_indices = al.labeled_indices[:10]
    final_indices = al.labeled_indices[-10:]
    
    axes[1, 1].scatter(X[:, 0], X[:, 1], alpha=0.3, color='gray', label='전체 데이터')
    axes[1, 1].scatter(X[initial_indices, 0], X[initial_indices, 1], 
                      color='blue', s=100, label='초기 샘플')
    axes[1, 1].scatter(X[final_indices, 0], X[final_indices, 1], 
                      color='red', s=100, marker='^', label='나중 샘플')
    axes[1, 1].set_xlabel('Feature 1')
    axes[1, 1].set_ylabel('Feature 2')
    axes[1, 1].set_title('선택된 샘플 분포')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.show()
    
    print(f"능동 학습 최종 MSE: {al_results['mse'][-1]:.4f}")
    print(f"랜덤 샘플링 최종 MSE: {random_results['mse'][-1]:.4f}")
    print(f"개선율: {((random_results['mse'][-1] - al_results['mse'][-1]) / random_results['mse'][-1] * 100):.1f}%")

# 능동 학습 시연
print("5.1 능동 학습 vs 랜덤 샘플링 비교")
demonstrate_active_learning()

print("\n" + "="*60)
print("Week 6: 베이지안 머신러닝 완료!")
print("="*60)

print("\n주요 학습 내용:")
print("1. 베이지안 선형 회귀와 불확실성 정량화")
print("2. 가우시안 과정의 이론과 실제 구현")
print("3. 베이지안 최적화를 이용한 하이퍼파라미터 튜닝")
print("4. 베이지안 추론 기반 능동 학습")

print("\n실무 활용 팁:")
print("• 예측 불확실성이 중요한 의사결정 문제에 베이지안 접근법 활용")
print("• 소량 데이터에서 가우시안 과정으로 효과적인 모델링")
print("• 계산 비용이 큰 하이퍼파라미터 최적화에 베이지안 최적화 사용")
print("• 라벨링 비용이 높은 문제에서 능동 학습으로 효율성 극대화")