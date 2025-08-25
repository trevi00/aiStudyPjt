"""
Day 74: 베이즈 비모수 방법 (Bayesian Nonparametric Methods)

이 파일은 베이즈 비모수 방법의 핵심 개념들을 Python으로 구현합니다.
주요 내용:
1. 디리클레 과정과 중국 음식점 과정
2. 가우시안 과정 회귀와 분류
3. 인도 뷔페 과정
4. 무한 혼합 모델
5. 베이즈 최적화
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.special import gammaln, digamma, logsumexp
from scipy.optimize import minimize
from scipy.spatial.distance import pdist, squareform
from sklearn.datasets import make_blobs, make_classification
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

class DirichletProcess:
    """디리클레 과정과 중국 음식점 과정 구현"""
    
    def __init__(self, alpha=1.0, base_measure=None):
        self.alpha = alpha
        self.base_measure = base_measure or (lambda: np.random.normal(0, 1))
        
    def chinese_restaurant_process(self, n_customers):
        """중국 음식점 과정 시뮬레이션"""
        tables = []  # 각 테이블의 고객 수
        assignments = []  # 각 고객의 테이블 할당
        
        for customer in range(n_customers):
            # 기존 테이블 선택 확률
            table_probs = np.array(tables + [self.alpha]) / (customer + self.alpha)
            
            # 테이블 선택
            chosen_table = np.random.choice(len(table_probs), p=table_probs)
            
            if chosen_table < len(tables):
                # 기존 테이블
                tables[chosen_table] += 1
                assignments.append(chosen_table)
            else:
                # 새 테이블
                tables.append(1)
                assignments.append(len(tables) - 1)
        
        return assignments, tables
    
    def stick_breaking(self, truncation=100):
        """스틱 브레이킹 구성"""
        # 베타 변수들 생성
        betas = np.random.beta(1, self.alpha, truncation)
        
        # 스틱 브레이킹
        weights = np.zeros(truncation)
        weights[0] = betas[0]
        
        remaining = 1 - betas[0]
        for k in range(1, truncation):
            weights[k] = betas[k] * remaining
            remaining *= (1 - betas[k])
        
        # 원자 위치들 생성
        atoms = np.array([self.base_measure() for _ in range(truncation)])
        
        return weights, atoms
    
    def dp_mixture_model(self, data, n_iterations=1000, truncation=20):
        """디리클레 과정 혼합 모델"""
        n = len(data)
        
        # 초기화
        z = np.random.randint(0, truncation, n)  # 클러스터 할당
        stick_weights = np.random.dirichlet(np.ones(truncation))
        
        # 클러스터 매개변수 (가우시안 가정)
        means = np.random.normal(0, 1, truncation)
        precisions = np.random.gamma(1, 1, truncation)
        
        # 결과 저장
        assignments_trace = []
        n_clusters_trace = []
        
        for iteration in range(n_iterations):
            # 1. 클러스터 할당 업데이트
            for i in range(n):
                log_probs = np.zeros(truncation)
                for k in range(truncation):
                    log_probs[k] = (np.log(stick_weights[k] + 1e-10) +
                                   self._gaussian_log_likelihood(data[i], means[k], precisions[k]))
                
                # 정규화 및 샘플링
                log_probs -= logsumexp(log_probs)
                probs = np.exp(log_probs)
                z[i] = np.random.multinomial(1, probs).argmax()
            
            # 2. 스틱 가중치 업데이트
            counts = np.bincount(z, minlength=truncation)
            for k in range(truncation):
                n_k = counts[k]
                n_greater = np.sum(counts[k+1:])
                stick_weights[k] = np.random.beta(1 + n_k, self.alpha + n_greater)
            
            # 3. 클러스터 매개변수 업데이트
            for k in range(truncation):
                cluster_data = data[z == k]
                if len(cluster_data) > 0:
                    # 가우시안-감마 켤레 업데이트
                    n_k = len(cluster_data)
                    sample_mean = np.mean(cluster_data)
                    sample_var = np.var(cluster_data) if n_k > 1 else 1
                    
                    # 사후 하이퍼매개변수
                    tau_n = 1 + n_k
                    mu_n = sample_mean
                    alpha_n = 1 + n_k / 2
                    beta_n = 1 + 0.5 * n_k * sample_var
                    
                    # 샘플링
                    precisions[k] = np.random.gamma(alpha_n, 1/beta_n)
                    means[k] = np.random.normal(mu_n, 1/np.sqrt(tau_n * precisions[k]))
                else:
                    # 빈 클러스터 - 사전분포에서 샘플링
                    precisions[k] = np.random.gamma(1, 1)
                    means[k] = np.random.normal(0, 1)
            
            # 결과 저장
            assignments_trace.append(z.copy())
            n_clusters_trace.append(len(np.unique(z)))
        
        return {
            'assignments': assignments_trace,
            'n_clusters': n_clusters_trace,
            'final_assignment': z,
            'means': means,
            'precisions': precisions,
            'weights': stick_weights
        }
    
    def _gaussian_log_likelihood(self, x, mu, precision):
        """가우시안 로그 우도"""
        return 0.5 * (np.log(precision) - np.log(2 * np.pi) - precision * (x - mu)**2)

class GaussianProcess:
    """가우시안 과정 회귀와 분류"""
    
    def __init__(self, kernel='rbf', noise_var=1e-6):
        self.kernel = kernel
        self.noise_var = noise_var
        self.X_train = None
        self.y_train = None
        self.K_inv = None
        
    def kernel_function(self, X1, X2, **params):
        """커널 함수들"""
        length_scale = params.get('length_scale', 1.0)
        variance = params.get('variance', 1.0)
        
        if self.kernel == 'rbf':
            # 제곱지수 커널
            if X1.ndim == 1:
                X1 = X1.reshape(-1, 1)
            if X2.ndim == 1:
                X2 = X2.reshape(-1, 1)
            
            sq_dist = np.sum((X1[:, None, :] - X2[None, :, :])**2, axis=2)
            return variance * np.exp(-sq_dist / (2 * length_scale**2))
            
        elif self.kernel == 'matern32':
            # Matérn 3/2 커널
            if X1.ndim == 1:
                X1 = X1.reshape(-1, 1)
            if X2.ndim == 1:
                X2 = X2.reshape(-1, 1)
            
            dist = np.sqrt(np.sum((X1[:, None, :] - X2[None, :, :])**2, axis=2))
            sqrt3_dist = np.sqrt(3) * dist / length_scale
            return variance * (1 + sqrt3_dist) * np.exp(-sqrt3_dist)
            
        elif self.kernel == 'periodic':
            # 주기 커널
            if X1.ndim == 1:
                X1 = X1.reshape(-1, 1)
            if X2.ndim == 1:
                X2 = X2.reshape(-1, 1)
            
            period = params.get('period', 1.0)
            dist = np.abs(X1[:, None, :] - X2[None, :, :])
            sin_dist = np.sin(np.pi * dist / period)
            return variance * np.exp(-2 * sin_dist**2 / length_scale**2)
        
        else:
            raise ValueError(f"Unknown kernel: {self.kernel}")
    
    def fit(self, X, y, length_scale=1.0, variance=1.0, noise_var=None):
        """가우시안 과정 회귀 훈련"""
        self.X_train = X.copy()
        self.y_train = y.copy()
        
        if noise_var is not None:
            self.noise_var = noise_var
        
        # 커널 행렬 계산
        K = self.kernel_function(X, X, length_scale=length_scale, variance=variance)
        K += self.noise_var * np.eye(len(X))
        
        # 역행렬 계산 (Cholesky 분해 사용)
        try:
            L = np.linalg.cholesky(K)
            self.K_inv = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(len(X))))
        except np.linalg.LinAlgError:
            # 수치적 안정성을 위한 정규화
            K += 1e-6 * np.eye(len(X))
            self.K_inv = np.linalg.inv(K)
        
        # 하이퍼매개변수 저장
        self.length_scale = length_scale
        self.variance = variance
    
    def predict(self, X_test, return_std=True):
        """예측"""
        # 커널 벡터와 행렬 계산
        K_star = self.kernel_function(self.X_train, X_test, 
                                     length_scale=self.length_scale, 
                                     variance=self.variance)
        K_star_star = self.kernel_function(X_test, X_test,
                                          length_scale=self.length_scale,
                                          variance=self.variance)
        
        # 예측 평균
        mean = K_star.T @ self.K_inv @ self.y_train
        
        if return_std:
            # 예측 분산
            var = np.diag(K_star_star) - np.sum((K_star.T @ self.K_inv) * K_star.T, axis=1)
            var = np.maximum(var, 0)  # 수치적 안정성
            std = np.sqrt(var)
            return mean, std
        else:
            return mean
    
    def log_marginal_likelihood(self, X, y, length_scale, variance, noise_var):
        """주변우도 (하이퍼매개변수 최적화용)"""
        K = self.kernel_function(X, X, length_scale=length_scale, variance=variance)
        K += noise_var * np.eye(len(X))
        
        try:
            L = np.linalg.cholesky(K)
            alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
            
            log_likelihood = (-0.5 * y.T @ alpha 
                            - np.sum(np.log(np.diag(L))) 
                            - 0.5 * len(y) * np.log(2 * np.pi))
            return log_likelihood
        except:
            return -np.inf
    
    def optimize_hyperparameters(self, X, y, n_restarts=5):
        """하이퍼매개변수 최적화"""
        best_params = None
        best_likelihood = -np.inf
        
        for _ in range(n_restarts):
            # 초기값 랜덤 설정
            initial_params = np.array([
                np.random.uniform(0.1, 2.0),  # length_scale
                np.random.uniform(0.1, 2.0),  # variance
                np.random.uniform(1e-6, 1e-3)  # noise_var
            ])
            
            def objective(params):
                length_scale, variance, noise_var = np.exp(params)
                return -self.log_marginal_likelihood(X, y, length_scale, variance, noise_var)
            
            # 최적화 (로그 스케일)
            result = minimize(objective, np.log(initial_params), method='L-BFGS-B')
            
            if -result.fun > best_likelihood:
                best_likelihood = -result.fun
                best_params = np.exp(result.x)
        
        # 최적 하이퍼매개변수로 재학습
        self.fit(X, y, length_scale=best_params[0], 
                variance=best_params[1], noise_var=best_params[2])
        
        return best_params

class IndianBuffetProcess:
    """인도 뷔페 과정 구현"""
    
    def __init__(self, alpha=1.0):
        self.alpha = alpha
    
    def generate_features(self, n_objects):
        """IBP로 이진 특성 행렬 생성"""
        Z = []
        
        # 첫 번째 객체
        k = np.random.poisson(self.alpha)
        Z.append([1] * k)
        
        # 나머지 객체들
        for i in range(1, n_objects):
            # 기존 특성들
            features = []
            for j in range(len(Z[0])):
                # j번째 특성을 가진 객체 수
                m_j = sum(z[j] for z in Z)
                prob = m_j / (i + 1)
                features.append(np.random.binomial(1, prob))
            
            # 새로운 특성들
            k_new = np.random.poisson(self.alpha / (i + 1))
            features.extend([1] * k_new)
            
            # 모든 이전 객체들에 새 특성 0으로 추가
            for z in Z:
                z.extend([0] * k_new)
            
            Z.append(features)
        
        # numpy 배열로 변환
        max_features = max(len(z) for z in Z)
        Z_matrix = np.zeros((n_objects, max_features))
        
        for i, z in enumerate(Z):
            Z_matrix[i, :len(z)] = z
        
        return Z_matrix
    
    def linear_gaussian_ibp(self, X, n_iterations=1000, K_init=5):
        """IBP 기반 선형-가우시안 모델"""
        N, D = X.shape
        
        # 초기화
        Z = np.random.binomial(1, 0.5, (N, K_init))
        A = np.random.normal(0, 1, (K_init, D))
        sigma_x = 1.0
        sigma_a = 1.0
        
        # 결과 저장
        Z_trace = []
        K_trace = []
        
        for iteration in range(n_iterations):
            K = Z.shape[1]
            
            # 1. A 업데이트 (각 특성별로)
            for k in range(K):
                if np.sum(Z[:, k]) > 0:
                    # 사후분포 매개변수
                    Sigma_inv = (1/sigma_a**2) * np.eye(D) + (1/sigma_x**2) * Z[:, k].T @ Z[:, k]
                    Sigma = np.linalg.inv(Sigma_inv)
                    mu = (1/sigma_x**2) * Sigma @ Z[:, k].T @ (X - Z @ A + np.outer(Z[:, k], A[k]))
                    
                    A[k] = np.random.multivariate_normal(mu, Sigma)
                else:
                    # 빈 특성 - 사전분포에서 샘플링
                    A[k] = np.random.normal(0, sigma_a, D)
            
            # 2. Z 업데이트 (각 객체별로)
            for i in range(N):
                for k in range(K):
                    # k번째 특성 제거한 상태에서 우도 계산
                    X_i_minus_k = X[i] - Z[i] @ A + Z[i, k] * A[k]
                    
                    # P(z_ik = 1)
                    m_i_k = np.sum(Z[:, k]) - Z[i, k]  # i 제외한 k 특성 사용자 수
                    prob_1 = m_i_k / N
                    
                    likelihood_1 = np.exp(-0.5 / sigma_x**2 * np.sum((X_i_minus_k - A[k])**2))
                    likelihood_0 = np.exp(-0.5 / sigma_x**2 * np.sum(X_i_minus_k**2))
                    
                    posterior_1 = prob_1 * likelihood_1
                    posterior_0 = (1 - prob_1) * likelihood_0
                    
                    # 정규화
                    normalizer = posterior_1 + posterior_0
                    if normalizer > 0:
                        prob_z_ik_1 = posterior_1 / normalizer
                        Z[i, k] = np.random.binomial(1, prob_z_ik_1)
            
            # 빈 특성 제거
            used_features = np.sum(Z, axis=0) > 0
            Z = Z[:, used_features]
            A = A[used_features]
            
            # 새로운 특성 추가 고려
            # Poisson(alpha/N) 개의 새 특성
            k_new = np.random.poisson(self.alpha / N)
            if k_new > 0:
                Z_new = np.random.binomial(1, 0.5, (N, k_new))
                A_new = np.random.normal(0, sigma_a, (k_new, D))
                
                Z = np.hstack([Z, Z_new])
                A = np.vstack([A, A_new])
            
            # 결과 저장
            Z_trace.append(Z.copy())
            K_trace.append(Z.shape[1])
        
        return {
            'Z': Z_trace,
            'K': K_trace,
            'final_Z': Z,
            'final_A': A
        }

class BayesianOptimization:
    """베이즈 최적화 구현"""
    
    def __init__(self, objective_func, bounds, acquisition='ei'):
        self.objective_func = objective_func
        self.bounds = bounds
        self.acquisition = acquisition
        self.gp = GaussianProcess(kernel='rbf')
        
        self.X_observed = []
        self.y_observed = []
        self.best_value = -np.inf
        self.best_point = None
    
    def expected_improvement(self, X, xi=0.01):
        """예상 개선 (Expected Improvement)"""
        if len(self.X_observed) == 0:
            return np.ones(len(X))
        
        mu, sigma = self.gp.predict(X.reshape(-1, 1))
        sigma = np.maximum(sigma, 1e-9)
        
        # 현재 최고값
        f_max = np.max(self.y_observed)
        
        # Z 계산
        Z = (mu - f_max - xi) / sigma
        
        # EI 계산
        ei = (mu - f_max - xi) * stats.norm.cdf(Z) + sigma * stats.norm.pdf(Z)
        ei[sigma == 0] = 0
        
        return ei
    
    def upper_confidence_bound(self, X, kappa=2.576):
        """신뢰구간 상한 (Upper Confidence Bound)"""
        if len(self.X_observed) == 0:
            return np.ones(len(X))
        
        mu, sigma = self.gp.predict(X.reshape(-1, 1))
        return mu + kappa * sigma
    
    def probability_of_improvement(self, X, xi=0.01):
        """개선 확률 (Probability of Improvement)"""
        if len(self.X_observed) == 0:
            return np.ones(len(X))
        
        mu, sigma = self.gp.predict(X.reshape(-1, 1))
        sigma = np.maximum(sigma, 1e-9)
        
        f_max = np.max(self.y_observed)
        Z = (mu - f_max - xi) / sigma
        
        return stats.norm.cdf(Z)
    
    def acquisition_function(self, X):
        """획득 함수"""
        if self.acquisition == 'ei':
            return self.expected_improvement(X)
        elif self.acquisition == 'ucb':
            return self.upper_confidence_bound(X)
        elif self.acquisition == 'pi':
            return self.probability_of_improvement(X)
        else:
            raise ValueError(f"Unknown acquisition function: {self.acquisition}")
    
    def optimize(self, n_iterations=20, n_initial=5):
        """베이즈 최적화 실행"""
        # 초기 관측점들
        initial_X = np.random.uniform(self.bounds[0], self.bounds[1], n_initial)
        
        for x in initial_X:
            y = self.objective_func(x)
            self.X_observed.append(x)
            self.y_observed.append(y)
            
            if y > self.best_value:
                self.best_value = y
                self.best_point = x
        
        # GP 초기 학습
        X_array = np.array(self.X_observed)
        y_array = np.array(self.y_observed)
        self.gp.fit(X_array.reshape(-1, 1), y_array)
        
        # 반복 최적화
        optimization_trace = []
        
        for iteration in range(n_iterations):
            # 획득 함수 최적화
            X_candidates = np.linspace(self.bounds[0], self.bounds[1], 1000)
            acquisition_values = self.acquisition_function(X_candidates)
            
            # 최고 획득 값을 가진 점 선택
            best_idx = np.argmax(acquisition_values)
            x_next = X_candidates[best_idx]
            
            # 새 점 평가
            y_next = self.objective_func(x_next)
            
            # 관측 데이터 업데이트
            self.X_observed.append(x_next)
            self.y_observed.append(y_next)
            
            if y_next > self.best_value:
                self.best_value = y_next
                self.best_point = x_next
            
            # GP 재학습
            X_array = np.array(self.X_observed)
            y_array = np.array(self.y_observed)
            self.gp.fit(X_array.reshape(-1, 1), y_array)
            
            # 진행상황 저장
            optimization_trace.append({
                'iteration': iteration,
                'x_next': x_next,
                'y_next': y_next,
                'best_value': self.best_value,
                'best_point': self.best_point
            })
        
        return optimization_trace

# 데모 및 시각화 함수들
def demonstrate_chinese_restaurant_process():
    """중국 음식점 과정 데모"""
    print("=== 중국 음식점 과정 데모 ===")
    
    dp = DirichletProcess(alpha=2.0)
    
    # 다양한 고객 수로 실험
    customer_counts = [10, 50, 100, 200]
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()
    
    for i, n_customers in enumerate(customer_counts):
        assignments, tables = dp.chinese_restaurant_process(n_customers)
        n_tables = len(tables)
        
        # 테이블 크기 분포
        table_sizes = sorted(tables, reverse=True)
        
        axes[i].bar(range(n_tables), table_sizes, alpha=0.7)
        axes[i].set_title(f'고객 수: {n_customers}, 테이블 수: {n_tables}')
        axes[i].set_xlabel('테이블 (크기 순)')
        axes[i].set_ylabel('테이블 크기')
        axes[i].grid(True, alpha=0.3)
        
        print(f"고객 {n_customers}명 → 테이블 {n_tables}개")
        print(f"테이블 크기: {table_sizes[:5]}...")  # 상위 5개만 출력
    
    plt.tight_layout()
    plt.show()
    
    # α 값에 따른 테이블 수 변화
    alphas = [0.1, 0.5, 1.0, 2.0, 5.0]
    n_trials = 100
    n_customers = 100
    
    plt.figure(figsize=(12, 6))
    
    for alpha in alphas:
        dp = DirichletProcess(alpha=alpha)
        table_counts = []
        
        for _ in range(n_trials):
            assignments, tables = dp.chinese_restaurant_process(n_customers)
            table_counts.append(len(tables))
        
        plt.hist(table_counts, bins=20, alpha=0.6, label=f'α = {alpha}', density=True)
    
    plt.xlabel('테이블 수')
    plt.ylabel('밀도')
    plt.title('농도 매개변수 α에 따른 테이블 수 분포')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

def demonstrate_dp_mixture_model():
    """디리클레 과정 혼합 모델 데모"""
    print("\n=== 디리클레 과정 혼합 모델 데모 ===")
    
    # 합성 데이터 생성 (3개 성분 혼합)
    np.random.seed(42)
    n_each = 50
    data1 = np.random.normal(-3, 0.5, n_each)
    data2 = np.random.normal(0, 0.8, n_each)
    data3 = np.random.normal(3, 0.6, n_each)
    data = np.concatenate([data1, data2, data3])
    np.random.shuffle(data)
    
    # DP 혼합 모델 적합
    dp = DirichletProcess(alpha=1.0)
    results = dp.dp_mixture_model(data, n_iterations=2000, truncation=10)
    
    # 결과 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. 데이터 히스토그램
    axes[0,0].hist(data, bins=30, alpha=0.7, density=True, color='lightblue')
    axes[0,0].set_title('원본 데이터')
    axes[0,0].set_xlabel('값')
    axes[0,0].set_ylabel('밀도')
    axes[0,0].grid(True, alpha=0.3)
    
    # 2. 클러스터 수 변화
    axes[0,1].plot(results['n_clusters'])
    axes[0,1].set_title('클러스터 수 변화')
    axes[0,1].set_xlabel('반복')
    axes[0,1].set_ylabel('클러스터 수')
    axes[0,1].grid(True, alpha=0.3)
    
    # 3. 최종 클러스터링 결과
    final_assignment = results['final_assignment']
    unique_clusters = np.unique(final_assignment)
    colors = plt.cm.Set3(np.linspace(0, 1, len(unique_clusters)))
    
    for i, cluster in enumerate(unique_clusters):
        cluster_data = data[final_assignment == cluster]
        if len(cluster_data) > 0:
            axes[0,2].hist(cluster_data, bins=20, alpha=0.6, 
                          color=colors[i], label=f'클러스터 {cluster}')
    
    axes[0,2].set_title('최종 클러스터링')
    axes[0,2].set_xlabel('값')
    axes[0,2].set_ylabel('빈도')
    axes[0,2].legend()
    axes[0,2].grid(True, alpha=0.3)
    
    # 4. 추정된 밀도
    x_grid = np.linspace(data.min() - 1, data.max() + 1, 200)
    estimated_density = np.zeros_like(x_grid)
    
    active_clusters = np.where(results['weights'] > 0.01)[0]
    for k in active_clusters:
        weight = results['weights'][k]
        mean = results['means'][k]
        precision = results['precisions'][k]
        std = 1 / np.sqrt(precision)
        
        cluster_density = weight * stats.norm.pdf(x_grid, mean, std)
        estimated_density += cluster_density
        
        axes[1,0].plot(x_grid, cluster_density, '--', alpha=0.7, 
                      label=f'성분 {k}: μ={mean:.2f}')
    
    axes[1,0].plot(x_grid, estimated_density, 'k-', linewidth=2, label='전체 추정 밀도')
    axes[1,0].hist(data, bins=30, alpha=0.3, density=True, color='lightgray')
    axes[1,0].set_title('추정된 혼합 밀도')
    axes[1,0].set_xlabel('값')
    axes[1,0].set_ylabel('밀도')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)
    
    # 5. 클러스터 할당 변화 (첫 30개 데이터 포인트)
    assignment_matrix = np.array(results['assignments'][-500:])  # 마지막 500개 샘플
    for i in range(min(30, len(data))):
        axes[1,1].plot(assignment_matrix[:, i], alpha=0.7)
    
    axes[1,1].set_title('클러스터 할당 변화 (처음 30개 점)')
    axes[1,1].set_xlabel('반복')
    axes[1,1].set_ylabel('클러스터 번호')
    axes[1,1].grid(True, alpha=0.3)
    
    # 6. 스틱 가중치
    active_weights = results['weights'][active_clusters]
    axes[1,2].bar(range(len(active_weights)), active_weights, alpha=0.7)
    axes[1,2].set_title('활성 클러스터 가중치')
    axes[1,2].set_xlabel('클러스터')
    axes[1,2].set_ylabel('가중치')
    axes[1,2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print(f"최종 클러스터 수: {len(unique_clusters)}")
    print(f"활성 클러스터 (가중치 > 0.01): {len(active_clusters)}")
    
    # 클러스터 요약
    for i, k in enumerate(active_clusters):
        cluster_size = np.sum(final_assignment == k)
        print(f"클러스터 {k}: 크기={cluster_size}, "
              f"평균={results['means'][k]:.2f}, "
              f"표준편차={1/np.sqrt(results['precisions'][k]):.2f}, "
              f"가중치={results['weights'][k]:.3f}")

def demonstrate_gaussian_process():
    """가우시안 과정 데모"""
    print("\n=== 가우시안 과정 회귀 데모 ===")
    
    # 1차원 회귀 문제
    def true_function(x):
        return np.sin(x) + 0.5 * np.sin(3*x) + 0.1 * x
    
    # 훈련 데이터
    np.random.seed(42)
    X_train = np.random.uniform(-3, 3, 15)
    y_train = true_function(X_train) + 0.1 * np.random.normal(0, 1, len(X_train))
    
    # 테스트 데이터
    X_test = np.linspace(-4, 4, 100)
    y_true = true_function(X_test)
    
    # 다양한 커널로 GP 학습
    kernels = ['rbf', 'matern32', 'periodic']
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    for i, kernel in enumerate(kernels):
        gp = GaussianProcess(kernel=kernel)
        
        # 하이퍼매개변수 최적화
        if kernel == 'periodic':
            # 주기 커널의 경우 수동 설정
            gp.fit(X_train, y_train, length_scale=1.0, variance=1.0, noise_var=0.01)
        else:
            best_params = gp.optimize_hyperparameters(X_train, y_train)
            print(f"{kernel} 커널 최적 하이퍼매개변수: {best_params}")
        
        # 예측
        y_pred, y_std = gp.predict(X_test)
        
        # 시각화
        axes[0, i].fill_between(X_test, y_pred - 2*y_std, y_pred + 2*y_std, 
                               alpha=0.3, color='blue', label='95% 신뢰구간')
        axes[0, i].plot(X_test, y_pred, 'b-', label='GP 예측')
        axes[0, i].plot(X_test, y_true, 'r--', label='참 함수')
        axes[0, i].scatter(X_train, y_train, color='red', s=50, zorder=5, label='훈련 데이터')
        
        axes[0, i].set_title(f'{kernel.upper()} 커널')
        axes[0, i].set_xlabel('x')
        axes[0, i].set_ylabel('y')
        axes[0, i].legend()
        axes[0, i].grid(True, alpha=0.3)
        
        # MSE 계산
        mse = np.mean((y_pred - y_true)**2)
        print(f"{kernel} 커널 MSE: {mse:.4f}")
    
    # 사전 샘플 시각화 (RBF 커널)
    gp_prior = GaussianProcess(kernel='rbf')
    X_prior = np.linspace(-3, 3, 100)
    K_prior = gp_prior.kernel_function(X_prior, X_prior, length_scale=1.0, variance=1.0)
    
    # 사전분포에서 함수 샘플들
    n_samples = 5
    prior_samples = np.random.multivariate_normal(np.zeros(len(X_prior)), K_prior, n_samples)
    
    for j in range(n_samples):
        axes[1, 0].plot(X_prior, prior_samples[j], alpha=0.7)
    
    axes[1, 0].set_title('GP 사전분포 샘플들')
    axes[1, 0].set_xlabel('x')
    axes[1, 0].set_ylabel('f(x)')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 사후 샘플 시각화
    gp_post = GaussianProcess(kernel='rbf')
    gp_post.fit(X_train, y_train, length_scale=1.0, variance=1.0, noise_var=0.01)
    
    # 사후분포 파라미터
    K_train = gp_post.kernel_function(X_train, X_train, length_scale=1.0, variance=1.0)
    K_train += 0.01 * np.eye(len(X_train))
    K_test_train = gp_post.kernel_function(X_test, X_train, length_scale=1.0, variance=1.0)
    K_test = gp_post.kernel_function(X_test, X_test, length_scale=1.0, variance=1.0)
    
    mu_post = K_test_train @ np.linalg.solve(K_train, y_train)
    Sigma_post = K_test - K_test_train @ np.linalg.solve(K_train, K_test_train.T)
    
    # 사후분포에서 함수 샘플들
    post_samples = np.random.multivariate_normal(mu_post, Sigma_post, n_samples)
    
    for j in range(n_samples):
        axes[1, 1].plot(X_test, post_samples[j], alpha=0.7)
    
    axes[1, 1].scatter(X_train, y_train, color='red', s=50, zorder=5)
    axes[1, 1].set_title('GP 사후분포 샘플들')
    axes[1, 1].set_xlabel('x')
    axes[1, 1].set_ylabel('f(x)')
    axes[1, 1].grid(True, alpha=0.3)
    
    # 불확실성 분석
    uncertainty = y_std
    axes[1, 2].plot(X_test, uncertainty, 'g-', linewidth=2)
    axes[1, 2].scatter(X_train, np.zeros_like(X_train), color='red', s=50, 
                      marker='v', label='훈련 위치')
    axes[1, 2].set_title('예측 불확실성')
    axes[1, 2].set_xlabel('x')
    axes[1, 2].set_ylabel('표준편차')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def demonstrate_indian_buffet_process():
    """인도 뷔페 과정 데모"""
    print("\n=== 인도 뷔페 과정 데모 ===")
    
    ibp = IndianBuffetProcess(alpha=2.0)
    
    # IBP 특성 행렬 생성
    n_objects = 50
    Z = ibp.generate_features(n_objects)
    
    print(f"생성된 특성 행렬 크기: {Z.shape}")
    print(f"총 특성 수: {Z.shape[1]}")
    print(f"활성 특성 수: {np.sum(np.sum(Z, axis=0) > 0)}")
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 특성 행렬 히트맵
    im = axes[0,0].imshow(Z, cmap='Blues', aspect='auto')
    axes[0,0].set_title('IBP 특성 행렬 (Z)')
    axes[0,0].set_xlabel('특성')
    axes[0,0].set_ylabel('객체')
    plt.colorbar(im, ax=axes[0,0])
    
    # 2. 특성별 사용 빈도
    feature_counts = np.sum(Z, axis=0)
    active_features = feature_counts[feature_counts > 0]
    
    axes[0,1].bar(range(len(active_features)), sorted(active_features, reverse=True), alpha=0.7)
    axes[0,1].set_title('특성별 사용 빈도')
    axes[0,1].set_xlabel('특성 (빈도 순)')
    axes[0,1].set_ylabel('사용 빈도')
    axes[0,1].grid(True, alpha=0.3)
    
    # 3. 객체별 특성 수
    object_feature_counts = np.sum(Z, axis=1)
    axes[1,0].hist(object_feature_counts, bins=15, alpha=0.7)
    axes[1,0].set_title('객체별 특성 수 분포')
    axes[1,0].set_xlabel('특성 수')
    axes[1,0].set_ylabel('빈도')
    axes[1,0].grid(True, alpha=0.3)
    
    # 4. α 값에 따른 특성 수 변화
    alphas = [0.5, 1.0, 2.0, 5.0]
    n_trials = 50
    n_objects = 30
    
    for alpha in alphas:
        ibp_alpha = IndianBuffetProcess(alpha=alpha)
        feature_counts_alpha = []
        
        for _ in range(n_trials):
            Z_alpha = ibp_alpha.generate_features(n_objects)
            feature_counts_alpha.append(Z_alpha.shape[1])
        
        axes[1,1].hist(feature_counts_alpha, bins=10, alpha=0.6, 
                      label=f'α = {alpha}', density=True)
    
    axes[1,1].set_xlabel('특성 수')
    axes[1,1].set_ylabel('밀도')
    axes[1,1].set_title('α에 따른 특성 수 분포')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 선형-가우시안 IBP 모델 데모
    print("\n선형-가우시안 IBP 모델 테스트...")
    
    # 합성 데이터 생성
    np.random.seed(42)
    N, D = 20, 10
    K_true = 3
    Z_true = np.random.binomial(1, 0.7, (N, K_true))
    A_true = np.random.normal(0, 1, (K_true, D))
    X = Z_true @ A_true + 0.1 * np.random.normal(0, 1, (N, D))
    
    # IBP 모델 적합
    results = ibp.linear_gaussian_ibp(X, n_iterations=500, K_init=5)
    
    # 결과 분석
    final_Z = results['final_Z']
    K_trace = results['K']
    
    print(f"참 특성 수: {K_true}")
    print(f"추정 특성 수: {final_Z.shape[1]}")
    print(f"평균 특성 수: {np.mean(K_trace[-100:]):.1f}")
    
    # 특성 수 변화 그래프
    plt.figure(figsize=(10, 6))
    plt.plot(K_trace)
    plt.axhline(y=K_true, color='red', linestyle='--', label=f'참 특성 수 ({K_true})')
    plt.title('IBP 모델: 추정 특성 수 변화')
    plt.xlabel('반복')
    plt.ylabel('특성 수')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

def demonstrate_bayesian_optimization():
    """베이즈 최적화 데모"""
    print("\n=== 베이즈 최적화 데모 ===")
    
    # 최적화할 목적함수 정의
    def objective_function(x):
        return -(x - 2)**2 + 3 * np.sin(x) + 0.5 * np.cos(5*x)
    
    bounds = [-5, 5]
    
    # 다양한 획득함수로 최적화
    acquisition_funcs = ['ei', 'ucb', 'pi']
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    for i, acq_func in enumerate(acquisition_funcs):
        # 베이즈 최적화 실행
        bo = BayesianOptimization(objective_function, bounds, acquisition=acq_func)
        trace = bo.optimize(n_iterations=15, n_initial=3)
        
        # 최적화 과정 시각화
        x_grid = np.linspace(bounds[0], bounds[1], 200)
        y_true = [objective_function(x) for x in x_grid]
        
        # 상단: 목적함수와 관측점들
        axes[0, i].plot(x_grid, y_true, 'r-', label='목적함수', linewidth=2)
        
        X_obs = np.array(bo.X_observed)
        y_obs = np.array(bo.y_observed)
        
        # 초기 점들과 BO로 선택된 점들 구분
        axes[0, i].scatter(X_obs[:3], y_obs[:3], color='blue', s=100, 
                          marker='o', label='초기 점들', zorder=5)
        axes[0, i].scatter(X_obs[3:], y_obs[3:], color='green', s=100, 
                          marker='s', label='BO 선택 점들', zorder=5)
        
        # 최적점 표시
        axes[0, i].scatter(bo.best_point, bo.best_value, color='red', s=200, 
                          marker='*', label='최적점', zorder=6)
        
        # GP 예측 (마지막 상태)
        y_pred, y_std = bo.gp.predict(x_grid.reshape(-1, 1))
        axes[0, i].plot(x_grid, y_pred, 'b--', alpha=0.7, label='GP 평균')
        axes[0, i].fill_between(x_grid, y_pred - 2*y_std, y_pred + 2*y_std, 
                               alpha=0.3, color='blue')
        
        axes[0, i].set_title(f'{acq_func.upper()} 획득함수')
        axes[0, i].set_xlabel('x')
        axes[0, i].set_ylabel('f(x)')
        axes[0, i].legend()
        axes[0, i].grid(True, alpha=0.3)
        
        # 하단: 획득함수
        acquisition_values = bo.acquisition_function(x_grid)
        axes[1, i].plot(x_grid, acquisition_values, 'g-', linewidth=2)
        axes[1, i].scatter(X_obs[3:], [0]*len(X_obs[3:]), color='green', 
                          s=100, marker='s', zorder=5)
        axes[1, i].set_title(f'{acq_func.upper()} 획득함수 값')
        axes[1, i].set_xlabel('x')
        axes[1, i].set_ylabel('획득함수 값')
        axes[1, i].grid(True, alpha=0.3)
        
        print(f"{acq_func.upper()} - 최적값: {bo.best_value:.4f}, 최적점: {bo.best_point:.4f}")
    
    plt.tight_layout()
    plt.show()
    
    # 수렴 비교
    plt.figure(figsize=(12, 6))
    
    for acq_func in acquisition_funcs:
        bo = BayesianOptimization(objective_function, bounds, acquisition=acq_func)
        trace = bo.optimize(n_iterations=20, n_initial=3)
        
        best_values = [step['best_value'] for step in trace]
        iterations = [step['iteration'] for step in trace]
        
        plt.plot(iterations, best_values, 'o-', label=f'{acq_func.upper()}', linewidth=2, markersize=8)
    
    # 전역 최적값 (수치적으로 계산)
    x_fine = np.linspace(bounds[0], bounds[1], 10000)
    y_fine = [objective_function(x) for x in x_fine]
    global_optimum = np.max(y_fine)
    
    plt.axhline(y=global_optimum, color='red', linestyle='--', 
               label=f'전역 최적값 ({global_optimum:.4f})', linewidth=2)
    
    plt.xlabel('반복')
    plt.ylabel('최고 관측값')
    plt.title('베이즈 최적화 수렴 비교')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    
    # 2차원 예제
    print("\n2차원 베이즈 최적화 예제...")
    
    def objective_2d(x):
        x1, x2 = x[0], x[1]
        return -(x1**2 + x2**2) + 2*np.sin(2*x1) + np.cos(3*x2)
    
    # 간단한 2D BO (시각화용)
    bounds_2d = [[-3, 3], [-3, 3]]
    
    # 초기 점들
    n_initial = 10
    X_init = np.random.uniform(-3, 3, (n_initial, 2))
    y_init = [objective_2d(x) for x in X_init]
    
    # 목적함수 시각화
    x1_grid = np.linspace(-3, 3, 50)
    x2_grid = np.linspace(-3, 3, 50)
    X1, X2 = np.meshgrid(x1_grid, x2_grid)
    Z = np.array([objective_2d([x1, x2]) for x1, x2 in zip(X1.flatten(), X2.flatten())])
    Z = Z.reshape(X1.shape)
    
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    contour = plt.contourf(X1, X2, Z, levels=20, cmap='viridis')
    plt.colorbar(contour)
    plt.scatter(X_init[:, 0], X_init[:, 1], c=y_init, s=100, cmap='viridis', 
               edgecolors='white', linewidth=2)
    plt.title('2D 목적함수와 관측점들')
    plt.xlabel('x1')
    plt.ylabel('x2')
    
    plt.subplot(1, 2, 2)
    plt.contour(X1, X2, Z, levels=20, alpha=0.3)
    plt.scatter(X_init[:, 0], X_init[:, 1], c=y_init, s=100, cmap='viridis')
    
    # 최적점 표시
    best_idx = np.argmax(y_init)
    plt.scatter(X_init[best_idx, 0], X_init[best_idx, 1], 
               color='red', s=200, marker='*', label='최적점')
    
    plt.title('관측점들과 최적점')
    plt.xlabel('x1')
    plt.ylabel('x2')
    plt.legend()
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    print("Day 74: 베이즈 비모수 방법")
    print("="*50)
    
    # 모든 데모 실행
    demonstrate_chinese_restaurant_process()
    demonstrate_dp_mixture_model()
    demonstrate_gaussian_process()
    demonstrate_indian_buffet_process()
    demonstrate_bayesian_optimization()
    
    print("\n" + "="*50)
    print("Day 74 완료: 베이즈 비모수 방법")
    print("다음: Day 75 - 베이즈 의사결정 이론")