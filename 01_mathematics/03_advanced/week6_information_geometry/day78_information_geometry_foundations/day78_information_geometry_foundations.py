"""
Day 78: 정보기하학 기초와 통계 다양체 구현
Information Geometry Foundations and Statistical Manifolds Implementation

정보기하학의 기본 개념들을 Python으로 구현합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize, stats
from scipy.special import logsumexp, digamma, polygamma
import seaborn as sns
from typing import Callable, Tuple, Optional, Union
import warnings
warnings.filterwarnings('ignore')

class StatisticalManifold:
    """통계 다양체의 기본 클래스"""
    
    def __init__(self, parameter_dim: int):
        self.parameter_dim = parameter_dim
        
    def log_probability(self, x: np.ndarray, theta: np.ndarray) -> float:
        """로그 확률밀도함수"""
        raise NotImplementedError
        
    def score_function(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """스코어 함수 (로그우도의 그래디언트)"""
        raise NotImplementedError
        
    def fisher_information_matrix(self, theta: np.ndarray, 
                                n_samples: int = 1000) -> np.ndarray:
        """피셔 정보 행렬 계산"""
        # 몬테카를로 추정
        samples = self.sample(theta, n_samples)
        scores = np.array([self.score_function(x, theta) for x in samples])
        return np.cov(scores.T)
    
    def sample(self, theta: np.ndarray, n_samples: int) -> np.ndarray:
        """분포에서 샘플링"""
        raise NotImplementedError

class ExponentialFamily(StatisticalManifold):
    """지수족 분포의 기본 클래스"""
    
    def __init__(self, parameter_dim: int):
        super().__init__(parameter_dim)
    
    def sufficient_statistics(self, x: np.ndarray) -> np.ndarray:
        """충분 통계량"""
        raise NotImplementedError
    
    def log_partition(self, theta: np.ndarray) -> float:
        """로그 정규화 상수"""
        raise NotImplementedError
    
    def log_base_measure(self, x: np.ndarray) -> float:
        """기저 측도의 로그"""
        return 0.0
    
    def log_probability(self, x: np.ndarray, theta: np.ndarray) -> float:
        """지수족의 로그 확률밀도"""
        T_x = self.sufficient_statistics(x)
        return (np.dot(theta, T_x) - self.log_partition(theta) + 
                self.log_base_measure(x))
    
    def score_function(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """지수족의 스코어 함수"""
        T_x = self.sufficient_statistics(x)
        mean_T = self.moment_parameters(theta)
        return T_x - mean_T
    
    def moment_parameters(self, theta: np.ndarray) -> np.ndarray:
        """모멘트 매개변수 (충분통계량의 기댓값)"""
        # 수치적 미분으로 계산
        h = 1e-8
        grad = np.zeros_like(theta)
        for i in range(len(theta)):
            theta_plus = theta.copy()
            theta_minus = theta.copy()
            theta_plus[i] += h
            theta_minus[i] -= h
            grad[i] = (self.log_partition(theta_plus) - 
                      self.log_partition(theta_minus)) / (2 * h)
        return grad
    
    def fisher_information_matrix(self, theta: np.ndarray, 
                                n_samples: Optional[int] = None) -> np.ndarray:
        """지수족의 피셔 정보 행렬 (해석적)"""
        # 로그 분할함수의 헤시안
        h = 1e-6
        n = len(theta)
        hessian = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                # 2차 편미분 계산
                theta_ij = theta.copy()
                theta_i = theta.copy()
                theta_j = theta.copy()
                theta_base = theta.copy()
                
                theta_ij[i] += h
                theta_ij[j] += h
                theta_i[i] += h
                theta_j[j] += h
                
                hessian[i, j] = (self.log_partition(theta_ij) - 
                               self.log_partition(theta_i) - 
                               self.log_partition(theta_j) + 
                               self.log_partition(theta_base)) / (h * h)
        
        return hessian

class MultivariateNormal(ExponentialFamily):
    """다변량 정규분포"""
    
    def __init__(self, dim: int):
        super().__init__(dim + dim * (dim + 1) // 2)
        self.data_dim = dim
        
    def _pack_parameters(self, mu: np.ndarray, Sigma: np.ndarray) -> np.ndarray:
        """평균과 공분산을 자연 매개변수로 변환"""
        Sigma_inv = np.linalg.inv(Sigma)
        theta1 = Sigma_inv @ mu
        theta2 = -0.5 * Sigma_inv
        
        # 상삼각 부분만 저장
        idx = np.triu_indices(self.data_dim)
        theta2_vec = theta2[idx]
        
        return np.concatenate([theta1, theta2_vec])
    
    def _unpack_parameters(self, theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """자연 매개변수를 평균과 공분산으로 변환"""
        theta1 = theta[:self.data_dim]
        theta2_vec = theta[self.data_dim:]
        
        # 대칭 행렬 복원
        theta2 = np.zeros((self.data_dim, self.data_dim))
        idx = np.triu_indices(self.data_dim)
        theta2[idx] = theta2_vec
        theta2 = theta2 + theta2.T - np.diag(np.diag(theta2))
        
        Sigma_inv = -2 * theta2
        Sigma = np.linalg.inv(Sigma_inv)
        mu = Sigma @ theta1
        
        return mu, Sigma
    
    def sufficient_statistics(self, x: np.ndarray) -> np.ndarray:
        """충분 통계량: [x, vec(xx^T)]"""
        xx = np.outer(x, x)
        idx = np.triu_indices(self.data_dim)
        xx_vec = xx[idx]
        return np.concatenate([x, xx_vec])
    
    def log_partition(self, theta: np.ndarray) -> float:
        """다변량 정규분포의 로그 분할함수"""
        try:
            mu, Sigma = self._unpack_parameters(theta)
            # log Z = 0.5 * (d*log(2π) + log|Σ| + μ^T Σ^(-1) μ)
            sign, logdet = np.linalg.slogdet(Sigma)
            if sign <= 0:
                return np.inf
            return (0.5 * (self.data_dim * np.log(2 * np.pi) + 
                          logdet + mu.T @ np.linalg.inv(Sigma) @ mu))
        except:
            return np.inf
    
    def sample(self, theta: np.ndarray, n_samples: int) -> np.ndarray:
        """다변량 정규분포에서 샘플링"""
        mu, Sigma = self._unpack_parameters(theta)
        return np.random.multivariate_normal(mu, Sigma, n_samples)

class MultinomialDistribution(ExponentialFamily):
    """다항분포 (심플렉스에서의 기하학)"""
    
    def __init__(self, n_categories: int, n_trials: int = 1):
        super().__init__(n_categories - 1)  # 하나의 확률은 종속적
        self.n_categories = n_categories
        self.n_trials = n_trials
    
    def _pack_parameters(self, p: np.ndarray) -> np.ndarray:
        """확률을 자연 매개변수로 변환"""
        # log(p_i / p_0) for i = 1, ..., K-1
        return np.log(p[1:] / p[0])
    
    def _unpack_parameters(self, theta: np.ndarray) -> np.ndarray:
        """자연 매개변수를 확률로 변환"""
        # p_i = exp(theta_i) / (1 + sum(exp(theta_j)))
        exp_theta = np.exp(theta)
        normalizer = 1 + np.sum(exp_theta)
        p = np.zeros(self.n_categories)
        p[0] = 1 / normalizer
        p[1:] = exp_theta / normalizer
        return p
    
    def sufficient_statistics(self, x: np.ndarray) -> np.ndarray:
        """충분 통계량: 카테고리 카운트 (첫 번째 제외)"""
        if len(x.shape) == 1:
            # 원-핫 인코딩된 경우
            return x[1:]
        else:
            # 카운트가 주어진 경우
            return x[1:].astype(float)
    
    def log_partition(self, theta: np.ndarray) -> float:
        """다항분포의 로그 분할함수"""
        return self.n_trials * np.log(1 + np.sum(np.exp(theta)))
    
    def log_base_measure(self, x: np.ndarray) -> float:
        """다항분포의 기저 측도"""
        from scipy.special import gammaln
        if len(x.shape) == 1:
            n = np.sum(x)
            return (gammaln(n + 1) - np.sum(gammaln(x + 1)))
        else:
            return 0.0
    
    def sample(self, theta: np.ndarray, n_samples: int) -> np.ndarray:
        """다항분포에서 샘플링"""
        p = self._unpack_parameters(theta)
        samples = np.random.multinomial(self.n_trials, p, n_samples)
        return samples

class InformationGeometry:
    """정보기하학 유틸리티 클래스"""
    
    @staticmethod
    def kl_divergence(P: Callable, Q: Callable, 
                     support: np.ndarray) -> float:
        """KL 발산 계산"""
        p_vals = np.array([P(x) for x in support])
        q_vals = np.array([Q(x) for x in support])
        
        # 0인 곳 처리
        mask = (p_vals > 0) & (q_vals > 0)
        p_vals = p_vals[mask]
        q_vals = q_vals[mask]
        
        return np.sum(p_vals * np.log(p_vals / q_vals))
    
    @staticmethod
    def fisher_rao_distance(manifold: StatisticalManifold,
                           theta1: np.ndarray, theta2: np.ndarray,
                           n_steps: int = 100) -> float:
        """피셔-라오 거리 근사 계산"""
        # 측지선을 따른 수치적 적분
        t = np.linspace(0, 1, n_steps)
        dt = 1.0 / (n_steps - 1)
        
        distance = 0.0
        for i in range(n_steps - 1):
            # 선형 보간
            theta_t = (1 - t[i]) * theta1 + t[i] * theta2
            d_theta = theta2 - theta1
            
            # 피셔 정보 행렬
            G = manifold.fisher_information_matrix(theta_t)
            
            # 무한소 거리
            ds = np.sqrt(d_theta.T @ G @ d_theta) * dt
            distance += ds
            
        return distance
    
    @staticmethod
    def natural_gradient(manifold: StatisticalManifold,
                        loss_gradient: np.ndarray,
                        theta: np.ndarray) -> np.ndarray:
        """자연 그래디언트 계산"""
        G = manifold.fisher_information_matrix(theta)
        try:
            G_inv = np.linalg.inv(G)
            return G_inv @ loss_gradient
        except:
            # 특이행렬인 경우 의사역행렬 사용
            G_pinv = np.linalg.pinv(G)
            return G_pinv @ loss_gradient

class DualConnections:
    """α-연결과 듀얼 구조"""
    
    def __init__(self, manifold: ExponentialFamily):
        self.manifold = manifold
    
    def alpha_connection_coefficients(self, theta: np.ndarray, 
                                    alpha: float) -> np.ndarray:
        """α-연결의 연결계수"""
        # 이것은 간단한 근사입니다
        # 실제로는 더 복잡한 계산이 필요합니다
        G = self.manifold.fisher_information_matrix(theta)
        
        # α = 1: 지수 연결, α = -1: 혼합 연결
        if abs(alpha - 1) < 1e-10:
            # 지수 연결 (자연 매개변수에서 평탄)
            return np.zeros_like(G)
        elif abs(alpha + 1) < 1e-10:
            # 혼합 연결 (모멘트 매개변수에서 평탄)
            # 근사적으로 -지수 연결
            return -np.zeros_like(G)
        else:
            # 일반적인 α-연결
            return (1 - alpha) / 2 * G

def demonstrate_fisher_information():
    """피셔 정보 메트릭 시연"""
    print("=== 피셔 정보 메트릭 시연 ===")
    
    # 1D 정규분포에서의 피셔 정보
    def fisher_normal_1d(mu, sigma):
        """1차원 정규분포의 피셔 정보 행렬"""
        return np.array([[1/sigma**2, 0],
                        [0, 2/sigma**2]])
    
    # 다양한 매개변수에서 피셔 정보 계산
    sigmas = np.linspace(0.5, 3.0, 10)
    fisher_det = []
    
    for sigma in sigmas:
        F = fisher_normal_1d(0, sigma)
        fisher_det.append(np.linalg.det(F))
    
    plt.figure(figsize=(10, 6))
    plt.subplot(1, 2, 1)
    plt.plot(sigmas, fisher_det, 'b-o')
    plt.xlabel('σ')
    plt.ylabel('det(Fisher Information)')
    plt.title('피셔 정보 행렬의 행렬식')
    plt.grid(True)
    
    # 피셔 정보 타원 시각화
    plt.subplot(1, 2, 2)
    mu, sigma = 0, 1
    F = fisher_normal_1d(mu, sigma)
    
    # 고유값과 고유벡터
    eigenvals, eigenvecs = np.linalg.eig(F)
    
    # 타원 그리기
    theta = np.linspace(0, 2*np.pi, 100)
    ellipse = np.array([np.cos(theta), np.sin(theta)])
    
    # 정규화
    ellipse = eigenvecs @ np.diag(1/np.sqrt(eigenvals)) @ ellipse
    
    plt.plot(ellipse[0], ellipse[1], 'r-', linewidth=2)
    plt.xlabel('μ 방향')
    plt.ylabel('σ 방향')
    plt.title('피셔 정보 타원')
    plt.axis('equal')
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

def demonstrate_exponential_family():
    """지수족의 기하학적 성질 시연"""
    print("\n=== 지수족의 기하학적 성질 ===")
    
    # 2차원 다항분포 (3개 카테고리)
    multinomial = MultinomialDistribution(n_categories=3, n_trials=10)
    
    # 심플렉스에서 여러 점들
    theta_points = [
        np.array([0.0, 0.0]),      # (1/3, 1/3, 1/3)
        np.array([1.0, 0.0]),      # 첫 번째 카테고리 선호
        np.array([0.0, 1.0]),      # 두 번째 카테고리 선호
        np.array([-1.0, -1.0])     # 세 번째 카테고리 선호
    ]
    
    print("자연 매개변수 → 확률 변환:")
    for i, theta in enumerate(theta_points):
        p = multinomial._unpack_parameters(theta)
        print(f"θ{i+1} = {theta} → p = {p}")
    
    # 피셔 정보 행렬들
    print("\n피셔 정보 행렬들:")
    for i, theta in enumerate(theta_points):
        try:
            F = multinomial.fisher_information_matrix(theta)
            print(f"F(θ{i+1}) =")
            print(F)
            print(f"행렬식: {np.linalg.det(F):.4f}")
            print()
        except:
            print(f"θ{i+1}에서 계산 실패")

def demonstrate_natural_gradient():
    """자연 그래디언트 최적화 시연"""
    print("\n=== 자연 그래디언트 vs 일반 그래디언트 ===")
    
    # 간단한 2D 가우시안 예제
    np.random.seed(42)
    true_mu = np.array([2.0, -1.0])
    true_sigma = np.array([[2.0, 0.5], [0.5, 1.0]])
    
    # 데이터 생성
    n_samples = 100
    data = np.random.multivariate_normal(true_mu, true_sigma, n_samples)
    
    # 다변량 정규분포 모델
    model = MultivariateNormal(dim=2)
    
    def negative_log_likelihood(params):
        """음의 로그우도"""
        try:
            nll = 0
            for x in data:
                nll -= model.log_probability(x, params)
            return nll / len(data)
        except:
            return np.inf
    
    def nll_gradient(params):
        """음의 로그우도 그래디언트"""
        h = 1e-6
        grad = np.zeros_like(params)
        for i in range(len(params)):
            params_plus = params.copy()
            params_minus = params.copy()
            params_plus[i] += h
            params_minus[i] -= h
            grad[i] = (negative_log_likelihood(params_plus) - 
                      negative_log_likelihood(params_minus)) / (2 * h)
        return grad
    
    # 초기 추정값
    init_mu = np.array([0.0, 0.0])
    init_sigma = np.array([[1.0, 0.0], [0.0, 1.0]])
    init_params = model._pack_parameters(init_mu, init_sigma)
    
    # 일반 그래디언트 하강법
    params_sgd = init_params.copy()
    lr = 0.01
    losses_sgd = []
    
    for epoch in range(100):
        loss = negative_log_likelihood(params_sgd)
        grad = nll_gradient(params_sgd)
        params_sgd -= lr * grad
        losses_sgd.append(loss)
        
        if epoch % 20 == 0:
            print(f"SGD Epoch {epoch}, Loss: {loss:.4f}")
    
    # 자연 그래디언트 하강법
    params_ng = init_params.copy()
    losses_ng = []
    
    for epoch in range(100):
        loss = negative_log_likelihood(params_ng)
        grad = nll_gradient(params_ng)
        nat_grad = InformationGeometry.natural_gradient(model, grad, params_ng)
        params_ng -= lr * nat_grad
        losses_ng.append(loss)
        
        if epoch % 20 == 0:
            print(f"NG Epoch {epoch}, Loss: {loss:.4f}")
    
    # 결과 비교
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(losses_sgd, 'b-', label='일반 그래디언트')
    plt.plot(losses_ng, 'r-', label='자연 그래디언트')
    plt.xlabel('Epoch')
    plt.ylabel('음의 로그우도')
    plt.title('수렴 비교')
    plt.legend()
    plt.grid(True)
    
    # 최종 추정값 비교
    final_mu_sgd, final_sigma_sgd = model._unpack_parameters(params_sgd)
    final_mu_ng, final_sigma_ng = model._unpack_parameters(params_ng)
    
    plt.subplot(1, 2, 2)
    
    # 진짜 분포
    x = np.linspace(-2, 6, 100)
    y = np.linspace(-5, 3, 100)
    X, Y = np.meshgrid(x, y)
    pos = np.dstack((X, Y))
    rv_true = stats.multivariate_normal(true_mu, true_sigma)
    
    plt.contour(X, Y, rv_true.pdf(pos), colors='black', alpha=0.8, 
               linestyles='solid', linewidths=2)
    plt.scatter(data[:, 0], data[:, 1], alpha=0.6, s=20, c='gray')
    
    # SGD 결과
    rv_sgd = stats.multivariate_normal(final_mu_sgd, final_sigma_sgd)
    plt.contour(X, Y, rv_sgd.pdf(pos), colors='blue', alpha=0.6, 
               linestyles='dashed')
    
    # NG 결과  
    rv_ng = stats.multivariate_normal(final_mu_ng, final_sigma_ng)
    plt.contour(X, Y, rv_ng.pdf(pos), colors='red', alpha=0.6, 
               linestyles='dotted')
    
    plt.xlabel('X1')
    plt.ylabel('X2')
    plt.title('추정 결과 비교')
    plt.legend(['실제', '데이터', 'SGD', '자연 그래디언트'])
    
    plt.tight_layout()
    plt.show()
    
    print(f"\n실제 평균: {true_mu}")
    print(f"SGD 추정 평균: {final_mu_sgd}")
    print(f"NG 추정 평균: {final_mu_ng}")

def demonstrate_kl_divergence_geometry():
    """KL 발산의 기하학적 성질 시연"""
    print("\n=== KL 발산의 기하학적 성질 ===")
    
    # 1차원 정규분포들 간의 KL 발산
    def kl_normal_1d(mu1, sigma1, mu2, sigma2):
        """1차원 정규분포 간의 KL 발산"""
        return (np.log(sigma2/sigma1) + 
                (sigma1**2 + (mu1-mu2)**2)/(2*sigma2**2) - 0.5)
    
    # 고정된 분포 N(0, 1)에서 다른 분포들로의 KL 발산
    mu_fixed, sigma_fixed = 0, 1
    
    mus = np.linspace(-3, 3, 50)
    sigmas = np.linspace(0.5, 3, 50)
    
    # 평균 변화에 따른 KL 발산
    kl_mu = [kl_normal_1d(mu_fixed, sigma_fixed, mu, sigma_fixed) 
             for mu in mus]
    
    # 분산 변화에 따른 KL 발산
    kl_sigma = [kl_normal_1d(mu_fixed, sigma_fixed, mu_fixed, sigma) 
                for sigma in sigmas]
    
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(mus, kl_mu, 'b-', linewidth=2)
    plt.xlabel('μ₂')
    plt.ylabel('KL(N(0,1) || N(μ₂,1))')
    plt.title('평균 변화에 따른 KL 발산')
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(sigmas, kl_sigma, 'r-', linewidth=2)
    plt.xlabel('σ₂')
    plt.ylabel('KL(N(0,1) || N(0,σ₂))')
    plt.title('표준편차 변화에 따른 KL 발산')
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    # 2차원에서 KL 발산 시각화
    MU1, MU2 = np.meshgrid(np.linspace(-2, 2, 30), np.linspace(-2, 2, 30))
    KL_values = np.zeros_like(MU1)
    
    for i in range(MU1.shape[0]):
        for j in range(MU1.shape[1]):
            mu1, mu2 = MU1[i,j], MU2[i,j]
            KL_values[i,j] = kl_normal_1d(0, 1, mu1, 1) + kl_normal_1d(0, 1, mu2, 1)
    
    plt.figure(figsize=(8, 6))
    contour = plt.contourf(MU1, MU2, KL_values, levels=20, cmap='viridis')
    plt.colorbar(contour, label='KL Divergence')
    plt.contour(MU1, MU2, KL_values, levels=10, colors='white', alpha=0.5)
    plt.xlabel('μ₁')
    plt.ylabel('μ₂')
    plt.title('2차원 매개변수 공간에서의 KL 발산')
    plt.show()

def main():
    """메인 실행 함수"""
    print("Day 78: 정보기하학 기초와 통계 다양체")
    print("=" * 50)
    
    # 피셔 정보 메트릭 시연
    demonstrate_fisher_information()
    
    # 지수족의 기하학
    demonstrate_exponential_family()
    
    # 자연 그래디언트 최적화
    demonstrate_natural_gradient()
    
    # KL 발산의 기하학
    demonstrate_kl_divergence_geometry()
    
    print("\n정보기하학 기초 학습 완료!")
    print("통계 다양체의 기하학적 구조를 이해했습니다.")

if __name__ == "__main__":
    main()