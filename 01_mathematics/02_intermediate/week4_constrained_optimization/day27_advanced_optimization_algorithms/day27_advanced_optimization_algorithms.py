"""
Day 27: 제약 최적화 고급 알고리즘 완전 구현
Advanced Optimization Algorithms - Complete Implementation

이 파일은 현대적 최적화의 고급 알고리즘들을 구현합니다:
- ADMM (Alternating Direction Method of Multipliers)
- 분산 최적화 알고리즘
- 온라인 최적화 방법
- 강건 최적화
- 다목적 최적화 (NSGA-II)
- 메타휴리스틱 방법들
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import csc_matrix, eye
from scipy.sparse.linalg import spsolve
from scipy.optimize import minimize
from sklearn.datasets import make_classification, make_regression
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

print("=== Day 27: 제약 최적화 고급 알고리즘 완전 구현 ===\n")

# ============================================================================
# 1. ADMM (Alternating Direction Method of Multipliers)
# ============================================================================

class ADMMSolver:
    """
    ADMM 솔버 - 분해 가능한 볼록 최적화 문제용
    
    문제 형태:
    minimize f(x) + g(z)
    subject to Ax + Bz = c
    """
    
    def __init__(self, rho=1.0, abs_tol=1e-6, rel_tol=1e-4, max_iter=1000):
        self.rho = rho  # 증강 라그랑주 매개변수
        self.abs_tol = abs_tol
        self.rel_tol = rel_tol
        self.max_iter = max_iter
        
        # 수렴 기록
        self.history = {
            'primal_residual': [],
            'dual_residual': [],
            'objective': []
        }
    
    def solve_lasso(self, X, y, lambda_reg):
        """
        LASSO 회귀를 ADMM으로 해결
        minimize (1/2)||Xw - y||² + λ||z||₁
        subject to w - z = 0
        """
        n, p = X.shape
        
        # 초기화
        w = np.zeros(p)
        z = np.zeros(p)
        u = np.zeros(p)  # 스케일된 이중 변수
        
        # 사전 계산
        XtX = X.T @ X
        Xty = X.T @ y
        L = np.linalg.cholesky(XtX + self.rho * np.eye(p))
        
        for k in range(self.max_iter):
            # w-update: (X^TX + ρI)w = X^Ty + ρ(z - u)
            rhs = Xty + self.rho * (z - u)
            w = np.linalg.solve(L.T, np.linalg.solve(L, rhs))
            
            # z-update: soft thresholding
            z_old = z.copy()
            kappa = lambda_reg / self.rho
            z = self._soft_threshold(w + u, kappa)
            
            # u-update: 이중 변수 갱신
            u = u + w - z
            
            # 잔차 계산
            primal_res = np.linalg.norm(w - z)
            dual_res = self.rho * np.linalg.norm(z - z_old)
            
            # 수렴 확인
            eps_pri = self.abs_tol + self.rel_tol * max(np.linalg.norm(w), np.linalg.norm(z))
            eps_dual = self.abs_tol + self.rel_tol * self.rho * np.linalg.norm(u)
            
            self.history['primal_residual'].append(primal_res)
            self.history['dual_residual'].append(dual_res)
            self.history['objective'].append(
                0.5 * np.linalg.norm(X @ w - y)**2 + lambda_reg * np.linalg.norm(z, 1)
            )
            
            if primal_res <= eps_pri and dual_res <= eps_dual:
                print(f"ADMM converged in {k+1} iterations")
                break
        
        return w, z, u
    
    def _soft_threshold(self, x, kappa):
        """소프트 임계화 연산자"""
        return np.sign(x) * np.maximum(np.abs(x) - kappa, 0)
    
    def solve_basis_pursuit(self, A, b, lambda_reg=0.1):
        """
        기저 추적 문제 (Basis Pursuit)
        minimize ||x||₁
        subject to Ax = b (또는 ||Ax - b||² + λ||x||₁)
        """
        m, n = A.shape
        
        # 초기화
        x = np.zeros(n)
        z = np.zeros(n)
        u = np.zeros(n)
        
        # 사전 계산
        AtA = A.T @ A
        Atb = A.T @ b
        
        try:
            L = np.linalg.cholesky(AtA + self.rho * np.eye(n))
        except:
            # 특이 행렬인 경우 정규화 추가
            L = np.linalg.cholesky(AtA + (self.rho + 1e-8) * np.eye(n))
        
        for k in range(self.max_iter):
            # x-update
            rhs = Atb + self.rho * (z - u)
            x = np.linalg.solve(L.T, np.linalg.solve(L, rhs))
            
            # z-update: soft thresholding
            z_old = z.copy()
            kappa = lambda_reg / self.rho
            z = self._soft_threshold(x + u, kappa)
            
            # u-update
            u = u + x - z
            
            # 수렴 확인
            primal_res = np.linalg.norm(x - z)
            dual_res = self.rho * np.linalg.norm(z - z_old)
            
            if k % 100 == 0:
                obj = np.linalg.norm(A @ x - b)**2 + lambda_reg * np.linalg.norm(z, 1)
                print(f"Iter {k}: obj={obj:.6f}, primal_res={primal_res:.6f}")
            
            if primal_res < self.abs_tol and dual_res < self.abs_tol:
                break
        
        return x, z

print("1. ADMM (Alternating Direction Method of Multipliers)")
print("-" * 50)

# LASSO 회귀 테스트
np.random.seed(42)
X_test = np.random.randn(100, 50)
w_true = np.zeros(50)
w_true[:10] = np.random.randn(10)  # 희소 신호
y_test = X_test @ w_true + 0.1 * np.random.randn(100)

admm = ADMMSolver(rho=1.0)
w_admm, z_admm, u_admm = admm.solve_lasso(X_test, y_test, lambda_reg=0.1)

print(f"원본 신호의 0이 아닌 원소: {np.sum(np.abs(w_true) > 1e-6)}")
print(f"ADMM 해의 0이 아닌 원소: {np.sum(np.abs(z_admm) > 1e-6)}")
print(f"MSE: {np.mean((w_true - z_admm)**2):.6f}")

# 수렴 이력 시각화
plt.figure(figsize=(12, 4))
plt.subplot(131)
plt.semilogy(admm.history['primal_residual'])
plt.title('Primal Residual')
plt.xlabel('Iteration')

plt.subplot(132)
plt.semilogy(admm.history['dual_residual'])
plt.title('Dual Residual')
plt.xlabel('Iteration')

plt.subplot(133)
plt.plot(admm.history['objective'])
plt.title('Objective Value')
plt.xlabel('Iteration')
plt.tight_layout()
plt.show()

print()

# ============================================================================
# 2. 분산 최적화 (Distributed Optimization)
# ============================================================================

class DistributedOptimizer:
    """
    분산 최적화 - 합의 기반 알고리즘
    
    문제: minimize Σᵢ fᵢ(x)
    각 노드 i는 함수 fᵢ만 알고 있음
    """
    
    def __init__(self, n_nodes, consensus_matrix=None):
        self.n_nodes = n_nodes
        if consensus_matrix is None:
            # 링 토폴로지 기본값
            self.W = self._create_ring_topology()
        else:
            self.W = consensus_matrix
    
    def _create_ring_topology(self):
        """링 토폴로지 합의 행렬 생성"""
        W = np.zeros((self.n_nodes, self.n_nodes))
        for i in range(self.n_nodes):
            # 자기 자신
            W[i, i] = 0.5
            # 이웃들
            W[i, (i-1) % self.n_nodes] = 0.25
            W[i, (i+1) % self.n_nodes] = 0.25
        return W
    
    def distributed_gradient_descent(self, grad_funcs, x_init, step_size=0.01, 
                                   max_iter=1000, tol=1e-6):
        """
        분산 경사 하강법
        
        각 노드에서:
        x_i^{k+1} = Σⱼ W_{ij} x_j^k - α ∇f_i(x_i^k)
        """
        d = len(x_init)
        X = np.tile(x_init, (self.n_nodes, 1))  # 각 노드의 상태
        
        consensus_errors = []
        
        for k in range(max_iter):
            X_new = np.zeros_like(X)
            
            # 각 노드에서 업데이트
            for i in range(self.n_nodes):
                # 합의 단계
                consensus_term = sum(self.W[i, j] * X[j] for j in range(self.n_nodes))
                
                # 경사 하강 단계
                grad_i = grad_funcs[i](X[i])
                X_new[i] = consensus_term - step_size * grad_i
            
            # 합의 오차 측정
            x_avg = np.mean(X_new, axis=0)
            consensus_error = np.mean([np.linalg.norm(X_new[i] - x_avg) 
                                     for i in range(self.n_nodes)])
            consensus_errors.append(consensus_error)
            
            # 수렴 확인
            if consensus_error < tol:
                print(f"분산 최적화 수렴: {k+1} 반복")
                break
            
            X = X_new
        
        return np.mean(X, axis=0), consensus_errors
    
    def federated_averaging(self, local_grad_funcs, x_init, local_steps=5, 
                          global_rounds=50, step_size=0.01):
        """
        연합 평균화 (FedAvg) 알고리즘
        """
        x_global = x_init.copy()
        
        for round_idx in range(global_rounds):
            # 클라이언트 선택 (전체 참여 가정)
            local_updates = []
            
            for i in range(self.n_nodes):
                x_local = x_global.copy()
                
                # 로컬 업데이트
                for _ in range(local_steps):
                    grad = local_grad_funcs[i](x_local)
                    x_local = x_local - step_size * grad
                
                local_updates.append(x_local)
            
            # 글로벌 집계 (평균)
            x_global = np.mean(local_updates, axis=0)
            
            if round_idx % 10 == 0:
                # 글로벌 목적함수 계산 (모든 로컬 함수의 합)
                total_obj = sum(func(x_global) for func in [
                    lambda x, i=i: np.sum(local_grad_funcs[i](x)**2) 
                    for i in range(self.n_nodes)
                ])
                print(f"Round {round_idx}: Global objective = {total_obj:.6f}")
        
        return x_global

print("2. 분산 최적화 (Distributed Optimization)")
print("-" * 50)

# 분산 최적화 테스트 - 이차 함수들의 합
n_nodes = 5
d = 10

# 각 노드의 이차 함수 생성
np.random.seed(42)
As = [np.random.randn(d, d) for _ in range(n_nodes)]
As = [A.T @ A + np.eye(d) for A in As]  # 양의 정부호 만들기
bs = [np.random.randn(d) for _ in range(n_nodes)]

# 목적함수들: f_i(x) = (1/2) x^T A_i x + b_i^T x
obj_funcs = [lambda x, A=A, b=b: 0.5 * x.T @ A @ x + b.T @ x 
             for A, b in zip(As, bs)]
grad_funcs = [lambda x, A=A, b=b: A @ x + b 
              for A, b in zip(As, bs)]

# 분산 최적화 실행
dist_opt = DistributedOptimizer(n_nodes)
x_init = np.random.randn(d)
x_dist, consensus_errors = dist_opt.distributed_gradient_descent(
    grad_funcs, x_init, step_size=0.01, max_iter=500
)

# 중앙집중식 해와 비교
A_total = sum(As)
b_total = sum(bs)
x_centralized = -np.linalg.solve(A_total, b_total)

print(f"분산 최적화 해와 중앙집중식 해의 차이: {np.linalg.norm(x_dist - x_centralized):.6f}")

# 합의 오차 시각화
plt.figure(figsize=(8, 4))
plt.semilogy(consensus_errors)
plt.title('Consensus Error in Distributed Optimization')
plt.xlabel('Iteration')
plt.ylabel('Consensus Error')
plt.grid(True)
plt.show()

print()

# ============================================================================
# 3. 온라인 최적화 (Online Optimization)
# ============================================================================

class OnlineOptimizer:
    """온라인 최적화 알고리즘들"""
    
    def __init__(self, dimension):
        self.d = dimension
        self.t = 0
        
    def online_gradient_descent(self, gradient, learning_rate=None, 
                              constraint_set=None):
        """
        온라인 경사 하강법
        x_{t+1} = Π[x_t - η_t ∇f_t(x_t)]
        """
        if not hasattr(self, 'x'):
            self.x = np.zeros(self.d)
        
        self.t += 1
        
        # 적응적 학습률 (기본)
        if learning_rate is None:
            eta = 1.0 / np.sqrt(self.t)
        else:
            eta = learning_rate
        
        # 경사 하강 단계
        self.x = self.x - eta * gradient
        
        # 제약 집합으로 투영
        if constraint_set is not None:
            self.x = constraint_set(self.x)
        
        return self.x.copy()
    
    def adagrad(self, gradient, epsilon=1e-8):
        """AdaGrad: 적응적 경사 하강법"""
        if not hasattr(self, 'x'):
            self.x = np.zeros(self.d)
            self.G = np.zeros(self.d)  # 누적 제곱 경사
        
        self.t += 1
        
        # 누적 제곱 경사 업데이트
        self.G += gradient**2
        
        # 적응적 학습률
        eta = 1.0 / np.sqrt(self.G + epsilon)
        
        # 업데이트
        self.x = self.x - eta * gradient
        
        return self.x.copy()
    
    def online_newton_method(self, gradient, hessian, regularizer=1e-4):
        """온라인 뉴턴 방법 (2차 정보 활용)"""
        if not hasattr(self, 'x'):
            self.x = np.zeros(self.d)
            self.H_inv = np.eye(self.d)  # 누적 헤시안 역행렬
        
        self.t += 1
        
        # 헤시안 역행렬 업데이트 (Sherman-Morrison)
        self.H_inv = self.H_inv - (
            self.H_inv @ hessian @ self.H_inv
        ) / (1 + np.trace(hessian @ self.H_inv))
        
        # 뉴턴 스텝
        self.x = self.x - self.H_inv @ gradient
        
        return self.x.copy()

class BanditOptimizer:
    """다중 무장 도적 문제 (Multi-Armed Bandit)"""
    
    def __init__(self, n_arms):
        self.n_arms = n_arms
        self.counts = np.zeros(n_arms)
        self.values = np.zeros(n_arms)
        self.t = 0
    
    def ucb_select(self, c=2.0):
        """Upper Confidence Bound 선택"""
        self.t += 1
        
        if self.t <= self.n_arms:
            return self.t - 1  # 초기에는 모든 팔 한 번씩
        
        # UCB 점수 계산
        confidence = c * np.sqrt(np.log(self.t) / (self.counts + 1e-8))
        ucb_scores = self.values + confidence
        
        return np.argmax(ucb_scores)
    
    def thompson_sampling(self, alpha=1.0, beta=1.0):
        """톰슨 샘플링 (베이지안 접근)"""
        # 베타 분포에서 샘플링
        samples = np.random.beta(
            alpha + self.counts, 
            beta + self.t - self.counts
        )
        return np.argmax(samples)
    
    def update_reward(self, arm, reward):
        """보상 업데이트"""
        self.counts[arm] += 1
        self.values[arm] += (reward - self.values[arm]) / self.counts[arm]

print("3. 온라인 최적화 (Online Optimization)")
print("-" * 50)

# 온라인 회귀 테스트
d = 5
T = 1000

# 진짜 매개변수
w_true = np.random.randn(d)

# 온라인 최적화 실행
optimizer = OnlineOptimizer(d)
adagrad_opt = OnlineOptimizer(d)

regrets_ogd = []
regrets_adagrad = []

np.random.seed(42)
for t in range(T):
    # 새로운 데이터 점 도착
    x_t = np.random.randn(d)
    y_t = x_t.T @ w_true + 0.1 * np.random.randn()
    
    # 현재 예측
    pred_ogd = x_t.T @ optimizer.x if hasattr(optimizer, 'x') else 0
    pred_ada = x_t.T @ adagrad_opt.x if hasattr(adagrad_opt, 'x') else 0
    
    # 손실과 경사
    loss_t = lambda w: 0.5 * (x_t.T @ w - y_t)**2
    grad_t = x_t * (x_t.T @ (optimizer.x if hasattr(optimizer, 'x') else np.zeros(d)) - y_t)
    
    # 온라인 업데이트
    optimizer.online_gradient_descent(grad_t, learning_rate=0.1)
    adagrad_opt.adagrad(grad_t)
    
    # Regret 계산 (누적 손실 - 최적 누적 손실)
    regrets_ogd.append((pred_ogd - y_t)**2)
    regrets_adagrad.append((pred_ada - y_t)**2)

# 누적 regret
cum_regrets_ogd = np.cumsum(regrets_ogd)
cum_regrets_ada = np.cumsum(regrets_adagrad)

plt.figure(figsize=(10, 6))
plt.plot(cum_regrets_ogd, label='Online GD', alpha=0.7)
plt.plot(cum_regrets_ada, label='AdaGrad', alpha=0.7)
plt.xlabel('Time')
plt.ylabel('Cumulative Regret')
plt.title('Online Learning Performance')
plt.legend()
plt.grid(True)
plt.show()

print(f"최종 OGD regret: {cum_regrets_ogd[-1]:.2f}")
print(f"최종 AdaGrad regret: {cum_regrets_ada[-1]:.2f}")

# Multi-Armed Bandit 테스트
print("\nMulti-Armed Bandit 테스트:")
n_arms = 5
true_rewards = np.random.rand(n_arms)
bandit = BanditOptimizer(n_arms)

# UCB 알고리즘 실행
T_bandit = 1000
chosen_arms = []
rewards = []

for t in range(T_bandit):
    arm = bandit.ucb_select()
    reward = np.random.binomial(1, true_rewards[arm])  # 베르누이 보상
    
    bandit.update_reward(arm, reward)
    chosen_arms.append(arm)
    rewards.append(reward)

print(f"실제 최적 팔: {np.argmax(true_rewards)} (보상: {max(true_rewards):.3f})")
print(f"UCB가 가장 많이 선택한 팔: {np.argmax(bandit.counts)} (추정 보상: {max(bandit.values):.3f})")
print(f"평균 보상: {np.mean(rewards):.3f}")

print()

# ============================================================================
# 4. 강건 최적화 (Robust Optimization)
# ============================================================================

class RobustOptimizer:
    """강건 최적화 방법들"""
    
    def __init__(self):
        pass
    
    def worst_case_optimization(self, objective, uncertainty_set, x_init, 
                              method='box'):
        """
        최악의 경우 최적화
        min_x max_ξ∈U f(x, ξ)
        """
        def robust_objective(x):
            if method == 'box':
                # 박스 불확실성 집합에서 최악의 경우
                return self._box_worst_case(objective, x, uncertainty_set)
            elif method == 'ellipsoid':
                return self._ellipsoid_worst_case(objective, x, uncertainty_set)
            else:
                raise ValueError("Unknown uncertainty set type")
        
        # 강건 문제 해결
        result = minimize(robust_objective, x_init, method='BFGS')
        return result.x, result.fun
    
    def _box_worst_case(self, objective, x, uncertainty_set):
        """박스 불확실성 집합에서 최악의 경우"""
        xi_min, xi_max = uncertainty_set
        
        # 격자 탐색으로 최악의 시나리오 근사
        n_grid = 10
        worst_value = -np.inf
        
        for xi in np.linspace(xi_min, xi_max, n_grid):
            value = objective(x, xi)
            worst_value = max(worst_value, value)
        
        return worst_value
    
    def _ellipsoid_worst_case(self, objective, x, uncertainty_set):
        """타원체 불확실성 집합에서 최악의 경우"""
        center, radius = uncertainty_set
        
        # 타원체 경계에서 샘플링
        n_samples = 50
        worst_value = -np.inf
        
        for _ in range(n_samples):
            # 구면에서 균등 샘플링 후 타원체로 변환
            u = np.random.randn(len(center))
            u = u / np.linalg.norm(u)
            xi = center + radius * u
            
            value = objective(x, xi)
            worst_value = max(worst_value, value)
        
        return worst_value
    
    def distributionally_robust_optimization(self, samples, objective, 
                                          ambiguity_radius=0.1):
        """
        분포적 강건 최적화 (DRO)
        Wasserstein ambiguity set 사용
        """
        n_samples = len(samples)
        
        def dro_objective(x):
            # 경험적 분포에서 최악의 경우 근사
            losses = [objective(x, sample) for sample in samples]
            
            # CVaR (Conditional Value at Risk) 근사
            alpha = 0.1  # 꼬리 확률
            var_index = int((1 - alpha) * n_samples)
            sorted_losses = np.sort(losses)
            cvar = np.mean(sorted_losses[var_index:])
            
            return cvar
        
        return dro_objective

print("4. 강건 최적화 (Robust Optimization)")
print("-" * 50)

# 강건 포트폴리오 최적화 예제
np.random.seed(42)
n_assets = 5
mu_nominal = np.random.rand(n_assets) * 0.1  # 명목 수익률
Sigma = np.random.randn(n_assets, n_assets)
Sigma = Sigma.T @ Sigma  # 공분산 행렬

# 불확실성 집합 (수익률 추정 오차)
uncertainty_radius = 0.02

def portfolio_objective(w, mu_scenario):
    """포트폴리오 목적함수: -수익률 + 위험도"""
    return -(mu_scenario @ w) + 0.5 * w.T @ Sigma @ w

# 박스 불확실성 집합
uncertainty_set = (mu_nominal - uncertainty_radius, 
                  mu_nominal + uncertainty_radius)

robust_opt = RobustOptimizer()

# 제약조건: 투자비중 합 = 1, 비음성
from scipy.optimize import minimize
constraints = [
    {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
    {'type': 'ineq', 'fun': lambda w: w}
]

# 강건 최적화 (간단한 근사)
def robust_portfolio_obj(w):
    # 최악의 시나리오에서 목적함수
    worst_mu = mu_nominal - uncertainty_radius * np.sign(w)
    return portfolio_objective(w, worst_mu)

w_init = np.ones(n_assets) / n_assets
result_robust = minimize(robust_portfolio_obj, w_init, 
                        constraints=constraints, method='SLSQP')

# 명목 최적화 (비교)
def nominal_portfolio_obj(w):
    return portfolio_objective(w, mu_nominal)

result_nominal = minimize(nominal_portfolio_obj, w_init,
                         constraints=constraints, method='SLSQP')

print("강건 포트폴리오 vs 명목 포트폴리오:")
print(f"강건 최적 가중치: {result_robust.x}")
print(f"명목 최적 가중치: {result_nominal.x}")
print(f"강건 목적함수 값: {result_robust.fun:.6f}")
print(f"명목 목적함수 값: {result_nominal.fun:.6f}")

# 다양한 시나리오에서 성능 비교
n_scenarios = 100
robust_performances = []
nominal_performances = []

for _ in range(n_scenarios):
    # 랜덤 시나리오 생성
    mu_scenario = mu_nominal + np.random.uniform(
        -uncertainty_radius, uncertainty_radius, n_assets
    )
    
    robust_perf = -portfolio_objective(result_robust.x, mu_scenario)
    nominal_perf = -portfolio_objective(result_nominal.x, mu_scenario)
    
    robust_performances.append(robust_perf)
    nominal_performances.append(nominal_perf)

print(f"\n시나리오 테스트 결과 ({n_scenarios}개 시나리오):")
print(f"강건 최적화 - 평균: {np.mean(robust_performances):.4f}, "
      f"최악: {np.min(robust_performances):.4f}")
print(f"명목 최적화 - 평균: {np.mean(nominal_performances):.4f}, "
      f"최악: {np.min(nominal_performances):.4f}")

print()

# ============================================================================
# 5. 다목적 최적화 - NSGA-II
# ============================================================================

class NSGAII:
    """
    NSGA-II (Non-dominated Sorting Genetic Algorithm II)
    다목적 최적화를 위한 진화 알고리즘
    """
    
    def __init__(self, n_objectives, n_variables, pop_size=100, 
                 pc=0.9, pm=0.1, max_gen=100):
        self.n_objectives = n_objectives
        self.n_variables = n_variables
        self.pop_size = pop_size
        self.pc = pc  # 교차 확률
        self.pm = pm  # 변이 확률
        self.max_gen = max_gen
    
    def fast_non_dominated_sort(self, objectives):
        """빠른 비지배 정렬"""
        n = len(objectives)
        fronts = [[] for _ in range(n)]
        dominated_count = np.zeros(n, dtype=int)
        dominating_sets = [set() for _ in range(n)]
        
        # 지배 관계 계산
        for i in range(n):
            for j in range(n):
                if i != j:
                    if self._dominates(objectives[i], objectives[j]):
                        dominating_sets[i].add(j)
                    elif self._dominates(objectives[j], objectives[i]):
                        dominated_count[i] += 1
            
            if dominated_count[i] == 0:
                fronts[0].append(i)
        
        # 후속 프론트 생성
        front_idx = 0
        while len(fronts[front_idx]) > 0:
            next_front = []
            for i in fronts[front_idx]:
                for j in dominating_sets[i]:
                    dominated_count[j] -= 1
                    if dominated_count[j] == 0:
                        next_front.append(j)
            
            front_idx += 1
            if front_idx < n:
                fronts[front_idx] = next_front
        
        return [f for f in fronts if len(f) > 0]
    
    def _dominates(self, obj1, obj2):
        """obj1이 obj2를 지배하는지 확인 (최소화 문제)"""
        return (np.all(obj1 <= obj2) and np.any(obj1 < obj2))
    
    def crowding_distance(self, objectives, front):
        """혼잡도 거리 계산"""
        if len(front) <= 2:
            return np.full(len(front), np.inf)
        
        distances = np.zeros(len(front))
        
        for m in range(self.n_objectives):
            # m번째 목적함수로 정렬
            obj_values = [(objectives[i][m], idx) for idx, i in enumerate(front)]
            obj_values.sort()
            
            # 경계점들은 무한대 거리
            distances[obj_values[0][1]] = np.inf
            distances[obj_values[-1][1]] = np.inf
            
            # 정규화를 위한 범위
            obj_range = obj_values[-1][0] - obj_values[0][0]
            if obj_range == 0:
                continue
            
            # 중간점들의 거리 계산
            for i in range(1, len(obj_values) - 1):
                idx = obj_values[i][1]
                distances[idx] += (obj_values[i+1][0] - obj_values[i-1][0]) / obj_range
        
        return distances
    
    def selection(self, population, objectives):
        """토너먼트 선택"""
        selected = []
        
        for _ in range(self.pop_size):
            # 토너먼트 크기 2
            candidates = np.random.choice(len(population), 2, replace=False)
            
            # 비지배 관계 확인
            if self._dominates(objectives[candidates[0]], objectives[candidates[1]]):
                selected.append(population[candidates[0]].copy())
            elif self._dominates(objectives[candidates[1]], objectives[candidates[0]]):
                selected.append(population[candidates[1]].copy())
            else:
                # 같은 프론트면 혼잡도 거리로 선택
                selected.append(population[candidates[0]].copy())
        
        return np.array(selected)
    
    def crossover(self, parent1, parent2):
        """시뮬레이션된 이진 교차 (SBX)"""
        if np.random.rand() > self.pc:
            return parent1.copy(), parent2.copy()
        
        eta_c = 20  # 분포 지수
        u = np.random.rand(self.n_variables)
        
        beta = np.where(u <= 0.5,
                       (2 * u) ** (1 / (eta_c + 1)),
                       (1 / (2 * (1 - u))) ** (1 / (eta_c + 1)))
        
        child1 = 0.5 * ((1 + beta) * parent1 + (1 - beta) * parent2)
        child2 = 0.5 * ((1 - beta) * parent1 + (1 + beta) * parent2)
        
        return child1, child2
    
    def mutation(self, individual, bounds):
        """다항식 변이"""
        eta_m = 20  # 분포 지수
        
        for i in range(self.n_variables):
            if np.random.rand() <= self.pm:
                y = individual[i]
                yl, yu = bounds[i]
                
                delta1 = (y - yl) / (yu - yl)
                delta2 = (yu - y) / (yu - yl)
                
                rand = np.random.rand()
                mut_pow = 1.0 / (eta_m + 1.0)
                
                if rand <= 0.5:
                    xy = 1.0 - delta1
                    val = 2.0 * rand + (1.0 - 2.0 * rand) * (xy ** (eta_m + 1.0))
                    deltaq = val ** mut_pow - 1.0
                else:
                    xy = 1.0 - delta2
                    val = 2.0 * (1.0 - rand) + 2.0 * (rand - 0.5) * (xy ** (eta_m + 1.0))
                    deltaq = 1.0 - val ** mut_pow
                
                y = y + deltaq * (yu - yl)
                individual[i] = np.clip(y, yl, yu)
        
        return individual
    
    def evolve(self, objective_functions, bounds):
        """NSGA-II 주 진화 루프"""
        # 초기 집단 생성
        population = np.random.uniform(
            [b[0] for b in bounds],
            [b[1] for b in bounds],
            (self.pop_size, self.n_variables)
        )
        
        best_fronts = []
        
        for gen in range(self.max_gen):
            # 목적함수 평가
            objectives = np.array([
                [func(ind) for func in objective_functions]
                for ind in population
            ])
            
            # 자손 생성
            offspring = []
            for _ in range(self.pop_size // 2):
                # 부모 선택
                parents = self.selection(population, objectives)
                p1, p2 = parents[0], parents[1]
                
                # 교차와 변이
                c1, c2 = self.crossover(p1, p2)
                c1 = self.mutation(c1, bounds)
                c2 = self.mutation(c2, bounds)
                
                offspring.extend([c1, c2])
            
            offspring = np.array(offspring[:self.pop_size])
            
            # 부모와 자손 결합
            combined_pop = np.vstack([population, offspring])
            combined_obj = np.vstack([
                objectives,
                np.array([[func(ind) for func in objective_functions]
                         for ind in offspring])
            ])
            
            # 비지배 정렬
            fronts = self.fast_non_dominated_sort(combined_obj)
            
            # 새로운 집단 선택
            new_population = []
            new_objectives = []
            
            for front in fronts:
                if len(new_population) + len(front) <= self.pop_size:
                    new_population.extend([combined_pop[i] for i in front])
                    new_objectives.extend([combined_obj[i] for i in front])
                else:
                    # 혼잡도 거리로 선택
                    distances = self.crowding_distance(combined_obj, front)
                    remaining = self.pop_size - len(new_population)
                    selected_indices = np.argsort(distances)[-remaining:]
                    
                    new_population.extend([combined_pop[front[i]] for i in selected_indices])
                    new_objectives.extend([combined_obj[front[i]] for i in selected_indices])
                    break
            
            population = np.array(new_population)
            objectives = np.array(new_objectives)
            
            # 최고 프론트 저장
            if fronts:
                best_front_obj = [objectives[i] for i in fronts[0]]
                best_fronts.append(best_front_obj)
            
            if gen % 20 == 0:
                print(f"Generation {gen}: Front 0 size = {len(fronts[0])}")
        
        return population, objectives, best_fronts

print("5. 다목적 최적화 - NSGA-II")
print("-" * 50)

# ZDT1 테스트 함수 (유명한 다목적 최적화 벤치마크)
def zdt1_f1(x):
    return x[0]

def zdt1_f2(x):
    g = 1 + 9 * np.sum(x[1:]) / (len(x) - 1)
    h = 1 - np.sqrt(x[0] / g)
    return g * h

# NSGA-II 실행
n_var = 10
bounds = [(0, 1) for _ in range(n_var)]
objective_funcs = [zdt1_f1, zdt1_f2]

nsga2 = NSGAII(n_objectives=2, n_variables=n_var, pop_size=100, max_gen=100)
final_pop, final_obj, fronts_history = nsga2.evolve(objective_funcs, bounds)

# 파레토 프론티어 시각화
plt.figure(figsize=(12, 5))

plt.subplot(121)
plt.scatter(final_obj[:, 0], final_obj[:, 1], alpha=0.6)
plt.xlabel('Objective 1')
plt.ylabel('Objective 2')
plt.title('Final Pareto Front (NSGA-II)')
plt.grid(True)

# 진짜 파레토 프론티어 (ZDT1의 해석해)
x1_true = np.linspace(0, 1, 100)
f2_true = 1 - np.sqrt(x1_true)
plt.plot(x1_true, f2_true, 'r-', label='True Pareto Front')
plt.legend()

plt.subplot(122)
# 수렴 과정 시각화
generations = [0, 20, 40, 60, 80, 99]
colors = plt.cm.viridis(np.linspace(0, 1, len(generations)))

for i, gen in enumerate(generations):
    if gen < len(fronts_history) and len(fronts_history[gen]) > 0:
        front_obj = np.array(fronts_history[gen])
        plt.scatter(front_obj[:, 0], front_obj[:, 1], 
                   c=[colors[i]], alpha=0.6, s=20, 
                   label=f'Gen {gen}')

plt.xlabel('Objective 1')
plt.ylabel('Objective 2')
plt.title('Evolution of Pareto Front')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print(f"최종 집단 크기: {len(final_pop)}")
print(f"파레토 프론티어 해의 수: {len(final_obj)}")

print()

# ============================================================================
# 6. 메타휴리스틱 방법들
# ============================================================================

class MetaheuristicOptimizers:
    """메타휴리스틱 최적화 방법들"""
    
    def __init__(self):
        pass
    
    def particle_swarm_optimization(self, objective_func, bounds, n_particles=30, 
                                  max_iter=100, w=0.5, c1=1.5, c2=1.5):
        """
        입자 군집 최적화 (PSO)
        """
        n_dim = len(bounds)
        
        # 초기화
        particles = np.random.uniform([b[0] for b in bounds],
                                    [b[1] for b in bounds],
                                    (n_particles, n_dim))
        velocities = np.random.uniform(-1, 1, (n_particles, n_dim))
        
        # 개체 최선 위치
        personal_best = particles.copy()
        personal_best_fitness = np.array([objective_func(p) for p in particles])
        
        # 전역 최선 위치
        global_best_idx = np.argmin(personal_best_fitness)
        global_best = personal_best[global_best_idx].copy()
        global_best_fitness = personal_best_fitness[global_best_idx]
        
        fitness_history = [global_best_fitness]
        
        for iteration in range(max_iter):
            for i in range(n_particles):
                # 속도 업데이트
                r1, r2 = np.random.rand(2)
                velocities[i] = (w * velocities[i] + 
                               c1 * r1 * (personal_best[i] - particles[i]) +
                               c2 * r2 * (global_best - particles[i]))
                
                # 위치 업데이트
                particles[i] += velocities[i]
                
                # 경계 처리
                for j in range(n_dim):
                    particles[i][j] = np.clip(particles[i][j], bounds[j][0], bounds[j][1])
                
                # 적합도 평가
                fitness = objective_func(particles[i])
                
                # 개체 최선 업데이트
                if fitness < personal_best_fitness[i]:
                    personal_best[i] = particles[i].copy()
                    personal_best_fitness[i] = fitness
                    
                    # 전역 최선 업데이트
                    if fitness < global_best_fitness:
                        global_best = particles[i].copy()
                        global_best_fitness = fitness
            
            fitness_history.append(global_best_fitness)
            
            if iteration % 20 == 0:
                print(f"PSO Iteration {iteration}: Best fitness = {global_best_fitness:.6f}")
        
        return global_best, global_best_fitness, fitness_history
    
    def simulated_annealing(self, objective_func, bounds, x_init=None, 
                          T_init=100, alpha=0.95, max_iter=1000):
        """시뮬레이티드 어닐링"""
        n_dim = len(bounds)
        
        if x_init is None:
            x_current = np.random.uniform([b[0] for b in bounds],
                                        [b[1] for b in bounds])
        else:
            x_current = x_init.copy()
        
        f_current = objective_func(x_current)
        
        x_best = x_current.copy()
        f_best = f_current
        
        T = T_init
        fitness_history = [f_best]
        
        for iteration in range(max_iter):
            # 이웃 해 생성
            x_new = x_current + np.random.normal(0, 0.1, n_dim)
            
            # 경계 처리
            for i in range(n_dim):
                x_new[i] = np.clip(x_new[i], bounds[i][0], bounds[i][1])
            
            f_new = objective_func(x_new)
            
            # 수용 판정
            delta_f = f_new - f_current
            if delta_f < 0 or np.random.rand() < np.exp(-delta_f / T):
                x_current = x_new
                f_current = f_new
                
                # 최선해 업데이트
                if f_new < f_best:
                    x_best = x_new.copy()
                    f_best = f_new
            
            # 온도 감소
            T *= alpha
            fitness_history.append(f_best)
            
            if iteration % 200 == 0:
                print(f"SA Iteration {iteration}: Best fitness = {f_best:.6f}, T = {T:.4f}")
        
        return x_best, f_best, fitness_history
    
    def differential_evolution(self, objective_func, bounds, pop_size=50, 
                             F=0.8, CR=0.9, max_iter=100):
        """차분 진화 (Differential Evolution)"""
        n_dim = len(bounds)
        
        # 초기 집단
        population = np.random.uniform([b[0] for b in bounds],
                                     [b[1] for b in bounds],
                                     (pop_size, n_dim))
        
        fitness = np.array([objective_func(ind) for ind in population])
        
        best_idx = np.argmin(fitness)
        best_solution = population[best_idx].copy()
        best_fitness = fitness[best_idx]
        
        fitness_history = [best_fitness]
        
        for generation in range(max_iter):
            for i in range(pop_size):
                # 변이: 세 개의 서로 다른 개체 선택
                indices = list(range(pop_size))
                indices.remove(i)
                a, b, c = np.random.choice(indices, 3, replace=False)
                
                # 변이 벡터 생성
                mutant = population[a] + F * (population[b] - population[c])
                
                # 경계 처리
                for j in range(n_dim):
                    mutant[j] = np.clip(mutant[j], bounds[j][0], bounds[j][1])
                
                # 교차
                trial = population[i].copy()
                cross_points = np.random.rand(n_dim) < CR
                if not np.any(cross_points):
                    cross_points[np.random.randint(n_dim)] = True
                trial[cross_points] = mutant[cross_points]
                
                # 선택
                trial_fitness = objective_func(trial)
                if trial_fitness < fitness[i]:
                    population[i] = trial
                    fitness[i] = trial_fitness
                    
                    if trial_fitness < best_fitness:
                        best_solution = trial.copy()
                        best_fitness = trial_fitness
            
            fitness_history.append(best_fitness)
            
            if generation % 20 == 0:
                print(f"DE Generation {generation}: Best fitness = {best_fitness:.6f}")
        
        return best_solution, best_fitness, fitness_history

print("6. 메타휴리스틱 방법들")
print("-" * 50)

# Rastrigin 함수 테스트 (유명한 최적화 벤치마크)
def rastrigin(x):
    A = 10
    n = len(x)
    return A * n + sum(xi**2 - A * np.cos(2 * np.pi * xi) for xi in x)

# 테스트 설정
n_dim = 5
bounds = [(-5.12, 5.12) for _ in range(n_dim)]

meta_opt = MetaheuristicOptimizers()

# PSO 실행
print("Particle Swarm Optimization:")
x_pso, f_pso, hist_pso = meta_opt.particle_swarm_optimization(
    rastrigin, bounds, n_particles=30, max_iter=100
)

print(f"PSO 결과: f = {f_pso:.6f}")
print(f"PSO 해: {x_pso}")
print()

# Simulated Annealing 실행
print("Simulated Annealing:")
x_sa, f_sa, hist_sa = meta_opt.simulated_annealing(
    rastrigin, bounds, T_init=100, max_iter=1000
)

print(f"SA 결과: f = {f_sa:.6f}")
print(f"SA 해: {x_sa}")
print()

# Differential Evolution 실행
print("Differential Evolution:")
x_de, f_de, hist_de = meta_opt.differential_evolution(
    rastrigin, bounds, pop_size=50, max_iter=100
)

print(f"DE 결과: f = {f_de:.6f}")
print(f"DE 해: {x_de}")

# 수렴 비교 시각화
plt.figure(figsize=(12, 4))

plt.subplot(131)
plt.semilogy(hist_pso)
plt.title('PSO Convergence')
plt.xlabel('Iteration')
plt.ylabel('Best Fitness')
plt.grid(True)

plt.subplot(132)
plt.semilogy(hist_sa)
plt.title('SA Convergence')
plt.xlabel('Iteration')
plt.ylabel('Best Fitness')
plt.grid(True)

plt.subplot(133)
plt.semilogy(hist_de)
plt.title('DE Convergence')
plt.xlabel('Generation')
plt.ylabel('Best Fitness')
plt.grid(True)

plt.tight_layout()
plt.show()

print(f"\n최종 결과 비교:")
print(f"PSO: {f_pso:.6f}")
print(f"SA:  {f_sa:.6f}")
print(f"DE:  {f_de:.6f}")
print(f"이론적 최적값: 0.0 (x = [0, 0, 0, 0, 0])")

print()

# ============================================================================
# 7. 실시간 최적화 - MPC 예제
# ============================================================================

class ModelPredictiveController:
    """
    모델 예측 제어 (MPC)
    실시간 최적화의 대표적 응용
    """
    
    def __init__(self, A, B, Q, R, N):
        """
        선형 시스템: x_{k+1} = Ax_k + Bu_k
        비용함수: Σ(x_k^T Q x_k + u_k^T R u_k)
        
        N: 예측 구간
        """
        self.A = A
        self.B = B
        self.Q = Q
        self.R = R
        self.N = N
        
        self.n_states = A.shape[0]
        self.n_inputs = B.shape[1]
    
    def solve_mpc(self, x0, x_ref=None, u_min=None, u_max=None):
        """MPC 최적화 문제 해결"""
        if x_ref is None:
            x_ref = np.zeros(self.n_states)
        
        # 결정 변수: [u_0, u_1, ..., u_{N-1}]
        n_vars = self.n_inputs * self.N
        
        def objective(u_seq):
            u_seq = u_seq.reshape(self.N, self.n_inputs)
            
            cost = 0
            x = x0.copy()
            
            for k in range(self.N):
                # 상태 비용
                x_error = x - x_ref
                cost += x_error.T @ self.Q @ x_error
                
                # 입력 비용
                cost += u_seq[k].T @ self.R @ u_seq[k]
                
                # 시스템 업데이트
                x = self.A @ x + self.B @ u_seq[k]
            
            # 종단 비용
            x_error = x - x_ref
            cost += x_error.T @ self.Q @ x_error
            
            return cost
        
        # 제약조건
        constraints = []
        
        if u_min is not None and u_max is not None:
            bounds = [(u_min[i], u_max[i]) for _ in range(self.N) 
                     for i in range(self.n_inputs)]
        else:
            bounds = None
        
        # 초기 추정
        u0 = np.zeros(n_vars)
        
        # 최적화 실행
        result = minimize(objective, u0, method='SLSQP', bounds=bounds)
        
        optimal_u_seq = result.x.reshape(self.N, self.n_inputs)
        return optimal_u_seq[0]  # 첫 번째 제어 입력만 반환 (MPC 원리)

print("7. 실시간 최적화 - MPC 예제")
print("-" * 50)

# 2차원 시스템 예제 (더블 적분기)
A = np.array([[1, 1], [0, 1]])  # 위치, 속도
B = np.array([[0.5], [1]])      # 가속도 입력
Q = np.eye(2)                   # 상태 가중치
R = np.array([[0.1]])           # 입력 가중치
N = 10                          # 예측 구간

mpc = ModelPredictiveController(A, B, Q, R, N)

# 시뮬레이션
T_sim = 50
x = np.array([5.0, 0.0])  # 초기 상태 [위치, 속도]
x_ref = np.array([0.0, 0.0])  # 목표: 원점에서 정지

# 제어 입력 제한
u_min = np.array([-2.0])
u_max = np.array([2.0])

# 시뮬레이션 결과 저장
states = [x.copy()]
controls = []

print("MPC 시뮬레이션 시작...")
for t in range(T_sim):
    # MPC 해결
    u_opt = mpc.solve_mpc(x, x_ref, u_min, u_max)
    controls.append(u_opt[0])
    
    # 시스템 업데이트
    x = A @ x + B @ u_opt
    states.append(x.copy())
    
    if t % 10 == 0:
        print(f"Time {t}: position = {x[0]:.3f}, velocity = {x[1]:.3f}, control = {u_opt[0]:.3f}")

# 결과 시각화
states = np.array(states)
controls = np.array(controls)

plt.figure(figsize=(12, 8))

plt.subplot(221)
plt.plot(states[:, 0])
plt.title('Position')
plt.xlabel('Time')
plt.grid(True)

plt.subplot(222)
plt.plot(states[:, 1])
plt.title('Velocity')
plt.xlabel('Time')
plt.grid(True)

plt.subplot(223)
plt.plot(controls)
plt.title('Control Input (Acceleration)')
plt.xlabel('Time')
plt.ylabel('Control')
plt.grid(True)

plt.subplot(224)
plt.plot(states[:, 0], states[:, 1])
plt.title('Phase Portrait')
plt.xlabel('Position')
plt.ylabel('Velocity')
plt.plot(0, 0, 'ro', markersize=8, label='Target')
plt.plot(states[0, 0], states[0, 1], 'go', markersize=8, label='Start')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

print(f"최종 위치: {states[-1, 0]:.4f}")
print(f"최종 속도: {states[-1, 1]:.4f}")

print("\n" + "="*60)
print("Day 27 제약 최적화 고급 알고리즘 완료!")
print("="*60)
print("\n구현된 고급 알고리즘들:")
print("1. ADMM - 분해 가능한 볼록 최적화")
print("2. 분산 최적화 - 합의 기반 알고리즘")
print("3. 온라인 최적화 - 순차적 의사결정")
print("4. 강건 최적화 - 불확실성 하에서의 최적화")
print("5. NSGA-II - 다목적 최적화")
print("6. 메타휴리스틱 - PSO, SA, DE")
print("7. 실시간 최적화 - MPC")
print("\n이제 현대 최적화의 모든 고급 기법을 마스터했습니다!")