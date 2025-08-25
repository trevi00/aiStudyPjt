"""
Day 81: 엔트로피와 발산 구현
Entropy and Divergences Implementation

다양한 엔트로피 측도와 발산들을 Python으로 구현하고 분석합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize, integrate, stats, special
from scipy.spatial.distance import pdist, squareform
import seaborn as sns
from typing import Callable, Tuple, Optional, List, Dict
import warnings
warnings.filterwarnings('ignore')

class EntropyMeasures:
    """다양한 엔트로피 측도들"""
    
    @staticmethod
    def shannon_entropy(p: np.ndarray, base: float = 2) -> float:
        """샤논 엔트로피"""
        p = np.array(p)
        p = p[p > 0]  # 0인 확률 제거
        return -np.sum(p * np.log(p) / np.log(base))
    
    @staticmethod
    def renyi_entropy(p: np.ndarray, alpha: float, base: float = 2) -> float:
        """레니 엔트로피"""
        if alpha == 1:
            return EntropyMeasures.shannon_entropy(p, base)
        
        p = np.array(p)
        p = p[p > 0]
        
        if alpha == 0:
            return np.log(len(p)) / np.log(base)  # 하틀리 엔트로피
        elif alpha == np.inf:
            return -np.log(np.max(p)) / np.log(base)  # 최소 엔트로피
        else:
            return (1 / (1 - alpha)) * np.log(np.sum(p**alpha)) / np.log(base)
    
    @staticmethod
    def tsallis_entropy(p: np.ndarray, q: float) -> float:
        """츠알리스 엔트로피"""
        if q == 1:
            return EntropyMeasures.shannon_entropy(p, base=np.e)
        
        p = np.array(p)
        return (1 / (q - 1)) * (1 - np.sum(p**q))
    
    @staticmethod
    def cross_entropy(p: np.ndarray, q: np.ndarray, base: float = 2) -> float:
        """교차 엔트로피"""
        p, q = np.array(p), np.array(q)
        mask = (p > 0) & (q > 0)
        return -np.sum(p[mask] * np.log(q[mask]) / np.log(base))
    
    @staticmethod
    def mutual_information(joint_p: np.ndarray) -> float:
        """상호 정보"""
        # 주변 확률 계산
        p_x = np.sum(joint_p, axis=1)
        p_y = np.sum(joint_p, axis=0)
        
        # 독립 분포
        independent = np.outer(p_x, p_y)
        
        # KL 발산으로 상호 정보 계산
        return DivergenceMeasures.kl_divergence(joint_p, independent)

class DivergenceMeasures:
    """다양한 발산 측도들"""
    
    @staticmethod
    def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
        """KL 발산"""
        p, q = np.array(p), np.array(q)
        mask = (p > 0) & (q > 0)
        p_masked, q_masked = p[mask], q[mask]
        
        # p > 0이지만 q = 0인 경우 무한대
        if np.any((p > 0) & (q == 0)):
            return np.inf
        
        return np.sum(p_masked * np.log(p_masked / q_masked))
    
    @staticmethod
    def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
        """젠슨-샤논 발산"""
        p, q = np.array(p), np.array(q)
        m = (p + q) / 2
        return 0.5 * (DivergenceMeasures.kl_divergence(p, m) + 
                     DivergenceMeasures.kl_divergence(q, m))
    
    @staticmethod
    def hellinger_distance(p: np.ndarray, q: np.ndarray) -> float:
        """헬링거 거리"""
        p, q = np.array(p), np.array(q)
        return (1/np.sqrt(2)) * np.sqrt(np.sum((np.sqrt(p) - np.sqrt(q))**2))
    
    @staticmethod
    def chi_squared_divergence(p: np.ndarray, q: np.ndarray) -> float:
        """피어슨 χ² 발산"""
        p, q = np.array(p), np.array(q)
        mask = q > 0
        return np.sum((p[mask] - q[mask])**2 / q[mask])
    
    @staticmethod
    def f_divergence(p: np.ndarray, q: np.ndarray, f_func: Callable) -> float:
        """일반적인 f-발산"""
        p, q = np.array(p), np.array(q)
        mask = q > 0
        ratios = p[mask] / q[mask]
        return np.sum(q[mask] * f_func(ratios))
    
    @staticmethod
    def alpha_divergence(p: np.ndarray, q: np.ndarray, alpha: float) -> float:
        """α-발산"""
        if alpha == 1:
            return DivergenceMeasures.kl_divergence(p, q)
        elif alpha == -1:
            return DivergenceMeasures.kl_divergence(q, p)
        
        p, q = np.array(p), np.array(q)
        
        if alpha == 0:
            return 2 * (1 - np.sum(np.sqrt(p * q)))  # 헬링거 발산
        
        integral = np.sum(p**((1+alpha)/2) * q**((1-alpha)/2))
        return (4 / (1 - alpha**2)) * (1 - integral)
    
    @staticmethod
    def beta_divergence(p: np.ndarray, q: np.ndarray, beta: float) -> float:
        """β-발산"""
        p, q = np.array(p), np.array(q)
        
        if beta == 0:
            return DivergenceMeasures.kl_divergence(p, q)
        elif beta == 1:
            return DivergenceMeasures.chi_squared_divergence(p, q)
        
        term1 = np.sum(p**(beta + 1))
        term2 = beta * np.sum(q**(beta + 1))
        term3 = (beta + 1) * np.sum(p * q**beta)
        
        return (1 / (beta * (beta + 1))) * (term1 + term2 - term3)

class MaxEntropyPrinciple:
    """최대 엔트로피 원리"""
    
    def __init__(self, constraint_functions: List[Callable], 
                 constraint_values: List[float]):
        self.constraint_functions = constraint_functions
        self.constraint_values = constraint_values
    
    def objective(self, lambdas: np.ndarray, support: np.ndarray) -> float:
        """목적함수 (음의 로그우도)"""
        # 지수족 분포 구성
        log_unnormalized = np.sum([lam * f(support) 
                                  for lam, f in zip(lambdas, self.constraint_functions)], axis=0)
        
        # 정규화 상수
        log_Z = special.logsumexp(log_unnormalized)
        
        # 음의 로그우도 (엔트로피의 음수)
        p = np.exp(log_unnormalized - log_Z)
        return -EntropyMeasures.shannon_entropy(p, base=np.e)
    
    def constraint_violation(self, lambdas: np.ndarray, support: np.ndarray) -> np.ndarray:
        """제약 조건 위반"""
        # 현재 분포
        log_unnormalized = np.sum([lam * f(support) 
                                  for lam, f in zip(lambdas, self.constraint_functions)], axis=0)
        log_Z = special.logsumexp(log_unnormalized)
        p = np.exp(log_unnormalized - log_Z)
        
        # 현재 모멘트
        current_moments = [np.sum(p * f(support)) for f in self.constraint_functions]
        
        return np.array(current_moments) - np.array(self.constraint_values)
    
    def solve(self, support: np.ndarray, initial_lambdas: Optional[np.ndarray] = None) -> Dict:
        """최대 엔트로피 분포 구하기"""
        if initial_lambdas is None:
            initial_lambdas = np.zeros(len(self.constraint_functions))
        
        # 제약 조건을 만족하는 라그랑주 승수 찾기
        def constraint_func(lambdas):
            return self.constraint_violation(lambdas, support)
        
        result = optimize.root(constraint_func, initial_lambdas, method='hybr')
        
        if result.success:
            optimal_lambdas = result.x
            
            # 최적 분포 계산
            log_unnormalized = np.sum([lam * f(support) 
                                      for lam, f in zip(optimal_lambdas, self.constraint_functions)], axis=0)
            log_Z = special.logsumexp(log_unnormalized)
            optimal_p = np.exp(log_unnormalized - log_Z)
            
            return {
                'success': True,
                'lambdas': optimal_lambdas,
                'distribution': optimal_p,
                'entropy': EntropyMeasures.shannon_entropy(optimal_p, base=np.e),
                'log_partition': log_Z
            }
        else:
            return {'success': False, 'message': result.message}

class SinkhornAlgorithm:
    """Sinkhorn 알고리즘 (엔트로피 정규화된 최적 수송)"""
    
    def __init__(self, cost_matrix: np.ndarray, reg_param: float = 0.1):
        self.C = cost_matrix
        self.reg = reg_param
        self.K = np.exp(-cost_matrix / reg_param)
    
    def solve(self, mu: np.ndarray, nu: np.ndarray, 
             max_iter: int = 1000, tol: float = 1e-6) -> Dict:
        """Sinkhorn 반복으로 최적 수송 계획 구하기"""
        m, n = self.K.shape
        u = np.ones(m) / m
        v = np.ones(n) / n
        
        history = {'dual_gap': [], 'primal_objective': []}
        
        for iteration in range(max_iter):
            u_prev = u.copy()
            
            # Sinkhorn 업데이트
            v = nu / (self.K.T @ u)
            u = mu / (self.K @ v)
            
            # 수렴 체크
            err = np.linalg.norm(u - u_prev)
            if err < tol:
                break
            
            # 목적함수 계산
            P = np.diag(u) @ self.K @ np.diag(v)
            primal_obj = np.sum(P * self.C) + self.reg * np.sum(P * np.log(P + 1e-16))
            
            # 쌍대 간격
            dual_obj = np.sum(mu * np.log(u + 1e-16)) + np.sum(nu * np.log(v + 1e-16))
            dual_gap = primal_obj - dual_obj
            
            history['dual_gap'].append(dual_gap)
            history['primal_objective'].append(primal_obj)
        
        # 최종 수송 계획
        optimal_P = np.diag(u) @ self.K @ np.diag(v)
        
        return {
            'transport_plan': optimal_P,
            'dual_variables': (u, v),
            'iterations': iteration + 1,
            'converged': iteration < max_iter - 1,
            'history': history,
            'objective': np.sum(optimal_P * self.C)
        }

class InformationBottleneck:
    """정보 병목 이론"""
    
    def __init__(self, joint_xy: np.ndarray):
        self.p_xy = joint_xy
        self.p_x = np.sum(joint_xy, axis=1)
        self.p_y = np.sum(joint_xy, axis=0)
        
    def mutual_information_xy(self) -> float:
        """X와 Y 사이의 상호 정보"""
        independent = np.outer(self.p_x, self.p_y)
        return DivergenceMeasures.kl_divergence(self.p_xy, independent)
    
    def information_bottleneck_objective(self, p_z_given_x: np.ndarray, 
                                       beta: float) -> Tuple[float, float, float]:
        """정보 병목 목적함수"""
        # Z의 주변 분포
        p_z = self.p_x @ p_z_given_x
        
        # I(X; Z) 계산
        I_XZ = 0
        for x in range(len(self.p_x)):
            if self.p_x[x] > 0:
                I_XZ += self.p_x[x] * DivergenceMeasures.kl_divergence(
                    p_z_given_x[x], p_z)
        
        # I(Y; Z) 계산
        # p(y|z) 계산
        p_y_given_z = np.zeros((len(p_z), len(self.p_y)))
        for z in range(len(p_z)):
            if p_z[z] > 0:
                for y in range(len(self.p_y)):
                    p_y_given_z[z, y] = np.sum(self.p_xy[:, y] * p_z_given_x[:, z]) / p_z[z]
        
        I_YZ = 0
        for z in range(len(p_z)):
            if p_z[z] > 0:
                I_YZ += p_z[z] * DivergenceMeasures.kl_divergence(
                    p_y_given_z[z], self.p_y)
        
        # 목적함수
        objective = I_XZ - beta * I_YZ
        
        return objective, I_XZ, I_YZ
    
    def solve_ib(self, n_clusters: int, beta: float, 
                max_iter: int = 100, tol: float = 1e-6) -> Dict:
        """정보 병목 문제 해결"""
        # 초기화: 랜덤 클러스터링
        p_z_given_x = np.random.dirichlet(np.ones(n_clusters), len(self.p_x))
        
        history = {'objective': [], 'I_XZ': [], 'I_YZ': []}
        
        for iteration in range(max_iter):
            # E-step: p(z|x) 업데이트 (블라저 알고리즘)
            p_z = self.p_x @ p_z_given_x
            
            # p(y|z) 계산
            p_y_given_z = np.zeros((n_clusters, len(self.p_y)))
            for z in range(n_clusters):
                if p_z[z] > 0:
                    for y in range(len(self.p_y)):
                        p_y_given_z[z, y] = np.sum(self.p_xy[:, y] * p_z_given_x[:, z]) / p_z[z]
            
            # M-step: p(z|x) 업데이트
            p_z_given_x_new = np.zeros_like(p_z_given_x)
            
            for x in range(len(self.p_x)):
                for z in range(n_clusters):
                    # 정보 이론적 업데이트 규칙
                    if p_z[z] > 0:
                        kl_term = DivergenceMeasures.kl_divergence(
                            p_y_given_z[z], self.p_y)
                        p_z_given_x_new[x, z] = p_z[z] * np.exp(beta * kl_term)
                
                # 정규화
                if np.sum(p_z_given_x_new[x]) > 0:
                    p_z_given_x_new[x] /= np.sum(p_z_given_x_new[x])
                else:
                    p_z_given_x_new[x] = np.ones(n_clusters) / n_clusters
            
            # 수렴 체크
            change = np.linalg.norm(p_z_given_x_new - p_z_given_x)
            p_z_given_x = p_z_given_x_new
            
            # 목적함수 계산
            obj, I_XZ, I_YZ = self.information_bottleneck_objective(p_z_given_x, beta)
            history['objective'].append(obj)
            history['I_XZ'].append(I_XZ)
            history['I_YZ'].append(I_YZ)
            
            if change < tol:
                break
        
        return {
            'p_z_given_x': p_z_given_x,
            'iterations': iteration + 1,
            'history': history,
            'final_objective': obj,
            'I_XZ': I_XZ,
            'I_YZ': I_YZ
        }

def demonstrate_entropy_measures():
    """다양한 엔트로피 측도 시연"""
    print("=== 엔트로피 측도 비교 ===")
    
    # 다양한 확률분포들
    distributions = {
        'uniform': np.ones(8) / 8,
        'peaked': np.array([0.7, 0.1, 0.05, 0.05, 0.05, 0.025, 0.025, 0.0]),
        'bimodal': np.array([0.4, 0.05, 0.05, 0.0, 0.0, 0.05, 0.05, 0.4])
    }
    
    # α 값들
    alphas = np.linspace(0.1, 5.0, 50)
    
    plt.figure(figsize=(15, 10))
    
    # 레니 엔트로피
    plt.subplot(2, 3, 1)
    for name, dist in distributions.items():
        renyi_values = [EntropyMeasures.renyi_entropy(dist, alpha) for alpha in alphas]
        plt.plot(alphas, renyi_values, label=name, linewidth=2)
    
    plt.xlabel('α')
    plt.ylabel('Rényi Entropy')
    plt.title('Rényi Entropy vs α')
    plt.legend()
    plt.grid(True)
    
    # 츠알리스 엔트로피
    plt.subplot(2, 3, 2)
    q_values = np.linspace(0.1, 3.0, 50)
    
    for name, dist in distributions.items():
        tsallis_values = [EntropyMeasures.tsallis_entropy(dist, q) for q in q_values]
        plt.plot(q_values, tsallis_values, label=name, linewidth=2)
    
    plt.xlabel('q')
    plt.ylabel('Tsallis Entropy')
    plt.title('Tsallis Entropy vs q')
    plt.legend()
    plt.grid(True)
    
    # 엔트로피 비교
    plt.subplot(2, 3, 3)
    names = list(distributions.keys())
    shannon_entropies = [EntropyMeasures.shannon_entropy(dist) for dist in distributions.values()]
    renyi_2_entropies = [EntropyMeasures.renyi_entropy(dist, 2) for dist in distributions.values()]
    tsallis_2_entropies = [EntropyMeasures.tsallis_entropy(dist, 2) for dist in distributions.values()]
    
    x = np.arange(len(names))
    width = 0.25
    
    plt.bar(x - width, shannon_entropies, width, label='Shannon', alpha=0.8)
    plt.bar(x, renyi_2_entropies, width, label='Rényi (α=2)', alpha=0.8)
    plt.bar(x + width, tsallis_2_entropies, width, label='Tsallis (q=2)', alpha=0.8)
    
    plt.xlabel('Distribution')
    plt.ylabel('Entropy')
    plt.title('Entropy Comparison')
    plt.xticks(x, names)
    plt.legend()
    plt.grid(True)
    
    # 분포 시각화
    for i, (name, dist) in enumerate(distributions.items()):
        plt.subplot(2, 3, 4 + i)
        plt.bar(range(len(dist)), dist, alpha=0.7)
        plt.title(f'{name.capitalize()} Distribution')
        plt.xlabel('State')
        plt.ylabel('Probability')
        plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    # 수치 결과
    print("\n엔트로피 비교:")
    for name, dist in distributions.items():
        shannon = EntropyMeasures.shannon_entropy(dist)
        renyi_2 = EntropyMeasures.renyi_entropy(dist, 2)
        tsallis_2 = EntropyMeasures.tsallis_entropy(dist, 2)
        
        print(f"{name}:")
        print(f"  Shannon: {shannon:.4f}")
        print(f"  Rényi (α=2): {renyi_2:.4f}")
        print(f"  Tsallis (q=2): {tsallis_2:.4f}")
        print()

def demonstrate_divergence_measures():
    """다양한 발산 측도 시연"""
    print("\n=== 발산 측도 비교 ===")
    
    # 기준 분포
    p = np.array([0.5, 0.3, 0.2])
    
    # 비교 분포들 (점진적으로 변화)
    n_points = 50
    divergences = {
        'KL': [], 'JS': [], 'Hellinger': [], 'Chi-squared': [], 'Alpha_0.5': []
    }
    
    epsilons = np.linspace(0, 0.4, n_points)
    
    for eps in epsilons:
        # p에서 약간 변화된 분포
        q = p + eps * np.array([0.2, -0.1, -0.1])
        q = np.clip(q, 1e-10, 1)
        q = q / np.sum(q)  # 정규화
        
        divergences['KL'].append(DivergenceMeasures.kl_divergence(p, q))
        divergences['JS'].append(DivergenceMeasures.js_divergence(p, q))
        divergences['Hellinger'].append(DivergenceMeasures.hellinger_distance(p, q))
        divergences['Chi-squared'].append(DivergenceMeasures.chi_squared_divergence(p, q))
        divergences['Alpha_0.5'].append(DivergenceMeasures.alpha_divergence(p, q, 0.5))
    
    plt.figure(figsize=(15, 10))
    
    # 발산 비교
    plt.subplot(2, 3, 1)
    for name, values in divergences.items():
        plt.plot(epsilons, values, label=name, linewidth=2)
    
    plt.xlabel('Distribution Shift (ε)')
    plt.ylabel('Divergence')
    plt.title('Divergence Measures Comparison')
    plt.legend()
    plt.grid(True)
    
    # 로그 스케일
    plt.subplot(2, 3, 2)
    for name, values in divergences.items():
        plt.semilogy(epsilons, np.array(values) + 1e-10, label=name, linewidth=2)
    
    plt.xlabel('Distribution Shift (ε)')
    plt.ylabel('Divergence (log scale)')
    plt.title('Divergence Measures (Log Scale)')
    plt.legend()
    plt.grid(True)
    
    # α-발산 vs α
    plt.subplot(2, 3, 3)
    alphas = np.linspace(-2, 2, 50)
    q_fixed = p + 0.1 * np.array([0.2, -0.1, -0.1])
    q_fixed = q_fixed / np.sum(q_fixed)
    
    alpha_div_values = []
    for alpha in alphas:
        try:
            div = DivergenceMeasures.alpha_divergence(p, q_fixed, alpha)
            alpha_div_values.append(div)
        except:
            alpha_div_values.append(np.nan)
    
    plt.plot(alphas, alpha_div_values, 'b-', linewidth=2)
    plt.axvline(x=1, color='red', linestyle='--', label='KL divergence')
    plt.axvline(x=-1, color='green', linestyle='--', label='Reverse KL')
    plt.axvline(x=0, color='orange', linestyle='--', label='Hellinger')
    plt.xlabel('α')
    plt.ylabel('α-Divergence')
    plt.title('α-Divergence vs α')
    plt.legend()
    plt.grid(True)
    
    # f-발산 예시들
    plt.subplot(2, 3, 4)
    
    # 다양한 f 함수들
    def f_kl(t): return t * np.log(t + 1e-10)
    def f_chi2(t): return (t - 1)**2
    def f_hellinger(t): return (np.sqrt(t) - 1)**2
    def f_tv(t): return 0.5 * np.abs(t - 1)  # Total variation
    
    f_functions = {
        'KL': f_kl,
        'Chi-squared': f_chi2,
        'Hellinger': f_hellinger,
        'Total Variation': f_tv
    }
    
    t_values = np.linspace(0.1, 3, 100)
    
    for name, f_func in f_functions.items():
        f_values = [f_func(t) for t in t_values]
        plt.plot(t_values, f_values, label=name, linewidth=2)
    
    plt.xlabel('t = p/q')
    plt.ylabel('f(t)')
    plt.title('f-Functions for f-Divergences')
    plt.legend()
    plt.grid(True)
    
    # 발산의 삼각형 부등식 체크
    plt.subplot(2, 3, 5)
    
    # 세 분포
    p1 = np.array([0.6, 0.3, 0.1])
    p2 = np.array([0.4, 0.4, 0.2])
    p3 = np.array([0.2, 0.5, 0.3])
    
    # 다양한 발산에 대해 삼각 부등식 테스트
    measures = ['KL', 'JS', 'Hellinger']
    triangle_test = []
    
    for measure in measures:
        if measure == 'KL':
            d12 = DivergenceMeasures.kl_divergence(p1, p2)
            d23 = DivergenceMeasures.kl_divergence(p2, p3)
            d13 = DivergenceMeasures.kl_divergence(p1, p3)
        elif measure == 'JS':
            d12 = DivergenceMeasures.js_divergence(p1, p2)
            d23 = DivergenceMeasures.js_divergence(p2, p3)
            d13 = DivergenceMeasures.js_divergence(p1, p3)
        elif measure == 'Hellinger':
            d12 = DivergenceMeasures.hellinger_distance(p1, p2)
            d23 = DivergenceMeasures.hellinger_distance(p2, p3)
            d13 = DivergenceMeasures.hellinger_distance(p1, p3)
        
        triangle_violation = d13 - (d12 + d23)
        triangle_test.append(triangle_violation)
    
    plt.bar(measures, triangle_test, alpha=0.7)
    plt.axhline(y=0, color='red', linestyle='--')
    plt.xlabel('Divergence Measure')
    plt.ylabel('Triangle Inequality Violation')
    plt.title('Triangle Inequality Test')
    plt.grid(True)
    
    # 대칭성 테스트
    plt.subplot(2, 3, 6)
    
    symmetry_test = []
    for measure in measures:
        if measure == 'KL':
            d_forward = DivergenceMeasures.kl_divergence(p1, p2)
            d_backward = DivergenceMeasures.kl_divergence(p2, p1)
        elif measure == 'JS':
            d_forward = DivergenceMeasures.js_divergence(p1, p2)
            d_backward = DivergenceMeasures.js_divergence(p2, p1)
        elif measure == 'Hellinger':
            d_forward = DivergenceMeasures.hellinger_distance(p1, p2)
            d_backward = DivergenceMeasures.hellinger_distance(p2, p1)
        
        asymmetry = abs(d_forward - d_backward)
        symmetry_test.append(asymmetry)
    
    plt.bar(measures, symmetry_test, alpha=0.7, color='orange')
    plt.xlabel('Divergence Measure')
    plt.ylabel('Asymmetry |D(p||q) - D(q||p)|')
    plt.title('Symmetry Test')
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

def demonstrate_maximum_entropy():
    """최대 엔트로피 원리 시연"""
    print("\n=== 최대 엔트로피 원리 ===")
    
    # 예시: 주어진 평균을 갖는 최대 엔트로피 분포
    support = np.arange(0, 10)
    target_mean = 4.5
    
    # 제약 함수들
    def identity_func(x): return x
    
    constraint_functions = [identity_func]
    constraint_values = [target_mean]
    
    # 최대 엔트로피 문제 해결
    max_ent = MaxEntropyPrinciple(constraint_functions, constraint_values)
    result = max_ent.solve(support)
    
    plt.figure(figsize=(15, 8))
    
    if result['success']:
        # 최대 엔트로피 분포
        plt.subplot(2, 3, 1)
        plt.bar(support, result['distribution'], alpha=0.7, color='blue')
        plt.xlabel('Value')
        plt.ylabel('Probability')
        plt.title(f'Maximum Entropy Distribution\n(Mean = {target_mean})')
        plt.grid(True)
        
        # 비교: 균등분포와 다른 분포들
        plt.subplot(2, 3, 2)
        
        # 균등분포
        uniform_dist = np.ones(len(support)) / len(support)
        uniform_mean = np.sum(support * uniform_dist)
        
        # 기하분포 (근사)
        p_geom = 0.3
        geom_dist = [(1-p_geom)**k * p_geom for k in support]
        geom_dist = np.array(geom_dist)
        geom_dist = geom_dist / np.sum(geom_dist)
        geom_mean = np.sum(support * geom_dist)
        
        plt.bar(support - 0.2, result['distribution'], width=0.4, 
               alpha=0.7, label=f'MaxEnt (μ={target_mean})')
        plt.bar(support + 0.2, uniform_dist, width=0.4, 
               alpha=0.7, label=f'Uniform (μ={uniform_mean:.2f})')
        
        plt.xlabel('Value')
        plt.ylabel('Probability')
        plt.title('Distribution Comparison')
        plt.legend()
        plt.grid(True)
        
        # 엔트로피 비교
        plt.subplot(2, 3, 3)
        
        max_ent_entropy = result['entropy']
        uniform_entropy = EntropyMeasures.shannon_entropy(uniform_dist, base=np.e)
        geom_entropy = EntropyMeasures.shannon_entropy(geom_dist, base=np.e)
        
        distributions = ['MaxEnt', 'Uniform', 'Geometric']
        entropies = [max_ent_entropy, uniform_entropy, geom_entropy]
        
        plt.bar(distributions, entropies, alpha=0.7, 
               color=['blue', 'orange', 'green'])
        plt.ylabel('Entropy (nats)')
        plt.title('Entropy Comparison')
        plt.grid(True)
        
        # 라그랑주 승수 해석
        plt.subplot(2, 3, 4)
        lambdas = result['lambdas']
        
        plt.bar(range(len(lambdas)), lambdas, alpha=0.7)
        plt.xlabel('Constraint Index')
        plt.ylabel('Lagrange Multiplier')
        plt.title('Lagrange Multipliers')
        plt.grid(True)
        
        print(f"최대 엔트로피 분포 찾기 성공!")
        print(f"라그랑주 승수: {lambdas}")
        print(f"엔트로피: {max_ent_entropy:.4f}")
        print(f"실제 평균: {np.sum(support * result['distribution']):.4f}")
        print(f"목표 평균: {target_mean}")
        
    # 다중 제약 조건 예시
    plt.subplot(2, 3, 5)
    
    # 평균과 분산을 모두 제약
    target_mean = 5.0
    target_variance = 4.0
    
    def mean_func(x): return x
    def variance_func(x): return x**2
    
    constraint_functions_2 = [mean_func, variance_func]
    constraint_values_2 = [target_mean, target_variance + target_mean**2]
    
    max_ent_2 = MaxEntropyPrinciple(constraint_functions_2, constraint_values_2)
    result_2 = max_ent_2.solve(support)
    
    if result_2['success']:
        plt.bar(support, result_2['distribution'], alpha=0.7, color='red')
        plt.xlabel('Value')
        plt.ylabel('Probability')
        plt.title(f'MaxEnt with Mean & Variance\n(μ={target_mean}, σ²={target_variance})')
        plt.grid(True)
        
        actual_mean = np.sum(support * result_2['distribution'])
        actual_variance = np.sum((support - actual_mean)**2 * result_2['distribution'])
        
        print(f"\n다중 제약 조건:")
        print(f"실제 평균: {actual_mean:.4f} (목표: {target_mean})")
        print(f"실제 분산: {actual_variance:.4f} (목표: {target_variance})")
    
    # 연속 분포의 경우 (가우시안과 비교)
    plt.subplot(2, 3, 6)
    
    # 가우시안 분포는 주어진 평균과 분산에 대한 최대 엔트로피 분포
    x_continuous = np.linspace(-5, 15, 1000)
    gaussian_pdf = stats.norm.pdf(x_continuous, target_mean, np.sqrt(target_variance))
    
    plt.plot(x_continuous, gaussian_pdf, 'b-', linewidth=2, 
            label=f'Gaussian (MaxEnt for μ,σ²)')
    
    # 다른 분포들
    exponential_pdf = stats.expon.pdf(x_continuous, scale=1/0.2)
    plt.plot(x_continuous, exponential_pdf, 'r--', linewidth=2, 
            label='Exponential')
    
    plt.xlabel('Value')
    plt.ylabel('Probability Density')
    plt.title('Continuous Maximum Entropy')
    plt.legend()
    plt.grid(True)
    plt.xlim(0, 12)
    
    plt.tight_layout()
    plt.show()

def demonstrate_sinkhorn_algorithm():
    """Sinkhorn 알고리즘 시연"""
    print("\n=== Sinkhorn 알고리즘 (엔트로피 정규화된 최적 수송) ===")
    
    # 2D 격자에서의 수송 문제
    n = 20
    x = np.linspace(0, 1, n)
    y = np.linspace(0, 1, n)
    X, Y = np.meshgrid(x, y)
    
    # 소스 분포: 왼쪽 하단에 집중
    mu = np.zeros((n, n))
    mu[15:, :5] = 1
    mu = mu / np.sum(mu)
    mu = mu.flatten()
    
    # 타겟 분포: 오른쪽 상단에 집중
    nu = np.zeros((n, n))
    nu[:5, 15:] = 1
    nu = nu / np.sum(nu)
    nu = nu.flatten()
    
    # 비용 행렬 (유클리드 거리)
    positions = np.array([[i, j] for i in range(n) for j in range(n)])
    cost_matrix = squareform(pdist(positions))
    
    # 다양한 정규화 매개변수로 Sinkhorn 실행
    reg_params = [0.01, 0.05, 0.1, 0.5]
    
    plt.figure(figsize=(16, 12))
    
    for idx, reg in enumerate(reg_params):
        sinkhorn = SinkhornAlgorithm(cost_matrix, reg)
        result = sinkhorn.solve(mu, nu, max_iter=1000, tol=1e-8)
        
        # 수송 계획 시각화
        plt.subplot(3, 4, idx + 1)
        transport_plan = result['transport_plan'].reshape((n*n, n*n))
        
        # 주요 수송 흐름만 표시
        threshold = 0.001
        strong_flows = transport_plan > threshold
        
        source_positions = positions[np.any(strong_flows, axis=1)]
        target_positions = positions[np.any(strong_flows, axis=0)]
        
        # 소스와 타겟 분포 표시
        mu_2d = mu.reshape((n, n))
        nu_2d = nu.reshape((n, n))
        
        plt.imshow(mu_2d, extent=[0, 1, 0, 1], alpha=0.6, cmap='Reds')
        plt.imshow(nu_2d, extent=[0, 1, 0, 1], alpha=0.6, cmap='Blues')
        
        plt.title(f'Transport Plan (γ={reg})')
        plt.xlabel('X')
        plt.ylabel('Y')
        
        # 수렴 과정
        plt.subplot(3, 4, idx + 5)
        plt.plot(result['history']['primal_objective'], 'b-', linewidth=2)
        plt.xlabel('Iteration')
        plt.ylabel('Objective')
        plt.title(f'Convergence (γ={reg})')
        plt.grid(True)
        plt.yscale('log')
    
    # 정규화 매개변수의 영향 분석
    plt.subplot(3, 4, 9)
    
    reg_values = np.logspace(-3, 0, 20)
    objectives = []
    entropies = []
    
    for reg in reg_values:
        sinkhorn = SinkhornAlgorithm(cost_matrix, reg)
        result = sinkhorn.solve(mu, nu, max_iter=500, tol=1e-6)
        
        P = result['transport_plan']
        obj = np.sum(P * cost_matrix)  # 원래 목적함수
        entropy = -np.sum(P * np.log(P + 1e-16))  # 엔트로피
        
        objectives.append(obj)
        entropies.append(entropy)
    
    plt.plot(reg_values, objectives, 'b-', linewidth=2, label='Transport Cost')
    plt.xlabel('Regularization γ')
    plt.ylabel('Objective')
    plt.title('Regularization Effect')
    plt.legend()
    plt.grid(True)
    plt.xscale('log')
    
    plt.subplot(3, 4, 10)
    plt.plot(reg_values, entropies, 'r-', linewidth=2, label='Entropy')
    plt.xlabel('Regularization γ')
    plt.ylabel('Entropy')
    plt.title('Entropy vs Regularization')
    plt.legend()
    plt.grid(True)
    plt.xscale('log')
    
    # 파레토 프론티어
    plt.subplot(3, 4, 11)
    plt.scatter(objectives, entropies, c=reg_values, cmap='viridis', s=50)
    plt.colorbar(label='γ')
    plt.xlabel('Transport Cost')
    plt.ylabel('Entropy')
    plt.title('Cost-Entropy Tradeoff')
    plt.grid(True)
    
    # 계산 시간 비교
    plt.subplot(3, 4, 12)
    
    matrix_sizes = [10, 20, 30, 40, 50]
    computation_times = []
    
    import time
    
    for size in matrix_sizes:
        # 간단한 수송 문제 생성
        simple_mu = np.ones(size) / size
        simple_nu = np.ones(size) / size
        simple_cost = np.random.rand(size, size)
        
        sinkhorn_simple = SinkhornAlgorithm(simple_cost, 0.1)
        
        start_time = time.time()
        sinkhorn_simple.solve(simple_mu, simple_nu, max_iter=100)
        end_time = time.time()
        
        computation_times.append(end_time - start_time)
    
    plt.plot(matrix_sizes, computation_times, 'go-', linewidth=2)
    plt.xlabel('Matrix Size')
    plt.ylabel('Computation Time (s)')
    plt.title('Scalability')
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    print(f"Sinkhorn 알고리즘 실행 완료!")
    print(f"최종 정규화 매개변수 범위: {reg_params}")
    print(f"수렴 반복 횟수들: {[sinkhorn.solve(mu, nu)['iterations'] for sinkhorn in [SinkhornAlgorithm(cost_matrix, reg) for reg in reg_params]]}")

def demonstrate_information_bottleneck():
    """정보 병목 이론 시연"""
    print("\n=== 정보 병목 이론 ===")
    
    # 간단한 2D 분류 문제
    np.random.seed(42)
    
    # X: 4개 상태, Y: 2개 클래스
    # 클래스별로 다른 X 분포
    p_xy = np.array([
        [0.3, 0.1],  # X=0
        [0.2, 0.05], # X=1
        [0.05, 0.2], # X=2
        [0.05, 0.3]  # X=3
    ])
    
    ib = InformationBottleneck(p_xy)
    
    # 원래 상호 정보
    I_XY = ib.mutual_information_xy()
    print(f"I(X;Y) = {I_XY:.4f}")
    
    # 다양한 β 값과 클러스터 수에 대해 정보 병목 해결
    betas = [0.1, 0.5, 1.0, 2.0, 5.0]
    n_clusters = 2
    
    plt.figure(figsize=(15, 10))
    
    # 정보 평면에서의 궤적
    plt.subplot(2, 3, 1)
    
    for beta in betas:
        result = ib.solve_ib(n_clusters, beta, max_iter=50)
        
        if len(result['history']['I_XZ']) > 0:
            I_XZ_values = result['history']['I_XZ']
            I_YZ_values = result['history']['I_YZ']
            
            plt.plot(I_XZ_values, I_YZ_values, 'o-', 
                    label=f'β={beta}', alpha=0.7, linewidth=2)
    
    # 이론적 한계들
    plt.axhline(y=I_XY, color='red', linestyle='--', 
               label=f'I(X;Y)={I_XY:.3f}')
    plt.axvline(x=np.log(len(ib.p_x)), color='green', linestyle='--', 
               label=f'log|X|={np.log(len(ib.p_x)):.3f}')
    
    plt.xlabel('I(X;Z)')
    plt.ylabel('I(Y;Z)')
    plt.title('Information Plane')
    plt.legend()
    plt.grid(True)
    
    # β에 따른 최종 정보량 변화
    plt.subplot(2, 3, 2)
    
    beta_range = np.logspace(-1, 1, 20)
    final_I_XZ = []
    final_I_YZ = []
    
    for beta in beta_range:
        result = ib.solve_ib(n_clusters, beta, max_iter=50)
        final_I_XZ.append(result['I_XZ'])
        final_I_YZ.append(result['I_YZ'])
    
    plt.semilogx(beta_range, final_I_XZ, 'b-', linewidth=2, label='I(X;Z)')
    plt.semilogx(beta_range, final_I_YZ, 'r-', linewidth=2, label='I(Y;Z)')
    plt.axhline(y=I_XY, color='red', linestyle='--', alpha=0.5)
    
    plt.xlabel('β')
    plt.ylabel('Mutual Information')
    plt.title('Information vs β')
    plt.legend()
    plt.grid(True)
    
    # 클러스터링 결과 (β=1.0인 경우)
    plt.subplot(2, 3, 3)
    
    result_example = ib.solve_ib(n_clusters, 1.0, max_iter=100)
    p_z_given_x = result_example['p_z_given_x']
    
    # 히트맵으로 p(z|x) 표시
    im = plt.imshow(p_z_given_x.T, aspect='auto', cmap='viridis')
    plt.colorbar(im)
    plt.xlabel('X')
    plt.ylabel('Z')
    plt.title('p(Z|X) for β=1.0')
    
    # X와 Y의 관계
    plt.subplot(2, 3, 4)
    
    # 조건부 확률 p(y|x) 계산
    p_y_given_x = p_xy / np.sum(p_xy, axis=1, keepdims=True)
    
    im2 = plt.imshow(p_y_given_x.T, aspect='auto', cmap='RdBu')
    plt.colorbar(im2)
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title('p(Y|X) - Original')
    
    # 정보 병목 후 p(y|z) 계산
    plt.subplot(2, 3, 5)
    
    # p(z)와 p(y|z) 계산
    p_z = ib.p_x @ p_z_given_x
    p_y_given_z = np.zeros((n_clusters, len(ib.p_y)))
    
    for z in range(n_clusters):
        if p_z[z] > 0:
            for y in range(len(ib.p_y)):
                p_y_given_z[z, y] = np.sum(p_xy[:, y] * p_z_given_x[:, z]) / p_z[z]
    
    im3 = plt.imshow(p_y_given_z.T, aspect='auto', cmap='RdBu')
    plt.colorbar(im3)
    plt.xlabel('Z')
    plt.ylabel('Y')
    plt.title('p(Y|Z) - After Bottleneck')
    
    # 정보 손실 분석
    plt.subplot(2, 3, 6)
    
    # 다양한 클러스터 수에 대한 분석
    cluster_numbers = [1, 2, 3, 4]
    information_retention = []
    
    for n_clust in cluster_numbers:
        if n_clust <= len(ib.p_x):
            result = ib.solve_ib(n_clust, 1.0, max_iter=50)
            retention = result['I_YZ'] / I_XY if I_XY > 0 else 0
            information_retention.append(retention)
        else:
            information_retention.append(1.0)
    
    plt.plot(cluster_numbers, information_retention, 'bo-', linewidth=2)
    plt.axhline(y=1.0, color='red', linestyle='--', alpha=0.5)
    plt.xlabel('Number of Clusters')
    plt.ylabel('Information Retention I(Y;Z)/I(X;Y)')
    plt.title('Compression vs Retention')
    plt.grid(True)
    plt.ylim(0, 1.1)
    
    plt.tight_layout()
    plt.show()
    
    print(f"정보 병목 분석 완료!")
    print(f"원래 상호 정보 I(X;Y): {I_XY:.4f}")
    print(f"최종 I(X;Z): {result_example['I_XZ']:.4f}")
    print(f"최종 I(Y;Z): {result_example['I_YZ']:.4f}")
    print(f"정보 유지율: {result_example['I_YZ']/I_XY:.2%}")

def main():
    """메인 실행 함수"""
    print("Day 81: 엔트로피와 발산")
    print("=" * 50)
    
    # 엔트로피 측도 비교
    demonstrate_entropy_measures()
    
    # 발산 측도 비교
    demonstrate_divergence_measures()
    
    # 최대 엔트로피 원리
    demonstrate_maximum_entropy()
    
    # Sinkhorn 알고리즘
    demonstrate_sinkhorn_algorithm()
    
    # 정보 병목 이론
    demonstrate_information_bottleneck()
    
    print("\n엔트로피와 발산 학습 완료!")
    print("정보 이론적 측도들의 기하학적 성질을 이해했습니다.")

if __name__ == "__main__":
    main()