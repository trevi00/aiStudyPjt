"""
Day 57: 노름 공간과 바나흐 공간 (Norm Spaces and Banach Spaces)
Week 3: Functional Analysis and Optimization

바나흐 공간의 기본 구조, 연속 선형 범함수, 하안-바나흐 정리, 
균등유계원리, 약위상, 소볼레프 공간, 그리고 스펙트럼 이론을 구현합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import minimize, fsolve
from scipy.integrate import quad, dblquad, solve_ivp
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve, eigsh
from scipy.interpolate import BSpline, splrep, splev
import sympy as sp
from typing import Callable, Tuple, List, Optional, Dict, Any, Union
import warnings
warnings.filterwarnings('ignore')

class NormSpace:
    """노름 공간 클래스"""
    
    def __init__(self, norm_function: Callable, dimension: int, 
                 field: str = 'real', space_name: str = "X"):
        """
        노름 공간 초기화
        
        Args:
            norm_function: 노름 함수 ||x||
            dimension: 차원 (유한차원의 경우)
            field: 'real' 또는 'complex'
            space_name: 공간 이름
        """
        self.norm = norm_function
        self.dimension = dimension
        self.field = field
        self.name = space_name
        self.eps = 1e-10
    
    def distance(self, x: np.ndarray, y: np.ndarray) -> float:
        """거리 함수 d(x,y) = ||x-y||"""
        return self.norm(x - y)
    
    def open_ball(self, center: np.ndarray, radius: float, 
                  num_points: int = 1000) -> np.ndarray:
        """열린공 B(center, radius) 내부의 점들 생성"""
        if self.dimension <= 3:
            if self.dimension == 1:
                return np.linspace(center[0] - radius, center[0] + radius, num_points)
            elif self.dimension == 2:
                theta = np.linspace(0, 2*np.pi, num_points)
                r = np.random.uniform(0, radius, num_points)
                x = center[0] + r * np.cos(theta)
                y = center[1] + r * np.sin(theta)
                return np.column_stack([x, y])
            else:  # dimension == 3
                # 구면 좌표계 사용
                phi = np.random.uniform(0, 2*np.pi, num_points)
                theta = np.random.uniform(0, np.pi, num_points)
                r = np.random.uniform(0, radius, num_points)
                
                x = center[0] + r * np.sin(theta) * np.cos(phi)
                y = center[1] + r * np.sin(theta) * np.sin(phi)
                z = center[2] + r * np.cos(theta)
                return np.column_stack([x, y, z])
        else:
            # 고차원의 경우 무작위 샘플링
            points = []
            for _ in range(num_points):
                point = np.random.normal(0, 1, self.dimension)
                point = point / self.norm(point) * np.random.uniform(0, radius)
                points.append(center + point)
            return np.array(points)
    
    def is_cauchy_sequence(self, sequence: List[np.ndarray], tolerance: float = 1e-6) -> bool:
        """코시 수열인지 확인"""
        n = len(sequence)
        for i in range(n-1):
            for j in range(i+1, n):
                if self.distance(sequence[i], sequence[j]) > tolerance:
                    # 충분히 뒤쪽 항들만 확인
                    if i > n//2 and j > n//2:
                        return False
        return True
    
    def verify_norm_axioms(self, test_vectors: List[np.ndarray], 
                          test_scalars: List[float]) -> Dict[str, bool]:
        """노름 공리들 검증"""
        results = {}
        
        # 1. 양의 정부호성
        positive_definite = True
        for x in test_vectors:
            norm_x = self.norm(x)
            if norm_x < 0:
                positive_definite = False
                break
            if np.allclose(x, 0) and not np.isclose(norm_x, 0):
                positive_definite = False
                break
            if not np.allclose(x, 0) and np.isclose(norm_x, 0):
                positive_definite = False
                break
        
        results['positive_definite'] = positive_definite
        
        # 2. 동차성 ||αx|| = |α|||x||
        homogeneous = True
        for x in test_vectors[:3]:  # 몇 개만 테스트
            for alpha in test_scalars[:3]:
                scaled_x = alpha * x
                norm_scaled = self.norm(scaled_x)
                expected = abs(alpha) * self.norm(x)
                if not np.isclose(norm_scaled, expected, rtol=1e-10):
                    homogeneous = False
                    break
            if not homogeneous:
                break
        
        results['homogeneous'] = homogeneous
        
        # 3. 삼각부등식 ||x+y|| ≤ ||x|| + ||y||
        triangle_inequality = True
        for i, x in enumerate(test_vectors[:3]):
            for y in test_vectors[i+1:4]:
                norm_sum = self.norm(x + y)
                sum_norms = self.norm(x) + self.norm(y)
                if norm_sum > sum_norms + 1e-10:
                    triangle_inequality = False
                    break
            if not triangle_inequality:
                break
        
        results['triangle_inequality'] = triangle_inequality
        
        return results

class BanachSpace(NormSpace):
    """바나흐 공간 클래스 (완비 노름 공간)"""
    
    def __init__(self, norm_function: Callable, dimension: int,
                 convergence_test: Optional[Callable] = None,
                 field: str = 'real', space_name: str = "B"):
        super().__init__(norm_function, dimension, field, space_name)
        self.convergence_test = convergence_test
    
    def is_complete(self, test_sequences: List[List[np.ndarray]]) -> bool:
        """완비성 확인 (코시 수열이 수렴하는지)"""
        for sequence in test_sequences:
            if self.is_cauchy_sequence(sequence):
                # 수렴하는지 확인
                if not self._sequence_converges(sequence):
                    return False
        return True
    
    def _sequence_converges(self, sequence: List[np.ndarray]) -> bool:
        """수열이 수렴하는지 확인"""
        if len(sequence) < 3:
            return True
        
        # 마지막 몇 항들의 변화율 확인
        recent_terms = sequence[-5:] if len(sequence) >= 5 else sequence
        
        for i in range(len(recent_terms)-1):
            dist = self.distance(recent_terms[i], recent_terms[i+1])
            if dist > 1e-6:
                return False
        
        return True
    
    def completion(self, incomplete_space: NormSpace) -> 'BanachSpace':
        """노름 공간의 완비화"""
        # 완비화는 코시 수열들의 등가류로 구성
        # 여기서는 개념적 구현
        
        def completed_norm(equivalence_class):
            # 등가류의 대표원소의 노름
            representative = equivalence_class[0] if isinstance(equivalence_class, list) else equivalence_class
            return incomplete_space.norm(representative)
        
        return BanachSpace(
            completed_norm, 
            incomplete_space.dimension,
            space_name=f"Completion of {incomplete_space.name}"
        )

class LinearFunctional:
    """연속 선형 범함수 클래스"""
    
    def __init__(self, functional: Callable, domain_space: NormSpace):
        """
        선형 범함수 초기화
        
        Args:
            functional: 선형 범함수 f: X → K
            domain_space: 정의역 공간
        """
        self.f = functional
        self.domain = domain_space
        self._operator_norm = None
    
    def __call__(self, x: np.ndarray) -> Union[float, complex]:
        """범함수 계산"""
        return self.f(x)
    
    def is_linear(self, test_vectors: List[np.ndarray], 
                  test_scalars: List[float]) -> bool:
        """선형성 확인"""
        for x in test_vectors[:3]:
            for y in test_vectors[:3]:
                for alpha in test_scalars[:2]:
                    for beta in test_scalars[:2]:
                        # f(αx + βy) = αf(x) + βf(y)
                        lhs = self.f(alpha * x + beta * y)
                        rhs = alpha * self.f(x) + beta * self.f(y)
                        if not np.isclose(lhs, rhs, rtol=1e-10):
                            return False
        return True
    
    def is_continuous(self, test_sequences: List[List[np.ndarray]]) -> bool:
        """연속성 확인"""
        for sequence in test_sequences:
            if len(sequence) < 2:
                continue
            
            # x_n → x 일 때 f(x_n) → f(x) 인지 확인
            target = sequence[-1]
            for i in range(len(sequence)-1):
                x_n = sequence[i]
                if self.domain.distance(x_n, target) < 1e-6:
                    f_diff = abs(self.f(x_n) - self.f(target))
                    if f_diff > 1e-5:
                        return False
        return True
    
    def operator_norm(self, num_samples: int = 1000) -> float:
        """연산자 노름 ||f|| = sup{|f(x)| : ||x|| ≤ 1} 계산"""
        if self._operator_norm is not None:
            return self._operator_norm
        
        max_value = 0
        
        # 단위공에서 샘플링
        for _ in range(num_samples):
            if self.domain.dimension <= 10:
                x = np.random.normal(0, 1, self.domain.dimension)
                if self.domain.norm(x) > 0:
                    x = x / self.domain.norm(x)  # 단위구면 위의 점
                    value = abs(self.f(x))
                    max_value = max(max_value, value)
        
        self._operator_norm = max_value
        return max_value

class DualSpace:
    """쌍대공간 X* 클래스"""
    
    def __init__(self, primal_space: NormSpace):
        self.primal = primal_space
        self.functionals = []
    
    def add_functional(self, functional: LinearFunctional):
        """쌍대공간에 범함수 추가"""
        self.functionals.append(functional)
    
    def evaluate_at_point(self, x: np.ndarray) -> List[float]:
        """점 x에서 모든 범함수들의 값"""
        return [f(x) for f in self.functionals]
    
    def weak_convergence_test(self, sequence: List[np.ndarray], 
                            candidate_limit: np.ndarray) -> bool:
        """약수렴 확인: f(x_n) → f(x) for all f ∈ X*"""
        for functional in self.functionals:
            # 수열의 마지막 몇 항에서 수렴성 확인
            recent_values = [functional(x) for x in sequence[-5:]]
            limit_value = functional(candidate_limit)
            
            # 최근 값들이 극한값에 수렴하는지 확인
            for value in recent_values:
                if abs(value - limit_value) > 1e-6:
                    return False
        
        return True

class HahnBanachExtension:
    """하안-바나흐 정리 구현"""
    
    @staticmethod
    def extend_functional(subspace_functional: LinearFunctional,
                         subspace_points: List[np.ndarray],
                         whole_space: BanachSpace,
                         extension_point: np.ndarray) -> LinearFunctional:
        """
        부분공간에서 정의된 범함수를 전체 공간으로 확장
        (단순화된 구현 - 실제로는 더 복잡한 구성 필요)
        """
        
        # 확장된 범함수 정의
        def extended_f(x: np.ndarray) -> float:
            # x가 부분공간에 있는지 확인
            for subspace_point in subspace_points:
                if np.allclose(x, subspace_point, rtol=1e-10):
                    return subspace_functional(x)
            
            # 간단한 선형 확장 (실제 하안-바나흐는 더 복잡)
            # 여기서는 최근접 부분공간 점으로 근사
            if len(subspace_points) > 0:
                closest_point = min(subspace_points, 
                                  key=lambda p: whole_space.distance(x, p))
                return subspace_functional(closest_point)
            else:
                return 0.0
        
        return LinearFunctional(extended_f, whole_space)
    
    @staticmethod
    def separation_theorem(convex_set: List[np.ndarray], 
                          point: np.ndarray,
                          space: NormSpace) -> Optional[LinearFunctional]:
        """
        분리정리: 볼록집합과 점을 분리하는 초평면 찾기
        (기하학적 형태의 하안-바나흐)
        """
        
        # 점이 볼록집합에 있는지 확인
        min_distance = min([space.distance(point, p) for p in convex_set])
        
        if min_distance < 1e-10:
            return None  # 점이 집합에 속함
        
        # 가장 가까운 점 찾기
        closest_point = min(convex_set, key=lambda p: space.distance(point, p))
        
        # 분리 방향 벡터
        separation_direction = point - closest_point
        
        # 분리 선형 범함수 정의
        def separating_functional(x: np.ndarray) -> float:
            return np.dot(separation_direction, x - closest_point)
        
        return LinearFunctional(separating_functional, space)

class UniformBoundednessAnalyzer:
    """균등유계원리 (바나흐-스타인하우스) 분석기"""
    
    def __init__(self, operators: List[Callable], 
                 domain_space: BanachSpace, 
                 codomain_space: NormSpace):
        self.operators = operators
        self.domain = domain_space
        self.codomain = codomain_space
    
    def pointwise_boundedness_test(self, test_points: List[np.ndarray]) -> Dict:
        """점별 유계성 확인"""
        results = {}
        
        for i, x in enumerate(test_points):
            operator_values = []
            for T in self.operators:
                try:
                    Tx = T(x)
                    norm_Tx = self.codomain.norm(Tx)
                    operator_values.append(norm_Tx)
                except:
                    operator_values.append(float('inf'))
            
            results[f'point_{i}'] = {
                'values': operator_values,
                'supremum': max(operator_values) if all(np.isfinite(operator_values)) else float('inf'),
                'bounded': all(np.isfinite(operator_values)) and max(operator_values) < float('inf')
            }
        
        return results
    
    def uniform_boundedness_test(self, num_samples: int = 100) -> Dict:
        """균등 유계성 확인"""
        operator_norms = []
        
        for T in self.operators:
            # 연산자 노름 추정
            max_norm = 0
            for _ in range(num_samples):
                x = np.random.normal(0, 1, self.domain.dimension)
                if self.domain.norm(x) > 0:
                    x = x / self.domain.norm(x)  # 단위벡터
                    try:
                        Tx = T(x)
                        norm_Tx = self.codomain.norm(Tx)
                        max_norm = max(max_norm, norm_Tx)
                    except:
                        max_norm = float('inf')
                        break
            
            operator_norms.append(max_norm)
        
        return {
            'operator_norms': operator_norms,
            'uniform_bound': max(operator_norms) if all(np.isfinite(operator_norms)) else float('inf'),
            'uniformly_bounded': all(np.isfinite(operator_norms)) and max(operator_norms) < float('inf')
        }

class SobolevSpace:
    """소볼레프 공간 W^{k,p}(Ω) 클래스"""
    
    def __init__(self, k: int, p: float, domain_interval: Tuple[float, float]):
        """
        소볼레프 공간 초기화
        
        Args:
            k: 미분 차수
            p: L^p 노름의 p
            domain_interval: 정의역 구간
        """
        self.k = k
        self.p = p
        self.domain = domain_interval
        self.a, self.b = domain_interval
    
    def weak_derivative(self, function: Callable, test_functions: List[Callable],
                       derivative_order: int) -> Callable:
        """
        약미분 계산 (부분적분을 통한)
        ∫ u D^α φ dx = (-1)^α ∫ v φ dx
        """
        def weak_deriv(x):
            # 수치적 약미분 근사
            h = 1e-6
            if derivative_order == 1:
                return (function(x + h) - function(x - h)) / (2 * h)
            elif derivative_order == 2:
                return (function(x + h) - 2*function(x) + function(x - h)) / h**2
            else:
                # 고차 미분은 재귀적으로 계산
                def first_deriv(y):
                    return (function(y + h) - function(y - h)) / (2 * h)
                return self.weak_derivative(first_deriv, test_functions, derivative_order - 1)(x)
        
        return weak_deriv
    
    def sobolev_norm(self, function: Callable, num_points: int = 1000) -> float:
        """
        소볼레프 노름 ||u||_{W^{k,p}} = (∑_{α≤k} ||D^α u||^p_{L^p})^{1/p}
        """
        x_vals = np.linspace(self.a, self.b, num_points)
        dx = (self.b - self.a) / num_points
        
        total_norm = 0
        
        # 모든 차수의 도함수에 대해
        for alpha in range(self.k + 1):
            if alpha == 0:
                values = [function(x) for x in x_vals]
            else:
                deriv_func = self.weak_derivative(function, [], alpha)
                values = [deriv_func(x) for x in x_vals]
            
            # L^p 노름 계산
            if self.p == float('inf'):
                lp_norm = max(abs(v) for v in values)
            else:
                lp_norm = (sum(abs(v)**self.p for v in values) * dx)**(1/self.p)
            
            if self.p == float('inf'):
                total_norm = max(total_norm, lp_norm)
            else:
                total_norm += lp_norm**self.p
        
        if self.p == float('inf'):
            return total_norm
        else:
            return total_norm**(1/self.p)
    
    def is_in_space(self, function: Callable, tolerance: float = 1e10) -> bool:
        """함수가 소볼레프 공간에 속하는지 확인"""
        try:
            norm = self.sobolev_norm(function)
            return np.isfinite(norm) and norm < tolerance
        except:
            return False
    
    def embedding_test(self, function: Callable, target_p: float) -> Dict:
        """소볼레프 매장 정리 테스트"""
        # W^{k,p} ↪ L^q 조건 확인
        d = 1  # 1차원 가정
        
        if self.k * self.p > d:
            # 연속함수로의 매장
            embedded = True
            embedding_type = "continuous"
        elif self.k * self.p == d:
            # 임계 경우
            embedded = True
            embedding_type = "critical"
        else:
            # L^q로의 매장
            if target_p <= d * self.p / (d - self.k * self.p):
                embedded = True
                embedding_type = f"L^{target_p}"
            else:
                embedded = False
                embedding_type = "none"
        
        return {
            'embedded': embedded,
            'embedding_type': embedding_type,
            'source_norm': self.sobolev_norm(function),
            'condition': f"k={self.k}, p={self.p}, d={d}"
        }

class SpectralAnalyzer:
    """스펙트럼 이론 분석기"""
    
    def __init__(self, operator_matrix: np.ndarray):
        """
        유계 선형 연산자의 스펙트럼 분석
        (유한차원 근사)
        """
        self.A = operator_matrix
        self.n = operator_matrix.shape[0]
    
    def spectrum(self) -> Dict:
        """스펙트럼 계산"""
        eigenvalues = np.linalg.eigvals(self.A)
        
        return {
            'eigenvalues': eigenvalues,
            'spectral_radius': max(abs(eigenvalues)),
            'point_spectrum': eigenvalues,  # 유한차원에서는 모두 점스펙트럼
            'continuous_spectrum': [],     # 유한차원에서는 빈 집합
            'residual_spectrum': []        # 유한차원에서는 빈 집합
        }
    
    def resolvent(self, lambda_val: complex) -> Optional[np.ndarray]:
        """리졸벤트 (λI - A)^{-1} 계산"""
        try:
            resolvent_matrix = np.linalg.inv(lambda_val * np.eye(self.n) - self.A)
            return resolvent_matrix
        except np.linalg.LinAlgError:
            return None  # λ가 스펙트럼에 속함
    
    def operator_norm(self) -> float:
        """연산자 노름 (스펙트럼 노름)"""
        return np.linalg.norm(self.A, ord=2)
    
    def is_compact(self, finite_rank_threshold: int = None) -> Dict:
        """콤팩트 연산자인지 확인 (유한차원에서는 모두 콤팩트)"""
        # 유한차원에서 모든 연산자는 콤팩트
        rank = np.linalg.matrix_rank(self.A)
        
        return {
            'is_compact': True,
            'rank': rank,
            'finite_rank': True,
            'approximation_by_finite_rank': True
        }

class ConvexAnalysis:
    """볼록 해석학 클래스"""
    
    def __init__(self, function: Callable, domain_space: NormSpace):
        self.f = function
        self.domain = domain_space
    
    def is_convex(self, test_points: List[np.ndarray], num_tests: int = 50) -> bool:
        """볼록성 확인"""
        for _ in range(num_tests):
            if len(test_points) < 2:
                continue
            
            # 두 점 무작위 선택
            x, y = np.random.choice(test_points, 2, replace=False)
            lambda_val = np.random.uniform(0, 1)
            
            # 볼록 조합
            z = lambda_val * x + (1 - lambda_val) * y
            
            try:
                # f(λx + (1-λ)y) ≤ λf(x) + (1-λ)f(y)
                f_z = self.f(z)
                f_x = self.f(x)
                f_y = self.f(y)
                
                convex_bound = lambda_val * f_x + (1 - lambda_val) * f_y
                
                if f_z > convex_bound + 1e-10:
                    return False
            except:
                continue
        
        return True
    
    def subdifferential(self, x0: np.ndarray, delta: float = 1e-6) -> List[np.ndarray]:
        """
        예비미분 ∂f(x0) 계산 (수치적 근사)
        ∂f(x0) = {s : f(y) ≥ f(x0) + ⟨s, y-x0⟩ for all y}
        """
        f_x0 = self.f(x0)
        
        # 그래디언트 계산 (수치적)
        gradient = np.zeros(self.domain.dimension)
        
        for i in range(self.domain.dimension):
            x_plus = x0.copy()
            x_minus = x0.copy()
            x_plus[i] += delta
            x_minus[i] -= delta
            
            try:
                f_plus = self.f(x_plus)
                f_minus = self.f(x_minus)
                gradient[i] = (f_plus - f_minus) / (2 * delta)
            except:
                gradient[i] = 0
        
        # 볼록함수의 경우 예비미분은 그래디언트를 포함
        return [gradient]
    
    def is_lower_semicontinuous(self, test_sequences: List[List[np.ndarray]]) -> bool:
        """하반연속성 확인"""
        for sequence in test_sequences:
            if len(sequence) < 2:
                continue
            
            limit_point = sequence[-1]
            try:
                f_limit = self.f(limit_point)
                
                # liminf f(x_n) ≥ f(limit_point)
                sequence_values = [self.f(x) for x in sequence[:-1]]
                liminf = min(sequence_values[-5:]) if len(sequence_values) >= 5 else min(sequence_values)
                
                if liminf < f_limit - 1e-10:
                    return False
            except:
                continue
        
        return True

class FunctionalAnalysisVisualizer:
    """함수해석학 시각화 클래스"""
    
    def __init__(self):
        pass
    
    def plot_norm_balls(self, norms: Dict[str, Callable], dimension: int = 2):
        """다양한 노름의 단위공 시각화 (2D)"""
        if dimension != 2:
            print("2차원 시각화만 지원됩니다")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 12))
        axes = axes.flatten()
        
        theta = np.linspace(0, 2*np.pi, 1000)
        
        for idx, (norm_name, norm_func) in enumerate(norms.items()):
            if idx >= 4:
                break
            
            # 단위원 생성
            unit_circle_points = []
            for t in theta:
                # 극좌표에서 단위원 위의 점
                direction = np.array([np.cos(t), np.sin(t)])
                
                # 이진 탐색으로 노름이 1인 점 찾기
                r_min, r_max = 0, 2
                for _ in range(20):  # 이진 탐색
                    r_mid = (r_min + r_max) / 2
                    point = r_mid * direction
                    norm_val = norm_func(point)
                    
                    if norm_val < 1:
                        r_min = r_mid
                    else:
                        r_max = r_mid
                
                unit_circle_points.append(r_min * direction)
            
            unit_circle_points = np.array(unit_circle_points)
            
            axes[idx].plot(unit_circle_points[:, 0], unit_circle_points[:, 1], 
                          'b-', linewidth=2, label=f'{norm_name} unit ball')
            axes[idx].set_title(f'{norm_name} Norm Unit Ball')
            axes[idx].set_xlabel('x₁')
            axes[idx].set_ylabel('x₂')
            axes[idx].grid(True)
            axes[idx].set_aspect('equal')
            axes[idx].legend()
        
        plt.tight_layout()
        plt.show()
    
    def plot_convergence_comparison(self, sequence: List[np.ndarray], 
                                   norm_space: NormSpace, dual_space: DualSpace):
        """강수렴과 약수렴 비교 시각화"""
        n = len(sequence)
        indices = range(n)
        
        # 강수렴 (노름 수렴)
        if n > 1:
            target = sequence[-1]
            strong_convergence = [norm_space.distance(x, target) for x in sequence]
        else:
            strong_convergence = [0] * n
        
        # 약수렴 (각 범함수에서의 수렴)
        weak_convergences = []
        for functional in dual_space.functionals[:3]:  # 처음 3개 범함수만
            if n > 1:
                target_value = functional(sequence[-1])
                convergence = [abs(functional(x) - target_value) for x in sequence]
            else:
                convergence = [0] * n
            weak_convergences.append(convergence)
        
        plt.figure(figsize=(14, 10))
        
        # 강수렴 플롯
        plt.subplot(2, 2, 1)
        plt.plot(indices, strong_convergence, 'b-o', linewidth=2, markersize=4)
        plt.title('Strong Convergence: ||xₙ - x|| → 0')
        plt.xlabel('n')
        plt.ylabel('||xₙ - x||')
        plt.grid(True)
        plt.yscale('log')
        
        # 약수렴 플롯들
        for i, weak_conv in enumerate(weak_convergences):
            plt.subplot(2, 2, i+2)
            plt.plot(indices, weak_conv, 'r-o', linewidth=2, markersize=4)
            plt.title(f'Weak Convergence: |f_{i+1}(xₙ) - f_{i+1}(x)| → 0')
            plt.xlabel('n')
            plt.ylabel(f'|f_{i+1}(xₙ) - f_{i+1}(x)|')
            plt.grid(True)
            plt.yscale('log')
        
        plt.tight_layout()
        plt.show()
        
        # 수치 분석
        print(f"수렴성 분석:")
        print(f"  강수렴 속도: {strong_convergence[-1]:.2e}")
        for i, weak_conv in enumerate(weak_convergences):
            print(f"  약수렴 f_{i+1}: {weak_conv[-1]:.2e}")
    
    def plot_sobolev_embedding(self, functions: Dict[str, Callable], 
                              sobolev_space: SobolevSpace):
        """소볼레프 매장 시각화"""
        x_vals = np.linspace(sobolev_space.a, sobolev_space.b, 1000)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 원래 함수들
        axes[0, 0].set_title('Original Functions')
        for name, func in functions.items():
            y_vals = [func(x) for x in x_vals]
            axes[0, 0].plot(x_vals, y_vals, label=name, linewidth=2)
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # 1차 도함수들
        axes[0, 1].set_title('First Derivatives (Weak)')
        for name, func in functions.items():
            deriv = sobolev_space.weak_derivative(func, [], 1)
            y_vals = [deriv(x) for x in x_vals]
            axes[0, 1].plot(x_vals, y_vals, label=f"{name}'", linewidth=2)
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # 소볼레프 노름 비교
        axes[1, 0].set_title('Sobolev Norms')
        norms = []
        names = []
        for name, func in functions.items():
            norm = sobolev_space.sobolev_norm(func)
            norms.append(norm)
            names.append(name)
        
        axes[1, 0].bar(names, norms, alpha=0.7)
        axes[1, 0].set_ylabel(f'||·||_{{W^{{{sobolev_space.k},{sobolev_space.p}}}}}')
        axes[1, 0].grid(True)
        
        # 매장 정보
        axes[1, 1].axis('off')
        embedding_info = "Sobolev Embedding Analysis:\n\n"
        
        for name, func in functions.items():
            embedding_result = sobolev_space.embedding_test(func, 2.0)
            embedding_info += f"{name}:\n"
            embedding_info += f"  Embedded: {embedding_result['embedded']}\n"
            embedding_info += f"  Type: {embedding_result['embedding_type']}\n"
            embedding_info += f"  Norm: {embedding_result['source_norm']:.3f}\n\n"
        
        axes[1, 1].text(0.1, 0.9, embedding_info, transform=axes[1, 1].transAxes,
                       fontsize=10, verticalalignment='top', fontfamily='monospace')
        
        plt.tight_layout()
        plt.show()

def demonstrate_banach_spaces():
    """바나흐 공간과 함수해석학 시연"""
    print("=== Day 57: 노름 공간과 바나흐 공간 시연 ===\n")
    
    # 1. 다양한 노름 공간들
    print("1. 노름 공간의 기본 성질")
    print("-" * 50)
    
    # 표준 노름들 정의
    def l2_norm(x):
        return np.sqrt(np.sum(x**2))
    
    def l1_norm(x):
        return np.sum(np.abs(x))
    
    def linf_norm(x):
        return np.max(np.abs(x))
    
    def lp_norm_factory(p):
        def lp_norm(x):
            return np.sum(np.abs(x)**p)**(1/p)
        return lp_norm
    
    # 노름 공간들 생성
    l2_space = NormSpace(l2_norm, 2, space_name="ℓ²")
    l1_space = NormSpace(l1_norm, 2, space_name="ℓ¹")
    linf_space = NormSpace(linf_norm, 2, space_name="ℓ∞")
    
    # 테스트 벡터들
    test_vectors = [
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0]),
        np.array([1.0, 1.0]),
        np.array([-1.0, 2.0]),
        np.array([0.0, 0.0])
    ]
    
    test_scalars = [0, 1, -1, 2, 0.5, -0.5]
    
    # 노름 공리 검증
    for space in [l2_space, l1_space, linf_space]:
        axioms = space.verify_norm_axioms(test_vectors, test_scalars)
        print(f"\n{space.name} 공간의 노름 공리 검증:")
        for axiom, satisfied in axioms.items():
            print(f"  {axiom}: {'✓' if satisfied else '✗'}")
    
    # 2. 바나흐 공간과 완비성
    print("\n\n2. 바나흐 공간의 완비성")
    print("-" * 50)
    
    # 바나흐 공간 생성
    banach_l2 = BanachSpace(l2_norm, 2, space_name="Banach ℓ²")
    
    # 코시 수열 예시
    def create_cauchy_sequence(target, num_terms=20):
        sequence = []
        for n in range(1, num_terms + 1):
            noise = np.random.normal(0, 1/n, 2)
            sequence.append(target + noise)
        return sequence
    
    target_point = np.array([1.0, -1.0])
    cauchy_seq = create_cauchy_sequence(target_point)
    
    is_cauchy = banach_l2.is_cauchy_sequence(cauchy_seq)
    converges = banach_l2._sequence_converges(cauchy_seq)
    
    print(f"코시 수열 테스트:")
    print(f"  목표점: {target_point}")
    print(f"  코시 수열인가: {is_cauchy}")
    print(f"  수렴하는가: {converges}")
    print(f"  마지막 항: {cauchy_seq[-1]}")
    print(f"  거리: {banach_l2.distance(cauchy_seq[-1], target_point):.6f}")
    
    # 3. 선형 범함수와 쌍대공간
    print("\n\n3. 연속 선형 범함수")
    print("-" * 50)
    
    # 선형 범함수들 정의
    def functional1(x):
        return x[0] + 2*x[1]  # f₁(x) = x₁ + 2x₂
    
    def functional2(x):
        return 3*x[0] - x[1]  # f₂(x) = 3x₁ - x₂
    
    def functional3(x):
        return x[0]**2  # 비선형 함수 (테스트용)
    
    f1 = LinearFunctional(functional1, l2_space)
    f2 = LinearFunctional(functional2, l2_space)
    f3 = LinearFunctional(functional3, l2_space)  # 선형이 아님
    
    # 선형성 테스트
    print("선형성 테스트:")
    print(f"  f₁ 선형성: {f1.is_linear(test_vectors, test_scalars)}")
    print(f"  f₂ 선형성: {f2.is_linear(test_vectors, test_scalars)}")
    print(f"  f₃ 선형성: {f3.is_linear(test_vectors, test_scalars)}")
    
    # 연산자 노름 계산
    print(f"\n연산자 노름:")
    print(f"  ||f₁||: {f1.operator_norm():.6f}")
    print(f"  ||f₂||: {f2.operator_norm():.6f}")
    
    # 쌍대공간 구성
    dual_space = DualSpace(l2_space)
    dual_space.add_functional(f1)
    dual_space.add_functional(f2)
    
    # 4. 하안-바나흐 정리
    print("\n\n4. 하안-바나흐 정리")
    print("-" * 50)
    
    # 부분공간에서의 범함수
    subspace_points = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    
    # 확장 시도
    extension_point = np.array([2.0, 3.0])
    extended_f = HahnBanachExtension.extend_functional(
        f1, subspace_points, banach_l2, extension_point
    )
    
    print("하안-바나흐 확장:")
    print(f"  원래 f₁(e₁): {f1(subspace_points[0])}")
    print(f"  확장된 f₁(e₁): {extended_f(subspace_points[0])}")
    print(f"  확장된 f₁([2,3]): {extended_f(extension_point)}")
    
    # 분리정리
    convex_set = [np.array([0.0, 0.0]), np.array([1.0, 0.0]), 
                  np.array([0.5, 0.5]), np.array([0.0, 1.0])]
    point_to_separate = np.array([2.0, 2.0])
    
    separating_f = HahnBanachExtension.separation_theorem(
        convex_set, point_to_separate, l2_space
    )
    
    if separating_f:
        print(f"\n분리정리:")
        print(f"  분리하는 범함수 찾음")
        print(f"  점에서의 값: {separating_f(point_to_separate):.6f}")
        print(f"  집합의 점에서의 값들: {[separating_f(p) for p in convex_set[:2]]}")
    
    # 5. 균등유계원리
    print("\n\n5. 균등유계원리 (바나흐-스타인하우스)")
    print("-" * 50)
    
    # 연산자들 정의
    def operator1(x):
        return np.array([x[0], 2*x[1]])
    
    def operator2(x):
        return np.array([3*x[0], x[1]])
    
    def operator3(x):
        return np.array([x[0] + x[1], x[0] - x[1]])
    
    operators = [operator1, operator2, operator3]
    
    analyzer = UniformBoundednessAnalyzer(operators, banach_l2, banach_l2)
    
    # 점별 유계성 테스트
    pointwise_results = analyzer.pointwise_boundedness_test(test_vectors[:3])
    print("점별 유계성 테스트:")
    for point_name, result in pointwise_results.items():
        print(f"  {point_name}: 유계 = {result['bounded']}, "
              f"supremum = {result['supremum']:.6f}")
    
    # 균등 유계성 테스트
    uniform_results = analyzer.uniform_boundedness_test()
    print(f"\n균등 유계성:")
    print(f"  균등 유계: {uniform_results['uniformly_bounded']}")
    print(f"  균등 상계: {uniform_results['uniform_bound']:.6f}")
    print(f"  개별 노름들: {[f'{norm:.3f}' for norm in uniform_results['operator_norms']]}")
    
    # 6. 소볼레프 공간
    print("\n\n6. 소볼레프 공간")
    print("-" * 50)
    
    # 소볼레프 공간 생성
    sobolev_space = SobolevSpace(k=1, p=2, domain_interval=(0, 1))
    
    # 테스트 함수들
    def smooth_function(x):
        return np.sin(np.pi * x)
    
    def polynomial_function(x):
        return x**2 - x
    
    def discontinuous_function(x):
        return 1.0 if x > 0.5 else 0.0
    
    functions = {
        'sin(πx)': smooth_function,
        'x² - x': polynomial_function,
        'step': discontinuous_function
    }
    
    print("소볼레프 노름 분석:")
    for name, func in functions.items():
        in_space = sobolev_space.is_in_space(func)
        if in_space:
            norm = sobolev_space.sobolev_norm(func)
            embedding = sobolev_space.embedding_test(func, 2.0)
            
            print(f"  {name}:")
            print(f"    W^{1,2} 노름: {norm:.6f}")
            print(f"    매장 가능: {embedding['embedded']}")
            print(f"    매장 타입: {embedding['embedding_type']}")
        else:
            print(f"  {name}: W^{1,2} 공간에 속하지 않음")
    
    # 7. 스펙트럼 이론
    print("\n\n7. 스펙트럼 이론")
    print("-" * 50)
    
    # 테스트 행렬 (연산자)
    test_matrices = {
        'Symmetric': np.array([[2, 1], [1, 3]]),
        'Rotation': np.array([[0, -1], [1, 0]]),
        'Nilpotent': np.array([[0, 1], [0, 0]]),
        'Diagonal': np.array([[1, 0], [0, 2]])
    }
    
    for name, matrix in test_matrices.items():
        analyzer = SpectralAnalyzer(matrix)
        spectrum_info = analyzer.spectrum()
        
        print(f"\n{name} 행렬:")
        print(f"  고유값: {[f'{val:.3f}' for val in spectrum_info['eigenvalues']]}")
        print(f"  스펙트럼 반지름: {spectrum_info['spectral_radius']:.6f}")
        print(f"  연산자 노름: {analyzer.operator_norm():.6f}")
        
        # 리졸벤트 테스트
        lambda_test = 5.0 + 0j
        resolvent = analyzer.resolvent(lambda_test)
        if resolvent is not None:
            print(f"  리졸벤트(5): 존재함")
        else:
            print(f"  리졸벤트(5): 존재하지 않음 (스펙트럼에 속함)")
    
    # 8. 볼록 해석학
    print("\n\n8. 볼록 해석학")
    print("-" * 50)
    
    # 볼록/비볼록 함수들
    def convex_func(x):
        return x[0]**2 + x[1]**2  # 볼록함수
    
    def nonconvex_func(x):
        return x[0]**2 - x[1]**2  # 비볼록함수 (saddle)
    
    def linear_func(x):
        return x[0] + x[1]  # 선형함수 (볼록이면서 오목)
    
    convex_functions = {
        'Quadratic': convex_func,
        'Saddle': nonconvex_func,
        'Linear': linear_func
    }
    
    test_points_2d = [np.array([x, y]) for x in [-1, 0, 1] for y in [-1, 0, 1]]
    
    for name, func in convex_functions.items():
        convex_analyzer = ConvexAnalysis(func, l2_space)
        is_convex = convex_analyzer.is_convex(test_points_2d)
        
        print(f"\n{name} 함수:")
        print(f"  볼록성: {is_convex}")
        
        # 예비미분 계산
        x0 = np.array([0.5, -0.5])
        subdiff = convex_analyzer.subdifferential(x0)
        print(f"  점 {x0}에서 예비미분: {subdiff[0]}")
        
        # 하반연속성 확인
        test_sequence = [np.array([0.1*i, -0.1*i]) for i in range(5, 0, -1)]
        test_sequence.append(np.array([0.0, 0.0]))  # 극한점
        
        is_lsc = convex_analyzer.is_lower_semicontinuous([test_sequence])
        print(f"  하반연속성: {is_lsc}")
    
    # 9. 시각화
    print("\n\n9. 시각화")
    print("-" * 50)
    
    visualizer = FunctionalAnalysisVisualizer()
    
    # 노름공들 시각화
    norms_dict = {
        'ℓ² norm': l2_norm,
        'ℓ¹ norm': l1_norm,
        'ℓ∞ norm': linf_norm,
        'ℓ³ norm': lp_norm_factory(3)
    }
    
    print("노름 단위공들을 시각화합니다...")
    visualizer.plot_norm_balls(norms_dict)
    
    # 수렴성 비교 시각화
    print("강수렴과 약수렴을 비교합니다...")
    visualizer.plot_convergence_comparison(cauchy_seq, l2_space, dual_space)
    
    # 소볼레프 매장 시각화
    print("소볼레프 공간 매장을 시각화합니다...")
    sobolev_functions = {name: func for name, func in functions.items() 
                        if sobolev_space.is_in_space(func)}
    
    if sobolev_functions:
        visualizer.plot_sobolev_embedding(sobolev_functions, sobolev_space)
    
    # 10. 이론적 검증
    print("\n\n10. 이론적 검증")
    print("-" * 50)
    
    # 노름 동등성 (유한차원)
    test_point = np.array([3.0, 4.0])
    print(f"테스트 점 {test_point}에서의 노름들:")
    print(f"  ℓ² 노름: {l2_norm(test_point):.6f}")
    print(f"  ℓ¹ 노름: {l1_norm(test_point):.6f}")
    print(f"  ℓ∞ 노름: {linf_norm(test_point):.6f}")
    
    # 노름 동등성 상수 확인 (2차원에서)
    # ||x||₂ ≤ ||x||₁ ≤ √2 ||x||₂
    # ||x||∞ ≤ ||x||₂ ≤ √2 ||x||∞
    ratio_l1_l2 = l1_norm(test_point) / l2_norm(test_point)
    ratio_l2_linf = l2_norm(test_point) / linf_norm(test_point)
    
    print(f"\n노름 동등성 상수:")
    print(f"  ||x||₁ / ||x||₂ = {ratio_l1_l2:.6f} (≤ √2 = {np.sqrt(2):.6f})")
    print(f"  ||x||₂ / ||x||∞ = {ratio_l2_linf:.6f} (≤ √2 = {np.sqrt(2):.6f})")
    
    # 하안-바나흐 정리의 결과 확인
    print(f"\n하안-바나흐 정리 확인:")
    print(f"  ||x|| = sup{{|f(x)| : ||f|| ≤ 1}} 공식 확인")
    
    # 간단한 확인 (2차원에서)
    x_test = np.array([1.0, 1.0])
    dual_norm_formula = max(abs(f1(x_test) / f1.operator_norm()),
                           abs(f2(x_test) / f2.operator_norm()))
    actual_norm = l2_norm(x_test)
    
    print(f"  테스트 벡터: {x_test}")
    print(f"  실제 노름: {actual_norm:.6f}")
    print(f"  쌍대 공식: {dual_norm_formula:.6f}")
    print(f"  근사 일치: {np.isclose(dual_norm_formula, actual_norm, rtol=0.1)}")

if __name__ == "__main__":
    demonstrate_banach_spaces()