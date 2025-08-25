#!/usr/bin/env python3
"""
Day 61: 함수해석학 고급 주제 (Advanced Topics in Functional Analysis)
고급 함수해석학의 핵심 개념들에 대한 구현

주요 내용:
1. 위상벡터공간과 국소볼록공간
2. 분포이론과 일반화된 함수
3. 소볼레프 공간과 약해
4. 스펙트럼 이론과 해석적 반군
5. 비선형 함수해석학과 고정점 정리
6. 베소프 공간과 트리벨 공간
7. 기계학습에서의 RKHS 이론
"""

import numpy as np
import scipy as sp
from scipy import linalg, sparse, optimize, integrate, special, fft
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Callable, Optional, Union, Any
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
import seaborn as sns
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

# 설정
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class TopologicalVectorSpace(ABC):
    """위상벡터공간의 추상 클래스"""
    
    def __init__(self, dimension: Optional[int] = None):
        self.dimension = dimension
        
    @abstractmethod
    def neighborhood_base(self, point: np.ndarray) -> List[Callable]:
        """점 주변 이웃들의 기저"""
        pass
    
    @abstractmethod
    def is_continuous_at(self, func: Callable, point: np.ndarray, tolerance: float = 1e-10) -> bool:
        """함수의 점에서 연속성 검사"""
        pass
    
    def verify_vector_operations_continuity(self, test_points: List[np.ndarray], 
                                         test_scalars: List[float]) -> Dict:
        """벡터연산의 연속성 검증"""
        results = {'addition_continuous': True, 'scalar_mult_continuous': True}
        
        # 덧셈의 연속성 테스트
        for x, y in zip(test_points[:-1], test_points[1:]):
            for eps in [1e-3, 1e-6, 1e-9]:
                perturb_x = x + eps * np.random.randn(*x.shape)
                perturb_y = y + eps * np.random.randn(*y.shape)
                
                # 연속성 조건: ||(x+ε) + (y+ε) - (x+y)|| → 0
                continuity_error = np.linalg.norm((perturb_x + perturb_y) - (x + y))
                if continuity_error > 2 * eps:
                    results['addition_continuous'] = False
        
        # 스칼라곱의 연속성 테스트
        for alpha in test_scalars:
            for x in test_points:
                for eps in [1e-3, 1e-6, 1e-9]:
                    perturb_alpha = alpha + eps
                    perturb_x = x + eps * np.random.randn(*x.shape)
                    
                    # 연속성 조건: ||(α+ε)(x+ε) - αx|| → 0
                    continuity_error = np.linalg.norm(perturb_alpha * perturb_x - alpha * x)
                    expected_error = abs(eps * alpha) + abs(eps) * np.linalg.norm(x) + eps**2
                    if continuity_error > 2 * expected_error:
                        results['scalar_mult_continuous'] = False
        
        return results

class LocallyConvexSpace(TopologicalVectorSpace):
    """국소볼록공간 클래스"""
    
    def __init__(self, seminorms: List[Callable], dimension: Optional[int] = None):
        super().__init__(dimension)
        self.seminorms = seminorms  # 반노름족
        
    def generate_topology(self, point: np.ndarray, epsilon: float = 1e-3) -> Callable:
        """반노름족으로부터 위상 생성"""
        def neighborhood(x: np.ndarray) -> bool:
            """점 주변 이웃 판정"""
            return all(p(x - point) < epsilon for p in self.seminorms)
        return neighborhood
    
    def neighborhood_base(self, point: np.ndarray) -> List[Callable]:
        """점 주변 이웃들의 기저"""
        neighborhoods = []
        for n in range(1, len(self.seminorms) + 1):
            for epsilon in [1.0, 0.1, 0.01]:
                def neighborhood(x: np.ndarray, n=n, eps=epsilon) -> bool:
                    return all(self.seminorms[i](x - point) < eps for i in range(n))
                neighborhoods.append(neighborhood)
        return neighborhoods
    
    def is_continuous_at(self, func: Callable, point: np.ndarray, tolerance: float = 1e-10) -> bool:
        """함수의 연속성 검사"""
        for epsilon in [1e-1, 1e-2, 1e-3]:
            # δ-ε 논법 적용
            delta = epsilon / (1 + max(p(point) for p in self.seminorms))
            
            test_point = point + delta * np.random.randn(*point.shape)
            if abs(func(test_point) - func(point)) > epsilon:
                return False
        return True
    
    def dual_space_pairing(self, x: np.ndarray, functional: Callable) -> float:
        """쌍대공간과의 페어링"""
        return functional(x)
    
    def weak_topology_convergence(self, sequence: List[np.ndarray], 
                                 limit: np.ndarray, functionals: List[Callable]) -> Dict:
        """약위상에서의 수렴성 검사"""
        results = {'converges_weakly': True, 'convergence_rates': []}
        
        for f in functionals:
            rates = []
            for i, x_n in enumerate(sequence):
                error = abs(f(x_n) - f(limit))
                rates.append(error)
                if i > 10 and error > 1e-6:  # 수렴하지 않음
                    results['converges_weakly'] = False
            
            results['convergence_rates'].append({
                'functional': f.__name__ if hasattr(f, '__name__') else f'f_{len(rates)}',
                'rates': rates
            })
        
        return results

class DistributionTheory:
    """분포이론 (슈바르츠 분포) 클래스"""
    
    def __init__(self, dimension: int = 1):
        self.dimension = dimension
    
    def test_function_space(self, support_radius: float = 1.0, grid_size: int = 100) -> Dict:
        """테스트함수공간 생성"""
        if self.dimension == 1:
            x = np.linspace(-2*support_radius, 2*support_radius, grid_size)
            
            # 부드러운 cutoff 함수
            def cutoff(t, radius=support_radius):
                if abs(t) >= radius:
                    return 0.0
                else:
                    # C∞ cutoff function
                    return np.exp(-1 / (1 - (t/radius)**2))
            
            cutoff_vec = np.vectorize(cutoff)
            phi = cutoff_vec(x)
            
            # 정규화
            integral = integrate.simpson(phi, x)
            if integral > 0:
                phi = phi / integral
            
            return {'grid': x, 'test_function': phi, 'support': support_radius}
        
        else:
            raise NotImplementedError("다차원 테스트함수는 미구현")
    
    def dirac_delta_distribution(self, point: float = 0.0) -> Callable:
        """디랙 델타 분포"""
        def delta_action(test_function: np.ndarray, grid: np.ndarray) -> float:
            # 점 point에서의 테스트함수 값 (보간 사용)
            return np.interp(point, grid, test_function)
        
        return delta_action
    
    def heaviside_distribution(self) -> Callable:
        """헤비사이드 분포"""
        def heaviside_action(test_function: np.ndarray, grid: np.ndarray) -> float:
            # H(x) = 1 for x > 0
            positive_mask = grid > 0
            if np.any(positive_mask):
                return integrate.simpson(test_function[positive_mask], grid[positive_mask])
            return 0.0
        
        return heaviside_action
    
    def distribution_derivative(self, distribution: Callable, order: int = 1) -> Callable:
        """분포의 미분"""
        def derivative_action(test_function: np.ndarray, grid: np.ndarray) -> float:
            # ⟨T', φ⟩ = (-1)^k ⟨T, φ^(k)⟩
            
            # 테스트함수의 수치미분
            dx = grid[1] - grid[0]
            phi_derivative = test_function.copy()
            
            for _ in range(order):
                phi_derivative = np.gradient(phi_derivative, dx)
            
            return (-1)**order * distribution(phi_derivative, grid)
        
        return derivative_action

class SobolevSpace:
    """소볼레프 공간 클래스"""
    
    def __init__(self, domain: Tuple[float, float] = (-1, 1), order: int = 1, p: float = 2):
        self.domain = domain
        self.order = order  # k in W^{k,p}
        self.p = p
        
    def weak_derivative(self, u: np.ndarray, grid: np.ndarray, order: int = 1) -> np.ndarray:
        """약미분 계산"""
        dx = grid[1] - grid[0]
        
        # 수치적 약미분 (유한차분법)
        derivative = u.copy()
        for _ in range(order):
            derivative = np.gradient(derivative, dx)
        
        return derivative
    
    def sobolev_norm(self, u: np.ndarray, grid: np.ndarray) -> float:
        """소볼레프 노름 계산"""
        dx = grid[1] - grid[0]
        norm_squared = 0.0
        
        current_derivative = u.copy()
        for k in range(self.order + 1):
            if self.p == 2:
                # L² 노름
                norm_squared += integrate.simpson(current_derivative**2, dx=dx)
            elif self.p == 1:
                # L¹ 노름의 p제곱
                norm_squared += integrate.simpson(np.abs(current_derivative), dx=dx)**self.p
            else:
                # L^p 노름의 p제곱
                norm_squared += integrate.simpson(np.abs(current_derivative)**self.p, dx=dx)
            
            if k < self.order:
                current_derivative = np.gradient(current_derivative, dx)
        
        return norm_squared**(1/self.p) if self.p >= 1 else norm_squared
    
    def embedding_theorem(self, u: np.ndarray, grid: np.ndarray) -> Dict:
        """소볼레프 매장정리 검증"""
        n = self.dimension if hasattr(self, 'dimension') else 1
        k = self.order
        p = self.p
        
        results = {}
        
        # 매장 조건 확인
        if k * p < n:
            # W^{k,p} ↪ L^q with 1/q = 1/p - k/n
            q = p * n / (n - k * p)
            results['embedding_space'] = f'L^{q:.2f}'
            results['embedding_condition'] = f'kp = {k*p} < n = {n}'
        elif k * p > n:
            # W^{k,p} ↪ C^{k-[n/p]-1}
            regularity = k - int(n/p) - 1
            results['embedding_space'] = f'C^{regularity}'
            results['embedding_condition'] = f'kp = {k*p} > n = {n}'
        else:
            results['embedding_space'] = 'borderline case'
            results['embedding_condition'] = f'kp = {k*p} = n = {n}'
        
        # 실제 노름 계산
        sobolev_norm = self.sobolev_norm(u, grid)
        results['sobolev_norm'] = sobolev_norm
        
        return results
    
    def trace_theorem(self, u: np.ndarray, grid: np.ndarray) -> Dict:
        """추적정리 - 경계값의 존재성"""
        # 1차원에서는 경계가 양 끝점
        boundary_values = [u[0], u[-1]]
        
        # 추적 노름 (경계값의 소볼레프 노름)
        if self.order >= 1:
            trace_norm = sum(abs(val) for val in boundary_values)
            sobolev_norm = self.sobolev_norm(u, grid)
            
            return {
                'boundary_values': boundary_values,
                'trace_norm': trace_norm,
                'sobolev_norm': sobolev_norm,
                'trace_bound': trace_norm <= sobolev_norm  # 추적 부등식
            }
        else:
            return {'message': '추적정리는 order ≥ 1에서 적용됩니다'}

class SpectralTheory:
    """스펙트럼 이론 클래스"""
    
    def __init__(self, operator_matrix: np.ndarray):
        self.operator = operator_matrix
        self.eigenvalues = None
        self.eigenvectors = None
        
    def compute_spectrum(self) -> Dict:
        """스펙트럼 계산"""
        if self.operator_matrix.shape[0] != self.operator_matrix.shape[1]:
            return {'error': '정사각 행렬이 아닙니다'}
        
        # 고유값과 고유벡터 계산
        eigenvals, eigenvecs = linalg.eig(self.operator)
        
        self.eigenvalues = eigenvals
        self.eigenvectors = eigenvecs
        
        # 스펙트럼 분류
        point_spectrum = []  # 고유값들
        approximate_spectrum = []  # 근사적 고유값들
        
        tolerance = 1e-12
        
        for i, val in enumerate(eigenvals):
            # 정확한 고유값인지 검사
            residual = self.operator @ eigenvecs[:, i] - val * eigenvecs[:, i]
            residual_norm = np.linalg.norm(residual)
            
            if residual_norm < tolerance:
                point_spectrum.append(val)
            else:
                approximate_spectrum.append(val)
        
        return {
            'eigenvalues': eigenvals,
            'eigenvectors': eigenvecs,
            'point_spectrum': point_spectrum,
            'approximate_spectrum': approximate_spectrum,
            'spectral_radius': max(abs(val) for val in eigenvals),
            'condition_number': np.linalg.cond(self.operator)
        }
    
    def spectral_decomposition(self) -> Dict:
        """스펙트럼 분해"""
        if self.eigenvalues is None:
            self.compute_spectrum()
        
        # 대각화 시도
        try:
            # A = PDP⁻¹ 형태로 분해
            D = np.diag(self.eigenvalues)
            P = self.eigenvectors
            P_inv = linalg.inv(P)
            
            # 검증
            reconstructed = P @ D @ P_inv
            reconstruction_error = np.linalg.norm(reconstructed - self.operator)
            
            return {
                'diagonal_matrix': D,
                'change_of_basis': P,
                'inverse_basis': P_inv,
                'reconstruction_error': reconstruction_error,
                'is_diagonalizable': reconstruction_error < 1e-10
            }
            
        except linalg.LinAlgError:
            return {'error': '대각화 불가능'}
    
    def resolvent_analysis(self, lambda_value: complex, tolerance: float = 1e-10) -> Dict:
        """레졸벤트 분석"""
        try:
            # R_λ(T) = (λI - T)⁻¹
            lambda_I = lambda_value * np.eye(self.operator.shape[0])
            resolvent_matrix = lambda_I - self.operator
            
            # 조건수 확인
            cond_num = np.linalg.cond(resolvent_matrix)
            
            if cond_num > 1/tolerance:
                return {
                    'lambda': lambda_value,
                    'resolvent_exists': False,
                    'condition_number': cond_num,
                    'in_spectrum': True
                }
            
            resolvent = linalg.inv(resolvent_matrix)
            resolvent_norm = np.linalg.norm(resolvent)
            
            return {
                'lambda': lambda_value,
                'resolvent_exists': True,
                'resolvent_operator': resolvent,
                'resolvent_norm': resolvent_norm,
                'condition_number': cond_num,
                'in_spectrum': False
            }
            
        except linalg.LinAlgError:
            return {
                'lambda': lambda_value,
                'resolvent_exists': False,
                'in_spectrum': True
            }

class AnalyticSemigroup:
    """해석적 반군 클래스"""
    
    def __init__(self, generator: np.ndarray, domain_condition: Callable = None):
        self.generator = generator  # 무한소 생성원
        self.domain_condition = domain_condition
        
    def semigroup_at_time(self, t: float) -> np.ndarray:
        """시간 t에서의 반군 T(t) = exp(tA)"""
        if t < 0:
            raise ValueError("반군은 t ≥ 0에서만 정의됩니다")
        
        return linalg.expm(t * self.generator)
    
    def hille_yosida_verification(self) -> Dict:
        """힐레-요시다 정리 조건 확인"""
        results = {}
        
        # 조건 1: 생성원의 치밀정의역 (행렬의 경우 자동 만족)
        results['dense_domain'] = True
        
        # 조건 2: 레졸벤트 추정
        # ||(λI - A)⁻¹|| ≤ M/(λ - ω) for λ > ω
        
        omega = np.max(np.real(linalg.eigvals(self.generator)))
        results['growth_bound'] = omega
        
        lambda_values = np.linspace(omega + 0.1, omega + 10, 20)
        resolvent_norms = []
        
        for lam in lambda_values:
            try:
                resolvent = linalg.inv(lam * np.eye(self.generator.shape[0]) - self.generator)
                norm = np.linalg.norm(resolvent)
                resolvent_norms.append(norm)
                
                # 힐레-요시다 추정 확인
                expected_bound = 1 / (lam - omega)
                results[f'resolvent_estimate_lambda_{lam:.2f}'] = {
                    'actual_norm': norm,
                    'expected_bound': expected_bound,
                    'satisfies_estimate': norm <= 2 * expected_bound  # 여유분 포함
                }
            except linalg.LinAlgError:
                resolvent_norms.append(np.inf)
        
        results['resolvent_norms'] = resolvent_norms
        results['satisfies_hille_yosida'] = all(
            info.get('satisfies_estimate', False) 
            for key, info in results.items() 
            if key.startswith('resolvent_estimate_')
        )
        
        return results
    
    def analyticity_verification(self, max_time: float = 1.0, num_points: int = 20) -> Dict:
        """해석적 반군의 해석성 검증"""
        times = np.linspace(0.01, max_time, num_points)  # t=0 제외
        
        results = {'is_analytic': True, 'smoothness_data': []}
        
        for t in times:
            T_t = self.semigroup_at_time(t)
            
            # 해석성의 수치적 지표들
            # 1. 조건수가 너무 나쁘지 않아야 함
            cond_num = np.linalg.cond(T_t)
            
            # 2. 생성원의 거듭제곱들이 모두 유계여야 함
            powers_bounded = True
            for k in range(1, 5):
                A_k = linalg.matrix_power(self.generator, k)
                if np.linalg.norm(A_k) > 1e10:  # 임계값
                    powers_bounded = False
                    break
            
            results['smoothness_data'].append({
                'time': t,
                'condition_number': cond_num,
                'powers_bounded': powers_bounded,
                'operator_norm': np.linalg.norm(T_t)
            })
            
            if cond_num > 1e12 or not powers_bounded:
                results['is_analytic'] = False
        
        return results
    
    def fractional_powers(self, alpha: float) -> Dict:
        """분수지수 A^α 계산"""
        if alpha <= 0 or alpha >= 1:
            return {'error': 'α ∈ (0,1) 범위여야 합니다'}
        
        # 고유값 분해를 통한 분수지수
        eigenvals, eigenvecs = linalg.eig(self.generator)
        
        # 고유값들이 음수여야 함 (안정성)
        if not all(np.real(val) <= 0 for val in eigenvals):
            return {'error': '생성원의 고유값이 음수가 아닙니다'}
        
        # A^α = P D^α P⁻¹
        fractional_eigenvals = eigenvals ** alpha
        D_alpha = np.diag(fractional_eigenvals)
        
        try:
            P_inv = linalg.inv(eigenvecs)
            A_alpha = eigenvecs @ D_alpha @ P_inv
            
            return {
                'fractional_power': A_alpha,
                'fractional_eigenvalues': fractional_eigenvals,
                'alpha': alpha,
                'operator_norm': np.linalg.norm(A_alpha)
            }
        except linalg.LinAlgError:
            return {'error': '고유벡터 행렬이 특이합니다'}

class NonlinearFunctionalAnalysis:
    """비선형 함수해석학 클래스"""
    
    @staticmethod
    def banach_fixed_point(mapping: Callable, initial_guess: np.ndarray, 
                          contraction_constant: float = 0.9, max_iterations: int = 100,
                          tolerance: float = 1e-10) -> Dict:
        """바나흐 고정점 정리"""
        x = initial_guess.copy()
        iterations = []
        
        for i in range(max_iterations):
            x_new = mapping(x)
            error = np.linalg.norm(x_new - x)
            iterations.append({'iteration': i, 'point': x.copy(), 'error': error})
            
            if error < tolerance:
                return {
                    'fixed_point': x_new,
                    'converged': True,
                    'iterations': i + 1,
                    'final_error': error,
                    'iteration_history': iterations,
                    'contraction_verified': error <= contraction_constant * np.linalg.norm(x - initial_guess)
                }
            
            x = x_new
        
        return {
            'fixed_point': x,
            'converged': False,
            'iterations': max_iterations,
            'final_error': np.linalg.norm(mapping(x) - x),
            'iteration_history': iterations
        }
    
    @staticmethod
    def brouwer_degree(mapping: Callable, domain_center: np.ndarray, 
                      domain_radius: float, target_point: np.ndarray,
                      num_boundary_points: int = 100) -> Dict:
        """브라우어 차수 계산 (2차원 근사)"""
        if len(domain_center) != 2:
            return {'error': '2차원에서만 구현됨'}
        
        # 경계 원 위의 점들
        theta = np.linspace(0, 2*np.pi, num_boundary_points, endpoint=False)
        boundary_points = []
        winding_vectors = []
        
        for t in theta:
            # 경계점
            boundary_point = domain_center + domain_radius * np.array([np.cos(t), np.sin(t)])
            boundary_points.append(boundary_point)
            
            # 사상의 값에서 타겟점으로의 벡터
            mapped_point = mapping(boundary_point)
            vector_to_target = mapped_point - target_point
            winding_vectors.append(vector_to_target)
        
        # 권선수 계산 (간단한 근사)
        angles = []
        for vec in winding_vectors:
            if np.linalg.norm(vec) > 1e-10:
                angle = np.arctan2(vec[1], vec[0])
                angles.append(angle)
        
        # 각도 차이의 합
        total_angle_change = 0
        for i in range(len(angles)):
            angle_diff = angles[(i+1) % len(angles)] - angles[i]
            # -π와 π 사이로 정규화
            while angle_diff > np.pi:
                angle_diff -= 2*np.pi
            while angle_diff < -np.pi:
                angle_diff += 2*np.pi
            total_angle_change += angle_diff
        
        degree = int(round(total_angle_change / (2*np.pi)))
        
        return {
            'degree': degree,
            'total_angle_change': total_angle_change,
            'boundary_points': boundary_points,
            'winding_vectors': winding_vectors,
            'target_point': target_point
        }
    
    def monotone_operator_analysis(self, operator: Callable, test_points: List[np.ndarray]) -> Dict:
        """단조 연산자 분석"""
        results = {'is_monotone': True, 'monotonicity_data': []}
        
        # 모든 점 쌍에 대해 단조성 조건 확인
        for i, x in enumerate(test_points):
            for j, y in enumerate(test_points):
                if i >= j:
                    continue
                    
                try:
                    Tx = operator(x)
                    Ty = operator(y)
                    
                    # ⟨Tx - Ty, x - y⟩ ≥ 0
                    monotonicity_product = np.dot(Tx - Ty, x - y)
                    
                    results['monotonicity_data'].append({
                        'point_pair': (i, j),
                        'monotonicity_product': monotonicity_product,
                        'satisfies_monotonicity': monotonicity_product >= -1e-10  # 수치 오차 허용
                    })
                    
                    if monotonicity_product < -1e-10:
                        results['is_monotone'] = False
                        
                except Exception as e:
                    results['monotonicity_data'].append({
                        'point_pair': (i, j),
                        'error': str(e)
                    })
        
        return results

class BesovSpace:
    """베소프 공간 클래스"""
    
    def __init__(self, s: float, p: float, q: float):
        self.s = s  # 매끄러움 지수
        self.p = p  # Lp 지수  
        self.q = q  # 시퀀스 공간 지수
        
    def difference_operator(self, f: np.ndarray, h: float, grid: np.ndarray) -> np.ndarray:
        """차분 연산자 Δₕf(x) = f(x+h) - f(x)"""
        # 평행이동과 차분
        shifted_grid = grid + h
        f_shifted = np.interp(shifted_grid, grid, f, left=0, right=0)
        return f_shifted - f
    
    def besov_seminorm(self, f: np.ndarray, grid: np.ndarray, 
                      order: int = 1, max_h: float = 1.0, num_h: int = 50) -> float:
        """베소프 반노름 계산"""
        h_values = np.logspace(-3, np.log10(max_h), num_h)
        integrand_values = []
        
        for h in h_values:
            # |Δₕf|_Lp
            diff = self.difference_operator(f, h, grid)
            
            if self.p == np.inf:
                lp_norm = np.max(np.abs(diff))
            else:
                dx = grid[1] - grid[0]
                lp_norm = (integrate.simpson(np.abs(diff)**self.p, dx=dx))**(1/self.p)
            
            # t^{-s} |Δₜf|_Lp
            weighted_norm = h**(-self.s) * lp_norm
            integrand_values.append(weighted_norm)
        
        # (∫₀^∞ [t^{-s}|Δₜf|_Lp]^q dt/t)^{1/q}
        if self.q == np.inf:
            return max(integrand_values)
        else:
            # 로그 스케일에서 적분
            log_h = np.log(h_values)
            integrand_q = np.array(integrand_values)**self.q
            integral = integrate.simpson(integrand_q, log_h)  # dt/t = d(log t)
            return integral**(1/self.q)
    
    def besov_norm(self, f: np.ndarray, grid: np.ndarray) -> float:
        """베소프 노름 ||f||_{B^s_{p,q}}"""
        # Lp 노름
        dx = grid[1] - grid[0]
        if self.p == np.inf:
            lp_norm = np.max(np.abs(f))
        else:
            lp_norm = (integrate.simpson(np.abs(f)**self.p, dx=dx))**(1/self.p)
        
        # 베소프 반노름
        seminorm = self.besov_seminorm(f, grid)
        
        return lp_norm + seminorm
    
    def embedding_relations(self) -> Dict:
        """베소프 공간의 매장관계"""
        results = {}
        
        # B^s_{p,q₁} ↪ B^s_{p,q₂} for q₁ ≤ q₂
        results['monotonicity_in_q'] = f"B^{self.s}_{{{self.p},{self.q}}} decreases as q increases"
        
        # 소볼레프 공간과의 관계
        if self.p == 2 and self.q == 2:
            results['sobolev_relation'] = f"B^{self.s}_{{2,2}} = H^{self.s}"
        
        # 연속함수공간과의 관계
        if self.s > 1/self.p:
            results['continuous_embedding'] = f"B^{self.s}_{{{self.p},{self.q}}} ↪ C^{{{self.s - 1/self.p:.2f}}}"
        
        return results

class RKHSTheory:
    """재생핵 힐버트공간 이론"""
    
    def __init__(self, kernel: Callable, input_space: np.ndarray):
        self.kernel = kernel
        self.input_space = input_space
        self.gram_matrix = None
        
    def gram_matrix_computation(self) -> np.ndarray:
        """그람 행렬 K(xᵢ, xⱼ) 계산"""
        n = len(self.input_space)
        gram = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                gram[i, j] = self.kernel(self.input_space[i], self.input_space[j])
        
        self.gram_matrix = gram
        return gram
    
    def reproducing_property_verification(self, test_function: np.ndarray) -> Dict:
        """재생성질 ⟨f, K(·,x)⟩ = f(x) 검증"""
        if self.gram_matrix is None:
            self.gram_matrix_computation()
        
        results = {'reproducing_errors': []}
        
        for i, x in enumerate(self.input_space):
            # K(·, x) represented by i-th column of Gram matrix
            kernel_function = self.gram_matrix[:, i]
            
            # Inner product ⟨f, K(·,x)⟩
            inner_product = np.dot(test_function, kernel_function)
            
            # Should equal f(x)
            function_value = test_function[i]
            error = abs(inner_product - function_value)
            
            results['reproducing_errors'].append({
                'point_index': i,
                'inner_product': inner_product,
                'function_value': function_value,
                'error': error
            })
        
        max_error = max(data['error'] for data in results['reproducing_errors'])
        results['max_error'] = max_error
        results['satisfies_reproducing_property'] = max_error < 1e-10
        
        return results
    
    def feature_map_analysis(self) -> Dict:
        """특성사상 분석"""
        if self.gram_matrix is None:
            self.gram_matrix_computation()
        
        # 고유값 분해로 특성사상 구성
        eigenvals, eigenvecs = linalg.eigh(self.gram_matrix)
        
        # 양수 고유값만 사용
        positive_mask = eigenvals > 1e-12
        positive_eigenvals = eigenvals[positive_mask]
        positive_eigenvecs = eigenvecs[:, positive_mask]
        
        # Φ(x) = [√λ₁v₁(x), √λ₂v₂(x), ...]
        feature_dimension = len(positive_eigenvals)
        feature_matrix = positive_eigenvecs @ np.diag(np.sqrt(positive_eigenvals))
        
        # 커널 재구성 검증
        reconstructed_kernel = feature_matrix @ feature_matrix.T
        reconstruction_error = np.linalg.norm(reconstructed_kernel - self.gram_matrix)
        
        return {
            'feature_dimension': feature_dimension,
            'positive_eigenvalues': positive_eigenvals,
            'feature_matrix': feature_matrix,
            'reconstruction_error': reconstruction_error,
            'effective_rank': np.sum(eigenvals > 1e-6 * eigenvals[0])
        }
    
    def representer_theorem_verification(self, training_data: List[Tuple], 
                                       regularization: float = 1e-3) -> Dict:
        """표현자 정리 검증"""
        # 훈련 데이터: [(x₁, y₁), (x₂, y₂), ...]
        X = np.array([x for x, y in training_data])
        y = np.array([y for x, y in training_data])
        
        if self.gram_matrix is None:
            self.gram_matrix_computation()
        
        # 최적 계수 α = (K + λI)⁻¹y
        regularized_gram = self.gram_matrix + regularization * np.eye(len(X))
        
        try:
            alpha = linalg.solve(regularized_gram, y)
            
            # 최적 함수 f*(x) = Σ αᵢ K(x, xᵢ)
            def optimal_function(x):
                return sum(alpha[i] * self.kernel(x, X[i]) for i in range(len(X)))
            
            # 훈련 오차 계산
            predictions = [optimal_function(X[i]) for i in range(len(X))]
            training_error = np.mean((np.array(predictions) - y)**2)
            
            # 정규화 항
            regularization_term = alpha.T @ self.gram_matrix @ alpha
            
            return {
                'optimal_coefficients': alpha,
                'optimal_function': optimal_function,
                'training_error': training_error,
                'regularization_term': regularization_term,
                'total_objective': training_error + regularization * regularization_term
            }
            
        except linalg.LinAlgError:
            return {'error': '정칙화된 그람 행렬이 특이합니다'}

class VariationalInequality:
    """변분 부등식 클래스"""
    
    def __init__(self, operator: Callable, constraint_set: Callable, 
                 projection: Callable):
        self.operator = operator  # A(x)
        self.constraint_set = constraint_set  # K
        self.projection = projection  # P_K(x)
        
    def solve_vi(self, initial_point: np.ndarray, max_iterations: int = 1000,
                step_size: float = 0.01, tolerance: float = 1e-8) -> Dict:
        """변분 부등식 해결: ⟨A(x*), y - x*⟩ ≥ 0 for all y ∈ K"""
        x = initial_point.copy()
        iterations = []
        
        for i in range(max_iterations):
            # 투영 그래디언트 방법
            # x_{k+1} = P_K(x_k - α A(x_k))
            
            Ax = self.operator(x)
            gradient_step = x - step_size * Ax
            x_new = self.projection(gradient_step)
            
            # 변분 부등식 조건 확인
            vi_residual = self.check_vi_condition(x_new)
            
            # 수렴 판정
            step_norm = np.linalg.norm(x_new - x)
            iterations.append({
                'iteration': i,
                'point': x.copy(),
                'vi_residual': vi_residual,
                'step_norm': step_norm
            })
            
            if step_norm < tolerance and vi_residual < tolerance:
                return {
                    'solution': x_new,
                    'converged': True,
                    'iterations': i + 1,
                    'final_residual': vi_residual,
                    'iteration_history': iterations[-min(10, len(iterations)):]  # 마지막 10개만
                }
            
            x = x_new
        
        return {
            'solution': x,
            'converged': False,
            'iterations': max_iterations,
            'final_residual': self.check_vi_condition(x),
            'iteration_history': iterations[-10:]
        }
    
    def check_vi_condition(self, x: np.ndarray, num_test_points: int = 20) -> float:
        """변분 부등식 조건 ⟨A(x), y - x⟩ ≥ 0 확인"""
        if not self.constraint_set(x):
            return float('inf')  # x가 제약집합에 없으면 비허용
        
        Ax = self.operator(x)
        max_violation = 0.0
        
        # 제약집합 내의 여러 점들에서 조건 확인
        for _ in range(num_test_points):
            # 제약집합 내 임의 점 생성 (간단한 방법)
            y_candidate = x + 0.1 * np.random.randn(*x.shape)
            y = self.projection(y_candidate)  # 제약집합으로 투영
            
            if self.constraint_set(y):
                vi_value = np.dot(Ax, y - x)
                if vi_value < 0:
                    max_violation = max(max_violation, -vi_value)
        
        return max_violation

class AdvancedFunctionalAnalysisVisualizer:
    """고급 함수해석학 시각화 클래스"""
    
    def __init__(self):
        self.fig_size = (15, 12)
        
    def plot_spectral_analysis(self, spectral_data: Dict) -> plt.Figure:
        """스펙트럼 분석 시각화"""
        fig, axes = plt.subplots(2, 2, figsize=self.fig_size)
        
        eigenvals = spectral_data['eigenvalues']
        
        # 고유값 분포
        axes[0, 0].scatter(np.real(eigenvals), np.imag(eigenvals), 
                          c=range(len(eigenvals)), cmap='viridis', s=100)
        axes[0, 0].axhline(y=0, color='k', linestyle='--', alpha=0.5)
        axes[0, 0].axvline(x=0, color='k', linestyle='--', alpha=0.5)
        axes[0, 0].set_xlabel('Real Part')
        axes[0, 0].set_ylabel('Imaginary Part')
        axes[0, 0].set_title('Eigenvalue Distribution in Complex Plane')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 고유값 크기
        eigenval_magnitudes = np.abs(eigenvals)
        axes[0, 1].bar(range(len(eigenvals)), eigenval_magnitudes, alpha=0.7)
        axes[0, 1].set_xlabel('Eigenvalue Index')
        axes[0, 1].set_ylabel('|λᵢ|')
        axes[0, 1].set_title('Eigenvalue Magnitudes')
        axes[0, 1].set_yscale('log')
        
        # 스펙트럼 반지름과 조건수
        spectral_radius = spectral_data['spectral_radius']
        condition_number = spectral_data['condition_number']
        
        metrics = ['Spectral Radius', 'Condition Number', 'Largest |λ|', 'Smallest |λ|']
        values = [spectral_radius, condition_number, max(eigenval_magnitudes), min(eigenval_magnitudes)]
        
        axes[1, 0].bar(metrics, np.log10(values), alpha=0.7)
        axes[1, 0].set_ylabel('log₁₀(value)')
        axes[1, 0].set_title('Spectral Properties (log scale)')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 고유벡터의 첫 번째 성분들
        if 'eigenvectors' in spectral_data:
            eigenvecs = spectral_data['eigenvectors']
            first_components = eigenvecs[0, :] if eigenvecs.shape[0] > 0 else []
            
            axes[1, 1].scatter(range(len(first_components)), np.real(first_components), 
                             label='Real part', alpha=0.7)
            axes[1, 1].scatter(range(len(first_components)), np.imag(first_components), 
                             label='Imaginary part', alpha=0.7)
            axes[1, 1].set_xlabel('Eigenvector Index')
            axes[1, 1].set_ylabel('First Component Value')
            axes[1, 1].set_title('First Components of Eigenvectors')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_semigroup_evolution(self, semigroup: AnalyticSemigroup, 
                               initial_vector: np.ndarray, max_time: float = 2.0) -> plt.Figure:
        """반군의 시간 발전 시각화"""
        fig, axes = plt.subplots(2, 2, figsize=self.fig_size)
        
        times = np.linspace(0.01, max_time, 50)
        evolution_data = []
        norms = []
        
        for t in times:
            T_t = semigroup.semigroup_at_time(t)
            evolved_vector = T_t @ initial_vector
            evolution_data.append(evolved_vector)
            norms.append(np.linalg.norm(evolved_vector))
        
        evolution_matrix = np.array(evolution_data).T
        
        # 시간에 따른 성분별 진화
        for i in range(min(5, len(initial_vector))):  # 최대 5개 성분만
            axes[0, 0].plot(times, evolution_matrix[i, :], label=f'Component {i+1}')
        axes[0, 0].set_xlabel('Time t')
        axes[0, 0].set_ylabel('Component Value')
        axes[0, 0].set_title('Semigroup Evolution: T(t)x₀')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 노름의 시간 변화
        axes[0, 1].plot(times, norms, 'b-', linewidth=2)
        axes[0, 1].set_xlabel('Time t')
        axes[0, 1].set_ylabel('||T(t)x₀||')
        axes[0, 1].set_title('Norm Evolution')
        axes[0, 1].set_yscale('log')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 힐레-요시다 검증 결과
        hy_data = semigroup.hille_yosida_verification()
        if 'resolvent_norms' in hy_data:
            omega = hy_data['growth_bound']
            lambda_vals = np.linspace(omega + 0.1, omega + 10, len(hy_data['resolvent_norms']))
            theoretical_bounds = 1 / (lambda_vals - omega)
            
            axes[1, 0].semilogy(lambda_vals, hy_data['resolvent_norms'], 'bo-', label='Actual')
            axes[1, 0].semilogy(lambda_vals, theoretical_bounds, 'r--', label='H-Y Bound')
            axes[1, 0].set_xlabel('λ')
            axes[1, 0].set_ylabel('||(λI - A)⁻¹||')
            axes[1, 0].set_title('Hille-Yosida Resolvent Estimates')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # 해석성 검증
        analyticity_data = semigroup.analyticity_verification()
        if 'smoothness_data' in analyticity_data:
            smoothness_times = [data['time'] for data in analyticity_data['smoothness_data']]
            condition_numbers = [data['condition_number'] for data in analyticity_data['smoothness_data']]
            
            axes[1, 1].semilogy(smoothness_times, condition_numbers, 'go-')
            axes[1, 1].set_xlabel('Time t')
            axes[1, 1].set_ylabel('Condition Number')
            axes[1, 1].set_title('Analyticity: Condition Number vs Time')
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_fixed_point_iteration(self, fixed_point_data: Dict) -> plt.Figure:
        """고정점 반복 시각화"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        history = fixed_point_data['iteration_history']
        iterations = [data['iteration'] for data in history]
        errors = [data['error'] for data in history]
        
        # 오차의 수렴
        axes[0].semilogy(iterations, errors, 'bo-', markersize=4)
        axes[0].set_xlabel('Iteration')
        axes[0].set_ylabel('||xₖ₊₁ - xₖ||')
        axes[0].set_title('Fixed Point Convergence')
        axes[0].grid(True, alpha=0.3)
        
        # 점들의 궤적 (2차원인 경우)
        if len(history) > 0 and len(history[0]['point']) == 2:
            points = np.array([data['point'] for data in history])
            
            axes[1].plot(points[:, 0], points[:, 1], 'bo-', markersize=4, alpha=0.7)
            axes[1].scatter(points[0, 0], points[0, 1], c='green', s=100, 
                           marker='s', label='Start', zorder=5)
            
            if fixed_point_data['converged']:
                final_point = fixed_point_data['fixed_point']
                axes[1].scatter(final_point[0], final_point[1], c='red', s=100, 
                               marker='*', label='Fixed Point', zorder=5)
            
            axes[1].set_xlabel('x₁')
            axes[1].set_ylabel('x₂')
            axes[1].set_title('Fixed Point Iteration Trajectory')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig

# 실제 사용 예시와 테스트
def demonstrate_advanced_functional_analysis():
    """고급 함수해석학 시연"""
    print("=== Day 61: 함수해석학 고급 주제 시연 ===\n")
    
    # 1. 국소볼록공간 예시
    print("1. 국소볼록공간 분석")
    print("-" * 40)
    
    # 반노름족 정의
    seminorms = [
        lambda x: np.linalg.norm(x, ord=1),      # L¹ 반노름
        lambda x: np.linalg.norm(x, ord=2),      # L² 반노름  
        lambda x: np.linalg.norm(x, ord=np.inf)  # L∞ 반노름
    ]
    
    lcs = LocallyConvexSpace(seminorms, dimension=3)
    
    # 테스트 점들
    test_points = [np.array([1, 2, 3]), np.array([-1, 0, 1]), np.array([0.5, -0.5, 2])]
    test_scalars = [0.5, 1.5, -0.5]
    
    continuity_result = lcs.verify_vector_operations_continuity(test_points, test_scalars)
    print(f"벡터연산 연속성: {continuity_result}")
    
    # 약위상 수렴성 테스트
    convergent_sequence = [np.array([1/n, 2/n, 3/n]) for n in range(1, 21)]
    limit_point = np.array([0, 0, 0])
    
    functionals = [
        lambda x: x[0],  # 첫 번째 좌표 투영
        lambda x: x[1],  # 두 번째 좌표 투영
        lambda x: np.sum(x)  # 합 함수
    ]
    
    weak_conv = lcs.weak_topology_convergence(convergent_sequence, limit_point, functionals)
    print(f"약위상 수렴성: {weak_conv['converges_weakly']}")
    print()
    
    # 2. 분포이론
    print("2. 분포이론과 일반화된 함수")
    print("-" * 40)
    
    dist_theory = DistributionTheory(dimension=1)
    test_func_data = dist_theory.test_function_space(support_radius=1.0, grid_size=200)
    
    # 디랙 델타 분포
    delta_0 = dist_theory.dirac_delta_distribution(point=0.0)
    delta_action = delta_0(test_func_data['test_function'], test_func_data['grid'])
    print(f"디랙 델타 작용: δ₀[φ] = {delta_action:.6f}")
    
    # 디랙 델타의 미분
    delta_prime = dist_theory.distribution_derivative(delta_0, order=1)
    delta_prime_action = delta_prime(test_func_data['test_function'], test_func_data['grid'])
    print(f"디랙 델타 미분: δ'₀[φ] = {delta_prime_action:.6f}")
    
    # 헤비사이드 분포
    heaviside = dist_theory.heaviside_distribution()
    heaviside_action = heaviside(test_func_data['test_function'], test_func_data['grid'])
    print(f"헤비사이드 작용: H[φ] = {heaviside_action:.6f}")
    print()
    
    # 3. 소볼레프 공간
    print("3. 소볼레프 공간과 약해 이론")
    print("-" * 40)
    
    # 테스트 함수 생성
    grid = np.linspace(-1, 1, 200)
    u = np.sin(np.pi * grid) * np.exp(-grid**2)  # 매끄러운 함수
    
    sobolev_space = SobolevSpace(domain=(-1, 1), order=2, p=2)
    
    # 소볼레프 노름 계산
    sobolev_norm = sobolev_space.sobolev_norm(u, grid)
    print(f"소볼레프 노름 ||u||_{{H²}}: {sobolev_norm:.6f}")
    
    # 매장정리 검증
    embedding_result = sobolev_space.embedding_theorem(u, grid)
    print(f"매장공간: {embedding_result['embedding_space']}")
    print(f"매장조건: {embedding_result['embedding_condition']}")
    
    # 추적정리
    trace_result = sobolev_space.trace_theorem(u, grid)
    print(f"경계값: {trace_result['boundary_values']}")
    print(f"추적 부등식 만족: {trace_result['trace_bound']}")
    print()
    
    # 4. 스펙트럼 이론
    print("4. 스펙트럼 이론과 해석적 반군")
    print("-" * 40)
    
    # 예시 연산자 (안정한 행렬)
    A = np.array([[-2, 1, 0], 
                  [0, -3, 1], 
                  [0, 0, -1]])
    
    spectral_theory = SpectralTheory(A)
    spectrum_data = spectral_theory.compute_spectrum()
    
    print(f"고유값들: {spectrum_data['eigenvalues']}")
    print(f"스펙트럼 반지름: {spectrum_data['spectral_radius']:.6f}")
    
    # 해석적 반군
    semigroup = AnalyticSemigroup(A)
    hy_verification = semigroup.hille_yosida_verification()
    print(f"힐레-요시다 조건 만족: {hy_verification['satisfies_hille_yosida']}")
    
    # 분수지수
    fractional_power = semigroup.fractional_powers(alpha=0.5)
    if 'fractional_power' in fractional_power:
        print(f"A^{{1/2}} 노름: {fractional_power['operator_norm']:.6f}")
    print()
    
    # 5. 비선형 함수해석학
    print("5. 비선형 함수해석학과 고정점 정리")
    print("-" * 40)
    
    # 수축사상 예시
    def contraction_mapping(x):
        return 0.5 * np.tanh(x) + 0.1 * x
    
    initial_guess = np.array([1.0, -1.0])
    fixed_point_result = NonlinearFunctionalAnalysis.banach_fixed_point(
        contraction_mapping, initial_guess, contraction_constant=0.6, max_iterations=50
    )
    
    print(f"고정점 수렴: {fixed_point_result['converged']}")
    if fixed_point_result['converged']:
        print(f"고정점: {fixed_point_result['fixed_point']}")
        print(f"반복 횟수: {fixed_point_result['iterations']}")
    print()
    
    # 6. 베소프 공간
    print("6. 베소프 공간과 매끄러움")
    print("-" * 40)
    
    besov_space = BesovSpace(s=1.5, p=2, q=2)
    
    # 테스트 함수
    grid = np.linspace(0, 1, 100)
    test_func = np.sin(2*np.pi*grid) + 0.5*np.sin(8*np.pi*grid)
    
    besov_norm = besov_space.besov_norm(test_func, grid)
    print(f"베소프 노름 ||f||_{{B^{{1.5}}_{{2,2}}}}: {besov_norm:.6f}")
    
    embedding_info = besov_space.embedding_relations()
    for key, value in embedding_info.items():
        print(f"{key}: {value}")
    print()
    
    # 7. RKHS 이론
    print("7. 재생핵 힐버트공간 (RKHS)")
    print("-" * 40)
    
    # 가우시안 커널
    def gaussian_kernel(x, y, sigma=0.5):
        return np.exp(-np.linalg.norm(x - y)**2 / (2 * sigma**2))
    
    # 입력 공간
    input_points = np.linspace(-2, 2, 20).reshape(-1, 1)
    rkhs = RKHSTheory(lambda x, y: gaussian_kernel(x.flatten(), y.flatten()), input_points.flatten())
    
    # 그람 행렬
    gram = rkhs.gram_matrix_computation()
    print(f"그람 행렬 조건수: {np.linalg.cond(gram):.6f}")
    
    # 특성사상 분석
    feature_analysis = rkhs.feature_map_analysis()
    print(f"특성차원: {feature_analysis['feature_dimension']}")
    print(f"효과적 계수: {feature_analysis['effective_rank']}")
    print(f"재구성 오차: {feature_analysis['reconstruction_error']:.8f}")
    print()
    
    # 8. 변분 부등식
    print("8. 변분 부등식")
    print("-" * 40)
    
    # 단순한 2차원 예시
    def simple_operator(x):
        # A(x) = [2x₁ + x₂, x₁ + 3x₂]
        return np.array([2*x[0] + x[1], x[0] + 3*x[1]])
    
    def box_constraint(x, lower=-1, upper=1):
        return all(lower <= xi <= upper for xi in x)
    
    def box_projection(x, lower=-1, upper=1):
        return np.clip(x, lower, upper)
    
    vi = VariationalInequality(simple_operator, box_constraint, box_projection)
    
    initial_point = np.array([0.5, -0.3])
    vi_solution = vi.solve_vi(initial_point, max_iterations=100, step_size=0.1)
    
    print(f"변분 부등식 해 수렴: {vi_solution['converged']}")
    if vi_solution['converged']:
        print(f"해: {vi_solution['solution']}")
        print(f"반복 횟수: {vi_solution['iterations']}")
    print()
    
    return {
        'locally_convex_space': lcs,
        'distribution_theory': dist_theory,
        'sobolev_space': sobolev_space,
        'spectral_theory': spectral_theory,
        'semigroup': semigroup,
        'besov_space': besov_space,
        'rkhs': rkhs,
        'variational_inequality': vi,
        'results': {
            'continuity': continuity_result,
            'weak_convergence': weak_conv,
            'spectrum': spectrum_data,
            'fixed_point': fixed_point_result,
            'feature_analysis': feature_analysis,
            'vi_solution': vi_solution
        }
    }

# 시각화 함수
def create_comprehensive_visualization():
    """종합적인 함수해석학 시각화"""
    
    # 시연 실행
    demo_results = demonstrate_advanced_functional_analysis()
    
    # 시각화 객체 생성
    visualizer = AdvancedFunctionalAnalysisVisualizer()
    
    # 스펙트럼 분석 시각화
    spectrum_fig = visualizer.plot_spectral_analysis(demo_results['results']['spectrum'])
    spectrum_fig.suptitle('Spectral Theory Analysis', fontsize=16, fontweight='bold')
    
    # 반군 진화 시각화
    initial_vector = np.array([1, 0, 0])
    semigroup_fig = visualizer.plot_semigroup_evolution(
        demo_results['semigroup'], initial_vector, max_time=2.0
    )
    semigroup_fig.suptitle('Analytic Semigroup Evolution', fontsize=16, fontweight='bold')
    
    # 고정점 반복 시각화
    fixed_point_fig = visualizer.plot_fixed_point_iteration(demo_results['results']['fixed_point'])
    fixed_point_fig.suptitle('Fixed Point Iteration Analysis', fontsize=16, fontweight='bold')
    
    # 추가 함수해석학 개념들 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 베소프 공간의 매끄러움 비교
    grid = np.linspace(0, 1, 100)
    smooth_func = np.sin(2*np.pi*grid)
    rough_func = np.sign(np.sin(10*np.pi*grid)) * np.abs(np.sin(10*np.pi*grid))**0.3
    
    axes[0, 0].plot(grid, smooth_func, 'b-', label='Smooth (sin)', linewidth=2)
    axes[0, 0].plot(grid, rough_func, 'r-', label='Rough (sign)', linewidth=2)
    axes[0, 0].set_title('Functions with Different Smoothness')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 베소프 노름 비교
    besov_smooth = demo_results['besov_space'].besov_norm(smooth_func, grid)
    besov_rough = demo_results['besov_space'].besov_norm(rough_func, grid)
    
    axes[0, 1].bar(['Smooth Function', 'Rough Function'], [besov_smooth, besov_rough], 
                   color=['blue', 'red'], alpha=0.7)
    axes[0, 1].set_ylabel('Besov Norm')
    axes[0, 1].set_title('Besov Norm Comparison')
    axes[0, 1].set_yscale('log')
    
    # RKHS 특성사상 시각화
    feature_data = demo_results['results']['feature_analysis']
    if 'positive_eigenvalues' in feature_data:
        eigenvals = feature_data['positive_eigenvalues']
        axes[0, 2].semilogy(range(len(eigenvals)), eigenvals, 'go-')
        axes[0, 2].set_xlabel('Index')
        axes[0, 2].set_ylabel('Eigenvalue')
        axes[0, 2].set_title('RKHS Feature Space Eigenvalues')
        axes[0, 2].grid(True, alpha=0.3)
    
    # 분포의 작용 시각화
    grid = test_func_data['grid']
    test_function = test_func_data['test_function']
    
    axes[1, 0].plot(grid, test_function, 'b-', linewidth=2, label='Test Function φ')
    axes[1, 0].axvline(x=0, color='red', linestyle='--', linewidth=2, label='δ₀ support')
    axes[1, 0].set_xlabel('x')
    axes[1, 0].set_ylabel('φ(x)')
    axes[1, 0].set_title('Distribution Theory: Test Function')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 스펙트럼 반지름 vs 조건수
    spectrum_data = demo_results['results']['spectrum']
    metrics = ['Spectral Radius', 'Condition Number', 'Largest |λ|']
    values = [
        spectrum_data['spectral_radius'],
        spectrum_data['condition_number'],
        max(abs(val) for val in spectrum_data['eigenvalues'])
    ]
    
    axes[1, 1].bar(metrics, np.log10(values), alpha=0.7, color=['green', 'orange', 'purple'])
    axes[1, 1].set_ylabel('log₁₀(value)')
    axes[1, 1].set_title('Spectral Properties')
    axes[1, 1].tick_params(axis='x', rotation=30)
    
    # 변분 부등식 수렴
    vi_data = demo_results['results']['vi_solution']
    if 'iteration_history' in vi_data and vi_data['iteration_history']:
        iterations = [data['iteration'] for data in vi_data['iteration_history']]
        vi_residuals = [data['vi_residual'] for data in vi_data['iteration_history']]
        
        axes[1, 2].semilogy(iterations, vi_residuals, 'mo-', markersize=4)
        axes[1, 2].set_xlabel('Iteration')
        axes[1, 2].set_ylabel('VI Residual')
        axes[1, 2].set_title('Variational Inequality Convergence')
        axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig.suptitle('Day 61: Advanced Functional Analysis', fontsize=20, fontweight='bold', y=0.98)
    
    plt.show()
    
    return demo_results

if __name__ == "__main__":
    # 고급 함수해석학 시연 실행
    results = create_comprehensive_visualization()
    
    print("\n" + "="*80)
    print("고급 함수해석학 학습 완료!")
    print("="*80)
    print("\n주요 성과:")
    print("✓ 위상벡터공간과 국소볼록공간의 구조 이해")
    print("✓ 분포이론과 일반화된 함수의 작용 구현")
    print("✓ 소볼레프 공간과 약해 이론의 수치적 검증")
    print("✓ 스펙트럼 이론과 해석적 반군의 성질 분석")
    print("✓ 비선형 함수해석학과 고정점 정리 응용")
    print("✓ 베소프 공간의 매끄러움 측정")
    print("✓ RKHS 이론과 커널 방법의 수학적 토대")
    print("✓ 변분 부등식과 단조 연산자의 수치해법")
    print("\n이제 현대 최적화 이론의 가장 깊은 이론적 토대를 이해하게 되었습니다!")
    print("Day 62에서는 수치해석학과 계산수학으로 이어집니다.")