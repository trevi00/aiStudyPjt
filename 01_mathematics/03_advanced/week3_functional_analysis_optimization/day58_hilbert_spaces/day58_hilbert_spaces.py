"""
Day 58: 힐버트 공간과 내적공간 (Hilbert Spaces and Inner Product Spaces)
Week 3: Functional Analysis and Optimization

힐버트 공간의 기본 구조, 내적과 직교성, 리스-프레셰 표현정리,
투영정리, 푸리에 해석, RKHS, 그리고 스펙트럼 이론을 구현합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import minimize, fsolve
from scipy.integrate import quad, dblquad, solve_ivp
from scipy.sparse import diags, csr_matrix
from scipy.sparse.linalg import eigsh, spsolve
from scipy.interpolate import BSpline, splrep, splev
from scipy.special import eval_legendre, eval_hermite
import sympy as sp
from typing import Callable, Tuple, List, Optional, Dict, Any, Union
import warnings
warnings.filterwarnings('ignore')

class InnerProductSpace:
    """내적공간 클래스"""
    
    def __init__(self, inner_product: Callable, dimension: int,
                 field: str = 'real', space_name: str = "H"):
        """
        내적공간 초기화
        
        Args:
            inner_product: 내적 함수 <x, y>
            dimension: 차원 (유한차원의 경우)
            field: 'real' 또는 'complex'
            space_name: 공간 이름
        """
        self.inner_product = inner_product
        self.dimension = dimension
        self.field = field
        self.name = space_name
        self.eps = 1e-12
    
    def norm(self, x: np.ndarray) -> float:
        """유도된 노름 ||x|| = √<x,x>"""
        return np.sqrt(np.real(self.inner_product(x, x)))
    
    def distance(self, x: np.ndarray, y: np.ndarray) -> float:
        """거리 d(x,y) = ||x-y||"""
        return self.norm(x - y)
    
    def angle(self, x: np.ndarray, y: np.ndarray) -> float:
        """두 벡터 사이의 각도"""
        cos_theta = np.real(self.inner_product(x, y)) / (self.norm(x) * self.norm(y))
        cos_theta = np.clip(cos_theta, -1, 1)  # 수치 안정성
        return np.arccos(cos_theta)
    
    def is_orthogonal(self, x: np.ndarray, y: np.ndarray, 
                     tolerance: float = 1e-10) -> bool:
        """직교성 확인"""
        return abs(self.inner_product(x, y)) < tolerance
    
    def verify_inner_product_axioms(self, test_vectors: List[np.ndarray],
                                   test_scalars: List[complex]) -> Dict[str, bool]:
        """내적 공리들 검증"""
        results = {}
        
        # 1. 선형성 (첫 번째 인수에서)
        linearity = True
        for x in test_vectors[:3]:
            for y in test_vectors[:3]:
                for z in test_vectors[:3]:
                    for alpha in test_scalars[:2]:
                        for beta in test_scalars[:2]:
                            # <αx + βy, z> = α<x,z> + β<y,z>
                            lhs = self.inner_product(alpha * x + beta * y, z)
                            rhs = alpha * self.inner_product(x, z) + beta * self.inner_product(y, z)
                            if abs(lhs - rhs) > 1e-10:
                                linearity = False
                                break
                        if not linearity:
                            break
                    if not linearity:
                        break
                if not linearity:
                    break
            if not linearity:
                break
        
        results['linearity'] = linearity
        
        # 2. 공액 대칭성 <x,y> = conj(<y,x>)
        conjugate_symmetry = True
        for x in test_vectors[:3]:
            for y in test_vectors[:3]:
                inner_xy = self.inner_product(x, y)
                inner_yx = self.inner_product(y, x)
                if abs(inner_xy - np.conj(inner_yx)) > 1e-10:
                    conjugate_symmetry = False
                    break
            if not conjugate_symmetry:
                break
        
        results['conjugate_symmetry'] = conjugate_symmetry
        
        # 3. 양의 정부호성
        positive_definite = True
        for x in test_vectors:
            inner_xx = self.inner_product(x, x)
            # <x,x> ≥ 0
            if np.real(inner_xx) < -1e-10:
                positive_definite = False
                break
            # <x,x> = 0 iff x = 0
            if np.allclose(x, 0) and abs(inner_xx) > 1e-10:
                positive_definite = False
                break
            if not np.allclose(x, 0) and abs(inner_xx) < 1e-10:
                positive_definite = False
                break
        
        results['positive_definite'] = positive_definite
        
        return results
    
    def cauchy_schwarz_test(self, test_vectors: List[np.ndarray]) -> Dict:
        """코시-슈바르츠 부등식 확인"""
        results = {}
        violations = 0
        max_ratio = 0
        
        for i, x in enumerate(test_vectors[:5]):
            for y in test_vectors[i:6]:
                if self.norm(x) > 0 and self.norm(y) > 0:
                    lhs = abs(self.inner_product(x, y))
                    rhs = self.norm(x) * self.norm(y)
                    ratio = lhs / rhs
                    
                    if ratio > 1 + 1e-10:  # 부등식 위반
                        violations += 1
                    
                    max_ratio = max(max_ratio, ratio)
        
        results['violations'] = violations
        results['max_ratio'] = max_ratio
        results['inequality_holds'] = violations == 0
        
        return results
    
    def parallelogram_law_test(self, test_vectors: List[np.ndarray]) -> Dict:
        """평행사변형 법칙 확인"""
        results = {}
        violations = 0
        max_error = 0
        
        for i, x in enumerate(test_vectors[:3]):
            for y in test_vectors[i:4]:
                # ||x+y||² + ||x-y||² = 2(||x||² + ||y||²)
                lhs = self.norm(x + y)**2 + self.norm(x - y)**2
                rhs = 2 * (self.norm(x)**2 + self.norm(y)**2)
                error = abs(lhs - rhs)
                
                if error > 1e-10:
                    violations += 1
                
                max_error = max(max_error, error)
        
        results['violations'] = violations
        results['max_error'] = max_error
        results['law_holds'] = violations == 0
        
        return results

class HilbertSpace(InnerProductSpace):
    """힐버트 공간 클래스 (완비 내적공간)"""
    
    def __init__(self, inner_product: Callable, dimension: int,
                 orthonormal_basis: Optional[List[np.ndarray]] = None,
                 field: str = 'real', space_name: str = "H"):
        super().__init__(inner_product, dimension, field, space_name)
        self.orthonormal_basis = orthonormal_basis or []
    
    def gram_schmidt(self, vectors: List[np.ndarray]) -> List[np.ndarray]:
        """그람-슈미트 정규직교화"""
        orthonormal = []
        
        for v in vectors:
            # 이미 구한 정규직교벡터들과의 투영 제거
            u = v.copy()
            for e in orthonormal:
                projection_coeff = self.inner_product(v, e)
                u = u - projection_coeff * e
            
            # 정규화
            norm_u = self.norm(u)
            if norm_u > self.eps:
                orthonormal.append(u / norm_u)
        
        return orthonormal
    
    def fourier_coefficients(self, x: np.ndarray, 
                           basis: Optional[List[np.ndarray]] = None) -> List[complex]:
        """푸리에 계수 계산"""
        if basis is None:
            basis = self.orthonormal_basis
        
        coefficients = []
        for e in basis:
            coeff = self.inner_product(x, e)
            coefficients.append(coeff)
        
        return coefficients
    
    def fourier_series_approximation(self, x: np.ndarray, 
                                   num_terms: int,
                                   basis: Optional[List[np.ndarray]] = None) -> np.ndarray:
        """푸리에 급수 근사"""
        if basis is None:
            basis = self.orthonormal_basis[:num_terms]
        else:
            basis = basis[:num_terms]
        
        coeffs = self.fourier_coefficients(x, basis)
        
        # 급수 합 계산
        approximation = np.zeros_like(x, dtype=complex)
        for coeff, e in zip(coeffs, basis):
            approximation += coeff * e
        
        if self.field == 'real':
            approximation = np.real(approximation)
        
        return approximation
    
    def bessel_inequality(self, x: np.ndarray,
                         basis: Optional[List[np.ndarray]] = None) -> Dict:
        """베셀 부등식 확인"""
        if basis is None:
            basis = self.orthonormal_basis
        
        coeffs = self.fourier_coefficients(x, basis)
        
        # Σ|<x,e_n>|² ≤ ||x||²
        left_side = sum(abs(c)**2 for c in coeffs)
        right_side = self.norm(x)**2
        
        return {
            'fourier_coefficients': coeffs,
            'sum_squared_coeffs': left_side,
            'norm_squared': right_side,
            'inequality_satisfied': left_side <= right_side + 1e-10,
            'equality_gap': right_side - left_side
        }
    
    def parseval_identity_test(self, x: np.ndarray,
                              basis: Optional[List[np.ndarray]] = None) -> Dict:
        """파세발 항등식 확인 (완전한 기저의 경우)"""
        bessel_result = self.bessel_inequality(x, basis)
        
        # 완전한 기저라면 등호가 성립해야 함
        equality_holds = bessel_result['equality_gap'] < 1e-10
        
        return {
            **bessel_result,
            'parseval_holds': equality_holds,
            'completeness_indicated': equality_holds
        }

class ProjectionOperator:
    """투영 연산자 클래스"""
    
    def __init__(self, hilbert_space: HilbertSpace, 
                 subspace_basis: List[np.ndarray]):
        """
        투영 연산자 초기화
        
        Args:
            hilbert_space: 힐버트 공간
            subspace_basis: 부분공간의 기저 (정규직교일 필요 없음)
        """
        self.space = hilbert_space
        # 그람-슈미트로 정규직교기저 생성
        self.orthonormal_basis = hilbert_space.gram_schmidt(subspace_basis)
    
    def project(self, x: np.ndarray) -> np.ndarray:
        """부분공간으로의 직교투영"""
        projection = np.zeros_like(x, dtype=complex)
        
        for e in self.orthonormal_basis:
            coeff = self.space.inner_product(x, e)
            projection += coeff * e
        
        if self.space.field == 'real':
            projection = np.real(projection)
        
        return projection
    
    def project_complement(self, x: np.ndarray) -> np.ndarray:
        """여직교공간으로의 투영"""
        return x - self.project(x)
    
    def is_projection(self, test_vectors: List[np.ndarray]) -> Dict:
        """투영 연산자의 성질 확인"""
        results = {}
        
        # P² = P (멱등성)
        idempotent = True
        for x in test_vectors[:5]:
            Px = self.project(x)
            PPx = self.project(Px)
            if self.space.distance(Px, PPx) > 1e-10:
                idempotent = False
                break
        
        results['idempotent'] = idempotent
        
        # P는 자기수반 <Px, y> = <x, Py>
        self_adjoint = True
        for x in test_vectors[:3]:
            for y in test_vectors[:3]:
                Px = self.project(x)
                Py = self.project(y)
                lhs = self.space.inner_product(Px, y)
                rhs = self.space.inner_product(x, Py)
                if abs(lhs - rhs) > 1e-10:
                    self_adjoint = False
                    break
            if not self_adjoint:
                break
        
        results['self_adjoint'] = self_adjoint
        
        # ||P|| ≤ 1 (수축성)
        operator_norm = 0
        for x in test_vectors:
            if self.space.norm(x) > 0:
                ratio = self.space.norm(self.project(x)) / self.space.norm(x)
                operator_norm = max(operator_norm, ratio)
        
        results['operator_norm'] = operator_norm
        results['contractive'] = operator_norm <= 1 + 1e-10
        
        return results
    
    def optimal_approximation_test(self, x: np.ndarray,
                                  test_points: List[np.ndarray]) -> Dict:
        """최적 근사 성질 확인"""
        projection = self.project(x)
        projection_distance = self.space.distance(x, projection)
        
        # 부분공간의 다른 점들과의 거리 비교
        min_other_distance = float('inf')
        for y in test_points:
            # y를 부분공간으로 투영해서 부분공간 내 점 만들기
            y_in_subspace = self.project(y)
            distance = self.space.distance(x, y_in_subspace)
            min_other_distance = min(min_other_distance, distance)
        
        return {
            'projection_distance': projection_distance,
            'min_other_distance': min_other_distance,
            'is_optimal': projection_distance <= min_other_distance + 1e-10
        }

class RieszRepresentation:
    """리스-프레셰 표현정리 구현"""
    
    def __init__(self, hilbert_space: HilbertSpace):
        self.space = hilbert_space
    
    def represent_functional(self, functional: Callable,
                           test_vectors: List[np.ndarray]) -> np.ndarray:
        """
        연속 선형 범함수의 리스 표현 찾기
        f(x) = <x, y>가 되는 y 찾기
        """
        # 최소제곱법으로 근사적으로 y 찾기
        # 실제로는 더 정교한 방법 필요
        
        if len(test_vectors) == 0:
            return np.zeros(self.space.dimension)
        
        # 선형 시스템 구성: Gy = b
        # G[i,j] = <test_vectors[i], test_vectors[j]>
        # b[i] = f(test_vectors[i])
        
        n = len(test_vectors)
        G = np.zeros((n, n), dtype=complex)
        b = np.zeros(n, dtype=complex)
        
        for i in range(n):
            b[i] = functional(test_vectors[i])
            for j in range(n):
                G[i, j] = self.space.inner_product(test_vectors[i], test_vectors[j])
        
        # 연립방정식 해결
        try:
            coeffs = np.linalg.solve(G, b)
            
            # y = Σ coeffs[i] * test_vectors[i]
            y = np.zeros_like(test_vectors[0], dtype=complex)
            for i, coeff in enumerate(coeffs):
                y += coeff * test_vectors[i]
            
            if self.space.field == 'real':
                y = np.real(y)
            
            return y
            
        except np.linalg.LinAlgError:
            # 특이행렬인 경우 의사역행렬 사용
            coeffs = np.linalg.pinv(G) @ b
            
            y = np.zeros_like(test_vectors[0], dtype=complex)
            for i, coeff in enumerate(coeffs):
                y += coeff * test_vectors[i]
            
            if self.space.field == 'real':
                y = np.real(y)
            
            return y
    
    def verify_representation(self, functional: Callable, 
                            representing_element: np.ndarray,
                            test_vectors: List[np.ndarray]) -> Dict:
        """리스 표현의 정확성 확인"""
        results = {}
        max_error = 0
        errors = []
        
        for x in test_vectors:
            # f(x) vs <x, y>
            functional_value = functional(x)
            inner_product_value = self.space.inner_product(x, representing_element)
            error = abs(functional_value - inner_product_value)
            
            errors.append(error)
            max_error = max(max_error, error)
        
        results['errors'] = errors
        results['max_error'] = max_error
        results['representation_accurate'] = max_error < 1e-6
        
        # 노름 비교: ||f||* = ||y||
        # 범함수 노름 추정 (sup{|f(x)| : ||x|| ≤ 1})
        functional_norm_estimate = 0
        for x in test_vectors:
            if self.space.norm(x) > 0:
                normalized_x = x / self.space.norm(x)
                functional_norm_estimate = max(functional_norm_estimate, 
                                             abs(functional(normalized_x)))
        
        element_norm = self.space.norm(representing_element)
        
        results['functional_norm_estimate'] = functional_norm_estimate
        results['element_norm'] = element_norm
        results['norm_match'] = abs(functional_norm_estimate - element_norm) < 1e-6
        
        return results

class FourierAnalysis:
    """푸리에 해석 클래스"""
    
    def __init__(self, interval: Tuple[float, float] = (-np.pi, np.pi)):
        """
        푸리에 해석 초기화
        
        Args:
            interval: 정의역 구간
        """
        self.a, self.b = interval
        self.length = self.b - self.a
    
    def l2_inner_product(self, f: Callable, g: Callable, 
                        num_points: int = 1000) -> complex:
        """L²[a,b] 내적 <f,g> = ∫ f(x) * conj(g(x)) dx"""
        x_vals = np.linspace(self.a, self.b, num_points)
        dx = (self.b - self.a) / num_points
        
        f_vals = np.array([f(x) for x in x_vals])
        g_vals = np.array([g(x) for x in x_vals])
        
        integrand = f_vals * np.conj(g_vals)
        return np.sum(integrand) * dx
    
    def l2_norm(self, f: Callable, num_points: int = 1000) -> float:
        """L² 노름"""
        return np.sqrt(np.real(self.l2_inner_product(f, f, num_points)))
    
    def trigonometric_system(self, n_max: int) -> List[Callable]:
        """삼각함수계 {1, cos(nx), sin(nx)}"""
        system = []
        
        # 상수함수
        def const_func(x):
            return 1.0 / np.sqrt(self.length)
        system.append(const_func)
        
        # 코사인 함수들
        for n in range(1, n_max + 1):
            def cos_func(x, n=n):
                return np.sqrt(2/self.length) * np.cos(2*np.pi*n*x/self.length)
            system.append(cos_func)
        
        # 사인 함수들
        for n in range(1, n_max + 1):
            def sin_func(x, n=n):
                return np.sqrt(2/self.length) * np.sin(2*np.pi*n*x/self.length)
            system.append(sin_func)
        
        return system
    
    def complex_exponential_system(self, n_max: int) -> List[Callable]:
        """복소지수함수계 {e^{inx}}"""
        system = []
        
        for n in range(-n_max, n_max + 1):
            def exp_func(x, n=n):
                return np.exp(1j * 2 * np.pi * n * x / self.length) / np.sqrt(self.length)
            system.append(exp_func)
        
        return system
    
    def fourier_coefficients_classical(self, f: Callable, n_max: int) -> Dict:
        """고전적 푸리에 계수"""
        # a₀, aₙ, bₙ 계산
        
        def integrand_a0(x):
            return f(x)
        
        a0, _ = quad(integrand_a0, self.a, self.b)
        a0 = a0 / self.length
        
        a_coeffs = []
        b_coeffs = []
        
        for n in range(1, n_max + 1):
            def integrand_an(x, n=n):
                return f(x) * np.cos(2*np.pi*n*x/self.length)
            
            def integrand_bn(x, n=n):
                return f(x) * np.sin(2*np.pi*n*x/self.length)
            
            an, _ = quad(integrand_an, self.a, self.b)
            bn, _ = quad(integrand_bn, self.a, self.b)
            
            a_coeffs.append(2*an/self.length)
            b_coeffs.append(2*bn/self.length)
        
        return {
            'a0': a0,
            'a_coeffs': a_coeffs,
            'b_coeffs': b_coeffs
        }
    
    def fourier_series_partial_sum(self, coeffs: Dict, n_terms: int) -> Callable:
        """푸리에 급수의 부분합"""
        def partial_sum(x):
            result = coeffs['a0']
            
            for n in range(1, min(n_terms + 1, len(coeffs['a_coeffs']) + 1)):
                if n - 1 < len(coeffs['a_coeffs']):
                    result += coeffs['a_coeffs'][n-1] * np.cos(2*np.pi*n*x/self.length)
                if n - 1 < len(coeffs['b_coeffs']):
                    result += coeffs['b_coeffs'][n-1] * np.sin(2*np.pi*n*x/self.length)
            
            return result
        
        return partial_sum
    
    def parseval_theorem_check(self, f: Callable, coeffs: Dict,
                              num_points: int = 1000) -> Dict:
        """파세발 정리 확인"""
        # ||f||² = ∫|f(x)|² dx = π(a₀² + Σ(aₙ² + bₙ²))
        
        # 좌변: L² 노름의 제곱
        left_side = self.l2_norm(f, num_points)**2
        
        # 우변: 푸리에 계수들의 제곱합
        right_side = coeffs['a0']**2 * self.length
        
        for an in coeffs['a_coeffs']:
            right_side += an**2 * self.length / 2
        
        for bn in coeffs['b_coeffs']:
            right_side += bn**2 * self.length / 2
        
        return {
            'function_norm_squared': left_side,
            'coefficients_sum': right_side,
            'difference': abs(left_side - right_side),
            'parseval_holds': abs(left_side - right_side) < 1e-6
        }

class ReproducingKernelHilbertSpace:
    """재생핵 힐버트 공간 (RKHS) 클래스"""
    
    def __init__(self, kernel: Callable, domain_points: List[np.ndarray]):
        """
        RKHS 초기화
        
        Args:
            kernel: 재생핵 K(x,y)
            domain_points: 정의역의 샘플 점들
        """
        self.kernel = kernel
        self.domain_points = domain_points
        self.n_points = len(domain_points)
    
    def kernel_matrix(self) -> np.ndarray:
        """커널 행렬 K 계산"""
        K = np.zeros((self.n_points, self.n_points))
        
        for i, x in enumerate(self.domain_points):
            for j, y in enumerate(self.domain_points):
                K[i, j] = self.kernel(x, y)
        
        return K
    
    def rkhs_inner_product(self, f_coeffs: np.ndarray, 
                          g_coeffs: np.ndarray) -> float:
        """
        RKHS 내적 <f,g>_H = Σᵢⱼ αᵢβⱼ K(xᵢ,xⱼ)
        여기서 f = Σᵢ αᵢ K(·,xᵢ), g = Σⱼ βⱼ K(·,xⱼ)
        """
        K = self.kernel_matrix()
        return np.real(f_coeffs.T @ K @ g_coeffs)
    
    def rkhs_norm(self, f_coeffs: np.ndarray) -> float:
        """RKHS 노름"""
        return np.sqrt(self.rkhs_inner_product(f_coeffs, f_coeffs))
    
    def evaluate_function(self, f_coeffs: np.ndarray, x: np.ndarray) -> float:
        """
        함수 f(x) = Σᵢ αᵢ K(x,xᵢ) 평가
        """
        result = 0
        for i, xi in enumerate(self.domain_points):
            result += f_coeffs[i] * self.kernel(x, xi)
        return result
    
    def reproducing_property_test(self, f_coeffs: np.ndarray) -> Dict:
        """재생 성질 확인: f(x) = <f, K(·,x)>_H"""
        results = {}
        max_error = 0
        
        for i, x in enumerate(self.domain_points):
            # 직접 계산: f(x)
            direct_value = self.evaluate_function(f_coeffs, x)
            
            # 재생 성질: <f, K(·,x)>_H
            # K(·,x)의 계수: K_x[j] = K(xⱼ,x)
            k_x_coeffs = np.array([self.kernel(xj, x) for xj in self.domain_points])
            inner_product_value = self.rkhs_inner_product(f_coeffs, k_x_coeffs)
            
            error = abs(direct_value - inner_product_value)
            max_error = max(max_error, error)
        
        results['max_error'] = max_error
        results['reproducing_property_holds'] = max_error < 1e-10
        
        return results
    
    def representer_theorem_example(self, data_points: List[Tuple[np.ndarray, float]],
                                   regularization: float = 1e-3) -> np.ndarray:
        """
        표현자 정리 예시: 정규화된 최소제곱
        min_f Σᵢ(yᵢ - f(xᵢ))² + λ||f||²_H
        """
        n_data = len(data_points)
        
        # 데이터에서 x, y 분리
        X = [point[0] for point in data_points]
        y = np.array([point[1] for point in data_points])
        
        # 커널 행렬 계산 (데이터 점들 간)
        K_data = np.zeros((n_data, n_data))
        for i, xi in enumerate(X):
            for j, xj in enumerate(X):
                K_data[i, j] = self.kernel(xi, xj)
        
        # 정규화된 최소제곱 해: α = (K + λI)⁻¹y
        alpha = np.linalg.solve(K_data + regularization * np.eye(n_data), y)
        
        # RKHS에서의 계수로 변환 (domain_points 기준)
        f_coeffs = np.zeros(self.n_points)
        for i, x_data in enumerate(X):
            # x_data와 가장 가까운 domain_point 찾기
            distances = [np.linalg.norm(x_data - x_domain) 
                        for x_domain in self.domain_points]
            closest_idx = np.argmin(distances)
            f_coeffs[closest_idx] += alpha[i]
        
        return f_coeffs

class SpectralTheory:
    """스펙트럼 이론 클래스"""
    
    def __init__(self, hilbert_space: HilbertSpace):
        self.space = hilbert_space
    
    def finite_dim_selfadjoint_analysis(self, matrix: np.ndarray) -> Dict:
        """유한차원 자기수반 연산자 분석"""
        # 에르미트 행렬이어야 함
        is_hermitian = np.allclose(matrix, matrix.conj().T)
        
        if not is_hermitian:
            return {'error': 'Matrix is not Hermitian/self-adjoint'}
        
        # 고유값 분해
        eigenvalues, eigenvectors = np.linalg.eigh(matrix)
        
        # 스펙트럼 분해 검증
        reconstruction = np.zeros_like(matrix, dtype=complex)
        for i, (lam, v) in enumerate(zip(eigenvalues, eigenvectors.T)):
            v = v.reshape(-1, 1)
            reconstruction += lam * (v @ v.conj().T)
        
        reconstruction_error = np.linalg.norm(matrix - reconstruction)
        
        return {
            'is_selfadjoint': is_hermitian,
            'eigenvalues': eigenvalues,
            'eigenvectors': eigenvectors,
            'spectral_radius': max(abs(eigenvalues)),
            'reconstruction_error': reconstruction_error,
            'spectral_decomposition_valid': reconstruction_error < 1e-10
        }
    
    def positive_operator_test(self, matrix: np.ndarray, 
                              test_vectors: List[np.ndarray]) -> Dict:
        """양의 연산자 확인"""
        results = {}
        
        # 모든 고유값이 비음인지 확인
        eigenvalues = np.linalg.eigvals(matrix)
        all_nonnegative = all(np.real(lam) >= -1e-10 for lam in eigenvalues)
        
        # <Tx,x> ≥ 0 for all x
        quadratic_form_positive = True
        min_quadratic_form = 0
        
        for x in test_vectors:
            if np.linalg.norm(x) > 0:
                x = x.reshape(-1, 1) if x.ndim == 1 else x
                quadratic_form = np.real((x.conj().T @ matrix @ x)[0, 0])
                min_quadratic_form = min(min_quadratic_form, quadratic_form)
                
                if quadratic_form < -1e-10:
                    quadratic_form_positive = False
        
        results['eigenvalues_nonnegative'] = all_nonnegative
        results['quadratic_form_positive'] = quadratic_form_positive
        results['min_quadratic_form'] = min_quadratic_form
        results['is_positive'] = all_nonnegative and quadratic_form_positive
        
        return results
    
    def compute_square_root(self, positive_matrix: np.ndarray) -> np.ndarray:
        """양의 연산자의 제곱근 계산"""
        eigenvalues, eigenvectors = np.linalg.eigh(positive_matrix)
        
        # 제곱근 고유값 (음수는 0으로)
        sqrt_eigenvalues = np.sqrt(np.maximum(eigenvalues, 0))
        
        # 제곱근 행렬 재구성
        sqrt_matrix = eigenvectors @ np.diag(sqrt_eigenvalues) @ eigenvectors.conj().T
        
        return sqrt_matrix
    
    def polar_decomposition(self, matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """극분해: T = U|T|"""
        # |T| = √(T*T)
        t_star_t = matrix.conj().T @ matrix
        abs_t = self.compute_square_root(t_star_t)
        
        # U = T|T|⁺ (의사역행렬 사용)
        try:
            abs_t_pinv = np.linalg.pinv(abs_t)
            u = matrix @ abs_t_pinv
        except:
            u = np.eye(matrix.shape[0])
        
        return u, abs_t

class HilbertSpaceVisualizer:
    """힐버트 공간 시각화 클래스"""
    
    def __init__(self):
        pass
    
    def plot_orthogonal_projection(self, space: HilbertSpace,
                                  original_vector: np.ndarray,
                                  subspace_basis: List[np.ndarray]):
        """직교투영 시각화 (2D/3D)"""
        if space.dimension > 3:
            print("3차원 이하만 시각화 가능합니다")
            return
        
        projector = ProjectionOperator(space, subspace_basis)
        projected = projector.project(original_vector)
        orthogonal_part = projector.project_complement(original_vector)
        
        if space.dimension == 2:
            plt.figure(figsize=(10, 8))
            
            # 원래 벡터
            plt.arrow(0, 0, original_vector[0], original_vector[1], 
                     head_width=0.1, head_length=0.1, fc='blue', ec='blue',
                     label='Original vector', linewidth=2)
            
            # 투영된 벡터
            plt.arrow(0, 0, projected[0], projected[1],
                     head_width=0.1, head_length=0.1, fc='red', ec='red',
                     label='Projection', linewidth=2)
            
            # 직교 성분
            plt.arrow(projected[0], projected[1], 
                     orthogonal_part[0], orthogonal_part[1],
                     head_width=0.1, head_length=0.1, fc='green', ec='green',
                     label='Orthogonal component', linewidth=2, linestyle='--')
            
            # 부분공간 (1차원인 경우 직선)
            if len(projector.orthonormal_basis) == 1:
                basis_vec = projector.orthonormal_basis[0]
                t_vals = np.linspace(-3, 3, 100)
                subspace_line = np.outer(t_vals, basis_vec)
                plt.plot(subspace_line[:, 0], subspace_line[:, 1], 
                        'k--', alpha=0.5, label='Subspace')
            
            plt.grid(True)
            plt.axis('equal')
            plt.legend()
            plt.title('Orthogonal Projection in 2D')
            plt.xlabel('x₁')
            plt.ylabel('x₂')
            
        elif space.dimension == 3:
            fig = plt.figure(figsize=(12, 10))
            ax = fig.add_subplot(111, projection='3d')
            
            # 원래 벡터
            ax.quiver(0, 0, 0, original_vector[0], original_vector[1], original_vector[2],
                     color='blue', arrow_length_ratio=0.1, linewidth=3, label='Original')
            
            # 투영된 벡터
            ax.quiver(0, 0, 0, projected[0], projected[1], projected[2],
                     color='red', arrow_length_ratio=0.1, linewidth=3, label='Projection')
            
            # 직교 성분
            ax.quiver(projected[0], projected[1], projected[2],
                     orthogonal_part[0], orthogonal_part[1], orthogonal_part[2],
                     color='green', arrow_length_ratio=0.1, linewidth=2, 
                     linestyle='--', label='Orthogonal')
            
            ax.set_xlabel('x₁')
            ax.set_ylabel('x₂')
            ax.set_zlabel('x₃')
            ax.legend()
            ax.set_title('Orthogonal Projection in 3D')
        
        plt.show()
        
        # 수치 분석
        print(f"투영 분석:")
        print(f"  원래 벡터 노름: {space.norm(original_vector):.6f}")
        print(f"  투영 벡터 노름: {space.norm(projected):.6f}")
        print(f"  직교 성분 노름: {space.norm(orthogonal_part):.6f}")
        print(f"  피타고라스 확인: {space.norm(original_vector)**2:.6f} = "
              f"{space.norm(projected)**2 + space.norm(orthogonal_part)**2:.6f}")
    
    def plot_fourier_approximation(self, fourier_analysis: FourierAnalysis,
                                  function: Callable, n_terms_list: List[int],
                                  num_points: int = 1000):
        """푸리에 급수 근사 시각화"""
        x_vals = np.linspace(fourier_analysis.a, fourier_analysis.b, num_points)
        
        # 원래 함수값
        f_vals = [function(x) for x in x_vals]
        
        # 푸리에 계수 계산
        coeffs = fourier_analysis.fourier_coefficients_classical(function, max(n_terms_list))
        
        plt.figure(figsize=(15, 10))
        
        # 원래 함수
        plt.subplot(2, 2, 1)
        plt.plot(x_vals, f_vals, 'k-', linewidth=2, label='Original function')
        plt.grid(True)
        plt.legend()
        plt.title('Original Function')
        
        # 여러 차수의 근사
        colors = ['red', 'blue', 'green', 'orange']
        
        for i, n_terms in enumerate(n_terms_list[:4]):
            plt.subplot(2, 2, i+2) if i < 3 else plt.subplot(2, 2, 4)
            
            # 부분합 함수
            partial_sum = fourier_analysis.fourier_series_partial_sum(coeffs, n_terms)
            approx_vals = [partial_sum(x) for x in x_vals]
            
            plt.plot(x_vals, f_vals, 'k-', linewidth=2, alpha=0.5, label='Original')
            plt.plot(x_vals, approx_vals, colors[i], linewidth=2, 
                    label=f'Fourier approximation (n={n_terms})')
            
            # 오차 계산
            error = np.array(f_vals) - np.array(approx_vals)
            mse = np.mean(error**2)
            
            plt.grid(True)
            plt.legend()
            plt.title(f'n = {n_terms}, MSE = {mse:.6f}')
        
        plt.tight_layout()
        plt.show()
        
        # 파세발 정리 확인
        parseval_result = fourier_analysis.parseval_theorem_check(function, coeffs)
        print(f"파세발 정리 확인:")
        print(f"  함수 노름²: {parseval_result['function_norm_squared']:.6f}")
        print(f"  계수 제곱합: {parseval_result['coefficients_sum']:.6f}")
        print(f"  차이: {parseval_result['difference']:.6f}")
        print(f"  파세발 성립: {parseval_result['parseval_holds']}")
    
    def plot_kernel_functions(self, rkhs: ReproducingKernelHilbertSpace,
                             center_points: List[np.ndarray]):
        """커널 함수들 시각화 (1D의 경우)"""
        if len(rkhs.domain_points[0]) != 1:
            print("1차원 입력만 시각화 가능합니다")
            return
        
        # x 범위 설정
        all_points = [p[0] for p in rkhs.domain_points]
        x_min, x_max = min(all_points), max(all_points)
        x_range = x_max - x_min
        x_plot = np.linspace(x_min - 0.2*x_range, x_max + 0.2*x_range, 1000)
        
        plt.figure(figsize=(12, 8))
        
        # 여러 중심점에서의 커널 함수들
        for i, center in enumerate(center_points):
            kernel_vals = [rkhs.kernel(np.array([x]), center) for x in x_plot]
            plt.plot(x_plot, kernel_vals, linewidth=2, 
                    label=f'K(·, {center[0]:.2f})')
        
        # 데이터 점들 표시
        for point in rkhs.domain_points:
            plt.axvline(x=point[0], color='gray', linestyle='--', alpha=0.5)
        
        plt.grid(True)
        plt.legend()
        plt.title('Kernel Functions K(·, xᵢ)')
        plt.xlabel('x')
        plt.ylabel('K(x, xᵢ)')
        plt.show()
        
        # 커널 행렬 시각화
        plt.figure(figsize=(10, 8))
        K = rkhs.kernel_matrix()
        plt.imshow(K, cmap='viridis', interpolation='nearest')
        plt.colorbar(label='Kernel value')
        plt.title('Kernel Matrix K')
        plt.xlabel('Point index j')
        plt.ylabel('Point index i')
        plt.show()
        
        print(f"커널 행렬 분석:")
        print(f"  크기: {K.shape}")
        print(f"  조건수: {np.linalg.cond(K):.2e}")
        print(f"  대칭성: {np.allclose(K, K.T)}")
        print(f"  양정치성: {np.all(np.linalg.eigvals(K) >= -1e-10)}")

def demonstrate_hilbert_spaces():
    """힐버트 공간과 내적공간 시연"""
    print("=== Day 58: 힐버트 공간과 내적공간 시연 ===\n")
    
    # 1. 내적공간의 기본 성질
    print("1. 내적공간의 기본 성질")
    print("-" * 50)
    
    # 표준 유클리드 내적
    def euclidean_inner_product(x, y):
        return np.dot(x.conj(), y)
    
    # 가중 내적
    def weighted_inner_product(x, y):
        weights = np.array([1, 2, 3])[:len(x)]
        return np.dot(weights * x.conj(), y)
    
    # 내적공간들 생성
    euclidean_space = InnerProductSpace(euclidean_inner_product, 3, space_name="ℝ³")
    weighted_space = InnerProductSpace(weighted_inner_product, 3, space_name="Weighted")
    
    # 테스트 벡터들
    test_vectors = [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 1.0, 1.0]),
        np.array([1.0, 2.0, -1.0]),
        np.array([0.0, 0.0, 0.0])
    ]
    
    test_scalars = [0, 1, -1, 2, 0.5, 1j, -1j]
    
    # 내적 공리 검증
    for space in [euclidean_space, weighted_space]:
        axioms = space.verify_inner_product_axioms(test_vectors, test_scalars)
        print(f"\n{space.name} 내적 공리 검증:")
        for axiom, satisfied in axioms.items():
            print(f"  {axiom}: {'✓' if satisfied else '✗'}")
        
        # 코시-슈바르츠 부등식
        cs_result = space.cauchy_schwarz_test(test_vectors)
        print(f"  코시-슈바르츠 부등식: {'✓' if cs_result['inequality_holds'] else '✗'}")
        print(f"    최대 비율: {cs_result['max_ratio']:.6f}")
        
        # 평행사변형 법칙
        para_result = space.parallelogram_law_test(test_vectors)
        print(f"  평행사변형 법칙: {'✓' if para_result['law_holds'] else '✗'}")
        print(f"    최대 오차: {para_result['max_error']:.2e}")
    
    # 2. 힐버트 공간과 정규직교화
    print("\n\n2. 힐버트 공간과 그람-슈미트 정규직교화")
    print("-" * 50)
    
    hilbert_space = HilbertSpace(euclidean_inner_product, 3, space_name="H³")
    
    # 선형독립 벡터들
    vectors_to_orthogonalize = [
        np.array([1.0, 1.0, 0.0]),
        np.array([1.0, 0.0, 1.0]),
        np.array([0.0, 1.0, 1.0])
    ]
    
    # 그람-슈미트 정규직교화
    orthonormal_basis = hilbert_space.gram_schmidt(vectors_to_orthogonalize)
    
    print(f"원래 벡터들:")
    for i, v in enumerate(vectors_to_orthogonalize):
        print(f"  v_{i+1} = {v}, ||v_{i+1}|| = {hilbert_space.norm(v):.6f}")
    
    print(f"\n정규직교 기저:")
    for i, e in enumerate(orthonormal_basis):
        print(f"  e_{i+1} = {e}")
        print(f"  ||e_{i+1}|| = {hilbert_space.norm(e):.6f}")
    
    # 정규직교성 확인
    print(f"\n정규직교성 확인:")
    for i, ei in enumerate(orthonormal_basis):
        for j, ej in enumerate(orthonormal_basis):
            inner_prod = hilbert_space.inner_product(ei, ej)
            expected = 1.0 if i == j else 0.0
            print(f"  <e_{i+1}, e_{j+1}> = {inner_prod:.6f} (예상: {expected})")
    
    hilbert_space.orthonormal_basis = orthonormal_basis
    
    # 3. 푸리에 전개와 베셀 부등식
    print("\n\n3. 푸리에 전개와 베셀 부등식")
    print("-" * 50)
    
    test_vector = np.array([2.0, 3.0, 1.0])
    
    # 푸리에 계수
    fourier_coeffs = hilbert_space.fourier_coefficients(test_vector)
    print(f"테스트 벡터: {test_vector}")
    print(f"푸리에 계수: {[f'{c:.6f}' for c in fourier_coeffs]}")
    
    # 푸리에 급수 근사
    for n_terms in [1, 2, 3]:
        approximation = hilbert_space.fourier_series_approximation(test_vector, n_terms)
        error = hilbert_space.distance(test_vector, approximation)
        
        print(f"\n{n_terms}항 근사:")
        print(f"  근사값: {approximation}")
        print(f"  오차: {error:.6f}")
    
    # 베셀 부등식 확인
    bessel_result = hilbert_space.bessel_inequality(test_vector)
    print(f"\n베셀 부등식 확인:")
    print(f"  Σ|<x,e_n>|² = {bessel_result['sum_squared_coeffs']:.6f}")
    print(f"  ||x||² = {bessel_result['norm_squared']:.6f}")
    print(f"  부등식 성립: {bessel_result['inequality_satisfied']}")
    print(f"  등호 차이: {bessel_result['equality_gap']:.6f}")
    
    # 4. 투영정리
    print("\n\n4. 투영정리와 최적 근사")
    print("-" * 50)
    
    # 부분공간 (처음 두 기저벡터로 생성)
    subspace_basis = orthonormal_basis[:2]
    projector = ProjectionOperator(hilbert_space, subspace_basis)
    
    test_point = np.array([1.0, 2.0, 3.0])
    projection = projector.project(test_point)
    orthogonal_component = projector.project_complement(test_point)
    
    print(f"원래 점: {test_point}")
    print(f"투영: {projection}")
    print(f"직교 성분: {orthogonal_component}")
    print(f"투영 거리: {hilbert_space.norm(orthogonal_component):.6f}")
    
    # 투영 연산자 성질 확인
    projection_props = projector.is_projection([test_point] + test_vectors)
    print(f"\n투영 연산자 성질:")
    print(f"  멱등성: {projection_props['idempotent']}")
    print(f"  자기수반: {projection_props['self_adjoint']}")
    print(f"  수축성: {projection_props['contractive']}")
    print(f"  연산자 노름: {projection_props['operator_norm']:.6f}")
    
    # 최적 근사 확인
    opt_test = projector.optimal_approximation_test(test_point, test_vectors)
    print(f"  최적 근사: {opt_test['is_optimal']}")
    
    # 5. 리스-프레셰 표현정리
    print("\n\n5. 리스-프레셰 표현정리")
    print("-" * 50)
    
    # 선형 범함수 정의
    def linear_functional(x):
        return 2*x[0] - x[1] + 3*x[2]
    
    riesz = RieszRepresentation(hilbert_space)
    
    # 표현원소 찾기
    representing_element = riesz.represent_functional(linear_functional, test_vectors)
    
    print(f"선형 범함수: f(x) = 2x₁ - x₂ + 3x₃")
    print(f"표현원소: y = {representing_element}")
    
    # 표현 정확성 확인
    verification = riesz.verify_representation(linear_functional, representing_element, test_vectors)
    print(f"\n표현 정확성:")
    print(f"  최대 오차: {verification['max_error']:.2e}")
    print(f"  표현 정확: {verification['representation_accurate']}")
    print(f"  범함수 노름 추정: {verification['functional_norm_estimate']:.6f}")
    print(f"  표현원소 노름: {verification['element_norm']:.6f}")
    print(f"  노름 일치: {verification['norm_match']}")
    
    # 6. 푸리에 해석
    print("\n\n6. 푸리에 해석")
    print("-" * 50)
    
    fourier_analyzer = FourierAnalysis((-np.pi, np.pi))
    
    # 테스트 함수들
    def square_wave(x):
        return 1.0 if -np.pi/2 < x < np.pi/2 else -1.0
    
    def sawtooth_wave(x):
        return x / np.pi
    
    functions = {
        'Square wave': square_wave,
        'Sawtooth wave': sawtooth_wave
    }
    
    for name, func in functions.items():
        print(f"\n{name} 분석:")
        
        # 푸리에 계수
        coeffs = fourier_analyzer.fourier_coefficients_classical(func, 5)
        
        print(f"  a₀ = {coeffs['a0']:.6f}")
        print(f"  aₙ = {[f'{a:.6f}' for a in coeffs['a_coeffs'][:3]]}")
        print(f"  bₙ = {[f'{b:.6f}' for b in coeffs['b_coeffs'][:3]]}")
        
        # 파세발 정리 확인
        parseval_result = fourier_analyzer.parseval_theorem_check(func, coeffs)
        print(f"  파세발 정리: {parseval_result['parseval_holds']}")
        print(f"    함수 노름²: {parseval_result['function_norm_squared']:.6f}")
        print(f"    계수 제곱합: {parseval_result['coefficients_sum']:.6f}")
    
    # 7. 재생핵 힐버트 공간
    print("\n\n7. 재생핵 힐버트 공간 (RKHS)")
    print("-" * 50)
    
    # 1차원 가우시안 커널
    def gaussian_kernel(x, y):
        gamma = 1.0
        return np.exp(-gamma * np.linalg.norm(x - y)**2)
    
    # 정의역 점들
    domain_points_1d = [np.array([x]) for x in np.linspace(-2, 2, 10)]
    
    rkhs = ReproducingKernelHilbertSpace(gaussian_kernel, domain_points_1d)
    
    # 커널 행렬 분석
    K = rkhs.kernel_matrix()
    print(f"커널 행렬:")
    print(f"  크기: {K.shape}")
    print(f"  조건수: {np.linalg.cond(K):.2e}")
    print(f"  대칭성: {np.allclose(K, K.T)}")
    print(f"  양정치성: {np.all(np.linalg.eigvals(K) >= -1e-10)}")
    
    # 임의의 함수 계수
    f_coeffs = np.random.normal(0, 1, len(domain_points_1d))
    f_coeffs = f_coeffs / np.sqrt(len(f_coeffs))  # 정규화
    
    # 재생 성질 확인
    reproducing_test = rkhs.reproducing_property_test(f_coeffs)
    print(f"\n재생 성질:")
    print(f"  최대 오차: {reproducing_test['max_error']:.2e}")
    print(f"  재생 성질 성립: {reproducing_test['reproducing_property_holds']}")
    
    # 표현자 정리 예시
    # 간단한 회귀 데이터
    data_points = [(np.array([x]), np.sin(x)) for x in [-1, 0, 1]]
    optimal_f = rkhs.representer_theorem_example(data_points, 0.1)
    
    print(f"\n표현자 정리 (회귀 예시):")
    print(f"  최적 함수 계수: {optimal_f[:5]}")  # 처음 5개만 출력
    
    # 8. 스펙트럼 이론
    print("\n\n8. 스펙트럼 이론")
    print("-" * 50)
    
    spectral = SpectralTheory(hilbert_space)
    
    # 테스트 행렬들
    test_matrices = {
        'Symmetric': np.array([[2, 1, 0], [1, 3, 1], [0, 1, 2]], dtype=float),
        'Positive': np.array([[4, 2, 1], [2, 3, 1], [1, 1, 2]], dtype=float),
        'Diagonal': np.diag([1, 2, 3])
    }
    
    for name, matrix in test_matrices.items():
        print(f"\n{name} 행렬 분석:")
        
        # 자기수반 분석
        analysis = spectral.finite_dim_selfadjoint_analysis(matrix)
        if 'error' not in analysis:
            print(f"  고유값: {[f'{lam:.6f}' for lam in analysis['eigenvalues']]}")
            print(f"  스펙트럼 반지름: {analysis['spectral_radius']:.6f}")
            print(f"  스펙트럼 분해 유효: {analysis['spectral_decomposition_valid']}")
        
        # 양의 연산자 테스트
        pos_test = spectral.positive_operator_test(matrix, test_vectors)
        print(f"  양의 연산자: {pos_test['is_positive']}")
        print(f"  최소 이차형식: {pos_test['min_quadratic_form']:.6f}")
        
        # 제곱근 계산 (양의 행렬의 경우)
        if pos_test['is_positive']:
            sqrt_matrix = spectral.compute_square_root(matrix)
            verification = np.allclose(sqrt_matrix @ sqrt_matrix, matrix)
            print(f"  제곱근 계산 성공: {verification}")
    
    # 9. 시각화
    print("\n\n9. 시각화")
    print("-" * 50)
    
    visualizer = HilbertSpaceVisualizer()
    
    # 2차원에서 직교투영 시각화
    euclidean_2d = HilbertSpace(lambda x, y: np.dot(x, y), 2, space_name="ℝ²")
    
    original_2d = np.array([3.0, 2.0])
    subspace_2d = [np.array([1.0, 0.5])]  # 1차원 부분공간
    
    print("2차원에서 직교투영을 시각화합니다...")
    visualizer.plot_orthogonal_projection(euclidean_2d, original_2d, subspace_2d)
    
    # 푸리에 근사 시각화
    print("푸리에 급수 근사를 시각화합니다...")
    visualizer.plot_fourier_approximation(fourier_analyzer, square_wave, [1, 3, 5, 10])
    
    # 커널 함수 시각화
    print("RKHS 커널 함수들을 시각화합니다...")
    center_points = [np.array([-1.0]), np.array([0.0]), np.array([1.0])]
    visualizer.plot_kernel_functions(rkhs, center_points)
    
    # 10. 이론적 검증
    print("\n\n10. 이론적 검증")
    print("-" * 50)
    
    # 직교분해 확인
    test_vector_3d = np.array([4.0, 5.0, 6.0])
    projection_3d = projector.project(test_vector_3d)
    orthogonal_3d = projector.project_complement(test_vector_3d)
    
    print(f"직교분해 검증:")
    print(f"  원래 벡터: {test_vector_3d}")
    print(f"  투영 + 직교 = {projection_3d + orthogonal_3d}")
    print(f"  재구성 정확: {np.allclose(test_vector_3d, projection_3d + orthogonal_3d)}")
    
    # 직교성 확인
    orthogonality = hilbert_space.is_orthogonal(orthogonal_3d, projection_3d)
    print(f"  투영과 직교성분 직교: {orthogonality}")
    
    # 피타고라스 정리
    lhs = hilbert_space.norm(test_vector_3d)**2
    rhs = hilbert_space.norm(projection_3d)**2 + hilbert_space.norm(orthogonal_3d)**2
    print(f"  피타고라스: {lhs:.6f} = {rhs:.6f}")
    
    # 리스 동형사상 확인
    print(f"\n리스 동형사상:")
    y_riesz = representing_element
    norm_y = hilbert_space.norm(y_riesz)
    functional_norm = verification['functional_norm_estimate']
    print(f"  ||y||_H = {norm_y:.6f}")
    print(f"  ||f||_H* ≈ {functional_norm:.6f}")
    print(f"  동형사상 확인: {abs(norm_y - functional_norm) < 1e-6}")
    
    print(f"\n완비성의 중요성:")
    print(f"  투영정리는 완비성을 필요로 함")
    print(f"  리스-프레셰 정리는 완비성의 결과")
    print(f"  푸리에 급수의 L² 수렴성")

if __name__ == "__main__":
    demonstrate_hilbert_spaces()