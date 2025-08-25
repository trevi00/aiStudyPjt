"""
Day 55: 파이버 번들과 연결 (Fiber Bundles and Connections)
Week 2: Differential Geometry and Manifolds

파이버 번들의 기본 구조, 주다발, 벡터 번들, 연결과 곡률, 
게이지 이론의 기하학적 기초를 구현합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import minimize
from scipy.integrate import odeint, solve_ivp
from scipy.linalg import expm, logm
import sympy as sp
from typing import Callable, Tuple, List, Optional, Dict, Any, Union
import warnings
warnings.filterwarnings('ignore')

class FiberBundle:
    """일반적인 파이버 번들 클래스"""
    
    def __init__(self, base_manifold_dim: int, fiber_dim: int, 
                 structure_group: str = "GL", bundle_name: str = "Bundle"):
        """
        파이버 번들 초기화
        
        Args:
            base_manifold_dim: 기저 다양체 차원
            fiber_dim: 섬유 차원
            structure_group: 구조군 ("GL", "O", "U", "SU", "SO")
            bundle_name: 번들 이름
        """
        self.base_dim = base_manifold_dim
        self.fiber_dim = fiber_dim
        self.total_dim = base_manifold_dim + fiber_dim
        self.structure_group = structure_group
        self.name = bundle_name
        
        # 차트와 전이함수들
        self.local_trivializations = {}
        self.transition_functions = {}
        
    def add_trivialization(self, chart_name: str, domain: Callable,
                          trivialization: Callable):
        """국소 자명화 추가"""
        self.local_trivializations[chart_name] = {
            'domain': domain,
            'trivialization': trivialization
        }
    
    def add_transition_function(self, chart1: str, chart2: str,
                              transition_func: Callable):
        """전이함수 추가"""
        key = (chart1, chart2)
        self.transition_functions[key] = transition_func
    
    def fiber_over_point(self, base_point: np.ndarray) -> Dict:
        """주어진 기저점 위의 섬유 정보"""
        return {
            'base_point': base_point,
            'fiber_dimension': self.fiber_dim,
            'structure_group': self.structure_group
        }
    
    def check_cocycle_condition(self, charts: List[str], 
                               test_points: List[np.ndarray]) -> bool:
        """코사이클 조건 확인: g₁₂ * g₂₃ * g₃₁ = Id"""
        if len(charts) != 3:
            print("정확히 3개의 차트가 필요합니다")
            return False
            
        chart1, chart2, chart3 = charts
        
        for point in test_points:
            try:
                # g₁₂ * g₂₃ * g₃₁ 계산
                g12 = self.transition_functions.get((chart1, chart2))
                g23 = self.transition_functions.get((chart2, chart3))
                g31 = self.transition_functions.get((chart3, chart1))
                
                if None in [g12, g23, g31]:
                    continue
                
                # 행렬 곱 (단순화된 버전)
                result = g12(point) @ g23(point) @ g31(point)
                identity = np.eye(self.fiber_dim)
                
                if not np.allclose(result, identity, rtol=1e-6):
                    return False
                    
            except Exception as e:
                print(f"코사이클 조건 확인 중 오류: {e}")
                return False
        
        return True

class VectorBundle(FiberBundle):
    """벡터 번들 클래스"""
    
    def __init__(self, base_manifold_dim: int, fiber_dim: int,
                 field: str = "real", bundle_name: str = "VectorBundle"):
        """
        벡터 번들 초기화
        
        Args:
            base_manifold_dim: 기저 다양체 차원
            fiber_dim: 벡터 섬유 차원
            field: 체 ("real" 또는 "complex")
            bundle_name: 번들 이름
        """
        structure_group = "GL" if field == "real" else "GL_C"
        super().__init__(base_manifold_dim, fiber_dim, structure_group, bundle_name)
        self.field = field
        
        # 섹션들
        self.sections = {}
        
    def add_section(self, section_name: str, section_func: Callable):
        """단면 추가"""
        self.sections[section_name] = section_func
    
    def evaluate_section(self, section_name: str, base_point: np.ndarray) -> np.ndarray:
        """주어진 점에서 단면의 값"""
        if section_name not in self.sections:
            raise ValueError(f"단면 '{section_name}'이 존재하지 않습니다")
        
        return self.sections[section_name](base_point)
    
    def vector_bundle_operations(self, section1_name: str, section2_name: str,
                                operation: str, base_point: np.ndarray) -> np.ndarray:
        """벡터 번들 연산 (덧셈, 스칼라곱 등)"""
        s1 = self.evaluate_section(section1_name, base_point)
        s2 = self.evaluate_section(section2_name, base_point)
        
        if operation == "add":
            return s1 + s2
        elif operation == "subtract":
            return s1 - s2
        elif operation == "dot":
            return np.dot(s1, s2)
        else:
            raise ValueError(f"알 수 없는 연산: {operation}")
    
    def frame_at_point(self, base_point: np.ndarray) -> np.ndarray:
        """주어진 점에서의 프레임 (기저)"""
        # 단순화된 구현: 표준 기저
        return np.eye(self.fiber_dim)

class PrincipalBundle(FiberBundle):
    """주다발 클래스"""
    
    def __init__(self, base_manifold_dim: int, lie_group: str,
                 bundle_name: str = "PrincipalBundle"):
        """
        주다발 초기화
        
        Args:
            base_manifold_dim: 기저 다양체 차원
            lie_group: 리군 ("SO", "SU", "GL", "U")
            bundle_name: 번들 이름
        """
        # 리군 차원 계산
        group_dims = {
            "SO2": 1, "SO3": 3, "SU2": 3, "SU3": 8,
            "U1": 1, "GL2": 4, "GL3": 9
        }
        
        lie_group_key = f"{lie_group}2" if lie_group in ["SO", "SU", "GL", "U"] else lie_group
        fiber_dim = group_dims.get(lie_group_key, 1)
        
        super().__init__(base_manifold_dim, fiber_dim, lie_group, bundle_name)
        self.lie_group = lie_group
        
        # 연결들
        self.connections = {}
        
    def add_connection(self, connection_name: str, connection_form: Callable):
        """연결 추가"""
        self.connections[connection_name] = connection_form
    
    def connection_one_form(self, connection_name: str, 
                          bundle_point: np.ndarray,
                          tangent_vector: np.ndarray) -> np.ndarray:
        """연결 1-형식 계산"""
        if connection_name not in self.connections:
            raise ValueError(f"연결 '{connection_name}'이 존재하지 않습니다")
        
        return self.connections[connection_name](bundle_point, tangent_vector)
    
    def horizontal_lift(self, connection_name: str, base_curve: Callable,
                       initial_bundle_point: np.ndarray,
                       t_span: Tuple[float, float]) -> np.ndarray:
        """수평 리프트 (평행이동)"""
        def horizontal_ode(t, y):
            # y는 주다발의 점
            base_point = y[:self.base_dim]
            
            # 기저 곡선의 접선벡터
            eps = 1e-8
            if t + eps <= t_span[1]:
                tangent = (base_curve(t + eps) - base_curve(t)) / eps
            else:
                tangent = (base_curve(t) - base_curve(t - eps)) / eps
            
            # 수평 벡터장 계산 (단순화된 버전)
            connection_value = self.connection_one_form(connection_name, y, tangent)
            
            # 수평 조건: 연결 형식의 값이 0
            # dydt = [접선벡터의 수평 리프트]
            dydt = np.zeros_like(y)
            dydt[:self.base_dim] = tangent
            # 나머지는 군 작용에 의해 결정 (단순화)
            
            return dydt
        
        t_eval = np.linspace(t_span[0], t_span[1], 100)
        solution = solve_ivp(horizontal_ode, t_span, initial_bundle_point,
                           t_eval=t_eval, method='RK45')
        
        return solution.y.T

class Connection:
    """연결 클래스"""
    
    def __init__(self, bundle: Union[VectorBundle, PrincipalBundle],
                 connection_type: str = "levi_civita"):
        """
        연결 초기화
        
        Args:
            bundle: 연결이 정의된 번들
            connection_type: 연결 타입
        """
        self.bundle = bundle
        self.connection_type = connection_type
        
        # 크리스토펠 기호 또는 연결 계수들
        self.connection_coefficients = {}
        
    def add_connection_coefficient(self, chart_name: str, coefficients: Callable):
        """연결 계수 추가"""
        self.connection_coefficients[chart_name] = coefficients
    
    def covariant_derivative(self, section_name: str, direction: np.ndarray,
                           base_point: np.ndarray, chart_name: str = "default") -> np.ndarray:
        """공변미분 계산"""
        if not hasattr(self.bundle, 'sections'):
            raise ValueError("벡터 번들에서만 공변미분을 계산할 수 있습니다")
        
        # 단면의 일반 미분
        eps = 1e-8
        base_point_perturbed = base_point + eps * direction
        
        section_func = self.bundle.sections[section_name]
        section_value = section_func(base_point)
        section_value_perturbed = section_func(base_point_perturbed)
        
        ordinary_derivative = (section_value_perturbed - section_value) / eps
        
        # 연결 항 추가 (단순화된 구현)
        if chart_name in self.connection_coefficients:
            connection_coeff = self.connection_coefficients[chart_name](base_point)
            # Γ^k_ij V^j 형태의 보정 항
            connection_term = np.zeros_like(ordinary_derivative)
            # 실제로는 더 복잡한 계산 필요
        else:
            connection_term = np.zeros_like(ordinary_derivative)
        
        return ordinary_derivative + connection_term
    
    def parallel_transport(self, initial_vector: np.ndarray, 
                          curve: Callable, t_span: Tuple[float, float],
                          chart_name: str = "default") -> np.ndarray:
        """평행이동"""
        def parallel_ode(t, v):
            # 평행이동 방정식: ∇_{γ'(t)} V = 0
            curve_point = curve(t)
            
            # 곡선의 접선벡터
            eps = 1e-8
            if t + eps <= t_span[1]:
                tangent = (curve(t + eps) - curve(t)) / eps
            else:
                tangent = (curve(t) - curve(t - eps)) / eps
            
            # 공변미분 = 0 조건
            # 실제로는 연결 계수를 사용한 복잡한 계산
            dvdt = np.zeros_like(v)
            
            return dvdt
        
        t_eval = np.linspace(t_span[0], t_span[1], 100)
        solution = solve_ivp(parallel_ode, t_span, initial_vector,
                           t_eval=t_eval, method='RK45')
        
        return solution.y.T
    
    def curvature_tensor(self, base_point: np.ndarray, 
                        X: np.ndarray, Y: np.ndarray,
                        chart_name: str = "default") -> np.ndarray:
        """곡률 텐서 R(X,Y) 계산"""
        # R(X,Y)Z = ∇_X ∇_Y Z - ∇_Y ∇_X Z - ∇_{[X,Y]} Z
        
        # 단순화된 구현
        if chart_name in self.connection_coefficients:
            # 곡률 텐서의 성분들 계산
            # 실제로는 크리스토펠 기호의 편미분과 곱셈을 포함하는 복잡한 계산
            curvature = np.zeros((self.bundle.fiber_dim, self.bundle.fiber_dim))
            return curvature
        else:
            return np.zeros((self.bundle.fiber_dim, self.bundle.fiber_dim))

class GaugeTheory:
    """게이지 이론 클래스"""
    
    def __init__(self, principal_bundle: PrincipalBundle):
        """
        게이지 이론 초기화
        
        Args:
            principal_bundle: 기본이 되는 주다발
        """
        self.principal_bundle = principal_bundle
        self.gauge_potentials = {}
        self.field_strengths = {}
        
    def add_gauge_potential(self, potential_name: str, potential_func: Callable):
        """게이지 포텐셜 추가 A_μ"""
        self.gauge_potentials[potential_name] = potential_func
    
    def gauge_transformation(self, potential_name: str, gauge_function: Callable,
                           base_point: np.ndarray) -> np.ndarray:
        """게이지 변환 A' = g⁻¹Ag + g⁻¹dg"""
        if potential_name not in self.gauge_potentials:
            raise ValueError(f"게이지 포텐셜 '{potential_name}'이 존재하지 않습니다")
        
        A = self.gauge_potentials[potential_name](base_point)
        g = gauge_function(base_point)
        
        # 단순화된 게이지 변환 (리군이 U(1)인 경우)
        if self.principal_bundle.lie_group == "U1":
            # A' = A + dg/g (U(1) 게이지 변환)
            eps = 1e-8
            dg = np.zeros(self.principal_bundle.base_dim)
            for i in range(self.principal_bundle.base_dim):
                point_plus = base_point.copy()
                point_plus[i] += eps
                dg[i] = (gauge_function(point_plus) - g) / eps
            
            A_transformed = A + dg / g
            return A_transformed
        else:
            # 일반적인 경우는 더 복잡
            return A
    
    def field_strength(self, potential_name: str, 
                      base_point: np.ndarray) -> np.ndarray:
        """장강도 텐서 F = dA + A∧A"""
        if potential_name not in self.gauge_potentials:
            raise ValueError(f"게이지 포텐셜 '{potential_name}'이 존재하지 않습니다")
        
        A = self.gauge_potentials[potential_name]
        
        # 장강도 계산 (단순화된 버전)
        eps = 1e-8
        n = self.principal_bundle.base_dim
        F = np.zeros((n, n))
        
        # F_μν = ∂_μ A_ν - ∂_ν A_μ + [A_μ, A_ν]
        for mu in range(n):
            for nu in range(n):
                # ∂_μ A_ν
                point_mu_plus = base_point.copy()
                point_mu_plus[mu] += eps
                A_nu_plus = A(point_mu_plus)[nu] if len(A(point_mu_plus)) > nu else 0
                A_nu = A(base_point)[nu] if len(A(base_point)) > nu else 0
                partial_mu_A_nu = (A_nu_plus - A_nu) / eps
                
                # ∂_ν A_μ
                point_nu_plus = base_point.copy()
                point_nu_plus[nu] += eps
                A_mu_plus = A(point_nu_plus)[mu] if len(A(point_nu_plus)) > mu else 0
                A_mu = A(base_point)[mu] if len(A(base_point)) > mu else 0
                partial_nu_A_mu = (A_mu_plus - A_mu) / eps
                
                F[mu, nu] = partial_mu_A_nu - partial_nu_A_mu
                # [A_μ, A_ν] 항은 비아벨 게이지 이론에서 추가
        
        return F
    
    def yang_mills_action(self, potential_name: str, 
                         integration_domain: List[np.ndarray]) -> float:
        """양-밀스 작용 S = ∫ tr(F∧*F)"""
        total_action = 0.0
        
        for point in integration_domain:
            F = self.field_strength(potential_name, point)
            # tr(F∧*F) = tr(F²) in 2D
            action_density = np.trace(F @ F)
            total_action += action_density
        
        # 적분 근사 (단순화)
        volume_element = 1.0 / len(integration_domain)
        return total_action * volume_element

class CharacteristicClass:
    """특성류 클래스"""
    
    def __init__(self, vector_bundle: VectorBundle):
        self.vector_bundle = vector_bundle
        
    def chern_class(self, curvature_matrix: np.ndarray, degree: int) -> float:
        """체른 클래스 c_k(E)"""
        # c_k = (1/(2πi))^k * tr(F^k) / k!
        if degree == 0:
            return 1.0
        elif degree == 1:
            # c₁ = (1/2πi) tr(F)
            return np.trace(curvature_matrix) / (2j * np.pi)
        elif degree == 2:
            # c₂ = (1/(2πi)²) [tr(F)² - tr(F²)] / 2
            tr_F = np.trace(curvature_matrix)
            tr_F2 = np.trace(curvature_matrix @ curvature_matrix)
            return (tr_F**2 - tr_F2) / (2 * (2j * np.pi)**2)
        else:
            # 고차 체른 클래스
            return 0.0
    
    def euler_class(self, curvature_matrix: np.ndarray) -> float:
        """오일러 클래스"""
        # 짝수 차원에서 정의
        if self.vector_bundle.fiber_dim % 2 != 0:
            return 0.0
        
        # Pfaffian 계산 (단순화된 버전)
        return np.linalg.det(curvature_matrix)
    
    def pontryagin_class(self, curvature_matrix: np.ndarray, degree: int) -> float:
        """폰트랴긴 클래스"""
        # p_k = (-1)^k c_k(E_ℂ) (복소화에서의 체른 클래스)
        chern_k = self.chern_class(curvature_matrix, degree)
        return ((-1)**degree) * chern_k.real

class BundleVisualizer:
    """번들 시각화 클래스"""
    
    def __init__(self):
        pass
    
    def plot_trivial_bundle(self, base_range: Tuple[float, float],
                          fiber_dim: int = 2, num_fibers: int = 10):
        """자명한 번들 시각화"""
        fig = plt.figure(figsize=(12, 8))
        
        if fiber_dim == 1:
            # 1차원 섬유: 선 번들
            ax = fig.add_subplot(111, projection='3d')
            
            base_points = np.linspace(base_range[0], base_range[1], num_fibers)
            
            for x in base_points:
                # 각 기저점에서 섬유 (수직선)
                fiber_points = np.linspace(-1, 1, 20)
                xs = np.full_like(fiber_points, x)
                ys = np.zeros_like(fiber_points)
                zs = fiber_points
                
                ax.plot(xs, ys, zs, 'b-', alpha=0.6)
            
            # 기저 공간
            base_x = np.linspace(base_range[0], base_range[1], 100)
            base_y = np.zeros_like(base_x)
            base_z = np.zeros_like(base_x)
            ax.plot(base_x, base_y, base_z, 'r-', linewidth=3, label='Base Space')
            
            ax.set_title('Trivial Line Bundle over R')
            ax.set_xlabel('Base Coordinate')
            ax.set_ylabel('Y')
            ax.set_zlabel('Fiber Coordinate')
            
        elif fiber_dim == 2:
            # 2차원 섬유: 원판 번들
            ax = fig.add_subplot(111, projection='3d')
            
            base_points = np.linspace(base_range[0], base_range[1], num_fibers)
            
            for x in base_points:
                # 각 기저점에서 원판
                theta = np.linspace(0, 2*np.pi, 20)
                r = 0.3
                fiber_x = r * np.cos(theta)
                fiber_y = r * np.sin(theta)
                fiber_z = np.full_like(theta, x)
                
                ax.plot(fiber_z, fiber_x, fiber_y, 'b-', alpha=0.6)
            
            ax.set_title('Trivial 2D Fiber Bundle')
            ax.set_xlabel('Base Coordinate')
            ax.set_ylabel('Fiber X')
            ax.set_zlabel('Fiber Y')
        
        plt.legend()
        plt.show()
    
    def plot_mobius_bundle(self, num_sections: int = 20):
        """뫼비우스 띠 (비자명한 선 번들) 시각화"""
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # 뫼비우스 띠: S¹ 위의 선 번들
        theta = np.linspace(0, 2*np.pi, num_sections)
        
        for t in theta:
            # 각 기저점에서 섬유 (비틀린 선분)
            s = np.linspace(-0.5, 0.5, 10)
            
            # 뫼비우스 매개화
            x = (1 + s * np.cos(t/2)) * np.cos(t)
            y = (1 + s * np.cos(t/2)) * np.sin(t)
            z = s * np.sin(t/2)
            
            ax.plot(x, y, z, 'b-', alpha=0.7)
        
        # 기저 원
        base_theta = np.linspace(0, 2*np.pi, 100)
        base_x = np.cos(base_theta)
        base_y = np.sin(base_theta)
        base_z = np.zeros_like(base_theta)
        ax.plot(base_x, base_y, base_z, 'r-', linewidth=3, label='Base Circle')
        
        ax.set_title('Möbius Strip (Non-trivial Line Bundle)')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        plt.legend()
        plt.show()
    
    def plot_gauge_field(self, gauge_theory: GaugeTheory, potential_name: str,
                        x_range: Tuple[float, float], y_range: Tuple[float, float],
                        resolution: int = 20):
        """게이지 장 시각화"""
        if gauge_theory.principal_bundle.base_dim != 2:
            print("2차원 기저 공간만 지원됩니다")
            return
        
        x_vals = np.linspace(x_range[0], x_range[1], resolution)
        y_vals = np.linspace(y_range[0], y_range[1], resolution)
        X, Y = np.meshgrid(x_vals, y_vals)
        
        # 장강도 계산
        field_strength = np.zeros_like(X)
        
        for i in range(resolution):
            for j in range(resolution):
                point = np.array([X[i, j], Y[i, j]])
                try:
                    F = gauge_theory.field_strength(potential_name, point)
                    # 2D에서 F₁₂ 성분
                    field_strength[i, j] = F[0, 1] if F.shape == (2, 2) else 0
                except:
                    field_strength[i, j] = 0
        
        plt.figure(figsize=(10, 8))
        
        # 장강도 contour plot
        contour = plt.contourf(X, Y, field_strength, levels=20, cmap='RdBu')
        plt.colorbar(contour, label='Field Strength F₁₂')
        
        plt.title(f'Gauge Field Strength: {potential_name}')
        plt.xlabel('x')
        plt.ylabel('y')
        plt.show()

def demonstrate_fiber_bundles():
    """파이버 번들과 연결 시연"""
    print("=== Day 55: 파이버 번들과 연결 시연 ===\n")
    
    # 1. 기본 벡터 번들
    print("1. 벡터 번들 구성")
    print("-" * 50)
    
    # 2차원 다양체 위의 2차원 벡터 번들
    vector_bundle = VectorBundle(2, 2, "real", "TangentBundle")
    
    # 단면들 추가
    def section1(point):
        x, y = point
        return np.array([1.0, 0.0])  # 상수 단면
    
    def section2(point):
        x, y = point
        return np.array([x, y])     # 위치 벡터
    
    def section3(point):
        x, y = point
        return np.array([-y, x])    # 회전 벡터장
    
    vector_bundle.add_section("constant", section1)
    vector_bundle.add_section("position", section2)
    vector_bundle.add_section("rotation", section3)
    
    # 여러 점에서 단면들 평가
    test_points = [
        np.array([0.0, 0.0]),
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0]),
        np.array([1.0, 1.0])
    ]
    
    print("단면들의 값:")
    for i, point in enumerate(test_points):
        print(f"\n점 {i+1}: {point}")
        for section_name in ["constant", "position", "rotation"]:
            value = vector_bundle.evaluate_section(section_name, point)
            print(f"  {section_name}: {value}")
    
    # 2. 주다발 구성
    print("\n\n2. 주다발")
    print("-" * 50)
    
    # 2차원 다양체 위의 U(1) 주다발
    principal_bundle = PrincipalBundle(2, "U1", "U1Bundle")
    
    # 연결 추가 (U(1) 게이지 포텐셜)
    def u1_connection(bundle_point, tangent_vector):
        x, y, theta = bundle_point  # (x,y) = 기저점, theta = U(1) 좌표
        # 단순한 연결: A = y dx - x dy (자기 단극자)
        return tangent_vector[1] * x - tangent_vector[0] * y
    
    principal_bundle.add_connection("monopole", u1_connection)
    
    # 수평 리프트 계산
    def base_curve(t):
        return np.array([np.cos(t), np.sin(t)])  # 단위원
    
    initial_point = np.array([1.0, 0.0, 0.0])  # (x,y,θ)
    
    print("U(1) 주다발의 수평 리프트:")
    try:
        lifted_curve = principal_bundle.horizontal_lift("monopole", base_curve, 
                                                       initial_point, (0, 2*np.pi))
        print(f"초기점: {initial_point}")
        print(f"최종점: {lifted_curve[-1]}")
        print(f"홀로노미: θ 변화 = {lifted_curve[-1][2] - initial_point[2]:.6f}")
    except Exception as e:
        print(f"수평 리프트 계산 오류: {e}")
    
    # 3. 연결과 공변미분
    print("\n\n3. 연결과 공변미분")
    print("-" * 50)
    
    # 벡터 번들에 연결 추가
    connection = Connection(vector_bundle, "custom")
    
    # 연결 계수 정의 (단순화된 예)
    def connection_coeffs(point):
        # 2x2x2 배열: Γ^k_ij
        x, y = point
        gamma = np.zeros((2, 2, 2))
        # 간단한 예: 일부 성분만 0이 아님
        gamma[0, 1, 0] = y
        gamma[1, 0, 1] = x
        return gamma
    
    connection.add_connection_coefficient("default", connection_coeffs)
    
    # 공변미분 계산
    test_point = np.array([1.0, 1.0])
    direction = np.array([1.0, 0.0])
    
    try:
        covariant_deriv = connection.covariant_derivative("position", direction, 
                                                        test_point)
        print(f"점 {test_point}에서 position 단면의 공변미분:")
        print(f"방향: {direction}")
        print(f"공변미분: {covariant_deriv}")
    except Exception as e:
        print(f"공변미분 계산 오류: {e}")
    
    # 4. 게이지 이론
    print("\n\n4. 게이지 이론")
    print("-" * 50)
    
    gauge_theory = GaugeTheory(principal_bundle)
    
    # U(1) 게이지 포텐셜 정의
    def gauge_potential(point):
        x, y = point
        # 벡터 포텐셜 A = (A_x, A_y)
        return np.array([-y/(x**2 + y**2 + 0.1), x/(x**2 + y**2 + 0.1)])
    
    gauge_theory.add_gauge_potential("vortex", gauge_potential)
    
    # 장강도 계산
    test_points_gauge = [
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0]),
        np.array([1.0, 1.0])
    ]
    
    print("게이지 장강도:")
    for point in test_points_gauge:
        try:
            F = gauge_theory.field_strength("vortex", point)
            print(f"점 {point}: F = \n{F}")
        except Exception as e:
            print(f"점 {point}: 장강도 계산 오류: {e}")
    
    # 양-밀스 작용 계산
    integration_points = [np.array([x, y]) for x in np.linspace(-1, 1, 5) 
                         for y in np.linspace(-1, 1, 5)]
    
    try:
        action = gauge_theory.yang_mills_action("vortex", integration_points)
        print(f"\n양-밀스 작용: {action:.6f}")
    except Exception as e:
        print(f"작용 계산 오류: {e}")
    
    # 5. 특성류
    print("\n\n5. 특성류")
    print("-" * 50)
    
    char_class = CharacteristicClass(vector_bundle)
    
    # 예시 곡률 행렬
    curvature_matrix = np.array([[0.5, 0.2], [-0.2, 0.3]])
    
    print("특성류 계산:")
    print(f"곡률 행렬:\n{curvature_matrix}")
    
    c1 = char_class.chern_class(curvature_matrix, 1)
    c2 = char_class.chern_class(curvature_matrix, 2)
    euler = char_class.euler_class(curvature_matrix)
    
    print(f"첫 번째 체른 클래스 c₁: {c1}")
    print(f"두 번째 체른 클래스 c₂: {c2}")
    print(f"오일러 클래스: {euler}")
    
    # 6. 시각화
    print("\n\n6. 시각화")
    print("-" * 50)
    
    visualizer = BundleVisualizer()
    
    print("자명한 번들 시각화...")
    visualizer.plot_trivial_bundle((-2, 2), fiber_dim=1, num_fibers=15)
    
    print("뫼비우스 띠 (비자명한 선 번들) 시각화...")
    visualizer.plot_mobius_bundle(30)
    
    print("게이지 장 시각화...")
    visualizer.plot_gauge_field(gauge_theory, "vortex", (-2, 2), (-2, 2), 25)
    
    # 7. 이론적 확인
    print("\n\n7. 이론적 확인")
    print("-" * 50)
    
    # 코사이클 조건 확인 (간단한 예)
    test_bundle = FiberBundle(2, 1, "GL")
    
    # 전이함수들 정의 (단순한 예)
    def g12(point):
        return np.array([[1.0]])  # 1x1 행렬
    
    def g23(point):
        return np.array([[1.0]])
    
    def g31(point):
        return np.array([[1.0]])
    
    test_bundle.add_transition_function("chart1", "chart2", g12)
    test_bundle.add_transition_function("chart2", "chart3", g23)
    test_bundle.add_transition_function("chart3", "chart1", g31)
    
    cocycle_check = test_bundle.check_cocycle_condition(
        ["chart1", "chart2", "chart3"], 
        [np.array([0.0, 0.0])]
    )
    
    print(f"코사이클 조건 확인: {cocycle_check}")
    
    # 게이지 변환 확인
    def gauge_func(point):
        x, y = point
        return np.exp(1j * (x + y))  # U(1) 게이지 함수
    
    original_potential = gauge_theory.gauge_potentials["vortex"](np.array([1.0, 1.0]))
    transformed_potential = gauge_theory.gauge_transformation("vortex", gauge_func, 
                                                            np.array([1.0, 1.0]))
    
    print(f"\n게이지 변환:")
    print(f"원래 포텐셜: {original_potential}")
    print(f"변환된 포텐셜: {transformed_potential}")

if __name__ == "__main__":
    demonstrate_fiber_bundles()