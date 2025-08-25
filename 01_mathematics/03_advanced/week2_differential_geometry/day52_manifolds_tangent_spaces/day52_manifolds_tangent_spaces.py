"""
Day 52: 다양체와 접촉공간 (Manifolds and Tangent Spaces)
Week 2: Differential Geometry and Manifolds

다양체의 기본 구조와 접촉공간, 벡터장, 그리고 기본적인 미분기하학적 
개념들을 구현합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import minimize, fsolve
from scipy.integrate import odeint, solve_ivp
import sympy as sp
from typing import Callable, Tuple, List, Optional, Dict, Any
import warnings
warnings.filterwarnings('ignore')

class Chart:
    """다양체의 차트 (좌표계) 클래스"""
    
    def __init__(self, domain: Callable, chart_map: Callable, 
                 inverse_map: Callable, name: str = "Chart"):
        """
        차트 초기화
        
        Args:
            domain: 차트가 정의된 영역을 확인하는 함수
            chart_map: 다양체 점 -> 유클리드 공간 좌표
            inverse_map: 유클리드 공간 좌표 -> 다양체 점
            name: 차트 이름
        """
        self.domain = domain
        self.chart_map = chart_map
        self.inverse_map = inverse_map
        self.name = name
        self.dim = None  # 차원은 사용 시 추정
    
    def __call__(self, point) -> np.ndarray:
        """차트 사상 (다양체 점 -> 좌표)"""
        if not self.domain(point):
            raise ValueError(f"점 {point}가 차트 {self.name}의 정의역에 없습니다")
        coords = self.chart_map(point)
        return np.array(coords)
    
    def inverse(self, coords) -> np.ndarray:
        """역차트 사상 (좌표 -> 다양체 점)"""
        point = self.inverse_map(coords)
        return np.array(point)
    
    def transition_map(self, other_chart: 'Chart', coords: np.ndarray) -> np.ndarray:
        """다른 차트로의 좌표 변환"""
        # 좌표 -> 다양체 점 -> 다른 좌표
        point = self.inverse(coords)
        if not other_chart.domain(point):
            raise ValueError("좌표 변환 불가: 대상 차트의 정의역을 벗어남")
        return other_chart(point)

class Manifold:
    """다양체 클래스"""
    
    def __init__(self, dimension: int, name: str = "Manifold"):
        self.dimension = dimension
        self.name = name
        self.charts = {}  # 차트들의 사전
        self.atlas = []   # 아틀라스 (차트들의 모음)
    
    def add_chart(self, chart_name: str, chart: Chart):
        """차트를 다양체에 추가"""
        self.charts[chart_name] = chart
        if chart not in self.atlas:
            self.atlas.append(chart)
    
    def get_chart(self, point, chart_name: str = None) -> Chart:
        """주어진 점을 포함하는 차트 찾기"""
        if chart_name and chart_name in self.charts:
            chart = self.charts[chart_name]
            if chart.domain(point):
                return chart
            else:
                raise ValueError(f"점이 지정된 차트 {chart_name}에 포함되지 않음")
        
        # 자동으로 적절한 차트 찾기
        for chart in self.atlas:
            if chart.domain(point):
                return chart
        
        raise ValueError(f"점 {point}을 포함하는 차트를 찾을 수 없음")
    
    def local_coordinates(self, point, chart_name: str = None) -> Tuple[np.ndarray, Chart]:
        """점의 국소 좌표 반환"""
        chart = self.get_chart(point, chart_name)
        coords = chart(point)
        return coords, chart

class TangentVector:
    """접촉벡터 클래스"""
    
    def __init__(self, point: np.ndarray, components: np.ndarray, 
                 chart: Chart, manifold: Manifold):
        """
        접촉벡터 초기화
        
        Args:
            point: 다양체 위의 점
            components: 좌표 기저에서의 성분
            chart: 사용하는 차트
            manifold: 소속 다양체
        """
        self.point = point
        self.components = np.array(components)
        self.chart = chart
        self.manifold = manifold
    
    def __add__(self, other: 'TangentVector') -> 'TangentVector':
        """접촉벡터 덧셈"""
        if not np.allclose(self.point, other.point):
            raise ValueError("다른 점의 접촉벡터들은 더할 수 없습니다")
        
        # 같은 차트인지 확인
        if self.chart != other.chart:
            # 좌표 변환 필요 (간단한 구현)
            other_components = other.components  # 실제로는 변환 필요
        else:
            other_components = other.components
        
        new_components = self.components + other_components
        return TangentVector(self.point, new_components, self.chart, self.manifold)
    
    def __mul__(self, scalar: float) -> 'TangentVector':
        """스칼라 곱"""
        new_components = scalar * self.components
        return TangentVector(self.point, new_components, self.chart, self.manifold)
    
    def __rmul__(self, scalar: float) -> 'TangentVector':
        return self.__mul__(scalar)
    
    def directional_derivative(self, func: Callable) -> float:
        """방향미분 계산"""
        eps = 1e-8
        
        # 접촉벡터 방향으로 작은 변위
        coords, _ = self.manifold.local_coordinates(self.point)
        perturbed_coords = coords + eps * self.components
        
        try:
            perturbed_point = self.chart.inverse(perturbed_coords)
            return (func(perturbed_point) - func(self.point)) / eps
        except:
            # 수치 미분으로 근사
            derivative = 0
            for i, comp in enumerate(self.components):
                if abs(comp) > eps:
                    coord_copy = coords.copy()
                    coord_copy[i] += eps
                    perturbed_point = self.chart.inverse(coord_copy)
                    derivative += comp * (func(perturbed_point) - func(self.point)) / eps
            return derivative

class TangentSpace:
    """접촉공간 클래스"""
    
    def __init__(self, point: np.ndarray, manifold: Manifold, chart: Chart):
        self.point = point
        self.manifold = manifold
        self.chart = chart
        self.dimension = manifold.dimension
    
    def basis_vector(self, index: int) -> TangentVector:
        """좌표 기저 벡터 ∂/∂x^i"""
        components = np.zeros(self.dimension)
        components[index] = 1.0
        return TangentVector(self.point, components, self.chart, self.manifold)
    
    def vector(self, components: np.ndarray) -> TangentVector:
        """성분으로부터 접촉벡터 생성"""
        return TangentVector(self.point, components, self.chart, self.manifold)

class VectorField:
    """벡터장 클래스"""
    
    def __init__(self, components: List[Callable], manifold: Manifold, 
                 name: str = "VectorField"):
        """
        벡터장 초기화
        
        Args:
            components: 각 좌표 방향 성분 함수들
            manifold: 정의된 다양체
            name: 벡터장 이름
        """
        self.components = components
        self.manifold = manifold
        self.name = name
    
    def __call__(self, point: np.ndarray, chart_name: str = None) -> TangentVector:
        """점에서 벡터장의 값"""
        coords, chart = self.manifold.local_coordinates(point, chart_name)
        
        # 성분 함수들 계산
        comp_values = []
        for comp_func in self.components:
            comp_values.append(comp_func(*coords))
        
        return TangentVector(point, np.array(comp_values), chart, self.manifold)
    
    def __add__(self, other: 'VectorField') -> 'VectorField':
        """벡터장 덧셈"""
        def new_components(i):
            return lambda *coords: (self.components[i](*coords) + 
                                  other.components[i](*coords))
        
        new_comp_list = [new_components(i) for i in range(len(self.components))]
        return VectorField(new_comp_list, self.manifold, 
                          f"({self.name} + {other.name})")
    
    def __mul__(self, func: Callable) -> 'VectorField':
        """함수와의 곱 (fX)"""
        def new_components(i):
            return lambda *coords: (func(*coords) * self.components[i](*coords))
        
        new_comp_list = [new_components(i) for i in range(len(self.components))]
        return VectorField(new_comp_list, self.manifold,
                          f"f * {self.name}")
    
    def lie_bracket(self, other: 'VectorField') -> 'VectorField':
        """라이 브래킷 [X, Y] = XY - YX"""
        # 간단한 구현 (실제로는 더 정교한 방법 필요)
        def bracket_component(i):
            def component(*coords):
                eps = 1e-6
                
                # X(Y^i) 계산
                xy_val = 0
                for j in range(self.manifold.dimension):
                    coords_plus = list(coords)
                    coords_plus[j] += eps
                    xy_val += self.components[j](*coords) * (
                        other.components[i](*coords_plus) - 
                        other.components[i](*coords)) / eps
                
                # Y(X^i) 계산
                yx_val = 0
                for j in range(self.manifold.dimension):
                    coords_plus = list(coords)
                    coords_plus[j] += eps
                    yx_val += other.components[j](*coords) * (
                        self.components[i](*coords_plus) - 
                        self.components[i](*coords)) / eps
                
                return xy_val - yx_val
            
            return component
        
        bracket_components = [bracket_component(i) 
                            for i in range(self.manifold.dimension)]
        return VectorField(bracket_components, self.manifold,
                          f"[{self.name}, {other.name}]")

class SmoothMap:
    """매끄러운 사상 클래스"""
    
    def __init__(self, map_func: Callable, domain_manifold: Manifold,
                 codomain_manifold: Manifold, name: str = "SmoothMap"):
        self.map_func = map_func
        self.domain = domain_manifold
        self.codomain = codomain_manifold
        self.name = name
    
    def __call__(self, point: np.ndarray) -> np.ndarray:
        """사상 적용"""
        return np.array(self.map_func(point))
    
    def differential(self, point: np.ndarray, tangent_vector: TangentVector) -> TangentVector:
        """사상의 미분 (푸시포워드)"""
        eps = 1e-8
        
        # 접촉벡터 방향으로 작은 변위
        coords, chart = self.domain.local_coordinates(point)
        perturbed_coords = coords + eps * tangent_vector.components
        perturbed_point = chart.inverse(perturbed_coords)
        
        # 사상 적용
        image_point = self(point)
        perturbed_image = self(perturbed_point)
        
        # 여상에서의 접촉벡터 계산
        image_coords, image_chart = self.codomain.local_coordinates(image_point)
        perturbed_image_coords, _ = self.codomain.local_coordinates(perturbed_image)
        
        image_components = (perturbed_image_coords - image_coords) / eps
        
        return TangentVector(image_point, image_components, 
                           image_chart, self.codomain)

class CommonManifolds:
    """일반적인 다양체들"""
    
    @staticmethod
    def sphere(radius: float = 1.0) -> Manifold:
        """2차원 구면 S²"""
        sphere = Manifold(2, f"S²(r={radius})")
        
        # 북극을 제외한 구면 (구면좌표)
        def north_domain(point):
            x, y, z = point
            return abs(x**2 + y**2 + z**2 - radius**2) < 1e-10 and z < radius - 1e-6
        
        def north_chart(point):
            x, y, z = point
            # 구면투영 (stereographic projection)
            denom = radius - z
            if abs(denom) < 1e-10:
                raise ValueError("북극에서 정의되지 않음")
            u = radius * x / denom
            v = radius * y / denom
            return (u, v)
        
        def north_inverse(coords):
            u, v = coords
            denom = radius**2 + u**2 + v**2
            x = 2 * radius * u / denom
            y = 2 * radius * v / denom
            z = radius * (radius**2 - u**2 - v**2) / denom
            return (x, y, z)
        
        north_chart_obj = Chart(north_domain, north_chart, north_inverse, "North")
        sphere.add_chart("north", north_chart_obj)
        
        # 남극을 제외한 구면
        def south_domain(point):
            x, y, z = point
            return abs(x**2 + y**2 + z**2 - radius**2) < 1e-10 and z > -radius + 1e-6
        
        def south_chart(point):
            x, y, z = point
            denom = radius + z
            if abs(denom) < 1e-10:
                raise ValueError("남극에서 정의되지 않음")
            u = radius * x / denom
            v = radius * y / denom
            return (u, v)
        
        def south_inverse(coords):
            u, v = coords
            denom = radius**2 + u**2 + v**2
            x = 2 * radius * u / denom
            y = 2 * radius * v / denom
            z = radius * (u**2 + v**2 - radius**2) / denom
            return (x, y, z)
        
        south_chart_obj = Chart(south_domain, south_chart, south_inverse, "South")
        sphere.add_chart("south", south_chart_obj)
        
        return sphere
    
    @staticmethod
    def torus(R: float = 2.0, r: float = 1.0) -> Manifold:
        """2차원 원환체 T²"""
        torus = Manifold(2, f"T²(R={R}, r={r})")
        
        # 전체 원환체를 덮는 차트 (각도 좌표)
        def torus_domain(point):
            x, y, z = point
            # 원환체 방정식 확인
            rho = np.sqrt(x**2 + y**2)
            return abs((rho - R)**2 + z**2 - r**2) < 1e-8
        
        def torus_chart(point):
            x, y, z = point
            # (u, v) ∈ [0, 2π) × [0, 2π)
            u = np.arctan2(y, x)
            if u < 0:
                u += 2*np.pi
            
            rho = np.sqrt(x**2 + y**2)
            v = np.arctan2(z, rho - R)
            if v < 0:
                v += 2*np.pi
            
            return (u, v)
        
        def torus_inverse(coords):
            u, v = coords
            x = (R + r * np.cos(v)) * np.cos(u)
            y = (R + r * np.cos(v)) * np.sin(u)
            z = r * np.sin(v)
            return (x, y, z)
        
        torus_chart_obj = Chart(torus_domain, torus_chart, torus_inverse, "Standard")
        torus.add_chart("standard", torus_chart_obj)
        
        return torus
    
    @staticmethod
    def euclidean_space(dimension: int) -> Manifold:
        """유클리드 공간 R^n"""
        euclidean = Manifold(dimension, f"R^{dimension}")
        
        def euclidean_domain(point):
            return len(point) == dimension
        
        def euclidean_chart(point):
            return tuple(point)
        
        def euclidean_inverse(coords):
            return coords
        
        chart = Chart(euclidean_domain, euclidean_chart, euclidean_inverse, "Standard")
        euclidean.add_chart("standard", chart)
        
        return euclidean

class Geodesic:
    """측지선 클래스"""
    
    def __init__(self, manifold: Manifold, metric_components: List[List[Callable]]):
        """
        측지선 초기화
        
        Args:
            manifold: 다양체
            metric_components: 계량 텐서 성분 g_ij
        """
        self.manifold = manifold
        self.metric = metric_components
        self.dimension = manifold.dimension
    
    def christoffel_symbols(self, coords: np.ndarray) -> np.ndarray:
        """크리스토펠 기호 계산 (수치적)"""
        eps = 1e-6
        n = self.dimension
        gamma = np.zeros((n, n, n))
        
        # 계량 텐서 계산
        g = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                g[i, j] = self.metric[i][j](*coords)
        
        g_inv = np.linalg.inv(g)
        
        # 계량의 편미분 계산 (수치적)
        dg = np.zeros((n, n, n))
        for k in range(n):
            coords_plus = coords.copy()
            coords_minus = coords.copy()
            coords_plus[k] += eps
            coords_minus[k] -= eps
            
            for i in range(n):
                for j in range(n):
                    g_plus = self.metric[i][j](*coords_plus)
                    g_minus = self.metric[i][j](*coords_minus)
                    dg[k, i, j] = (g_plus - g_minus) / (2 * eps)
        
        # 크리스토펠 기호 계산
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    for l in range(n):
                        gamma[k, i, j] += 0.5 * g_inv[k, l] * (
                            dg[i, l, j] + dg[j, l, i] - dg[l, i, j])
        
        return gamma
    
    def geodesic_equation(self, t: float, state: np.ndarray) -> np.ndarray:
        """측지선 방정식 d²x/dt² + Γ(dx/dt)(dx/dt) = 0"""
        n = self.dimension
        coords = state[:n]
        velocities = state[n:]
        
        gamma = self.christoffel_symbols(coords)
        
        # 가속도 계산
        accelerations = np.zeros(n)
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    accelerations[k] -= gamma[k, i, j] * velocities[i] * velocities[j]
        
        return np.concatenate([velocities, accelerations])
    
    def compute_geodesic(self, initial_point: np.ndarray, 
                        initial_velocity: np.ndarray,
                        t_span: Tuple[float, float],
                        t_eval: Optional[np.ndarray] = None) -> np.ndarray:
        """측지선 계산"""
        initial_state = np.concatenate([initial_point, initial_velocity])
        
        if t_eval is None:
            t_eval = np.linspace(t_span[0], t_span[1], 100)
        
        solution = solve_ivp(self.geodesic_equation, t_span, initial_state,
                           t_eval=t_eval, method='RK45', rtol=1e-8)
        
        return solution.y[:self.dimension].T  # 위치만 반환

class ManifoldVisualizer:
    """다양체 시각화 클래스"""
    
    def __init__(self, manifold: Manifold):
        self.manifold = manifold
    
    def plot_manifold_2d_in_3d(self, chart_name: str = None, 
                              u_range: Tuple[float, float] = (-2, 2),
                              v_range: Tuple[float, float] = (-2, 2),
                              resolution: int = 50):
        """2차원 다양체의 3차원 시각화"""
        if self.manifold.dimension != 2:
            raise ValueError("2차원 다양체만 지원됩니다")
        
        # 차트 선택
        if chart_name:
            chart = self.manifold.charts[chart_name]
        else:
            chart = self.manifold.atlas[0]
        
        # 매개변수 격자 생성
        u_vals = np.linspace(u_range[0], u_range[1], resolution)
        v_vals = np.linspace(v_range[0], v_range[1], resolution)
        U, V = np.meshgrid(u_vals, v_vals)
        
        # 다양체 위의 점들 계산
        X = np.zeros_like(U)
        Y = np.zeros_like(U)
        Z = np.zeros_like(U)
        
        for i in range(resolution):
            for j in range(resolution):
                try:
                    coords = (U[i, j], V[i, j])
                    point = chart.inverse(coords)
                    X[i, j] = point[0]
                    Y[i, j] = point[1]
                    Z[i, j] = point[2] if len(point) > 2 else 0
                except:
                    X[i, j] = np.nan
                    Y[i, j] = np.nan
                    Z[i, j] = np.nan
        
        # 시각화
        fig = plt.figure(figsize=(12, 9))
        
        # 3D 플롯
        ax1 = fig.add_subplot(2, 2, 1, projection='3d')
        ax1.plot_surface(X, Y, Z, alpha=0.7, cmap='viridis')
        ax1.set_title(f'{self.manifold.name} - 3D View')
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Z')
        
        # 좌표 격자
        ax2 = fig.add_subplot(2, 2, 2)
        ax2.contour(U, V, np.sqrt((X[1:, :] - X[:-1, :])**2 + 
                                 (Y[1:, :] - Y[:-1, :])**2 + 
                                 (Z[1:, :] - Z[:-1, :])**2)[:-1, :])
        ax2.set_title('Coordinate Grid')
        ax2.set_xlabel('u')
        ax2.set_ylabel('v')
        
        # 다른 관점에서의 3D 플롯
        ax3 = fig.add_subplot(2, 2, 3, projection='3d')
        ax3.plot_wireframe(X, Y, Z, alpha=0.6)
        ax3.set_title(f'{self.manifold.name} - Wireframe')
        ax3.set_xlabel('X')
        ax3.set_ylabel('Y')
        ax3.set_zlabel('Z')
        
        # 매개변수 공간
        ax4 = fig.add_subplot(2, 2, 4)
        ax4.contourf(U, V, U**2 + V**2, levels=20, cmap='coolwarm')
        ax4.set_title('Parameter Space')
        ax4.set_xlabel('u')
        ax4.set_ylabel('v')
        
        plt.tight_layout()
        plt.show()
    
    def plot_vector_field(self, vector_field: VectorField, 
                         chart_name: str = None,
                         u_range: Tuple[float, float] = (-1, 1),
                         v_range: Tuple[float, float] = (-1, 1),
                         resolution: int = 15):
        """벡터장 시각화"""
        if self.manifold.dimension != 2:
            raise ValueError("2차원 다양체만 지원됩니다")
        
        # 차트 선택
        if chart_name:
            chart = self.manifold.charts[chart_name]
        else:
            chart = self.manifold.atlas[0]
        
        # 격자 생성
        u_vals = np.linspace(u_range[0], u_range[1], resolution)
        v_vals = np.linspace(v_range[0], v_range[1], resolution)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 매개변수 공간에서의 벡터장
        U_grid = []
        V_grid = []
        DU = []
        DV = []
        
        for u in u_vals:
            for v in v_vals:
                try:
                    coords = np.array([u, v])
                    point = chart.inverse(coords)
                    
                    if chart.domain(point):
                        tangent_vec = vector_field(point, chart_name)
                        
                        U_grid.append(u)
                        V_grid.append(v)
                        DU.append(tangent_vec.components[0])
                        DV.append(tangent_vec.components[1])
                        
                except:
                    continue
        
        ax1.quiver(U_grid, V_grid, DU, DV, alpha=0.7)
        ax1.set_title(f'Vector Field: {vector_field.name} (Parameter Space)')
        ax1.set_xlabel('u')
        ax1.set_ylabel('v')
        ax1.grid(True)
        
        # 3D 공간에서의 벡터장 (2차원 다양체인 경우)
        if hasattr(chart, 'inverse'):
            X_pos = []
            Y_pos = []
            Z_pos = []
            VX = []
            VY = []
            VZ = []
            
            for u in u_vals[::2]:  # 더 적은 해상도로
                for v in v_vals[::2]:
                    try:
                        coords = np.array([u, v])
                        point = chart.inverse(coords)
                        
                        if len(point) >= 3 and chart.domain(point):
                            # 접촉벡터를 3D 공간으로 변환
                            eps = 1e-6
                            coords_plus = coords + eps * np.array([1, 0])
                            point_plus = chart.inverse(coords_plus)
                            dx_du = (np.array(point_plus) - np.array(point)) / eps
                            
                            coords_plus = coords + eps * np.array([0, 1])
                            point_plus = chart.inverse(coords_plus)
                            dx_dv = (np.array(point_plus) - np.array(point)) / eps
                            
                            tangent_vec = vector_field(point, chart_name)
                            vec_3d = (tangent_vec.components[0] * dx_du + 
                                    tangent_vec.components[1] * dx_dv)
                            
                            X_pos.append(point[0])
                            Y_pos.append(point[1])
                            Z_pos.append(point[2] if len(point) > 2 else 0)
                            VX.append(vec_3d[0])
                            VY.append(vec_3d[1])
                            VZ.append(vec_3d[2] if len(vec_3d) > 2 else 0)
                            
                    except:
                        continue
            
            if len(X_pos) > 0:
                ax2 = fig.add_subplot(1, 2, 2, projection='3d')
                ax2.quiver(X_pos, Y_pos, Z_pos, VX, VY, VZ, alpha=0.7)
                ax2.set_title(f'Vector Field: {vector_field.name} (3D Space)')
                ax2.set_xlabel('X')
                ax2.set_ylabel('Y')
                ax2.set_zlabel('Z')
        
        plt.tight_layout()
        plt.show()

def demonstrate_manifolds():
    """다양체 이론 시연"""
    print("=== Day 52: 다양체와 접촉공간 시연 ===\n")
    
    # 1. 구면 S² 생성 및 분석
    print("1. 구면 S² 분석")
    print("-" * 40)
    
    sphere = CommonManifolds.sphere(1.0)
    print(f"생성된 다양체: {sphere.name}")
    print(f"차원: {sphere.dimension}")
    print(f"차트 개수: {len(sphere.atlas)}")
    
    # 테스트 점들
    test_points = [
        np.array([0.6, 0.8, 0.0]),  # 적도 위의 점
        np.array([0.0, 0.0, 0.9]),  # 북반구
        np.array([0.0, 0.0, -0.9]), # 남반구
    ]
    
    for i, point in enumerate(test_points):
        print(f"\n점 {i+1}: {point}")
        try:
            coords, chart = sphere.local_coordinates(point)
            print(f"  차트: {chart.name}")
            print(f"  국소좌표: {coords}")
            
            # 역변환 확인
            reconstructed = chart.inverse(coords)
            error = np.linalg.norm(reconstructed - point)
            print(f"  역변환 오차: {error:.2e}")
            
        except Exception as e:
            print(f"  오류: {e}")
    
    # 2. 접촉공간과 접촉벡터
    print("\n\n2. 접촉공간과 접촉벡터")
    print("-" * 40)
    
    point = np.array([0.6, 0.8, 0.0])
    coords, chart = sphere.local_coordinates(point)
    tangent_space = TangentSpace(point, sphere, chart)
    
    print(f"점 {point}에서의 접촉공간:")
    print(f"차원: {tangent_space.dimension}")
    
    # 기저 벡터들
    e1 = tangent_space.basis_vector(0)
    e2 = tangent_space.basis_vector(1)
    
    print(f"기저벡터 1: {e1.components}")
    print(f"기저벡터 2: {e2.components}")
    
    # 일반적인 접촉벡터
    v = tangent_space.vector([1.5, -0.5])
    print(f"접촉벡터 v: {v.components}")
    
    # 벡터 연산
    v_sum = e1 + 2*e2
    print(f"e₁ + 2e₂: {v_sum.components}")
    
    # 3. 벡터장 정의
    print("\n\n3. 벡터장")
    print("-" * 40)
    
    # 유클리드 공간에서 간단한 벡터장
    euclidean = CommonManifolds.euclidean_space(2)
    
    # 회전 벡터장 (-y, x)
    rotation_field = VectorField(
        [lambda x, y: -y, lambda x, y: x],
        euclidean,
        "Rotation"
    )
    
    # 방사형 벡터장 (x, y)
    radial_field = VectorField(
        [lambda x, y: x, lambda x, y: y],
        euclidean,
        "Radial"
    )
    
    test_point_2d = np.array([1.0, 0.5])
    print(f"점 {test_point_2d}에서:")
    
    rot_vec = rotation_field(test_point_2d)
    rad_vec = radial_field(test_point_2d)
    
    print(f"회전 벡터장: {rot_vec.components}")
    print(f"방사형 벡터장: {rad_vec.components}")
    
    # 벡터장 합
    combined_field = rotation_field + radial_field
    combined_vec = combined_field(test_point_2d)
    print(f"합성 벡터장: {combined_vec.components}")
    
    # 라이 브래킷
    lie_bracket = rotation_field.lie_bracket(radial_field)
    bracket_vec = lie_bracket(test_point_2d)
    print(f"라이 브래킷: {bracket_vec.components}")
    
    # 4. 원환체 분석
    print("\n\n4. 원환체 T² 분석")
    print("-" * 40)
    
    torus = CommonManifolds.torus(2.0, 1.0)
    print(f"생성된 다양체: {torus.name}")
    
    # 원환체 위의 점
    torus_point = np.array([3.0, 0.0, 0.0])  # (R+r, 0, 0)
    try:
        coords, chart = torus.local_coordinates(torus_point)
        print(f"점 {torus_point}")
        print(f"국소좌표: {coords}")
        print(f"각도 좌표: ({coords[0]:.3f}, {coords[1]:.3f}) rad")
        print(f"각도 (도): ({np.degrees(coords[0]):.1f}°, {np.degrees(coords[1]):.1f}°)")
        
    except Exception as e:
        print(f"오류: {e}")
    
    # 5. 매끄러운 사상
    print("\n\n5. 매끄러운 사상과 미분")
    print("-" * 40)
    
    # R² → R² 사상 (x, y) ↦ (x², xy)
    def map_function(point):
        x, y = point
        return [x**2, x*y]
    
    smooth_map = SmoothMap(map_function, euclidean, euclidean, "Polynomial")
    
    test_point = np.array([2.0, 1.0])
    image_point = smooth_map(test_point)
    print(f"사상 f: {test_point} ↦ {image_point}")
    
    # 접촉벡터의 미분
    tangent_vec = TangentVector(test_point, np.array([1.0, 0.5]), 
                               euclidean.charts['standard'], euclidean)
    
    pushforward_vec = smooth_map.differential(test_point, tangent_vec)
    print(f"접촉벡터: {tangent_vec.components}")
    print(f"푸시포워드: {pushforward_vec.components}")
    
    # 6. 시각화
    print("\n\n6. 시각화")
    print("-" * 40)
    print("구면과 원환체를 시각화합니다...")
    
    # 구면 시각화
    sphere_viz = ManifoldVisualizer(sphere)
    sphere_viz.plot_manifold_2d_in_3d("north", (-3, 3), (-3, 3), 30)
    
    # 원환체 시각화  
    torus_viz = ManifoldVisualizer(torus)
    torus_viz.plot_manifold_2d_in_3d("standard", (0, 2*np.pi), (0, 2*np.pi), 30)
    
    # 벡터장 시각화 (유클리드 공간)
    euclidean_viz = ManifoldVisualizer(euclidean)
    euclidean_viz.plot_vector_field(rotation_field, "standard", (-2, 2), (-2, 2), 12)

if __name__ == "__main__":
    demonstrate_manifolds()