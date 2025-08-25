"""
Day 53: 리만 기하학과 리만 텐서 (Riemannian Geometry and Riemann Tensor)
Week 2: Differential Geometry and Manifolds

리만 계량을 갖는 다양체에서의 곡률 텐서, 크리스토펠 기호, 측지선,
그리고 곡률의 기하학적 의미를 구현합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import minimize, solve_ivp
from scipy.integrate import quad, dblquad
import sympy as sp
from typing import Callable, Tuple, List, Optional, Dict, Any
import warnings
warnings.filterwarnings('ignore')

class RiemannianMetric:
    """리만 계량 클래스"""
    
    def __init__(self, metric_components: List[List[Callable]], 
                 coordinate_names: List[str], dimension: int):
        """
        리만 계량 초기화
        
        Args:
            metric_components: 계량 텐서 성분 g_ij(x^1, ..., x^n)
            coordinate_names: 좌표 이름들
            dimension: 다양체 차원
        """
        self.metric_components = metric_components
        self.coordinate_names = coordinate_names
        self.dimension = dimension
        self.eps = 1e-8  # 수치 미분용
    
    def metric_tensor(self, coords: np.ndarray) -> np.ndarray:
        """점에서 계량 텐서 행렬 계산"""
        g = np.zeros((self.dimension, self.dimension))
        for i in range(self.dimension):
            for j in range(self.dimension):
                g[i, j] = self.metric_components[i][j](*coords)
        return g
    
    def inverse_metric(self, coords: np.ndarray) -> np.ndarray:
        """역계량 텐서 g^ij"""
        g = self.metric_tensor(coords)
        return np.linalg.inv(g)
    
    def determinant(self, coords: np.ndarray) -> float:
        """계량 텐서의 행렬식"""
        g = self.metric_tensor(coords)
        return np.linalg.det(g)
    
    def inner_product(self, coords: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> float:
        """벡터들의 내적 g(v1, v2)"""
        g = self.metric_tensor(coords)
        return v1.T @ g @ v2
    
    def norm(self, coords: np.ndarray, vector: np.ndarray) -> float:
        """벡터의 노름 √g(v, v)"""
        return np.sqrt(self.inner_product(coords, vector, vector))
    
    def volume_element(self, coords: np.ndarray) -> float:
        """부피소 √det(g)"""
        return np.sqrt(abs(self.determinant(coords)))

class ChristoffelSymbols:
    """크리스토펠 기호 클래스"""
    
    def __init__(self, metric: RiemannianMetric):
        self.metric = metric
        self.dimension = metric.dimension
        self.eps = 1e-6
    
    def christoffel_symbol(self, coords: np.ndarray, k: int, i: int, j: int) -> float:
        """
        크리스토펠 기호 Γ^k_ij 계산
        
        Γ^k_ij = (1/2) g^kl (∂g_il/∂x^j + ∂g_jl/∂x^i - ∂g_ij/∂x^l)
        """
        g_inv = self.metric.inverse_metric(coords)
        result = 0.0
        
        for l in range(self.dimension):
            # 편미분들을 수치적으로 계산
            
            # ∂g_il/∂x^j
            coords_plus = coords.copy()
            coords_minus = coords.copy()
            coords_plus[j] += self.eps
            coords_minus[j] -= self.eps
            
            g_il_plus = self.metric.metric_components[i][l](*coords_plus)
            g_il_minus = self.metric.metric_components[i][l](*coords_minus)
            dg_il_dxj = (g_il_plus - g_il_minus) / (2 * self.eps)
            
            # ∂g_jl/∂x^i
            coords_plus = coords.copy()
            coords_minus = coords.copy()
            coords_plus[i] += self.eps
            coords_minus[i] -= self.eps
            
            g_jl_plus = self.metric.metric_components[j][l](*coords_plus)
            g_jl_minus = self.metric.metric_components[j][l](*coords_minus)
            dg_jl_dxi = (g_jl_plus - g_jl_minus) / (2 * self.eps)
            
            # ∂g_ij/∂x^l
            coords_plus = coords.copy()
            coords_minus = coords.copy()
            coords_plus[l] += self.eps
            coords_minus[l] -= self.eps
            
            g_ij_plus = self.metric.metric_components[i][j](*coords_plus)
            g_ij_minus = self.metric.metric_components[i][j](*coords_minus)
            dg_ij_dxl = (g_ij_plus - g_ij_minus) / (2 * self.eps)
            
            result += 0.5 * g_inv[k, l] * (dg_il_dxj + dg_jl_dxi - dg_ij_dxl)
        
        return result
    
    def all_christoffel_symbols(self, coords: np.ndarray) -> np.ndarray:
        """모든 크리스토펠 기호 계산"""
        gamma = np.zeros((self.dimension, self.dimension, self.dimension))
        
        for k in range(self.dimension):
            for i in range(self.dimension):
                for j in range(self.dimension):
                    gamma[k, i, j] = self.christoffel_symbol(coords, k, i, j)
        
        return gamma

class RiemannCurvatureTensor:
    """리만 곡률 텐서 클래스"""
    
    def __init__(self, metric: RiemannianMetric):
        self.metric = metric
        self.christoffel = ChristoffelSymbols(metric)
        self.dimension = metric.dimension
        self.eps = 1e-6
    
    def riemann_tensor_component(self, coords: np.ndarray, 
                               l: int, i: int, j: int, k: int) -> float:
        """
        리만 곡률 텐서 성분 R^l_ijk 계산
        
        R^l_ijk = ∂Γ^l_jk/∂x^i - ∂Γ^l_ik/∂x^j + Γ^m_jk Γ^l_im - Γ^m_ik Γ^l_jm
        """
        # 크리스토펠 기호들 계산
        gamma = self.christoffel.all_christoffel_symbols(coords)
        
        # 편미분들
        coords_plus = coords.copy()
        coords_minus = coords.copy()
        coords_plus[i] += self.eps
        coords_minus[i] -= self.eps
        
        gamma_plus = self.christoffel.christoffel_symbol(coords_plus, l, j, k)
        gamma_minus = self.christoffel.christoffel_symbol(coords_minus, l, j, k)
        dgamma_ljk_dxi = (gamma_plus - gamma_minus) / (2 * self.eps)
        
        coords_plus = coords.copy()
        coords_minus = coords.copy()
        coords_plus[j] += self.eps
        coords_minus[j] -= self.eps
        
        gamma_plus = self.christoffel.christoffel_symbol(coords_plus, l, i, k)
        gamma_minus = self.christoffel.christoffel_symbol(coords_minus, l, i, k)
        dgamma_lik_dxj = (gamma_plus - gamma_minus) / (2 * self.eps)
        
        # 곱셈 항들
        sum1 = 0
        sum2 = 0
        for m in range(self.dimension):
            sum1 += gamma[m, j, k] * gamma[l, i, m]
            sum2 += gamma[m, i, k] * gamma[l, j, m]
        
        return dgamma_ljk_dxi - dgamma_lik_dxj + sum1 - sum2
    
    def riemann_tensor(self, coords: np.ndarray) -> np.ndarray:
        """완전한 리만 곡률 텐서 R_ijkl"""
        R_upper = np.zeros((self.dimension, self.dimension, self.dimension, self.dimension))
        R_lower = np.zeros((self.dimension, self.dimension, self.dimension, self.dimension))
        
        # R^l_ijk 계산
        for l in range(self.dimension):
            for i in range(self.dimension):
                for j in range(self.dimension):
                    for k in range(self.dimension):
                        R_upper[l, i, j, k] = self.riemann_tensor_component(coords, l, i, j, k)
        
        # 지표 내리기: R_hijkl = g_hl R^l_ijk
        g = self.metric.metric_tensor(coords)
        for h in range(self.dimension):
            for i in range(self.dimension):
                for j in range(self.dimension):
                    for k in range(self.dimension):
                        for l in range(self.dimension):
                            R_lower[h, i, j, k] += g[h, l] * R_upper[l, i, j, k]
        
        return R_lower
    
    def ricci_tensor(self, coords: np.ndarray) -> np.ndarray:
        """리치 텐서 Ric_ij = R^k_ikj"""
        ricci = np.zeros((self.dimension, self.dimension))
        
        for i in range(self.dimension):
            for j in range(self.dimension):
                for k in range(self.dimension):
                    ricci[i, j] += self.riemann_tensor_component(coords, k, i, k, j)
        
        return ricci
    
    def scalar_curvature(self, coords: np.ndarray) -> float:
        """스칼라 곡률 R = g^ij Ric_ij"""
        ricci = self.ricci_tensor(coords)
        g_inv = self.metric.inverse_metric(coords)
        
        scalar_curv = 0.0
        for i in range(self.dimension):
            for j in range(self.dimension):
                scalar_curv += g_inv[i, j] * ricci[i, j]
        
        return scalar_curv
    
    def einstein_tensor(self, coords: np.ndarray) -> np.ndarray:
        """아인슈타인 텐서 G_ij = Ric_ij - (1/2)R g_ij"""
        ricci = self.ricci_tensor(coords)
        scalar_curv = self.scalar_curvature(coords)
        g = self.metric.metric_tensor(coords)
        
        einstein = ricci - 0.5 * scalar_curv * g
        return einstein
    
    def sectional_curvature(self, coords: np.ndarray, 
                          v1: np.ndarray, v2: np.ndarray) -> float:
        """
        섹션 곡률 K(v1, v2) = g(R(v1,v2)v2, v1) / [g(v1,v1)g(v2,v2) - g(v1,v2)²]
        """
        # R(v1, v2)v2 계산
        R = self.riemann_tensor(coords)
        R_v1_v2_v2 = np.zeros(self.dimension)
        
        for l in range(self.dimension):
            for i in range(self.dimension):
                for j in range(self.dimension):
                    for k in range(self.dimension):
                        R_v1_v2_v2[l] += R[l, i, j, k] * v1[i] * v2[j] * v2[k]
        
        # 내적들 계산
        numerator = self.metric.inner_product(coords, R_v1_v2_v2, v1)
        
        g_v1_v1 = self.metric.inner_product(coords, v1, v1)
        g_v2_v2 = self.metric.inner_product(coords, v2, v2)
        g_v1_v2 = self.metric.inner_product(coords, v1, v2)
        
        denominator = g_v1_v1 * g_v2_v2 - g_v1_v2**2
        
        if abs(denominator) < self.eps:
            return 0.0  # 선형종속인 경우
        
        return numerator / denominator

class Geodesic:
    """측지선 클래스"""
    
    def __init__(self, metric: RiemannianMetric):
        self.metric = metric
        self.christoffel = ChristoffelSymbols(metric)
        self.dimension = metric.dimension
    
    def geodesic_equation(self, t: float, state: np.ndarray) -> np.ndarray:
        """
        측지선 방정식: d²x^k/dt² + Γ^k_ij (dx^i/dt)(dx^j/dt) = 0
        
        state = [x^1, ..., x^n, dx^1/dt, ..., dx^n/dt]
        """
        n = self.dimension
        coords = state[:n]
        velocities = state[n:]
        
        # 크리스토펠 기호들 계산
        gamma = self.christoffel.all_christoffel_symbols(coords)
        
        # 가속도 계산
        accelerations = np.zeros(n)
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    accelerations[k] -= gamma[k, i, j] * velocities[i] * velocities[j]
        
        return np.concatenate([velocities, accelerations])
    
    def compute_geodesic(self, initial_coords: np.ndarray, 
                        initial_velocity: np.ndarray,
                        t_span: Tuple[float, float],
                        t_eval: Optional[np.ndarray] = None) -> Dict:
        """측지선 계산"""
        initial_state = np.concatenate([initial_coords, initial_velocity])
        
        if t_eval is None:
            t_eval = np.linspace(t_span[0], t_span[1], 100)
        
        solution = solve_ivp(self.geodesic_equation, t_span, initial_state,
                           t_eval=t_eval, method='DOP853', rtol=1e-10)
        
        n = self.dimension
        coords = solution.y[:n].T
        velocities = solution.y[n:].T
        
        return {
            't': solution.t,
            'coords': coords,
            'velocities': velocities,
            'success': solution.success
        }
    
    def geodesic_distance(self, coords1: np.ndarray, coords2: np.ndarray,
                         num_samples: int = 100) -> float:
        """두 점 사이의 측지선 거리 (근사)"""
        # 간단한 구현: 직선 연결을 시작점으로 최적화
        def distance_functional(params):
            # 매개변수로 중간점들 정의
            t_vals = np.linspace(0, 1, num_samples)
            path = np.array([coords1 + t * (coords2 - coords1) for t in t_vals])
            
            total_length = 0
            for i in range(len(path) - 1):
                tangent = path[i + 1] - path[i]
                length = self.metric.norm(path[i], tangent)
                total_length += length
            
            return total_length
        
        # 최적화 (간단한 버전)
        return distance_functional([])

class StandardManifolds:
    """표준적인 리만 다양체들"""
    
    @staticmethod
    def euclidean_space(dimension: int) -> RiemannianMetric:
        """유클리드 공간 R^n (평평한 계량)"""
        coord_names = [f'x{i+1}' for i in range(dimension)]
        
        # 델타 함수 계량 g_ij = δ_ij
        metric_components = []
        for i in range(dimension):
            row = []
            for j in range(dimension):
                if i == j:
                    row.append(lambda *coords: 1.0)
                else:
                    row.append(lambda *coords: 0.0)
            metric_components.append(row)
        
        return RiemannianMetric(metric_components, coord_names, dimension)
    
    @staticmethod
    def sphere_metric(radius: float = 1.0) -> RiemannianMetric:
        """구면 S² (구면좌표)"""
        # 좌표: (θ, φ) where θ ∈ [0, π], φ ∈ [0, 2π]
        coord_names = ['theta', 'phi']
        
        # ds² = R²(dθ² + sin²θ dφ²)
        metric_components = [
            [lambda theta, phi: radius**2, lambda theta, phi: 0.0],
            [lambda theta, phi: 0.0, lambda theta, phi: radius**2 * np.sin(theta)**2]
        ]
        
        return RiemannianMetric(metric_components, coord_names, 2)
    
    @staticmethod
    def hyperbolic_plane(curvature: float = -1.0) -> RiemannianMetric:
        """쌍곡평면 (푸앵카레 상반평면 모델)"""
        # 좌표: (x, y) where y > 0
        coord_names = ['x', 'y']
        
        # ds² = (dx² + dy²) / y²
        metric_components = [
            [lambda x, y: 1.0 / y**2, lambda x, y: 0.0],
            [lambda x, y: 0.0, lambda x, y: 1.0 / y**2]
        ]
        
        return RiemannianMetric(metric_components, coord_names, 2)
    
    @staticmethod
    def schwarzschild_metric(mass: float = 1.0) -> RiemannianMetric:
        """슈바르츠실트 계량 (일반상대론)"""
        # 좌표: (t, r, θ, φ)
        coord_names = ['t', 'r', 'theta', 'phi']
        
        rs = 2 * mass  # 슈바르츠실트 반지름
        
        # ds² = -(1-rs/r)dt² + (1-rs/r)⁻¹dr² + r²(dθ² + sin²θ dφ²)
        metric_components = [
            [lambda t, r, theta, phi: -(1 - rs/r) if r > rs else -1e-10, 
             lambda t, r, theta, phi: 0.0, 
             lambda t, r, theta, phi: 0.0, 
             lambda t, r, theta, phi: 0.0],
            [lambda t, r, theta, phi: 0.0, 
             lambda t, r, theta, phi: 1.0/(1 - rs/r) if r > rs else 1e10, 
             lambda t, r, theta, phi: 0.0, 
             lambda t, r, theta, phi: 0.0],
            [lambda t, r, theta, phi: 0.0, 
             lambda t, r, theta, phi: 0.0, 
             lambda t, r, theta, phi: r**2, 
             lambda t, r, theta, phi: 0.0],
            [lambda t, r, theta, phi: 0.0, 
             lambda t, r, theta, phi: 0.0, 
             lambda t, r, theta, phi: 0.0, 
             lambda t, r, theta, phi: r**2 * np.sin(theta)**2]
        ]
        
        return RiemannianMetric(metric_components, coord_names, 4)

class RiemannianGeometryVisualizer:
    """리만 기하학 시각화 클래스"""
    
    def __init__(self, metric: RiemannianMetric):
        self.metric = metric
        self.curvature = RiemannCurvatureTensor(metric)
    
    def plot_metric_components(self, coord_ranges: List[Tuple[float, float]], 
                             resolution: int = 50):
        """계량 텐서 성분들의 시각화"""
        if self.metric.dimension != 2:
            print("2차원 다양체만 지원됩니다")
            return
        
        x_range, y_range = coord_ranges
        x_vals = np.linspace(x_range[0], x_range[1], resolution)
        y_vals = np.linspace(y_range[0], y_range[1], resolution)
        X, Y = np.meshgrid(x_vals, y_vals)
        
        # 계량 성분들 계산
        G11 = np.zeros_like(X)
        G12 = np.zeros_like(X)
        G22 = np.zeros_like(X)
        
        for i in range(resolution):
            for j in range(resolution):
                coords = np.array([X[i, j], Y[i, j]])
                try:
                    g = self.metric.metric_tensor(coords)
                    G11[i, j] = g[0, 0]
                    G12[i, j] = g[0, 1]
                    G22[i, j] = g[1, 1]
                except:
                    G11[i, j] = np.nan
                    G12[i, j] = np.nan
                    G22[i, j] = np.nan
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # g₁₁ 성분
        im1 = axes[0, 0].contourf(X, Y, G11, levels=20, cmap='viridis')
        axes[0, 0].set_title('Metric Component g₁₁')
        axes[0, 0].set_xlabel(self.metric.coordinate_names[0])
        axes[0, 0].set_ylabel(self.metric.coordinate_names[1])
        plt.colorbar(im1, ax=axes[0, 0])
        
        # g₁₂ 성분
        im2 = axes[0, 1].contourf(X, Y, G12, levels=20, cmap='RdBu')
        axes[0, 1].set_title('Metric Component g₁₂')
        axes[0, 1].set_xlabel(self.metric.coordinate_names[0])
        axes[0, 1].set_ylabel(self.metric.coordinate_names[1])
        plt.colorbar(im2, ax=axes[0, 1])
        
        # g₂₂ 성분
        im3 = axes[1, 0].contourf(X, Y, G22, levels=20, cmap='plasma')
        axes[1, 0].set_title('Metric Component g₂₂')
        axes[1, 0].set_xlabel(self.metric.coordinate_names[0])
        axes[1, 0].set_ylabel(self.metric.coordinate_names[1])
        plt.colorbar(im3, ax=axes[1, 0])
        
        # 행렬식
        det_g = G11 * G22 - G12**2
        im4 = axes[1, 1].contourf(X, Y, det_g, levels=20, cmap='coolwarm')
        axes[1, 1].set_title('Metric Determinant det(g)')
        axes[1, 1].set_xlabel(self.metric.coordinate_names[0])
        axes[1, 1].set_ylabel(self.metric.coordinate_names[1])
        plt.colorbar(im4, ax=axes[1, 1])
        
        plt.tight_layout()
        plt.show()
    
    def plot_curvatures(self, coord_ranges: List[Tuple[float, float]], 
                       resolution: int = 30):
        """곡률들의 시각화"""
        if self.metric.dimension != 2:
            print("2차원 다양체만 지원됩니다")
            return
        
        x_range, y_range = coord_ranges
        x_vals = np.linspace(x_range[0], x_range[1], resolution)
        y_vals = np.linspace(y_range[0], y_range[1], resolution)
        X, Y = np.meshgrid(x_vals, y_vals)
        
        # 곡률들 계산
        gaussian_curvature = np.zeros_like(X)
        scalar_curvature = np.zeros_like(X)
        
        for i in range(resolution):
            for j in range(resolution):
                coords = np.array([X[i, j], Y[i, j]])
                try:
                    # 2차원에서 가우스 곡률 = 스칼라 곡률 / 2
                    scalar_curv = self.curvature.scalar_curvature(coords)
                    gaussian_curvature[i, j] = scalar_curv / 2
                    scalar_curvature[i, j] = scalar_curv
                except:
                    gaussian_curvature[i, j] = np.nan
                    scalar_curvature[i, j] = np.nan
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 가우스 곡률
        im1 = ax1.contourf(X, Y, gaussian_curvature, levels=20, cmap='RdBu')
        ax1.set_title('Gaussian Curvature')
        ax1.set_xlabel(self.metric.coordinate_names[0])
        ax1.set_ylabel(self.metric.coordinate_names[1])
        plt.colorbar(im1, ax=ax1)
        
        # 스칼라 곡률
        im2 = ax2.contourf(X, Y, scalar_curvature, levels=20, cmap='seismic')
        ax2.set_title('Scalar Curvature')
        ax2.set_xlabel(self.metric.coordinate_names[0])
        ax2.set_ylabel(self.metric.coordinate_names[1])
        plt.colorbar(im2, ax=ax2)
        
        plt.tight_layout()
        plt.show()
        
        # 통계 출력
        print(f"가우스 곡률 통계:")
        print(f"  최소값: {np.nanmin(gaussian_curvature):.6f}")
        print(f"  최대값: {np.nanmax(gaussian_curvature):.6f}")
        print(f"  평균값: {np.nanmean(gaussian_curvature):.6f}")
        print(f"  표준편차: {np.nanstd(gaussian_curvature):.6f}")
    
    def plot_geodesic(self, initial_coords: np.ndarray, 
                     initial_velocity: np.ndarray,
                     t_span: Tuple[float, float],
                     coord_ranges: List[Tuple[float, float]] = None):
        """측지선 시각화"""
        if self.metric.dimension != 2:
            print("2차원 다양체만 지원됩니다")
            return
        
        geodesic = Geodesic(self.metric)
        solution = geodesic.compute_geodesic(initial_coords, initial_velocity, t_span)
        
        if not solution['success']:
            print("측지선 계산 실패")
            return
        
        coords = solution['coords']
        
        plt.figure(figsize=(10, 8))
        
        # 배경으로 곡률 표시 (옵션)
        if coord_ranges:
            x_range, y_range = coord_ranges
            x_vals = np.linspace(x_range[0], x_range[1], 30)
            y_vals = np.linspace(y_range[0], y_range[1], 30)
            X, Y = np.meshgrid(x_vals, y_vals)
            
            curvature_field = np.zeros_like(X)
            for i in range(30):
                for j in range(30):
                    try:
                        coord = np.array([X[i, j], Y[i, j]])
                        curvature_field[i, j] = self.curvature.scalar_curvature(coord) / 2
                    except:
                        curvature_field[i, j] = np.nan
            
            plt.contourf(X, Y, curvature_field, levels=15, cmap='coolwarm', alpha=0.6)
            plt.colorbar(label='Gaussian Curvature')
        
        # 측지선 플롯
        plt.plot(coords[:, 0], coords[:, 1], 'b-', linewidth=2, label='Geodesic')
        plt.plot(coords[0, 0], coords[0, 1], 'go', markersize=8, label='Start')
        plt.plot(coords[-1, 0], coords[-1, 1], 'ro', markersize=8, label='End')
        
        # 초기 속도 벡터
        plt.arrow(coords[0, 0], coords[0, 1], 
                 initial_velocity[0] * 0.1, initial_velocity[1] * 0.1,
                 head_width=0.05, head_length=0.05, fc='green', ec='green')
        
        plt.xlabel(self.metric.coordinate_names[0])
        plt.ylabel(self.metric.coordinate_names[1])
        plt.title('Geodesic on Riemannian Manifold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.axis('equal')
        plt.show()
        
        # 측지선 정보 출력
        total_length = 0
        for i in range(len(coords) - 1):
            tangent = solution['velocities'][i]
            length = self.metric.norm(coords[i], tangent) * (solution['t'][1] - solution['t'][0])
            total_length += length
        
        print(f"측지선 정보:")
        print(f"  시작점: {initial_coords}")
        print(f"  초기속도: {initial_velocity}")
        print(f"  끝점: {coords[-1]}")
        print(f"  총 길이: {total_length:.6f}")

def demonstrate_riemannian_geometry():
    """리만 기하학 시연"""
    print("=== Day 53: 리만 기하학과 리만 텐서 시연 ===\n")
    
    # 1. 유클리드 공간에서의 계산
    print("1. 유클리드 공간 R² 분석")
    print("-" * 50)
    
    euclidean = StandardManifolds.euclidean_space(2)
    euclidean_curvature = RiemannCurvatureTensor(euclidean)
    
    test_point = np.array([1.0, 1.0])
    print(f"점 {test_point}에서:")
    
    g = euclidean.metric_tensor(test_point)
    print(f"계량 텐서:\n{g}")
    
    ricci = euclidean_curvature.ricci_tensor(test_point)
    scalar_curv = euclidean_curvature.scalar_curvature(test_point)
    
    print(f"리치 텐서:\n{ricci}")
    print(f"스칼라 곡률: {scalar_curv:.10f}")
    print("(유클리드 공간이므로 모든 곡률이 0이어야 함)")
    
    # 2. 구면에서의 계산
    print("\n\n2. 구면 S² 분석")
    print("-" * 50)
    
    sphere = StandardManifolds.sphere_metric(1.0)
    sphere_curvature = RiemannCurvatureTensor(sphere)
    
    # 구면 위의 점 (θ=π/2, φ=0) - 적도
    sphere_point = np.array([np.pi/2, 0.0])
    print(f"구면좌표 {sphere_point}에서:")
    
    g_sphere = sphere.metric_tensor(sphere_point)
    print(f"계량 텐서:\n{g_sphere}")
    
    ricci_sphere = sphere_curvature.ricci_tensor(sphere_point)
    scalar_curv_sphere = sphere_curvature.scalar_curvature(sphere_point)
    
    print(f"리치 텐서:\n{ricci_sphere}")
    print(f"스칼라 곡률: {scalar_curv_sphere:.6f}")
    print(f"이론값 (반지름 1인 구면): 2")
    
    # 섹션 곡률 계산
    v1 = np.array([1.0, 0.0])  # θ 방향
    v2 = np.array([0.0, 1.0])  # φ 방향
    sectional = sphere_curvature.sectional_curvature(sphere_point, v1, v2)
    print(f"섹션 곡률: {sectional:.6f}")
    print(f"이론값 (반지름 1인 구면): 1")
    
    # 3. 쌍곡평면에서의 계산
    print("\n\n3. 쌍곡평면 H² 분석")
    print("-" * 50)
    
    hyperbolic = StandardManifolds.hyperbolic_plane()
    hyperbolic_curvature = RiemannCurvatureTensor(hyperbolic)
    
    # 쌍곡평면의 점 (x=0, y=1)
    hyp_point = np.array([0.0, 1.0])
    print(f"쌍곡좌표 {hyp_point}에서:")
    
    g_hyp = hyperbolic.metric_tensor(hyp_point)
    print(f"계량 텐서:\n{g_hyp}")
    
    ricci_hyp = hyperbolic_curvature.ricci_tensor(hyp_point)
    scalar_curv_hyp = hyperbolic_curvature.scalar_curvature(hyp_point)
    
    print(f"리치 텐서:\n{ricci_hyp}")
    print(f"스칼라 곡률: {scalar_curv_hyp:.6f}")
    print(f"이론값 (쌍곡평면): -2")
    
    # 4. 크리스토펠 기호 계산
    print("\n\n4. 크리스토펠 기호")
    print("-" * 50)
    
    christoffel_sphere = ChristoffelSymbols(sphere)
    gamma = christoffel_sphere.all_christoffel_symbols(sphere_point)
    
    print(f"구면에서 0이 아닌 크리스토펠 기호들:")
    for k in range(2):
        for i in range(2):
            for j in range(2):
                if abs(gamma[k, i, j]) > 1e-6:
                    print(f"Γ^{k}_{i}{j} = {gamma[k, i, j]:.6f}")
    
    # 5. 측지선 계산
    print("\n\n5. 측지선 계산")
    print("-" * 50)
    
    # 구면에서 측지선 (대원)
    geodesic_sphere = Geodesic(sphere)
    
    initial_coords = np.array([np.pi/2, 0.0])  # 적도의 한 점
    initial_velocity = np.array([0.0, 1.0])    # φ 방향
    
    solution = geodesic_sphere.compute_geodesic(
        initial_coords, initial_velocity, (0, np.pi), 
        np.linspace(0, np.pi, 100)
    )
    
    if solution['success']:
        print("구면 측지선 계산 성공")
        print(f"시작점: {solution['coords'][0]}")
        print(f"끝점: {solution['coords'][-1]}")
        
        # 길이 계산 (근사)
        total_length = 0
        coords = solution['coords']
        for i in range(len(coords) - 1):
            tangent = coords[i + 1] - coords[i]
            length = sphere.norm(coords[i], tangent)
            total_length += length
        
        print(f"측지선 길이: {total_length:.6f}")
        print(f"이론값 (반원): {np.pi:.6f}")
    
    # 6. 시각화
    print("\n\n6. 시각화")
    print("-" * 50)
    print("구면과 쌍곡평면의 계량과 곡률을 시각화합니다...")
    
    # 구면 시각화
    sphere_viz = RiemannianGeometryVisualizer(sphere)
    print("\n구면의 계량 성분들:")
    sphere_viz.plot_metric_components([(0.1, np.pi-0.1), (0, 2*np.pi)], 40)
    
    print("\n구면의 곡률들:")
    sphere_viz.plot_curvatures([(0.1, np.pi-0.1), (0, 2*np.pi)], 30)
    
    # 쌍곡평면 시각화
    hyp_viz = RiemannianGeometryVisualizer(hyperbolic)
    print("\n쌍곡평면의 계량 성분들:")
    hyp_viz.plot_metric_components([(-2, 2), (0.1, 3)], 40)
    
    print("\n쌍곡평면의 곡률들:")
    hyp_viz.plot_curvatures([(-2, 2), (0.1, 3)], 30)
    
    # 측지선 시각화
    print("\n구면에서의 측지선:")
    sphere_viz.plot_geodesic(
        np.array([np.pi/2, 0.0]),
        np.array([0.0, 1.0]),
        (0, np.pi),
        [(0.1, np.pi-0.1), (0, 2*np.pi)]
    )

if __name__ == "__main__":
    demonstrate_riemannian_geometry()