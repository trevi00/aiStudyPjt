"""
Day 51: 곡면 이론과 가우스 곡률 (Surface Theory and Gaussian Curvature)
Week 2: Differential Geometry and Manifolds

곡면의 기하학적 성질을 분석하고 가우스 곡률, 평균 곡률을 계산하는 
포괄적인 도구들을 구현합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import minimize
from scipy.integrate import dblquad, quad
import sympy as sp
from typing import Callable, Tuple, Optional, List
import warnings
warnings.filterwarnings('ignore')

class ParametricSurface:
    """매개변수 곡면 클래스"""
    
    def __init__(self, surface_func: Callable, u_range: Tuple[float, float], 
                 v_range: Tuple[float, float], name: str = "Surface"):
        """
        매개변수 곡면 초기화
        
        Args:
            surface_func: (u, v) -> (x, y, z) 함수
            u_range: u 매개변수 범위
            v_range: v 매개변수 범위
            name: 곡면 이름
        """
        self.surface_func = surface_func
        self.u_range = u_range
        self.v_range = v_range
        self.name = name
        self.eps = 1e-8  # 수치 미분용 작은 값
    
    def __call__(self, u: float, v: float) -> np.ndarray:
        """곡면 위의 점 계산"""
        return np.array(self.surface_func(u, v))
    
    def partial_u(self, u: float, v: float) -> np.ndarray:
        """u에 대한 편미분 벡터 (r_u)"""
        return (self(u + self.eps, v) - self(u - self.eps, v)) / (2 * self.eps)
    
    def partial_v(self, u: float, v: float) -> np.ndarray:
        """v에 대한 편미분 벡터 (r_v)"""
        return (self(u, v + self.eps) - self(u, v - self.eps)) / (2 * self.eps)
    
    def partial_uu(self, u: float, v: float) -> np.ndarray:
        """u에 대한 2차 편미분 벡터 (r_uu)"""
        return (self(u + self.eps, v) - 2*self(u, v) + self(u - self.eps, v)) / (self.eps**2)
    
    def partial_uv(self, u: float, v: float) -> np.ndarray:
        """혼합 편미분 벡터 (r_uv)"""
        return (self.partial_u(u, v + self.eps) - self.partial_u(u, v - self.eps)) / (2 * self.eps)
    
    def partial_vv(self, u: float, v: float) -> np.ndarray:
        """v에 대한 2차 편미분 벡터 (r_vv)"""
        return (self(u, v + self.eps) - 2*self(u, v) + self(u, v - self.eps)) / (self.eps**2)
    
    def normal_vector(self, u: float, v: float) -> np.ndarray:
        """단위 법선벡터 계산"""
        r_u = self.partial_u(u, v)
        r_v = self.partial_v(u, v)
        normal = np.cross(r_u, r_v)
        norm = np.linalg.norm(normal)
        if norm < self.eps:
            raise ValueError(f"특이점에서 법선벡터 계산 불가: ({u}, {v})")
        return normal / norm
    
    def first_fundamental_form(self, u: float, v: float) -> Tuple[float, float, float]:
        """제1기본형식 계수 E, F, G 계산"""
        r_u = self.partial_u(u, v)
        r_v = self.partial_v(u, v)
        
        E = np.dot(r_u, r_u)
        F = np.dot(r_u, r_v)
        G = np.dot(r_v, r_v)
        
        return E, F, G
    
    def second_fundamental_form(self, u: float, v: float) -> Tuple[float, float, float]:
        """제2기본형식 계수 L, M, N 계산"""
        r_uu = self.partial_uu(u, v)
        r_uv = self.partial_uv(u, v)
        r_vv = self.partial_vv(u, v)
        normal = self.normal_vector(u, v)
        
        L = np.dot(r_uu, normal)
        M = np.dot(r_uv, normal)
        N = np.dot(r_vv, normal)
        
        return L, M, N

class CurvatureAnalyzer:
    """곡률 분석 클래스"""
    
    def __init__(self, surface: ParametricSurface):
        self.surface = surface
    
    def gaussian_curvature(self, u: float, v: float) -> float:
        """가우스 곡률 계산 K = (LN - M²)/(EG - F²)"""
        E, F, G = self.surface.first_fundamental_form(u, v)
        L, M, N = self.surface.second_fundamental_form(u, v)
        
        denominator = E * G - F**2
        if abs(denominator) < self.surface.eps:
            raise ValueError(f"특이점에서 가우스 곡률 계산 불가: ({u}, {v})")
        
        return (L * N - M**2) / denominator
    
    def mean_curvature(self, u: float, v: float) -> float:
        """평균 곡률 계산 H = (LG - 2MF + NE)/(2(EG - F²))"""
        E, F, G = self.surface.first_fundamental_form(u, v)
        L, M, N = self.surface.second_fundamental_form(u, v)
        
        denominator = 2 * (E * G - F**2)
        if abs(denominator) < self.surface.eps:
            raise ValueError(f"특이점에서 평균 곡률 계산 불가: ({u}, {v})")
        
        return (L * G - 2 * M * F + N * E) / denominator
    
    def principal_curvatures(self, u: float, v: float) -> Tuple[float, float]:
        """주곡률 계산 (Weingarten 맵의 고유값)"""
        K = self.gaussian_curvature(u, v)
        H = self.mean_curvature(u, v)
        
        # κ₁ + κ₂ = 2H, κ₁ · κ₂ = K
        # κ₁,₂ = H ± √(H² - K)
        discriminant = H**2 - K
        if discriminant < 0:
            raise ValueError(f"복소 주곡률: ({u}, {v})")
        
        sqrt_disc = np.sqrt(discriminant)
        kappa1 = H + sqrt_disc
        kappa2 = H - sqrt_disc
        
        return kappa1, kappa2
    
    def surface_classification(self, u: float, v: float) -> str:
        """곡면점의 분류 (타원형/포물형/쌍곡형)"""
        K = self.gaussian_curvature(u, v)
        
        if K > self.surface.eps:
            return "elliptic"  # 타원형점
        elif K < -self.surface.eps:
            return "hyperbolic"  # 쌍곡형점
        else:
            return "parabolic"  # 포물형점
    
    def curvature_analysis_grid(self, nu: int = 20, nv: int = 20) -> dict:
        """격자점에서 곡률 분석"""
        u_vals = np.linspace(*self.surface.u_range, nu)
        v_vals = np.linspace(*self.surface.v_range, nv)
        
        results = {
            'u_grid': u_vals,
            'v_grid': v_vals,
            'gaussian_curvature': np.zeros((nu, nv)),
            'mean_curvature': np.zeros((nu, nv)),
            'classification': []
        }
        
        for i, u in enumerate(u_vals):
            row_classification = []
            for j, v in enumerate(v_vals):
                try:
                    K = self.gaussian_curvature(u, v)
                    H = self.mean_curvature(u, v)
                    classification = self.surface_classification(u, v)
                    
                    results['gaussian_curvature'][i, j] = K
                    results['mean_curvature'][i, j] = H
                    row_classification.append(classification)
                    
                except ValueError:
                    results['gaussian_curvature'][i, j] = np.nan
                    results['mean_curvature'][i, j] = np.nan
                    row_classification.append("singular")
            
            results['classification'].append(row_classification)
        
        return results

class SpecialSurfaces:
    """특수 곡면들의 모음"""
    
    @staticmethod
    def sphere(radius: float = 1.0) -> ParametricSurface:
        """구면: r(u,v) = R(sin u cos v, sin u sin v, cos u)"""
        def sphere_func(u, v):
            return (
                radius * np.sin(u) * np.cos(v),
                radius * np.sin(u) * np.sin(v),
                radius * np.cos(u)
            )
        return ParametricSurface(sphere_func, (0, np.pi), (0, 2*np.pi), f"Sphere(R={radius})")
    
    @staticmethod
    def cylinder(radius: float = 1.0) -> ParametricSurface:
        """원기둥: r(u,v) = (R cos u, R sin u, v)"""
        def cylinder_func(u, v):
            return (
                radius * np.cos(u),
                radius * np.sin(u),
                v
            )
        return ParametricSurface(cylinder_func, (0, 2*np.pi), (-2, 2), f"Cylinder(R={radius})")
    
    @staticmethod
    def torus(R: float = 2.0, r: float = 1.0) -> ParametricSurface:
        """원환체: r(u,v) = ((R+r cos v)cos u, (R+r cos v)sin u, r sin v)"""
        def torus_func(u, v):
            return (
                (R + r * np.cos(v)) * np.cos(u),
                (R + r * np.cos(v)) * np.sin(u),
                r * np.sin(v)
            )
        return ParametricSurface(torus_func, (0, 2*np.pi), (0, 2*np.pi), f"Torus(R={R}, r={r})")
    
    @staticmethod
    def saddle(a: float = 1.0) -> ParametricSurface:
        """안장면: z = x² - y²"""
        def saddle_func(u, v):
            return (u, v, a * (u**2 - v**2))
        return ParametricSurface(saddle_func, (-2, 2), (-2, 2), f"Saddle(a={a})")
    
    @staticmethod
    def paraboloid(a: float = 1.0) -> ParametricSurface:
        """포물면: z = x² + y²"""
        def paraboloid_func(u, v):
            return (u, v, a * (u**2 + v**2))
        return ParametricSurface(paraboloid_func, (-2, 2), (-2, 2), f"Paraboloid(a={a})")
    
    @staticmethod
    def helicoid(a: float = 1.0) -> ParametricSurface:
        """헬리코이드: r(u,v) = (v cos u, v sin u, au)"""
        def helicoid_func(u, v):
            return (
                v * np.cos(u),
                v * np.sin(u),
                a * u
            )
        return ParametricSurface(helicoid_func, (0, 4*np.pi), (-2, 2), f"Helicoid(a={a})")
    
    @staticmethod
    def catenoid(a: float = 1.0) -> ParametricSurface:
        """카테노이드: r(u,v) = (a cosh(v/a) cos u, a cosh(v/a) sin u, v)"""
        def catenoid_func(u, v):
            return (
                a * np.cosh(v/a) * np.cos(u),
                a * np.cosh(v/a) * np.sin(u),
                v
            )
        return ParametricSurface(catenoid_func, (0, 2*np.pi), (-2, 2), f"Catenoid(a={a})")

class MinimalSurfaceAnalyzer:
    """최소곡면 분석 클래스"""
    
    def __init__(self, surface: ParametricSurface, tolerance: float = 1e-6):
        self.surface = surface
        self.curvature_analyzer = CurvatureAnalyzer(surface)
        self.tolerance = tolerance
    
    def is_minimal_surface(self, u: float, v: float) -> bool:
        """주어진 점에서 최소곡면인지 확인 (H = 0)"""
        try:
            H = self.curvature_analyzer.mean_curvature(u, v)
            return abs(H) < self.tolerance
        except ValueError:
            return False
    
    def minimal_surface_verification(self, nu: int = 10, nv: int = 10) -> dict:
        """격자점에서 최소곡면 조건 확인"""
        u_vals = np.linspace(*self.surface.u_range, nu)
        v_vals = np.linspace(*self.surface.v_range, nv)
        
        results = {
            'total_points': nu * nv,
            'minimal_points': 0,
            'max_mean_curvature': 0,
            'mean_curvature_values': []
        }
        
        for u in u_vals:
            for v in v_vals:
                try:
                    H = self.curvature_analyzer.mean_curvature(u, v)
                    results['mean_curvature_values'].append(abs(H))
                    
                    if abs(H) < self.tolerance:
                        results['minimal_points'] += 1
                    
                    if abs(H) > results['max_mean_curvature']:
                        results['max_mean_curvature'] = abs(H)
                        
                except ValueError:
                    continue
        
        results['minimal_ratio'] = results['minimal_points'] / results['total_points']
        results['average_mean_curvature'] = np.mean(results['mean_curvature_values'])
        
        return results

class SurfaceVisualizer:
    """곡면 시각화 클래스"""
    
    def __init__(self, surface: ParametricSurface):
        self.surface = surface
        self.curvature_analyzer = CurvatureAnalyzer(surface)
    
    def plot_surface(self, nu: int = 30, nv: int = 30, figsize: Tuple[int, int] = (12, 10)):
        """곡면과 곡률 정보 시각화"""
        u_vals = np.linspace(*self.surface.u_range, nu)
        v_vals = np.linspace(*self.surface.v_range, nv)
        U, V = np.meshgrid(u_vals, v_vals)
        
        # 곡면 좌표 계산
        X = np.zeros_like(U)
        Y = np.zeros_like(U)
        Z = np.zeros_like(U)
        K_vals = np.zeros_like(U)
        H_vals = np.zeros_like(U)
        
        for i in range(nu):
            for j in range(nv):
                try:
                    point = self.surface(U[j, i], V[j, i])
                    X[j, i] = point[0]
                    Y[j, i] = point[1]
                    Z[j, i] = point[2]
                    
                    K_vals[j, i] = self.curvature_analyzer.gaussian_curvature(U[j, i], V[j, i])
                    H_vals[j, i] = self.curvature_analyzer.mean_curvature(U[j, i], V[j, i])
                    
                except ValueError:
                    X[j, i] = np.nan
                    Y[j, i] = np.nan
                    Z[j, i] = np.nan
                    K_vals[j, i] = np.nan
                    H_vals[j, i] = np.nan
        
        fig = plt.figure(figsize=figsize)
        
        # 곡면 플롯
        ax1 = fig.add_subplot(2, 2, 1, projection='3d')
        surf1 = ax1.plot_surface(X, Y, Z, alpha=0.8, cmap='viridis')
        ax1.set_title(f'{self.surface.name} - Surface')
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Z')
        
        # 가우스 곡률 컬러맵
        ax2 = fig.add_subplot(2, 2, 2, projection='3d')
        surf2 = ax2.plot_surface(X, Y, Z, facecolors=plt.cm.RdBu(
            (K_vals - np.nanmin(K_vals)) / (np.nanmax(K_vals) - np.nanmin(K_vals))
        ), alpha=0.8)
        ax2.set_title('Gaussian Curvature')
        ax2.set_xlabel('X')
        ax2.set_ylabel('Y')
        ax2.set_zlabel('Z')
        
        # 평균 곡률 컬러맵
        ax3 = fig.add_subplot(2, 2, 3, projection='3d')
        surf3 = ax3.plot_surface(X, Y, Z, facecolors=plt.cm.RdYlBu(
            (H_vals - np.nanmin(H_vals)) / (np.nanmax(H_vals) - np.nanmin(H_vals))
        ), alpha=0.8)
        ax3.set_title('Mean Curvature')
        ax3.set_xlabel('X')
        ax3.set_ylabel('Y')
        ax3.set_zlabel('Z')
        
        # 곡률 히스토그램
        ax4 = fig.add_subplot(2, 2, 4)
        K_flat = K_vals.flatten()
        H_flat = H_vals.flatten()
        K_clean = K_flat[~np.isnan(K_flat)]
        H_clean = H_flat[~np.isnan(H_flat)]
        
        ax4.hist(K_clean, bins=20, alpha=0.7, label='Gaussian Curvature', color='red')
        ax4.hist(H_clean, bins=20, alpha=0.7, label='Mean Curvature', color='blue')
        ax4.set_xlabel('Curvature Value')
        ax4.set_ylabel('Frequency')
        ax4.set_title('Curvature Distribution')
        ax4.legend()
        ax4.grid(True)
        
        plt.tight_layout()
        plt.show()
        
        return {
            'gaussian_curvature_stats': {
                'min': np.nanmin(K_vals),
                'max': np.nanmax(K_vals),
                'mean': np.nanmean(K_vals),
                'std': np.nanstd(K_vals)
            },
            'mean_curvature_stats': {
                'min': np.nanmin(H_vals),
                'max': np.nanmax(H_vals),
                'mean': np.nanmean(H_vals),
                'std': np.nanstd(H_vals)
            }
        }

class GaussBonnetTheorem:
    """가우스-보네 정리 관련 계산"""
    
    def __init__(self, surface: ParametricSurface):
        self.surface = surface
        self.curvature_analyzer = CurvatureAnalyzer(surface)
    
    def integrate_gaussian_curvature(self, nu: int = 50, nv: int = 50) -> float:
        """곡면 전체에서 가우스 곡률 적분"""
        def integrand(v, u):
            try:
                E, F, G = self.surface.first_fundamental_form(u, v)
                K = self.curvature_analyzer.gaussian_curvature(u, v)
                area_element = np.sqrt(E * G - F**2)
                return K * area_element
            except (ValueError, ZeroDivisionError):
                return 0.0
        
        result, _ = dblquad(integrand, 
                          self.surface.u_range[0], self.surface.u_range[1],
                          lambda u: self.surface.v_range[0], 
                          lambda u: self.surface.v_range[1])
        return result
    
    def euler_characteristic_estimate(self) -> float:
        """오일러 특성수 추정 (가우스-보네 정리 이용)"""
        total_curvature = self.integrate_gaussian_curvature()
        return total_curvature / (2 * np.pi)

def demonstrate_surface_theory():
    """곡면 이론 시연"""
    print("=== Day 51: 곡면 이론과 가우스 곡률 시연 ===\n")
    
    # 1. 다양한 특수 곡면들 분석
    surfaces = [
        SpecialSurfaces.sphere(1.0),
        SpecialSurfaces.cylinder(1.0),
        SpecialSurfaces.saddle(0.5),
        SpecialSurfaces.torus(2.0, 1.0)
    ]
    
    print("1. 특수 곡면들의 곡률 분석")
    print("-" * 50)
    
    for surface in surfaces:
        print(f"\n{surface.name}:")
        analyzer = CurvatureAnalyzer(surface)
        
        # 대표점에서 곡률 계산
        u_mid = sum(surface.u_range) / 2
        v_mid = sum(surface.v_range) / 2
        
        try:
            K = analyzer.gaussian_curvature(u_mid, v_mid)
            H = analyzer.mean_curvature(u_mid, v_mid)
            kappa1, kappa2 = analyzer.principal_curvatures(u_mid, v_mid)
            classification = analyzer.surface_classification(u_mid, v_mid)
            
            print(f"  중심점 ({u_mid:.2f}, {v_mid:.2f})에서:")
            print(f"  가우스 곡률: {K:.6f}")
            print(f"  평균 곡률: {H:.6f}")
            print(f"  주곡률: κ₁={kappa1:.6f}, κ₂={kappa2:.6f}")
            print(f"  분류: {classification}")
            
        except ValueError as e:
            print(f"  곡률 계산 오류: {e}")
    
    # 2. 구면의 상세 분석
    print("\n\n2. 구면의 상세 분석")
    print("-" * 50)
    
    sphere = SpecialSurfaces.sphere(2.0)
    sphere_analyzer = CurvatureAnalyzer(sphere)
    
    # 이론값과 비교
    theoretical_K = 1.0 / (2.0**2)  # 1/R²
    theoretical_H = 1.0 / 2.0       # 1/R
    
    print(f"반지름 2인 구면:")
    print(f"이론적 가우스 곡률: {theoretical_K:.6f}")
    print(f"이론적 평균 곡률: {theoretical_H:.6f}")
    
    # 여러 점에서 계산
    test_points = [(np.pi/4, np.pi/4), (np.pi/2, np.pi/2), (3*np.pi/4, 3*np.pi/4)]
    
    for u, v in test_points:
        K = sphere_analyzer.gaussian_curvature(u, v)
        H = sphere_analyzer.mean_curvature(u, v)
        print(f"점 ({u:.3f}, {v:.3f}): K={K:.6f}, H={H:.6f}")
    
    # 3. 최소곡면 분석
    print("\n\n3. 최소곡면 분석")
    print("-" * 50)
    
    # 헬리코이드와 카테노이드 (둘 다 최소곡면)
    helicoid = SpecialSurfaces.helicoid(0.5)
    catenoid = SpecialSurfaces.catenoid(1.0)
    
    for surface in [helicoid, catenoid]:
        minimal_analyzer = MinimalSurfaceAnalyzer(surface)
        verification = minimal_analyzer.minimal_surface_verification(10, 10)
        
        print(f"\n{surface.name}:")
        print(f"  최소곡면 점들의 비율: {verification['minimal_ratio']:.3f}")
        print(f"  평균 평균곡률: {verification['average_mean_curvature']:.6f}")
        print(f"  최대 평균곡률: {verification['max_mean_curvature']:.6f}")
    
    # 4. 가우스-보네 정리 검증
    print("\n\n4. 가우스-보네 정리 검증")
    print("-" * 50)
    
    # 구면에서 검증 (닫힌 곡면의 오일러 특성수는 2)
    sphere_gb = GaussBonnetTheorem(sphere)
    euler_char = sphere_gb.euler_characteristic_estimate()
    
    print(f"구면의 오일러 특성수:")
    print(f"  계산값: {euler_char:.6f}")
    print(f"  이론값: 2")
    print(f"  오차: {abs(euler_char - 2):.6f}")
    
    # 5. 곡면 시각화 (첫 번째 곡면만)
    print("\n\n5. 곡면 시각화")
    print("-" * 50)
    print("구면의 곡률 분포를 시각화합니다...")
    
    visualizer = SurfaceVisualizer(sphere)
    stats = visualizer.plot_surface(20, 20)
    
    print("곡률 통계:")
    print(f"가우스 곡률 - 평균: {stats['gaussian_curvature_stats']['mean']:.6f}, "
          f"표준편차: {stats['gaussian_curvature_stats']['std']:.6f}")
    print(f"평균 곡률 - 평균: {stats['mean_curvature_stats']['mean']:.6f}, "
          f"표준편차: {stats['mean_curvature_stats']['std']:.6f}")

if __name__ == "__main__":
    demonstrate_surface_theory()