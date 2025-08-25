"""
Day 50: 미분기하학 기초와 곡선 이론 (Differential Geometry Foundations and Curve Theory)
Week 2: Differential Geometry and Manifolds Implementation

이 모듈은 매개변수 곡선의 기하학적 성질을 분석하는 도구들을 구현합니다.
곡률, 비틀림, Frenet-Serret 공식, 특수 곡선들, 그리고 베지어 곡선과 스플라인까지
포괄적으로 다룹니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import scipy.integrate as integrate
import scipy.optimize as optimize
from typing import Tuple, List, Optional, Callable, Dict, Union
import warnings
from abc import ABC, abstractmethod

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

class ParametricCurve:
    """매개변수 곡선을 위한 기본 클래스"""
    
    def __init__(self, curve_func: Callable, t_range: Tuple[float, float], 
                 derivative_func: Optional[Callable] = None,
                 second_derivative_func: Optional[Callable] = None,
                 third_derivative_func: Optional[Callable] = None):
        """
        Args:
            curve_func: 곡선 함수 γ(t) -> np.ndarray
            t_range: 매개변수 범위 (t_min, t_max)
            derivative_func: 1차 도함수 (None이면 수치 미분)
            second_derivative_func: 2차 도함수
            third_derivative_func: 3차 도함수
        """
        self.curve_func = curve_func
        self.t_range = t_range
        self.derivative_func = derivative_func
        self.second_derivative_func = second_derivative_func
        self.third_derivative_func = third_derivative_func
        
        # 수치 미분 설정
        self.h = 1e-8  # 미분 간격
        
        # 곡선 차원 확인
        sample_point = self.curve_func(t_range[0])
        self.dimension = len(sample_point) if hasattr(sample_point, '__len__') else 1
    
    def __call__(self, t: Union[float, np.ndarray]) -> np.ndarray:
        """곡선 위의 점들 계산"""
        return self.curve_func(t)
    
    def derivative(self, t: Union[float, np.ndarray], order: int = 1) -> np.ndarray:
        """도함수 계산"""
        if order == 1 and self.derivative_func:
            return self.derivative_func(t)
        elif order == 2 and self.second_derivative_func:
            return self.second_derivative_func(t)
        elif order == 3 and self.third_derivative_func:
            return self.third_derivative_func(t)
        else:
            # 수치 미분
            return self._numerical_derivative(t, order)
    
    def _numerical_derivative(self, t: Union[float, np.ndarray], order: int) -> np.ndarray:
        """중앙차분을 이용한 수치 미분"""
        if order == 1:
            return (self.curve_func(t + self.h) - self.curve_func(t - self.h)) / (2 * self.h)
        elif order == 2:
            return (self.curve_func(t + self.h) - 2 * self.curve_func(t) + self.curve_func(t - self.h)) / (self.h**2)
        elif order == 3:
            return (self.curve_func(t + 2*self.h) - 2*self.curve_func(t + self.h) + 
                   2*self.curve_func(t - self.h) - self.curve_func(t - 2*self.h)) / (2 * self.h**3)
        else:
            raise ValueError(f"수치 미분은 3차까지만 지원됩니다. 요청된 차수: {order}")
    
    def arc_length(self, t1: Optional[float] = None, t2: Optional[float] = None) -> float:
        """호장 길이 계산"""
        if t1 is None:
            t1 = self.t_range[0]
        if t2 is None:
            t2 = self.t_range[1]
        
        def integrand(t):
            derivative = self.derivative(t, 1)
            return np.linalg.norm(derivative)
        
        length, _ = integrate.quad(integrand, t1, t2)
        return length
    
    def speed(self, t: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """속력 ||γ'(t)|| 계산"""
        derivative = self.derivative(t, 1)
        if isinstance(t, np.ndarray):
            return np.array([np.linalg.norm(derivative[i]) for i in range(len(t))])
        else:
            return np.linalg.norm(derivative)
    
    def unit_tangent(self, t: Union[float, np.ndarray]) -> np.ndarray:
        """단위 접선벡터 T(t) 계산"""
        derivative = self.derivative(t, 1)
        speed = self.speed(t)
        
        if isinstance(t, np.ndarray):
            result = np.zeros_like(derivative)
            for i in range(len(t)):
                if speed[i] > 1e-12:
                    result[i] = derivative[i] / speed[i]
                else:
                    result[i] = np.zeros(self.dimension)
            return result
        else:
            if speed > 1e-12:
                return derivative / speed
            else:
                return np.zeros(self.dimension)


class CurvatureAnalyzer:
    """곡률 분석 도구"""
    
    def __init__(self, curve: ParametricCurve):
        self.curve = curve
    
    def curvature(self, t: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """곡률 κ(t) 계산"""
        gamma_prime = self.curve.derivative(t, 1)
        gamma_double_prime = self.curve.derivative(t, 2)
        
        if self.curve.dimension == 2:
            # 2차원: κ = |x'y'' - y'x''| / (x'^2 + y'^2)^(3/2)
            return self._curvature_2d(gamma_prime, gamma_double_prime)
        elif self.curve.dimension == 3:
            # 3차원: κ = ||γ' × γ''|| / ||γ'||^3
            return self._curvature_3d(gamma_prime, gamma_double_prime)
        else:
            # 일반차원: κ = ||γ'' - (γ''·T)T|| / ||γ'||^2
            return self._curvature_nd(gamma_prime, gamma_double_prime)
    
    def _curvature_2d(self, gamma_prime: np.ndarray, gamma_double_prime: np.ndarray) -> Union[float, np.ndarray]:
        """2차원 곡률 계산"""
        if isinstance(gamma_prime, np.ndarray) and gamma_prime.ndim == 2:
            # 배열 입력
            cross_products = gamma_prime[:, 0] * gamma_double_prime[:, 1] - gamma_prime[:, 1] * gamma_double_prime[:, 0]
            speeds_cubed = (gamma_prime[:, 0]**2 + gamma_prime[:, 1]**2)**(3/2)
            return np.abs(cross_products) / (speeds_cubed + 1e-12)
        else:
            # 스칼라 입력
            cross_product = gamma_prime[0] * gamma_double_prime[1] - gamma_prime[1] * gamma_double_prime[0]
            speed_cubed = (gamma_prime[0]**2 + gamma_prime[1]**2)**(3/2)
            return abs(cross_product) / (speed_cubed + 1e-12)
    
    def _curvature_3d(self, gamma_prime: np.ndarray, gamma_double_prime: np.ndarray) -> Union[float, np.ndarray]:
        """3차원 곡률 계산"""
        if isinstance(gamma_prime, np.ndarray) and gamma_prime.ndim == 2:
            # 배열 입력
            cross_products = np.cross(gamma_prime, gamma_double_prime)
            cross_norms = np.linalg.norm(cross_products, axis=1)
            speed_cubed = np.linalg.norm(gamma_prime, axis=1)**3
            return cross_norms / (speed_cubed + 1e-12)
        else:
            # 스칼라 입력
            cross_product = np.cross(gamma_prime, gamma_double_prime)
            cross_norm = np.linalg.norm(cross_product)
            speed_cubed = np.linalg.norm(gamma_prime)**3
            return cross_norm / (speed_cubed + 1e-12)
    
    def _curvature_nd(self, gamma_prime: np.ndarray, gamma_double_prime: np.ndarray) -> Union[float, np.ndarray]:
        """n차원 곡률 계산"""
        if isinstance(gamma_prime, np.ndarray) and gamma_prime.ndim == 2:
            # 배열 입력
            result = np.zeros(len(gamma_prime))
            for i in range(len(gamma_prime)):
                T = gamma_prime[i] / (np.linalg.norm(gamma_prime[i]) + 1e-12)
                projection = np.dot(gamma_double_prime[i], T) * T
                orthogonal = gamma_double_prime[i] - projection
                result[i] = np.linalg.norm(orthogonal) / (np.linalg.norm(gamma_prime[i])**2 + 1e-12)
            return result
        else:
            # 스칼라 입력
            T = gamma_prime / (np.linalg.norm(gamma_prime) + 1e-12)
            projection = np.dot(gamma_double_prime, T) * T
            orthogonal = gamma_double_prime - projection
            return np.linalg.norm(orthogonal) / (np.linalg.norm(gamma_prime)**2 + 1e-12)
    
    def torsion(self, t: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """비틀림 τ(t) 계산 (3차원 곡선만)"""
        if self.curve.dimension != 3:
            raise ValueError("비틀림은 3차원 곡선에서만 정의됩니다")
        
        gamma_prime = self.curve.derivative(t, 1)
        gamma_double_prime = self.curve.derivative(t, 2)
        gamma_triple_prime = self.curve.derivative(t, 3)
        
        if isinstance(t, np.ndarray):
            result = np.zeros(len(t))
            for i in range(len(t)):
                cross_product = np.cross(gamma_prime[i], gamma_double_prime[i])
                cross_norm_squared = np.linalg.norm(cross_product)**2
                if cross_norm_squared > 1e-12:
                    scalar_triple = np.dot(cross_product, gamma_triple_prime[i])
                    result[i] = scalar_triple / cross_norm_squared
                else:
                    result[i] = 0.0
            return result
        else:
            cross_product = np.cross(gamma_prime, gamma_double_prime)
            cross_norm_squared = np.linalg.norm(cross_product)**2
            if cross_norm_squared > 1e-12:
                scalar_triple = np.dot(cross_product, gamma_triple_prime)
                return scalar_triple / cross_norm_squared
            else:
                return 0.0
    
    def frenet_frame(self, t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Frenet 틀 계산 (3차원)"""
        if self.curve.dimension != 3:
            raise ValueError("Frenet 틀은 3차원 곡선에서만 정의됩니다")
        
        # 단위 접선벡터 T
        T = self.curve.unit_tangent(t)
        
        # 단위 주법선벡터 N
        T_prime = self.curve.derivative(t, 1)  # dT/dt
        speed = self.curve.speed(t)
        if speed > 1e-12:
            T_prime_s = T_prime / speed  # dT/ds
            T_prime_norm = np.linalg.norm(T_prime_s)
            if T_prime_norm > 1e-12:
                N = T_prime_s / T_prime_norm
            else:
                # 특이점에서는 임의의 수직벡터 선택
                N = self._arbitrary_perpendicular(T)
        else:
            N = self._arbitrary_perpendicular(T)
        
        # 단위 종법선벡터 B
        B = np.cross(T, N)
        
        return T, N, B
    
    def _arbitrary_perpendicular(self, v: np.ndarray) -> np.ndarray:
        """벡터 v에 수직인 단위벡터 생성"""
        v = v / (np.linalg.norm(v) + 1e-12)
        
        # v와 가장 다른 좌표축 찾기
        abs_v = np.abs(v)
        min_idx = np.argmin(abs_v)
        
        # 표준 기저벡터와의 교차곱
        e = np.zeros(3)
        e[min_idx] = 1.0
        
        perp = np.cross(v, e)
        return perp / (np.linalg.norm(perp) + 1e-12)


class SpecialCurves:
    """특수한 곡선들의 컬렉션"""
    
    @staticmethod
    def circle(radius: float = 1.0, center: Tuple[float, float] = (0, 0)) -> ParametricCurve:
        """원"""
        def curve_func(t):
            if isinstance(t, np.ndarray):
                return np.column_stack([
                    center[0] + radius * np.cos(t),
                    center[1] + radius * np.sin(t)
                ])
            else:
                return np.array([center[0] + radius * np.cos(t), center[1] + radius * np.sin(t)])
        
        def derivative_func(t):
            if isinstance(t, np.ndarray):
                return np.column_stack([
                    -radius * np.sin(t),
                    radius * np.cos(t)
                ])
            else:
                return np.array([-radius * np.sin(t), radius * np.cos(t)])
        
        def second_derivative_func(t):
            if isinstance(t, np.ndarray):
                return np.column_stack([
                    -radius * np.cos(t),
                    -radius * np.sin(t)
                ])
            else:
                return np.array([-radius * np.cos(t), -radius * np.sin(t)])
        
        return ParametricCurve(curve_func, (0, 2*np.pi), derivative_func, second_derivative_func)
    
    @staticmethod
    def helix(radius: float = 1.0, pitch: float = 1.0) -> ParametricCurve:
        """원형 나선"""
        def curve_func(t):
            if isinstance(t, np.ndarray):
                return np.column_stack([
                    radius * np.cos(t),
                    radius * np.sin(t),
                    pitch * t / (2 * np.pi)
                ])
            else:
                return np.array([radius * np.cos(t), radius * np.sin(t), pitch * t / (2 * np.pi)])
        
        def derivative_func(t):
            if isinstance(t, np.ndarray):
                return np.column_stack([
                    -radius * np.sin(t),
                    radius * np.cos(t),
                    np.full_like(t, pitch / (2 * np.pi))
                ])
            else:
                return np.array([-radius * np.sin(t), radius * np.cos(t), pitch / (2 * np.pi)])
        
        def second_derivative_func(t):
            if isinstance(t, np.ndarray):
                return np.column_stack([
                    -radius * np.cos(t),
                    -radius * np.sin(t),
                    np.zeros_like(t)
                ])
            else:
                return np.array([-radius * np.cos(t), -radius * np.sin(t), 0])
        
        return ParametricCurve(curve_func, (0, 4*np.pi), derivative_func, second_derivative_func)
    
    @staticmethod
    def cycloid(radius: float = 1.0) -> ParametricCurve:
        """사이클로이드"""
        def curve_func(t):
            if isinstance(t, np.ndarray):
                return np.column_stack([
                    radius * (t - np.sin(t)),
                    radius * (1 - np.cos(t))
                ])
            else:
                return np.array([radius * (t - np.sin(t)), radius * (1 - np.cos(t))])
        
        def derivative_func(t):
            if isinstance(t, np.ndarray):
                return np.column_stack([
                    radius * (1 - np.cos(t)),
                    radius * np.sin(t)
                ])
            else:
                return np.array([radius * (1 - np.cos(t)), radius * np.sin(t)])
        
        def second_derivative_func(t):
            if isinstance(t, np.ndarray):
                return np.column_stack([
                    radius * np.sin(t),
                    radius * np.cos(t)
                ])
            else:
                return np.array([radius * np.sin(t), radius * np.cos(t)])
        
        return ParametricCurve(curve_func, (0, 4*np.pi), derivative_func, second_derivative_func)
    
    @staticmethod
    def astroid(radius: float = 1.0) -> ParametricCurve:
        """아스트로이드 (4-뾰족별)"""
        def curve_func(t):
            if isinstance(t, np.ndarray):
                return np.column_stack([
                    radius * np.cos(t)**3,
                    radius * np.sin(t)**3
                ])
            else:
                return np.array([radius * np.cos(t)**3, radius * np.sin(t)**3])
        
        def derivative_func(t):
            if isinstance(t, np.ndarray):
                return np.column_stack([
                    -3 * radius * np.cos(t)**2 * np.sin(t),
                    3 * radius * np.sin(t)**2 * np.cos(t)
                ])
            else:
                return np.array([-3 * radius * np.cos(t)**2 * np.sin(t), 
                               3 * radius * np.sin(t)**2 * np.cos(t)])
        
        return ParametricCurve(curve_func, (0, 2*np.pi), derivative_func)
    
    @staticmethod
    def lemniscate(scale: float = 1.0) -> ParametricCurve:
        """베르누이의 렘니스케이트 (∞자 곡선)"""
        def curve_func(t):
            denom = 1 + np.sin(t)**2
            if isinstance(t, np.ndarray):
                return np.column_stack([
                    scale * np.cos(t) / denom,
                    scale * np.sin(t) * np.cos(t) / denom
                ])
            else:
                return np.array([scale * np.cos(t) / denom, scale * np.sin(t) * np.cos(t) / denom])
        
        return ParametricCurve(curve_func, (0, 2*np.pi))


class BezierCurve:
    """베지어 곡선"""
    
    def __init__(self, control_points: np.ndarray):
        """
        Args:
            control_points: 제어점들 (n+1 × d 배열)
        """
        self.control_points = np.array(control_points)
        self.n = len(control_points) - 1  # 차수
        self.dimension = control_points.shape[1]
    
    def __call__(self, t: Union[float, np.ndarray]) -> np.ndarray:
        """베지어 곡선 위의 점 계산"""
        if isinstance(t, np.ndarray):
            result = np.zeros((len(t), self.dimension))
            for i, t_val in enumerate(t):
                result[i] = self._evaluate_single(t_val)
            return result
        else:
            return self._evaluate_single(t)
    
    def _evaluate_single(self, t: float) -> np.ndarray:
        """단일 매개변수에서 곡선 계산"""
        point = np.zeros(self.dimension)
        for i in range(self.n + 1):
            bernstein = self._bernstein_polynomial(i, self.n, t)
            point += bernstein * self.control_points[i]
        return point
    
    def _bernstein_polynomial(self, i: int, n: int, t: float) -> float:
        """베른슈타인 다항식"""
        from math import comb
        return comb(n, i) * (t**i) * ((1-t)**(n-i))
    
    def derivative(self, t: Union[float, np.ndarray], order: int = 1) -> np.ndarray:
        """베지어 곡선의 도함수"""
        if order > self.n:
            if isinstance(t, np.ndarray):
                return np.zeros((len(t), self.dimension))
            else:
                return np.zeros(self.dimension)
        
        # 도함수 제어점 계산
        derivative_points = self.control_points.copy()
        for k in range(order):
            if len(derivative_points) <= 1:
                break
            new_points = []
            degree = len(derivative_points) - 1
            for i in range(degree):
                new_points.append(degree * (derivative_points[i+1] - derivative_points[i]))
            derivative_points = np.array(new_points)
        
        if len(derivative_points) == 0:
            if isinstance(t, np.ndarray):
                return np.zeros((len(t), self.dimension))
            else:
                return np.zeros(self.dimension)
        
        # 베지어 곡선으로 계산
        temp_bezier = BezierCurve(derivative_points)
        return temp_bezier(t)
    
    def elevate_degree(self) -> 'BezierCurve':
        """차수 상승"""
        new_points = []
        
        # 첫 번째 점
        new_points.append(self.control_points[0])
        
        # 중간 점들
        for i in range(1, self.n + 1):
            weight1 = i / (self.n + 1)
            weight2 = 1 - weight1
            new_point = weight1 * self.control_points[i-1] + weight2 * self.control_points[i]
            new_points.append(new_point)
        
        # 마지막 점
        new_points.append(self.control_points[-1])
        
        return BezierCurve(np.array(new_points))
    
    def split(self, t: float) -> Tuple['BezierCurve', 'BezierCurve']:
        """de Casteljau 알고리즘을 이용한 곡선 분할"""
        left_points = []
        right_points = []
        
        # de Casteljau 알고리즘
        points = self.control_points.copy()
        left_points.append(points[0])
        
        for level in range(self.n):
            new_points = []
            for i in range(len(points) - 1):
                new_point = (1 - t) * points[i] + t * points[i + 1]
                new_points.append(new_point)
            
            points = np.array(new_points)
            left_points.append(points[0])
            
            if level == 0:
                right_points = [points[-1]] + right_points
            else:
                right_points = [points[-1]] + right_points
        
        # 마지막 점 추가
        right_points = [points[0]] + right_points
        
        return BezierCurve(np.array(left_points)), BezierCurve(np.array(right_points[::-1]))


def demonstrate_basic_curves():
    """기본 곡선들의 기하학적 성질 시연"""
    print("=== 기본 곡선들의 기하학적 성질 ===\n")
    
    # 1. 원의 곡률 (이론값: 1/radius)
    circle = SpecialCurves.circle(radius=2.0)
    analyzer_circle = CurvatureAnalyzer(circle)
    
    t_test = np.pi/4
    curvature_circle = analyzer_circle.curvature(t_test)
    theoretical_curvature = 1/2.0
    
    print(f"원 (반지름=2):")
    print(f"  계산된 곡률: {curvature_circle:.6f}")
    print(f"  이론적 곡률: {theoretical_curvature:.6f}")
    print(f"  오차: {abs(curvature_circle - theoretical_curvature):.2e}")
    
    # 2. 나선의 곡률과 비틀림
    helix = SpecialCurves.helix(radius=1.0, pitch=2.0)
    analyzer_helix = CurvatureAnalyzer(helix)
    
    curvature_helix = analyzer_helix.curvature(t_test)
    torsion_helix = analyzer_helix.torsion(t_test)
    
    # 이론값 계산
    a, b = 1.0, 2.0/(2*np.pi)  # radius, pitch/(2π)
    theoretical_curvature_helix = a / (a**2 + b**2)
    theoretical_torsion_helix = b / (a**2 + b**2)
    
    print(f"\n나선 (반지름=1, 피치=2):")
    print(f"  계산된 곡률: {curvature_helix:.6f}")
    print(f"  이론적 곡률: {theoretical_curvature_helix:.6f}")
    print(f"  계산된 비틀림: {torsion_helix:.6f}")
    print(f"  이론적 비틀림: {theoretical_torsion_helix:.6f}")
    
    # 3. 사이클로이드의 특성
    cycloid = SpecialCurves.cycloid(radius=1.0)
    analyzer_cycloid = CurvatureAnalyzer(cycloid)
    
    # 사이클로이드는 t=π에서 곡률이 0이 되어야 함
    t_values = np.array([np.pi/2, np.pi, 3*np.pi/2])
    curvatures_cycloid = analyzer_cycloid.curvature(t_values)
    
    print(f"\n사이클로이드 (반지름=1):")
    for i, (t, kappa) in enumerate(zip(t_values, curvatures_cycloid)):
        print(f"  t={t:.2f}: 곡률={kappa:.6f}")


def demonstrate_frenet_frame():
    """Frenet 틀과 Frenet-Serret 공식 시연"""
    print("\n\n=== Frenet 틀과 Frenet-Serret 공식 ===\n")
    
    # 나선에서 Frenet 틀 계산
    helix = SpecialCurves.helix(radius=2.0, pitch=3.0)
    analyzer = CurvatureAnalyzer(helix)
    
    t_vals = np.linspace(0, 2*np.pi, 5)
    
    print("나선에서의 Frenet 틀:")
    print(f"{'t':<8} {'κ':<12} {'τ':<12} {'||T||':<8} {'||N||':<8} {'||B||':<8}")
    print("-" * 60)
    
    for t in t_vals:
        T, N, B = analyzer.frenet_frame(t)
        kappa = analyzer.curvature(t)
        tau = analyzer.torsion(t)
        
        # 정규직교성 확인
        T_norm = np.linalg.norm(T)
        N_norm = np.linalg.norm(N)
        B_norm = np.linalg.norm(B)
        
        print(f"{t:<8.2f} {kappa:<12.6f} {tau:<12.6f} {T_norm:<8.6f} {N_norm:<8.6f} {B_norm:<8.6f}")
    
    # 직교성 확인
    t_test = np.pi
    T, N, B = analyzer.frenet_frame(t_test)
    
    dot_TN = np.dot(T, N)
    dot_TB = np.dot(T, B)
    dot_NB = np.dot(N, B)
    
    print(f"\n직교성 확인 (t={t_test:.2f}):")
    print(f"  T·N = {dot_TN:.2e}")
    print(f"  T·B = {dot_TB:.2e}")
    print(f"  N·B = {dot_NB:.2e}")
    
    # Frenet-Serret 공식 수치적 검증
    h = 1e-6
    T1, N1, B1 = analyzer.frenet_frame(t_test - h)
    T2, N2, B2 = analyzer.frenet_frame(t_test + h)
    
    # 수치 미분
    T_prime_numerical = (T2 - T1) / (2 * h)
    N_prime_numerical = (N2 - N1) / (2 * h)
    B_prime_numerical = (B2 - B1) / (2 * h)
    
    # 이론적 값
    kappa = analyzer.curvature(t_test)
    tau = analyzer.torsion(t_test)
    speed = helix.speed(t_test)
    
    T_prime_theoretical = kappa * speed * N
    N_prime_theoretical = (-kappa * speed * T + tau * speed * B)
    B_prime_theoretical = -tau * speed * N
    
    print(f"\nFrenet-Serret 공식 검증:")
    print(f"  T' 오차: {np.linalg.norm(T_prime_numerical - T_prime_theoretical):.2e}")
    print(f"  N' 오차: {np.linalg.norm(N_prime_numerical - N_prime_theoretical):.2e}")
    print(f"  B' 오차: {np.linalg.norm(B_prime_numerical - B_prime_theoretical):.2e}")


def demonstrate_bezier_curves():
    """베지어 곡선 시연"""
    print("\n\n=== 베지어 곡선 ===\n")
    
    # 3차 베지어 곡선
    control_points = np.array([
        [0, 0],
        [1, 2],
        [3, 2],
        [4, 0]
    ])
    
    bezier = BezierCurve(control_points)
    
    print(f"3차 베지어 곡선 (제어점 {len(control_points)}개):")
    print(f"  제어점들:\n{control_points}")
    
    # 특정 점에서의 값들
    t_values = [0, 0.25, 0.5, 0.75, 1.0]
    
    print(f"\n곡선 위의 점들:")
    print(f"{'t':<6} {'x':<10} {'y':<10} {'||γ\\'||':<12}")
    print("-" * 40)
    
    for t in t_values:
        point = bezier(t)
        derivative = bezier.derivative(t, 1)
        speed = np.linalg.norm(derivative)
        
        print(f"{t:<6.2f} {point[0]:<10.4f} {point[1]:<10.4f} {speed:<12.6f}")
    
    # 곡률 분석
    def bezier_curve_func(t):
        return bezier(t)
    
    curve = ParametricCurve(bezier_curve_func, (0, 1))
    analyzer = CurvatureAnalyzer(curve)
    
    t_fine = np.linspace(0.1, 0.9, 5)  # 끝점 제외 (특이점 가능성)
    curvatures = analyzer.curvature(t_fine)
    
    print(f"\n곡률 분석:")
    for t, kappa in zip(t_fine, curvatures):
        print(f"  t={t:.2f}: κ={kappa:.6f}")
    
    # 차수 상승
    elevated_bezier = bezier.elevate_degree()
    print(f"\n차수 상승:")
    print(f"  원래 차수: {bezier.n}")
    print(f"  상승된 차수: {elevated_bezier.n}")
    print(f"  새로운 제어점 개수: {len(elevated_bezier.control_points)}")
    
    # 분할
    split_t = 0.6
    left_bezier, right_bezier = bezier.split(split_t)
    
    # 연속성 확인
    original_point = bezier(split_t)
    left_end = left_bezier(1.0)
    right_start = right_bezier(0.0)
    
    print(f"\n곡선 분할 (t={split_t}):")
    print(f"  원래 곡선의 점: {original_point}")
    print(f"  왼쪽 곡선 끝점: {left_end}")
    print(f"  오른쪽 곡선 시작점: {right_start}")
    print(f"  연속성 오차: {np.linalg.norm(left_end - right_start):.2e}")


def visualize_curves():
    """곡선들의 시각화"""
    print("\n\n=== 곡선 시각화 ===\n")
    
    # 2D 곡선들
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 1. 원
    circle = SpecialCurves.circle(radius=1.5)
    t = np.linspace(0, 2*np.pi, 100)
    points_circle = circle(t)
    
    axes[0, 0].plot(points_circle[:, 0], points_circle[:, 1], 'b-', linewidth=2)
    axes[0, 0].set_title('원 (Circle)')
    axes[0, 0].set_aspect('equal')
    axes[0, 0].grid(True)
    
    # 2. 사이클로이드
    cycloid = SpecialCurves.cycloid(radius=1.0)
    t = np.linspace(0, 4*np.pi, 200)
    points_cycloid = cycloid(t)
    
    axes[0, 1].plot(points_cycloid[:, 0], points_cycloid[:, 1], 'r-', linewidth=2)
    axes[0, 1].set_title('사이클로이드 (Cycloid)')
    axes[0, 1].grid(True)
    
    # 3. 아스트로이드
    astroid = SpecialCurves.astroid(radius=1.0)
    t = np.linspace(0, 2*np.pi, 200)
    points_astroid = astroid(t)
    
    axes[0, 2].plot(points_astroid[:, 0], points_astroid[:, 1], 'g-', linewidth=2)
    axes[0, 2].set_title('아스트로이드 (Astroid)')
    axes[0, 2].set_aspect('equal')
    axes[0, 2].grid(True)
    
    # 4. 렘니스케이트
    lemniscate = SpecialCurves.lemniscate(scale=1.0)
    t = np.linspace(0, 2*np.pi, 200)
    points_lemniscate = lemniscate(t)
    
    axes[1, 0].plot(points_lemniscate[:, 0], points_lemniscate[:, 1], 'm-', linewidth=2)
    axes[1, 0].set_title('렘니스케이트 (Lemniscate)')
    axes[1, 0].set_aspect('equal')
    axes[1, 0].grid(True)
    
    # 5. 베지어 곡선
    control_points = np.array([[0, 0], [1, 3], [3, 3], [4, 0], [5, -1]])
    bezier = BezierCurve(control_points)
    t = np.linspace(0, 1, 100)
    points_bezier = bezier(t)
    
    axes[1, 1].plot(points_bezier[:, 0], points_bezier[:, 1], 'c-', linewidth=2, label='베지어 곡선')
    axes[1, 1].plot(control_points[:, 0], control_points[:, 1], 'ro--', alpha=0.7, label='제어점')
    axes[1, 1].set_title('베지어 곡선 (Bézier Curve)')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    # 6. 곡률 분포 (원의 경우)
    circle_analyzer = CurvatureAnalyzer(circle)
    t_vals = np.linspace(0, 2*np.pi, 100)
    curvatures = circle_analyzer.curvature(t_vals)
    
    axes[1, 2].plot(t_vals, curvatures, 'b-', linewidth=2)
    axes[1, 2].axhline(y=1/1.5, color='r', linestyle='--', label='이론값')
    axes[1, 2].set_title('원의 곡률 분포')
    axes[1, 2].set_xlabel('매개변수 t')
    axes[1, 2].set_ylabel('곡률 κ')
    axes[1, 2].legend()
    axes[1, 2].grid(True)
    
    plt.tight_layout()
    plt.show()
    
    # 3D 나선
    fig = plt.figure(figsize=(12, 5))
    
    # 나선 그리기
    ax1 = fig.add_subplot(121, projection='3d')
    helix = SpecialCurves.helix(radius=1.0, pitch=2.0)
    t = np.linspace(0, 4*np.pi, 200)
    points_helix = helix(t)
    
    ax1.plot(points_helix[:, 0], points_helix[:, 1], points_helix[:, 2], 'b-', linewidth=2)
    ax1.set_title('원형 나선 (Circular Helix)')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    
    # Frenet 틀 시각화
    ax2 = fig.add_subplot(122, projection='3d')
    
    # 나선의 일부분
    t_short = np.linspace(0, 2*np.pi, 50)
    points_short = helix(t_short)
    ax2.plot(points_short[:, 0], points_short[:, 1], points_short[:, 2], 'b-', linewidth=2)
    
    # 몇 개 점에서 Frenet 틀 그리기
    analyzer = CurvatureAnalyzer(helix)
    t_frames = np.linspace(np.pi/2, 3*np.pi/2, 4)
    
    for t in t_frames:
        point = helix(t)
        T, N, B = analyzer.frenet_frame(t)
        
        # 벡터 크기 조정
        scale = 0.3
        
        # 접선벡터 (빨간색)
        ax2.quiver(point[0], point[1], point[2], 
                  T[0]*scale, T[1]*scale, T[2]*scale, color='red', arrow_length_ratio=0.1)
        
        # 주법선벡터 (초록색)
        ax2.quiver(point[0], point[1], point[2], 
                  N[0]*scale, N[1]*scale, N[2]*scale, color='green', arrow_length_ratio=0.1)
        
        # 종법선벡터 (파란색)
        ax2.quiver(point[0], point[1], point[2], 
                  B[0]*scale, B[1]*scale, B[2]*scale, color='blue', arrow_length_ratio=0.1)
    
    ax2.set_title('Frenet 틀 (T: 빨강, N: 초록, B: 파랑)')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    print("Day 50: 미분기하학 기초와 곡선 이론 구현")
    print("="*60)
    
    # 1. 기본 곡선들의 기하학적 성질
    demonstrate_basic_curves()
    
    # 2. Frenet 틀과 공식
    demonstrate_frenet_frame()
    
    # 3. 베지어 곡선
    demonstrate_bezier_curves()
    
    # 4. 시각화
    visualize_curves()
    
    print("\n\n=== Day 50 완료 ===")
    print("미분기하학 기초와 곡선 이론을 성공적으로 구현했습니다:")
    print("- 매개변수 곡선의 기본 성질 (접선, 속력, 호장길이)")
    print("- 곡률과 비틀림 계산")
    print("- Frenet-Serret 공식과 Frenet 틀")
    print("- 특수 곡선들 (원, 나선, 사이클로이드, 아스트로이드 등)")
    print("- 베지어 곡선과 de Casteljau 알고리즘")
    print("- 시각화와 수치적 검증")
    print("\n다음 Day 51에서는 곡면 이론과 가우스 곡률을 다룹니다!")