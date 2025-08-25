# 미분과 적분을 위한 공통 유틸리티 함수들

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import sympy as sp
from typing import Callable, Tuple, List, Optional

class NumericalDerivative:
    """수치 미분을 위한 클래스"""
    
    @staticmethod
    def forward_difference(f: Callable, x: float, h: float = 1e-7) -> float:
        """전진 차분법"""
        return (f(x + h) - f(x)) / h
    
    @staticmethod
    def backward_difference(f: Callable, x: float, h: float = 1e-7) -> float:
        """후진 차분법"""
        return (f(x) - f(x - h)) / h
    
    @staticmethod
    def central_difference(f: Callable, x: float, h: float = 1e-7) -> float:
        """중앙 차분법 (가장 정확)"""
        return (f(x + h) - f(x - h)) / (2 * h)
    
    @staticmethod
    def five_point_formula(f: Callable, x: float, h: float = 1e-5) -> float:
        """5점 공식 (더 높은 정확도)"""
        return (-f(x + 2*h) + 8*f(x + h) - 8*f(x - h) + f(x - 2*h)) / (12 * h)
    
    @staticmethod
    def second_derivative(f: Callable, x: float, h: float = 1e-6) -> float:
        """이계도함수"""
        return (f(x + h) - 2*f(x) + f(x - h)) / (h**2)

class FunctionAnalyzer:
    """함수 분석을 위한 클래스"""
    
    def __init__(self, f: Callable, domain: Tuple[float, float] = (-5, 5)):
        self.f = f
        self.domain = domain
        
    def plot_function_and_derivative(self, point: float = None, 
                                   derivative_method: str = 'central') -> None:
        """함수와 도함수를 함께 그리기"""
        x = np.linspace(self.domain[0], self.domain[1], 1000)
        y = [self.f(xi) for xi in x]
        
        # 도함수 계산
        if derivative_method == 'central':
            dy = [NumericalDerivative.central_difference(self.f, xi) for xi in x]
        elif derivative_method == 'forward':
            dy = [NumericalDerivative.forward_difference(self.f, xi) for xi in x]
        else:
            dy = [NumericalDerivative.backward_difference(self.f, xi) for xi in x]
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
        
        # 원함수
        ax1.plot(x, y, 'b-', linewidth=2, label='f(x)')
        ax1.grid(True, alpha=0.3)
        ax1.set_title('원함수 f(x)')
        ax1.legend()
        
        # 특정 점에서의 접선 그리기
        if point is not None and self.domain[0] <= point <= self.domain[1]:
            y_point = self.f(point)
            slope = NumericalDerivative.central_difference(self.f, point)
            
            # 접선
            tangent_x = np.linspace(point - 1, point + 1, 100)
            tangent_y = y_point + slope * (tangent_x - point)
            
            ax1.plot(tangent_x, tangent_y, 'r--', linewidth=2, 
                    label=f'접선 (x={point})')
            ax1.plot(point, y_point, 'ro', markersize=8)
            ax1.legend()
        
        # 도함수
        ax2.plot(x, dy, 'g-', linewidth=2, label="f'(x)")
        ax2.axhline(y=0, color='k', linestyle='-', alpha=0.3)
        ax2.grid(True, alpha=0.3)
        ax2.set_title('도함수 f\'(x)')
        ax2.set_xlabel('x')
        ax2.legend()
        
        plt.tight_layout()
        plt.show()
    
    def find_critical_points(self, tolerance: float = 1e-6) -> List[float]:
        """임계점 찾기 (f'(x) = 0인 점들)"""
        x = np.linspace(self.domain[0], self.domain[1], 10000)
        critical_points = []
        
        for i in range(1, len(x) - 1):
            derivative = NumericalDerivative.central_difference(self.f, x[i])
            if abs(derivative) < tolerance:
                critical_points.append(x[i])
        
        # 중복 제거
        if critical_points:
            critical_points = np.array(critical_points)
            unique_points = [critical_points[0]]
            for point in critical_points[1:]:
                if abs(point - unique_points[-1]) > 0.1:
                    unique_points.append(point)
            return unique_points
        
        return []

class SymbolicCalculus:
    """심볼릭 계산을 위한 클래스"""
    
    def __init__(self):
        self.x = sp.Symbol('x')
        self.y = sp.Symbol('y')
        self.t = sp.Symbol('t')
    
    def differentiate(self, expr_str: str, variable: str = 'x') -> Tuple[str, Callable]:
        """심볼릭 미분"""
        expr = sp.sympify(expr_str)
        var = sp.Symbol(variable)
        
        derivative = sp.diff(expr, var)
        derivative_func = sp.lambdify(var, derivative, 'numpy')
        
        return str(derivative), derivative_func
    
    def taylor_series(self, expr_str: str, point: float = 0, order: int = 5) -> str:
        """테일러 급수 전개"""
        expr = sp.sympify(expr_str)
        x = sp.Symbol('x')
        
        series = sp.series(expr, x, point, n=order+1).removeO()
        return str(series)

class DerivativeVisualizer:
    """미분 시각화를 위한 클래스"""
    
    @staticmethod
    def plot_derivative_approximation(f: Callable, x0: float, h_values: np.ndarray) -> None:
        """h 값에 따른 미분 근사의 정확도 시각화"""
        true_derivative = NumericalDerivative.five_point_formula(f, x0, 1e-8)
        
        forward_errors = []
        backward_errors = []
        central_errors = []
        
        for h in h_values:
            forward = NumericalDerivative.forward_difference(f, x0, h)
            backward = NumericalDerivative.backward_difference(f, x0, h)
            central = NumericalDerivative.central_difference(f, x0, h)
            
            forward_errors.append(abs(forward - true_derivative))
            backward_errors.append(abs(backward - true_derivative))
            central_errors.append(abs(central - true_derivative))
        
        plt.figure(figsize=(10, 6))
        plt.loglog(h_values, forward_errors, 'b-o', label='전진 차분')
        plt.loglog(h_values, backward_errors, 'r-s', label='후진 차분')
        plt.loglog(h_values, central_errors, 'g-^', label='중앙 차분')
        
        plt.xlabel('h (단계 크기)')
        plt.ylabel('절대 오차')
        plt.title(f'x = {x0}에서의 수치 미분 오차 분석')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
    
    @staticmethod
    def plot_tangent_animation(f: Callable, domain: Tuple[float, float], 
                              points: np.ndarray) -> None:
        """여러 점에서의 접선들을 그리기"""
        x = np.linspace(domain[0], domain[1], 1000)
        y = [f(xi) for xi in x]
        
        plt.figure(figsize=(12, 8))
        plt.plot(x, y, 'b-', linewidth=3, label='f(x)')
        
        colors = plt.cm.viridis(np.linspace(0, 1, len(points)))
        
        for i, point in enumerate(points):
            if domain[0] <= point <= domain[1]:
                y_point = f(point)
                slope = NumericalDerivative.central_difference(f, point)
                
                # 접선
                tangent_x = np.linspace(point - 1, point + 1, 100)
                tangent_y = y_point + slope * (tangent_x - point)
                
                plt.plot(tangent_x, tangent_y, '--', color=colors[i], 
                        alpha=0.7, linewidth=2)
                plt.plot(point, y_point, 'o', color=colors[i], markersize=8)
        
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.title('함수와 여러 점에서의 접선들')
        plt.xlabel('x')
        plt.ylabel('y')
        plt.show()

class PhysicsApplications:
    """물리학 응용을 위한 클래스"""
    
    @staticmethod
    def position_velocity_acceleration(position_func: Callable, 
                                     time_range: Tuple[float, float],
                                     title: str = "운동 분석") -> None:
        """위치-속도-가속도 그래프"""
        t = np.linspace(time_range[0], time_range[1], 1000)
        
        # 위치
        position = [position_func(ti) for ti in t]
        
        # 속도 (위치의 1차 도함수)
        velocity = [NumericalDerivative.central_difference(position_func, ti) for ti in t]
        
        # 가속도 (위치의 2차 도함수)
        acceleration = [NumericalDerivative.second_derivative(position_func, ti) for ti in t]
        
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10))
        
        # 위치
        ax1.plot(t, position, 'b-', linewidth=2, label='위치 s(t)')
        ax1.set_ylabel('위치 (m)')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        ax1.set_title(title)
        
        # 속도
        ax2.plot(t, velocity, 'g-', linewidth=2, label='속도 v(t) = ds/dt')
        ax2.axhline(y=0, color='k', linestyle='-', alpha=0.3)
        ax2.set_ylabel('속도 (m/s)')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        # 가속도
        ax3.plot(t, acceleration, 'r-', linewidth=2, label='가속도 a(t) = d²s/dt²')
        ax3.axhline(y=0, color='k', linestyle='-', alpha=0.3)
        ax3.set_ylabel('가속도 (m/s²)')
        ax3.set_xlabel('시간 (s)')
        ax3.grid(True, alpha=0.3)
        ax3.legend()
        
        plt.tight_layout()
        plt.show()

# 유용한 테스트 함수들
class TestFunctions:
    """테스트용 함수들"""
    
    @staticmethod
    def polynomial(x):
        """다항함수: f(x) = x³ - 3x² + 2x + 1"""
        return x**3 - 3*x**2 + 2*x + 1
    
    @staticmethod
    def exponential(x):
        """지수함수: f(x) = e^x"""
        return np.exp(x)
    
    @staticmethod
    def trigonometric(x):
        """삼각함수: f(x) = sin(x) + cos(2x)"""
        return np.sin(x) + np.cos(2*x)
    
    @staticmethod
    def rational(x):
        """유리함수: f(x) = 1/(x² + 1)"""
        return 1 / (x**2 + 1)
    
    @staticmethod
    def absolute_value(x):
        """절댓값 함수: f(x) = |x|"""
        return np.abs(x)
    
    @staticmethod
    def step_function(x):
        """계단함수"""
        return np.where(x >= 0, 1, 0)
    
    @staticmethod
    def piecewise(x):
        """조각함수"""
        return np.where(x < 0, x**2, np.where(x < 2, x, 4 - x))

# 사용 예시
if __name__ == "__main__":
    # 간단한 테스트
    print("Calculus Utils 모듈 로드 완료!")
    
    # 함수 분석 예시
    analyzer = FunctionAnalyzer(TestFunctions.polynomial, (-3, 3))
    print("함수 분석 도구 준비 완료")
    
    # 심볼릭 계산 예시
    symbolic = SymbolicCalculus()
    derivative_str, derivative_func = symbolic.differentiate("x**3 - 3*x**2 + 2*x + 1")
    print(f"심볼릭 미분 결과: {derivative_str}")
    
    print("모든 도구 준비 완료!")