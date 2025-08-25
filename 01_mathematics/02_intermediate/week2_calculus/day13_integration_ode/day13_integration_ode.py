# Day 13: 적분과 미분방정식
# 날짜: 2025-01-17
# 목표: 적분과 미분방정식의 이론과 수치해법을 구현하고 실제 문제에 적용하기

import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate
from scipy.integrate import odeint, solve_ivp, quad
import sympy as sp
import sys
import os
from mpl_toolkits.mplot3d import Axes3D

# 상위 디렉토리의 utils 모듈 import
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.calculus_utils import NumericalDerivative

print("=== Day 13: 적분과 미분방정식 실습 ===")

# 1. 수치 적분 방법들 구현 및 비교
print("\n1. 수치 적분 방법들 구현 및 비교")

class NumericalIntegration:
    """수치 적분 방법들을 구현한 클래스"""
    
    @staticmethod
    def rectangle_rule(f, a, b, n, method='midpoint'):
        """사각형 규칙"""
        h = (b - a) / n
        
        if method == 'left':
            x = np.linspace(a, b - h, n)
        elif method == 'right':
            x = np.linspace(a + h, b, n)
        else:  # midpoint
            x = np.linspace(a + h/2, b - h/2, n)
        
        return h * np.sum(f(x))
    
    @staticmethod
    def trapezoidal_rule(f, a, b, n):
        """사다리꼴 규칙"""
        h = (b - a) / n
        x = np.linspace(a, b, n + 1)
        y = f(x)
        return h * (0.5 * y[0] + np.sum(y[1:-1]) + 0.5 * y[-1])
    
    @staticmethod
    def simpson_rule(f, a, b, n):
        """심슨 규칙"""
        if n % 2 != 0:
            n += 1  # n은 짝수여야 함
        h = (b - a) / n
        x = np.linspace(a, b, n + 1)
        y = f(x)
        return h/3 * (y[0] + 4*np.sum(y[1::2]) + 2*np.sum(y[2:-1:2]) + y[-1])
    
    @staticmethod
    def adaptive_simpson(f, a, b, tol=1e-10, max_depth=10):
        """적응적 심슨 규칙"""
        def simpson_basic(a, b):
            h = (b - a) / 2
            return h/3 * (f(a) + 4*f(a + h) + f(b))
        
        def adaptive_helper(a, b, whole, depth):
            if depth > max_depth:
                return whole
            
            c = (a + b) / 2
            left = simpson_basic(a, c)
            right = simpson_basic(c, b)
            
            if abs(left + right - whole) < 15 * tol:
                return left + right + (left + right - whole) / 15
            else:
                return (adaptive_helper(a, c, left, depth + 1) + 
                       adaptive_helper(c, b, right, depth + 1))
        
        whole = simpson_basic(a, b)
        return adaptive_helper(a, b, whole, 0)

def demonstrate_numerical_integration():
    """수치 적분 방법들의 성능 비교"""
    
    # 테스트 함수들
    test_functions = [
        {
            'name': 'f(x) = x²',
            'function': lambda x: x**2,
            'exact': lambda a, b: (b**3 - a**3) / 3,
            'interval': (0, 2)
        },
        {
            'name': 'f(x) = sin(x)',
            'function': lambda x: np.sin(x),
            'exact': lambda a, b: -np.cos(b) + np.cos(a),
            'interval': (0, np.pi)
        },
        {
            'name': 'f(x) = e^x',
            'function': lambda x: np.exp(x),
            'exact': lambda a, b: np.exp(b) - np.exp(a),
            'interval': (0, 1)
        },
        {
            'name': 'f(x) = 1/(1+x²)',
            'function': lambda x: 1 / (1 + x**2),
            'exact': lambda a, b: np.arctan(b) - np.arctan(a),
            'interval': (0, 1)
        }
    ]
    
    # 분할 수들
    n_values = [4, 8, 16, 32, 64, 128]
    
    print("수치 적분 방법들의 정확도 비교")
    print("=" * 60)
    
    for func_info in test_functions:
        print(f"\n함수: {func_info['name']}")
        f = func_info['function']
        a, b = func_info['interval']
        exact_value = func_info['exact'](a, b)
        
        print(f"구간: [{a}, {b}]")
        print(f"정확한 값: {exact_value:.10f}")
        print()
        
        methods = {
            'Rectangle (중점)': lambda n: NumericalIntegration.rectangle_rule(f, a, b, n, 'midpoint'),
            'Trapezoidal': lambda n: NumericalIntegration.trapezoidal_rule(f, a, b, n),
            'Simpson': lambda n: NumericalIntegration.simpson_rule(f, a, b, n)
        }
        
        # 결과 저장
        results = {method: [] for method in methods}
        errors = {method: [] for method in methods}
        
        print("n\t", end="")
        for method in methods:
            print(f"{method:<15}\t", end="")
        print()
        
        print("=" * 80)
        
        for n in n_values:
            print(f"{n}\t", end="")
            for method_name, method_func in methods.items():
                try:
                    result = method_func(n)
                    error = abs(result - exact_value)
                    results[method_name].append(result)
                    errors[method_name].append(error)
                    print(f"{error:.2e}\t\t", end="")
                except:
                    results[method_name].append(np.nan)
                    errors[method_name].append(np.nan)
                    print("N/A\t\t\t", end="")
            print()
        
        # 시각화
        plt.figure(figsize=(15, 5))
        
        # 함수 그래프
        plt.subplot(1, 3, 1)
        x_plot = np.linspace(a, b, 1000)
        y_plot = f(x_plot)
        
        plt.plot(x_plot, y_plot, 'b-', linewidth=2, label=func_info['name'])
        plt.fill_between(x_plot, 0, y_plot, alpha=0.3, color='lightblue')
        plt.xlabel('x')
        plt.ylabel('f(x)')
        plt.title(f'{func_info["name"]} 적분 영역')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        # 사다리꼴 규칙 시각화 (n=8)
        plt.subplot(1, 3, 2)
        n_demo = 8
        h = (b - a) / n_demo
        x_trap = np.linspace(a, b, n_demo + 1)
        y_trap = f(x_trap)
        
        plt.plot(x_plot, y_plot, 'b-', linewidth=2, label='원함수')
        
        # 사다리꼴들 그리기
        for i in range(n_demo):
            x_seg = [x_trap[i], x_trap[i+1], x_trap[i+1], x_trap[i]]
            y_seg = [0, 0, y_trap[i+1], y_trap[i]]
            plt.fill(x_seg, y_seg, alpha=0.3, edgecolor='red', linewidth=1)
        
        plt.plot(x_trap, y_trap, 'ro-', markersize=4, label='분할점')
        plt.xlabel('x')
        plt.ylabel('f(x)')
        plt.title(f'사다리꼴 규칙 (n={n_demo})')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        # 오차 수렴 그래프
        plt.subplot(1, 3, 3)
        
        for method_name, error_list in errors.items():
            valid_errors = [e for e in error_list if not np.isnan(e) and e > 0]
            valid_n = n_values[:len(valid_errors)]
            
            if valid_errors:
                plt.loglog(valid_n, valid_errors, 'o-', linewidth=2, 
                          label=method_name, markersize=6)
        
        # 이론적 수렴률 표시
        plt.loglog(n_values, 1/np.array(n_values)**2, 'k--', alpha=0.5, label='O(1/n²)')
        plt.loglog(n_values, 1/np.array(n_values)**4, 'k:', alpha=0.5, label='O(1/n⁴)')
        
        plt.xlabel('분할 수 n')
        plt.ylabel('절대 오차')
        plt.title('수렴률 비교')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        plt.tight_layout()
        plt.show()
        
        # 적응적 심슨 규칙 테스트
        adaptive_result = NumericalIntegration.adaptive_simpson(f, a, b)
        adaptive_error = abs(adaptive_result - exact_value)
        print(f"\n적응적 심슨 규칙: {adaptive_result:.10f}")
        print(f"오차: {adaptive_error:.2e}")
        
        # SciPy와 비교
        scipy_result, _ = quad(f, a, b)
        scipy_error = abs(scipy_result - exact_value)
        print(f"SciPy quad: {scipy_result:.10f}")
        print(f"오차: {scipy_error:.2e}")

demonstrate_numerical_integration()

# 2. 적분의 응용 - 넓이, 부피, 호장의 길이
print("\n2. 적분의 응용 - 넓이, 부피, 호장의 길이")

def integration_applications():
    """적분의 기하학적 응용"""
    
    print("적분의 기하학적 응용 예제들")
    
    # 1. 두 곡선 사이의 넓이
    print("\n1. 두 곡선 사이의 넓이")
    
    def f1(x):
        return x**2
    
    def f2(x):
        return 2*x - x**2
    
    # 교점 찾기
    def intersection(x):
        return f1(x) - f2(x)
    
    # 교점은 x² = 2x - x² → 2x² - 2x = 0 → x = 0, 1
    x_intersect = [0, 1]
    
    # 넓이 계산
    area_exact = integrate.quad(lambda x: f2(x) - f1(x), 0, 1)[0]
    
    print(f"함수 1: f₁(x) = x²")
    print(f"함수 2: f₂(x) = 2x - x²")
    print(f"교점: x = {x_intersect}")
    print(f"넓이: {area_exact:.6f}")
    
    # 2. 회전체의 부피 (디스크 방법)
    print("\n2. 회전체의 부피")
    
    def volume_disk(f, a, b):
        """디스크 방법으로 부피 계산"""
        return np.pi * integrate.quad(lambda x: f(x)**2, a, b)[0]
    
    # y = √x를 x축 중심으로 [0, 4] 구간에서 회전
    def sqrt_func(x):
        return np.sqrt(x)
    
    volume = volume_disk(sqrt_func, 0, 4)
    print(f"y = √x를 x축 중심으로 회전 (0 ≤ x ≤ 4)")
    print(f"부피: {volume:.6f}")
    
    # 3. 호장의 길이
    print("\n3. 호장의 길이")
    
    def arc_length(f, df_dx, a, b):
        """호장의 길이 계산"""
        return integrate.quad(lambda x: np.sqrt(1 + df_dx(x)**2), a, b)[0]
    
    # y = x³/²의 호장 길이 (0 ≤ x ≤ 1)
    def cubic_func(x):
        return x**(3/2)
    
    def cubic_derivative(x):
        return 1.5 * np.sqrt(x)
    
    length = arc_length(cubic_func, cubic_derivative, 0, 1)
    print(f"y = x^(3/2)의 호장 길이 (0 ≤ x ≤ 1)")
    print(f"길이: {length:.6f}")
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 두 곡선 사이의 넓이
    ax1 = axes[0, 0]
    x = np.linspace(-0.5, 1.5, 1000)
    y1 = f1(x)
    y2 = f2(x)
    
    ax1.plot(x, y1, 'b-', linewidth=2, label='f₁(x) = x²')
    ax1.plot(x, y2, 'r-', linewidth=2, label='f₂(x) = 2x - x²')
    
    # 교집합 영역 채우기
    x_fill = np.linspace(0, 1, 100)
    y1_fill = f1(x_fill)
    y2_fill = f2(x_fill)
    ax1.fill_between(x_fill, y1_fill, y2_fill, alpha=0.3, color='green', label='넓이')
    
    ax1.plot(x_intersect, [f1(xi) for xi in x_intersect], 'ko', markersize=8, label='교점')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_title('두 곡선 사이의 넓이')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax1.set_xlim(-0.2, 1.2)
    ax1.set_ylim(-0.2, 1.2)
    
    # 회전체 (단면 시각화)
    ax2 = axes[0, 1]
    x_rot = np.linspace(0, 4, 1000)
    y_rot = sqrt_func(x_rot)
    
    ax2.plot(x_rot, y_rot, 'b-', linewidth=2, label='y = √x')
    ax2.plot(x_rot, -y_rot, 'b-', linewidth=2)  # 대칭
    ax2.fill_between(x_rot, y_rot, -y_rot, alpha=0.3, color='lightblue')
    
    # 몇 개 원판 표시
    for x_val in [0.5, 1, 2, 3]:
        r = sqrt_func(x_val)
        circle = plt.Circle((x_val, 0), r, fill=False, color='red', linewidth=1, alpha=0.7)
        ax2.add_patch(circle)
    
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    ax2.set_title('회전체 (디스크 방법)')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    ax2.set_aspect('equal')
    ax2.set_xlim(-0.5, 4.5)
    ax2.set_ylim(-2.5, 2.5)
    
    # 호장의 길이
    ax3 = axes[1, 0]
    x_arc = np.linspace(0, 1, 1000)
    y_arc = cubic_func(x_arc)
    
    ax3.plot(x_arc, y_arc, 'b-', linewidth=3, label='y = x^(3/2)')
    
    # 미소 호장 요소들 표시
    n_segments = 10
    x_seg = np.linspace(0, 1, n_segments + 1)
    for i in range(n_segments):
        x1, x2 = x_seg[i], x_seg[i+1]
        y1, y2 = cubic_func(x1), cubic_func(x2)
        ax3.plot([x1, x2], [y1, y2], 'r-', linewidth=2, alpha=0.7)
        
        # 직선 길이와 실제 호장 길이 비교
        dx = x2 - x1
        dy = y2 - y1
        straight_length = np.sqrt(dx**2 + dy**2)
        ax3.text((x1+x2)/2, (y1+y2)/2 + 0.05, f'{straight_length:.3f}', 
                ha='center', fontsize=8, color='red')
    
    ax3.set_xlabel('x')
    ax3.set_ylabel('y')
    ax3.set_title('호장의 길이')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    # 3D 회전체 시각화
    ax4 = fig.add_subplot(224, projection='3d')
    
    theta = np.linspace(0, 2*np.pi, 50)
    x_3d = np.linspace(0, 4, 50)
    X_3d, Theta = np.meshgrid(x_3d, theta)
    Y_3d = sqrt_func(X_3d) * np.cos(Theta)
    Z_3d = sqrt_func(X_3d) * np.sin(Theta)
    
    ax4.plot_surface(X_3d, Y_3d, Z_3d, alpha=0.7, cmap='viridis')
    ax4.set_xlabel('x')
    ax4.set_ylabel('y')
    ax4.set_zlabel('z')
    ax4.set_title('3D 회전체')
    
    plt.tight_layout()
    plt.show()

integration_applications()

# 3. 1차 미분방정식 해법
print("\n3. 1차 미분방정식 해법")

class ODESolver:
    """미분방정식 수치해법 구현"""
    
    @staticmethod
    def euler_method(f, y0, t):
        """오일러 방법"""
        y = np.zeros(len(t))
        y[0] = y0
        for i in range(1, len(t)):
            h = t[i] - t[i-1]
            y[i] = y[i-1] + h * f(t[i-1], y[i-1])
        return y
    
    @staticmethod
    def improved_euler(f, y0, t):
        """개선된 오일러 방법 (헌 방법)"""
        y = np.zeros(len(t))
        y[0] = y0
        for i in range(1, len(t)):
            h = t[i] - t[i-1]
            k1 = h * f(t[i-1], y[i-1])
            k2 = h * f(t[i], y[i-1] + k1)
            y[i] = y[i-1] + (k1 + k2) / 2
        return y
    
    @staticmethod
    def runge_kutta_4(f, y0, t):
        """4차 룽게-쿠타 방법"""
        y = np.zeros(len(t))
        y[0] = y0
        for i in range(1, len(t)):
            h = t[i] - t[i-1]
            k1 = h * f(t[i-1], y[i-1])
            k2 = h * f(t[i-1] + h/2, y[i-1] + k1/2)
            k3 = h * f(t[i-1] + h/2, y[i-1] + k2/2)
            k4 = h * f(t[i-1] + h, y[i-1] + k3)
            y[i] = y[i-1] + (k1 + 2*k2 + 2*k3 + k4) / 6
        return y

def demonstrate_ode_methods():
    """미분방정식 수치해법 비교"""
    
    print("1차 미분방정식 수치해법 비교")
    
    # 테스트 문제들
    test_problems = [
        {
            'name': "y' = -2y + 1",
            'ode': lambda t, y: -2*y + 1,
            'exact': lambda t: 0.5 + 1.5*np.exp(-2*t),  # y(0) = 2
            'y0': 2,
            'interval': (0, 2),
            'description': '선형 ODE'
        },
        {
            'name': "y' = y - t² + 1",
            'ode': lambda t, y: y - t**2 + 1,
            'exact': lambda t: (t + 1)**2 + np.exp(t),  # y(0) = 2
            'y0': 2,
            'interval': (0, 2),
            'description': '선형 ODE (특수해 포함)'
        },
        {
            'name': "y' = -y² + 1",
            'ode': lambda t, y: -y**2 + 1,
            'exact': lambda t: np.tanh(t),  # y(0) = 0
            'y0': 0,
            'interval': (0, 2),
            'description': '비선형 ODE (리카티 방정식)'
        }
    ]
    
    step_sizes = [0.1, 0.05, 0.01]
    
    for prob in test_problems:
        print(f"\n문제: {prob['name']} ({prob['description']})")
        print(f"초기조건: y(0) = {prob['y0']}")
        
        f = prob['ode']
        exact = prob['exact']
        y0 = prob['y0']
        t_start, t_end = prob['interval']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 방법들
        methods = {
            'Euler': ODESolver.euler_method,
            'Improved Euler': ODESolver.improved_euler,
            'Runge-Kutta 4': ODESolver.runge_kutta_4
        }
        
        colors = ['blue', 'red', 'green']
        
        for idx, h in enumerate(step_sizes):
            t = np.arange(t_start, t_end + h, h)
            t_exact = np.linspace(t_start, t_end, 1000)
            y_exact = exact(t_exact)
            
            ax = axes[idx // 2, idx % 2] if idx < 3 else axes[1, 1]
            
            # 정확해
            ax.plot(t_exact, y_exact, 'k-', linewidth=3, label='정확해', alpha=0.8)
            
            # 수치해법들
            final_errors = {}
            for method_name, method_func in methods.items():
                y_numerical = method_func(f, y0, t)
                y_exact_at_points = exact(t)
                error = np.abs(y_numerical - y_exact_at_points)
                final_errors[method_name] = error[-1]
                
                ax.plot(t, y_numerical, 'o-', label=f'{method_name}', 
                       markersize=4, alpha=0.8)
            
            ax.set_xlabel('t')
            ax.set_ylabel('y')
            ax.set_title(f'h = {h} (최종 오차: Euler={final_errors["Euler"]:.2e})')
            ax.grid(True, alpha=0.3)
            ax.legend()
        
        # 전역 오차 비교
        ax_error = axes[1, 1] if len(step_sizes) <= 3 else axes[1, 1]
        
        # 다양한 h에 대한 전역 오차
        h_values = np.logspace(-3, -1, 10)
        
        for method_name, method_func in methods.items():
            global_errors = []
            for h in h_values:
                t = np.arange(t_start, t_end + h, h)
                y_numerical = method_func(f, y0, t)
                y_exact_final = exact(t[-1])
                global_error = abs(y_numerical[-1] - y_exact_final)
                global_errors.append(global_error)
            
            ax_error.loglog(h_values, global_errors, 'o-', label=method_name, 
                           linewidth=2, markersize=6)
        
        # 이론적 수렴률
        ax_error.loglog(h_values, h_values, 'k--', alpha=0.5, label='O(h)')
        ax_error.loglog(h_values, h_values**2, 'k:', alpha=0.5, label='O(h²)')
        ax_error.loglog(h_values, h_values**4, 'k-.', alpha=0.5, label='O(h⁴)')
        
        ax_error.set_xlabel('Step size h')
        ax_error.set_ylabel('Global error')
        ax_error.set_title('전역 오차 vs 스텝 크기')
        ax_error.grid(True, alpha=0.3)
        ax_error.legend()
        
        plt.tight_layout()
        plt.show()
        
        # SciPy 솔버와 비교
        sol = solve_ivp(lambda t, y: f(t, y), prob['interval'], [y0], 
                       dense_output=True, rtol=1e-8)
        t_scipy = np.linspace(t_start, t_end, 100)
        y_scipy = sol.sol(t_scipy)[0]
        y_exact_scipy = exact(t_scipy)
        scipy_error = np.max(np.abs(y_scipy - y_exact_scipy))
        
        print(f"SciPy solve_ivp 최대 오차: {scipy_error:.2e}")

demonstrate_ode_methods()

# 4. 연립 미분방정식과 2차 미분방정식
print("\n4. 연립 미분방정식과 2차 미분방정식")

def demonstrate_system_odes():
    """연립 미분방정식 시스템 해법"""
    
    print("연립 미분방정식 시스템")
    
    # 1. 포식자-피식자 모델 (로트카-볼테라)
    def lotka_volterra(t, y):
        """
        dx/dt = ax - bxy  (피식자)
        dy/dt = -cy + dxy (포식자)
        """
        x, y_pred = y
        a, b, c, d = 1.0, 0.5, 0.75, 0.25  # 매개변수
        
        dxdt = a * x - b * x * y_pred
        dydt = -c * y_pred + d * x * y_pred
        
        return [dxdt, dydt]
    
    # 초기조건
    y0 = [10, 5]  # [피식자, 포식자]
    t_span = (0, 15)
    t_eval = np.linspace(0, 15, 1000)
    
    # 해 구하기
    sol = solve_ivp(lotka_volterra, t_span, y0, t_eval=t_eval, method='RK45')
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 시간에 따른 개체수 변화
    ax1 = axes[0, 0]
    ax1.plot(sol.t, sol.y[0], 'b-', linewidth=2, label='피식자 (x)')
    ax1.plot(sol.t, sol.y[1], 'r-', linewidth=2, label='포식자 (y)')
    ax1.set_xlabel('시간 t')
    ax1.set_ylabel('개체수')
    ax1.set_title('로트카-볼테라 모델')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # 상평면 (Phase plane)
    ax2 = axes[0, 1]
    ax2.plot(sol.y[0], sol.y[1], 'g-', linewidth=2, label='궤적')
    ax2.plot(y0[0], y0[1], 'ro', markersize=8, label='시작점')
    
    # 방향장 그리기
    x_range = np.linspace(0, 20, 20)
    y_range = np.linspace(0, 15, 15)
    X, Y = np.meshgrid(x_range, y_range)
    DX, DY = lotka_volterra(0, [X, Y])
    
    # 벡터 정규화
    M = np.sqrt(DX**2 + DY**2)
    M[M == 0] = 1  # 0으로 나누기 방지
    DX_norm, DY_norm = DX/M, DY/M
    
    ax2.quiver(X, Y, DX_norm, DY_norm, M, scale=30, alpha=0.6, cmap='viridis')
    ax2.set_xlabel('피식자 (x)')
    ax2.set_ylabel('포식자 (y)')
    ax2.set_title('상평면과 방향장')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 2. 감쇠 조화 진동자
    def damped_oscillator(t, y):
        """
        x'' + 2γx' + ω₀²x = 0
        x₁ = x, x₂ = x'
        x₁' = x₂
        x₂' = -2γx₂ - ω₀²x₁
        """
        x1, x2 = y
        gamma = 0.3  # 감쇠 계수
        omega0 = 2.0  # 고유 진동수
        
        dx1dt = x2
        dx2dt = -2*gamma*x2 - omega0**2*x1
        
        return [dx1dt, dx2dt]
    
    # 여러 초기조건
    initial_conditions = [
        [2, 0],    # 정지 상태에서 시작
        [0, 3],    # 원점에서 속도만
        [1.5, 2],  # 일반적인 경우
        [1, -1]    # 반대 방향
    ]
    
    ax3 = axes[1, 0]
    ax4 = axes[1, 1]
    
    colors = ['blue', 'red', 'green', 'orange']
    
    for i, (x0, v0) in enumerate(initial_conditions):
        y0_osc = [x0, v0]
        sol_osc = solve_ivp(damped_oscillator, (0, 10), y0_osc, 
                           t_eval=np.linspace(0, 10, 1000))
        
        # 시간 응답
        ax3.plot(sol_osc.t, sol_osc.y[0], color=colors[i], linewidth=2,
                label=f'x₀={x0}, v₀={v0}')
        
        # 상평면
        ax4.plot(sol_osc.y[0], sol_osc.y[1], color=colors[i], linewidth=2,
                label=f'x₀={x0}, v₀={v0}')
        ax4.plot(x0, v0, 'o', color=colors[i], markersize=6)
    
    ax3.set_xlabel('시간 t')
    ax3.set_ylabel('위치 x')
    ax3.set_title('감쇠 조화 진동자 - 시간 응답')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    # 방향장 for 진동자
    x_osc = np.linspace(-3, 3, 20)
    v_osc = np.linspace(-4, 4, 20)
    X_osc, V_osc = np.meshgrid(x_osc, v_osc)
    DX_osc, DV_osc = damped_oscillator(0, [X_osc, V_osc])
    
    M_osc = np.sqrt(DX_osc**2 + DV_osc**2)
    M_osc[M_osc == 0] = 1
    DX_osc_norm, DV_osc_norm = DX_osc/M_osc, DV_osc/M_osc
    
    ax4.quiver(X_osc, V_osc, DX_osc_norm, DV_osc_norm, M_osc, 
              scale=25, alpha=0.5, cmap='gray')
    ax4.set_xlabel('위치 x')
    ax4.set_ylabel('속도 v')
    ax4.set_title('감쇠 조화 진동자 - 상평면')
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    
    plt.tight_layout()
    plt.show()
    
    # 3. 고차 미분방정식 예제
    print("\n고차 미분방정식 예제")
    
    # 3차 선형 미분방정식: y''' - 6y'' + 11y' - 6y = 0
    # 특성방정식: r³ - 6r² + 11r - 6 = 0
    # 근: r = 1, 2, 3
    # 일반해: y = c₁e^x + c₂e^(2x) + c₃e^(3x)
    
    def third_order_ode(t, y):
        """
        y''' - 6y'' + 11y' - 6y = 0
        y₁ = y, y₂ = y', y₃ = y''
        y₁' = y₂
        y₂' = y₃
        y₃' = 6y₃ - 11y₂ + 6y₁
        """
        y1, y2, y3 = y
        dy1dt = y2
        dy2dt = y3
        dy3dt = 6*y3 - 11*y2 + 6*y1
        return [dy1dt, dy2dt, dy3dt]
    
    # 초기조건: y(0) = 1, y'(0) = 6, y''(0) = 14
    # 이는 c₁ = 1, c₂ = 2, c₃ = 3에 해당
    y0_third = [1, 6, 14]
    
    def exact_solution(t):
        """정확해"""
        return np.exp(t) + 2*np.exp(2*t) + 3*np.exp(3*t)
    
    sol_third = solve_ivp(third_order_ode, (0, 1), y0_third, 
                         t_eval=np.linspace(0, 1, 100))
    
    t_exact = sol_third.t
    y_exact = exact_solution(t_exact)
    
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(t_exact, y_exact, 'k-', linewidth=3, label='정확해')
    plt.plot(sol_third.t, sol_third.y[0], 'r--', linewidth=2, label='수치해')
    plt.xlabel('t')
    plt.ylabel('y')
    plt.title('3차 선형 미분방정식')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    error = np.abs(sol_third.y[0] - y_exact)
    plt.semilogy(sol_third.t, error, 'b-', linewidth=2)
    plt.xlabel('t')
    plt.ylabel('절대 오차')
    plt.title('수치해 오차')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print(f"최대 절대 오차: {np.max(error):.2e}")

demonstrate_system_odes()

# 5. 실제 물리 시스템 모델링
print("\n5. 실제 물리 시스템 모델링")

def physics_modeling():
    """실제 물리 시스템의 미분방정식 모델링"""
    
    print("물리 시스템 모델링 예제들")
    
    # 1. 단진자 (비선형)
    def nonlinear_pendulum(t, y):
        """
        비선형 단진자: θ'' + (g/L)sin(θ) = 0
        θ₁ = θ, θ₂ = θ'
        θ₁' = θ₂
        θ₂' = -(g/L)sin(θ₁)
        """
        theta, theta_dot = y
        g, L = 9.81, 1.0  # 중력가속도, 진자 길이
        
        dtheta_dt = theta_dot
        dtheta_dot_dt = -(g/L) * np.sin(theta)
        
        return [dtheta_dt, dtheta_dot_dt]
    
    def linear_pendulum(t, y):
        """선형화된 단진자: θ'' + (g/L)θ = 0"""
        theta, theta_dot = y
        g, L = 9.81, 1.0
        
        dtheta_dt = theta_dot
        dtheta_dot_dt = -(g/L) * theta
        
        return [dtheta_dt, dtheta_dot_dt]
    
    # 여러 초기 각도에서 비교
    initial_angles = [0.1, 0.5, 1.0, 2.0]  # 라디안
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    t_span = (0, 10)
    t_eval = np.linspace(0, 10, 1000)
    
    # 시간 응답 비교
    ax1 = axes[0, 0]
    ax2 = axes[0, 1]
    
    colors = ['blue', 'red', 'green', 'orange']
    
    for i, theta0 in enumerate(initial_angles):
        y0 = [theta0, 0]  # 정지 상태에서 시작
        
        # 비선형 해
        sol_nonlinear = solve_ivp(nonlinear_pendulum, t_span, y0, t_eval=t_eval)
        
        # 선형 해
        sol_linear = solve_ivp(linear_pendulum, t_span, y0, t_eval=t_eval)
        
        ax1.plot(sol_nonlinear.t, sol_nonlinear.y[0], color=colors[i], 
                linewidth=2, linestyle='-', label=f'비선형 θ₀={theta0:.1f}')
        ax1.plot(sol_linear.t, sol_linear.y[0], color=colors[i], 
                linewidth=2, linestyle='--', alpha=0.7, label=f'선형 θ₀={theta0:.1f}')
    
    ax1.set_xlabel('시간 (s)')
    ax1.set_ylabel('각도 θ (rad)')
    ax1.set_title('단진자: 비선형 vs 선형')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # 상평면
    for i, theta0 in enumerate(initial_angles):
        y0 = [theta0, 0]
        
        sol_nonlinear = solve_ivp(nonlinear_pendulum, t_span, y0, t_eval=t_eval)
        
        ax2.plot(sol_nonlinear.y[0], sol_nonlinear.y[1], color=colors[i], 
                linewidth=2, label=f'θ₀={theta0:.1f}')
        ax2.plot(theta0, 0, 'o', color=colors[i], markersize=6)
    
    ax2.set_xlabel('각도 θ (rad)')
    ax2.set_ylabel('각속도 dθ/dt (rad/s)')
    ax2.set_title('단진자 상평면')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # 2. RLC 회로
    def rlc_circuit(t, y):
        """
        RLC 회로: L(d²q/dt²) + R(dq/dt) + q/C = V(t)
        q₁ = q, q₂ = dq/dt = I
        q₁' = q₂
        q₂' = (V(t) - R*q₂ - q₁/C) / L
        """
        q, I = y
        R, L, C = 1.0, 0.1, 0.1  # 저항, 인덕턴스, 캐패시턴스
        
        # 스텝 입력 전압
        V = 10.0 if t > 1 else 0.0
        
        dq_dt = I
        dI_dt = (V - R*I - q/C) / L
        
        return [dq_dt, dI_dt]
    
    # RLC 회로 해석
    y0_rlc = [0, 0]  # 초기 전하와 전류
    t_span_rlc = (0, 5)
    t_eval_rlc = np.linspace(0, 5, 1000)
    
    sol_rlc = solve_ivp(rlc_circuit, t_span_rlc, y0_rlc, t_eval=t_eval_rlc)
    
    ax3 = axes[1, 0]
    
    # 전압 입력
    voltage = np.where(sol_rlc.t > 1, 10.0, 0.0)
    ax3_twin = ax3.twinx()
    
    ax3.plot(sol_rlc.t, sol_rlc.y[0], 'b-', linewidth=2, label='전하 q(t)')
    ax3.plot(sol_rlc.t, sol_rlc.y[1], 'r-', linewidth=2, label='전류 I(t)')
    ax3_twin.plot(sol_rlc.t, voltage, 'k--', linewidth=2, alpha=0.7, label='전압 V(t)')
    
    ax3.set_xlabel('시간 (s)')
    ax3.set_ylabel('전하 (C), 전류 (A)')
    ax3_twin.set_ylabel('전압 (V)')
    ax3.set_title('RLC 회로 응답')
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc='upper left')
    ax3_twin.legend(loc='upper right')
    
    # 3. 개체군 성장 모델
    def logistic_growth(t, y):
        """로지스틱 성장: dy/dt = ry(1 - y/K)"""
        P = y[0]
        r, K = 0.5, 100  # 성장률, 수용력
        
        dP_dt = r * P * (1 - P/K)
        return [dP_dt]
    
    def exponential_growth(t, y):
        """지수 성장: dy/dt = ry"""
        P = y[0]
        r = 0.5
        
        dP_dt = r * P
        return [dP_dt]
    
    # 개체군 모델 비교
    y0_pop = [5]  # 초기 개체수
    t_span_pop = (0, 10)
    t_eval_pop = np.linspace(0, 10, 100)
    
    sol_logistic = solve_ivp(logistic_growth, t_span_pop, y0_pop, t_eval=t_eval_pop)
    sol_exponential = solve_ivp(exponential_growth, t_span_pop, y0_pop, t_eval=t_eval_pop)
    
    ax4 = axes[1, 1]
    
    ax4.plot(sol_logistic.t, sol_logistic.y[0], 'b-', linewidth=2, label='로지스틱 성장')
    ax4.plot(sol_exponential.t, sol_exponential.y[0], 'r--', linewidth=2, label='지수 성장')
    ax4.axhline(y=100, color='k', linestyle=':', alpha=0.7, label='수용력 K=100')
    
    ax4.set_xlabel('시간')
    ax4.set_ylabel('개체수')
    ax4.set_title('개체군 성장 모델')
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    
    plt.tight_layout()
    plt.show()
    
    # 에너지 보존 확인 (단진자)
    print("\n에너지 보존 확인 (단진자)")
    
    def energy_pendulum(theta, theta_dot, g=9.81, L=1.0, m=1.0):
        """단진자의 총 에너지"""
        kinetic = 0.5 * m * (L * theta_dot)**2
        potential = m * g * L * (1 - np.cos(theta))
        return kinetic + potential
    
    # 큰 각도에서 에너지 보존 확인
    theta0 = 1.5
    y0_energy = [theta0, 0]
    
    sol_energy = solve_ivp(nonlinear_pendulum, (0, 20), y0_energy, 
                          t_eval=np.linspace(0, 20, 1000), rtol=1e-8)
    
    energies = [energy_pendulum(theta, theta_dot) 
               for theta, theta_dot in zip(sol_energy.y[0], sol_energy.y[1])]
    
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(sol_energy.t, sol_energy.y[0], 'b-', linewidth=2, label='θ(t)')
    plt.xlabel('시간 (s)')
    plt.ylabel('각도 (rad)')
    plt.title('단진자 운동')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(sol_energy.t, energies, 'r-', linewidth=2)
    plt.xlabel('시간 (s)')
    plt.ylabel('총 에너지 (J)')
    plt.title('에너지 보존')
    plt.grid(True, alpha=0.3)
    
    energy_variation = (np.max(energies) - np.min(energies)) / np.mean(energies)
    plt.text(0.5, 0.5, f'에너지 변화율: {energy_variation:.2e}', 
             transform=plt.gca().transAxes, fontsize=12, 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
    
    plt.tight_layout()
    plt.show()

physics_modeling()

# 6. 종합 정리
print("\n6. 종합 정리")

def summarize_day13():
    """Day 13 학습 내용 종합 정리"""
    
    summary = {
        '적분 이론': [
            '수치 적분 방법들 (사각형, 사다리꼴, 심슨)',
            '적분의 기하학적 응용 (넓이, 부피, 호장의 길이)',
            '적응적 적분과 오차 분석',
            '이상적분과 특수 함수들',
            'SciPy 적분 함수 활용'
        ],
        '미분방정식 기초': [
            '1차 미분방정식 분류와 해법',
            '수치해법 (오일러, 개선된 오일러, 룽게-쿠타)',
            '연립 미분방정식 시스템',
            '고차 미분방정식의 1차 시스템 변환',
            '해의 존재성과 유일성'
        ],
        '수치해법 비교': [
            '오일러 방법: O(h) 정확도, 간단하지만 낮은 정확도',
            '개선된 오일러: O(h²) 정확도, 적당한 계산량',
            '룽게-쿠타 4차: O(h⁴) 정확도, 높은 정확도',
            '적응적 스텝 크기 조절',
            '안정성과 수렴성 분석'
        ],
        '물리 응용': [
            '비선형 단진자와 선형화',
            'RLC 회로 분석',
            '포식자-피식자 모델 (로트카-볼테라)',
            '개체군 성장 모델',
            '에너지 보존 확인'
        ],
        '실무 기술': [
            'SciPy의 solve_ivp 활용',
            '상평면 분석과 방향장',
            '매개변수 연구와 민감도 분석',
            '물리적 의미와 수학적 모델 연결',
            '수치적 안정성과 정확도 관리'
        ]
    }
    
    print("=== Day 13 학습 완료 요약 ===")
    
    for category, items in summary.items():
        print(f"\n📌 {category}:")
        for i, item in enumerate(items, 1):
            print(f"   {i}. {item}")
    
    print(f"\n✅ 완료된 실습:")
    print(f"   • 다양한 수치 적분 방법 구현 및 정확도 비교")
    print(f"   • 적분의 기하학적 응용 (넓이, 부피, 호장의 길이)")
    print(f"   • 1차 미분방정식 수치해법 비교")
    print(f"   • 연립 미분방정식 시스템 (포식자-피식자)")
    print(f"   • 물리 시스템 모델링 (단진자, RLC 회로)")
    print(f"   • 에너지 보존과 수치적 안정성 확인")
    
    print(f"\n🔍 주요 발견:")
    print(f"   • 심슨 규칙이 O(h⁴) 정확도로 가장 효율적")
    print(f"   • 룽게-쿠타 방법이 미분방정식에서 최고 성능")
    print(f"   • 비선형 시스템에서 선형화의 한계 확인")
    print(f"   • 상평면 분석으로 시스템 거동 이해")
    print(f"   • 수치적 방법도 물리 법칙(에너지 보존) 만족")
    
    print(f"\n🚀 다음 단계:")
    print(f"   Day 14에서 Week 2의 모든 내용을 통합한 종합 프로젝트!")

summarize_day13()

print("\n=== Day 13 실습 완료! ===")
print("적분과 미분방정식의 이론부터 실제 물리 시스템 모델링까지 완성했습니다.")
print("내일은 Week 2 종합 프로젝트로 지금까지 배운 모든 내용을 실제 문제에 적용해보겠습니다!")

# 과제
print("\n=== 과제 ===")
print("1. ∫₀¹ e^(-x²) dx를 다양한 수치적분법으로 계산하고 정확도를 비교하세요")
print("2. y' = -y + sin(t), y(0) = 1의 해를 구하고 정확해와 비교하세요")
print("3. 스프링-질량-댐퍼 시스템을 모델링하고 다양한 매개변수에서 응답을 분석하세요")
print("4. 로렌츠 방정식 시스템을 구현하고 카오스 현상을 관찰하세요")