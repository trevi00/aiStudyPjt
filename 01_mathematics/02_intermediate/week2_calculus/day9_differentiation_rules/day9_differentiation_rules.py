# Day 9: 미분 법칙과 테크닉
# 날짜: 2025-01-17
# 목표: 곱의 법칙, 몫의 법칙, 연쇄법칙 등 모든 미분 기법을 마스터하기

import numpy as np
import matplotlib.pyplot as plt
import sympy as sp
import sys
import os

# 상위 디렉토리의 utils 모듈 import
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.calculus_utils import (
    NumericalDerivative, FunctionAnalyzer, SymbolicCalculus, 
    DerivativeVisualizer, PhysicsApplications, TestFunctions
)

print("=== Day 9: 미분 법칙과 테크닉 실습 ===")

# 1. 곱의 법칙 (Product Rule)
print("\n1. 곱의 법칙 (Product Rule)")

def demonstrate_product_rule():
    """곱의 법칙 시연과 검증"""
    
    print("곱의 법칙: d/dx[f(x)·g(x)] = f'(x)·g(x) + f(x)·g'(x)")
    
    # 테스트 함수들
    def f(x):
        return x**2
    
    def g(x):
        return np.sin(x)
    
    def f_prime(x):
        return 2*x
    
    def g_prime(x):
        return np.cos(x)
    
    print(f"\n예시: f(x) = x², g(x) = sin(x)")
    print(f"f'(x) = 2x, g'(x) = cos(x)")
    
    # 테스트 포인트
    test_points = [0, np.pi/4, np.pi/2, np.pi]
    
    print("\n수치적 검증:")
    print("x\t\t직접미분\t\t곱의법칙\t\t오차")
    print("-" * 60)
    
    for x in test_points:
        # 직접 미분 (수치적)
        product_func = lambda t: f(t) * g(t)
        direct_derivative = NumericalDerivative.central_difference(product_func, x)
        
        # 곱의 법칙
        product_rule_result = f_prime(x) * g(x) + f(x) * g_prime(x)
        
        error = abs(direct_derivative - product_rule_result)
        
        print(f"{x:.3f}\t\t{direct_derivative:.6f}\t{product_rule_result:.6f}\t{error:.2e}")
    
    # 시각화
    x_range = np.linspace(0, 2*np.pi, 1000)
    
    # 원함수들
    f_vals = f(x_range)
    g_vals = g(x_range)
    product_vals = f_vals * g_vals
    
    # 도함수들
    f_prime_vals = f_prime(x_range)
    g_prime_vals = g_prime(x_range)
    product_prime_vals = f_prime_vals * g_vals + f_vals * g_prime_vals
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 원함수들
    axes[0, 0].plot(x_range, f_vals, 'b-', label='f(x) = x²', linewidth=2)
    axes[0, 0].plot(x_range, g_vals, 'r-', label='g(x) = sin(x)', linewidth=2)
    axes[0, 0].plot(x_range, product_vals, 'g-', label='f(x)·g(x)', linewidth=2)
    axes[0, 0].set_title('원함수들')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_xlabel('x')
    axes[0, 0].set_ylabel('y')
    
    # 도함수들
    axes[0, 1].plot(x_range, f_prime_vals, 'b--', label="f'(x) = 2x", linewidth=2)
    axes[0, 1].plot(x_range, g_prime_vals, 'r--', label="g'(x) = cos(x)", linewidth=2)
    axes[0, 1].plot(x_range, product_prime_vals, 'g-', label="(f·g)'(x)", linewidth=2)
    axes[0, 1].set_title('도함수들')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_xlabel('x')
    axes[0, 1].set_ylabel("y'")
    
    # 곱의 법칙 성분들
    term1 = f_prime_vals * g_vals  # f'(x)·g(x)
    term2 = f_vals * g_prime_vals  # f(x)·g'(x)
    
    axes[1, 0].plot(x_range, term1, 'b:', label="f'(x)·g(x)", linewidth=2)
    axes[1, 0].plot(x_range, term2, 'r:', label="f(x)·g'(x)", linewidth=2)
    axes[1, 0].plot(x_range, term1 + term2, 'g-', label="합계", linewidth=2)
    axes[1, 0].set_title('곱의 법칙 분해')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_xlabel('x')
    axes[1, 0].set_ylabel('기여도')
    
    # 특정 점에서의 분석
    x0 = np.pi/4
    f_val = f(x0)
    g_val = g(x0)
    f_prime_val = f_prime(x0)
    g_prime_val = g_prime(x0)
    
    term1_val = f_prime_val * g_val
    term2_val = f_val * g_prime_val
    total = term1_val + term2_val
    
    labels = ["f'(x)·g(x)", "f(x)·g'(x)"]
    values = [term1_val, term2_val]
    colors = ['skyblue', 'lightcoral']
    
    axes[1, 1].bar(labels, values, color=colors, alpha=0.7)
    axes[1, 1].axhline(y=total, color='green', linestyle='-', linewidth=3, 
                      label=f'총합 = {total:.3f}')
    axes[1, 1].set_title(f'x = π/4에서의 곱의 법칙')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_ylabel('값')
    
    for i, v in enumerate(values):
        axes[1, 1].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()
    
    return test_points, [direct_derivative, product_rule_result, error]

product_rule_demo = demonstrate_product_rule()

# 2. 몫의 법칙 (Quotient Rule)
print("\n2. 몫의 법칙 (Quotient Rule)")

def demonstrate_quotient_rule():
    """몫의 법칙 시연과 검증"""
    
    print("몫의 법칙: d/dx[f(x)/g(x)] = [f'(x)·g(x) - f(x)·g'(x)] / [g(x)]²")
    
    # 테스트 함수들
    def f(x):
        return x**2 + 1
    
    def g(x):
        return x + 1
    
    def f_prime(x):
        return 2*x
    
    def g_prime(x):
        return 1
    
    print(f"\n예시: f(x) = x² + 1, g(x) = x + 1")
    print(f"f'(x) = 2x, g'(x) = 1")
    
    # 테스트 포인트 (g(x) ≠ 0인 점들)
    test_points = [0, 1, 2, 3]
    
    print("\n수치적 검증:")
    print("x\t\t직접미분\t\t몫의법칙\t\t오차")
    print("-" * 60)
    
    for x in test_points:
        if abs(g(x)) > 1e-10:  # 분모가 0이 아닌 경우
            # 직접 미분 (수치적)
            quotient_func = lambda t: f(t) / g(t)
            direct_derivative = NumericalDerivative.central_difference(quotient_func, x)
            
            # 몫의 법칙
            numerator = f_prime(x) * g(x) - f(x) * g_prime(x)
            denominator = g(x)**2
            quotient_rule_result = numerator / denominator
            
            error = abs(direct_derivative - quotient_rule_result)
            
            print(f"{x:.3f}\t\t{direct_derivative:.6f}\t{quotient_rule_result:.6f}\t{error:.2e}")
    
    # 심볼릭 계산으로 확인
    x_sym = sp.Symbol('x')
    f_sym = x_sym**2 + 1
    g_sym = x_sym + 1
    quotient_sym = f_sym / g_sym
    
    # 심볼릭 미분
    quotient_derivative = sp.diff(quotient_sym, x_sym)
    quotient_simplified = sp.simplify(quotient_derivative)
    
    print(f"\n심볼릭 계산 결과:")
    print(f"f(x)/g(x) = {quotient_sym}")
    print(f"d/dx[f(x)/g(x)] = {quotient_derivative}")
    print(f"간단히 = {quotient_simplified}")
    
    # 시각화
    x_range = np.linspace(-0.5, 4, 1000)
    x_range = x_range[x_range != -1]  # x = -1 제외 (특이점)
    
    f_vals = f(x_range)
    g_vals = g(x_range)
    quotient_vals = f_vals / g_vals
    
    # 몫의 법칙으로 도함수 계산
    f_prime_vals = f_prime(x_range)
    g_prime_vals = g_prime(x_range)
    quotient_prime_vals = (f_prime_vals * g_vals - f_vals * g_prime_vals) / (g_vals**2)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 원함수들
    axes[0, 0].plot(x_range, f_vals, 'b-', label='f(x) = x² + 1', linewidth=2)
    axes[0, 0].plot(x_range, g_vals, 'r-', label='g(x) = x + 1', linewidth=2)
    axes[0, 0].axvline(x=-1, color='k', linestyle='--', alpha=0.5, label='x = -1 (특이점)')
    axes[0, 0].set_title('분자와 분모 함수')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_xlabel('x')
    axes[0, 0].set_ylabel('y')
    
    # 몫 함수
    axes[0, 1].plot(x_range, quotient_vals, 'g-', label='f(x)/g(x)', linewidth=2)
    axes[0, 1].axvline(x=-1, color='k', linestyle='--', alpha=0.5, label='수직점근선')
    axes[0, 1].set_title('몫 함수')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_xlabel('x')
    axes[0, 1].set_ylabel('f(x)/g(x)')
    
    # 몫의 도함수
    axes[1, 0].plot(x_range, quotient_prime_vals, 'purple', label="(f/g)'(x)", linewidth=2)
    axes[1, 0].axvline(x=-1, color='k', linestyle='--', alpha=0.5, label='특이점')
    axes[1, 0].set_title('몫의 도함수')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_xlabel('x')
    axes[1, 0].set_ylabel("(f/g)'(x)")
    
    # 몫의 법칙 성분 분석
    x0 = 2
    f_val = f(x0)
    g_val = g(x0)
    f_prime_val = f_prime(x0)
    g_prime_val = g_prime(x0)
    
    term1 = f_prime_val * g_val    # f'(x)·g(x)
    term2 = f_val * g_prime_val    # f(x)·g'(x)
    numerator_val = term1 - term2   # 분자
    denominator_val = g_val**2      # 분모
    
    components = ['f\'g', '-fg\'', '분자', '분모', '결과']
    values = [term1, -term2, numerator_val, denominator_val, numerator_val/denominator_val]
    colors = ['blue', 'red', 'green', 'orange', 'purple']
    
    bars = axes[1, 1].bar(components, values, color=colors, alpha=0.7)
    axes[1, 1].set_title(f'x = {x0}에서의 몫의 법칙 분해')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_ylabel('값')
    
    for bar, val in zip(bars, values):
        height = bar.get_height()
        axes[1, 1].text(bar.get_x() + bar.get_width()/2., height + 0.1 if height >= 0 else height - 0.3,
                        f'{val:.2f}', ha='center', va='bottom' if height >= 0 else 'top')
    
    plt.tight_layout()
    plt.show()

quotient_rule_demo = demonstrate_quotient_rule()

# 3. 연쇄법칙 (Chain Rule)
print("\n3. 연쇄법칙 (Chain Rule)")

def demonstrate_chain_rule():
    """연쇄법칙 시연과 다양한 예시"""
    
    print("연쇄법칙: d/dx[f(g(x))] = f'(g(x)) · g'(x)")
    
    # 예시 1: 기본 합성함수
    print("\n예시 1: y = (x² + 1)³")
    
    def outer_function(u):
        return u**3
    
    def inner_function(x):
        return x**2 + 1
    
    def outer_derivative(u):
        return 3 * u**2
    
    def inner_derivative(x):
        return 2 * x
    
    def composite_function(x):
        return outer_function(inner_function(x))
    
    # 수치적 검증
    test_points = [0, 1, 2, -1]
    
    print("\n수치적 검증:")
    print("x\t\t직접미분\t\t연쇄법칙\t\t오차")
    print("-" * 60)
    
    for x in test_points:
        # 직접 미분 (수치적)
        direct_derivative = NumericalDerivative.central_difference(composite_function, x)
        
        # 연쇄법칙
        u = inner_function(x)
        chain_rule_result = outer_derivative(u) * inner_derivative(x)
        
        error = abs(direct_derivative - chain_rule_result)
        
        print(f"{x:.3f}\t\t{direct_derivative:.6f}\t{chain_rule_result:.6f}\t{error:.2e}")
    
    # 예시 2: 더 복잡한 합성
    print("\n예시 2: y = sin(e^(x²))")
    
    def complex_composite(x):
        return np.sin(np.exp(x**2))
    
    def complex_chain_derivative(x):
        # 안에서 바깥으로: u₁ = x², u₂ = e^u₁, y = sin(u₂)
        u1 = x**2
        u2 = np.exp(u1)
        
        # 도함수들
        du1_dx = 2*x
        du2_du1 = np.exp(u1)
        dy_du2 = np.cos(u2)
        
        return dy_du2 * du2_du1 * du1_dx
    
    print("\n복잡한 합성함수 검증:")
    for x in [0.5, 1.0, 1.5]:
        direct = NumericalDerivative.central_difference(complex_composite, x)
        chain = complex_chain_derivative(x)
        error = abs(direct - chain)
        
        print(f"x = {x}: 직접 = {direct:.6f}, 연쇄법칙 = {chain:.6f}, 오차 = {error:.2e}")
    
    # 시각화
    x_range = np.linspace(-2, 2, 1000)
    
    # 예시 1 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # 내부 함수
    inner_vals = inner_function(x_range)
    axes[0, 0].plot(x_range, inner_vals, 'b-', linewidth=2, label='u = x² + 1')
    axes[0, 0].set_title('내부 함수 u(x)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_xlabel('x')
    axes[0, 0].set_ylabel('u')
    
    # 외부 함수 (u에 대한 함수로)
    u_range = np.linspace(1, 9, 1000)  # x² + 1의 범위
    outer_vals = outer_function(u_range)
    axes[0, 1].plot(u_range, outer_vals, 'r-', linewidth=2, label='y = u³')
    axes[0, 1].set_title('외부 함수 f(u)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_xlabel('u')
    axes[0, 1].set_ylabel('y')
    
    # 합성 함수
    composite_vals = composite_function(x_range)
    axes[0, 2].plot(x_range, composite_vals, 'g-', linewidth=2, label='y = (x² + 1)³')
    axes[0, 2].set_title('합성 함수 f(g(x))')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    axes[0, 2].set_xlabel('x')
    axes[0, 2].set_ylabel('y')
    
    # 도함수들
    inner_derivative_vals = inner_derivative(x_range)
    axes[1, 0].plot(x_range, inner_derivative_vals, 'b--', linewidth=2, label="u'(x) = 2x")
    axes[1, 0].set_title('내부 함수의 도함수')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_xlabel('x')
    axes[1, 0].set_ylabel("u'(x)")
    
    # 외부 함수의 도함수 (합성점에서 계산)
    outer_derivative_at_inner = outer_derivative(inner_vals)
    axes[1, 1].plot(x_range, outer_derivative_at_inner, 'r--', linewidth=2, label="f'(u(x)) = 3u²")
    axes[1, 1].set_title('외부 함수의 도함수 (합성점에서)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_xlabel('x')
    axes[1, 1].set_ylabel("f'(u(x))")
    
    # 연쇄법칙 결과
    chain_result = outer_derivative_at_inner * inner_derivative_vals
    direct_derivative_vals = [NumericalDerivative.central_difference(composite_function, x) 
                             for x in x_range[::10]]  # 계산 시간 단축
    x_sparse = x_range[::10]
    
    axes[1, 2].plot(x_range, chain_result, 'g-', linewidth=2, label='연쇄법칙')
    axes[1, 2].plot(x_sparse, direct_derivative_vals, 'ko', markersize=4, alpha=0.7, label='수치미분')
    axes[1, 2].set_title('최종 도함수')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    axes[1, 2].set_xlabel('x')
    axes[1, 2].set_ylabel("(f∘g)'(x)")
    
    plt.tight_layout()
    plt.show()
    
    # 심볼릭 계산으로 확인
    x_sym = sp.Symbol('x')
    composite_sym = (x_sym**2 + 1)**3
    derivative_sym = sp.diff(composite_sym, x_sym)
    expanded = sp.expand(derivative_sym)
    
    print(f"\n심볼릭 계산 확인:")
    print(f"y = (x² + 1)³")
    print(f"dy/dx = {derivative_sym}")
    print(f"전개하면 = {expanded}")

chain_rule_demo = demonstrate_chain_rule()

# 4. 음함수 미분법 (Implicit Differentiation)
print("\n4. 음함수 미분법 (Implicit Differentiation)")

def demonstrate_implicit_differentiation():
    """음함수 미분법 시연"""
    
    print("음함수 미분법: F(x,y) = 0에서 dy/dx 구하기")
    
    # 예시 1: 원의 방정식
    print("\n예시 1: x² + y² = 25 (반지름 5인 원)")
    
    def implicit_circle_derivative(x, y):
        # x² + y² = 25를 x에 대해 미분
        # 2x + 2y(dy/dx) = 0
        # dy/dx = -x/y
        if abs(y) > 1e-10:
            return -x / y
        else:
            return float('inf') if x != 0 else float('nan')
    
    # 원 위의 점들에서 검증
    r = 5
    angles = np.linspace(0, 2*np.pi, 8, endpoint=False)
    
    print("\n원 위의 점에서 기울기 검증:")
    print("점(x,y)\t\t\t음함수미분\t\t매개변수미분")
    print("-" * 60)
    
    for angle in angles:
        x = r * np.cos(angle)
        y = r * np.sin(angle)
        
        # 음함수 미분
        implicit_slope = implicit_circle_derivative(x, y)
        
        # 매개변수 미분으로 검증 (x = r*cos(t), y = r*sin(t))
        # dy/dx = (dy/dt) / (dx/dt) = (r*cos(t)) / (-r*sin(t)) = -cos(t)/sin(t) = -x/y
        if abs(y) > 1e-10:
            parametric_slope = -x / y
        else:
            parametric_slope = float('inf')
        
        print(f"({x:.2f}, {y:.2f})\t\t{implicit_slope:.3f}\t\t{parametric_slope:.3f}")
    
    # 예시 2: 더 복잡한 음함수
    print("\n예시 2: x³ + y³ = 3xy (Folium of Descartes)")
    
    # 심볼릭으로 음함수 미분
    x_sym, y_sym = sp.symbols('x y')
    equation = x_sym**3 + y_sym**3 - 3*x_sym*y_sym
    
    # 음함수 미분: F_x + F_y * dy/dx = 0에서 dy/dx = -F_x / F_y
    F_x = sp.diff(equation, x_sym)
    F_y = sp.diff(equation, y_sym)
    dy_dx = -F_x / F_y
    dy_dx_simplified = sp.simplify(dy_dx)
    
    print(f"방정식: {equation} = 0")
    print(f"∂F/∂x = {F_x}")
    print(f"∂F/∂y = {F_y}")
    print(f"dy/dx = -F_x/F_y = {dy_dx_simplified}")
    
    # 시각화
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # 원과 그 접선들
    theta = np.linspace(0, 2*np.pi, 1000)
    x_circle = r * np.cos(theta)
    y_circle = r * np.sin(theta)
    
    axes[0].plot(x_circle, y_circle, 'b-', linewidth=2, label='x² + y² = 25')
    
    # 몇 개 점에서 접선 그리기
    sample_angles = np.linspace(0, 2*np.pi, 8, endpoint=False)
    for angle in sample_angles:
        x_pt = r * np.cos(angle)
        y_pt = r * np.sin(angle)
        slope = implicit_circle_derivative(x_pt, y_pt)
        
        if abs(slope) < 10:  # 기울기가 너무 크지 않은 경우만
            x_tangent = np.linspace(x_pt - 1, x_pt + 1, 100)
            y_tangent = y_pt + slope * (x_tangent - x_pt)
            axes[0].plot(x_tangent, y_tangent, 'r--', alpha=0.6, linewidth=1)
        
        axes[0].plot(x_pt, y_pt, 'ro', markersize=6)
    
    axes[0].set_title('원과 접선들')
    axes[0].set_xlim(-7, 7)
    axes[0].set_ylim(-7, 7)
    axes[0].set_aspect('equal')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    
    # Folium of Descartes (매개변수로 그리기)
    t = np.linspace(-10, 10, 1000)
    # 매개변수 표현: x = 3t/(1+t³), y = 3t²/(1+t³)
    denominator = 1 + t**3
    # t³ = -1인 점들 제외
    valid_indices = np.abs(denominator) > 1e-10
    t_valid = t[valid_indices]
    denominator_valid = denominator[valid_indices]
    
    x_folium = 3 * t_valid / denominator_valid
    y_folium = 3 * t_valid**2 / denominator_valid
    
    # 범위 제한
    plot_mask = (np.abs(x_folium) < 5) & (np.abs(y_folium) < 5)
    x_folium = x_folium[plot_mask]
    y_folium = y_folium[plot_mask]
    
    axes[1].plot(x_folium, y_folium, 'purple', linewidth=2, label='x³ + y³ = 3xy')
    axes[1].set_title('Folium of Descartes')
    axes[1].set_xlim(-1, 4)
    axes[1].set_ylim(-1, 4)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    axes[1].set_aspect('equal')
    
    # 기울기 필드 시각화
    x_grid = np.linspace(-6, 6, 20)
    y_grid = np.linspace(-6, 6, 20)
    X, Y = np.meshgrid(x_grid, y_grid)
    
    # 원에서의 기울기 필드
    DY_DX = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            x_val, y_val = X[i,j], Y[i,j]
            if abs(y_val) > 1e-3:  # y가 0이 아닌 경우
                DY_DX[i,j] = -x_val / y_val
            else:
                DY_DX[i,j] = 0
    
    # 크기 제한
    DY_DX = np.clip(DY_DX, -5, 5)
    
    axes[2].quiver(X, Y, np.ones_like(DY_DX), DY_DX, DY_DX, 
                  scale=30, cmap='viridis', alpha=0.7)
    axes[2].plot(x_circle, y_circle, 'b-', linewidth=2, label='x² + y² = 25')
    axes[2].set_title('기울기 필드 (dy/dx = -x/y)')
    axes[2].set_xlim(-6, 6)
    axes[2].set_ylim(-6, 6)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()
    axes[2].set_aspect('equal')
    
    plt.tight_layout()
    plt.show()

implicit_demo = demonstrate_implicit_differentiation()

# 5. 매개변수 미분법 (Parametric Differentiation)
print("\n5. 매개변수 미분법 (Parametric Differentiation)")

def demonstrate_parametric_differentiation():
    """매개변수 미분법 시연"""
    
    print("매개변수 미분법: x = f(t), y = g(t)일 때 dy/dx = (dy/dt) / (dx/dt)")
    
    # 예시 1: 원의 매개변수 표현
    print("\n예시 1: 원 - x = r*cos(t), y = r*sin(t)")
    
    r = 3
    
    def x_func(t):
        return r * np.cos(t)
    
    def y_func(t):
        return r * np.sin(t)
    
    def dx_dt(t):
        return -r * np.sin(t)
    
    def dy_dt(t):
        return r * np.cos(t)
    
    def parametric_derivative(t):
        dx_dt_val = dx_dt(t)
        if abs(dx_dt_val) > 1e-10:
            return dy_dt(t) / dx_dt_val
        else:
            return float('inf')
    
    # 검증
    test_t_values = [0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi]
    
    print("\n매개변수 미분 검증:")
    print("t\t\tx(t)\t\ty(t)\t\tdy/dx")
    print("-" * 50)
    
    for t in test_t_values:
        x_val = x_func(t)
        y_val = y_func(t)
        slope = parametric_derivative(t)
        
        print(f"{t:.3f}\t\t{x_val:.3f}\t\t{y_val:.3f}\t\t{slope:.3f}")
    
    # 예시 2: 사이클로이드
    print("\n예시 2: 사이클로이드 - x = r(t - sin(t)), y = r(1 - cos(t))")
    
    def cycloid_x(t):
        return r * (t - np.sin(t))
    
    def cycloid_y(t):
        return r * (1 - np.cos(t))
    
    def cycloid_dx_dt(t):
        return r * (1 - np.cos(t))
    
    def cycloid_dy_dt(t):
        return r * np.sin(t)
    
    def cycloid_derivative(t):
        dx_dt_val = cycloid_dx_dt(t)
        if abs(dx_dt_val) > 1e-10:
            return cycloid_dy_dt(t) / dx_dt_val
        else:
            return float('inf')
    
    # 2차 도함수도 계산
    def cycloid_second_derivative(t):
        # d²y/dx² = d/dt(dy/dx) / (dx/dt)
        # 수치적으로 계산
        h = 1e-6
        dy_dx_plus = cycloid_derivative(t + h)
        dy_dx_minus = cycloid_derivative(t - h)
        d2y_dx2_numerator = (dy_dx_plus - dy_dx_minus) / (2 * h)
        
        dx_dt_val = cycloid_dx_dt(t)
        if abs(dx_dt_val) > 1e-10:
            return d2y_dx2_numerator / dx_dt_val
        else:
            return float('inf')
    
    # 시각화
    t_range = np.linspace(0, 4*np.pi, 1000)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 원 (매개변수)
    x_circle = x_func(t_range)
    y_circle = y_func(t_range)
    
    axes[0, 0].plot(x_circle, y_circle, 'b-', linewidth=2, label='원')
    
    # 원 위의 몇 점에서 접선
    sample_t = np.linspace(0, 2*np.pi, 8, endpoint=False)
    for t in sample_t:
        x_pt = x_func(t)
        y_pt = y_func(t)
        slope = parametric_derivative(t)
        
        if abs(slope) < 10:
            x_tangent = np.linspace(x_pt - 0.5, x_pt + 0.5, 100)
            y_tangent = y_pt + slope * (x_tangent - x_pt)
            axes[0, 0].plot(x_tangent, y_tangent, 'r--', alpha=0.6, linewidth=1)
        
        axes[0, 0].plot(x_pt, y_pt, 'ro', markersize=6)
        axes[0, 0].annotate(f't={t:.2f}', (x_pt, y_pt), xytext=(5, 5), 
                          textcoords='offset points', fontsize=8)
    
    axes[0, 0].set_title('원 (매개변수 표현)')
    axes[0, 0].set_aspect('equal')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    # 사이클로이드
    x_cycloid = cycloid_x(t_range)
    y_cycloid = cycloid_y(t_range)
    
    axes[0, 1].plot(x_cycloid, y_cycloid, 'purple', linewidth=2, label='사이클로이드')
    
    # 사이클로이드의 몇 점에서 접선
    sample_t_cyc = np.linspace(0.5, 4*np.pi - 0.5, 6)
    for t in sample_t_cyc:
        x_pt = cycloid_x(t)
        y_pt = cycloid_y(t)
        slope = cycloid_derivative(t)
        
        if abs(slope) < 10:
            x_tangent = np.linspace(x_pt - 1, x_pt + 1, 100)
            y_tangent = y_pt + slope * (x_tangent - x_pt)
            axes[0, 1].plot(x_tangent, y_tangent, 'g--', alpha=0.6, linewidth=1)
        
        axes[0, 1].plot(x_pt, y_pt, 'go', markersize=6)
    
    axes[0, 1].set_title('사이클로이드')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    
    # dy/dx vs t (원)
    t_plot = np.linspace(0, 2*np.pi, 1000)
    dy_dx_circle = [parametric_derivative(t) for t in t_plot]
    dy_dx_circle = np.clip(dy_dx_circle, -10, 10)  # 클리핑
    
    axes[0, 2].plot(t_plot, dy_dx_circle, 'b-', linewidth=2, label='원의 dy/dx')
    axes[0, 2].set_title('원: dy/dx vs t')
    axes[0, 2].set_xlabel('t')
    axes[0, 2].set_ylabel('dy/dx')
    axes[0, 2].grid(True, alpha=0.3)
    axes[0, 2].legend()
    
    # dx/dt와 dy/dt (사이클로이드)
    dx_dt_vals = cycloid_dx_dt(t_range)
    dy_dt_vals = cycloid_dy_dt(t_range)
    
    axes[1, 0].plot(t_range, dx_dt_vals, 'r-', linewidth=2, label='dx/dt')
    axes[1, 0].plot(t_range, dy_dt_vals, 'b-', linewidth=2, label='dy/dt')
    axes[1, 0].set_title('사이클로이드: 매개변수 도함수들')
    axes[1, 0].set_xlabel('t')
    axes[1, 0].set_ylabel('도함수값')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # dy/dx (사이클로이드)
    t_plot_cyc = np.linspace(0.1, 4*np.pi - 0.1, 1000)  # 특이점 제외
    dy_dx_cycloid = [cycloid_derivative(t) for t in t_plot_cyc]
    dy_dx_cycloid = np.clip(dy_dx_cycloid, -10, 10)
    
    axes[1, 1].plot(t_plot_cyc, dy_dx_cycloid, 'purple', linewidth=2, label='사이클로이드 dy/dx')
    axes[1, 1].set_title('사이클로이드: dy/dx vs t')
    axes[1, 1].set_xlabel('t')
    axes[1, 1].set_ylabel('dy/dx')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()
    
    # 곡률 분석 (d²y/dx²)
    d2y_dx2_cycloid = [cycloid_second_derivative(t) for t in t_plot_cyc]
    d2y_dx2_cycloid = np.clip(d2y_dx2_cycloid, -5, 5)
    
    axes[1, 2].plot(t_plot_cyc, d2y_dx2_cycloid, 'orange', linewidth=2, label='d²y/dx²')
    axes[1, 2].set_title('사이클로이드: 곡률 (d²y/dx²)')
    axes[1, 2].set_xlabel('t')
    axes[1, 2].set_ylabel('d²y/dx²')
    axes[1, 2].grid(True, alpha=0.3)
    axes[1, 2].legend()
    
    plt.tight_layout()
    plt.show()
    
    # 특별한 점들 분석
    print("\n사이클로이드의 특별한 점들:")
    special_t = [0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi]
    
    for t in special_t:
        x_val = cycloid_x(t)
        y_val = cycloid_y(t)
        dx_dt_val = cycloid_dx_dt(t)
        dy_dt_val = cycloid_dy_dt(t)
        
        if abs(dx_dt_val) > 1e-10:
            slope = dy_dt_val / dx_dt_val
            print(f"t = {t:.3f}: ({x_val:.2f}, {y_val:.2f}), dy/dx = {slope:.3f}")
        else:
            print(f"t = {t:.3f}: ({x_val:.2f}, {y_val:.2f}), 수직 접선")

parametric_demo = demonstrate_parametric_differentiation()

# 6. 로그 미분법 (Logarithmic Differentiation)
print("\n6. 로그 미분법 (Logarithmic Differentiation)")

def demonstrate_logarithmic_differentiation():
    """로그 미분법 시연"""
    
    print("로그 미분법: 복잡한 곱, 몫, 지수함수의 미분에 유용")
    
    # 예시 1: x^x
    print("\n예시 1: y = x^x (x > 0)")
    
    def x_to_x(x):
        return x**x
    
    def x_to_x_derivative_logarithmic(x):
        # ln(y) = x*ln(x)
        # (1/y) * dy/dx = ln(x) + x*(1/x) = ln(x) + 1
        # dy/dx = y * (ln(x) + 1) = x^x * (ln(x) + 1)
        return x**x * (np.log(x) + 1)
    
    # 수치적 검증
    test_points = [0.5, 1, 2, np.e]
    
    print("\n수치적 검증:")
    print("x\t\t수치미분\t\t로그미분법\t\t오차")
    print("-" * 60)
    
    for x in test_points:
        if x > 0:
            numerical = NumericalDerivative.central_difference(x_to_x, x)
            logarithmic = x_to_x_derivative_logarithmic(x)
            error = abs(numerical - logarithmic)
            
            print(f"{x:.3f}\t\t{numerical:.6f}\t{logarithmic:.6f}\t{error:.2e}")
    
    # 예시 2: (x^2 + 1)^x
    print("\n예시 2: y = (x² + 1)^x")
    
    def complex_power(x):
        return (x**2 + 1)**x
    
    def complex_power_derivative(x):
        # ln(y) = x * ln(x² + 1)
        # (1/y) * dy/dx = ln(x² + 1) + x * (2x)/(x² + 1)
        # dy/dx = (x² + 1)^x * [ln(x² + 1) + 2x²/(x² + 1)]
        base = x**2 + 1
        return base**x * (np.log(base) + 2*x**2/base)
    
    print("\n복잡한 지수함수 검증:")
    for x in [0.5, 1, 1.5, 2]:
        numerical = NumericalDerivative.central_difference(complex_power, x)
        logarithmic = complex_power_derivative(x)
        error = abs(numerical - logarithmic)
        
        print(f"x = {x}: 수치 = {numerical:.6f}, 로그법 = {logarithmic:.6f}, 오차 = {error:.2e}")
    
    # 심볼릭 확인
    x_sym = sp.Symbol('x', positive=True)
    
    # x^x의 미분
    y1 = x_sym**x_sym
    dy1_dx = sp.diff(y1, x_sym)
    
    # (x^2 + 1)^x의 미분
    y2 = (x_sym**2 + 1)**x_sym
    dy2_dx = sp.diff(y2, x_sym)
    
    print(f"\n심볼릭 계산 확인:")
    print(f"d/dx[x^x] = {dy1_dx}")
    print(f"d/dx[(x² + 1)^x] = {sp.simplify(dy2_dx)}")
    
    # 시각화
    x_range = np.linspace(0.1, 3, 1000)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # x^x와 그 도함수
    y1_vals = x_to_x(x_range)
    dy1_vals = x_to_x_derivative_logarithmic(x_range)
    
    axes[0, 0].plot(x_range, y1_vals, 'b-', linewidth=2, label='y = x^x')
    axes[0, 0].set_title('함수 y = x^x')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_xlabel('x')
    axes[0, 0].set_ylabel('y')
    
    axes[0, 1].plot(x_range, dy1_vals, 'r-', linewidth=2, label="y' = x^x(ln(x) + 1)")
    axes[0, 1].set_title('도함수 y\' = x^x(ln(x) + 1)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_xlabel('x')
    axes[0, 1].set_ylabel("y'")
    
    # (x^2 + 1)^x와 그 도함수
    y2_vals = complex_power(x_range)
    dy2_vals = complex_power_derivative(x_range)
    
    axes[1, 0].plot(x_range, y2_vals, 'purple', linewidth=2, label='y = (x² + 1)^x')
    axes[1, 0].set_title('함수 y = (x² + 1)^x')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_xlabel('x')
    axes[1, 0].set_ylabel('y')
    
    axes[1, 1].plot(x_range, dy2_vals, 'orange', linewidth=2, label="y'")
    axes[1, 1].set_title('도함수 (로그 미분법)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_xlabel('x')
    axes[1, 1].set_ylabel("y'")
    
    plt.tight_layout()
    plt.show()
    
    # 로그 미분법의 단계별 설명
    print("\n로그 미분법 단계별 과정 (y = x^x):")
    print("1단계: y = x^x")
    print("2단계: ln(y) = ln(x^x) = x·ln(x)")
    print("3단계: d/dx[ln(y)] = d/dx[x·ln(x)]")
    print("4단계: (1/y)·dy/dx = 1·ln(x) + x·(1/x) = ln(x) + 1")
    print("5단계: dy/dx = y·(ln(x) + 1) = x^x·(ln(x) + 1)")

logarithmic_demo = demonstrate_logarithmic_differentiation()

# 7. 종합 정리 및 응용
print("\n7. 종합 정리 및 응용")

def comprehensive_differentiation_examples():
    """다양한 미분 기법들을 종합한 복잡한 예시들"""
    
    print("복잡한 함수들의 미분 - 모든 기법 동원")
    
    # 예시들
    examples = [
        {
            'name': '곱의 법칙 + 연쇄법칙',
            'function': 'x² · sin(x³)',
            'symbolic': lambda x: x**2 * sp.sin(x**3),
            'numerical': lambda x: x**2 * np.sin(x**3)
        },
        {
            'name': '몫의 법칙 + 연쇄법칙',
            'function': 'e^x / (x² + 1)',
            'symbolic': lambda x: sp.exp(x) / (x**2 + 1),
            'numerical': lambda x: np.exp(x) / (x**2 + 1)
        },
        {
            'name': '복합 연쇄법칙',
            'function': 'sin(cos(e^x))',
            'symbolic': lambda x: sp.sin(sp.cos(sp.exp(x))),
            'numerical': lambda x: np.sin(np.cos(np.exp(x)))
        }
    ]
    
    x_sym = sp.Symbol('x')
    
    print("\n심볼릭 미분 결과:")
    print("=" * 60)
    
    derivatives = []
    
    for example in examples:
        print(f"\n함수: {example['function']}")
        print(f"유형: {example['name']}")
        
        # 심볼릭 미분
        symbolic_func = example['symbolic'](x_sym)
        symbolic_derivative = sp.diff(symbolic_func, x_sym)
        simplified = sp.simplify(symbolic_derivative)
        
        print(f"도함수: {symbolic_derivative}")
        if str(simplified) != str(symbolic_derivative):
            print(f"간단히: {simplified}")
        
        derivatives.append({
            'name': example['name'],
            'function': example['numerical'],
            'derivative_expr': simplified,
            'derivative_func': sp.lambdify(x_sym, simplified, 'numpy')
        })
    
    # 수치적 검증
    print(f"\n수치적 검증:")
    print("함수\t\t\tx\t수치미분\t\t심볼릭\t\t오차")
    print("-" * 80)
    
    test_x = [0.5, 1.0, 1.5]
    
    for deriv_info in derivatives:
        for x_val in test_x:
            try:
                numerical = NumericalDerivative.central_difference(deriv_info['function'], x_val)
                symbolic = deriv_info['derivative_func'](x_val)
                error = abs(numerical - symbolic)
                
                print(f"{deriv_info['name']:<20}\t{x_val}\t{numerical:.6f}\t{symbolic:.6f}\t{error:.2e}")
            except:
                print(f"{deriv_info['name']:<20}\t{x_val}\t계산 오류")
    
    # 시각화
    x_range = np.linspace(0.1, 2, 1000)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    for i, deriv_info in enumerate(derivatives):
        try:
            # 원함수
            y_vals = deriv_info['function'](x_range)
            axes[0, i].plot(x_range, y_vals, 'b-', linewidth=2, 
                           label=f"{deriv_info['name']}")
            axes[0, i].set_title(f'원함수')
            axes[0, i].legend()
            axes[0, i].grid(True, alpha=0.3)
            axes[0, i].set_xlabel('x')
            axes[0, i].set_ylabel('y')
            
            # 도함수
            dy_vals = deriv_info['derivative_func'](x_range)
            axes[1, i].plot(x_range, dy_vals, 'r-', linewidth=2, 
                           label="도함수")
            axes[1, i].set_title(f'도함수')
            axes[1, i].legend()
            axes[1, i].grid(True, alpha=0.3)
            axes[1, i].set_xlabel('x')
            axes[1, i].set_ylabel("y'")
            
        except Exception as e:
            axes[0, i].text(0.5, 0.5, f'계산 오류:\n{str(e)}', 
                           transform=axes[0, i].transAxes, ha='center', va='center')
            axes[1, i].text(0.5, 0.5, f'계산 오류:\n{str(e)}', 
                           transform=axes[1, i].transAxes, ha='center', va='center')
    
    plt.tight_layout()
    plt.show()

comprehensive_demo = comprehensive_differentiation_examples()

# 8. 종합 정리
print("\n8. 종합 정리")

def summarize_day9():
    """Day 9 학습 내용 종합 정리"""
    
    summary = {
        '핵심 미분 법칙': [
            '곱의 법칙: (fg)\' = f\'g + fg\'',
            '몫의 법칙: (f/g)\' = (f\'g - fg\')/g²',
            '연쇄법칙: (f∘g)\' = f\'(g) · g\'',
            '멱법칙: [u^n]\' = nu^(n-1)u\'',
            '로그 미분법: 복잡한 지수함수'
        ],
        '특수 기법': [
            '음함수 미분: F(x,y)=0에서 dy/dx',
            '매개변수 미분: dy/dx = (dy/dt)/(dx/dt)',
            '고차 도함수: 라이프니츠 공식',
            '역함수 미분: (f^(-1))\' = 1/f\'(f^(-1))',
            '변분법 기초'
        ],
        '실무 응용': [
            '신경망 역전파의 수학적 기초',
            '물리학 관련변화율 문제',
            '경제학 탄력성 계산',
            '최적화 문제의 제약조건',
            '자동 미분 시스템의 원리'
        ],
        '계산 도구': [
            'SymPy 심볼릭 미분',
            '수치적 검증 방법',
            '복합함수 분해 전략',
            '오차 분석 기법',
            '시각화를 통한 이해'
        ]
    }
    
    print("=== Day 9 학습 완료 요약 ===")
    
    for category, items in summary.items():
        print(f"\n📌 {category}:")
        for i, item in enumerate(items, 1):
            print(f"   {i}. {item}")
    
    print(f"\n✅ 완료된 실습:")
    print(f"   • 곱의 법칙 시연 및 성분 분해 분석")
    print(f"   • 몫의 법칙 검증 및 특이점 처리")
    print(f"   • 연쇄법칙 다단계 합성함수 미분")
    print(f"   • 음함수 미분법 기하학적 해석")
    print(f"   • 매개변수 미분법 곡선 분석")
    print(f"   • 로그 미분법 복잡한 지수함수")
    print(f"   • 종합 예시를 통한 기법 통합")
    
    print(f"\n🚀 다음 학습 목표 (Day 10):")
    print(f"   편미분과 그래디언트를 통해 다변수 함수의 세계로 확장합니다!")
    
    # 마스터한 함수 유형들
    mastered_types = [
        "다항함수", "지수함수", "로그함수", "삼각함수",
        "합성함수", "곱함수", "몫함수", "음함수", 
        "매개변수함수", "지수가 함수인 함수"
    ]
    
    print(f"\n🎯 마스터한 함수 유형: {', '.join(mastered_types)}")

summarize_day9()

print("\n=== Day 9 실습 완료! ===")
print("모든 중요한 미분 법칙과 테크닉을 완벽하게 마스터했습니다!")
print("이제 어떤 복잡한 함수라도 체계적으로 미분할 수 있습니다.")
print("내일은 다변수 함수의 편미분과 그래디언트를 배워보겠습니다!")

# 과제
print("\n=== 과제 ===")
print("1. y = x²·e^(sin(x))의 도함수를 단계별로 구해보세요")
print("2. x² + xy + y² = 3에서 dy/dx를 구하고 (1,1)에서의 접선의 기울기를 구하세요")
print("3. x = t³ - 3t, y = t² - 1로 표현된 곡선에서 t=2일 때의 접선의 방정식을 구하세요")