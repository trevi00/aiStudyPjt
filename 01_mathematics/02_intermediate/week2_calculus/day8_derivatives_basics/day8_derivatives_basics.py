# Day 8: 미분의 기초
# 날짜: 2025-01-17
# 목표: 미분의 개념을 이해하고 수치적/심볼릭 미분을 구현하며 시각화하기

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

print("=== Day 8: 미분의 기초 실습 ===")

# 1. 극한과 도함수의 정의
print("\n1. 극한과 도함수의 정의")

def demonstrate_limit_definition():
    """극한 정의를 이용한 도함수 계산 시연"""
    
    def f(x):
        return x**2  # f(x) = x²
    
    x0 = 2  # 점 x = 2에서의 도함수
    h_values = [1, 0.1, 0.01, 0.001, 0.0001, 0.00001]
    
    print(f"함수 f(x) = x²의 x = {x0}에서의 도함수를 극한으로 계산:")
    print("f'(x) = lim(h→0) [f(x+h) - f(x)] / h")
    print("\nh 값\t\t차분근사\t\t참값과의 차이")
    print("-" * 50)
    
    true_derivative = 2 * x0  # f'(x) = 2x이므로 x=2에서 f'(2) = 4
    
    approximations = []
    errors = []
    
    for h in h_values:
        approx = (f(x0 + h) - f(x0)) / h
        error = abs(approx - true_derivative)
        
        approximations.append(approx)
        errors.append(error)
        
        print(f"{h}\t\t{approx:.6f}\t\t{error:.6f}")
    
    print(f"\n참값 f'({x0}) = {true_derivative}")
    
    # 시각화
    plt.figure(figsize=(12, 5))
    
    # 함수와 할선들
    plt.subplot(1, 2, 1)
    x = np.linspace(x0 - 1, x0 + 1, 100)
    y = f(x)
    
    plt.plot(x, y, 'b-', linewidth=2, label='f(x) = x²')
    plt.plot(x0, f(x0), 'ro', markersize=8, label=f'점 ({x0}, {f(x0)})')
    
    # 여러 h 값에 대한 할선들
    colors = ['red', 'orange', 'green', 'purple']
    for i, h in enumerate([1, 0.1, 0.01, 0.001]):
        slope = (f(x0 + h) - f(x0)) / h
        secant_x = np.array([x0, x0 + h])
        secant_y = np.array([f(x0), f(x0 + h)])
        
        plt.plot(secant_x, secant_y, '--', color=colors[i % len(colors)], 
                alpha=0.7, label=f'할선 (h={h})')
    
    # 접선 (참값)
    tangent_x = np.linspace(x0 - 0.5, x0 + 0.5, 100)
    tangent_y = f(x0) + true_derivative * (tangent_x - x0)
    plt.plot(tangent_x, tangent_y, 'k-', linewidth=3, alpha=0.8, label='접선')
    
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.title('할선에서 접선으로의 극한')
    plt.xlabel('x')
    plt.ylabel('y')
    
    # 수렴 과정
    plt.subplot(1, 2, 2)
    plt.semilogx(h_values, approximations, 'bo-', label='차분 근사')
    plt.axhline(y=true_derivative, color='r', linestyle='--', linewidth=2, label='참값')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.title('h → 0일 때의 수렴')
    plt.xlabel('h')
    plt.ylabel("f'(x) 근사값")
    plt.gca().invert_xaxis()
    
    plt.tight_layout()
    plt.show()
    
    return approximations, errors

limit_demo_results = demonstrate_limit_definition()

# 2. 다양한 수치 미분 방법 비교
print("\n2. 다양한 수치 미분 방법 비교")

def compare_numerical_methods():
    """여러 수치 미분 방법의 정확도 비교"""
    
    def test_function(x):
        return np.sin(x) * np.exp(-x/2)  # 복잡한 함수
    
    def true_derivative(x):
        return np.cos(x) * np.exp(-x/2) - 0.5 * np.sin(x) * np.exp(-x/2)
    
    x0 = 1.0
    h_values = np.logspace(-8, -1, 15)  # 10^-8부터 10^-1까지
    
    print(f"테스트 함수: f(x) = sin(x) * exp(-x/2)")
    print(f"계산 점: x = {x0}")
    print(f"참값: f'({x0}) = {true_derivative(x0):.8f}")
    
    forward_errors = []
    backward_errors = []
    central_errors = []
    five_point_errors = []
    
    for h in h_values:
        true_val = true_derivative(x0)
        
        forward = NumericalDerivative.forward_difference(test_function, x0, h)
        backward = NumericalDerivative.backward_difference(test_function, x0, h)
        central = NumericalDerivative.central_difference(test_function, x0, h)
        five_point = NumericalDerivative.five_point_formula(test_function, x0, h)
        
        forward_errors.append(abs(forward - true_val))
        backward_errors.append(abs(backward - true_val))
        central_errors.append(abs(central - true_val))
        five_point_errors.append(abs(five_point - true_val))
    
    # 시각화
    plt.figure(figsize=(12, 8))
    
    plt.loglog(h_values, forward_errors, 'b-o', label='전진 차분 O(h)')
    plt.loglog(h_values, backward_errors, 'r-s', label='후진 차분 O(h)')
    plt.loglog(h_values, central_errors, 'g-^', label='중앙 차분 O(h²)')
    plt.loglog(h_values, five_point_errors, 'm-d', label='5점 공식 O(h⁴)')
    
    # 이론적 기울기 표시
    plt.loglog(h_values, h_values, 'k:', alpha=0.5, label='O(h)')
    plt.loglog(h_values, h_values**2, 'k--', alpha=0.5, label='O(h²)')
    plt.loglog(h_values, h_values**4, 'k-.', alpha=0.5, label='O(h⁴)')
    
    plt.xlabel('h (단계 크기)')
    plt.ylabel('절대 오차')
    plt.title('수치 미분 방법들의 정확도 비교')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    
    # 최적 h 값 찾기
    min_central_idx = np.argmin(central_errors)
    optimal_h = h_values[min_central_idx]
    min_error = central_errors[min_central_idx]
    
    print(f"\n중앙 차분법의 최적 h: {optimal_h:.2e}")
    print(f"최소 오차: {min_error:.2e}")
    
    return h_values, [forward_errors, backward_errors, central_errors, five_point_errors]

method_comparison = compare_numerical_methods()

# 3. 기본 함수들의 도함수 확인
print("\n3. 기본 함수들의 도함수 확인")

def verify_basic_derivatives():
    """기본 함수들의 도함수를 수치적으로 확인"""
    
    # 테스트할 함수들과 그들의 도함수
    test_cases = [
        {
            'name': 'x³',
            'function': lambda x: x**3,
            'derivative': lambda x: 3*x**2,
            'point': 2.0
        },
        {
            'name': 'e^x',
            'function': lambda x: np.exp(x),
            'derivative': lambda x: np.exp(x),
            'point': 1.0
        },
        {
            'name': 'sin(x)',
            'function': lambda x: np.sin(x),
            'derivative': lambda x: np.cos(x),
            'point': np.pi/4
        },
        {
            'name': 'ln(x)',
            'function': lambda x: np.log(x),
            'derivative': lambda x: 1/x,
            'point': 2.0
        },
        {
            'name': '1/x',
            'function': lambda x: 1/x,
            'derivative': lambda x: -1/(x**2),
            'point': 3.0
        }
    ]
    
    print("함수\t\t점\t수치미분\t\t해석해\t\t오차")
    print("-" * 70)
    
    results = []
    
    for case in test_cases:
        f = case['function']
        df_true = case['derivative']
        x = case['point']
        
        # 수치 미분
        df_numerical = NumericalDerivative.central_difference(f, x)
        df_analytical = df_true(x)
        error = abs(df_numerical - df_analytical)
        
        results.append({
            'name': case['name'],
            'numerical': df_numerical,
            'analytical': df_analytical,
            'error': error
        })
        
        print(f"{case['name']:<12}\t{x:.2f}\t{df_numerical:.6f}\t{df_analytical:.6f}\t{error:.2e}")
    
    # 시각화
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, case in enumerate(test_cases):
        if i >= len(axes):
            break
            
        f = case['function']
        df = case['derivative']
        x_point = case['point']
        
        # 함수 영역 설정
        if case['name'] == 'ln(x)' or case['name'] == '1/x':
            x_range = np.linspace(0.1, 5, 1000)
        else:
            x_range = np.linspace(-2, 3, 1000)
        
        try:
            y = f(x_range)
            dy = df(x_range)
            
            axes[i].plot(x_range, y, 'b-', linewidth=2, label=f'f(x) = {case["name"]}')
            
            # 특정 점에서의 접선
            y_point = f(x_point)
            slope = df(x_point)
            tangent_x = np.linspace(x_point - 0.5, x_point + 0.5, 100)
            tangent_y = y_point + slope * (tangent_x - x_point)
            
            axes[i].plot(tangent_x, tangent_y, 'r--', linewidth=2, 
                        label=f"접선 (기울기={slope:.3f})")
            axes[i].plot(x_point, y_point, 'ro', markersize=8)
            
            axes[i].set_title(f"f(x) = {case['name']}")
            axes[i].grid(True, alpha=0.3)
            axes[i].legend()
            axes[i].set_xlabel('x')
            axes[i].set_ylabel('y')
            
        except:
            axes[i].text(0.5, 0.5, f"Error plotting\n{case['name']}", 
                        transform=axes[i].transAxes, ha='center', va='center')
    
    # 마지막 subplot은 정확도 비교
    if len(axes) > len(test_cases):
        names = [r['name'] for r in results]
        errors = [r['error'] for r in results]
        
        axes[-1].semilogy(names, errors, 'go-', markersize=8, linewidth=2)
        axes[-1].set_title('수치 미분 정확도')
        axes[-1].set_ylabel('절대 오차')
        axes[-1].grid(True, alpha=0.3)
        axes[-1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.show()
    
    return results

derivative_verification = verify_basic_derivatives()

# 4. 함수 분석과 임계점 찾기
print("\n4. 함수 분석과 임계점 찾기")

def analyze_function_behavior():
    """함수의 임계점, 극값, 변곡점 분석"""
    
    def test_function(x):
        return x**4 - 4*x**3 + 6*x**2 - 4*x + 1  # (x-1)^4
    
    print("분석할 함수: f(x) = x⁴ - 4x³ + 6x² - 4x + 1")
    
    # 함수 분석기 생성
    analyzer = FunctionAnalyzer(test_function, (-1, 3))
    
    # 임계점 찾기
    critical_points = analyzer.find_critical_points()
    print(f"임계점들: {critical_points}")
    
    # 상세 분석을 위한 시각화
    x = np.linspace(-1, 3, 1000)
    y = [test_function(xi) for xi in x]
    
    # 1차 도함수
    dy = [NumericalDerivative.central_difference(test_function, xi) for xi in x]
    
    # 2차 도함수
    d2y = [NumericalDerivative.second_derivative(test_function, xi) for xi in x]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 원함수
    axes[0, 0].plot(x, y, 'b-', linewidth=2, label='f(x)')
    
    # 임계점 표시
    for cp in critical_points:
        if -1 <= cp <= 3:
            axes[0, 0].plot(cp, test_function(cp), 'ro', markersize=8)
            axes[0, 0].annotate(f'({cp:.2f}, {test_function(cp):.2f})', 
                              xy=(cp, test_function(cp)), xytext=(10, 10),
                              textcoords='offset points')
    
    axes[0, 0].set_title('원함수 f(x)')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    # 1차 도함수
    axes[0, 1].plot(x, dy, 'g-', linewidth=2, label="f'(x)")
    axes[0, 1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    # 임계점에서 수직선
    for cp in critical_points:
        if -1 <= cp <= 3:
            axes[0, 1].axvline(x=cp, color='r', linestyle=':', alpha=0.7)
    
    axes[0, 1].set_title('1차 도함수 f\'(x)')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    
    # 2차 도함수
    axes[1, 0].plot(x, d2y, 'r-', linewidth=2, label="f''(x)")
    axes[1, 0].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    axes[1, 0].set_title('2차 도함수 f\'\'(x)')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()
    
    # 함수 특성 분석
    axes[1, 1].text(0.1, 0.9, '함수 분석 결과:', transform=axes[1, 1].transAxes, 
                   fontsize=12, fontweight='bold')
    
    # 임계점에서의 함수값과 2차 도함수 확인
    analysis_text = []
    for i, cp in enumerate(critical_points):
        if -1 <= cp <= 3:
            f_val = test_function(cp)
            f_second = NumericalDerivative.second_derivative(test_function, cp)
            
            if f_second > 0:
                nature = "극소값"
            elif f_second < 0:
                nature = "극대값"
            else:
                nature = "판별불가"
            
            analysis_text.append(f"x = {cp:.3f}: {nature}")
            analysis_text.append(f"  f({cp:.3f}) = {f_val:.3f}")
            analysis_text.append(f"  f''({cp:.3f}) = {f_second:.3f}")
            analysis_text.append("")
    
    y_pos = 0.8
    for line in analysis_text:
        axes[1, 1].text(0.1, y_pos, line, transform=axes[1, 1].transAxes)
        y_pos -= 0.08
    
    axes[1, 1].set_xlim(0, 1)
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return critical_points

function_analysis = analyze_function_behavior()

# 5. 미분가능성 조사
print("\n5. 미분가능성 조사")

def investigate_differentiability():
    """미분가능하지 않은 함수들 조사"""
    
    # 테스트할 함수들
    test_functions = [
        {
            'name': '|x|',
            'function': lambda x: np.abs(x),
            'critical_point': 0,
            'description': '각점 (corner)'
        },
        {
            'name': 'x^(1/3)',
            'function': lambda x: np.sign(x) * np.power(np.abs(x), 1/3),
            'critical_point': 0,
            'description': '수직 접선'
        },
        {
            'name': '계단함수',
            'function': lambda x: np.where(x >= 0, 1, 0),
            'critical_point': 0,
            'description': '점프 불연속'
        }
    ]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for i, func_info in enumerate(test_functions):
        f = func_info['function']
        x0 = func_info['critical_point']
        
        # 함수 그래프
        if func_info['name'] == '계단함수':
            x = np.linspace(-2, 2, 1000)
        else:
            x = np.linspace(-2, 2, 1000)
        
        try:
            y = f(x)
            axes[i].plot(x, y, 'b-', linewidth=2, label=func_info['name'])
            
            # 임계점 표시
            axes[i].plot(x0, f(x0), 'ro', markersize=8, label=f'x = {x0}')
            
            # 좌미분과 우미분 계산
            h = 0.001
            if x0 + h < max(x) and x0 - h > min(x):
                left_derivative = (f(x0) - f(x0 - h)) / h
                right_derivative = (f(x0 + h) - f(x0)) / h
                
                # 좌극한과 우극한 접선 그리기
                tangent_x_left = np.linspace(x0 - 0.5, x0, 50)
                tangent_y_left = f(x0) + left_derivative * (tangent_x_left - x0)
                
                tangent_x_right = np.linspace(x0, x0 + 0.5, 50)
                tangent_y_right = f(x0) + right_derivative * (tangent_x_right - x0)
                
                axes[i].plot(tangent_x_left, tangent_y_left, 'g--', 
                           alpha=0.7, label=f'좌미분={left_derivative:.2f}')
                axes[i].plot(tangent_x_right, tangent_y_right, 'r--', 
                           alpha=0.7, label=f'우미분={right_derivative:.2f}')
            
            axes[i].set_title(f'{func_info["name"]}\n({func_info["description"]})')
            axes[i].grid(True, alpha=0.3)
            axes[i].legend()
            axes[i].set_xlabel('x')
            axes[i].set_ylabel('y')
            
        except Exception as e:
            axes[i].text(0.5, 0.5, f'Error: {str(e)}', 
                        transform=axes[i].transAxes, ha='center')
    
    plt.tight_layout()
    plt.show()
    
    # 수치적으로 미분가능성 확인
    print("\n미분가능성 수치적 확인:")
    for func_info in test_functions:
        f = func_info['function']
        x0 = func_info['critical_point']
        
        h_values = [0.1, 0.01, 0.001, 0.0001]
        print(f"\n{func_info['name']} at x = {x0}:")
        print("h\t\t좌미분\t\t우미분\t\t차이")
        
        for h in h_values:
            try:
                left_deriv = (f(x0) - f(x0 - h)) / h
                right_deriv = (f(x0 + h) - f(x0)) / h
                diff = abs(right_deriv - left_deriv)
                
                print(f"{h}\t\t{left_deriv:.4f}\t\t{right_deriv:.4f}\t\t{diff:.4f}")
            except:
                print(f"{h}\t\t계산 불가")

investigate_differentiability()

# 6. 물리학 응용: 운동 분석
print("\n6. 물리학 응용: 운동 분석")

def physics_motion_analysis():
    """물리학에서의 운동 분석 - 위치, 속도, 가속도"""
    
    # 예시: 진동 운동
    def position(t):
        return 3 * np.cos(2 * t) + 2  # 단순 조화 운동 + 오프셋
    
    print("물체의 운동 분석")
    print("위치 함수: s(t) = 3cos(2t) + 2")
    print("속도: v(t) = ds/dt = -6sin(2t)")
    print("가속도: a(t) = dv/dt = -12cos(2t)")
    
    # 물리학 응용 클래스 사용
    PhysicsApplications.position_velocity_acceleration(
        position, (0, 2*np.pi), "단순 조화 운동 분석"
    )
    
    # 특정 시간에서의 값들 계산
    time_points = [0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi]
    
    print("\n특정 시간에서의 운동 상태:")
    print("시간(t)\t\t위치(s)\t\t속도(v)\t\t가속도(a)")
    print("-" * 60)
    
    for t in time_points:
        s = position(t)
        v = NumericalDerivative.central_difference(position, t)
        a = NumericalDerivative.second_derivative(position, t)
        
        print(f"{t:.3f}\t\t{s:.3f}\t\t{v:.3f}\t\t{a:.3f}")
    
    # 에너지 분석 (추가)
    print("\n에너지 분석 (k=1, m=1로 가정):")
    for t in time_points:
        s = position(t) - 2  # 평형점 기준
        v = NumericalDerivative.central_difference(position, t)
        
        kinetic_energy = 0.5 * v**2  # (1/2)mv²
        potential_energy = 0.5 * s**2  # (1/2)kx²
        total_energy = kinetic_energy + potential_energy
        
        print(f"t={t:.2f}: KE={kinetic_energy:.3f}, PE={potential_energy:.3f}, Total={total_energy:.3f}")

physics_motion_analysis()

# 7. 심볼릭 미분과 수치 미분 비교
print("\n7. 심볼릭 미분과 수치 미분 비교")

def compare_symbolic_numerical():
    """심볼릭 미분과 수치 미분의 정확도 비교"""
    
    # SymPy를 이용한 심볼릭 계산
    symbolic_calc = SymbolicCalculus()
    
    test_expressions = [
        "x**3 + 2*x**2 - 5*x + 1",
        "exp(x) * sin(x)",
        "log(x**2 + 1)",
        "x / (x**2 + 1)"
    ]
    
    print("심볼릭 vs 수치 미분 정확도 비교")
    print("=" * 60)
    
    for expr_str in test_expressions:
        print(f"\n함수: f(x) = {expr_str}")
        
        # 심볼릭 미분
        derivative_str, derivative_func = symbolic_calc.differentiate(expr_str)
        print(f"심볼릭 도함수: f'(x) = {derivative_str}")
        
        # 수치 함수 정의
        x = sp.Symbol('x')
        expr = sp.sympify(expr_str)
        numerical_func = sp.lambdify(x, expr, 'numpy')
        
        # 테스트 점들
        test_points = [0.5, 1.0, 2.0, 3.0]
        
        print("\n점\t심볼릭\t\t수치적\t\t오차")
        print("-" * 50)
        
        for point in test_points:
            try:
                symbolic_val = derivative_func(point)
                numerical_val = NumericalDerivative.central_difference(numerical_func, point)
                error = abs(symbolic_val - numerical_val)
                
                print(f"{point}\t{symbolic_val:.6f}\t{numerical_val:.6f}\t{error:.2e}")
            except Exception as e:
                print(f"{point}\t계산 오류: {str(e)}")

compare_symbolic_numerical()

# 8. 미분의 응용: 최적화 맛보기
print("\n8. 미분의 응용: 최적화 맛보기")

def optimization_preview():
    """미분을 이용한 간단한 최적화 문제"""
    
    def objective_function(x):
        return x**4 - 4*x**3 + 4*x**2 + 1  # 최적화할 함수
    
    print("최적화 문제: f(x) = x⁴ - 4x³ + 4x² + 1의 최솟값 찾기")
    
    # 함수와 도함수 그래프
    x = np.linspace(-1, 4, 1000)
    y = objective_function(x)
    dy = [NumericalDerivative.central_difference(objective_function, xi) for xi in x]
    
    plt.figure(figsize=(12, 5))
    
    # 함수 그래프
    plt.subplot(1, 2, 1)
    plt.plot(x, y, 'b-', linewidth=2, label='f(x)')
    
    # 임계점 찾기
    analyzer = FunctionAnalyzer(objective_function, (-1, 4))
    critical_points = analyzer.find_critical_points()
    
    # 임계점 표시
    for cp in critical_points:
        f_val = objective_function(cp)
        f_second = NumericalDerivative.second_derivative(objective_function, cp)
        
        if f_second > 0:  # 극솟값
            plt.plot(cp, f_val, 'ro', markersize=10, label=f'극솟값 ({cp:.2f}, {f_val:.2f})')
        elif f_second < 0:  # 극댓값
            plt.plot(cp, f_val, 'go', markersize=10, label=f'극댓값 ({cp:.2f}, {f_val:.2f})')
    
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.title('목적함수 f(x)')
    plt.xlabel('x')
    plt.ylabel('f(x)')
    
    # 도함수 그래프
    plt.subplot(1, 2, 2)
    plt.plot(x, dy, 'g-', linewidth=2, label="f'(x)")
    plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    # 임계점에서 수직선
    for cp in critical_points:
        plt.axvline(x=cp, color='r', linestyle=':', alpha=0.7)
    
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.title("도함수 f'(x)")
    plt.xlabel('x')
    plt.ylabel("f'(x)")
    
    plt.tight_layout()
    plt.show()
    
    # 결과 요약
    print("\n최적화 결과:")
    for cp in critical_points:
        f_val = objective_function(cp)
        f_second = NumericalDerivative.second_derivative(objective_function, cp)
        
        if f_second > 0:
            print(f"극솟값: x = {cp:.4f}, f(x) = {f_val:.4f}")
        elif f_second < 0:
            print(f"극댓값: x = {cp:.4f}, f(x) = {f_val:.4f}")
    
    # 전역 최솟값 찾기
    min_point = min(critical_points, key=objective_function)
    min_value = objective_function(min_point)
    print(f"\n전역 최솟값: x = {min_point:.4f}, f(x) = {min_value:.4f}")

optimization_preview()

# 9. 종합 정리
print("\n9. 종합 정리")

def summarize_day8():
    """Day 8 학습 내용 종합 정리"""
    
    summary = {
        '핵심 개념': [
            '극한과 도함수의 정의',
            '접선의 기울기로서의 기하학적 의미',
            '순간 변화율로서의 물리학적 의미',
            '다양한 수치 미분 방법들',
            '미분가능성과 연속성의 관계'
        ],
        '수치적 방법': [
            '전진 차분: O(h) 정확도',
            '후진 차분: O(h) 정확도', 
            '중앙 차분: O(h²) 정확도',
            '5점 공식: O(h⁴) 정확도',
            '최적 h 선택의 중요성'
        ],
        '실무 응용': [
            '함수의 극값 찾기',
            '물리학적 운동 분석',
            '최적화 문제의 기초',
            '심볼릭 vs 수치적 계산',
            '미분가능성 조사'
        ],
        '다음 단계': [
            'Day 9: 미분 법칙 (곱의 법칙, 몫의 법칙, 연쇄법칙)',
            'Day 10: 편미분과 그래디언트',
            'Day 11: 연쇄법칙과 역전파',
            'Day 12: 최적화 기법',
            'Day 13-14: 고급 응용과 프로젝트'
        ]
    }
    
    print("=== Day 8 학습 완료 요약 ===")
    
    for category, items in summary.items():
        print(f"\n📌 {category}:")
        for i, item in enumerate(items, 1):
            print(f"   {i}. {item}")
    
    print(f"\n✅ 완료된 실습:")
    print(f"   • 극한 정의를 통한 도함수 계산")
    print(f"   • 수치 미분 방법 정확도 비교")
    print(f"   • 기본 함수들의 도함수 검증")
    print(f"   • 함수 분석과 임계점 탐지")
    print(f"   • 미분가능성 조사")
    print(f"   • 물리학 운동 분석")
    print(f"   • 심볼릭 vs 수치적 미분 비교")
    print(f"   • 최적화 기초 예제")
    
    print(f"\n🚀 다음 학습 목표:")
    print(f"   미분 법칙들을 마스터하여 복잡한 함수들도 쉽게 미분할 수 있게 됩니다!")

summarize_day8()

print("\n=== Day 8 실습 완료! ===")
print("미분의 기초 개념부터 실제 응용까지 완벽하게 학습했습니다.")
print("내일은 곱의 법칙, 몫의 법칙, 연쇄법칙 등 미분 테크닉들을 배워보겠습니다!")

# 과제
print("\n=== 과제 ===")
print("1. f(x) = x³ - 6x² + 9x + 1의 임계점을 찾고 극값을 구하세요")
print("2. 속도 함수 v(t) = t² - 4t + 3에서 가속도가 0이 되는 시점을 찾으세요")
print("3. 수치 미분에서 h = 10⁻¹²처럼 매우 작은 값을 사용하면 왜 오차가 커지는지 설명하세요")