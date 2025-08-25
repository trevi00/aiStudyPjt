# Day 12: 최적화 기법
# 날짜: 2025-01-17
# 목표: 다양한 최적화 알고리즘을 구현하고 성능을 비교하며 실제 문제에 적용하기

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize, differential_evolution
import sympy as sp
import sys
import os
from mpl_toolkits.mplot3d import Axes3D
import time

# 상위 디렉토리의 utils 모듈 import
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.calculus_utils import NumericalDerivative

print("=== Day 12: 최적화 기법 실습 ===")

# 1. 경사하강법 구현 및 비교
print("\n1. 경사하강법 구현 및 비교")

class OptimizationSuite:
    """다양한 최적화 알고리즘 구현"""
    
    def __init__(self):
        self.history = []
        self.convergence_history = []
    
    def reset_history(self):
        """히스토리 초기화"""
        self.history = []
        self.convergence_history = []
    
    def gradient_descent(self, f, grad_f, x0, lr=0.01, max_iter=1000, tolerance=1e-6):
        """기본 경사하강법"""
        self.reset_history()
        x = np.array(x0, dtype=float)
        
        for i in range(max_iter):
            grad = grad_f(x)
            x_new = x - lr * grad
            
            # 수렴 확인
            if np.linalg.norm(grad) < tolerance:
                break
                
            self.history.append(x.copy())
            self.convergence_history.append(f(x))
            x = x_new
        
        return x, i+1
    
    def momentum_gd(self, f, grad_f, x0, lr=0.01, momentum=0.9, max_iter=1000, tolerance=1e-6):
        """모멘텀 경사하강법"""
        self.reset_history()
        x = np.array(x0, dtype=float)
        v = np.zeros_like(x)
        
        for i in range(max_iter):
            grad = grad_f(x)
            v = momentum * v + lr * grad
            x_new = x - v
            
            if np.linalg.norm(grad) < tolerance:
                break
                
            self.history.append(x.copy())
            self.convergence_history.append(f(x))
            x = x_new
        
        return x, i+1
    
    def nesterov_gd(self, f, grad_f, x0, lr=0.01, momentum=0.9, max_iter=1000, tolerance=1e-6):
        """네스테로프 가속 경사하강법"""
        self.reset_history()
        x = np.array(x0, dtype=float)
        v = np.zeros_like(x)
        
        for i in range(max_iter):
            # 미리보기 위치에서 그래디언트 계산
            x_lookahead = x - momentum * v
            grad = grad_f(x_lookahead)
            
            v = momentum * v + lr * grad
            x_new = x - v
            
            if np.linalg.norm(grad) < tolerance:
                break
                
            self.history.append(x.copy())
            self.convergence_history.append(f(x))
            x = x_new
        
        return x, i+1
    
    def adam(self, f, grad_f, x0, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, max_iter=1000, tolerance=1e-6):
        """Adam 최적화"""
        self.reset_history()
        x = np.array(x0, dtype=float)
        m = np.zeros_like(x)  # 1차 모멘트
        v = np.zeros_like(x)  # 2차 모멘트
        
        for t in range(1, max_iter + 1):
            grad = grad_f(x)
            
            # 모멘트 업데이트
            m = beta1 * m + (1 - beta1) * grad
            v = beta2 * v + (1 - beta2) * grad**2
            
            # 편향 보정
            m_hat = m / (1 - beta1**t)
            v_hat = v / (1 - beta2**t)
            
            # 파라미터 업데이트
            x_new = x - lr * m_hat / (np.sqrt(v_hat) + epsilon)
            
            if np.linalg.norm(grad) < tolerance:
                break
                
            self.history.append(x.copy())
            self.convergence_history.append(f(x))
            x = x_new
        
        return x, t

def demonstrate_optimization_methods():
    """다양한 최적화 방법 성능 비교"""
    
    # 테스트 함수: Rosenbrock 함수
    def rosenbrock(x):
        return 100 * (x[1] - x[0]**2)**2 + (1 - x[0])**2
    
    def rosenbrock_grad(x):
        grad = np.zeros(2)
        grad[0] = -400 * x[0] * (x[1] - x[0]**2) - 2 * (1 - x[0])
        grad[1] = 200 * (x[1] - x[0]**2)
        return grad
    
    print("테스트 함수: Rosenbrock Function")
    print("f(x, y) = 100(y - x²)² + (1 - x)²")
    print("최솟값: f(1, 1) = 0")
    
    # 시작점
    x0 = [-1.5, 2.0]
    
    # 최적화 수행
    optimizer = OptimizationSuite()
    methods = {
        'Gradient Descent': lambda: optimizer.gradient_descent(rosenbrock, rosenbrock_grad, x0, lr=0.001),
        'Momentum GD': lambda: optimizer.momentum_gd(rosenbrock, rosenbrock_grad, x0, lr=0.001),
        'Nesterov AGD': lambda: optimizer.nesterov_gd(rosenbrock, rosenbrock_grad, x0, lr=0.001),
        'Adam': lambda: optimizer.adam(rosenbrock, rosenbrock_grad, x0, lr=0.01)
    }
    
    results = {}
    histories = {}
    
    for name, method in methods.items():
        start_time = time.time()
        result, iterations = method()
        end_time = time.time()
        
        results[name] = {
            'result': result,
            'iterations': iterations,
            'final_value': rosenbrock(result),
            'time': end_time - start_time
        }
        histories[name] = {
            'path': optimizer.history.copy(),
            'convergence': optimizer.convergence_history.copy()
        }
        
        print(f"\n{name}:")
        print(f"  결과: ({result[0]:.4f}, {result[1]:.4f})")
        print(f"  함수값: {rosenbrock(result):.6f}")
        print(f"  반복횟수: {iterations}")
        print(f"  실행시간: {end_time - start_time:.4f}초")
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 등고선 그래프 준비
    x_range = np.linspace(-2, 2, 100)
    y_range = np.linspace(-1, 3, 100)
    X, Y = np.meshgrid(x_range, y_range)
    Z = np.array([[rosenbrock([x, y]) for x in x_range] for y in y_range])
    
    # 각 방법의 경로 시각화
    colors = ['blue', 'red', 'green', 'orange']
    
    for idx, (name, data) in enumerate(histories.items()):
        row, col = idx // 2, idx % 2
        ax = axes[row, col]
        
        # 등고선 그리기
        contour = ax.contour(X, Y, Z, levels=20, alpha=0.6)
        ax.clabel(contour, inline=True, fontsize=8)
        
        # 최적화 경로
        if data['path']:
            path = np.array(data['path'])
            ax.plot(path[:, 0], path[:, 1], 'o-', color=colors[idx], 
                   markersize=3, linewidth=2, label=name)
        
        # 시작점과 최적점
        ax.plot(x0[0], x0[1], 'ko', markersize=8, label='시작점')
        ax.plot(1, 1, 'r*', markersize=12, label='최적점')
        
        ax.set_title(f'{name} 최적화 경로')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 수렴성 비교
    plt.figure(figsize=(12, 5))
    
    # 함수값 수렴
    plt.subplot(1, 2, 1)
    for idx, (name, data) in enumerate(histories.items()):
        if data['convergence']:
            plt.semilogy(data['convergence'], color=colors[idx], 
                        linewidth=2, label=name)
    
    plt.xlabel('반복횟수')
    plt.ylabel('함수값 (log scale)')
    plt.title('함수값 수렴 비교')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 성능 비교 막대그래프
    plt.subplot(1, 2, 2)
    names = list(results.keys())
    iterations = [results[name]['iterations'] for name in names]
    times = [results[name]['time'] for name in names]
    
    x = np.arange(len(names))
    width = 0.35
    
    plt.bar(x - width/2, iterations, width, label='반복횟수', alpha=0.7)
    plt.bar(x + width/2, np.array(times) * 1000, width, label='실행시간 (ms)', alpha=0.7)
    
    plt.xlabel('최적화 방법')
    plt.ylabel('값')
    plt.title('성능 비교')
    plt.xticks(x, names, rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return results, histories

optimization_comparison = demonstrate_optimization_methods()

# 2. 학습률과 하이퍼파라미터 효과 분석
print("\n2. 학습률과 하이퍼파라미터 효과 분석")

def analyze_learning_rate_effects():
    """학습률이 최적화에 미치는 영향 분석"""
    
    # 간단한 이차함수
    def quadratic(x):
        return x[0]**2 + 2*x[1]**2
    
    def quadratic_grad(x):
        return np.array([2*x[0], 4*x[1]])
    
    print("테스트 함수: f(x, y) = x² + 2y²")
    print("최솟값: f(0, 0) = 0")
    
    x0 = [3.0, 2.0]
    learning_rates = [0.001, 0.01, 0.1, 0.5, 1.0]
    
    optimizer = OptimizationSuite()
    results = {}
    
    for lr in learning_rates:
        result, iterations = optimizer.gradient_descent(
            quadratic, quadratic_grad, x0, lr=lr, max_iter=200
        )
        
        results[lr] = {
            'path': optimizer.history.copy(),
            'convergence': optimizer.convergence_history.copy(),
            'final_result': result,
            'iterations': iterations
        }
        
        print(f"학습률 {lr}: 반복횟수={iterations}, 최종값={quadratic(result):.6f}")
    
    # 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # 등고선 준비
    x_range = np.linspace(-3.5, 3.5, 100)
    y_range = np.linspace(-2.5, 2.5, 100)
    X, Y = np.meshgrid(x_range, y_range)
    Z = X**2 + 2*Y**2
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(learning_rates)))
    
    # 각 학습률별 경로
    for idx, (lr, data) in enumerate(results.items()):
        row, col = idx // 3, idx % 3
        if row < 2:  # 2x3 그리드이므로
            ax = axes[row, col]
            
            # 등고선
            contour = ax.contour(X, Y, Z, levels=15, alpha=0.6)
            
            # 최적화 경로
            if data['path']:
                path = np.array(data['path'])
                ax.plot(path[:, 0], path[:, 1], 'o-', color=colors[idx],
                       markersize=3, linewidth=2, label=f'LR={lr}')
            
            ax.plot(x0[0], x0[1], 'ko', markersize=8, label='시작점')
            ax.plot(0, 0, 'r*', markersize=12, label='최적점')
            
            ax.set_title(f'학습률 = {lr}')
            ax.set_xlabel('x')
            ax.set_ylabel('y')
            ax.legend()
            ax.grid(True, alpha=0.3)
    
    # 마지막 subplot에 수렴성 비교
    ax = axes[1, 2]
    for lr, data in results.items():
        if data['convergence']:
            ax.semilogy(data['convergence'], linewidth=2, label=f'LR={lr}')
    
    ax.set_xlabel('반복횟수')
    ax.set_ylabel('함수값 (log scale)')
    ax.set_title('학습률별 수렴성 비교')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return results

learning_rate_analysis = analyze_learning_rate_effects()

# 3. 제약 조건부 최적화
print("\n3. 제약 조건부 최적화")

def demonstrate_constrained_optimization():
    """제약 조건부 최적화 예제"""
    
    print("제약 조건부 최적화 문제:")
    print("목적함수: minimize (x-1)² + (y-1)²")
    print("제약조건: x + y ≤ 1")
    print("         x ≥ 0, y ≥ 0")
    
    # 목적함수와 제약조건 정의
    def objective(x):
        return (x[0] - 1)**2 + (x[1] - 1)**2
    
    def constraint1(x):
        return 1 - x[0] - x[1]  # x + y ≤ 1 → 1 - x - y ≥ 0
    
    # 제약조건들
    constraints = [
        {'type': 'ineq', 'fun': constraint1},
        {'type': 'ineq', 'fun': lambda x: x[0]},  # x ≥ 0
        {'type': 'ineq', 'fun': lambda x: x[1]}   # y ≥ 0
    ]
    
    # 시작점들
    start_points = [[0.1, 0.1], [0.5, 0.3], [0.2, 0.7]]
    
    results = []
    
    for i, x0 in enumerate(start_points):
        print(f"\n시작점 {i+1}: ({x0[0]}, {x0[1]})")
        
        # SciPy를 이용한 최적화
        result = minimize(objective, x0, method='SLSQP', constraints=constraints)
        
        results.append(result)
        
        if result.success:
            print(f"  최적해: ({result.x[0]:.4f}, {result.x[1]:.4f})")
            print(f"  목적함수값: {result.fun:.6f}")
            print(f"  제약조건 확인:")
            print(f"    x + y = {result.x[0] + result.x[1]:.4f} ≤ 1: {result.x[0] + result.x[1] <= 1.001}")
            print(f"    x = {result.x[0]:.4f} ≥ 0: {result.x[0] >= -0.001}")
            print(f"    y = {result.x[1]:.4f} ≥ 0: {result.x[1] >= -0.001}")
        else:
            print(f"  최적화 실패: {result.message}")
    
    # 시각화
    plt.figure(figsize=(12, 5))
    
    # 제약 영역과 등고선
    plt.subplot(1, 2, 1)
    
    # 등고선
    x_range = np.linspace(-0.5, 1.5, 100)
    y_range = np.linspace(-0.5, 1.5, 100)
    X, Y = np.meshgrid(x_range, y_range)
    Z = (X - 1)**2 + (Y - 1)**2
    
    contour = plt.contour(X, Y, Z, levels=20, alpha=0.6)
    plt.clabel(contour, inline=True, fontsize=8)
    
    # 제약 영역 표시
    # x + y ≤ 1
    x_constraint = np.linspace(0, 1, 100)
    y_constraint = 1 - x_constraint
    plt.fill_between(x_constraint, 0, y_constraint, alpha=0.3, color='lightblue', label='허용 영역')
    
    # 제약 경계선
    plt.plot(x_constraint, y_constraint, 'r-', linewidth=2, label='x + y = 1')
    plt.axhline(y=0, color='k', linewidth=1, label='y = 0')
    plt.axvline(x=0, color='k', linewidth=1, label='x = 0')
    
    # 시작점과 최적해
    colors = ['blue', 'green', 'orange']
    for i, (x0, result) in enumerate(zip(start_points, results)):
        plt.plot(x0[0], x0[1], 'o', color=colors[i], markersize=8, 
                label=f'시작점 {i+1}')
        if result.success:
            plt.plot(result.x[0], result.x[1], '*', color=colors[i], 
                    markersize=12, label=f'최적해 {i+1}')
    
    # 무제약 최적해
    plt.plot(1, 1, 'rs', markersize=10, label='무제약 최적해')
    
    plt.xlim(-0.1, 1.2)
    plt.ylim(-0.1, 1.2)
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('제약 조건부 최적화')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    
    # 라그랑주 승수 분석
    plt.subplot(1, 2, 2)
    
    # 이론적 분석: 라그랑주 함수
    # L(x, y, λ) = (x-1)² + (y-1)² + λ(x + y - 1)
    # ∂L/∂x = 2(x-1) + λ = 0 → x = 1 - λ/2
    # ∂L/∂y = 2(y-1) + λ = 0 → y = 1 - λ/2
    # ∂L/∂λ = x + y - 1 = 0 → 2(1 - λ/2) - 1 = 0 → λ = 2
    # 따라서 x* = y* = 0.5
    
    lambda_values = np.linspace(0, 4, 100)
    x_lagrange = 1 - lambda_values/2
    y_lagrange = 1 - lambda_values/2
    objective_values = (x_lagrange - 1)**2 + (y_lagrange - 1)**2
    
    plt.plot(lambda_values, objective_values, 'b-', linewidth=2, label='목적함수값')
    plt.axvline(x=2, color='r', linestyle='--', linewidth=2, label='최적 λ = 2')
    plt.axhline(y=0.5, color='g', linestyle='--', linewidth=2, label='최솟값 = 0.5')
    
    plt.xlabel('라그랑주 승수 λ')
    plt.ylabel('목적함수값')
    plt.title('라그랑주 승수에 따른 목적함수값')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return results

constrained_results = demonstrate_constrained_optimization()

# 4. 전역 최적화 vs 지역 최적화
print("\n4. 전역 최적화 vs 지역 최적화")

def compare_global_local_optimization():
    """전역 최적화와 지역 최적화 비교"""
    
    # 다중 극값을 가진 함수
    def multimodal_function(x):
        """다중 극값 함수: 여러 지역 최솟값을 가짐"""
        return np.sin(x[0]) * np.cos(x[1]) + 0.1 * (x[0]**2 + x[1]**2)
    
    def multimodal_grad(x):
        """다중 극값 함수의 그래디언트"""
        grad = np.zeros(2)
        grad[0] = np.cos(x[0]) * np.cos(x[1]) + 0.2 * x[0]
        grad[1] = -np.sin(x[0]) * np.sin(x[1]) + 0.2 * x[1]
        return grad
    
    print("다중 극값 함수: f(x, y) = sin(x)cos(y) + 0.1(x² + y²)")
    
    # 여러 시작점에서 지역 최적화
    start_points = [
        [-3, -3], [-1, -1], [0, 0], [1, 1], [3, 3],
        [-3, 3], [3, -3], [-2, 1], [2, -1], [0, 2]
    ]
    
    optimizer = OptimizationSuite()
    local_results = []
    
    print("\n지역 최적화 결과 (다양한 시작점):")
    for i, x0 in enumerate(start_points):
        result, iterations = optimizer.gradient_descent(
            multimodal_function, multimodal_grad, x0, lr=0.1, max_iter=500
        )
        
        local_results.append({
            'start': x0,
            'result': result,
            'value': multimodal_function(result),
            'iterations': iterations
        })
        
        print(f"시작점 {x0} → 결과 ({result[0]:.3f}, {result[1]:.3f}), "
              f"함수값: {multimodal_function(result):.6f}")
    
    # 전역 최적화 (Differential Evolution)
    print("\n전역 최적화 결과 (Differential Evolution):")
    bounds = [(-5, 5), (-5, 5)]
    global_result = differential_evolution(multimodal_function, bounds, seed=42)
    
    if global_result.success:
        print(f"전역 최적해: ({global_result.x[0]:.6f}, {global_result.x[1]:.6f})")
        print(f"전역 최솟값: {global_result.fun:.6f}")
        print(f"함수 평가 횟수: {global_result.nfev}")
    
    # 시각화
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # 함수 표면과 등고선
    x_range = np.linspace(-5, 5, 100)
    y_range = np.linspace(-5, 5, 100)
    X, Y = np.meshgrid(x_range, y_range)
    Z = np.sin(X) * np.cos(Y) + 0.1 * (X**2 + Y**2)
    
    # 3D 표면
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.plot_surface(X, Y, Z, alpha=0.7, cmap='viridis')
    
    # 지역 최적해들 표시
    for result in local_results:
        x, y = result['result']
        z = result['value']
        ax1.scatter(x, y, z, color='red', s=50)
    
    # 전역 최적해
    if global_result.success:
        x_g, y_g = global_result.x
        z_g = global_result.fun
        ax1.scatter(x_g, y_g, z_g, color='gold', s=100, marker='*')
    
    ax1.set_title('함수 표면과 최적해들')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_zlabel('f(x, y)')
    
    # 등고선과 시작점/결과점
    ax2 = axes[1]
    contour = ax2.contour(X, Y, Z, levels=30, alpha=0.8)
    ax2.clabel(contour, inline=True, fontsize=8)
    
    # 시작점들
    for i, result in enumerate(local_results):
        start = result['start']
        end = result['result']
        ax2.plot(start[0], start[1], 'bo', markersize=6, alpha=0.7)
        ax2.plot(end[0], end[1], 'ro', markersize=8)
        ax2.arrow(start[0], start[1], end[0]-start[0], end[1]-start[1],
                 head_width=0.1, head_length=0.1, fc='gray', ec='gray', alpha=0.5)
    
    # 전역 최적해
    if global_result.success:
        ax2.plot(global_result.x[0], global_result.x[1], 'y*', markersize=15, 
                label='전역 최적해')
    
    ax2.set_title('지역 최적화 경로')
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 함수값 분포
    ax3 = axes[2]
    local_values = [result['value'] for result in local_results]
    
    ax3.hist(local_values, bins=10, alpha=0.7, color='skyblue', 
             label='지역 최솟값들')
    
    if global_result.success:
        ax3.axvline(global_result.fun, color='red', linewidth=3,
                   label=f'전역 최솟값: {global_result.fun:.4f}')
    
    ax3.set_xlabel('함수값')
    ax3.set_ylabel('빈도')
    ax3.set_title('지역/전역 최솟값 분포')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 최적해 분석
    unique_results = []
    tolerance = 0.1
    
    for result in local_results:
        is_unique = True
        for unique in unique_results:
            if np.linalg.norm(np.array(result['result']) - np.array(unique['result'])) < tolerance:
                is_unique = False
                break
        if is_unique:
            unique_results.append(result)
    
    print(f"\n발견된 고유한 지역 최솟값: {len(unique_results)}개")
    for i, result in enumerate(unique_results):
        print(f"  {i+1}: ({result['result'][0]:.3f}, {result['result'][1]:.3f}) "
              f"= {result['value']:.6f}")
    
    return local_results, global_result

global_local_comparison = compare_global_local_optimization()

# 5. 머신러닝 최적화 예제 (간단한 선형 회귀)
print("\n5. 머신러닝 최적화 예제")

def machine_learning_optimization():
    """간단한 머신러닝 모델 최적화"""
    
    # 가상의 데이터 생성 (선형 회귀)
    np.random.seed(42)
    n_samples = 100
    n_features = 2
    
    # 실제 파라미터
    true_w = np.array([2.5, -1.3])
    true_b = 0.8
    
    # 데이터 생성
    X = np.random.randn(n_samples, n_features)
    noise = 0.1 * np.random.randn(n_samples)
    y = X @ true_w + true_b + noise
    
    print("선형 회귀 최적화 문제")
    print(f"데이터: {n_samples} 샘플, {n_features} 특성")
    print(f"실제 파라미터: w = {true_w}, b = {true_b}")
    
    # 손실함수와 그래디언트
    def mse_loss(params):
        """평균 제곱 오차"""
        w = params[:n_features]
        b = params[n_features]
        predictions = X @ w + b
        return np.mean((y - predictions)**2)
    
    def mse_gradient(params):
        """MSE 그래디언트"""
        w = params[:n_features]
        b = params[n_features]
        predictions = X @ w + b
        errors = predictions - y
        
        grad_w = 2 * X.T @ errors / n_samples
        grad_b = 2 * np.mean(errors)
        
        return np.concatenate([grad_w, [grad_b]])
    
    # 다양한 최적화 방법으로 학습
    initial_params = np.random.randn(n_features + 1) * 0.1
    
    optimizer = OptimizationSuite()
    methods = {
        'SGD': lambda: optimizer.gradient_descent(mse_loss, mse_gradient, initial_params, lr=0.1),
        'Momentum': lambda: optimizer.momentum_gd(mse_loss, mse_gradient, initial_params, lr=0.1),
        'Adam': lambda: optimizer.adam(mse_loss, mse_gradient, initial_params, lr=0.1)
    }
    
    ml_results = {}
    
    for name, method in methods.items():
        result, iterations = method()
        w_learned = result[:n_features]
        b_learned = result[n_features]
        
        ml_results[name] = {
            'params': result,
            'w': w_learned,
            'b': b_learned,
            'loss': mse_loss(result),
            'convergence': optimizer.convergence_history.copy(),
            'iterations': iterations
        }
        
        print(f"\n{name} 결과:")
        print(f"  학습된 w: {w_learned}")
        print(f"  학습된 b: {b_learned:.4f}")
        print(f"  최종 손실: {mse_loss(result):.6f}")
        print(f"  반복횟수: {iterations}")
        
        # 실제값과 비교
        w_error = np.linalg.norm(w_learned - true_w)
        b_error = abs(b_learned - true_b)
        print(f"  파라미터 오차: ||w-w_true|| = {w_error:.4f}, |b-b_true| = {b_error:.4f}")
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 데이터와 예측 (첫 번째 특성만 사용하여 2D 플롯)
    ax1 = axes[0, 0]
    
    # 첫 번째 특성에 대한 관계
    feature_idx = 0
    x_plot = X[:, feature_idx]
    
    # 실제 관계
    x_range = np.linspace(x_plot.min(), x_plot.max(), 100)
    y_true = x_range * true_w[feature_idx] + true_b  # 다른 특성은 0으로 가정
    
    ax1.scatter(x_plot, y, alpha=0.6, label='실제 데이터')
    ax1.plot(x_range, y_true, 'r-', linewidth=2, label='실제 관계')
    
    # 각 방법의 예측
    colors = ['blue', 'green', 'orange']
    for i, (name, result) in enumerate(ml_results.items()):
        w_learned = result['w']
        b_learned = result['b']
        y_pred = x_range * w_learned[feature_idx] + b_learned
        ax1.plot(x_range, y_pred, '--', color=colors[i], linewidth=2, 
                label=f'{name} 예측')
    
    ax1.set_xlabel(f'특성 {feature_idx + 1}')
    ax1.set_ylabel('타겟')
    ax1.set_title('학습 결과 비교')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 손실 함수 수렴
    ax2 = axes[0, 1]
    for i, (name, result) in enumerate(ml_results.items()):
        if result['convergence']:
            ax2.semilogy(result['convergence'], color=colors[i], 
                        linewidth=2, label=name)
    
    ax2.set_xlabel('반복횟수')
    ax2.set_ylabel('손실 (log scale)')
    ax2.set_title('손실 함수 수렴')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 파라미터 공간에서의 최적화 경로 (2D 예시)
    ax3 = axes[1, 0]
    
    # 손실 함수 등고선 (w1, w2 공간에서, b는 고정)
    w1_range = np.linspace(true_w[0] - 1, true_w[0] + 1, 50)
    w2_range = np.linspace(true_w[1] - 1, true_w[1] + 1, 50)
    W1, W2 = np.meshgrid(w1_range, w2_range)
    
    loss_surface = np.zeros_like(W1)
    for i in range(W1.shape[0]):
        for j in range(W1.shape[1]):
            params = np.array([W1[i, j], W2[i, j], true_b])  # b는 실제값 고정
            loss_surface[i, j] = mse_loss(params)
    
    contour = ax3.contour(W1, W2, loss_surface, levels=20, alpha=0.8)
    ax3.clabel(contour, inline=True, fontsize=8)
    
    # 실제 최적점
    ax3.plot(true_w[0], true_w[1], 'r*', markersize=15, label='실제 최적점')
    
    # 각 방법의 결과
    for i, (name, result) in enumerate(ml_results.items()):
        w_learned = result['w']
        ax3.plot(w_learned[0], w_learned[1], 'o', color=colors[i], 
                markersize=10, label=f'{name} 결과')
    
    ax3.set_xlabel('w1')
    ax3.set_ylabel('w2')
    ax3.set_title('파라미터 공간에서의 최적화')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 성능 메트릭 비교
    ax4 = axes[1, 1]
    
    methods_names = list(ml_results.keys())
    final_losses = [ml_results[name]['loss'] for name in methods_names]
    param_errors = [np.linalg.norm(ml_results[name]['w'] - true_w) for name in methods_names]
    
    x = np.arange(len(methods_names))
    width = 0.35
    
    ax4_twin = ax4.twinx()
    
    bars1 = ax4.bar(x - width/2, final_losses, width, label='최종 손실', 
                    color='skyblue', alpha=0.7)
    bars2 = ax4_twin.bar(x + width/2, param_errors, width, label='파라미터 오차', 
                        color='lightcoral', alpha=0.7)
    
    ax4.set_xlabel('최적화 방법')
    ax4.set_ylabel('최종 손실', color='blue')
    ax4_twin.set_ylabel('파라미터 오차', color='red')
    ax4.set_title('성능 비교')
    ax4.set_xticks(x)
    ax4.set_xticklabels(methods_names)
    
    # 범례
    lines1, labels1 = ax4.get_legend_handles_labels()
    lines2, labels2 = ax4_twin.get_legend_handles_labels()
    ax4.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
    
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return ml_results, X, y, true_w, true_b

ml_optimization = machine_learning_optimization()

# 6. 종합 정리
print("\n6. 종합 정리")

def summarize_day12():
    """Day 12 학습 내용 종합 정리"""
    
    summary = {
        '핵심 개념': [
            '최적화 문제의 분류와 구조',
            '1차 최적화 방법 (경사하강법과 변형들)',
            '2차 최적화 방법 (뉴턴법, 준뉴턴법)',
            '제약 조건부 최적화 (라그랑주 승수법, KKT 조건)',
            '전역 vs 지역 최적화'
        ],
        '최적화 알고리즘': [
            'Gradient Descent: 기본적인 1차 방법',
            'Momentum: 관성을 이용한 가속',
            'Nesterov AGD: 미리보기 그래디언트',
            'Adam: 적응적 모멘트 추정',
            'BFGS/L-BFGS: 준뉴턴 방법'
        ],
        '실무 응용': [
            '머신러닝 모델 학습',
            '제약 조건부 최적화',
            '하이퍼파라미터 튜닝',
            '전역 최적화 방법',
            '수치적 안정성과 수렴성'
        ],
        '중요한 개념들': [
            '학습률 선택의 중요성',
            '수렴성과 안정성',
            '지역 최솟값 문제',
            '계산 복잡도와 메모리 효율성',
            '실제 문제에서의 제약조건 모델링'
        ]
    }
    
    print("=== Day 12 학습 완료 요약 ===")
    
    for category, items in summary.items():
        print(f"\n📌 {category}:")
        for i, item in enumerate(items, 1):
            print(f"   {i}. {item}")
    
    print(f"\n✅ 완료된 실습:")
    print(f"   • 다양한 최적화 알고리즘 구현 및 성능 비교")
    print(f"   • 학습률과 하이퍼파라미터 효과 분석")
    print(f"   • 제약 조건부 최적화 문제 해결")
    print(f"   • 전역 vs 지역 최적화 비교")
    print(f"   • 머신러닝 모델 최적화 실습")
    
    print(f"\n🔍 주요 발견:")
    print(f"   • Adam이 대부분의 경우 좋은 성능을 보임")
    print(f"   • 학습률 선택이 수렴성에 critical한 영향")
    print(f"   • 제약조건이 있으면 최적해가 제약 경계에 위치")
    print(f"   • 전역 최적화는 계산 비용이 높지만 더 좋은 해를 찾을 수 있음")
    print(f"   • 실제 머신러닝에서는 다양한 최적화 기법이 필요")
    
    print(f"\n🚀 다음 학습 목표:")
    print(f"   Week 2 칼큘러스를 마무리하고 종합 프로젝트를 통해 실제 문제 해결!")

summarize_day12()

print("\n=== Day 12 실습 완료! ===")
print("최적화 기법의 이론부터 실제 응용까지 완벽하게 마스터했습니다.")
print("내일은 적분과 미분방정식을 학습하여 칼큘러스를 완성하겠습니다!")

# 과제
print("\n=== 과제 ===")
print("1. f(x,y) = x² + 4y² - 2x - 8y + 6을 최소화하는 점을 찾으세요")
print("2. 제약조건 x + y ≤ 2, x ≥ 0, y ≥ 0 하에서 f(x,y) = -2x - 3y를 최소화하세요")
print("3. Adam과 SGD의 수렴 특성을 비교하고 언제 어떤 방법이 유리한지 설명하세요")
print("4. 다중 극값 함수에서 전역 최적화가 필요한 이유를 설명하세요")