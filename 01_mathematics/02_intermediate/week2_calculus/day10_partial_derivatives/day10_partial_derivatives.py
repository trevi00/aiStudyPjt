# Day 10: 편미분과 그래디언트
# 날짜: 2025-01-17
# 목표: 다변수 함수의 편미분, 그래디언트, 방향도함수, 최적화 기초 마스터하기

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import sympy as sp
import sys
import os
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d

# 상위 디렉토리의 utils 모듈 import
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.calculus_utils import NumericalDerivative

print("=== Day 10: 편미분과 그래디언트 실습 ===")

# 1. 편미분 기초 실습
print("\n1. 편미분 기초 실습")

class PartialDerivatives:
    """편미분 계산을 위한 클래스"""
    
    @staticmethod
    def partial_x(f, x, y, h=1e-7):
        """x에 대한 편미분"""
        return (f(x + h, y) - f(x - h, y)) / (2 * h)
    
    @staticmethod
    def partial_y(f, x, y, h=1e-7):
        """y에 대한 편미분"""
        return (f(x, y + h) - f(x, y - h)) / (2 * h)
    
    @staticmethod
    def partial_z(f, x, y, z, h=1e-7):
        """z에 대한 편미분 (3변수 함수용)"""
        return (f(x, y, z + h) - f(x, y, z - h)) / (2 * h)
    
    @staticmethod
    def gradient_2d(f, x, y, h=1e-7):
        """2D 그래디언트 계산"""
        fx = PartialDerivatives.partial_x(f, x, y, h)
        fy = PartialDerivatives.partial_y(f, x, y, h)
        return np.array([fx, fy])
    
    @staticmethod
    def gradient_3d(f, x, y, z, h=1e-7):
        """3D 그래디언트 계산"""
        fx = PartialDerivatives.partial_x(lambda a, b: f(a, b, z), x, y, h)
        fy = PartialDerivatives.partial_y(lambda a, b: f(a, y, b), x, z, h)
        fz = PartialDerivatives.partial_z(f, x, y, z, h)
        return np.array([fx, fy, fz])

def demonstrate_partial_derivatives():
    """편미분 기초 시연"""
    
    # 테스트 함수들
    def f1(x, y):
        return x**2 + y**2  # f(x,y) = x² + y²
    
    def f2(x, y):
        return x*y + np.sin(x) + np.cos(y)  # f(x,y) = xy + sin(x) + cos(y)
    
    def f3(x, y):
        return np.exp(x*y)  # f(x,y) = e^(xy)
    
    # 해석적 편미분 함수들
    def f1_x(x, y):
        return 2*x
    
    def f1_y(x, y):
        return 2*y
    
    def f2_x(x, y):
        return y + np.cos(x)
    
    def f2_y(x, y):
        return x - np.sin(y)
    
    def f3_x(x, y):
        return y * np.exp(x*y)
    
    def f3_y(x, y):
        return x * np.exp(x*y)
    
    functions = [
        (f1, f1_x, f1_y, "f(x,y) = x² + y²"),
        (f2, f2_x, f2_y, "f(x,y) = xy + sin(x) + cos(y)"),
        (f3, f3_x, f3_y, "f(x,y) = e^(xy)")
    ]
    
    test_points = [(1, 2), (0, 1), (-1, 0.5), (2, -1)]
    
    print("편미분 정확도 검증:")
    print("함수\t\t\t점\t\t수치∂f/∂x\t해석∂f/∂x\t오차\t\t수치∂f/∂y\t해석∂f/∂y\t오차")
    print("-" * 120)
    
    for func, fx_analytical, fy_analytical, name in functions:
        for x, y in test_points:
            # 수치적 편미분
            fx_numerical = PartialDerivatives.partial_x(func, x, y)
            fy_numerical = PartialDerivatives.partial_y(func, x, y)
            
            # 해석적 편미분
            fx_exact = fx_analytical(x, y)
            fy_exact = fy_analytical(x, y)
            
            # 오차
            error_x = abs(fx_numerical - fx_exact)
            error_y = abs(fy_numerical - fy_exact)
            
            print(f"{name[:20]:<20}\t({x},{y})\t\t{fx_numerical:.6f}\t{fx_exact:.6f}\t{error_x:.2e}\t{fy_numerical:.6f}\t{fy_exact:.6f}\t{error_y:.2e}")
    
    # 시각화
    x = np.linspace(-2, 2, 100)
    y = np.linspace(-2, 2, 100)
    X, Y = np.meshgrid(x, y)
    
    plt.figure(figsize=(18, 12))
    
    for i, (func, fx_analytical, fy_analytical, name) in enumerate(functions):
        Z = func(X, Y)
        
        # 원함수 3D 플롯
        ax1 = plt.subplot(3, 4, i*4 + 1, projection='3d')
        surf = ax1.plot_surface(X, Y, Z, cmap='viridis', alpha=0.7)
        ax1.set_title(f'{name}\n원함수')
        ax1.set_xlabel('x')
        ax1.set_ylabel('y')
        ax1.set_zlabel('z')
        
        # x에 대한 편미분 등위선
        plt.subplot(3, 4, i*4 + 2)
        Fx = fx_analytical(X, Y)
        contour_x = plt.contour(X, Y, Fx, levels=15)
        plt.colorbar(contour_x)
        plt.title(f'∂f/∂x')
        plt.xlabel('x')
        plt.ylabel('y')
        
        # y에 대한 편미분 등위선
        plt.subplot(3, 4, i*4 + 3)
        Fy = fy_analytical(X, Y)
        contour_y = plt.contour(X, Y, Fy, levels=15)
        plt.colorbar(contour_y)
        plt.title(f'∂f/∂y')
        plt.xlabel('x')
        plt.ylabel('y')
        
        # 그래디언트 벡터장
        plt.subplot(3, 4, i*4 + 4)
        # 더 성긴 격자로 벡터장 표시
        x_vec = np.linspace(-2, 2, 15)
        y_vec = np.linspace(-2, 2, 15)
        X_vec, Y_vec = np.meshgrid(x_vec, y_vec)
        
        Fx_vec = fx_analytical(X_vec, Y_vec)
        Fy_vec = fy_analytical(X_vec, Y_vec)
        
        # 벡터 크기로 색상 결정
        magnitude = np.sqrt(Fx_vec**2 + Fy_vec**2)
        
        plt.quiver(X_vec, Y_vec, Fx_vec, Fy_vec, magnitude, cmap='plasma', alpha=0.8)
        plt.colorbar(label='|∇f|')
        plt.title(f'그래디언트 벡터장')
        plt.xlabel('x')
        plt.ylabel('y')
    
    plt.tight_layout()
    plt.show()

demonstrate_partial_derivatives()

# 2. 그래디언트와 방향도함수
print("\n2. 그래디언트와 방향도함수")

def gradient_and_directional_derivative_demo():
    """그래디언트와 방향도함수 시연"""
    
    def f(x, y):
        return x**2 + 2*y**2  # 타원 파라볼로이드
    
    def gradient_analytical(x, y):
        return np.array([2*x, 4*y])
    
    def directional_derivative(grad, direction):
        """방향도함수 계산"""
        # 방향벡터 정규화
        unit_direction = direction / np.linalg.norm(direction)
        return np.dot(grad, unit_direction)
    
    # 특정 점에서 분석
    point = (1, 0.5)
    x0, y0 = point
    
    # 그래디언트 계산
    grad_numerical = PartialDerivatives.gradient_2d(f, x0, y0)
    grad_analytical = gradient_analytical(x0, y0)
    
    print(f"점 {point}에서의 그래디언트:")
    print(f"수치적: {grad_numerical}")
    print(f"해석적: {grad_analytical}")
    print(f"오차: {np.linalg.norm(grad_numerical - grad_analytical):.2e}")
    
    # 다양한 방향에서의 방향도함수
    angles = np.linspace(0, 2*np.pi, 16)
    directions = [(np.cos(angle), np.sin(angle)) for angle in angles]
    
    print(f"\n다양한 방향에서의 방향도함수:")
    print("각도(도)\t방향벡터\t\t방향도함수\t그래디언트·방향")
    print("-" * 80)
    
    directional_derivatives = []
    for i, (angle, direction) in enumerate(zip(angles, directions)):
        dir_deriv = directional_derivative(grad_analytical, direction)
        dot_product = np.dot(grad_analytical, direction)
        directional_derivatives.append(dir_deriv)
        
        angle_deg = np.degrees(angle)
        print(f"{angle_deg:6.1f}\t\t({direction[0]:5.2f}, {direction[1]:5.2f})\t{dir_deriv:8.4f}\t\t{dot_product:8.4f}")
    
    # 최대/최소 방향도함수
    grad_magnitude = np.linalg.norm(grad_analytical)
    max_direction = grad_analytical / grad_magnitude
    min_direction = -grad_analytical / grad_magnitude
    
    print(f"\n최대 방향도함수:")
    print(f"방향: {max_direction}")
    print(f"값: {grad_magnitude:.4f}")
    
    print(f"\n최소 방향도함수:")
    print(f"방향: {min_direction}")
    print(f"값: {-grad_magnitude:.4f}")
    
    # 시각화
    plt.figure(figsize=(15, 10))
    
    # 함수의 등위선과 그래디언트
    plt.subplot(2, 3, 1)
    x = np.linspace(-2, 2, 100)
    y = np.linspace(-2, 2, 100)
    X, Y = np.meshgrid(x, y)
    Z = f(X, Y)
    
    contour = plt.contour(X, Y, Z, levels=20)
    plt.colorbar(contour)
    
    # 그래디언트 벡터 표시
    plt.arrow(x0, y0, grad_analytical[0]*0.2, grad_analytical[1]*0.2, 
              head_width=0.1, head_length=0.1, fc='red', ec='red', linewidth=3)
    plt.plot(x0, y0, 'ro', markersize=10)
    
    plt.title(f'등위선과 그래디언트\n점 ({x0}, {y0})')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.axis('equal')
    plt.grid(True, alpha=0.3)
    
    # 방향도함수 극좌표 플롯
    plt.subplot(2, 3, 2, projection='polar')
    plt.plot(angles, directional_derivatives, 'b-', linewidth=2, label='방향도함수')
    plt.plot(angles, [grad_magnitude * np.cos(angle - np.arctan2(grad_analytical[1], grad_analytical[0])) for angle in angles], 
             'r--', linewidth=2, label='이론값')
    plt.title('방향도함수 (극좌표)')
    plt.legend()
    
    # 3D 곡면과 그래디언트
    ax3 = plt.subplot(2, 3, 3, projection='3d')
    ax3.plot_surface(X, Y, Z, alpha=0.6, cmap='viridis')
    
    # 특정 점에서 그래디언트 화살표
    z0 = f(x0, y0)
    ax3.quiver(x0, y0, z0, grad_analytical[0], grad_analytical[1], 0, 
               color='red', arrow_length_ratio=0.1, linewidth=3)
    ax3.scatter([x0], [y0], [z0], color='red', s=100)
    
    ax3.set_title('3D 곡면과 그래디언트')
    ax3.set_xlabel('x')
    ax3.set_ylabel('y')
    ax3.set_zlabel('z')
    
    # 방향별 기울기 비교
    plt.subplot(2, 3, 4)
    angle_degrees = np.degrees(angles)
    plt.plot(angle_degrees, directional_derivatives, 'bo-', linewidth=2, markersize=6)
    plt.axhline(y=grad_magnitude, color='r', linestyle='--', label=f'최대값: {grad_magnitude:.3f}')
    plt.axhline(y=-grad_magnitude, color='r', linestyle='--', label=f'최소값: {-grad_magnitude:.3f}')
    plt.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    
    plt.title('방향에 따른 방향도함수')
    plt.xlabel('방향 (도)')
    plt.ylabel('방향도함수')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # 그래디언트 벡터장
    plt.subplot(2, 3, 5)
    x_vec = np.linspace(-2, 2, 15)
    y_vec = np.linspace(-2, 2, 15)
    X_vec, Y_vec = np.meshgrid(x_vec, y_vec)
    
    Fx = 2*X_vec
    Fy = 4*Y_vec
    magnitude = np.sqrt(Fx**2 + Fy**2)
    
    plt.quiver(X_vec, Y_vec, Fx, Fy, magnitude, cmap='plasma', alpha=0.8)
    plt.colorbar(label='|∇f|')
    
    # 등위선 추가
    plt.contour(X, Y, Z, levels=10, colors='black', alpha=0.4, linewidths=0.5)
    plt.plot(x0, y0, 'ro', markersize=10)
    
    plt.title('그래디언트 벡터장')
    plt.xlabel('x')
    plt.ylabel('y')
    
    # 특정 방향들에서의 단면
    plt.subplot(2, 3, 6)
    
    # 그래디언트 방향 단면
    t = np.linspace(-1, 1, 100)
    grad_dir = grad_analytical / grad_magnitude
    x_grad = x0 + t * grad_dir[0]
    y_grad = y0 + t * grad_dir[1]
    z_grad = f(x_grad, y_grad)
    
    # 수직 방향 단면
    perp_dir = np.array([-grad_dir[1], grad_dir[0]])  # 수직 벡터
    x_perp = x0 + t * perp_dir[0]
    y_perp = y0 + t * perp_dir[1]
    z_perp = f(x_perp, y_perp)
    
    plt.plot(t, z_grad, 'r-', linewidth=2, label='그래디언트 방향')
    plt.plot(t, z_perp, 'b-', linewidth=2, label='수직 방향')
    plt.axvline(x=0, color='k', linestyle='--', alpha=0.5)
    
    plt.title('방향별 함수값 변화')
    plt.xlabel('거리')
    plt.ylabel('함수값')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return grad_magnitude

max_gradient = gradient_and_directional_derivative_demo()

# 3. 다변수 연쇄법칙
print("\n3. 다변수 연쇄법칙")

def multivariate_chain_rule_demo():
    """다변수 연쇄법칙 시연"""
    
    print("=== 3.1 경로를 따른 변화율 ===")
    
    # z = f(x, y) = x² + y², 경로: x = cos(t), y = sin(t)
    def f(x, y):
        return x**2 + y**2
    
    def path_x(t):
        return np.cos(t)
    
    def path_y(t):
        return np.sin(t)
    
    def path_x_prime(t):
        return -np.sin(t)
    
    def path_y_prime(t):
        return np.cos(t)
    
    def f_x(x, y):
        return 2*x
    
    def f_y(x, y):
        return 2*y
    
    # 연쇄법칙: dz/dt = ∂f/∂x * dx/dt + ∂f/∂y * dy/dt
    def chain_rule_analytical(t):
        x = path_x(t)
        y = path_y(t)
        return f_x(x, y) * path_x_prime(t) + f_y(x, y) * path_y_prime(t)
    
    def composite_function(t):
        return f(path_x(t), path_y(t))
    
    # 테스트 점들
    test_t = [0, np.pi/4, np.pi/2, np.pi, 3*np.pi/2]
    
    print("시간\tx(t)\t\ty(t)\t\tf(x,y)\t\t수치dz/dt\t연쇄법칙\t오차")
    print("-" * 90)
    
    for t in test_t:
        x = path_x(t)
        y = path_y(t)
        z = f(x, y)
        
        # 수치적 미분
        dz_dt_numerical = NumericalDerivative.central_difference(composite_function, t)
        
        # 연쇄법칙
        dz_dt_chain = chain_rule_analytical(t)
        
        error = abs(dz_dt_numerical - dz_dt_chain)
        
        print(f"{t:.3f}\t\t{x:.3f}\t\t{y:.3f}\t\t{z:.3f}\t\t{dz_dt_numerical:.6f}\t{dz_dt_chain:.6f}\t{error:.2e}")
    
    print("\n=== 3.2 좌표 변환에서의 연쇄법칙 ===")
    
    # 극좌표 변환: x = r cos(θ), y = r sin(θ)
    # f(x, y) = x² + y² = r²
    # ∂f/∂r = ∂f/∂x * ∂x/∂r + ∂f/∂y * ∂y/∂r
    
    def polar_to_cartesian(r, theta):
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        return x, y
    
    def f_polar(r, theta):
        x, y = polar_to_cartesian(r, theta)
        return f(x, y)
    
    def chain_rule_polar_r(r, theta):
        """∂f/∂r 연쇄법칙"""
        x, y = polar_to_cartesian(r, theta)
        dx_dr = np.cos(theta)
        dy_dr = np.sin(theta)
        return f_x(x, y) * dx_dr + f_y(x, y) * dy_dr
    
    def chain_rule_polar_theta(r, theta):
        """∂f/∂θ 연쇄법칙"""
        x, y = polar_to_cartesian(r, theta)
        dx_dtheta = -r * np.sin(theta)
        dy_dtheta = r * np.cos(theta)
        return f_x(x, y) * dx_dtheta + f_y(x, y) * dy_dtheta
    
    # 테스트
    test_coords = [(1, 0), (1, np.pi/4), (2, np.pi/2), (1.5, np.pi)]
    
    print("r\tθ\t\t수치∂f/∂r\t연쇄법칙\t오차\t\t수치∂f/∂θ\t연쇄법칙\t오차")
    print("-" * 100)
    
    for r, theta in test_coords:
        # 수치적 편미분
        df_dr_numerical = PartialDerivatives.partial_x(f_polar, r, theta)
        df_dtheta_numerical = PartialDerivatives.partial_y(f_polar, r, theta)
        
        # 연쇄법칙
        df_dr_chain = chain_rule_polar_r(r, theta)
        df_dtheta_chain = chain_rule_polar_theta(r, theta)
        
        error_r = abs(df_dr_numerical - df_dr_chain)
        error_theta = abs(df_dtheta_numerical - df_dtheta_chain)
        
        print(f"{r:.1f}\t{theta:.3f}\t\t{df_dr_numerical:.6f}\t{df_dr_chain:.6f}\t{error_r:.2e}\t\t{df_dtheta_numerical:.6f}\t{df_dtheta_chain:.6f}\t{error_theta:.2e}")
    
    # 시각화
    plt.figure(figsize=(15, 10))
    
    # 경로를 따른 함수값 변화
    plt.subplot(2, 3, 1)
    t_values = np.linspace(0, 2*np.pi, 1000)
    z_values = [composite_function(t) for t in t_values]
    dz_dt_values = [chain_rule_analytical(t) for t in t_values]
    
    plt.plot(t_values, z_values, 'b-', linewidth=2, label='f(x(t), y(t))')
    plt.title('경로를 따른 함수값')
    plt.xlabel('t')
    plt.ylabel('z')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # 연쇄법칙으로 계산한 dz/dt
    plt.subplot(2, 3, 2)
    plt.plot(t_values, dz_dt_values, 'r-', linewidth=2, label='dz/dt (연쇄법칙)')
    plt.title('연쇄법칙: dz/dt')
    plt.xlabel('t')
    plt.ylabel('dz/dt')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # 경로와 등위선
    plt.subplot(2, 3, 3)
    x = np.linspace(-2, 2, 100)
    y = np.linspace(-2, 2, 100)
    X, Y = np.meshgrid(x, y)
    Z = f(X, Y)
    
    contour = plt.contour(X, Y, Z, levels=15)
    plt.colorbar(contour)
    
    # 경로 표시
    x_path = [path_x(t) for t in t_values]
    y_path = [path_y(t) for t in t_values]
    plt.plot(x_path, y_path, 'r-', linewidth=3, label='경로: 단위원')
    
    # 몇 개 점에서 접선벡터
    sample_t = np.linspace(0, 2*np.pi, 8)
    for t in sample_t:
        x_t = path_x(t)
        y_t = path_y(t)
        dx_dt = path_x_prime(t)
        dy_dt = path_y_prime(t)
        
        plt.arrow(x_t, y_t, dx_dt*0.3, dy_dt*0.3, 
                 head_width=0.05, head_length=0.05, fc='blue', ec='blue', alpha=0.7)
    
    plt.title('경로와 등위선')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.axis('equal')
    plt.legend()
    
    # 극좌표에서 편미분
    plt.subplot(2, 3, 4)
    r_range = np.linspace(0.1, 2, 50)
    theta_range = np.linspace(0, 2*np.pi, 50)
    R, THETA = np.meshgrid(r_range, theta_range)
    
    # ∂f/∂r 값들
    df_dr_values = np.zeros_like(R)
    for i in range(R.shape[0]):
        for j in range(R.shape[1]):
            df_dr_values[i, j] = chain_rule_polar_r(R[i, j], THETA[i, j])
    
    contour_r = plt.contourf(R * np.cos(THETA), R * np.sin(THETA), df_dr_values, levels=15)
    plt.colorbar(contour_r)
    plt.title('∂f/∂r (극좌표)')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.axis('equal')
    
    # ∂f/∂θ 값들
    plt.subplot(2, 3, 5)
    df_dtheta_values = np.zeros_like(R)
    for i in range(R.shape[0]):
        for j in range(R.shape[1]):
            df_dtheta_values[i, j] = chain_rule_polar_theta(R[i, j], THETA[i, j])
    
    contour_theta = plt.contourf(R * np.cos(THETA), R * np.sin(THETA), df_dtheta_values, levels=15)
    plt.colorbar(contour_theta)
    plt.title('∂f/∂θ (극좌표)')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.axis('equal')
    
    # 3D 시각화: 경로를 따른 변화
    ax6 = plt.subplot(2, 3, 6, projection='3d')
    
    # 곡면
    x_3d = np.linspace(-2, 2, 50)
    y_3d = np.linspace(-2, 2, 50)
    X_3d, Y_3d = np.meshgrid(x_3d, y_3d)
    Z_3d = f(X_3d, Y_3d)
    
    ax6.plot_surface(X_3d, Y_3d, Z_3d, alpha=0.5, cmap='viridis')
    
    # 경로
    x_path_3d = np.array([path_x(t) for t in t_values])
    y_path_3d = np.array([path_y(t) for t in t_values])
    z_path_3d = np.array([composite_function(t) for t in t_values])
    
    ax6.plot(x_path_3d, y_path_3d, z_path_3d, 'r-', linewidth=4, label='경로')
    
    ax6.set_title('3D: 경로를 따른 함수값')
    ax6.set_xlabel('x')
    ax6.set_ylabel('y')
    ax6.set_zlabel('z')
    ax6.legend()
    
    plt.tight_layout()
    plt.show()

multivariate_chain_rule_demo()

# 4. 임계점과 최적화 기초
print("\n4. 임계점과 최적화 기초")

def critical_points_and_optimization():
    """임계점 찾기와 최적화 기초"""
    
    print("=== 4.1 임계점 분석 ===")
    
    # 테스트 함수: f(x, y) = x² - 2xy + 2y² - 2x + 2y + 1
    def f(x, y):
        return x**2 - 2*x*y + 2*y**2 - 2*x + 2*y + 1
    
    def f_x(x, y):
        return 2*x - 2*y - 2
    
    def f_y(x, y):
        return -2*x + 4*y + 2
    
    def f_xx(x, y):
        return 2
    
    def f_yy(x, y):
        return 4
    
    def f_xy(x, y):
        return -2
    
    # 임계점 찾기 (해석적)
    # f_x = 2x - 2y - 2 = 0
    # f_y = -2x + 4y + 2 = 0
    # 해: x = 1, y = 0
    
    critical_point = (1, 0)
    x_c, y_c = critical_point
    
    print(f"임계점: {critical_point}")
    print(f"∂f/∂x at critical point: {f_x(x_c, y_c)}")
    print(f"∂f/∂y at critical point: {f_y(x_c, y_c)}")
    
    # 2차 도함수 판정법
    D = f_xx(x_c, y_c) * f_yy(x_c, y_c) - (f_xy(x_c, y_c))**2
    fxx_value = f_xx(x_c, y_c)
    
    print(f"\n2차 도함수 판정법:")
    print(f"f_xx = {fxx_value}")
    print(f"f_yy = {f_yy(x_c, y_c)}")
    print(f"f_xy = {f_xy(x_c, y_c)}")
    print(f"판별식 D = f_xx * f_yy - (f_xy)² = {D}")
    
    if D > 0 and fxx_value > 0:
        classification = "극소점 (Local Minimum)"
    elif D > 0 and fxx_value < 0:
        classification = "극대점 (Local Maximum)"
    elif D < 0:
        classification = "안장점 (Saddle Point)"
    else:
        classification = "판정불가"
    
    print(f"분류: {classification}")
    print(f"임계점에서의 함수값: f({x_c}, {y_c}) = {f(x_c, y_c)}")
    
    print("\n=== 4.2 경사하강법 시뮬레이션 ===")
    
    def gradient_descent(start_point, learning_rate=0.1, max_iterations=100, tolerance=1e-6):
        """경사하강법 구현"""
        x, y = start_point
        path = [(x, y)]
        
        for i in range(max_iterations):
            # 그래디언트 계산
            grad_x = f_x(x, y)
            grad_y = f_y(x, y)
            grad_magnitude = np.sqrt(grad_x**2 + grad_y**2)
            
            # 수렴 조건 확인
            if grad_magnitude < tolerance:
                print(f"수렴! 반복: {i}, 그래디언트 크기: {grad_magnitude:.2e}")
                break
            
            # 업데이트
            x = x - learning_rate * grad_x
            y = y - learning_rate * grad_y
            path.append((x, y))
            
            if i % 10 == 0:
                print(f"반복 {i}: ({x:.4f}, {y:.4f}), f = {f(x, y):.4f}, |∇f| = {grad_magnitude:.4f}")
        
        return path, (x, y)
    
    # 여러 시작점에서 경사하강법 실행
    start_points = [(3, 3), (-2, -1), (0, 2), (2, -2)]
    all_paths = []
    
    for start in start_points:
        print(f"\n시작점: {start}")
        path, final_point = gradient_descent(start, learning_rate=0.1)
        all_paths.append(path)
        print(f"최종점: ({final_point[0]:.4f}, {final_point[1]:.4f})")
        print(f"최종 함수값: {f(final_point[0], final_point[1]):.6f}")
    
    print("\n=== 4.3 라그랑주 승수법 예제 ===")
    
    # 예제: f(x, y) = x² + y² 최소화, 제약조건: x + y = 1
    def objective(x, y):
        return x**2 + y**2
    
    def constraint(x, y):
        return x + y - 1
    
    # 라그랑주 조건: ∇f = λ∇g
    # ∇f = (2x, 2y), ∇g = (1, 1)
    # 2x = λ, 2y = λ, x + y = 1
    # 해: x = y = 0.5, λ = 1
    
    lagrange_solution = (0.5, 0.5)
    lambda_value = 1
    
    print(f"라그랑주 승수법 해: {lagrange_solution}")
    print(f"라그랑주 승수 λ: {lambda_value}")
    print(f"목적함수 값: {objective(0.5, 0.5)}")
    print(f"제약조건 확인: x + y - 1 = {constraint(0.5, 0.5)}")
    
    # 시각화
    plt.figure(figsize=(20, 15))
    
    # 함수의 3D 표면
    ax1 = plt.subplot(3, 4, 1, projection='3d')
    x = np.linspace(-3, 4, 50)
    y = np.linspace(-3, 4, 50)
    X, Y = np.meshgrid(x, y)
    Z = f(X, Y)
    
    surf = ax1.plot_surface(X, Y, Z, alpha=0.6, cmap='viridis')
    ax1.scatter([x_c], [y_c], [f(x_c, y_c)], color='red', s=100, label='임계점')
    ax1.set_title('함수 f(x,y) = x² - 2xy + 2y² - 2x + 2y + 1')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_zlabel('z')
    ax1.legend()
    
    # 등위선과 임계점
    plt.subplot(3, 4, 2)
    contour = plt.contour(X, Y, Z, levels=20)
    plt.colorbar(contour)
    plt.plot(x_c, y_c, 'ro', markersize=10, label='임계점 (극소점)')
    
    # 그래디언트 벡터장
    x_vec = np.linspace(-3, 4, 15)
    y_vec = np.linspace(-3, 4, 15)
    X_vec, Y_vec = np.meshgrid(x_vec, y_vec)
    Fx = f_x(X_vec, Y_vec)
    Fy = f_y(X_vec, Y_vec)
    
    # 그래디언트 크기로 정규화
    magnitude = np.sqrt(Fx**2 + Fy**2)
    Fx_norm = Fx / (magnitude + 1e-8)
    Fy_norm = Fy / (magnitude + 1e-8)
    
    plt.quiver(X_vec, Y_vec, Fx_norm, Fy_norm, magnitude, cmap='plasma', alpha=0.7)
    
    plt.title('등위선과 그래디언트 벡터장')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    
    # 경사하강법 경로들
    plt.subplot(3, 4, 3)
    plt.contour(X, Y, Z, levels=20, alpha=0.5)
    
    colors = ['red', 'blue', 'green', 'purple']
    for i, (path, color) in enumerate(zip(all_paths, colors)):
        path_x = [p[0] for p in path]
        path_y = [p[1] for p in path]
        plt.plot(path_x, path_y, color=color, linewidth=2, marker='o', markersize=3, 
                label=f'시작점 {start_points[i]}')
        plt.plot(path_x[0], path_y[0], 'o', color=color, markersize=8)  # 시작점
        plt.plot(path_x[-1], path_y[-1], 's', color=color, markersize=8)  # 끝점
    
    plt.plot(x_c, y_c, 'ko', markersize=10, label='이론적 최소점')
    plt.title('경사하강법 수렴 경로')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # 함수값 감소 과정
    plt.subplot(3, 4, 4)
    for i, (path, color) in enumerate(zip(all_paths, colors)):
        function_values = [f(p[0], p[1]) for p in path]
        plt.semilogy(function_values, color=color, linewidth=2, 
                    label=f'시작점 {start_points[i]}')
    
    plt.axhline(y=f(x_c, y_c), color='black', linestyle='--', label='이론적 최솟값')
    plt.title('경사하강법: 함수값 감소')
    plt.xlabel('반복 횟수')
    plt.ylabel('함수값 (log scale)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 헤시안 행렬 분석
    plt.subplot(3, 4, 5)
    # 임계점 주변에서 헤시안 행렬의 고유값
    H = np.array([[f_xx(x_c, y_c), f_xy(x_c, y_c)],
                  [f_xy(x_c, y_c), f_yy(x_c, y_c)]])
    
    eigenvalues, eigenvectors = np.linalg.eig(H)
    
    print(f"\n헤시안 행렬:")
    print(H)
    print(f"고유값: {eigenvalues}")
    print(f"고유벡터:")
    print(eigenvectors)
    
    # 주축 방향 시각화
    scale = 0.5
    for i, (eigenval, eigenvec) in enumerate(zip(eigenvalues, eigenvectors.T)):
        plt.arrow(x_c, y_c, eigenvec[0]*scale, eigenvec[1]*scale, 
                 head_width=0.1, head_length=0.1, 
                 color='red' if i == 0 else 'blue',
                 linewidth=3, label=f'고유벡터 {i+1} (λ={eigenval:.1f})')
    
    # 등위선 추가
    x_local = np.linspace(x_c-1, x_c+1, 50)
    y_local = np.linspace(y_c-1, y_c+1, 50)
    X_local, Y_local = np.meshgrid(x_local, y_local)
    Z_local = f(X_local, Y_local)
    
    plt.contour(X_local, Y_local, Z_local, levels=15, alpha=0.5)
    plt.plot(x_c, y_c, 'ko', markersize=10)
    
    plt.title('헤시안 행렬의 고유벡터')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.axis('equal')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 라그랑주 승수법 시각화
    plt.subplot(3, 4, 6)
    x_lag = np.linspace(-0.5, 1.5, 100)
    y_lag = np.linspace(-0.5, 1.5, 100)
    X_lag, Y_lag = np.meshgrid(x_lag, y_lag)
    Z_obj = objective(X_lag, Y_lag)
    
    # 목적함수 등위선
    contour_obj = plt.contour(X_lag, Y_lag, Z_obj, levels=15, colors='blue', alpha=0.6)
    plt.clabel(contour_obj, inline=True, fontsize=8)
    
    # 제약조건 직선
    x_constraint = np.linspace(-0.5, 1.5, 100)
    y_constraint = 1 - x_constraint
    plt.plot(x_constraint, y_constraint, 'r-', linewidth=3, label='제약조건: x + y = 1')
    
    # 라그랑주 해
    plt.plot(0.5, 0.5, 'go', markersize=12, label='라그랑주 해')
    
    plt.title('라그랑주 승수법')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    
    # 단면도들
    plt.subplot(3, 4, 7)
    # x 방향 단면 (y = y_c)
    x_section = np.linspace(-3, 4, 100)
    z_x_section = f(x_section, y_c)
    plt.plot(x_section, z_x_section, 'b-', linewidth=2, label=f'y = {y_c} 단면')
    plt.axvline(x=x_c, color='red', linestyle='--', label='임계점')
    
    plt.title('x 방향 단면')
    plt.xlabel('x')
    plt.ylabel('f(x, y_c)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(3, 4, 8)
    # y 방향 단면 (x = x_c)
    y_section = np.linspace(-3, 4, 100)
    z_y_section = f(x_c, y_section)
    plt.plot(y_section, z_y_section, 'g-', linewidth=2, label=f'x = {x_c} 단면')
    plt.axvline(x=y_c, color='red', linestyle='--', label='임계점')
    
    plt.title('y 방향 단면')
    plt.xlabel('y')
    plt.ylabel('f(x_c, y)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 다양한 학습률에서의 수렴성
    plt.subplot(3, 4, 9)
    learning_rates = [0.01, 0.05, 0.1, 0.2, 0.3]
    start = (3, 3)
    
    for lr in learning_rates:
        path, _ = gradient_descent(start, learning_rate=lr, max_iterations=50, tolerance=1e-8)
        function_values = [f(p[0], p[1]) for p in path]
        plt.semilogy(function_values, linewidth=2, label=f'lr = {lr}')
    
    plt.axhline(y=f(x_c, y_c), color='black', linestyle='--', label='최솟값')
    plt.title('학습률에 따른 수렴성')
    plt.xlabel('반복 횟수')
    plt.ylabel('함수값')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 그래디언트 크기 분포
    plt.subplot(3, 4, 10)
    gradient_magnitude = np.sqrt(f_x(X, Y)**2 + f_y(X, Y)**2)
    contour_grad = plt.contourf(X, Y, gradient_magnitude, levels=20, cmap='hot')
    plt.colorbar(contour_grad, label='|∇f|')
    plt.plot(x_c, y_c, 'ko', markersize=10, label='임계점')
    
    plt.title('그래디언트 크기 분포')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    
    # 수치적 vs 해석적 편미분 정확도
    plt.subplot(3, 4, 11)
    test_points_grid = [(i, j) for i in np.linspace(-2, 3, 6) for j in np.linspace(-2, 3, 6)]
    
    errors_x = []
    errors_y = []
    
    for x_test, y_test in test_points_grid:
        # 수치적 편미분
        fx_numerical = PartialDerivatives.partial_x(f, x_test, y_test)
        fy_numerical = PartialDerivatives.partial_y(f, x_test, y_test)
        
        # 해석적 편미분
        fx_analytical = f_x(x_test, y_test)
        fy_analytical = f_y(x_test, y_test)
        
        errors_x.append(abs(fx_numerical - fx_analytical))
        errors_y.append(abs(fy_numerical - fy_analytical))
    
    plt.semilogy(errors_x, 'bo-', label='∂f/∂x 오차', markersize=4)
    plt.semilogy(errors_y, 'ro-', label='∂f/∂y 오차', markersize=4)
    
    plt.title('수치 편미분 정확도')
    plt.xlabel('테스트 점 인덱스')
    plt.ylabel('절대 오차')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 안장점 예시
    plt.subplot(3, 4, 12)
    def saddle_function(x, y):
        return x**2 - y**2  # 전형적인 안장점 함수
    
    X_saddle, Y_saddle = np.meshgrid(np.linspace(-2, 2, 50), np.linspace(-2, 2, 50))
    Z_saddle = saddle_function(X_saddle, Y_saddle)
    
    contour_saddle = plt.contour(X_saddle, Y_saddle, Z_saddle, levels=20)
    plt.colorbar(contour_saddle)
    plt.plot(0, 0, 'ro', markersize=10, label='안장점 (0,0)')
    
    plt.title('안장점 예시: f(x,y) = x² - y²')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    
    plt.tight_layout()
    plt.show()
    
    return critical_point, classification

critical_result = critical_points_and_optimization()

# 5. 실제 응용: 간단한 머신러닝 예제
print("\n5. 실제 응용: 간단한 머신러닝 예제")

def machine_learning_gradient_example():
    """머신러닝에서의 그래디언트 활용 예제"""
    
    print("=== 선형 회귀에서의 그래디언트 ===")
    
    # 가상의 데이터 생성
    np.random.seed(42)
    n_samples = 20
    X = np.random.uniform(-3, 3, n_samples)
    true_w = 2.0
    true_b = 1.0
    noise = np.random.normal(0, 0.5, n_samples)
    y = true_w * X + true_b + noise
    
    print(f"실제 파라미터: w = {true_w}, b = {true_b}")
    print(f"데이터 개수: {n_samples}")
    
    # 손실함수: MSE
    def loss_function(w, b):
        predictions = w * X + b
        mse = np.mean((predictions - y)**2)
        return mse
    
    # 그래디언트 계산 (해석적)
    def compute_gradients(w, b):
        predictions = w * X + b
        dw = 2 * np.mean(X * (predictions - y))
        db = 2 * np.mean(predictions - y)
        return dw, db
    
    # 경사하강법으로 최적화
    def gradient_descent_linear_regression(learning_rate=0.1, max_iterations=100):
        w = 0.0  # 초기 가중치
        b = 0.0  # 초기 편향
        
        history = {'w': [w], 'b': [b], 'loss': [loss_function(w, b)]}
        
        for i in range(max_iterations):
            dw, db = compute_gradients(w, b)
            
            w = w - learning_rate * dw
            b = b - learning_rate * db
            
            current_loss = loss_function(w, b)
            
            history['w'].append(w)
            history['b'].append(b)
            history['loss'].append(current_loss)
            
            if i % 10 == 0:
                print(f"반복 {i}: w = {w:.4f}, b = {b:.4f}, loss = {current_loss:.4f}")
        
        return w, b, history
    
    # 최적화 실행
    final_w, final_b, history = gradient_descent_linear_regression(learning_rate=0.1, max_iterations=100)
    
    print(f"\n최적화 결과:")
    print(f"학습된 파라미터: w = {final_w:.4f}, b = {final_b:.4f}")
    print(f"실제 파라미터: w = {true_w:.4f}, b = {true_b:.4f}")
    print(f"최종 손실: {history['loss'][-1]:.6f}")
    
    # 수치적 그래디언트와 해석적 그래디언트 비교
    def numerical_gradient(w, b, h=1e-7):
        dw = (loss_function(w + h, b) - loss_function(w - h, b)) / (2 * h)
        db = (loss_function(w, b + h) - loss_function(w, b - h)) / (2 * h)
        return dw, db
    
    test_w, test_b = 1.5, 0.8
    analytical_dw, analytical_db = compute_gradients(test_w, test_b)
    numerical_dw, numerical_db = numerical_gradient(test_w, test_b)
    
    print(f"\n그래디언트 검증 (w={test_w}, b={test_b}):")
    print(f"해석적 dw: {analytical_dw:.6f}, 수치적 dw: {numerical_dw:.6f}, 오차: {abs(analytical_dw - numerical_dw):.2e}")
    print(f"해석적 db: {analytical_db:.6f}, 수치적 db: {numerical_db:.6f}, 오차: {abs(analytical_db - numerical_db):.2e}")
    
    # 시각화
    plt.figure(figsize=(15, 12))
    
    # 데이터와 학습된 모델
    plt.subplot(3, 3, 1)
    plt.scatter(X, y, color='blue', alpha=0.6, label='실제 데이터')
    
    # 실제 함수
    x_line = np.linspace(-3, 3, 100)
    y_true = true_w * x_line + true_b
    plt.plot(x_line, y_true, 'g--', linewidth=2, label=f'실제: y = {true_w}x + {true_b}')
    
    # 학습된 함수
    y_learned = final_w * x_line + final_b
    plt.plot(x_line, y_learned, 'r-', linewidth=2, label=f'학습: y = {final_w:.2f}x + {final_b:.2f}')
    
    plt.title('선형 회귀 결과')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 손실함수 변화
    plt.subplot(3, 3, 2)
    plt.plot(history['loss'], 'b-', linewidth=2)
    plt.title('손실함수 감소')
    plt.xlabel('반복 횟수')
    plt.ylabel('MSE 손실')
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    
    # 파라미터 수렴 과정
    plt.subplot(3, 3, 3)
    plt.plot(history['w'], 'r-', linewidth=2, label='w (기울기)')
    plt.plot(history['b'], 'b-', linewidth=2, label='b (절편)')
    plt.axhline(y=true_w, color='red', linestyle='--', alpha=0.7, label=f'실제 w = {true_w}')
    plt.axhline(y=true_b, color='blue', linestyle='--', alpha=0.7, label=f'실제 b = {true_b}')
    plt.title('파라미터 수렴')
    plt.xlabel('반복 횟수')
    plt.ylabel('파라미터 값')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 손실함수의 등위선과 최적화 경로
    plt.subplot(3, 3, 4)
    w_range = np.linspace(-1, 4, 50)
    b_range = np.linspace(-2, 3, 50)
    W, B = np.meshgrid(w_range, b_range)
    
    # 손실함수 값들 계산
    LOSS = np.zeros_like(W)
    for i in range(W.shape[0]):
        for j in range(W.shape[1]):
            LOSS[i, j] = loss_function(W[i, j], B[i, j])
    
    contour = plt.contour(W, B, LOSS, levels=20)
    plt.colorbar(contour, label='Loss')
    
    # 최적화 경로
    plt.plot(history['w'], history['b'], 'ro-', markersize=3, linewidth=2, label='경사하강법 경로')
    plt.plot(history['w'][0], history['b'][0], 'go', markersize=10, label='시작점')
    plt.plot(history['w'][-1], history['b'][-1], 'ro', markersize=10, label='최종점')
    plt.plot(true_w, true_b, 'k*', markersize=15, label='실제 최적점')
    
    plt.title('손실함수 등위선과 최적화 경로')
    plt.xlabel('w (기울기)')
    plt.ylabel('b (절편)')
    plt.legend()
    
    # 그래디언트 벡터장
    plt.subplot(3, 3, 5)
    w_vec = np.linspace(-1, 4, 15)
    b_vec = np.linspace(-2, 3, 15)
    W_vec, B_vec = np.meshgrid(w_vec, b_vec)
    
    DW = np.zeros_like(W_vec)
    DB = np.zeros_like(B_vec)
    
    for i in range(W_vec.shape[0]):
        for j in range(W_vec.shape[1]):
            dw, db = compute_gradients(W_vec[i, j], B_vec[i, j])
            DW[i, j] = dw
            DB[i, j] = db
    
    magnitude = np.sqrt(DW**2 + DB**2)
    plt.quiver(W_vec, B_vec, DW, DB, magnitude, cmap='viridis', alpha=0.7)
    plt.colorbar(label='|∇Loss|')
    
    plt.plot(true_w, true_b, 'r*', markersize=15, label='최적점')
    plt.title('손실함수의 그래디언트 벡터장')
    plt.xlabel('w')
    plt.ylabel('b')
    plt.legend()
    
    # 잔차 분석
    plt.subplot(3, 3, 6)
    final_predictions = final_w * X + final_b
    residuals = y - final_predictions
    
    plt.scatter(final_predictions, residuals, alpha=0.6)
    plt.axhline(y=0, color='red', linestyle='--')
    plt.title('잔차 분석')
    plt.xlabel('예측값')
    plt.ylabel('잔차 (실제 - 예측)')
    plt.grid(True, alpha=0.3)
    
    # 학습률에 따른 수렴성 비교
    plt.subplot(3, 3, 7)
    learning_rates = [0.01, 0.05, 0.1, 0.2]
    
    for lr in learning_rates:
        w_temp = 0.0
        b_temp = 0.0
        losses = []
        
        for _ in range(50):
            dw, db = compute_gradients(w_temp, b_temp)
            w_temp -= lr * dw
            b_temp -= lr * db
            losses.append(loss_function(w_temp, b_temp))
        
        plt.semilogy(losses, linewidth=2, label=f'lr = {lr}')
    
    plt.title('학습률에 따른 수렴성')
    plt.xlabel('반복 횟수')
    plt.ylabel('손실 (log scale)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 3D 손실함수 표면
    ax8 = plt.subplot(3, 3, 8, projection='3d')
    
    # 더 성긴 격자로 3D 플롯
    w_3d = np.linspace(-1, 4, 30)
    b_3d = np.linspace(-2, 3, 30)
    W_3d, B_3d = np.meshgrid(w_3d, b_3d)
    LOSS_3d = np.zeros_like(W_3d)
    
    for i in range(W_3d.shape[0]):
        for j in range(W_3d.shape[1]):
            LOSS_3d[i, j] = loss_function(W_3d[i, j], B_3d[i, j])
    
    surf = ax8.plot_surface(W_3d, B_3d, LOSS_3d, alpha=0.6, cmap='viridis')
    
    # 최적화 경로를 3D에서 표시
    loss_path = [loss_function(w, b) for w, b in zip(history['w'], history['b'])]
    ax8.plot(history['w'], history['b'], loss_path, 'r-', linewidth=3, label='최적화 경로')
    
    ax8.set_title('3D 손실함수와 최적화 경로')
    ax8.set_xlabel('w')
    ax8.set_ylabel('b')
    ax8.set_zlabel('Loss')
    
    # 다른 초기값에서의 수렴
    plt.subplot(3, 3, 9)
    
    initial_points = [(3, 2), (-1, -1), (1, 3), (4, 0)]
    colors = ['red', 'blue', 'green', 'purple']
    
    for (init_w, init_b), color in zip(initial_points, colors):
        w_temp, b_temp = init_w, init_b
        path_w, path_b = [w_temp], [b_temp]
        
        for _ in range(30):
            dw, db = compute_gradients(w_temp, b_temp)
            w_temp -= 0.1 * dw
            b_temp -= 0.1 * db
            path_w.append(w_temp)
            path_b.append(b_temp)
        
        plt.plot(path_w, path_b, color=color, linewidth=2, 
                label=f'시작점 ({init_w}, {init_b})')
        plt.plot(init_w, init_b, 'o', color=color, markersize=8)
        plt.plot(path_w[-1], path_b[-1], 's', color=color, markersize=8)
    
    plt.contour(W, B, LOSS, levels=15, alpha=0.5)
    plt.plot(true_w, true_b, 'k*', markersize=15, label='실제 최적점')
    
    plt.title('다양한 초기값에서의 수렴')
    plt.xlabel('w')
    plt.ylabel('b')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    plt.show()
    
    print(f"\n=== 성능 지표 ===")
    print(f"R² 스코어: {1 - np.sum(residuals**2) / np.sum((y - np.mean(y))**2):.4f}")
    print(f"RMSE: {np.sqrt(np.mean(residuals**2)):.4f}")
    print(f"MAE: {np.mean(np.abs(residuals)):.4f}")

machine_learning_gradient_example()

# 6. 종합 정리
print("\n6. 종합 정리")

def summarize_day10():
    """Day 10 학습 내용 종합 정리"""
    
    summary = {
        '핵심 개념': [
            '편미분: 한 변수를 고정하고 다른 변수에 대한 미분',
            '그래디언트: 모든 편미분을 모은 벡터, 최대 증가 방향',
            '방향도함수: 특정 방향으로의 변화율',
            '다변수 연쇄법칙: 합성함수의 편미분',
            '임계점: 그래디언트가 0인 점',
            '헤시안 행렬: 2차 편미분들의 행렬'
        ],
        '실습한 기법들': [
            '수치적 편미분과 해석적 편미분 비교',
            '3D 곡면과 등위선 시각화',
            '그래디언트 벡터장 표시',
            '방향도함수의 극좌표 표현',
            '경사하강법 최적화',
            '라그랑주 승수법'
        ],
        '기하학적 해석': [
            '편미분 = 접평면의 기울기',
            '그래디언트 = 등위선에 수직인 벡터',
            '방향도함수 = 그래디언트의 투영',
            '임계점 = 접평면이 수평인 점',
            '헤시안 = 곡률 정보'
        ],
        '실제 응용': [
            '머신러닝: 경사하강법, 역전파',
            '물리학: 전기장, 온도 전도',
            '경제학: 한계 효용, 최적화',
            '이미지 처리: 엣지 검출',
            '제약 최적화: 라그랑주 승수법'
        ]
    }
    
    print("=== Day 10 학습 완료 요약 ===")
    
    for category, items in summary.items():
        print(f"\n📌 {category}:")
        for i, item in enumerate(items, 1):
            print(f"   {i}. {item}")
    
    print(f"\n✅ 완료된 실습:")
    print(f"   • 편미분 기초: 3가지 함수에서 정확도 검증")
    print(f"   • 그래디언트와 방향도함수: 극좌표 표현까지")
    print(f"   • 다변수 연쇄법칙: 경로 따라 변화율, 좌표변환")
    print(f"   • 임계점 분석: 2차 도함수 판정법, 헤시안 행렬")
    print(f"   • 경사하강법: 여러 시작점, 학습률 비교")
    print(f"   • 라그랑주 승수법: 제약 조건부 최적화")
    print(f"   • 머신러닝 응용: 선형회귀 완전 구현")
    
    print(f"\n🎯 핵심 성취:")
    print(f"   • 다변수 함수의 변화율을 완전히 이해")
    print(f"   • 그래디언트의 기하학적 의미 완전 파악")
    print(f"   • 최적화 알고리즘의 원리 이해")
    print(f"   • 머신러닝에서의 그래디언트 역할 체험")
    
    print(f"\n🚀 다음 학습 목표 (Day 11):")
    print(f"   연쇄법칙과 역전파 - 딥러닝의 핵심 원리!")
    print(f"   • 심화된 다변수 연쇄법칙")
    print(f"   • 신경망 역전파 완전 구현")
    print(f"   • 자동 미분의 원리")
    print(f"   • 계산 그래프와 동적 미분")

summarize_day10()

print("\n=== Day 10 실습 완료! ===")
print("다변수 함수의 편미분과 그래디언트를 완전히 마스터했습니다!")
print("이제 머신러닝의 핵심인 그래디언트 기반 최적화를 이해하게 되었습니다.")
print("내일은 신경망 역전파의 완전한 구현을 통해 딥러닝의 수학적 기초를 다지겠습니다!")

# 과제
print("\n=== 과제 ===")
print("1. f(x,y) = e^(x²+y²)의 점 (1,1)에서 방향 (3,4)로의 방향도함수를 구하세요")
print("2. 제약조건 x² + y² = 4 하에서 f(x,y) = x + 2y의 최댓값과 최솟값을 라그랑주 승수법으로 구하세요")  
print("3. 함수 f(x,y) = x³ - 3xy + y³의 모든 임계점을 찾고 각각의 성질을 판별하세요")
print("4. 경사하강법으로 f(x,y) = (x-1)² + 2(y+2)²를 최소화하는 과정을 구현하세요")