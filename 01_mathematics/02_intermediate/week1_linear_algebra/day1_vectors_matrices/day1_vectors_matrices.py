#!/usr/bin/env python3
"""
Day 1 실습: 벡터와 행렬 기초
선형대수의 기본 개념인 벡터와 행렬의 정의, 연산, 기하학적 해석을 실습
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from matplotlib.patches import FancyArrowPatch
from matplotlib.patches import Polygon
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.figsize'] = (12, 8)

class VectorOperations:
    """벡터 연산 클래스"""
    
    @staticmethod
    def vector_norm(v, p=2):
        """벡터 노름 계산"""
        if p == 2:  # L2 노름 (유클리드)
            return np.sqrt(np.sum(v**2))
        elif p == 1:  # L1 노름 (맨하탄)
            return np.sum(np.abs(v))
        elif p == np.inf:  # L∞ 노름 (최대값)
            return np.max(np.abs(v))
        else:  # 일반 Lp 노름
            return (np.sum(np.abs(v)**p))**(1/p)
    
    @staticmethod
    def normalize(v):
        """벡터 정규화 (단위벡터로 변환)"""
        norm = VectorOperations.vector_norm(v)
        if norm == 0:
            return v
        return v / norm
    
    @staticmethod
    def angle_between_vectors(u, v):
        """두 벡터 사이의 각도 계산 (라디안)"""
        cos_angle = np.dot(u, v) / (VectorOperations.vector_norm(u) * VectorOperations.vector_norm(v))
        # 수치적 오류 방지
        cos_angle = np.clip(cos_angle, -1, 1)
        return np.arccos(cos_angle)
    
    @staticmethod
    def project_vector(u, v):
        """벡터 u를 벡터 v에 투영"""
        return (np.dot(u, v) / np.dot(v, v)) * v
    
    @staticmethod
    def cross_product_2d(u, v):
        """2D 벡터의 외적 (스칼라 값)"""
        return u[0] * v[1] - u[1] * v[0]

class MatrixOperations:
    """행렬 연산 클래스"""
    
    @staticmethod
    def matrix_multiply_manual(A, B):
        """행렬 곱셈 수동 구현"""
        m, n = A.shape
        n2, p = B.shape
        
        if n != n2:
            raise ValueError("행렬 곱셈 불가: A의 열 수 ≠ B의 행 수")
        
        C = np.zeros((m, p))
        for i in range(m):
            for j in range(p):
                for k in range(n):
                    C[i, j] += A[i, k] * B[k, j]
        
        return C
    
    @staticmethod
    def transpose_manual(A):
        """전치행렬 수동 구현"""
        m, n = A.shape
        AT = np.zeros((n, m))
        for i in range(m):
            for j in range(n):
                AT[j, i] = A[i, j]
        return AT
    
    @staticmethod
    def is_symmetric(A, tol=1e-10):
        """대칭행렬인지 확인"""
        return np.allclose(A, A.T, atol=tol)
    
    @staticmethod
    def is_orthogonal(A, tol=1e-10):
        """직교행렬인지 확인"""
        n = A.shape[0]
        if A.shape[0] != A.shape[1]:
            return False
        identity = np.eye(n)
        return np.allclose(A @ A.T, identity, atol=tol)
    
    @staticmethod
    def matrix_rank_manual(A, tol=1e-10):
        """행렬의 계수 계산 (간단한 구현)"""
        # SVD를 이용한 계수 계산
        U, s, Vt = np.linalg.svd(A)
        return np.sum(s > tol)

def demonstrate_vector_basics():
    """벡터 기초 개념 시연"""
    print("=== 벡터 기초 개념 ===\n")
    
    # 벡터 정의
    v1 = np.array([3, 4])
    v2 = np.array([1, -2])
    v3 = np.array([2, 1, 3])
    
    print(f"2D 벡터 v1: {v1}")
    print(f"2D 벡터 v2: {v2}")
    print(f"3D 벡터 v3: {v3}")
    
    # 벡터 노름 계산
    norm_l1 = VectorOperations.vector_norm(v1, 1)
    norm_l2 = VectorOperations.vector_norm(v1, 2)
    norm_inf = VectorOperations.vector_norm(v1, np.inf)
    
    print(f"\nv1의 노름:")
    print(f"  L1 노름 (맨하탄): {norm_l1}")
    print(f"  L2 노름 (유클리드): {norm_l2}")
    print(f"  L∞ 노름 (최대값): {norm_inf}")
    
    # 단위벡터
    v1_normalized = VectorOperations.normalize(v1)
    print(f"\nv1의 단위벡터: {v1_normalized}")
    print(f"단위벡터의 크기: {VectorOperations.vector_norm(v1_normalized)}")
    
    # 벡터 사이의 각도
    angle_rad = VectorOperations.angle_between_vectors(v1, v2)
    angle_deg = np.degrees(angle_rad)
    print(f"\nv1과 v2 사이의 각도: {angle_deg:.2f}도")
    
    # 내적과 외적
    dot_product = np.dot(v1, v2)
    cross_2d = VectorOperations.cross_product_2d(v1, v2)
    
    print(f"\n내적 v1·v2: {dot_product}")
    print(f"2D 외적 v1×v2: {cross_2d}")
    
    # 투영
    proj_v1_on_v2 = VectorOperations.project_vector(v1, v2)
    print(f"\nv1을 v2에 투영: {proj_v1_on_v2}")

def demonstrate_vector_operations():
    """벡터 연산 시연"""
    print("\n=== 벡터 연산 ===\n")
    
    # 벡터 정의
    u = np.array([2, 3])
    v = np.array([1, -1])
    
    # 기본 연산
    addition = u + v
    subtraction = u - v
    scalar_mult = 2.5 * u
    
    print(f"벡터 u: {u}")
    print(f"벡터 v: {v}")
    print(f"u + v: {addition}")
    print(f"u - v: {subtraction}")
    print(f"2.5 * u: {scalar_mult}")
    
    # 선형결합
    c1, c2 = 2, -1.5
    linear_combination = c1 * u + c2 * v
    print(f"\n선형결합 {c1}u + {c2}v: {linear_combination}")
    
    # 선형독립성 검사 (2D에서 간단한 방법)
    det_2d = u[0] * v[1] - u[1] * v[0]
    is_independent = abs(det_2d) > 1e-10
    print(f"u와 v의 선형독립성: {'독립' if is_independent else '종속'}")

def demonstrate_matrix_basics():
    """행렬 기초 개념 시연"""
    print("\n=== 행렬 기초 개념 ===\n")
    
    # 행렬 정의
    A = np.array([[1, 2, 3],
                  [4, 5, 6]])
    B = np.array([[1, 2],
                  [3, 4],
                  [5, 6]])
    
    print(f"행렬 A (2×3):\n{A}")
    print(f"행렬 B (3×2):\n{B}")
    
    # 행렬 곱셈
    C = np.dot(A, B)  # 또는 A @ B
    C_manual = MatrixOperations.matrix_multiply_manual(A, B)
    
    print(f"\n행렬 곱셈 AB (NumPy):\n{C}")
    print(f"\n행렬 곱셈 AB (수동 구현):\n{C_manual}")
    print(f"결과 일치: {np.allclose(C, C_manual)}")
    
    # 전치행렬
    AT = A.T
    AT_manual = MatrixOperations.transpose_manual(A)
    
    print(f"\n전치행렬 A^T (NumPy):\n{AT}")
    print(f"전치행렬 A^T (수동):\n{AT_manual}")
    print(f"결과 일치: {np.allclose(AT, AT_manual)}")

def demonstrate_special_matrices():
    """특수 행렬들 시연"""
    print("\n=== 특수 행렬들 ===\n")
    
    # 항등행렬
    I = np.eye(3)
    print(f"3×3 항등행렬:\n{I}")
    
    # 영행렬
    Z = np.zeros((2, 4))
    print(f"\n2×4 영행렬:\n{Z}")
    
    # 대각행렬
    D = np.diag([1, 2, 3, 4])
    print(f"\n4×4 대각행렬:\n{D}")
    
    # 대칭행렬
    S = np.array([[1, 2, 3],
                  [2, 4, 5],
                  [3, 5, 6]])
    print(f"\n대칭행렬 S:\n{S}")
    print(f"대칭성 확인: {MatrixOperations.is_symmetric(S)}")
    
    # 직교행렬 (회전행렬)
    theta = np.pi / 4  # 45도
    R = np.array([[np.cos(theta), -np.sin(theta)],
                  [np.sin(theta),  np.cos(theta)]])
    print(f"\n45도 회전행렬:\n{R}")
    print(f"직교성 확인: {MatrixOperations.is_orthogonal(R)}")
    
    # 역행렬
    A_square = np.array([[1, 2],
                        [3, 4]])
    A_inv = np.linalg.inv(A_square)
    verification = A_square @ A_inv
    
    print(f"\n2×2 행렬 A:\n{A_square}")
    print(f"역행렬 A^(-1):\n{A_inv}")
    print(f"A × A^(-1):\n{verification}")
    print(f"항등행렬과의 근사: {np.allclose(verification, np.eye(2))}")

def demonstrate_matrix_vector_operations():
    """행렬-벡터 연산 시연"""
    print("\n=== 행렬-벡터 연산 ===\n")
    
    # 행렬과 벡터 정의
    A = np.array([[2, 1],
                  [1, 3]])
    x = np.array([1, 2])
    
    print(f"행렬 A:\n{A}")
    print(f"벡터 x: {x}")
    
    # 행렬-벡터 곱
    y = A @ x
    print(f"\nAx = {y}")
    
    # 기하학적 해석: 선형변환
    print(f"\n기하학적 해석:")
    print(f"벡터 x {x}가 벡터 y {y}로 변환됨")
    print(f"변환 전 크기: {np.linalg.norm(x):.3f}")
    print(f"변환 후 크기: {np.linalg.norm(y):.3f}")
    
    # 여러 벡터에 동시 적용
    X = np.array([[1, 0, -1],
                  [2, 1,  0]])  # 각 열이 하나의 벡터
    Y = A @ X
    
    print(f"\n여러 벡터 동시 변환:")
    print(f"입력 벡터들 (각 열):\n{X}")
    print(f"변환된 벡터들:\n{Y}")

def visualize_vector_operations():
    """벡터 연산 시각화"""
    print("\n=== 벡터 연산 시각화 ===")
    
    # 벡터 정의
    u = np.array([3, 2])
    v = np.array([1, 3])
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 벡터 덧셈과 뺄셈
    ax1 = axes[0, 0]
    
    # 벡터 그리기
    ax1.quiver(0, 0, u[0], u[1], angles='xy', scale_units='xy', scale=1, 
              color='blue', width=0.005, label='u')
    ax1.quiver(0, 0, v[0], v[1], angles='xy', scale_units='xy', scale=1, 
              color='red', width=0.005, label='v')
    
    # 덧셈: u + v
    sum_vec = u + v
    ax1.quiver(0, 0, sum_vec[0], sum_vec[1], angles='xy', scale_units='xy', scale=1, 
              color='green', width=0.005, label='u + v')
    
    # 평행사변형 법칙 시각화
    ax1.quiver(u[0], u[1], v[0], v[1], angles='xy', scale_units='xy', scale=1, 
              color='red', width=0.003, alpha=0.5, linestyle='--')
    ax1.quiver(v[0], v[1], u[0], u[1], angles='xy', scale_units='xy', scale=1, 
              color='blue', width=0.003, alpha=0.5, linestyle='--')
    
    ax1.set_xlim(-1, 6)
    ax1.set_ylim(-1, 6)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax1.set_title('벡터 덧셈 (평행사변형 법칙)')
    
    # 2. 스칼라 곱
    ax2 = axes[0, 1]
    
    scalars = [0.5, 1, 1.5, 2]
    colors = ['orange', 'blue', 'purple', 'red']
    
    for i, (scalar, color) in enumerate(zip(scalars, colors)):
        scaled_u = scalar * u
        ax2.quiver(0, 0, scaled_u[0], scaled_u[1], angles='xy', scale_units='xy', scale=1,
                  color=color, width=0.005, label=f'{scalar}u')
    
    ax2.set_xlim(-1, 7)
    ax2.set_ylim(-1, 5)
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    ax2.set_title('스칼라 곱')
    
    # 3. 내적과 투영
    ax3 = axes[1, 0]
    
    # 벡터 u, v
    ax3.quiver(0, 0, u[0], u[1], angles='xy', scale_units='xy', scale=1,
              color='blue', width=0.005, label='u')
    ax3.quiver(0, 0, v[0], v[1], angles='xy', scale_units='xy', scale=1,
              color='red', width=0.005, label='v')
    
    # u를 v에 투영
    proj_u_on_v = VectorOperations.project_vector(u, v)
    ax3.quiver(0, 0, proj_u_on_v[0], proj_u_on_v[1], angles='xy', scale_units='xy', scale=1,
              color='green', width=0.005, label='proj_v(u)')
    
    # 투영선 (수직선)
    ax3.plot([u[0], proj_u_on_v[0]], [u[1], proj_u_on_v[1]], 
            'k--', alpha=0.7, linewidth=1)
    
    # 각도 표시
    angle = VectorOperations.angle_between_vectors(u, v)
    ax3.text(0.5, 0.5, f'θ = {np.degrees(angle):.1f}°', fontsize=12, 
            bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
    
    ax3.set_xlim(-0.5, 4)
    ax3.set_ylim(-0.5, 4)
    ax3.set_aspect('equal')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    ax3.set_title('벡터 투영과 내적')
    
    # 4. 벡터의 선형결합
    ax4 = axes[1, 1]
    
    # 기저 벡터
    e1 = np.array([1, 0])
    e2 = np.array([0, 1])
    target = np.array([2, 3])
    
    ax4.quiver(0, 0, e1[0], e1[1], angles='xy', scale_units='xy', scale=1,
              color='blue', width=0.008, label='e₁')
    ax4.quiver(0, 0, e2[0], e2[1], angles='xy', scale_units='xy', scale=1,
              color='red', width=0.008, label='e₂')
    
    # 선형결합: 2e₁ + 3e₂
    ax4.quiver(0, 0, 2, 0, angles='xy', scale_units='xy', scale=1,
              color='blue', width=0.005, alpha=0.7, label='2e₁')
    ax4.quiver(2, 0, 0, 3, angles='xy', scale_units='xy', scale=1,
              color='red', width=0.005, alpha=0.7, label='3e₂')
    ax4.quiver(0, 0, target[0], target[1], angles='xy', scale_units='xy', scale=1,
              color='green', width=0.008, label='2e₁ + 3e₂')
    
    # 격자 그리기
    for i in range(-1, 5):
        ax4.axvline(x=i, color='gray', alpha=0.3, linewidth=0.5)
        ax4.axhline(y=i, color='gray', alpha=0.3, linewidth=0.5)
    
    ax4.set_xlim(-0.5, 4)
    ax4.set_ylim(-0.5, 4)
    ax4.set_aspect('equal')
    ax4.legend()
    ax4.set_title('선형결합')
    
    plt.tight_layout()
    plt.show()

def visualize_matrix_transformations():
    """행렬 변환 시각화"""
    print("\n=== 행렬 변환 시각화 ===")
    
    # 단위 정사각형 정의
    square = np.array([[0, 1, 1, 0, 0],
                      [0, 0, 1, 1, 0]])
    
    # 다양한 변환 행렬들
    transformations = {
        '항등변환': np.eye(2),
        '스케일링 (2×, 1.5×)': np.array([[2, 0], [0, 1.5]]),
        '회전 (30°)': np.array([[np.cos(np.pi/6), -np.sin(np.pi/6)],
                              [np.sin(np.pi/6),  np.cos(np.pi/6)]]),
        '반사 (x축)': np.array([[1, 0], [0, -1]]),
        '전단 변환': np.array([[1, 0.5], [0, 1]]),
        '복합 변환': np.array([[0.8, -0.6], [0.6, 0.8]]) @ np.array([[2, 0], [0, 0.5]])
    }
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for i, (name, transform) in enumerate(transformations.items()):
        ax = axes[i]
        
        # 원본 도형
        ax.plot(square[0], square[1], 'b-', linewidth=2, alpha=0.7, label='원본')
        ax.fill(square[0], square[1], color='blue', alpha=0.2)
        
        # 변환된 도형
        transformed = transform @ square
        ax.plot(transformed[0], transformed[1], 'r-', linewidth=2, label='변환됨')
        ax.fill(transformed[0], transformed[1], color='red', alpha=0.2)
        
        # 격자 그리기 (변환 전후)
        for x in np.linspace(-2, 3, 6):
            line_v = np.array([[x, x], [-2, 3]])
            line_h = np.array([[-2, 3], [x, x]])
            
            # 원본 격자
            ax.plot(line_v[0], line_v[1], 'b-', alpha=0.3, linewidth=0.5)
            ax.plot(line_h[0], line_h[1], 'b-', alpha=0.3, linewidth=0.5)
            
            # 변환된 격자
            transformed_v = transform @ line_v
            transformed_h = transform @ line_h
            ax.plot(transformed_v[0], transformed_v[1], 'r-', alpha=0.3, linewidth=0.5)
            ax.plot(transformed_h[0], transformed_h[1], 'r-', alpha=0.3, linewidth=0.5)
        
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_title(f'{name}\n{transform}')
    
    plt.tight_layout()
    plt.show()

def demonstrate_linear_systems():
    """연립일차방정식과 행렬"""
    print("\n=== 연립일차방정식과 행렬 ===\n")
    
    # 연립방정식: Ax = b
    # 2x + 3y = 7
    # x  - y  = 1
    
    A = np.array([[2, 3],
                  [1, -1]])
    b = np.array([7, 1])
    
    print("연립일차방정식:")
    print("2x + 3y = 7")
    print("x  - y  = 1")
    print(f"\n계수행렬 A:\n{A}")
    print(f"상수벡터 b: {b}")
    
    # 해 구하기
    x = np.linalg.solve(A, b)
    print(f"\n해 x: {x}")
    
    # 검증
    verification = A @ x
    print(f"검증 Ax: {verification}")
    print(f"b와 일치: {np.allclose(verification, b)}")
    
    # 기하학적 해석
    print(f"\n기하학적 해석:")
    print(f"두 직선의 교점: ({x[0]}, {x[1]})")
    
    # 행렬의 계수와 해의 유일성
    rank_A = np.linalg.matrix_rank(A)
    rank_Ab = np.linalg.matrix_rank(np.column_stack([A, b]))
    
    print(f"\nrank(A): {rank_A}")
    print(f"rank([A|b]): {rank_Ab}")
    
    if rank_A == rank_Ab == A.shape[1]:
        print("해가 유일함")
    elif rank_A == rank_Ab < A.shape[1]:
        print("무수히 많은 해")
    else:
        print("해가 없음")

def analyze_matrix_properties():
    """행렬 성질 분석"""
    print("\n=== 행렬 성질 분석 ===\n")
    
    # 다양한 행렬들 정의
    matrices = {
        'A (일반)': np.array([[1, 2], [3, 4]]),
        'S (대칭)': np.array([[1, 2], [2, 3]]),
        'R (회전)': np.array([[0.6, -0.8], [0.8, 0.6]]),
        'D (대각)': np.diag([2, -1]),
        'U (상삼각)': np.array([[1, 2], [0, 3]])
    }
    
    properties = ['determinant', 'trace', 'rank', 'condition_number', 'is_symmetric', 'is_orthogonal']
    
    print(f"{'행렬':<12} {'det':<8} {'trace':<8} {'rank':<6} {'cond':<10} {'symmetric':<10} {'orthogonal':<10}")
    print("-" * 75)
    
    for name, matrix in matrices.items():
        det = np.linalg.det(matrix)
        trace = np.trace(matrix)
        rank = np.linalg.matrix_rank(matrix)
        cond = np.linalg.cond(matrix)
        is_sym = MatrixOperations.is_symmetric(matrix)
        is_orth = MatrixOperations.is_orthogonal(matrix)
        
        print(f"{name:<12} {det:<8.3f} {trace:<8.3f} {rank:<6} {cond:<10.3f} {str(is_sym):<10} {str(is_orth):<10}")
    
    # 특별한 경우들
    print(f"\n특별한 경우들:")
    
    # 특이행렬 (singular matrix)
    singular = np.array([[1, 2], [2, 4]])
    print(f"특이행렬 (det=0):\n{singular}")
    print(f"determinant: {np.linalg.det(singular):.10f}")
    print(f"rank: {np.linalg.matrix_rank(singular)} (< {singular.shape[0]})")
    
    # 조건수가 큰 행렬 (ill-conditioned)
    ill_conditioned = np.array([[1, 1], [1, 1.0001]])
    print(f"\n조건수가 큰 행렬:\n{ill_conditioned}")
    print(f"condition number: {np.linalg.cond(ill_conditioned):.1e}")

def practical_applications():
    """실제 응용 예제"""
    print("\n=== 실제 응용 예제 ===\n")
    
    # 1. 데이터 중심화와 정규화
    print("1. 데이터 전처리")
    
    # 가상의 데이터 (5개 샘플, 3개 특성)
    np.random.seed(42)
    data = np.random.randn(5, 3) * [10, 2, 100] + [50, 0, 1000]
    
    print(f"원본 데이터:\n{data}")
    print(f"평균: {np.mean(data, axis=0)}")
    print(f"표준편차: {np.std(data, axis=0)}")
    
    # 중심화 (평균 제거)
    centered_data = data - np.mean(data, axis=0)
    print(f"\n중심화된 데이터의 평균: {np.mean(centered_data, axis=0)}")
    
    # 정규화 (표준화)
    standardized_data = (data - np.mean(data, axis=0)) / np.std(data, axis=0)
    print(f"정규화된 데이터의 평균: {np.mean(standardized_data, axis=0)}")
    print(f"정규화된 데이터의 표준편차: {np.std(standardized_data, axis=0)}")
    
    # 2. 거리 계산
    print(f"\n2. 거리 계산")
    
    point1 = np.array([1, 2, 3])
    point2 = np.array([4, 6, 8])
    
    # 다양한 거리 측정
    euclidean_dist = np.linalg.norm(point1 - point2)
    manhattan_dist = np.sum(np.abs(point1 - point2))
    cosine_similarity = np.dot(point1, point2) / (np.linalg.norm(point1) * np.linalg.norm(point2))
    
    print(f"점 1: {point1}")
    print(f"점 2: {point2}")
    print(f"유클리드 거리: {euclidean_dist:.3f}")
    print(f"맨하탄 거리: {manhattan_dist:.3f}")
    print(f"코사인 유사도: {cosine_similarity:.3f}")
    
    # 3. 선형회귀의 정규방정식
    print(f"\n3. 선형회귀 (정규방정식)")
    
    # y = 2x + 1 + noise 데이터 생성
    np.random.seed(42)
    n_samples = 20
    X_data = np.linspace(0, 10, n_samples).reshape(-1, 1)
    X_design = np.column_stack([np.ones(n_samples), X_data.flatten()])  # 절편항 추가
    y_true = 2 * X_data.flatten() + 1 + np.random.normal(0, 0.5, n_samples)
    
    # 정규방정식: β = (X^T X)^(-1) X^T y
    XtX = X_design.T @ X_design
    Xty = X_design.T @ y_true
    beta = np.linalg.solve(XtX, Xty)  # 더 안정적인 방법
    # 또는 beta = np.linalg.inv(XtX) @ Xty
    
    print(f"추정된 계수 (절편, 기울기): {beta}")
    print(f"참값 (1, 2)와 비교")
    
    # 예측
    y_pred = X_design @ beta
    mse = np.mean((y_true - y_pred)**2)
    print(f"평균제곱오차: {mse:.4f}")

def main():
    """메인 실행 함수"""
    print("📊 Day 1: 벡터와 행렬 기초 실습")
    print("=" * 60)
    
    # 벡터 기초
    demonstrate_vector_basics()
    
    # 벡터 연산
    demonstrate_vector_operations()
    
    # 행렬 기초
    demonstrate_matrix_basics()
    
    # 특수 행렬들
    demonstrate_special_matrices()
    
    # 행렬-벡터 연산
    demonstrate_matrix_vector_operations()
    
    # 시각화
    visualize_vector_operations()
    visualize_matrix_transformations()
    
    # 연립방정식
    demonstrate_linear_systems()
    
    # 행렬 성질 분석
    analyze_matrix_properties()
    
    # 실제 응용
    practical_applications()
    
    print("\n" + "=" * 60)
    print("🎯 Day 1 실습 완료!")
    print("\n주요 학습 내용:")
    print("1. 벡터의 정의, 연산, 노름")
    print("2. 벡터의 내적, 외적, 투영")
    print("3. 행렬의 정의와 기본 연산")
    print("4. 특수 행렬들 (항등, 대각, 대칭, 직교)")
    print("5. 행렬-벡터 곱과 선형변환")
    print("6. 연립일차방정식의 행렬 표현")
    print("7. 실제 데이터 분석에서의 응용")
    
    print("\n💡 핵심 인사이트:")
    print("- 벡터: 크기와 방향을 가진 수학적 객체")
    print("- 행렬: 선형변환을 나타내는 도구")
    print("- 내적: 두 벡터의 유사도와 투영")
    print("- 행렬 곱셈: 변환의 합성")
    print("- 기하학적 직관이 대수적 계산을 뒷받침")

if __name__ == "__main__":
    main()