#!/usr/bin/env python3
"""
Day 4 실습: 행렬 분해 완전 구현
LU, QR, Cholesky, 고유값 분해 등 주요 행렬 분해 방법들의 구현과 응용
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from scipy.linalg import lu, qr, cholesky, solve_triangular, eig, svd
from scipy.linalg import solve, lstsq, norm
from sklearn.datasets import make_regression, load_digits
from sklearn.preprocessing import StandardScaler
import pandas as pd
import time
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.figsize'] = (14, 10)

class MatrixDecomposition:
    """행렬 분해 구현 클래스"""
    
    @staticmethod
    def lu_decomposition_manual(A):
        """수동 LU 분해 (피보팅 없음)"""
        n = A.shape[0]
        L = np.eye(n)
        U = A.copy().astype(float)
        
        for k in range(n-1):
            if abs(U[k, k]) < 1e-14:
                raise ValueError("영 피벗 발생 - 피보팅 필요")
            
            for i in range(k+1, n):
                factor = U[i, k] / U[k, k]
                L[i, k] = factor
                U[i, k:] = U[i, k:] - factor * U[k, k:]
        
        return L, U
    
    @staticmethod
    def forward_substitution(L, b):
        """전진 대입 (하삼각 시스템 해법)"""
        n = len(b)
        x = np.zeros(n)
        
        for i in range(n):
            x[i] = b[i] - np.dot(L[i, :i], x[:i])
            x[i] /= L[i, i]
        
        return x
    
    @staticmethod
    def backward_substitution(U, b):
        """후진 대입 (상삼각 시스템 해법)"""
        n = len(b)
        x = np.zeros(n)
        
        for i in range(n-1, -1, -1):
            x[i] = b[i] - np.dot(U[i, i+1:], x[i+1:])
            x[i] /= U[i, i]
        
        return x
    
    @staticmethod
    def qr_gram_schmidt(A):
        """Gram-Schmidt로 QR 분해"""
        m, n = A.shape
        Q = np.zeros((m, n))
        R = np.zeros((n, n))
        
        for j in range(n):
            v = A[:, j].copy()
            
            # 이전 벡터들과 직교화
            for i in range(j):
                R[i, j] = np.dot(Q[:, i], A[:, j])
                v = v - R[i, j] * Q[:, i]
            
            # 정규화
            R[j, j] = np.linalg.norm(v)
            if R[j, j] < 1e-14:
                raise ValueError("선형 종속 벡터 발견")
            
            Q[:, j] = v / R[j, j]
        
        return Q, R
    
    @staticmethod
    def householder_reflection(x):
        """Householder 반사 벡터 생성"""
        n = len(x)
        e1 = np.zeros(n)
        e1[0] = 1
        
        alpha = -np.sign(x[0]) * np.linalg.norm(x)
        u = x - alpha * e1
        
        if np.linalg.norm(u) < 1e-14:
            return np.zeros(n)
        
        return u / np.linalg.norm(u)
    
    @staticmethod
    def cholesky_manual(A):
        """수동 Cholesky 분해"""
        n = A.shape[0]
        L = np.zeros((n, n))
        
        # 양정치성 확인
        eigenvals = np.linalg.eigvals(A)
        if not np.all(eigenvals > 0):
            raise ValueError("행렬이 양정치가 아님")
        
        for i in range(n):
            for j in range(i+1):
                if i == j:  # 대각 원소
                    sum_squares = sum(L[i, k]**2 for k in range(j))
                    L[i, j] = np.sqrt(A[i, i] - sum_squares)
                else:  # 비대각 원소
                    sum_products = sum(L[i, k] * L[j, k] for k in range(j))
                    L[i, j] = (A[i, j] - sum_products) / L[j, j]
        
        return L

class LinearSystemSolver:
    """선형시스템 해법 클래스"""
    
    @staticmethod
    def solve_with_lu(A, b):
        """LU 분해를 이용한 해법"""
        # SciPy LU 분해 (피보팅 포함)
        P, L, U = lu(A)
        
        # PAx = Pb → LUx = Pb
        Pb = P @ b
        
        # 전진 대입: Ly = Pb
        y = solve_triangular(L, Pb, lower=True)
        
        # 후진 대입: Ux = y
        x = solve_triangular(U, y, lower=False)
        
        return x, P, L, U
    
    @staticmethod
    def solve_with_qr(A, b):
        """QR 분해를 이용한 해법"""
        Q, R = qr(A)
        
        # Ax = b → QRx = b → Rx = Q^T b
        Qtb = Q.T @ b
        x = solve_triangular(R, Qtb, lower=False)
        
        return x, Q, R
    
    @staticmethod
    def solve_with_cholesky(A, b):
        """Cholesky 분해를 이용한 해법 (양정치 대칭행렬)"""
        L = cholesky(A, lower=True)
        
        # Ax = b → LL^T x = b
        # 전진 대입: Ly = b
        y = solve_triangular(L, b, lower=True)
        
        # 후진 대입: L^T x = y
        x = solve_triangular(L.T, y, lower=False)
        
        return x, L

def demonstrate_lu_decomposition():
    """LU 분해 시연"""
    print("=== LU 분해 ===\n")
    
    # 테스트 행렬
    A = np.array([[2, 1, 1],
                  [4, 3, 3],
                  [8, 7, 9]], dtype=float)
    
    b = np.array([4, 10, 24], dtype=float)
    
    print(f"계수 행렬 A:\n{A}")
    print(f"상수 벡터 b: {b}")
    
    # SciPy LU 분해
    P, L, U = lu(A)
    
    print(f"\n순열 행렬 P:\n{P}")
    print(f"\n하삼각 행렬 L:\n{L}")
    print(f"\n상삼각 행렬 U:\n{U}")
    
    # 검증: PA = LU
    PA = P @ A
    LU_product = L @ U
    print(f"\nPA:\n{PA}")
    print(f"LU:\n{LU_product}")
    print(f"PA = LU? {np.allclose(PA, LU_product)}")
    
    # 연립방정식 해법
    x, _, _, _ = LinearSystemSolver.solve_with_lu(A, b)
    print(f"\n해 x: {x}")
    
    # 검증
    residual = A @ x - b
    print(f"잔차 ||Ax - b||: {np.linalg.norm(residual):.2e}")
    
    # 행렬식 계산 (U의 대각선 원소의 곱)
    det_A_direct = np.linalg.det(A)
    det_A_lu = np.prod(np.diag(U)) * np.linalg.det(P)
    print(f"\n행렬식 (직접): {det_A_direct:.6f}")
    print(f"행렬식 (LU): {det_A_lu:.6f}")
    
    # 여러 우변에 대한 효율적 해법
    print(f"\n여러 우변 벡터 처리:")
    B = np.random.randn(3, 5)  # 5개의 우변
    
    # 한 번에 해결
    start = time.time()
    X = solve(A, B)
    time_direct = time.time() - start
    
    # LU를 이용 (이미 분해됨)
    start = time.time()
    PB = P @ B
    Y = solve_triangular(L, PB, lower=True)
    X_lu = solve_triangular(U, Y, lower=False)
    time_lu = time.time() - start
    
    print(f"직접 해법 시간: {time_direct:.6f}초")
    print(f"LU 재사용 시간: {time_lu:.6f}초")
    print(f"속도 향상: {time_direct/time_lu:.1f}배")

def demonstrate_qr_decomposition():
    """QR 분해 시연"""
    print("\n=== QR 분해 ===\n")
    
    # 과결정 시스템 (m > n)
    np.random.seed(42)
    A = np.random.randn(6, 4)
    b = np.random.randn(6)
    
    print(f"계수 행렬 A 크기: {A.shape}")
    print(f"A의 조건수: {np.linalg.cond(A):.2f}")
    
    # QR 분해 방법 비교
    methods = {
        'SciPy QR': lambda A: qr(A),
        'Gram-Schmidt (수동)': MatrixDecomposition.qr_gram_schmidt
    }
    
    for name, method in methods.items():
        try:
            start = time.time()
            Q, R = method(A)
            time_taken = time.time() - start
            
            print(f"\n{name}:")
            print(f"계산 시간: {time_taken:.6f}초")
            print(f"Q 크기: {Q.shape}, R 크기: {R.shape}")
            
            # 직교성 확인
            orthogonality_error = np.linalg.norm(Q.T @ Q - np.eye(Q.shape[1]))
            print(f"직교성 오차 ||Q^T Q - I||: {orthogonality_error:.2e}")
            
            # 분해 정확도 확인
            reconstruction_error = np.linalg.norm(A - Q @ R)
            print(f"재구성 오차 ||A - QR||: {reconstruction_error:.2e}")
            
            # 최소제곱해 계산
            x_lstsq = solve_triangular(R, Q.T @ b, lower=False)
            residual = np.linalg.norm(A @ x_lstsq - b)
            print(f"최소제곱 잔차: {residual:.6f}")
            
        except Exception as e:
            print(f"{name} 실패: {e}")
    
    # 최소제곱법과 정규방정식 비교
    print(f"\n최소제곱법 비교:")
    
    # QR 방법
    Q, R = qr(A)
    x_qr = solve_triangular(R, Q.T @ b, lower=False)
    
    # 정규방정식 방법
    x_normal = np.linalg.solve(A.T @ A, A.T @ b)
    
    # NumPy lstsq
    x_numpy, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)
    
    print(f"QR 방법 잔차: {np.linalg.norm(A @ x_qr - b):.6f}")
    print(f"정규방정식 잔차: {np.linalg.norm(A @ x_normal - b):.6f}")
    print(f"NumPy lstsq 잔차: {np.linalg.norm(A @ x_numpy - b):.6f}")
    
    # 해의 차이
    print(f"QR vs 정규방정식 해 차이: {np.linalg.norm(x_qr - x_normal):.2e}")
    print(f"QR vs NumPy 해 차이: {np.linalg.norm(x_qr - x_numpy):.2e}")

def demonstrate_cholesky_decomposition():
    """Cholesky 분해 시연"""
    print("\n=== Cholesky 분해 ===\n")
    
    # 양정치 행렬 생성
    np.random.seed(42)
    A_rand = np.random.randn(4, 4)
    A = A_rand.T @ A_rand + np.eye(4)  # 양정치로 만들기
    
    print(f"양정치 행렬 A:\n{A}")
    
    # 양정치성 확인
    eigenvals = np.linalg.eigvals(A)
    print(f"고유값들: {eigenvals}")
    print(f"모든 고유값이 양수? {np.all(eigenvals > 0)}")
    
    # Cholesky 분해
    L = cholesky(A, lower=True)
    print(f"\nCholesky 인수 L:\n{L}")
    
    # 검증
    reconstruction = L @ L.T
    print(f"\n재구성 A = LL^T:\n{reconstruction}")
    error = np.linalg.norm(A - reconstruction)
    print(f"재구성 오차: {error:.2e}")
    
    # 연립방정식 해법
    b = np.array([1, 2, 3, 4])
    x, L_solve = LinearSystemSolver.solve_with_cholesky(A, b)
    
    print(f"\n연립방정식 Ax = b")
    print(f"b: {b}")
    print(f"해 x: {x}")
    print(f"검증 ||Ax - b||: {np.linalg.norm(A @ x - b):.2e}")
    
    # 효율성 비교
    print(f"\n효율성 비교 (5x5 행렬, 1000회 반복):")
    
    # 테스트 행렬 생성
    n = 50
    A_large = np.random.randn(n, n)
    A_large = A_large.T @ A_large + np.eye(n)
    b_large = np.random.randn(n)
    
    # Cholesky 방법
    start = time.time()
    for _ in range(100):
        x_chol, _ = LinearSystemSolver.solve_with_cholesky(A_large, b_large)
    time_cholesky = time.time() - start
    
    # LU 방법
    start = time.time()
    for _ in range(100):
        x_lu, _, _, _ = LinearSystemSolver.solve_with_lu(A_large, b_large)
    time_lu = time.time() - start
    
    # 일반 해법
    start = time.time()
    for _ in range(100):
        x_solve = solve(A_large, b_large)
    time_solve = time.time() - start
    
    print(f"Cholesky: {time_cholesky:.4f}초")
    print(f"LU: {time_lu:.4f}초")
    print(f"일반해법: {time_solve:.4f}초")
    print(f"Cholesky가 LU보다 {time_lu/time_cholesky:.1f}배 빠름")

def demonstrate_eigenvalue_decomposition():
    """고유값 분해 시연"""
    print("\n=== 고유값 분해 ===\n")
    
    # 대칭행렬 예제
    A_sym = np.array([[4, 2, 1],
                      [2, 3, 1],
                      [1, 1, 2]])
    
    print(f"대칭행렬 A:\n{A_sym}")
    
    # 고유값 분해
    eigenvals, eigenvecs = eig(A_sym)
    
    # 크기순으로 정렬
    idx = np.argsort(eigenvals)[::-1]
    eigenvals = eigenvals[idx]
    eigenvecs = eigenvecs[:, idx]
    
    print(f"고유값들: {eigenvals}")
    print(f"고유벡터들:\n{eigenvecs}")
    
    # 대각화 검증
    Lambda = np.diag(eigenvals)
    P = eigenvecs
    
    reconstructed = P @ Lambda @ P.T  # 대칭행렬이므로 P.T = P^(-1)
    print(f"\n재구성 A = PΛP^T:\n{reconstructed}")
    error = np.linalg.norm(A_sym - reconstructed)
    print(f"재구성 오차: {error:.2e}")
    
    # 행렬 함수 계산
    print(f"\n행렬 함수들:")
    
    # 제곱근
    sqrt_eigenvals = np.sqrt(np.maximum(eigenvals, 0))  # 음수 방지
    A_sqrt = P @ np.diag(sqrt_eigenvals) @ P.T
    print(f"A^(1/2) 의 고유값: {sqrt_eigenvals}")
    
    # 검증: (A^(1/2))^2 = A
    A_sqrt_squared = A_sqrt @ A_sqrt
    sqrt_error = np.linalg.norm(A_sqrt_squared - A_sym)
    print(f"제곱근 검증 오차: {sqrt_error:.2e}")
    
    # 지수함수
    exp_eigenvals = np.exp(eigenvals)
    A_exp = P @ np.diag(exp_eigenvals) @ P.T
    print(f"exp(A)의 대각선: {np.diag(A_exp)}")
    
    # 행렬의 거듭제곱
    k = 5
    A_power_direct = np.linalg.matrix_power(A_sym, k)
    A_power_eigen = P @ np.diag(eigenvals**k) @ P.T
    
    power_error = np.linalg.norm(A_power_direct - A_power_eigen)
    print(f"A^{k} 계산 오차 (직접 vs 고유값): {power_error:.2e}")

def demonstrate_matrix_functions():
    """행렬 함수들 시연"""
    print("\n=== 행렬 함수들 ===\n")
    
    # 테스트 행렬 (대칭, 양정치)
    A = np.array([[3, 1], [1, 2]])
    
    eigenvals, eigenvecs = eig(A)
    print(f"행렬 A:\n{A}")
    print(f"고유값: {eigenvals}")
    
    # 다양한 함수들
    functions = {
        '제곱근': lambda x: np.sqrt(x),
        '지수함수': lambda x: np.exp(x),
        '로그함수': lambda x: np.log(x),
        '역함수': lambda x: 1.0/x,
        '3제곱': lambda x: x**3
    }
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for i, (name, func) in enumerate(functions.items()):
        if i >= len(axes):
            break
            
        # 행렬 함수 계산
        func_eigenvals = func(eigenvals)
        A_func = eigenvecs @ np.diag(func_eigenvals) @ eigenvecs.T
        
        # 시각화를 위한 격자
        x = np.linspace(-2, 2, 20)
        y = np.linspace(-2, 2, 20)
        X, Y = np.meshgrid(x, y)
        
        # 원본 벡터들
        vectors = np.column_stack([X.ravel(), Y.ravel()]).T
        
        # 변환된 벡터들
        if name == '로그함수' and np.any(eigenvals <= 0):
            continue  # 로그는 양수에서만 정의
            
        try:
            transformed = A_func @ vectors
            X_trans = transformed[0].reshape(X.shape)
            Y_trans = transformed[1].reshape(Y.shape)
            
            ax = axes[i]
            
            # 원본 격자
            ax.contour(X, Y, X**2 + Y**2, levels=[0.5, 1, 2, 4], 
                      colors='blue', alpha=0.5, linewidths=1)
            
            # 변환된 격자
            try:
                ax.contour(X_trans, Y_trans, X**2 + Y**2, levels=[0.5, 1, 2, 4], 
                          colors='red', alpha=0.7, linewidths=2)
            except:
                pass
            
            ax.set_title(f'{name}(A)\n고유값: [{func_eigenvals[0]:.2f}, {func_eigenvals[1]:.2f}]')
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)
            ax.set_xlim(-3, 3)
            ax.set_ylim(-3, 3)
            
        except Exception as e:
            axes[i].text(0.5, 0.5, f'오류:\n{name}', ha='center', va='center', 
                        transform=axes[i].transAxes)
    
    # 빈 subplot 제거
    for j in range(len(functions), len(axes)):
        fig.delaxes(axes[j])
    
    plt.tight_layout()
    plt.show()

def linear_regression_comparison():
    """선형 회귀에서 다양한 행렬 분해 방법 비교"""
    print("\n=== 선형 회귀에서의 행렬 분해 비교 ===\n")
    
    # 회귀 데이터 생성
    np.random.seed(42)
    n_samples, n_features = 1000, 50
    X, y = make_regression(n_samples=n_samples, n_features=n_features, 
                          noise=10, random_state=42)
    
    # 절편항 추가
    X = np.column_stack([np.ones(n_samples), X])
    
    print(f"데이터 크기: {X.shape}")
    print(f"조건수: {np.linalg.cond(X):.2f}")
    
    # 다양한 방법으로 해 구하기
    methods = {}
    
    # 1. 정규방정식 (Cholesky)
    start = time.time()
    XtX = X.T @ X
    Xty = X.T @ y
    L = cholesky(XtX, lower=True)
    beta_chol = solve_triangular(L.T, solve_triangular(L, Xty, lower=True))
    time_chol = time.time() - start
    methods['Cholesky'] = (beta_chol, time_chol)
    
    # 2. QR 분해
    start = time.time()
    Q, R = qr(X)
    beta_qr = solve_triangular(R, Q.T @ y, lower=False)
    time_qr = time.time() - start
    methods['QR'] = (beta_qr, time_qr)
    
    # 3. SVD
    start = time.time()
    U, s, Vt = svd(X, full_matrices=False)
    beta_svd = Vt.T @ ((U.T @ y) / s)
    time_svd = time.time() - start
    methods['SVD'] = (beta_svd, time_svd)
    
    # 4. 일반 해법
    start = time.time()
    beta_solve = solve(X.T @ X, X.T @ y)
    time_solve = time.time() - start
    methods['일반해법'] = (beta_solve, time_solve)
    
    # 5. NumPy lstsq
    start = time.time()
    beta_lstsq, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    time_lstsq = time.time() - start
    methods['NumPy lstsq'] = (beta_lstsq, time_lstsq)
    
    # 결과 비교
    print(f"{'방법':<12} {'시간(초)':<10} {'잔차':<12} {'해의 차이':<12}")
    print("-" * 60)
    
    base_solution = beta_chol  # 기준
    
    for name, (beta, time_taken) in methods.items():
        residual = np.linalg.norm(X @ beta - y)
        solution_diff = np.linalg.norm(beta - base_solution)
        
        print(f"{name:<12} {time_taken:<10.6f} {residual:<12.6f} {solution_diff:<12.2e}")
    
    # Ridge 회귀 (정규화)
    print(f"\nRidge 회귀 (λ=1.0):")
    
    lambda_reg = 1.0
    
    # Cholesky 방법
    XtX_ridge = X.T @ X + lambda_reg * np.eye(X.shape[1])
    L_ridge = cholesky(XtX_ridge, lower=True)
    beta_ridge_chol = solve_triangular(L_ridge.T, 
                                     solve_triangular(L_ridge, X.T @ y, lower=True))
    
    # SVD 방법 (더 안정적)
    U, s, Vt = svd(X, full_matrices=False)
    shrinkage = s**2 / (s**2 + lambda_reg)
    beta_ridge_svd = Vt.T @ (shrinkage * (U.T @ y) / s)
    
    ridge_diff = np.linalg.norm(beta_ridge_chol - beta_ridge_svd)
    print(f"Ridge (Cholesky vs SVD) 해 차이: {ridge_diff:.2e}")

def pca_with_decomposition():
    """PCA에서 다양한 분해 방법 비교"""
    print("\n=== PCA에서의 행렬 분해 ===\n")
    
    # 손글씨 숫자 데이터
    digits = load_digits()
    X = digits.data
    y = digits.target
    
    print(f"데이터 크기: {X.shape}")
    
    # 데이터 중심화
    X_centered = X - np.mean(X, axis=0)
    
    # 방법 1: 공분산 행렬의 고유값 분해
    print("방법 1: 공분산 행렬 고유값 분해")
    start = time.time()
    cov_matrix = X_centered.T @ X_centered / (X.shape[0] - 1)
    eigenvals_cov, eigenvecs_cov = eig(cov_matrix)
    
    # 내림차순 정렬
    idx = np.argsort(eigenvals_cov)[::-1]
    eigenvals_cov = eigenvals_cov[idx].real
    eigenvecs_cov = eigenvecs_cov[:, idx].real
    time_cov = time.time() - start
    
    print(f"계산 시간: {time_cov:.4f}초")
    
    # 방법 2: SVD
    print("\n방법 2: SVD")
    start = time.time()
    U, s, Vt = svd(X_centered, full_matrices=False)
    eigenvals_svd = s**2 / (X.shape[0] - 1)
    eigenvecs_svd = Vt.T
    time_svd = time.time() - start
    
    print(f"계산 시간: {time_svd:.4f}초")
    
    # 결과 비교
    print(f"\n고유값 비교 (상위 10개):")
    print(f"{'순서':<5} {'공분산 방법':<15} {'SVD 방법':<15} {'차이':<15}")
    print("-" * 55)
    
    for i in range(10):
        diff = abs(eigenvals_cov[i] - eigenvals_svd[i])
        print(f"{i+1:<5} {eigenvals_cov[i]:<15.6f} {eigenvals_svd[i]:<15.6f} {diff:<15.2e}")
    
    # 주성분 변환
    n_components = 10
    
    # 방법 1로 변환
    X_pca_cov = X_centered @ eigenvecs_cov[:, :n_components]
    
    # 방법 2로 변환
    X_pca_svd = U[:, :n_components] @ np.diag(s[:n_components])
    
    # 변환 결과 비교
    transform_diff = np.linalg.norm(X_pca_cov - X_pca_svd)
    print(f"\n변환 결과 차이: {transform_diff:.2e}")
    
    # 설명된 분산 비율
    explained_variance_ratio = eigenvals_cov / np.sum(eigenvals_cov)
    cumulative_variance = np.cumsum(explained_variance_ratio)
    
    print(f"\n상위 {n_components}개 주성분으로 설명되는 분산: {cumulative_variance[n_components-1]:.1%}")
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 고유값 분포
    axes[0, 0].plot(eigenvals_cov[:50], 'bo-', markersize=3, label='공분산 방법')
    axes[0, 0].plot(eigenvals_svd[:50], 'rx-', markersize=3, label='SVD 방법')
    axes[0, 0].set_title('고유값 분포')
    axes[0, 0].set_yscale('log')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 누적 분산
    axes[0, 1].plot(cumulative_variance[:50], 'g-', linewidth=2)
    axes[0, 1].axhline(y=0.9, color='red', linestyle='--', alpha=0.7, label='90%')
    axes[0, 1].axhline(y=0.95, color='blue', linestyle='--', alpha=0.7, label='95%')
    axes[0, 1].set_title('누적 설명 분산')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 첫 번째 주성분 시각화
    pc1 = eigenvecs_cov[:, 0].reshape(8, 8)
    im1 = axes[1, 0].imshow(pc1, cmap='RdBu_r')
    axes[1, 0].set_title('첫 번째 주성분')
    axes[1, 0].axis('off')
    plt.colorbar(im1, ax=axes[1, 0])
    
    # 2D PCA 시각화
    scatter = axes[1, 1].scatter(X_pca_cov[:, 0], X_pca_cov[:, 1], c=y, 
                                cmap='tab10', alpha=0.7, s=20)
    axes[1, 1].set_title('PCA 변환 (처음 2개 주성분)')
    axes[1, 1].set_xlabel('첫 번째 주성분')
    axes[1, 1].set_ylabel('두 번째 주성분')
    plt.colorbar(scatter, ax=axes[1, 1])
    
    plt.tight_layout()
    plt.show()

def computational_comparison():
    """계산 복잡도 비교"""
    print("\n=== 계산 복잡도 비교 ===\n")
    
    sizes = [50, 100, 200, 500]
    methods = ['LU', 'QR', 'Cholesky', 'SVD']
    times = {method: [] for method in methods}
    
    for n in sizes:
        print(f"크기 {n}x{n} 행렬 테스트...")
        
        # 랜덤 행렬 생성
        np.random.seed(42)
        A = np.random.randn(n, n)
        A_pos = A.T @ A + np.eye(n)  # 양정치 행렬
        
        # LU 분해
        start = time.time()
        for _ in range(10):
            P, L, U = lu(A)
        times['LU'].append((time.time() - start) / 10)
        
        # QR 분해
        start = time.time()
        for _ in range(10):
            Q, R = qr(A)
        times['QR'].append((time.time() - start) / 10)
        
        # Cholesky 분해
        start = time.time()
        for _ in range(10):
            L = cholesky(A_pos, lower=True)
        times['Cholesky'].append((time.time() - start) / 10)
        
        # SVD
        start = time.time()
        for _ in range(10):
            U, s, Vt = svd(A)
        times['SVD'].append((time.time() - start) / 10)
    
    # 결과 시각화
    plt.figure(figsize=(12, 8))
    
    for method in methods:
        plt.loglog(sizes, times[method], 'o-', linewidth=2, markersize=8, label=method)
    
    # 이론적 복잡도 곡선들
    theoretical_n3 = [times['LU'][0] * (n/sizes[0])**3 for n in sizes]
    plt.loglog(sizes, theoretical_n3, '--', alpha=0.5, color='gray', label='O(n³)')
    
    plt.xlabel('행렬 크기 (n)')
    plt.ylabel('계산 시간 (초)')
    plt.title('행렬 분해 방법들의 계산 복잡도 비교')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    
    # 수치 결과 테이블
    print(f"{'크기':<8} {'LU':<12} {'QR':<12} {'Cholesky':<12} {'SVD':<12}")
    print("-" * 60)
    for i, n in enumerate(sizes):
        print(f"{n:<8} {times['LU'][i]:<12.6f} {times['QR'][i]:<12.6f} " +
              f"{times['Cholesky'][i]:<12.6f} {times['SVD'][i]:<12.6f}")

def main():
    """메인 실행 함수"""
    print("⚡ Day 4: 행렬 분해 완전 실습")
    print("=" * 70)
    
    # LU 분해
    demonstrate_lu_decomposition()
    
    # QR 분해
    demonstrate_qr_decomposition()
    
    # Cholesky 분해
    demonstrate_cholesky_decomposition()
    
    # 고유값 분해
    demonstrate_eigenvalue_decomposition()
    
    # 행렬 함수들
    demonstrate_matrix_functions()
    
    # 선형 회귀에서의 비교
    linear_regression_comparison()
    
    # PCA에서의 분해
    pca_with_decomposition()
    
    # 계산 복잡도 비교
    computational_comparison()
    
    print("\n" + "=" * 70)
    print("🎯 Day 4 실습 완료!")
    print("\n주요 학습 내용:")
    print("1. LU 분해: 가우스 소거법의 행렬 표현")
    print("2. QR 분해: 직교화와 최소제곱법")
    print("3. Cholesky 분해: 양정치 행렬의 효율적 분해")
    print("4. 고유값 분해: 행렬의 대각화")
    print("5. 행렬 함수: 고유값 분해를 통한 계산")
    print("6. 다양한 방법의 성능 비교")
    print("7. 실제 문제에서의 응용")
    
    print("\n💡 핵심 인사이트:")
    print("- 행렬 분해 = 복잡한 계산을 간단한 단계로 분해")
    print("- LU = 연립방정식, QR = 최소제곱법, Cholesky = 양정치")
    print("- SVD = 가장 안정적, 모든 행렬에 적용 가능")
    print("- 조건수 = 수치적 안정성의 지표")
    print("- 적절한 분해 선택 = 문제의 특성과 효율성 고려")
    print("- 행렬 함수 = 고유값에 함수 적용 → 실용적 계산")

if __name__ == "__main__":
    main()