#!/usr/bin/env python3
"""
Day 3 실습: 고유값과 고유벡터 완전 구현
고유값/고유벡터의 계산부터 실제 응용까지 종합적 실습
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from scipy.linalg import eig, eigh, eigvals
from scipy.sparse.linalg import eigs, eigsh
import pandas as pd
from sklearn.datasets import make_blobs, load_digits
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.figsize'] = (14, 10)

class EigenSolver:
    """고유값 계산 클래스"""
    
    @staticmethod
    def power_method(A, max_iter=1000, tol=1e-10):
        """거듭제곱법으로 최대 고유값과 고유벡터 계산"""
        n = A.shape[0]
        # 랜덤 초기 벡터
        x = np.random.rand(n)
        x = x / np.linalg.norm(x)
        
        eigenval_history = []
        
        for i in range(max_iter):
            # A*x 계산
            Ax = A @ x
            
            # 고유값 추정 (Rayleigh 몫)
            eigenval = x.T @ Ax
            eigenval_history.append(eigenval)
            
            # 정규화
            x_new = Ax / np.linalg.norm(Ax)
            
            # 수렴 검사
            if np.linalg.norm(x_new - x) < tol:
                break
                
            x = x_new
        
        return eigenval, x, eigenval_history
    
    @staticmethod
    def inverse_power_method(A, max_iter=1000, tol=1e-10):
        """역거듭제곱법으로 최소 고유값과 고유벡터 계산"""
        try:
            A_inv = np.linalg.inv(A)
            max_eval, max_evec, history = EigenSolver.power_method(A_inv, max_iter, tol)
            min_eval = 1.0 / max_eval
            return min_eval, max_evec, [1.0/h for h in history]
        except np.linalg.LinAlgError:
            return None, None, []
    
    @staticmethod
    def shifted_inverse_power(A, shift, max_iter=1000, tol=1e-10):
        """시프트된 역거듭제곱법"""
        n = A.shape[0]
        A_shifted = A - shift * np.eye(n)
        
        try:
            eval_shifted, evec, history = EigenSolver.inverse_power_method(A_shifted, max_iter, tol)
            actual_eval = eval_shifted + shift
            return actual_eval, evec, history
        except:
            return None, None, []
    
    @staticmethod
    def rayleigh_quotient(A, x):
        """Rayleigh 몫 계산"""
        return (x.T @ A @ x) / (x.T @ x)

class EigenAnalyzer:
    """고유값 분석 클래스"""
    
    @staticmethod
    def analyze_matrix(A, name="Matrix"):
        """행렬의 고유값 성질 분석"""
        print(f"\n=== {name} 분석 ===")
        print(f"행렬:\n{A}")
        
        # 기본 성질
        print(f"\n기본 성질:")
        print(f"크기: {A.shape}")
        print(f"대칭성: {np.allclose(A, A.T)}")
        print(f"직교성: {np.allclose(A @ A.T, np.eye(A.shape[0]))}")
        print(f"determinant: {np.linalg.det(A):.6f}")
        print(f"trace: {np.trace(A):.6f}")
        print(f"조건수: {np.linalg.cond(A):.6f}")
        
        # 고유값/고유벡터 계산
        eigenvals, eigenvecs = np.linalg.eig(A)
        
        print(f"\n고유값:")
        for i, val in enumerate(eigenvals):
            if np.iscomplex(val):
                print(f"λ_{i+1} = {val:.6f}")
            else:
                print(f"λ_{i+1} = {val.real:.6f}")
        
        # 검증: det = λ의 곱, trace = λ의 합
        det_check = np.prod(eigenvals)
        trace_check = np.sum(eigenvals)
        
        print(f"\n검증:")
        print(f"det(A) = {np.linalg.det(A):.6f}")
        print(f"∏λᵢ = {det_check:.6f} (det 일치: {np.allclose(np.linalg.det(A), det_check.real)})")
        print(f"tr(A) = {np.trace(A):.6f}")
        print(f"Σλᵢ = {trace_check:.6f} (trace 일치: {np.allclose(np.trace(A), trace_check.real)})")
        
        # 고유벡터 검증
        print(f"\n고유벡터 검증 (Av = λv):")
        for i in range(len(eigenvals)):
            v = eigenvecs[:, i]
            Av = A @ v
            lv = eigenvals[i] * v
            error = np.linalg.norm(Av - lv)
            print(f"||A·v_{i+1} - λ_{i+1}·v_{i+1}|| = {error:.2e}")
        
        return eigenvals, eigenvecs

def demonstrate_basic_examples():
    """기본 예제들 시연"""
    print("=== 기본 고유값/고유벡터 예제 ===\n")
    
    # 2x2 행렬들
    matrices = {
        '대각행렬': np.array([[3, 0], [0, 2]]),
        '대칭행렬': np.array([[3, 1], [1, 2]]),
        '회전행렬 (30°)': np.array([[np.cos(np.pi/6), -np.sin(np.pi/6)],
                                    [np.sin(np.pi/6), np.cos(np.pi/6)]]),
        '반사행렬 (x축)': np.array([[1, 0], [0, -1]]),
        '전단행렬': np.array([[1, 1], [0, 1]]),
        '비대칭행렬': np.array([[0, 1], [-2, -3]])
    }
    
    for name, matrix in matrices.items():
        EigenAnalyzer.analyze_matrix(matrix, name)
        print("-" * 60)

def demonstrate_geometric_interpretation():
    """고유값의 기하학적 해석 시각화"""
    print("\n=== 고유값의 기하학적 해석 ===")
    
    # 테스트할 행렬들
    matrices = {
        '대각행렬': np.array([[2, 0], [0, 0.5]]),
        '대칭행렬': np.array([[3, 1], [1, 2]]),
        '회전행렬': np.array([[0, -1], [1, 0]]),
        '전단변환': np.array([[1, 1.5], [0, 1]])
    }
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()
    
    for idx, (name, A) in enumerate(matrices.items()):
        ax = axes[idx]
        
        # 고유값/고유벡터 계산
        eigenvals, eigenvecs = np.linalg.eig(A)
        
        # 단위원 생성
        theta = np.linspace(0, 2*np.pi, 100)
        unit_circle = np.array([np.cos(theta), np.sin(theta)])
        
        # 변환된 원 (타원)
        transformed_circle = A @ unit_circle
        
        # 단위원 그리기
        ax.plot(unit_circle[0], unit_circle[1], 'b--', alpha=0.5, linewidth=2, label='단위원')
        
        # 변환된 타원 그리기
        ax.plot(transformed_circle[0], transformed_circle[1], 'r-', linewidth=2, label='변환된 타원')
        
        # 고유벡터들 그리기
        colors = ['green', 'purple']
        for i in range(len(eigenvals)):
            val = eigenvals[i]
            vec = eigenvecs[:, i]
            
            if np.isreal(val):  # 실수 고유값만
                # 원래 고유벡터
                ax.arrow(0, 0, vec[0].real, vec[1].real, 
                        head_width=0.05, head_length=0.05, 
                        fc=colors[i], ec=colors[i], alpha=0.7,
                        label=f'고유벡터 {i+1}')
                
                # 변환된 고유벡터 (스케일된)
                transformed_vec = A @ vec
                ax.arrow(0, 0, transformed_vec[0].real, transformed_vec[1].real,
                        head_width=0.05, head_length=0.05,
                        fc=colors[i], ec=colors[i], linestyle='--',
                        alpha=0.9, label=f'λ{i+1}·v{i+1}')
        
        # 격자 표시
        for x in range(-2, 3):
            ax.axvline(x=x, color='gray', alpha=0.3, linewidth=0.5)
            ax.axhline(y=x, color='gray', alpha=0.3, linewidth=0.5)
        
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_title(f'{name}\nλ = {eigenvals}')
        ax.legend(fontsize=8)
    
    plt.tight_layout()
    plt.show()

def demonstrate_power_method():
    """거듭제곱법 시연"""
    print("\n=== 거듭제곱법 시연 ===\n")
    
    # 테스트 행렬 (지배적 고유값이 있는 경우)
    A = np.array([[4, -2, 1],
                  [1,  1, 1],
                  [1,  1, 2]])
    
    print(f"테스트 행렬 A:\n{A}")
    
    # NumPy로 정확한 고유값 계산
    true_eigenvals, true_eigenvecs = np.linalg.eig(A)
    sorted_idx = np.argsort(np.abs(true_eigenvals))[::-1]
    true_eigenvals = true_eigenvals[sorted_idx]
    true_eigenvecs = true_eigenvecs[:, sorted_idx]
    
    print(f"\n정확한 고유값: {true_eigenvals}")
    print(f"최대 고유값: {true_eigenvals[0]:.6f}")
    
    # 거듭제곱법 적용
    max_eigenval, max_eigenvec, history = EigenSolver.power_method(A)
    
    print(f"\n거듭제곱법 결과:")
    print(f"계산된 최대 고유값: {max_eigenval:.6f}")
    print(f"오차: {abs(max_eigenval - true_eigenvals[0].real):.2e}")
    print(f"반복 횟수: {len(history)}")
    
    # 수렴 과정 시각화
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 고유값 수렴 과정
    ax1.plot(history, 'b-', linewidth=2, label='거듭제곱법')
    ax1.axhline(y=true_eigenvals[0].real, color='red', linestyle='--', 
                linewidth=2, label=f'정확한 값 = {true_eigenvals[0].real:.6f}')
    ax1.set_xlabel('반복 횟수')
    ax1.set_ylabel('고유값 추정치')
    ax1.set_title('거듭제곱법의 수렴 과정')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 오차 (로그 스케일)
    errors = [abs(h - true_eigenvals[0].real) for h in history]
    ax2.semilogy(errors, 'g-', linewidth=2, marker='o', markersize=4)
    ax2.set_xlabel('반복 횟수')
    ax2.set_ylabel('절대 오차 (로그 스케일)')
    ax2.set_title('수렴 오차')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 역거듭제곱법으로 최소 고유값
    min_eigenval, min_eigenvec, _ = EigenSolver.inverse_power_method(A)
    if min_eigenval is not None:
        print(f"\n역거듭제곱법:")
        print(f"계산된 최소 고유값: {min_eigenval:.6f}")
        print(f"정확한 최소 고유값: {true_eigenvals[-1].real:.6f}")
        print(f"오차: {abs(min_eigenval - true_eigenvals[-1].real):.2e}")

def demonstrate_diagonalization():
    """대각화 과정 시연"""
    print("\n=== 대각화 과정 ===\n")
    
    # 대각화 가능한 행렬
    A = np.array([[6, -3],
                  [4, -1]])
    
    print(f"원본 행렬 A:\n{A}")
    
    # 고유값/고유벡터 계산
    eigenvals, eigenvecs = np.linalg.eig(A)
    
    print(f"\n고유값: {eigenvals}")
    print(f"고유벡터 행렬 P:\n{eigenvecs}")
    
    # 대각행렬 D 구성
    D = np.diag(eigenvals)
    print(f"\n대각행렬 D:\n{D}")
    
    # P의 역행렬
    P_inv = np.linalg.inv(eigenvecs)
    print(f"\nP의 역행렬:\n{P_inv}")
    
    # 대각화 검증: A = P D P^(-1)
    A_reconstructed = eigenvecs @ D @ P_inv
    print(f"\n대각화 검증 (A = PDP^(-1)):")
    print(f"재구성된 A:\n{A_reconstructed}")
    print(f"오차: {np.linalg.norm(A - A_reconstructed):.2e}")
    
    # 행렬의 거듭제곱 계산
    n = 5
    A_power_direct = np.linalg.matrix_power(A, n)
    
    # 대각화를 이용한 거듭제곱
    D_power = np.diag(eigenvals**n)
    A_power_diag = eigenvecs @ D_power @ P_inv
    
    print(f"\nA^{n} 계산 비교:")
    print(f"직접 계산:\n{A_power_direct}")
    print(f"대각화 이용:\n{A_power_diag}")
    print(f"오차: {np.linalg.norm(A_power_direct - A_power_diag):.2e}")

def analyze_special_matrices():
    """특별한 행렬들의 고유값 분석"""
    print("\n=== 특별한 행렬들의 고유값 ===\n")
    
    # 1. 대칭행렬
    print("1. 대칭행렬의 성질")
    S = np.array([[4, 2, 1],
                  [2, 3, 1],
                  [1, 1, 2]])
    
    eigenvals_S, eigenvecs_S = np.linalg.eigh(S)  # 대칭행렬 전용 함수
    
    print(f"대칭행렬 S:\n{S}")
    print(f"고유값 (모두 실수): {eigenvals_S}")
    print(f"고유벡터들의 직교성 확인:")
    
    # 고유벡터들의 내적 계산
    for i in range(3):
        for j in range(i+1, 3):
            dot_product = np.dot(eigenvecs_S[:, i], eigenvecs_S[:, j])
            print(f"v{i+1} · v{j+1} = {dot_product:.2e}")
    
    # 2. 직교행렬 (회전행렬)
    print(f"\n2. 직교행렬 (회전행렬)")
    angle = np.pi/4
    R = np.array([[np.cos(angle), -np.sin(angle)],
                  [np.sin(angle),  np.cos(angle)]])
    
    eigenvals_R, eigenvecs_R = np.linalg.eig(R)
    
    print(f"회전행렬 R (45°):\n{R}")
    print(f"고유값: {eigenvals_R}")
    print(f"고유값의 절댓값: {np.abs(eigenvals_R)}")
    print(f"모든 고유값의 절댓값이 1인가? {np.allclose(np.abs(eigenvals_R), 1)}")
    
    # 3. 양정치행렬
    print(f"\n3. 양정치행렬")
    # 양정치 행렬 생성: A = B^T B
    B = np.random.randn(4, 3)
    P = B.T @ B
    
    eigenvals_P = np.linalg.eigvals(P)
    
    print(f"양정치행렬 P = B^T B (3x3):")
    print(f"고유값: {eigenvals_P}")
    print(f"모든 고유값이 양수인가? {np.all(eigenvals_P > 0)}")
    
    # 4. 순환행렬 (Circulant Matrix)
    print(f"\n4. 순환행렬")
    from scipy.linalg import circulant
    
    c = [1, 2, 3, 4]
    C = circulant(c)
    eigenvals_C = np.linalg.eigvals(C)
    
    print(f"순환행렬 C:\n{C}")
    print(f"고유값: {eigenvals_C}")
    
    # DFT와의 관계 확인
    from scipy.fft import fft
    dft_eigenvals = fft(c)
    print(f"DFT로 계산한 고유값: {dft_eigenvals}")
    print(f"일치 여부: {np.allclose(np.sort(eigenvals_C), np.sort(dft_eigenvals))}")

def demonstrate_perturbation_analysis():
    """고유값의 섭동 분석"""
    print("\n=== 고유값 섭동 분석 ===\n")
    
    # 원본 행렬
    A = np.array([[3, 1],
                  [1, 2]])
    
    eigenvals_A, eigenvecs_A = np.linalg.eig(A)
    print(f"원본 행렬 A:\n{A}")
    print(f"원본 고유값: {eigenvals_A}")
    
    # 작은 섭동들
    perturbations = [0.001, 0.01, 0.1, 0.5]
    
    print(f"\n섭동 분석:")
    print(f"{'섭동 크기':<12} {'고유값 변화':<25} {'상대 변화'}")
    print("-" * 60)
    
    for eps in perturbations:
        # 랜덤 섭동 행렬
        np.random.seed(42)
        E = eps * np.random.randn(2, 2)
        
        # 섭동된 행렬
        A_perturbed = A + E
        eigenvals_perturbed = np.linalg.eigvals(A_perturbed)
        
        # 고유값 변화 계산
        changes = np.abs(eigenvals_perturbed - eigenvals_A)
        relative_changes = changes / np.abs(eigenvals_A)
        
        print(f"{eps:<12.3f} {changes:<25} {relative_changes}")
    
    # 조건수와 민감도의 관계
    cond_num = np.linalg.cond(A)
    print(f"\n행렬의 조건수: {cond_num:.6f}")
    print(f"조건수가 작으면 고유값이 안정적입니다.")

def pca_eigenvalue_demo():
    """PCA와 고유값의 관계 데모"""
    print("\n=== PCA와 고유값 ===\n")
    
    # 2D 데이터 생성 (상관관계 있음)
    np.random.seed(42)
    n_samples = 300
    
    # 원본 데이터 (독립)
    data_independent = np.random.randn(n_samples, 2)
    
    # 상관관계를 만드는 변환
    transform_matrix = np.array([[1, 0.7],
                                [0, 1]])
    
    data_correlated = data_independent @ transform_matrix.T
    
    # 데이터 중심화
    data_centered = data_correlated - np.mean(data_correlated, axis=0)
    
    # 공분산 행렬
    cov_matrix = np.cov(data_centered.T)
    print(f"공분산 행렬:\n{cov_matrix}")
    
    # 공분산 행렬의 고유값/고유벡터 (= PCA)
    eigenvals, eigenvecs = np.linalg.eigh(cov_matrix)
    
    # 큰 고유값순으로 정렬
    idx = np.argsort(eigenvals)[::-1]
    eigenvals = eigenvals[idx]
    eigenvecs = eigenvecs[:, idx]
    
    print(f"\nPCA 결과:")
    print(f"주성분 (고유값): {eigenvals}")
    print(f"설명된 분산 비율: {eigenvals / np.sum(eigenvals)}")
    print(f"주성분 벡터 (고유벡터):\n{eigenvecs}")
    
    # 시각화
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # 원본 데이터
    axes[0].scatter(data_correlated[:, 0], data_correlated[:, 1], alpha=0.6)
    axes[0].set_title('원본 데이터')
    axes[0].set_aspect('equal')
    axes[0].grid(True, alpha=0.3)
    
    # 중심화된 데이터 + 주성분
    axes[1].scatter(data_centered[:, 0], data_centered[:, 1], alpha=0.6, label='데이터')
    
    # 주성분 방향 표시
    mean_point = np.array([0, 0])  # 중심화되어 원점
    
    for i, (val, vec) in enumerate(zip(eigenvals, eigenvecs.T)):
        # 고유값의 크기에 비례하여 화살표 길이 조정
        scale = np.sqrt(val) * 2
        axes[1].arrow(mean_point[0], mean_point[1], 
                     vec[0] * scale, vec[1] * scale,
                     head_width=0.1, head_length=0.1, 
                     fc=f'C{i+1}', ec=f'C{i+1}', linewidth=3,
                     label=f'PC{i+1} (λ={val:.3f})')
        
        # 반대 방향도 표시
        axes[1].arrow(mean_point[0], mean_point[1], 
                     -vec[0] * scale, -vec[1] * scale,
                     head_width=0.1, head_length=0.1, 
                     fc=f'C{i+1}', ec=f'C{i+1}', linewidth=3, alpha=0.7)
    
    axes[1].set_title('주성분 분석')
    axes[1].set_aspect('equal')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # PCA 변환된 데이터
    data_pca = data_centered @ eigenvecs
    axes[2].scatter(data_pca[:, 0], data_pca[:, 1], alpha=0.6)
    axes[2].set_title('주성분 좌표계의 데이터')
    axes[2].set_xlabel('첫 번째 주성분')
    axes[2].set_ylabel('두 번째 주성분')
    axes[2].set_aspect('equal')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 차원축소 효과
    print(f"\n차원축소:")
    cumvar = np.cumsum(eigenvals) / np.sum(eigenvals)
    print(f"첫 번째 주성분만 사용 시 보존되는 분산: {cumvar[0]:.1%}")
    print(f"두 주성분 모두 사용 시 보존되는 분산: {cumvar[1]:.1%}")

def spectral_clustering_demo():
    """스펙트럴 클러스터링 데모"""
    print("\n=== 스펙트럴 클러스터링과 고유값 ===\n")
    
    # 클러스터 데이터 생성
    X, y_true = make_blobs(n_samples=200, centers=3, cluster_std=1.5, 
                          center_box=(-10.0, 10.0), random_state=42)
    
    # 유사도 행렬 구성 (가우시안 커널)
    from sklearn.metrics.pairwise import rbf_kernel
    
    gamma = 0.1
    S = rbf_kernel(X, gamma=gamma)
    
    # 차수 행렬
    D = np.diag(np.sum(S, axis=1))
    
    # 라플라시안 행렬
    L = D - S
    
    # 정규화된 라플라시안
    D_sqrt_inv = np.diag(1.0 / np.sqrt(np.diag(D)))
    L_norm = D_sqrt_inv @ L @ D_sqrt_inv
    
    print(f"데이터 포인트 수: {X.shape[0]}")
    print(f"라플라시안 행렬 크기: {L.shape}")
    
    # 라플라시안의 가장 작은 고유값들
    eigenvals, eigenvecs = np.linalg.eigh(L_norm)
    
    print(f"\n가장 작은 5개 고유값: {eigenvals[:5]}")
    print(f"고유값 갭: {eigenvals[3] - eigenvals[2]:.6f}")
    
    # 스펙트럴 임베딩 (가장 작은 k개 고유벡터 사용)
    k = 3  # 클러스터 수
    spectral_embedding = eigenvecs[:, :k]
    
    # K-means로 클러스터링
    from sklearn.cluster import KMeans
    
    kmeans = KMeans(n_clusters=k, random_state=42)
    y_spectral = kmeans.fit_predict(spectral_embedding)
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 원본 데이터
    axes[0, 0].scatter(X[:, 0], X[:, 1], c=y_true, cmap='viridis', alpha=0.7)
    axes[0, 0].set_title('원본 데이터 (참값)')
    axes[0, 0].set_aspect('equal')
    
    # 고유값 스펙트럼
    axes[0, 1].plot(eigenvals[:20], 'bo-', markersize=4)
    axes[0, 1].set_title('라플라시안의 고유값')
    axes[0, 1].set_xlabel('인덱스')
    axes[0, 1].set_ylabel('고유값')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 스펙트럴 임베딩
    axes[1, 0].scatter(spectral_embedding[:, 1], spectral_embedding[:, 2], 
                      c=y_true, cmap='viridis', alpha=0.7)
    axes[1, 0].set_title('스펙트럴 임베딩 (2nd, 3rd 고유벡터)')
    axes[1, 0].set_xlabel('2nd eigenvector')
    axes[1, 0].set_ylabel('3rd eigenvector')
    
    # 클러스터링 결과
    axes[1, 1].scatter(X[:, 0], X[:, 1], c=y_spectral, cmap='viridis', alpha=0.7)
    axes[1, 1].set_title('스펙트럴 클러스터링 결과')
    axes[1, 1].set_aspect('equal')
    
    plt.tight_layout()
    plt.show()
    
    # 정확도 평가
    from sklearn.metrics import adjusted_rand_score
    ari = adjusted_rand_score(y_true, y_spectral)
    print(f"\n클러스터링 정확도 (ARI): {ari:.3f}")

def numerical_methods_comparison():
    """수치적 방법들 비교"""
    print("\n=== 고유값 계산 방법 비교 ===\n")
    
    import time
    
    # 테스트 행렬 크기들
    sizes = [100, 500, 1000]
    
    print(f"{'크기':<8} {'NumPy eig':<12} {'NumPy eigvals':<15} {'Power Method':<15}")
    print("-" * 70)
    
    for n in sizes:
        # 대칭 양정치 행렬 생성
        np.random.seed(42)
        A_rand = np.random.randn(n, n)
        A = A_rand.T @ A_rand  # 양정치로 만들기
        
        # NumPy eig (고유값 + 고유벡터)
        start = time.time()
        eigenvals, eigenvecs = np.linalg.eig(A)
        time_eig = time.time() - start
        
        # NumPy eigvals (고유값만)
        start = time.time()
        eigenvals_only = np.linalg.eigvals(A)
        time_eigvals = time.time() - start
        
        # Power Method (최대 고유값만)
        if n <= 500:  # 시간 절약을 위해 작은 크기만
            start = time.time()
            max_eval, _, _ = EigenSolver.power_method(A, max_iter=100)
            time_power = time.time() - start
        else:
            time_power = float('inf')
        
        print(f"{n:<8} {time_eig:<12.4f} {time_eigvals:<15.4f} {time_power:<15.4f}")
    
    # 큰 희소 행렬에서의 부분 고유값 계산
    print(f"\n희소 행렬에서의 부분 고유값 계산:")
    
    # 대각우세 삼중대각 행렬
    n = 1000
    diag = 2 * np.ones(n)
    off_diag = -1 * np.ones(n-1)
    A_sparse = np.diag(diag) + np.diag(off_diag, 1) + np.diag(off_diag, -1)
    
    # 가장 큰/작은 몇 개 고유값만 계산
    k = 5
    
    start = time.time()
    largest_vals, largest_vecs = eigs(A_sparse, k=k, which='LM')
    time_largest = time.time() - start
    
    start = time.time()
    smallest_vals, smallest_vecs = eigs(A_sparse, k=k, which='SM')
    time_smallest = time.time() - start
    
    print(f"1000×1000 삼중대각 행렬:")
    print(f"가장 큰 5개 고유값 계산: {time_largest:.4f}초")
    print(f"가장 작은 5개 고유값 계산: {time_smallest:.4f}초")
    print(f"가장 큰 고유값들: {np.real(largest_vals)}")
    print(f"가장 작은 고유값들: {np.real(smallest_vals)}")

def real_world_application():
    """실제 데이터에서의 고유값 응용"""
    print("\n=== 실제 응용: 손글씨 숫자 분석 ===\n")
    
    # 손글씨 숫자 데이터 로드
    digits = load_digits()
    X = digits.data  # 8x8 = 64 픽셀
    y = digits.target
    
    print(f"데이터 형태: {X.shape}")
    print(f"클래스 수: {len(np.unique(y))}")
    
    # 데이터 표준화
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # PCA 적용
    cov_matrix = np.cov(X_scaled.T)
    eigenvals, eigenvecs = np.linalg.eigh(cov_matrix)
    
    # 큰 고유값순으로 정렬
    idx = np.argsort(eigenvals)[::-1]
    eigenvals = eigenvals[idx]
    eigenvecs = eigenvecs[:, idx]
    
    # 누적 분산 비율
    cumulative_variance = np.cumsum(eigenvals) / np.sum(eigenvals)
    
    # 90% 분산을 설명하는 주성분 수
    n_components_90 = np.argmax(cumulative_variance >= 0.9) + 1
    n_components_95 = np.argmax(cumulative_variance >= 0.95) + 1
    
    print(f"\n주성분 분석 결과:")
    print(f"전체 특성 수: {len(eigenvals)}")
    print(f"90% 분산 설명에 필요한 주성분: {n_components_90}")
    print(f"95% 분산 설명에 필요한 주성분: {n_components_95}")
    
    # 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 고유값 분포
    axes[0, 0].plot(eigenvals[:50], 'bo-', markersize=3)
    axes[0, 0].set_title('고유값 분포 (상위 50개)')
    axes[0, 0].set_ylabel('고유값')
    axes[0, 0].set_yscale('log')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 누적 분산
    axes[0, 1].plot(cumulative_variance[:50], 'ro-', markersize=3)
    axes[0, 1].axhline(y=0.9, color='green', linestyle='--', 
                      label=f'90% at PC{n_components_90}')
    axes[0, 1].axhline(y=0.95, color='blue', linestyle='--', 
                      label=f'95% at PC{n_components_95}')
    axes[0, 1].set_title('누적 분산 비율')
    axes[0, 1].set_ylabel('누적 분산 비율')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 첫 6개 주성분 (고유벡터) 시각화
    for i in range(6):
        row = i // 3
        col = i % 3
        
        if row == 0:
            ax = axes[row, col+2] if col < 1 else axes[1, col-1]
        else:
            ax = axes[row, col]
        
        # 고유벡터를 8x8 이미지로 재구성
        eigenface = eigenvecs[:, i].reshape(8, 8)
        
        im = ax.imshow(eigenface, cmap='RdBu_r')
        ax.set_title(f'주성분 {i+1}\n(분산: {eigenvals[i]:.1f})')
        ax.axis('off')
        plt.colorbar(im, ax=ax, shrink=0.8)
    
    plt.tight_layout()
    plt.show()
    
    # 차원축소된 데이터로 시각화 (2D)
    X_pca_2d = X_scaled @ eigenvecs[:, :2]
    
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(X_pca_2d[:, 0], X_pca_2d[:, 1], c=y, cmap='tab10', alpha=0.7)
    plt.colorbar(scatter, label='숫자')
    plt.xlabel('첫 번째 주성분')
    plt.ylabel('두 번째 주성분')
    plt.title('PCA로 차원축소된 손글씨 숫자 (2D)')
    plt.grid(True, alpha=0.3)
    plt.show()

def main():
    """메인 실행 함수"""
    print("🎯 Day 3: 고유값과 고유벡터 완전 실습")
    print("=" * 70)
    
    # 기본 예제들
    demonstrate_basic_examples()
    
    # 기하학적 해석
    demonstrate_geometric_interpretation()
    
    # 거듭제곱법
    demonstrate_power_method()
    
    # 대각화
    demonstrate_diagonalization()
    
    # 특별한 행렬들
    analyze_special_matrices()
    
    # 섭동 분석
    demonstrate_perturbation_analysis()
    
    # PCA와 고유값
    pca_eigenvalue_demo()
    
    # 스펙트럴 클러스터링
    spectral_clustering_demo()
    
    # 수치적 방법 비교
    numerical_methods_comparison()
    
    # 실제 응용
    real_world_application()
    
    print("\n" + "=" * 70)
    print("🎯 Day 3 실습 완료!")
    print("\n주요 학습 내용:")
    print("1. 고유값/고유벡터의 정의와 계산")
    print("2. 특성방정식과 해법")
    print("3. 기하학적 해석과 변환의 불변방향")
    print("4. 대각화 과정과 조건")
    print("5. 특별한 행렬들의 고유값 성질")
    print("6. 수치적 방법들 (거듭제곱법, QR 등)")
    print("7. PCA와 스펙트럴 클러스터링")
    print("8. 실제 데이터에서의 응용")
    
    print("\n💡 핵심 인사이트:")
    print("- 고유벡터 = 선형변환에서 방향이 보존되는 특별한 방향")
    print("- 고유값 = 그 방향에서의 확대/축소 비율")
    print("- 대각화 = 고유벡터 기저에서 행렬이 간단해짐")
    print("- PCA = 공분산 행렬의 고유벡터 = 데이터의 주요 방향")
    print("- 스펙트럴 방법 = 그래프/행렬의 고유값으로 구조 분석")
    print("- 큰 고유값 = 중요한 방향, 작은 고유값 = 노이즈 방향")

if __name__ == "__main__":
    main()