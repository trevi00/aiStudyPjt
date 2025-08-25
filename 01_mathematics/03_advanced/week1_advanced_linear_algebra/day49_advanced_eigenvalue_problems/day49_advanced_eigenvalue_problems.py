"""
Day 49: 고급 고유값 문제 (Advanced Eigenvalue Problems)
Advanced Linear Algebra Implementation

이 모듈은 일반화 고유값 문제, 대규모 희소 고유값 계산, Krylov 부분공간 방법,
섭동 이론, 특수 구조 행렬의 고유값 계산 등을 구현합니다.
실용적 응용과 성능 최적화에 중점을 둡니다.
"""

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional, Dict, Union, Callable
import time
import warnings
from abc import ABC, abstractmethod

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

class GeneralizedEigenvalueSolver:
    """일반화 고유값 문제 해결"""
    
    def __init__(self, method: str = 'qz'):
        """
        Args:
            method: 'qz', 'cholesky', 'inverse'
        """
        self.method = method
    
    def solve(self, A: np.ndarray, B: np.ndarray, k: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, dict]:
        """
        일반화 고유값 문제 Av = λBv 해결
        
        Args:
            A, B: 계수 행렬들
            k: 계산할 고유값 개수 (None이면 전체)
            
        Returns:
            tuple: (고유값, 고유벡터, 정보)
        """
        start_time = time.time()
        
        if self.method == 'qz':
            eigenvals, eigenvecs, info = self._solve_qz(A, B, k)
        elif self.method == 'cholesky' and self._is_positive_definite(B):
            eigenvals, eigenvecs, info = self._solve_cholesky(A, B, k)
        elif self.method == 'inverse':
            eigenvals, eigenvecs, info = self._solve_inverse(A, B, k)
        else:
            raise ValueError(f"Unknown method: {self.method}")
        
        info['computation_time'] = time.time() - start_time
        info['method'] = self.method
        
        return eigenvals, eigenvecs, info
    
    def _solve_qz(self, A: np.ndarray, B: np.ndarray, k: Optional[int]) -> Tuple[np.ndarray, np.ndarray, dict]:
        """QZ 알고리즘을 이용한 해결"""
        if k is None or k >= min(A.shape):
            # 전체 고유값 계산
            eigenvals, eigenvecs = la.eig(A, B)
            
            # 정렬
            idx = np.argsort(np.real(eigenvals))
            eigenvals = eigenvals[idx]
            eigenvecs = eigenvecs[:, idx]
            
            info = {
                'full_decomposition': True,
                'computed_eigenvalues': len(eigenvals)
            }
        else:
            # 부분 고유값 계산 (scipy.sparse.linalg 사용)
            try:
                eigenvals, eigenvecs = spla.eigs(A, k=k, M=B, which='LR')
                info = {
                    'full_decomposition': False,
                    'computed_eigenvalues': k
                }
            except:
                # fallback to full decomposition
                eigenvals, eigenvecs = la.eig(A, B)
                idx = np.argsort(np.real(eigenvals))[:k]
                eigenvals = eigenvals[idx]
                eigenvecs = eigenvecs[:, idx]
                info = {
                    'full_decomposition': True,
                    'fallback_used': True,
                    'computed_eigenvalues': k
                }
        
        return eigenvals, eigenvecs, info
    
    def _solve_cholesky(self, A: np.ndarray, B: np.ndarray, k: Optional[int]) -> Tuple[np.ndarray, np.ndarray, dict]:
        """촐레스키 분해를 이용한 해결 (B가 양정치일 때)"""
        # B = LL^T 분해
        L = la.cholesky(B, lower=True)
        L_inv = la.solve_triangular(L, np.eye(L.shape[0]), lower=True)
        
        # 표준 고유값 문제로 변환: L_inv^T A L_inv y = λ y
        A_transformed = L_inv.T @ A @ L_inv
        
        if k is None or k >= min(A.shape):
            eigenvals, eigenvecs_transformed = la.eigh(A_transformed)
        else:
            eigenvals, eigenvecs_transformed = spla.eigsh(A_transformed, k=k, which='SA')
        
        # 원래 고유벡터로 변환: v = L_inv y
        eigenvecs = L_inv @ eigenvecs_transformed
        
        info = {
            'transformation': 'cholesky',
            'B_condition_number': np.linalg.cond(B),
            'computed_eigenvalues': len(eigenvals)
        }
        
        return eigenvals, eigenvecs, info
    
    def _solve_inverse(self, A: np.ndarray, B: np.ndarray, k: Optional[int]) -> Tuple[np.ndarray, np.ndarray, dict]:
        """역행렬을 이용한 해결"""
        if np.linalg.cond(B) > 1e12:
            warnings.warn("B is nearly singular, results may be inaccurate")
        
        # B^(-1)A의 고유값 계산
        B_inv_A = la.solve(B, A)
        
        if k is None or k >= min(A.shape):
            eigenvals, eigenvecs = la.eig(B_inv_A)
        else:
            eigenvals, eigenvecs = spla.eigs(B_inv_A, k=k, which='LR')
        
        info = {
            'transformation': 'inverse',
            'B_condition_number': np.linalg.cond(B),
            'computed_eigenvalues': len(eigenvals)
        }
        
        return eigenvals, eigenvecs, info
    
    def _is_positive_definite(self, A: np.ndarray, tol: float = 1e-8) -> bool:
        """양정치성 확인"""
        try:
            eigenvals = la.eigvals(A)
            return np.all(np.real(eigenvals) > tol)
        except:
            return False


class KrylovSubspaceMethod:
    """Krylov 부분공간 방법들"""
    
    def __init__(self, max_iter: int = 100, tol: float = 1e-10):
        self.max_iter = max_iter
        self.tol = tol
    
    def power_iteration(self, A: np.ndarray, v0: Optional[np.ndarray] = None) -> Tuple[float, np.ndarray, dict]:
        """
        거듭제곱법 (Power Iteration)
        
        Args:
            A: 입력 행렬
            v0: 초기 벡터
            
        Returns:
            tuple: (최대 고유값, 고유벡터, 정보)
        """
        n = A.shape[0]
        if v0 is None:
            v = np.random.randn(n)
        else:
            v = v0.copy()
        
        v = v / np.linalg.norm(v)
        
        eigenvalues = []
        start_time = time.time()
        
        for iteration in range(self.max_iter):
            # Av 계산
            Av = A @ v
            
            # Rayleigh 몫
            eigenval = v.T @ Av
            eigenvalues.append(eigenval)
            
            # 정규화
            v_new = Av / np.linalg.norm(Av)
            
            # 수렴 확인
            residual = np.linalg.norm(A @ v - eigenval * v)
            if residual < self.tol:
                break
            
            v = v_new
        
        info = {
            'iterations': iteration + 1,
            'final_residual': residual,
            'eigenvalue_history': eigenvalues,
            'computation_time': time.time() - start_time,
            'converged': residual < self.tol
        }
        
        return eigenval, v, info
    
    def inverse_iteration(self, A: np.ndarray, sigma: float, v0: Optional[np.ndarray] = None) -> Tuple[float, np.ndarray, dict]:
        """
        역반복법 (Inverse Iteration)
        
        Args:
            A: 입력 행렬
            sigma: 이동 매개변수
            v0: 초기 벡터
            
        Returns:
            tuple: (sigma에 가장 가까운 고유값, 고유벡터, 정보)
        """
        n = A.shape[0]
        if v0 is None:
            v = np.random.randn(n)
        else:
            v = v0.copy()
        
        v = v / np.linalg.norm(v)
        
        # LU 분해 (한 번만)
        A_shifted = A - sigma * np.eye(n)
        
        try:
            lu, piv = la.lu_factor(A_shifted)
        except la.LinAlgError:
            # 특이행렬인 경우 약간 이동
            A_shifted += 1e-12 * np.eye(n)
            lu, piv = la.lu_factor(A_shifted)
        
        eigenvalues = []
        start_time = time.time()
        
        for iteration in range(self.max_iter):
            # (A - σI)^(-1) v 계산
            v_new = la.lu_solve((lu, piv), v)
            
            # Rayleigh 몫
            eigenval = v.T @ (A @ v) / (v.T @ v)
            eigenvalues.append(eigenval)
            
            # 정규화
            v_new = v_new / np.linalg.norm(v_new)
            
            # 수렴 확인
            residual = np.linalg.norm(A @ v_new - eigenval * v_new)
            if residual < self.tol:
                break
            
            v = v_new
        
        info = {
            'iterations': iteration + 1,
            'final_residual': residual,
            'eigenvalue_history': eigenvalues,
            'computation_time': time.time() - start_time,
            'converged': residual < self.tol,
            'shift': sigma
        }
        
        return eigenval, v, info
    
    def arnoldi(self, A: np.ndarray, v0: np.ndarray, m: int) -> Tuple[np.ndarray, np.ndarray, dict]:
        """
        Arnoldi 과정
        
        Args:
            A: 입력 행렬
            v0: 시작 벡터
            m: Krylov 부분공간 차원
            
        Returns:
            tuple: (V_m (정규직교 기저), H_m (상헤센베르크 행렬), 정보)
        """
        n = A.shape[0]
        V = np.zeros((n, m + 1))
        H = np.zeros((m + 1, m))
        
        # 초기화
        V[:, 0] = v0 / np.linalg.norm(v0)
        
        start_time = time.time()
        
        for j in range(m):
            # w = A * v_j
            w = A @ V[:, j]
            
            # Gram-Schmidt 정규직교화
            for i in range(j + 1):
                H[i, j] = np.dot(w, V[:, i])
                w = w - H[i, j] * V[:, i]
            
            # 다음 벡터 계산
            H[j + 1, j] = np.linalg.norm(w)
            
            if H[j + 1, j] < self.tol:
                # Lucky breakdown
                break
            
            V[:, j + 1] = w / H[j + 1, j]
        
        info = {
            'computation_time': time.time() - start_time,
            'krylov_dimension': j + 1,
            'breakdown': H[j + 1, j] < self.tol if j < m - 1 else False
        }
        
        return V[:, :j + 1], H[:j + 1, :j + 1], info
    
    def lanczos(self, A: np.ndarray, v0: np.ndarray, m: int) -> Tuple[np.ndarray, np.ndarray, dict]:
        """
        Lanczos 과정 (대칭/에르미트 행렬용)
        
        Args:
            A: 대칭 행렬
            v0: 시작 벡터
            m: Krylov 부분공간 차원
            
        Returns:
            tuple: (V_m (정규직교 기저), T_m (삼대각 행렬), 정보)
        """
        n = A.shape[0]
        V = np.zeros((n, m + 1))
        T = np.zeros((m, m))
        
        # 초기화
        V[:, 0] = v0 / np.linalg.norm(v0)
        beta = 0
        
        start_time = time.time()
        orthogonality_loss = []
        
        for j in range(m):
            # w = A * v_j - β * v_{j-1}
            w = A @ V[:, j]
            if j > 0:
                w = w - beta * V[:, j - 1]
            
            # α_j = <w, v_j>
            alpha = np.dot(w, V[:, j])
            T[j, j] = alpha
            
            # w = w - α_j * v_j
            w = w - alpha * V[:, j]
            
            # 재직교화 (선택적)
            if j > 0:
                # 직교성 확인
                overlap = np.abs(np.dot(w, V[:, :j + 1]))
                max_overlap = np.max(overlap)
                orthogonality_loss.append(max_overlap)
                
                # 재직교화 기준
                if max_overlap > np.sqrt(self.tol):
                    for i in range(j + 1):
                        proj = np.dot(w, V[:, i])
                        w = w - proj * V[:, i]
            
            # β_{j+1} = ||w||
            beta = np.linalg.norm(w)
            
            if beta < self.tol:
                # Lucky breakdown
                break
            
            if j < m - 1:
                T[j + 1, j] = T[j, j + 1] = beta
                V[:, j + 1] = w / beta
        
        info = {
            'computation_time': time.time() - start_time,
            'krylov_dimension': j + 1,
            'breakdown': beta < self.tol if j < m - 1 else False,
            'orthogonality_loss': orthogonality_loss
        }
        
        return V[:, :j + 1], T[:j + 1, :j + 1], info


class PerturbationTheory:
    """섭동 이론 구현"""
    
    def __init__(self, tol: float = 1e-12):
        self.tol = tol
    
    def eigenvalue_sensitivity(self, A: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        고유값 민감도 분석 (조건수 계산)
        
        Args:
            A: 입력 행렬
            
        Returns:
            tuple: (조건수들, 정보)
        """
        # 우고유벡터와 좌고유벡터 계산
        eigenvals, right_vecs = la.eig(A)
        left_vecs = la.eig(A.T)[1]
        
        condition_numbers = np.zeros(len(eigenvals))
        
        for i in range(len(eigenvals)):
            # 정규화
            v_right = right_vecs[:, i]
            v_left = left_vecs[:, i].conj()
            
            # 조건수 계산
            numerator = np.linalg.norm(v_right) * np.linalg.norm(v_left)
            denominator = np.abs(np.vdot(v_left, v_right))
            
            if denominator > self.tol:
                condition_numbers[i] = numerator / denominator
            else:
                condition_numbers[i] = np.inf  # 결함 고유값
        
        info = {
            'eigenvalues': eigenvals,
            'defective_eigenvalues': np.sum(np.isinf(condition_numbers)),
            'max_condition_number': np.max(condition_numbers[np.isfinite(condition_numbers)])
        }
        
        return condition_numbers, info
    
    def first_order_perturbation(self, A0: np.ndarray, A1: np.ndarray, epsilon: float) -> dict:
        """
        1차 섭동 이론: A(ε) = A0 + ε*A1
        
        Args:
            A0: 기준 행렬
            A1: 섭동 행렬
            epsilon: 섭동 매개변수
            
        Returns:
            dict: 섭동 결과
        """
        # 기준 고유값/벡터
        eigenvals0, eigenvecs0 = la.eig(A0)
        left_vecs0 = la.eig(A0.T)[1]
        
        # 1차 섭동 계산
        eigenval_perturbations = np.zeros(len(eigenvals0), dtype=complex)
        
        for i in range(len(eigenvals0)):
            v_right = eigenvecs0[:, i]
            v_left = left_vecs0[:, i].conj()
            
            # 정규화 (biorthogonal)
            norm_factor = np.vdot(v_left, v_right)
            
            if np.abs(norm_factor) > self.tol:
                # λ_1^(i) = <w_i, A1 v_i> / <w_i, v_i>
                eigenval_perturbations[i] = np.vdot(v_left, A1 @ v_right) / norm_factor
            else:
                eigenval_perturbations[i] = np.nan  # 결함 고유값
        
        # 전체 섭동된 고유값
        perturbed_eigenvals = eigenvals0 + epsilon * eigenval_perturbations
        
        # 정확한 계산과 비교
        A_perturbed = A0 + epsilon * A1
        exact_eigenvals = la.eigvals(A_perturbed)
        
        # 매칭 (가장 가까운 고유값끼리)
        errors = []
        for i, perturbed in enumerate(perturbed_eigenvals):
            if not np.isnan(perturbed):
                distances = np.abs(exact_eigenvals - perturbed)
                min_idx = np.argmin(distances)
                errors.append(distances[min_idx])
            else:
                errors.append(np.nan)
        
        return {
            'original_eigenvalues': eigenvals0,
            'first_order_corrections': eigenval_perturbations,
            'perturbed_eigenvalues': perturbed_eigenvals,
            'exact_eigenvalues': exact_eigenvals,
            'approximation_errors': np.array(errors),
            'max_error': np.nanmax(errors)
        }


class SpecialStructureEigenvalue:
    """특수 구조 행렬의 고유값 계산"""
    
    def circulant_eigenvalues(self, c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        순환행렬의 고유값 계산
        
        Args:
            c: 첫 번째 행 (또는 열)
            
        Returns:
            tuple: (고유값, 고유벡터)
        """
        n = len(c)
        
        # DFT를 이용한 고유값 계산
        eigenvals = np.fft.fft(c)
        
        # 고유벡터들 (DFT 기저)
        eigenvecs = np.zeros((n, n), dtype=complex)
        omega = np.exp(2j * np.pi / n)
        
        for k in range(n):
            for j in range(n):
                eigenvecs[j, k] = omega**(j * k) / np.sqrt(n)
        
        return eigenvals, eigenvecs
    
    def toeplitz_eigenvalues_approx(self, c: np.ndarray, r: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        토플리츠 행렬의 근사 고유값 계산
        
        Args:
            c: 첫 번째 열
            r: 첫 번째 행
            
        Returns:
            tuple: (근사 고유값, 근사 고유벡터)
        """
        n = len(c)
        
        # 순환행렬로 확장
        circ_first_row = np.concatenate([r, c[-1:0:-1]])
        
        # 순환행렬의 고유값
        circ_eigenvals = np.fft.fft(circ_first_row)
        
        # 토플리츠 부분만 추출 (근사)
        toeplitz_eigenvals = circ_eigenvals[:n]
        
        # 고유벡터 (sin/cos 기저 근사)
        eigenvecs = np.zeros((n, n))
        for k in range(n):
            for j in range(n):
                if k == 0:
                    eigenvecs[j, k] = 1 / np.sqrt(n)
                elif k <= n // 2:
                    eigenvecs[j, k] = np.sqrt(2 / n) * np.cos(2 * np.pi * k * j / n)
                else:
                    eigenvecs[j, k] = np.sqrt(2 / n) * np.sin(2 * np.pi * (n - k) * j / n)
        
        return toeplitz_eigenvals.real, eigenvecs
    
    def graph_laplacian_eigenvalues(self, adjacency: np.ndarray) -> Tuple[np.ndarray, np.ndarray, dict]:
        """
        그래프 라플라시안의 고유값 계산
        
        Args:
            adjacency: 인접 행렬
            
        Returns:
            tuple: (고유값, 고유벡터, 그래프 정보)
        """
        # 차수 행렬
        degrees = np.sum(adjacency, axis=1)
        D = np.diag(degrees)
        
        # 라플라시안 행렬
        L = D - adjacency
        
        # 고유값 계산 (대칭이므로 실고유값)
        eigenvals, eigenvecs = la.eigh(L)
        
        # 그래프 특성 분석
        algebraic_connectivity = eigenvals[1] if len(eigenvals) > 1 else 0
        num_components = np.sum(eigenvals < 1e-10)
        
        info = {
            'algebraic_connectivity': algebraic_connectivity,
            'number_of_components': num_components,
            'max_degree': np.max(degrees),
            'average_degree': np.mean(degrees),
            'is_connected': num_components == 1
        }
        
        return eigenvals, eigenvecs, info


def demonstrate_generalized_eigenvalue():
    """일반화 고유값 문제 시연"""
    print("=== 일반화 고유값 문제 시연 ===\n")
    
    # 구조역학 문제 시뮬레이션 (K φ = λ M φ)
    n = 5
    
    # 강성 행렬 (양정치)
    K = np.random.randn(n, n)
    K = K.T @ K + np.eye(n)
    
    # 질량 행렬 (양정치)
    M = np.random.randn(n, n)
    M = M.T @ M + 0.1 * np.eye(n)
    
    print(f"강성 행렬 조건수: {np.linalg.cond(K):.2f}")
    print(f"질량 행렬 조건수: {np.linalg.cond(M):.2f}")
    
    methods = ['qz', 'cholesky', 'inverse']
    
    for method in methods:
        try:
            solver = GeneralizedEigenvalueSolver(method=method)
            eigenvals, eigenvecs, info = solver.solve(K, M, k=3)
            
            print(f"\n{method.upper()} 방법:")
            print(f"  계산 시간: {info['computation_time']:.6f}초")
            print(f"  고유값: {eigenvals[:3]}")
            
            # 검증: K φ = λ M φ
            residuals = []
            for i in range(min(3, len(eigenvals))):
                lam = eigenvals[i]
                phi = eigenvecs[:, i]
                residual = np.linalg.norm(K @ phi - lam * M @ phi)
                residuals.append(residual)
            
            print(f"  잔차: {np.array(residuals)}")
            
        except Exception as e:
            print(f"\n{method.upper()} 방법: 실패 - {e}")


def demonstrate_krylov_methods():
    """Krylov 부분공간 방법 시연"""
    print("\n\n=== Krylov 부분공간 방법 시연 ===\n")
    
    krylov = KrylovSubspaceMethod(max_iter=100, tol=1e-10)
    
    # 테스트 행렬 생성
    n = 20
    A = np.random.randn(n, n)
    A = (A + A.T) / 2  # 대칭으로 만들기
    
    # 실제 고유값 (비교용)
    true_eigenvals = la.eigvals(A)
    max_eigenval = np.max(true_eigenvals)
    
    print(f"실제 최대 고유값: {max_eigenval:.6f}")
    
    # 1. Power Iteration
    eigenval_power, eigenvec_power, info_power = krylov.power_iteration(A)
    
    print(f"\nPower Iteration:")
    print(f"  반복 횟수: {info_power['iterations']}")
    print(f"  계산된 고유값: {eigenval_power:.6f}")
    print(f"  오차: {abs(eigenval_power - max_eigenval):.2e}")
    print(f"  최종 잔차: {info_power['final_residual']:.2e}")
    
    # 2. Inverse Iteration (내부 고유값)
    sigma = np.median(true_eigenvals)  # 중간값 근처
    eigenval_inverse, eigenvec_inverse, info_inverse = krylov.inverse_iteration(A, sigma)
    
    # 가장 가까운 실제 고유값 찾기
    closest_true = true_eigenvals[np.argmin(np.abs(true_eigenvals - eigenval_inverse))]
    
    print(f"\nInverse Iteration (σ = {sigma:.6f}):")
    print(f"  반복 횟수: {info_inverse['iterations']}")
    print(f"  계산된 고유값: {eigenval_inverse:.6f}")
    print(f"  가장 가까운 실제값: {closest_true:.6f}")
    print(f"  오차: {abs(eigenval_inverse - closest_true):.2e}")
    
    # 3. Lanczos 방법
    v0 = np.random.randn(n)
    m = 10
    V, T, info_lanczos = krylov.lanczos(A, v0, m)
    
    # 삼대각 행렬의 고유값 (Ritz 값들)
    ritz_values = la.eigvals(T)
    
    print(f"\nLanczos 방법 (m = {m}):")
    print(f"  Krylov 차원: {info_lanczos['krylov_dimension']}")
    print(f"  Ritz 값들: {ritz_values[:5]}")
    
    # 수렴성 시각화
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.semilogy(range(len(info_power['eigenvalue_history'])), 
                 np.abs(np.array(info_power['eigenvalue_history']) - max_eigenval))
    plt.xlabel('반복 횟수')
    plt.ylabel('고유값 오차')
    plt.title('Power Iteration 수렴성')
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.semilogy(range(len(info_inverse['eigenvalue_history'])), 
                 np.abs(np.array(info_inverse['eigenvalue_history']) - closest_true))
    plt.xlabel('반복 횟수')
    plt.ylabel('고유값 오차')
    plt.title('Inverse Iteration 수렴성')
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()


def demonstrate_perturbation_theory():
    """섭동 이론 시연"""
    print("\n\n=== 섭동 이론 시연 ===\n")
    
    perturbation = PerturbationTheory()
    
    # 기준 행렬 (약간의 비대칭성 추가)
    n = 4
    A0 = np.diag([1, 2, 3, 4]) + 0.1 * np.random.randn(n, n)
    
    # 섭동 행렬
    A1 = np.random.randn(n, n)
    
    print(f"기준 행렬 A0의 고유값: {la.eigvals(A0)}")
    
    # 조건수 분석
    condition_numbers, cond_info = perturbation.eigenvalue_sensitivity(A0)
    
    print(f"\n고유값 조건수들: {condition_numbers}")
    print(f"결함 고유값 개수: {cond_info['defective_eigenvalues']}")
    print(f"최대 조건수: {cond_info['max_condition_number']:.2f}")
    
    # 1차 섭동 분석
    epsilons = [0.01, 0.1, 0.2]
    
    print(f"\n1차 섭동 이론 검증:")
    print(f"{'ε':<8} {'최대 오차':<15} {'평균 오차':<15}")
    print("-" * 40)
    
    for eps in epsilons:
        result = perturbation.first_order_perturbation(A0, A1, eps)
        max_error = result['max_error']
        avg_error = np.nanmean(result['approximation_errors'])
        
        print(f"{eps:<8.2f} {max_error:<15.2e} {avg_error:<15.2e}")
    
    # 섭동의 시각화
    eps_range = np.linspace(0, 0.5, 50)
    eigenval_tracks = []
    
    for eps in eps_range:
        A_perturbed = A0 + eps * A1
        eigenvals = la.eigvals(A_perturbed)
        eigenval_tracks.append(eigenvals)
    
    eigenval_tracks = np.array(eigenval_tracks)
    
    plt.figure(figsize=(10, 6))
    for i in range(n):
        plt.plot(eps_range, eigenval_tracks[:, i].real, 'o-', label=f'λ_{i+1}')
    
    plt.xlabel('섭동 매개변수 ε')
    plt.ylabel('고유값 (실수부)')
    plt.title('고유값의 섭동 추적')
    plt.legend()
    plt.grid(True)
    plt.show()


def demonstrate_special_structures():
    """특수 구조 행렬들 시연"""
    print("\n\n=== 특수 구조 행렬 고유값 ===\n")
    
    special = SpecialStructureEigenvalue()
    
    # 1. 순환행렬
    n = 8
    c = np.array([2, -1, 0, 0, 0, 0, 0, -1])  # 이산 라플라시안
    
    eigenvals_circ, eigenvecs_circ = special.circulant_eigenvalues(c)
    
    print(f"순환행렬 (n={n}):")
    print(f"  고유값: {eigenvals_circ.real}")
    
    # 검증: 직접 구성한 순환행렬과 비교
    from scipy.linalg import circulant
    C = circulant(c)
    eigenvals_direct = la.eigvals(C)
    error = np.max(np.abs(np.sort(eigenvals_circ.real) - np.sort(eigenvals_direct.real)))
    print(f"  직접 계산과의 오차: {error:.2e}")
    
    # 2. 그래프 라플라시안
    # 경로 그래프 생성
    n_nodes = 6
    adjacency = np.zeros((n_nodes, n_nodes))
    for i in range(n_nodes - 1):
        adjacency[i, i + 1] = adjacency[i + 1, i] = 1
    
    eigenvals_graph, eigenvecs_graph, graph_info = special.graph_laplacian_eigenvalues(adjacency)
    
    print(f"\n경로 그래프 라플라시안 (n={n_nodes}):")
    print(f"  고유값: {eigenvals_graph}")
    print(f"  대수적 연결성: {graph_info['algebraic_connectivity']:.6f}")
    print(f"  연결 성분 수: {graph_info['number_of_components']}")
    print(f"  연결 여부: {graph_info['is_connected']}")
    
    # 그래프 시각화
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    # 그래프 구조
    for i in range(n_nodes - 1):
        plt.plot([i, i + 1], [0, 0], 'ko-', markersize=10, linewidth=2)
    plt.xlim(-0.5, n_nodes - 0.5)
    plt.ylim(-0.5, 0.5)
    plt.title('경로 그래프')
    plt.xlabel('노드')
    
    plt.subplot(1, 2, 2)
    plt.stem(range(len(eigenvals_graph)), eigenvals_graph)
    plt.xlabel('고유값 인덱스')
    plt.ylabel('고유값')
    plt.title('라플라시안 스펙트럼')
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()


def performance_comparison():
    """성능 비교"""
    print("\n\n=== 성능 비교 ===\n")
    
    sizes = [50, 100, 200, 500]
    methods = ['full_eigen', 'sparse_eigs', 'lanczos']
    
    results = {method: [] for method in methods}
    
    for size in sizes:
        print(f"\n행렬 크기: {size}×{size}")
        
        # 희소 대칭 행렬 생성
        A = sp.diags([1, -2, 1], [-1, 0, 1], shape=(size, size), format='csr')
        A = A.toarray()
        
        # 전체 고유값 계산
        start_time = time.time()
        eigenvals_full = la.eigvals(A)
        time_full = time.time() - start_time
        results['full_eigen'].append(time_full)
        print(f"  전체 고유값: {time_full:.6f}초")
        
        # 희소 고유값 계산 (상위 5개)
        k = min(5, size - 1)
        try:
            start_time = time.time()
            eigenvals_sparse = spla.eigsh(A, k=k, which='LA', return_eigenvectors=False)
            time_sparse = time.time() - start_time
            results['sparse_eigs'].append(time_sparse)
            print(f"  희소 고유값 (k={k}): {time_sparse:.6f}초")
        except:
            results['sparse_eigs'].append(np.nan)
            print(f"  희소 고유값: 실패")
        
        # Lanczos 방법
        try:
            krylov = KrylovSubspaceMethod()
            v0 = np.random.randn(size)
            start_time = time.time()
            V, T, info = krylov.lanczos(A, v0, k)
            time_lanczos = time.time() - start_time
            results['lanczos'].append(time_lanczos)
            print(f"  Lanczos (m={k}): {time_lanczos:.6f}초")
        except:
            results['lanczos'].append(np.nan)
            print(f"  Lanczos: 실패")
    
    # 결과 시각화
    plt.figure(figsize=(10, 6))
    
    for method in methods:
        valid_results = [r for r in results[method] if not np.isnan(r)]
        valid_sizes = [sizes[i] for i, r in enumerate(results[method]) if not np.isnan(r)]
        
        if valid_results:
            plt.loglog(valid_sizes, valid_results, 'o-', label=method, linewidth=2, markersize=6)
    
    plt.xlabel('Matrix Size')
    plt.ylabel('Computation Time (seconds)')
    plt.title('Eigenvalue Computation Performance Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    
    return results


if __name__ == "__main__":
    print("Day 49: 고급 고유값 문제 구현")
    print("="*60)
    
    # 1. 일반화 고유값 문제
    demonstrate_generalized_eigenvalue()
    
    # 2. Krylov 부분공간 방법
    demonstrate_krylov_methods()
    
    # 3. 섭동 이론
    demonstrate_perturbation_theory()
    
    # 4. 특수 구조 행렬
    demonstrate_special_structures()
    
    # 5. 성능 비교
    perf_results = performance_comparison()
    
    print("\n\n=== Week 1 고급 선형대수 완료 ===")
    print("고급 고유값 문제의 핵심 개념들을 성공적으로 구현했습니다:")
    print("- 일반화 고유값 문제: QZ, 촐레스키, 역행렬 방법")
    print("- Krylov 부분공간: Power, Inverse, Arnoldi, Lanczos 방법")
    print("- 섭동 이론: 조건수 분석과 1차 섭동")
    print("- 특수 구조: 순환행렬, 토플리츠, 그래프 라플라시안")
    print("- 대규모 계산 최적화와 성능 분석")
    print("\nWeek 1: 고급 선형대수 (Day 43-49) 완성!")
    print("다음 Week 2에서는 미분기하학과 다양체를 탐구합니다.")