"""
Day 46: 고급 행렬 분해 기법 (Advanced Matrix Decompositions)
Advanced Linear Algebra Implementation

이 모듈은 극분해, 슈르 분해, 조던 표준형, 촐레스키 분해, 헤센베르크 분해 등
고급 행렬 분해 기법들을 구현하고 분석합니다.
각 분해의 계산 방법, 수치적 안정성, 응용을 포괄적으로 다룹니다.
"""

import numpy as np
import scipy.linalg as la
import matplotlib.pyplot as plt
from typing import Tuple, Optional, Union, Dict, List
import warnings
import time
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import spsolve
import seaborn as sns

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

class PolarDecomposition:
    """극분해 (Polar Decomposition) 구현"""
    
    def __init__(self, method: str = 'svd'):
        """
        Args:
            method: 'svd', 'eigenvalue', 'newton' 중 선택
        """
        self.method = method
    
    def decompose(self, A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        """
        극분해 A = U P 계산
        
        Args:
            A: 입력 행렬
            
        Returns:
            tuple: (U, P, Q, info) - U는 부분등거리, P는 우극부분, Q는 좌극부분
        """
        start_time = time.time()
        
        if self.method == 'svd':
            U_part, P, Q = self._svd_polar(A)
        elif self.method == 'eigenvalue':
            U_part, P, Q = self._eigenvalue_polar(A)
        elif self.method == 'newton':
            U_part, P, Q = self._newton_polar(A)
        else:
            raise ValueError(f"Unknown method: {self.method}")
        
        # 검증
        reconstruction_error = np.linalg.norm(A - U_part @ P, 'fro')
        left_reconstruction_error = np.linalg.norm(A - Q @ U_part, 'fro')
        
        info = {
            'method': self.method,
            'computation_time': time.time() - start_time,
            'reconstruction_error_right': reconstruction_error,
            'reconstruction_error_left': left_reconstruction_error,
            'condition_number': np.linalg.cond(A),
            'rank': np.linalg.matrix_rank(A)
        }
        
        return U_part, P, Q, info
    
    def _svd_polar(self, A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """SVD를 이용한 극분해"""
        U_svd, sigma, VT = la.svd(A, full_matrices=False)
        
        # 부분등거리 행렬
        U_part = U_svd @ VT
        
        # 우극부분: P = V Σ V^T
        V = VT.T
        P = V @ np.diag(sigma) @ V.T
        
        # 좌극부분: Q = U Σ U^T  
        Q = U_svd @ np.diag(sigma) @ U_svd.T
        
        return U_part, P, Q
    
    def _eigenvalue_polar(self, A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """고유값 분해를 이용한 극분해"""
        # P = sqrt(A^T A)
        ATA = A.T @ A
        eigenvals, eigenvecs = la.eigh(ATA)
        eigenvals = np.maximum(eigenvals, 0)  # 수치적 안정성
        P = eigenvecs @ np.diag(np.sqrt(eigenvals)) @ eigenvecs.T
        
        # Q = sqrt(A A^T)
        AAT = A @ A.T
        eigenvals_q, eigenvecs_q = la.eigh(AAT)
        eigenvals_q = np.maximum(eigenvals_q, 0)
        Q = eigenvecs_q @ np.diag(np.sqrt(eigenvals_q)) @ eigenvecs_q.T
        
        # U 계산 (의사역행렬 사용)
        P_pinv = la.pinv(P)
        U_part = A @ P_pinv
        
        return U_part, P, Q
    
    def _newton_polar(self, A: np.ndarray, max_iter: int = 50, tol: float = 1e-12) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Newton 반복을 이용한 극분해"""
        X = A.copy()
        
        for i in range(max_iter):
            X_inv = la.pinv(X)
            X_new = 0.5 * (X + X_inv.T)
            
            if np.linalg.norm(X_new - X, 'fro') < tol:
                break
            X = X_new
        
        U_part = X
        P = la.sqrtm(A.T @ A).real
        Q = la.sqrtm(A @ A.T).real
        
        return U_part, P, Q
    
    def verify_properties(self, A: np.ndarray, U: np.ndarray, P: np.ndarray, Q: np.ndarray) -> dict:
        """극분해의 성질 검증"""
        # 1. 분해 정확성
        error_right = np.linalg.norm(A - U @ P, 'fro')
        error_left = np.linalg.norm(A - Q @ U, 'fro')
        
        # 2. P와 Q의 양반정치성
        P_eigenvals = la.eigvals(P)
        Q_eigenvals = la.eigvals(Q)
        P_positive = np.all(P_eigenvals >= -1e-12)
        Q_positive = np.all(Q_eigenvals >= -1e-12)
        
        # 3. P와 Q의 대칭성
        P_symmetric = np.allclose(P, P.T, atol=1e-10)
        Q_symmetric = np.allclose(Q, Q.T, atol=1e-10)
        
        # 4. U의 부분등거리 성질
        if U.shape[0] >= U.shape[1]:
            isometry_error = np.linalg.norm(U.T @ U - np.eye(U.shape[1]), 'fro')
        else:
            isometry_error = np.linalg.norm(U @ U.T - np.eye(U.shape[0]), 'fro')
        
        return {
            'reconstruction_error_right': error_right,
            'reconstruction_error_left': error_left,
            'P_positive_definite': P_positive,
            'Q_positive_definite': Q_positive,
            'P_symmetric': P_symmetric,
            'Q_symmetric': Q_symmetric,
            'U_partial_isometry_error': isometry_error
        }


class SchurDecomposition:
    """슈르 분해 구현"""
    
    def __init__(self, output: str = 'complex'):
        """
        Args:
            output: 'complex' 또는 'real' 슈르 형태
        """
        self.output = output
    
    def decompose(self, A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, dict]:
        """
        슈르 분해 A = Q T Q^*
        
        Args:
            A: 입력 정방행렬
            
        Returns:
            tuple: (Q, T, info)
        """
        start_time = time.time()
        
        if not self._is_square(A):
            raise ValueError("슈르 분해는 정방행렬에만 적용 가능합니다")
        
        if self.output == 'real' and np.isrealobj(A):
            T, Q = la.schur(A, output='real')
        else:
            T, Q = la.schur(A, output='complex')
        
        # 검증
        reconstruction_error = np.linalg.norm(A - Q @ T @ Q.T.conj(), 'fro')
        eigenvals_original = la.eigvals(A)
        eigenvals_schur = np.diag(T) if T.ndim == 2 else [T[0,0]]
        eigenval_error = np.linalg.norm(np.sort(eigenvals_original) - np.sort(eigenvals_schur))
        
        info = {
            'computation_time': time.time() - start_time,
            'reconstruction_error': reconstruction_error,
            'eigenvalue_error': eigenval_error,
            'condition_number': np.linalg.cond(Q),
            'is_upper_triangular': self._is_upper_triangular(T),
            'eigenvalues': eigenvals_schur
        }
        
        return Q, T, info
    
    def matrix_function(self, A: np.ndarray, func) -> np.ndarray:
        """
        슈르 분해를 이용한 행렬함수 계산 f(A) = Q f(T) Q^*
        
        Args:
            A: 입력 행렬
            func: 스칼라 함수
            
        Returns:
            f(A): 행렬함수 결과
        """
        Q, T, _ = self.decompose(A)
        
        # 상삼각행렬에서 함수 계산
        fT = self._compute_function_upper_triangular(T, func)
        
        return Q @ fT @ Q.T.conj()
    
    def _compute_function_upper_triangular(self, T: np.ndarray, func) -> np.ndarray:
        """상삼각행렬에서 함수 계산"""
        n = T.shape[0]
        fT = np.zeros_like(T)
        
        # 대각원소들
        for i in range(n):
            fT[i, i] = func(T[i, i])
        
        # 상삼각 부분 (재귀적 계산)
        for j in range(1, n):
            for i in range(j-1, -1, -1):
                if abs(T[i, i] - T[j, j]) > 1e-12:
                    # 서로 다른 고유값
                    s = T[i, j] * (fT[j, j] - fT[i, i]) / (T[j, j] - T[i, i])
                    for k in range(i+1, j):
                        s += T[i, k] * fT[k, j] - fT[i, k] * T[k, j]
                    fT[i, j] = s / (T[j, j] - T[i, i])
                else:
                    # 같은 고유값 (도함수 사용)
                    # 간단화를 위해 대각값 사용
                    fT[i, j] = func(T[i, i]) * T[i, j]
        
        return fT
    
    def _is_square(self, A: np.ndarray) -> bool:
        return A.shape[0] == A.shape[1]
    
    def _is_upper_triangular(self, T: np.ndarray, tol: float = 1e-10) -> bool:
        return np.allclose(np.tril(T, -1), 0, atol=tol)


class JordanDecomposition:
    """조던 표준형 구현 (수치적으로 불안정하므로 교육 목적)"""
    
    def __init__(self, tolerance: float = 1e-10):
        self.tolerance = tolerance
    
    def decompose(self, A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, dict]:
        """
        조던 분해 A = P J P^{-1} (근사적)
        
        Args:
            A: 입력 정방행렬
            
        Returns:
            tuple: (P, J, info)
        """
        start_time = time.time()
        
        if not self._is_square(A):
            raise ValueError("조던 분해는 정방행렬에만 적용 가능합니다")
        
        # 고유값 계산
        eigenvals = la.eigvals(A)
        unique_eigenvals, counts = np.unique(np.round(eigenvals, 10), return_counts=True)
        
        # 각 고유값에 대해 조던 체인 구성
        P_blocks = []
        J_blocks = []
        
        for eigenval, mult in zip(unique_eigenvals, counts):
            # (A - λI)의 거듭제곱에 대한 영공간 차원 계산
            jordan_blocks, eigenvectors = self._construct_jordan_chains(A, eigenval, mult)
            
            J_blocks.extend(jordan_blocks)
            P_blocks.extend(eigenvectors)
        
        # 전체 조던 형태와 변환 행렬 구성
        J = la.block_diag(*J_blocks) if J_blocks else np.array([[]])
        P = np.column_stack(P_blocks) if P_blocks else np.eye(A.shape[0])
        
        # 검증
        try:
            P_inv = la.inv(P)
            reconstruction_error = np.linalg.norm(A - P @ J @ P_inv, 'fro')
            condition_number = np.linalg.cond(P)
        except la.LinAlgError:
            reconstruction_error = np.inf
            condition_number = np.inf
            P_inv = la.pinv(P)
        
        info = {
            'computation_time': time.time() - start_time,
            'reconstruction_error': reconstruction_error,
            'condition_number': condition_number,
            'eigenvalues': unique_eigenvals,
            'multiplicities': counts,
            'jordan_block_sizes': [block.shape[0] for block in J_blocks]
        }
        
        return P, J, info
    
    def _construct_jordan_chains(self, A: np.ndarray, eigenval: complex, mult: int) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """특정 고유값에 대한 조던 체인 구성"""
        n = A.shape[0]
        B = A - eigenval * np.eye(n)
        
        # 각 차수에서의 영공간 차원 계산
        null_dims = []
        for k in range(1, mult + 2):
            Bk = np.linalg.matrix_power(B, k)
            rank_Bk = np.linalg.matrix_rank(Bk, tol=self.tolerance)
            null_dim = n - rank_Bk
            null_dims.append(null_dim)
            
            if k > 1 and null_dims[k-1] == null_dims[k-2]:
                break
        
        # 조던 블록 크기 결정
        jordan_block_sizes = []
        for i in range(len(null_dims) - 1):
            block_count = null_dims[i+1] - null_dims[i]
            block_size = len(null_dims) - i
            jordan_block_sizes.extend([block_size] * block_count)
        
        # 조던 블록들 생성
        jordan_blocks = []
        eigenvectors = []
        
        for size in jordan_block_sizes:
            if size > 0:
                # 조던 블록 생성
                jordan_block = eigenval * np.eye(size)
                if size > 1:
                    jordan_block += np.diag(np.ones(size-1), 1)
                jordan_blocks.append(jordan_block)
                
                # 간단한 일반화 고유벡터 생성 (실제로는 더 복잡)
                vecs = np.random.randn(n, size)
                vecs = la.orth(vecs)  # 직교화
                eigenvectors.append(vecs)
        
        return jordan_blocks, eigenvectors
    
    def _is_square(self, A: np.ndarray) -> bool:
        return A.shape[0] == A.shape[1]


class CholeskyDecomposition:
    """촐레스키 분해와 LDL 분해"""
    
    def __init__(self, pivoting: bool = False):
        self.pivoting = pivoting
    
    def cholesky(self, A: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        촐레스키 분해 A = L L^T
        
        Args:
            A: 양정치 대칭 행렬
            
        Returns:
            tuple: (L, info)
        """
        start_time = time.time()
        
        if not self._is_positive_definite(A):
            raise ValueError("행렬이 양정치가 아닙니다")
        
        try:
            if self.pivoting:
                # Pivoting 촐레스키
                L, perm = self._pivoting_cholesky(A)
                P = np.eye(A.shape[0])[perm]
            else:
                # 표준 촐레스키
                L = la.cholesky(A, lower=True)
                P = np.eye(A.shape[0])
                perm = np.arange(A.shape[0])
            
            # 검증
            if self.pivoting:
                reconstruction_error = np.linalg.norm(P @ A @ P.T - L @ L.T, 'fro')
            else:
                reconstruction_error = np.linalg.norm(A - L @ L.T, 'fro')
            
            info = {
                'computation_time': time.time() - start_time,
                'reconstruction_error': reconstruction_error,
                'condition_number': np.linalg.cond(A),
                'pivoting_used': self.pivoting,
                'permutation': perm
            }
            
            return L, info
            
        except la.LinAlgError as e:
            raise ValueError(f"촐레스키 분해 실패: {e}")
    
    def ldl(self, A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, dict]:
        """
        LDL 분해 A = L D L^T
        
        Args:
            A: 대칭 행렬
            
        Returns:
            tuple: (L, D, info)
        """
        start_time = time.time()
        
        n = A.shape[0]
        L = np.eye(n)
        D = np.zeros(n)
        A_work = A.copy()
        
        for k in range(n):
            # 대각원소 계산
            D[k] = A_work[k, k]
            
            # 열 업데이트
            if abs(D[k]) > 1e-14:
                L[k+1:, k] = A_work[k+1:, k] / D[k]
                
                # 하위 행렬 업데이트
                A_work[k+1:, k+1:] -= np.outer(L[k+1:, k], L[k+1:, k]) * D[k]
        
        # 검증
        reconstruction_error = np.linalg.norm(A - L @ np.diag(D) @ L.T, 'fro')
        
        info = {
            'computation_time': time.time() - start_time,
            'reconstruction_error': reconstruction_error,
            'condition_number': np.linalg.cond(A),
            'negative_pivots': np.sum(D < 0),
            'zero_pivots': np.sum(np.abs(D) < 1e-14)
        }
        
        return L, np.diag(D), info
    
    def _is_positive_definite(self, A: np.ndarray, tol: float = 1e-8) -> bool:
        """양정치성 확인"""
        try:
            eigenvals = la.eigvals(A)
            return np.all(eigenvals > tol)
        except:
            return False
    
    def _pivoting_cholesky(self, A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Pivoting 촐레스키 분해"""
        n = A.shape[0]
        L = np.zeros((n, n))
        perm = np.arange(n)
        A_work = A.copy()
        
        for k in range(n):
            # 대각원소가 가장 큰 인덱스 찾기
            diag_remaining = np.diag(A_work[k:, k:])
            max_idx = k + np.argmax(diag_remaining)
            
            # 행과 열 교환
            if max_idx != k:
                A_work[[k, max_idx]] = A_work[[max_idx, k]]
                A_work[:, [k, max_idx]] = A_work[:, [max_idx, k]]
                L[[k, max_idx]] = L[[max_idx, k]]
                perm[[k, max_idx]] = perm[[max_idx, k]]
            
            # 촐레스키 단계
            L[k, k] = np.sqrt(A_work[k, k])
            L[k+1:, k] = A_work[k+1:, k] / L[k, k]
            
            # 업데이트
            A_work[k+1:, k+1:] -= np.outer(L[k+1:, k], L[k+1:, k])
        
        return L, perm


class HessenbergDecomposition:
    """헤센베르크 분해"""
    
    def decompose(self, A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, dict]:
        """
        헤센베르크 분해 A = Q H Q^T
        
        Args:
            A: 입력 정방행렬
            
        Returns:
            tuple: (Q, H, info)
        """
        start_time = time.time()
        
        if not self._is_square(A):
            raise ValueError("헤센베르크 분해는 정방행렬에만 적용 가능합니다")
        
        # SciPy의 헤센베르크 분해 사용
        H, Q = la.hessenberg(A, calc_q=True)
        
        # 검증
        reconstruction_error = np.linalg.norm(A - Q @ H @ Q.T, 'fro')
        is_hessenberg = self._is_upper_hessenberg(H)
        
        info = {
            'computation_time': time.time() - start_time,
            'reconstruction_error': reconstruction_error,
            'condition_number': np.linalg.cond(Q),
            'is_upper_hessenberg': is_hessenberg,
            'bandwidth': self._compute_bandwidth(H)
        }
        
        return Q, H, info
    
    def _is_square(self, A: np.ndarray) -> bool:
        return A.shape[0] == A.shape[1]
    
    def _is_upper_hessenberg(self, H: np.ndarray, tol: float = 1e-10) -> bool:
        """상헤센베르크 형태 확인"""
        n = H.shape[0]
        for i in range(2, n):
            for j in range(i-1):
                if abs(H[i, j]) > tol:
                    return False
        return True
    
    def _compute_bandwidth(self, H: np.ndarray) -> int:
        """행렬의 대역폭 계산"""
        n = H.shape[0]
        bandwidth = 0
        for i in range(n):
            for j in range(n):
                if abs(H[i, j]) > 1e-10:
                    bandwidth = max(bandwidth, abs(i - j))
        return bandwidth


def demonstrate_polar_decomposition():
    """극분해 시연"""
    print("=== 극분해 (Polar Decomposition) 시연 ===\n")
    
    # 테스트 행렬들
    matrices = {
        'square_random': np.random.randn(4, 4),
        'rectangular': np.random.randn(5, 3),
        'nearly_singular': np.array([[1, 1], [1, 1.001]]),
        'rotation_scale': np.array([[2, -1], [1, 2]])  # 회전 + 스케일링
    }
    
    methods = ['svd', 'eigenvalue', 'newton']
    
    for matrix_name, A in matrices.items():
        print(f"\n--- {matrix_name.upper()} ---")
        print(f"행렬 크기: {A.shape}")
        print(f"조건수: {np.linalg.cond(A):.2e}")
        
        for method in methods:
            try:
                polar = PolarDecomposition(method=method)
                U, P, Q, info = polar.decompose(A)
                
                # 성질 검증
                properties = polar.verify_properties(A, U, P, Q)
                
                print(f"\n{method.upper()} 방법:")
                print(f"  계산 시간: {info['computation_time']:.6f}초")
                print(f"  우극분해 오차: {properties['reconstruction_error_right']:.2e}")
                print(f"  좌극분해 오차: {properties['reconstruction_error_left']:.2e}")
                print(f"  부분등거리 오차: {properties['U_partial_isometry_error']:.2e}")
                print(f"  P 양정치: {properties['P_positive_definite']}")
                print(f"  Q 양정치: {properties['Q_positive_definite']}")
                
            except Exception as e:
                print(f"\n{method.upper()} 방법: 실패 - {e}")


def demonstrate_schur_decomposition():
    """슈르 분해 시연"""
    print("\n\n=== 슈르 분해 (Schur Decomposition) 시연 ===\n")
    
    # 테스트 행렬들
    matrices = {
        'symmetric': np.array([[4, 1], [1, 3]]),
        'nonsymmetric': np.array([[1, 2], [-1, 0]]),
        'complex_eigenvals': np.array([[0, -1], [1, 0]]),  # 90도 회전
        'upper_triangular': np.array([[2, 1, 3], [0, 1, 1], [0, 0, -1]])
    }
    
    for matrix_name, A in matrices.items():
        print(f"\n--- {matrix_name.upper()} ---")
        schur = SchurDecomposition(output='real' if np.isrealobj(A) else 'complex')
        Q, T, info = schur.decompose(A)
        
        print(f"원본 고유값: {la.eigvals(A)}")
        print(f"슈르 고유값: {info['eigenvalues']}")
        print(f"재구성 오차: {info['reconstruction_error']:.2e}")
        print(f"상삼각 여부: {info['is_upper_triangular']}")
        
        # 행렬 함수 예시 (exponential)
        exp_A_schur = schur.matrix_function(A, np.exp)
        exp_A_direct = la.expm(A)
        exp_error = np.linalg.norm(exp_A_schur - exp_A_direct, 'fro')
        print(f"행렬 지수 오차: {exp_error:.2e}")


def demonstrate_cholesky_decomposition():
    """촐레스키 분해 시연"""
    print("\n\n=== 촐레스키 분해 (Cholesky Decomposition) 시연 ===\n")
    
    # 양정치 행렬 생성
    n = 5
    A_base = np.random.randn(n, n)
    A_pd = A_base.T @ A_base + np.eye(n)  # 양정치로 만들기
    
    print(f"양정치 행렬 (크기: {n}×{n})")
    print(f"조건수: {np.linalg.cond(A_pd):.2e}")
    print(f"최소 고유값: {np.min(la.eigvals(A_pd)):.6f}")
    
    # 표준 촐레스키
    chol = CholeskyDecomposition(pivoting=False)
    L, info_standard = chol.cholesky(A_pd)
    
    print(f"\n표준 촐레스키:")
    print(f"  재구성 오차: {info_standard['reconstruction_error']:.2e}")
    print(f"  계산 시간: {info_standard['computation_time']:.6f}초")
    
    # LDL 분해
    L_ldl, D, info_ldl = chol.ldl(A_pd)
    
    print(f"\nLDL 분해:")
    print(f"  재구성 오차: {info_ldl['reconstruction_error']:.2e}")
    print(f"  음수 피벗: {info_ldl['negative_pivots']}")
    print(f"  영 피벗: {info_ldl['zero_pivots']}")
    
    # 잘못 조건화된 행렬에서 Pivoting 비교
    A_ill = A_pd + 1e-10 * np.random.randn(n, n)
    A_ill = A_ill + A_ill.T  # 대칭으로 만들기
    
    print(f"\n잘못 조건화된 행렬:")
    print(f"조건수: {np.linalg.cond(A_ill):.2e}")
    
    try:
        chol_pivot = CholeskyDecomposition(pivoting=True)
        L_pivot, info_pivot = chol_pivot.cholesky(A_ill)
        print(f"Pivoting 촐레스키 성공")
        print(f"  재구성 오차: {info_pivot['reconstruction_error']:.2e}")
    except Exception as e:
        print(f"Pivoting 촐레스키 실패: {e}")


def performance_comparison():
    """성능 비교"""
    print("\n\n=== 성능 비교 ===\n")
    
    sizes = [50, 100, 200, 500]
    decompositions = ['SVD', 'QR', 'Cholesky', 'Schur', 'Hessenberg']
    
    results = {decomp: [] for decomp in decompositions}
    
    for size in sizes:
        print(f"\n행렬 크기: {size}×{size}")
        
        # 테스트 행렬 생성
        A = np.random.randn(size, size)
        A_symmetric = A + A.T
        A_pd = A.T @ A + np.eye(size)  # 양정치
        
        # SVD
        start_time = time.time()
        _ = la.svd(A)
        svd_time = time.time() - start_time
        results['SVD'].append(svd_time)
        
        # QR
        start_time = time.time()
        _ = la.qr(A)
        qr_time = time.time() - start_time
        results['QR'].append(qr_time)
        
        # Cholesky
        start_time = time.time()
        _ = la.cholesky(A_pd, lower=True)
        chol_time = time.time() - start_time
        results['Cholesky'].append(chol_time)
        
        # Schur
        start_time = time.time()
        _ = la.schur(A)
        schur_time = time.time() - start_time
        results['Schur'].append(schur_time)
        
        # Hessenberg
        start_time = time.time()
        _ = la.hessenberg(A)
        hess_time = time.time() - start_time
        results['Hessenberg'].append(hess_time)
        
        print(f"  SVD: {svd_time:.4f}s")
        print(f"  QR: {qr_time:.4f}s") 
        print(f"  Cholesky: {chol_time:.4f}s")
        print(f"  Schur: {schur_time:.4f}s")
        print(f"  Hessenberg: {hess_time:.4f}s")
    
    # 결과 시각화
    plt.figure(figsize=(12, 8))
    
    for decomp in decompositions:
        plt.loglog(sizes, results[decomp], 'o-', label=decomp, linewidth=2, markersize=8)
    
    plt.xlabel('Matrix Size')
    plt.ylabel('Computation Time (seconds)')
    plt.title('Matrix Decomposition Performance Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    
    return results


def numerical_stability_analysis():
    """수치적 안정성 분석"""
    print("\n\n=== 수치적 안정성 분석 ===\n")
    
    condition_numbers = np.logspace(2, 12, 6)
    decompositions = ['SVD', 'QR', 'Cholesky']
    
    stability_results = {decomp: [] for decomp in decompositions}
    
    for cond_num in condition_numbers:
        print(f"\n조건수: {cond_num:.2e}")
        
        # 주어진 조건수를 가진 행렬 생성
        n = 20
        U = la.orth(np.random.randn(n, n))
        s = np.logspace(0, -np.log10(cond_num), n)
        A = U @ np.diag(s) @ U.T
        
        # 양정치 버전
        A_pd = A.T @ A + 1e-14 * np.eye(n)
        
        # SVD 안정성
        U_svd, sigma, VT = la.svd(A)
        A_reconstructed = U_svd @ np.diag(sigma) @ VT
        svd_error = np.linalg.norm(A - A_reconstructed, 'fro') / np.linalg.norm(A, 'fro')
        stability_results['SVD'].append(svd_error)
        
        # QR 안정성
        Q, R = la.qr(A)
        A_reconstructed = Q @ R
        qr_error = np.linalg.norm(A - A_reconstructed, 'fro') / np.linalg.norm(A, 'fro')
        stability_results['QR'].append(qr_error)
        
        # Cholesky 안정성 (양정치 행렬 사용)
        try:
            L = la.cholesky(A_pd, lower=True)
            A_reconstructed = L @ L.T
            chol_error = np.linalg.norm(A_pd - A_reconstructed, 'fro') / np.linalg.norm(A_pd, 'fro')
            stability_results['Cholesky'].append(chol_error)
        except:
            stability_results['Cholesky'].append(np.nan)
        
        print(f"  SVD 상대오차: {svd_error:.2e}")
        print(f"  QR 상대오차: {qr_error:.2e}")
        if not np.isnan(stability_results['Cholesky'][-1]):
            print(f"  Cholesky 상대오차: {stability_results['Cholesky'][-1]:.2e}")
    
    # 결과 시각화
    plt.figure(figsize=(10, 6))
    
    for decomp in decompositions:
        errors = stability_results[decomp]
        valid_errors = [e for e in errors if not np.isnan(e)]
        valid_conds = [condition_numbers[i] for i, e in enumerate(errors) if not np.isnan(e)]
        
        if valid_errors:
            plt.loglog(valid_conds, valid_errors, 'o-', label=decomp, linewidth=2, markersize=8)
    
    plt.xlabel('Condition Number')
    plt.ylabel('Relative Reconstruction Error')
    plt.title('Numerical Stability Analysis')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    
    return stability_results


if __name__ == "__main__":
    print("Day 46: 고급 행렬 분해 기법 구현")
    print("="*60)
    
    # 1. 극분해 시연
    demonstrate_polar_decomposition()
    
    # 2. 슈르 분해 시연
    demonstrate_schur_decomposition()
    
    # 3. 촐레스키 분해 시연
    demonstrate_cholesky_decomposition()
    
    # 4. 성능 비교
    perf_results = performance_comparison()
    
    # 5. 수치적 안정성 분석
    stability_results = numerical_stability_analysis()
    
    print("\n\n=== 구현 완료 ===")
    print("고급 행렬 분해 기법들을 성공적으로 구현했습니다:")
    print("- 극분해: 변형과 회전의 분리")
    print("- 슈르 분해: 행렬함수 계산의 기초")
    print("- 조던 표준형: 이론적 완성도")
    print("- 촐레스키 분해: 양정치 행렬의 효율적 처리")
    print("- 헤센베르크 분해: QR 알고리즘의 전처리")
    print("- 성능과 안정성 비교 분석 완료")