"""
Day 47: 텐서와 다중선형대수 (Tensors and Multilinear Algebra)
Advanced Linear Algebra Implementation

이 모듈은 텐서의 기본 연산, 텐서 분해, 다중선형 형식 등을 구현합니다.
CP 분해, 터커 분해, 텐서 수축, 텐서곱 등의 핵심 알고리즘과
딥러닝, 양자역학, 신호처리에서의 응용을 다룹니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional, Union, Dict
import itertools
from scipy.optimize import minimize
from scipy.linalg import svd, qr
import time
import warnings

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

class Tensor:
    """고차원 텐서를 위한 기본 클래스"""
    
    def __init__(self, data: np.ndarray):
        """
        Args:
            data: numpy 배열로 표현된 텐서 데이터
        """
        self.data = np.array(data)
        self.shape = self.data.shape
        self.ndim = self.data.ndim
        self.size = self.data.size
    
    def __str__(self):
        return f"Tensor(shape={self.shape}, dtype={self.data.dtype})"
    
    def __repr__(self):
        return self.__str__()
    
    def __add__(self, other):
        """텐서 덧셈"""
        if isinstance(other, Tensor):
            if self.shape != other.shape:
                raise ValueError(f"Shape mismatch: {self.shape} vs {other.shape}")
            return Tensor(self.data + other.data)
        else:
            return Tensor(self.data + other)
    
    def __mul__(self, scalar):
        """스칼라 곱"""
        return Tensor(self.data * scalar)
    
    def __rmul__(self, scalar):
        return self.__mul__(scalar)
    
    def contract(self, other: 'Tensor', axes: Tuple[Tuple[int, ...], Tuple[int, ...]]) -> 'Tensor':
        """
        텐서 수축 (Einstein summation)
        
        Args:
            other: 수축할 다른 텐서
            axes: 수축할 축들의 쌍 ((self_axes), (other_axes))
            
        Returns:
            수축 결과 텐서
        """
        self_axes, other_axes = axes
        
        if len(self_axes) != len(other_axes):
            raise ValueError("Number of contraction axes must match")
        
        # NumPy의 tensordot 사용
        result_data = np.tensordot(self.data, other.data, axes=axes)
        return Tensor(result_data)
    
    def outer_product(self, other: 'Tensor') -> 'Tensor':
        """외적 (Outer product)"""
        result_shape = self.shape + other.shape
        result_data = np.outer(self.data.flatten(), other.data.flatten()).reshape(result_shape)
        return Tensor(result_data)
    
    def mode_product(self, matrix: np.ndarray, mode: int) -> 'Tensor':
        """
        n-모드 곱 (n-mode product)
        
        Args:
            matrix: 곱할 행렬
            mode: 곱할 모드 (0-indexed)
            
        Returns:
            모드 곱 결과
        """
        # 지정된 모드를 첫 번째 축으로 이동
        axes = list(range(self.ndim))
        axes[0], axes[mode] = axes[mode], axes[0]
        
        # 텐서를 재배열하고 행렬곱 수행
        tensor_reordered = np.transpose(self.data, axes)
        original_shape = tensor_reordered.shape
        
        # 2D로 reshape하여 행렬곱 수행
        tensor_2d = tensor_reordered.reshape(original_shape[0], -1)
        result_2d = matrix @ tensor_2d
        
        # 원래 형태로 복원
        new_shape = (matrix.shape[0],) + original_shape[1:]
        result_reordered = result_2d.reshape(new_shape)
        
        # 축을 원래 순서로 복원
        inverse_axes = [0] * self.ndim
        for i, axis in enumerate(axes):
            inverse_axes[axis] = i
        
        result_data = np.transpose(result_reordered, inverse_axes)
        return Tensor(result_data)
    
    def unfold(self, mode: int) -> np.ndarray:
        """
        텐서 전개 (Tensor unfolding/matricization)
        
        Args:
            mode: 전개할 모드
            
        Returns:
            전개된 행렬
        """
        # 지정된 모드를 첫 번째 축으로 이동
        axes = [mode] + [i for i in range(self.ndim) if i != mode]
        tensor_reordered = np.transpose(self.data, axes)
        
        # 2D로 reshape
        mode_size = self.shape[mode]
        other_size = self.size // mode_size
        
        return tensor_reordered.reshape(mode_size, other_size)
    
    def fold(self, matrix: np.ndarray, mode: int, shape: Tuple[int, ...]) -> 'Tensor':
        """
        행렬을 텐서로 접기 (Matrix folding)
        
        Args:
            matrix: 접을 행렬
            mode: 접을 모드
            shape: 목표 텐서 형태
            
        Returns:
            접힌 텐서
        """
        # 행렬을 목표 형태로 reshape
        axes = [mode] + [i for i in range(len(shape)) if i != mode]
        tensor_shape = [shape[i] for i in axes]
        tensor_reordered = matrix.reshape(tensor_shape)
        
        # 축을 원래 순서로 복원
        inverse_axes = [0] * len(shape)
        for i, axis in enumerate(axes):
            inverse_axes[axis] = i
        
        result_data = np.transpose(tensor_reordered, inverse_axes)
        return Tensor(result_data)


class TensorDecomposition:
    """텐서 분해 알고리즘들"""
    
    def __init__(self, max_iter: int = 100, tol: float = 1e-6):
        self.max_iter = max_iter
        self.tol = tol
    
    def cp_decomposition(self, tensor: Tensor, rank: int) -> Dict:
        """
        CP 분해 (CANDECOMP/PARAFAC)
        
        Args:
            tensor: 분해할 텐서
            rank: CP 계수
            
        Returns:
            dict: 분해 결과 {'factors': [A, B, C], 'weights': λ, 'info': {...}}
        """
        if tensor.ndim != 3:
            raise ValueError("CP decomposition currently supports 3D tensors only")
        
        I, J, K = tensor.shape
        
        # 랜덤 초기화
        A = np.random.randn(I, rank)
        B = np.random.randn(J, rank)
        C = np.random.randn(K, rank)
        
        # 정규화
        A = A / np.linalg.norm(A, axis=0)
        B = B / np.linalg.norm(B, axis=0)
        C = C / np.linalg.norm(C, axis=0)
        
        errors = []
        start_time = time.time()
        
        for iteration in range(self.max_iter):
            # 이전 인수들 저장
            A_old, B_old, C_old = A.copy(), B.copy(), C.copy()
            
            # A 업데이트
            # X_(1) = A (C ⊙ B)^T에서 A 구하기
            CB = self._khatri_rao(C, B)
            X1 = tensor.unfold(0)
            A = X1 @ CB @ np.linalg.pinv(CB.T @ CB)
            
            # B 업데이트
            AC = self._khatri_rao(A, C)
            X2 = tensor.unfold(1)
            B = X2 @ AC @ np.linalg.pinv(AC.T @ AC)
            
            # C 업데이트
            AB = self._khatri_rao(A, B)
            X3 = tensor.unfold(2)
            C = X3 @ AB @ np.linalg.pinv(AB.T @ AB)
            
            # 재구성 및 오차 계산
            reconstructed = self._cp_reconstruct(A, B, C)
            error = np.linalg.norm(tensor.data - reconstructed) / np.linalg.norm(tensor.data)
            errors.append(error)
            
            # 수렴 확인
            change_A = np.linalg.norm(A - A_old, 'fro')
            change_B = np.linalg.norm(B - B_old, 'fro')
            change_C = np.linalg.norm(C - C_old, 'fro')
            total_change = change_A + change_B + change_C
            
            if total_change < self.tol:
                break
        
        # 정규화 및 가중치 추출
        weights = np.ones(rank)
        for r in range(rank):
            norm_A = np.linalg.norm(A[:, r])
            norm_B = np.linalg.norm(B[:, r])
            norm_C = np.linalg.norm(C[:, r])
            
            weights[r] = norm_A * norm_B * norm_C
            A[:, r] /= norm_A
            B[:, r] /= norm_B
            C[:, r] /= norm_C
        
        computation_time = time.time() - start_time
        
        info = {
            'iterations': iteration + 1,
            'final_error': errors[-1],
            'error_history': errors,
            'computation_time': computation_time,
            'converged': iteration < self.max_iter - 1
        }
        
        return {
            'factors': [A, B, C],
            'weights': weights,
            'info': info
        }
    
    def tucker_decomposition(self, tensor: Tensor, ranks: Tuple[int, ...]) -> Dict:
        """
        터커 분해 (Tucker Decomposition)
        
        Args:
            tensor: 분해할 텐서
            ranks: 각 모드의 계수
            
        Returns:
            dict: 분해 결과 {'core': G, 'factors': [U1, U2, ...], 'info': {...}}
        """
        if len(ranks) != tensor.ndim:
            raise ValueError(f"Number of ranks must equal tensor order: {tensor.ndim}")
        
        start_time = time.time()
        factors = []
        
        # 각 모드에 대해 SVD 수행 (HOOI 알고리즘의 초기화)
        for mode in range(tensor.ndim):
            unfolded = tensor.unfold(mode)
            U, _, _ = svd(unfolded, full_matrices=False)
            factors.append(U[:, :ranks[mode]])
        
        errors = []
        
        # HOOI (Higher-Order Orthogonal Iteration)
        for iteration in range(self.max_iter):
            factors_old = [U.copy() for U in factors]
            
            for mode in range(tensor.ndim):
                # 다른 모든 모드로 투영
                tensor_proj = tensor
                for other_mode in range(tensor.ndim):
                    if other_mode != mode:
                        tensor_proj = tensor_proj.mode_product(factors[other_mode].T, other_mode)
                
                # 현재 모드에서 SVD
                unfolded = tensor_proj.unfold(mode)
                U, _, _ = svd(unfolded, full_matrices=False)
                factors[mode] = U[:, :ranks[mode]]
            
            # 수렴 확인
            total_change = sum(np.linalg.norm(U - U_old, 'fro') 
                             for U, U_old in zip(factors, factors_old))
            
            if total_change < self.tol:
                break
        
        # 코어 텐서 계산
        core_tensor = tensor
        for mode, factor in enumerate(factors):
            core_tensor = core_tensor.mode_product(factor.T, mode)
        
        # 재구성 오차 계산
        reconstructed = core_tensor
        for mode, factor in enumerate(factors):
            reconstructed = reconstructed.mode_product(factor, mode)
        
        final_error = np.linalg.norm(tensor.data - reconstructed.data) / np.linalg.norm(tensor.data)
        computation_time = time.time() - start_time
        
        info = {
            'iterations': iteration + 1,
            'final_error': final_error,
            'computation_time': computation_time,
            'converged': iteration < self.max_iter - 1
        }
        
        return {
            'core': core_tensor,
            'factors': factors,
            'info': info
        }
    
    def tensor_train_decomposition(self, tensor: Tensor, max_rank: int = None) -> Dict:
        """
        텐서 트레인 분해 (Tensor Train Decomposition)
        
        Args:
            tensor: 분해할 텐서
            max_rank: 최대 TT 계수
            
        Returns:
            dict: 분해 결과 {'cores': [G1, G2, ...], 'info': {...}}
        """
        if max_rank is None:
            max_rank = min(tensor.shape)
        
        start_time = time.time()
        cores = []
        current_tensor = tensor.data
        ranks = [1]  # 경계 계수들
        
        # 좌에서 우로 SVD 적용
        for k in range(tensor.ndim - 1):
            # 현재 텐서를 행렬로 전개
            current_shape = current_tensor.shape
            left_size = ranks[k] * current_shape[0]
            right_size = np.prod(current_shape[1:])
            
            matrix = current_tensor.reshape(left_size, right_size)
            
            # SVD 수행
            U, s, Vt = svd(matrix, full_matrices=False)
            
            # 계수 결정 (특이값 절단)
            rank = min(len(s), max_rank)
            effective_rank = np.sum(s > s[0] * 1e-12)
            rank = min(rank, effective_rank)
            
            # TT 코어 구성
            U_truncated = U[:, :rank]
            s_truncated = s[:rank]
            Vt_truncated = Vt[:rank, :]
            
            # 현재 코어 저장
            core_shape = (ranks[k], current_shape[0], rank)
            cores.append(U_truncated.reshape(core_shape))
            
            # 다음 반복을 위한 텐서 업데이트
            current_tensor = (np.diag(s_truncated) @ Vt_truncated).reshape((rank,) + current_shape[1:])
            ranks.append(rank)
        
        # 마지막 코어 추가
        final_shape = (ranks[-1], current_tensor.shape[-1], 1)
        cores.append(current_tensor.reshape(final_shape))
        
        # 재구성 및 오차 계산
        reconstructed = self._tt_reconstruct(cores)
        error = np.linalg.norm(tensor.data - reconstructed) / np.linalg.norm(tensor.data)
        
        computation_time = time.time() - start_time
        
        info = {
            'tt_ranks': ranks,
            'compression_ratio': tensor.size / sum(core.size for core in cores),
            'reconstruction_error': error,
            'computation_time': computation_time
        }
        
        return {
            'cores': cores,
            'info': info
        }
    
    def _khatri_rao(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """카트리-라오 곱 (Khatri-Rao product)"""
        if A.shape[1] != B.shape[1]:
            raise ValueError("Matrices must have same number of columns")
        
        return np.concatenate([np.kron(A[:, r:r+1], B[:, r:r+1]) 
                              for r in range(A.shape[1])], axis=1)
    
    def _cp_reconstruct(self, A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
        """CP 분해 결과로부터 텐서 재구성"""
        I, R = A.shape
        J, _ = B.shape
        K, _ = C.shape
        
        tensor = np.zeros((I, J, K))
        for r in range(R):
            tensor += np.outer(A[:, r], np.outer(B[:, r], C[:, r])).reshape(I, J, K)
        
        return tensor
    
    def _tt_reconstruct(self, cores: List[np.ndarray]) -> np.ndarray:
        """텐서 트레인으로부터 원본 텐서 재구성"""
        result = cores[0]
        
        for core in cores[1:]:
            # 텐서 수축
            result = np.tensordot(result, core, axes=([result.ndim-1], [0]))
        
        # 경계 차원 제거
        result = result.squeeze()
        return result


class MultilinearForms:
    """다중선형 형식 구현"""
    
    def __init__(self):
        pass
    
    def bilinear_form(self, A: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
        """
        이중선형 형식 B(x, y) = x^T A y
        
        Args:
            A: 이중선형 형식의 행렬 표현
            x, y: 벡터들
            
        Returns:
            이중선형 형식의 값
        """
        return x.T @ A @ y
    
    def quadratic_form(self, A: np.ndarray, x: np.ndarray) -> float:
        """
        이차형식 Q(x) = x^T A x
        
        Args:
            A: 이차형식의 행렬
            x: 벡터
            
        Returns:
            이차형식의 값
        """
        return x.T @ A @ x
    
    def multilinear_form(self, tensor: Tensor, vectors: List[np.ndarray]) -> float:
        """
        일반적인 다중선형 형식
        
        Args:
            tensor: 다중선형 형식의 텐서 표현
            vectors: 입력 벡터들의 리스트
            
        Returns:
            다중선형 형식의 값
        """
        if len(vectors) != tensor.ndim:
            raise ValueError(f"Need {tensor.ndim} vectors for {tensor.ndim}-linear form")
        
        result = tensor.data
        for i, v in enumerate(vectors):
            result = np.tensordot(result, v, axes=([0], [0]))
        
        return result
    
    def symmetric_tensor(self, tensor: Tensor) -> Tensor:
        """텐서의 대칭화"""
        if not all(s == tensor.shape[0] for s in tensor.shape):
            raise ValueError("All dimensions must be equal for symmetrization")
        
        n = tensor.ndim
        symmetric_data = np.zeros_like(tensor.data)
        
        # 모든 순열에 대해 평균
        for perm in itertools.permutations(range(n)):
            symmetric_data += np.transpose(tensor.data, perm)
        
        symmetric_data /= np.math.factorial(n)
        return Tensor(symmetric_data)
    
    def antisymmetric_tensor(self, tensor: Tensor) -> Tensor:
        """텐서의 반대칭화"""
        if not all(s == tensor.shape[0] for s in tensor.shape):
            raise ValueError("All dimensions must be equal for antisymmetrization")
        
        n = tensor.ndim
        antisymmetric_data = np.zeros_like(tensor.data)
        
        # 모든 순열에 대해 부호를 고려한 평균
        for perm in itertools.permutations(range(n)):
            sign = self._permutation_sign(perm)
            antisymmetric_data += sign * np.transpose(tensor.data, perm)
        
        antisymmetric_data /= np.math.factorial(n)
        return Tensor(antisymmetric_data)
    
    def _permutation_sign(self, perm: Tuple[int, ...]) -> int:
        """순열의 부호 계산"""
        n = len(perm)
        sign = 1
        for i in range(n):
            for j in range(i + 1, n):
                if perm[i] > perm[j]:
                    sign *= -1
        return sign


class TensorApplications:
    """텐서의 응용들"""
    
    def __init__(self):
        self.decomposer = TensorDecomposition()
    
    def image_compression_3d(self, image: np.ndarray, ranks: Tuple[int, int, int]) -> Dict:
        """
        3D 이미지/비디오의 텐서 압축
        
        Args:
            image: 3D 이미지 데이터 (height, width, channels)
            ranks: 터커 분해 계수
            
        Returns:
            압축 결과와 통계
        """
        tensor = Tensor(image)
        original_size = tensor.size
        
        # 터커 분해
        tucker_result = self.decomposer.tucker_decomposition(tensor, ranks)
        
        # 압축된 데이터 크기 계산
        core_size = tucker_result['core'].size
        factors_size = sum(factor.size for factor in tucker_result['factors'])
        compressed_size = core_size + factors_size
        
        # 재구성
        reconstructed = tucker_result['core']
        for mode, factor in enumerate(tucker_result['factors']):
            reconstructed = reconstructed.mode_product(factor, mode)
        
        # 품질 측정
        mse = np.mean((image - reconstructed.data)**2)
        psnr = 20 * np.log10(np.max(image) / np.sqrt(mse)) if mse > 0 else np.inf
        
        return {
            'original_size': original_size,
            'compressed_size': compressed_size,
            'compression_ratio': original_size / compressed_size,
            'reconstruction_error': tucker_result['info']['final_error'],
            'mse': mse,
            'psnr': psnr,
            'reconstructed': reconstructed.data,
            'tucker_result': tucker_result
        }
    
    def collaborative_filtering(self, ratings: np.ndarray, rank: int) -> Dict:
        """
        협업 필터링을 위한 행렬 분해
        
        Args:
            ratings: 사용자-아이템 평점 행렬
            rank: 잠재 인수 개수
            
        Returns:
            분해 결과와 예측
        """
        # 결측값 처리 (0으로 가정)
        mask = ratings > 0
        
        # SVD 기반 행렬 분해
        U, s, Vt = svd(ratings, full_matrices=False)
        U_r = U[:, :rank]
        s_r = s[:rank]
        Vt_r = Vt[:rank, :]
        
        # 저계수 근사
        reconstructed = U_r @ np.diag(s_r) @ Vt_r
        
        # 성능 평가 (관측된 값들에 대해)
        observed_original = ratings[mask]
        observed_reconstructed = reconstructed[mask]
        rmse = np.sqrt(np.mean((observed_original - observed_reconstructed)**2))
        
        return {
            'user_factors': U_r,
            'item_factors': Vt_r.T,
            'singular_values': s_r,
            'reconstructed_ratings': reconstructed,
            'rmse': rmse,
            'compression_ratio': ratings.size / (U_r.size + Vt_r.size + s_r.size)
        }
    
    def quantum_state_tomography(self, measurements: np.ndarray, n_qubits: int) -> Dict:
        """
        양자 상태 단층촬영 시뮬레이션
        
        Args:
            measurements: 측정 결과들
            n_qubits: 큐비트 개수
            
        Returns:
            재구성된 밀도 행렬
        """
        dim = 2**n_qubits
        
        # 간단한 최대 우도 추정 (실제로는 더 복잡)
        # 여기서는 CP 분해를 이용한 저계수 근사로 시뮬레이션
        
        # 랜덤 밀도 행렬 생성 (예시)
        psi = np.random.randn(dim) + 1j * np.random.randn(dim)
        psi = psi / np.linalg.norm(psi)
        rho_true = np.outer(psi, psi.conj())
        
        # 측정 시뮬레이션
        pauli_matrices = self._generate_pauli_basis(n_qubits)
        
        # 측정 데이터로부터 밀도 행렬 재구성
        rho_reconstructed = np.zeros((dim, dim), dtype=complex)
        for i, pauli in enumerate(pauli_matrices):
            expectation = np.real(np.trace(rho_true @ pauli))
            rho_reconstructed += expectation * pauli / len(pauli_matrices)
        
        # 정규화
        rho_reconstructed = rho_reconstructed / np.trace(rho_reconstructed)
        
        # 충실도 계산
        fidelity = np.real(np.trace(rho_true @ rho_reconstructed))
        
        return {
            'true_density_matrix': rho_true,
            'reconstructed_density_matrix': rho_reconstructed,
            'fidelity': fidelity,
            'purity_true': np.real(np.trace(rho_true @ rho_true)),
            'purity_reconstructed': np.real(np.trace(rho_reconstructed @ rho_reconstructed))
        }
    
    def _generate_pauli_basis(self, n_qubits: int) -> List[np.ndarray]:
        """파울리 기저 생성"""
        pauli_0 = np.array([[1, 0], [0, 1]], dtype=complex)
        pauli_1 = np.array([[0, 1], [1, 0]], dtype=complex)
        pauli_2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
        pauli_3 = np.array([[1, 0], [0, -1]], dtype=complex)
        
        single_qubit_paulis = [pauli_0, pauli_1, pauli_2, pauli_3]
        
        # 텐서곱으로 다큐비트 파울리 연산자 생성
        basis = []
        for indices in itertools.product(range(4), repeat=n_qubits):
            operator = single_qubit_paulis[indices[0]]
            for i in range(1, n_qubits):
                operator = np.kron(operator, single_qubit_paulis[indices[i]])
            basis.append(operator)
        
        return basis


def demonstrate_basic_tensor_operations():
    """기본 텐서 연산 시연"""
    print("=== 기본 텐서 연산 시연 ===\n")
    
    # 3D 텐서 생성
    data = np.random.randn(3, 4, 5)
    tensor = Tensor(data)
    
    print(f"텐서: {tensor}")
    print(f"형태: {tensor.shape}")
    print(f"차원: {tensor.ndim}")
    print(f"크기: {tensor.size}")
    
    # 텐서 전개
    print(f"\n모드 0 전개 형태: {tensor.unfold(0).shape}")
    print(f"모드 1 전개 형태: {tensor.unfold(1).shape}")
    print(f"모드 2 전개 형태: {tensor.unfold(2).shape}")
    
    # 모드 곱
    matrix = np.random.randn(2, 3)
    result = tensor.mode_product(matrix, 0)
    print(f"\n모드 0에서 2×3 행렬과의 곱 결과: {result.shape}")
    
    # 텐서 수축
    tensor2 = Tensor(np.random.randn(4, 3, 6))
    contracted = tensor.contract(tensor2, axes=([1], [0]))
    print(f"텐서 수축 결과: {contracted.shape}")


def demonstrate_tensor_decomposition():
    """텐서 분해 시연"""
    print("\n\n=== 텐서 분해 시연 ===\n")
    
    decomposer = TensorDecomposition(max_iter=50)
    
    # 3D 테스트 텐서 생성
    I, J, K = 10, 8, 6
    true_rank = 3
    
    # 실제 저계수 텐서 생성
    A_true = np.random.randn(I, true_rank)
    B_true = np.random.randn(J, true_rank)
    C_true = np.random.randn(K, true_rank)
    
    tensor_data = np.zeros((I, J, K))
    for r in range(true_rank):
        tensor_data += np.outer(A_true[:, r], 
                               np.outer(B_true[:, r], C_true[:, r])).reshape(I, J, K)
    
    # 노이즈 추가
    noise_level = 0.1
    tensor_data += noise_level * np.random.randn(I, J, K)
    test_tensor = Tensor(tensor_data)
    
    print(f"테스트 텐서: {test_tensor.shape}")
    print(f"실제 계수: {true_rank}")
    
    # CP 분해
    cp_rank = 5
    cp_result = decomposer.cp_decomposition(test_tensor, cp_rank)
    
    print(f"\nCP 분해 (계수 {cp_rank}):")
    print(f"  반복 횟수: {cp_result['info']['iterations']}")
    print(f"  최종 오차: {cp_result['info']['final_error']:.6f}")
    print(f"  계산 시간: {cp_result['info']['computation_time']:.4f}초")
    print(f"  수렴 여부: {cp_result['info']['converged']}")
    
    # 터커 분해
    tucker_ranks = (4, 4, 3)
    tucker_result = decomposer.tucker_decomposition(test_tensor, tucker_ranks)
    
    print(f"\n터커 분해 (계수 {tucker_ranks}):")
    print(f"  반복 횟수: {tucker_result['info']['iterations']}")
    print(f"  최종 오차: {tucker_result['info']['final_error']:.6f}")
    print(f"  계산 시간: {tucker_result['info']['computation_time']:.4f}초")
    print(f"  코어 텐서 크기: {tucker_result['core'].shape}")
    
    # 텐서 트레인 분해
    tt_result = decomposer.tensor_train_decomposition(test_tensor, max_rank=4)
    
    print(f"\n텐서 트레인 분해:")
    print(f"  TT 계수들: {tt_result['info']['tt_ranks']}")
    print(f"  압축 비율: {tt_result['info']['compression_ratio']:.2f}")
    print(f"  재구성 오차: {tt_result['info']['reconstruction_error']:.6f}")
    print(f"  계산 시간: {tt_result['info']['computation_time']:.4f}초")
    
    return cp_result, tucker_result, tt_result


def demonstrate_multilinear_forms():
    """다중선형 형식 시연"""
    print("\n\n=== 다중선형 형식 시연 ===\n")
    
    forms = MultilinearForms()
    
    # 이중선형 형식
    n = 4
    A = np.random.randn(n, n)
    x = np.random.randn(n)
    y = np.random.randn(n)
    
    bilinear_value = forms.bilinear_form(A, x, y)
    quadratic_value = forms.quadratic_form(A, x)
    
    print(f"이중선형 형식 B(x, y) = {bilinear_value:.6f}")
    print(f"이차형식 Q(x) = {quadratic_value:.6f}")
    
    # 대칭 행렬의 이차형식
    A_sym = (A + A.T) / 2
    quadratic_sym = forms.quadratic_form(A_sym, x)
    print(f"대칭 이차형식 Q_sym(x) = {quadratic_sym:.6f}")
    
    # 3중선형 형식
    tensor_3d = Tensor(np.random.randn(3, 3, 3))
    vectors = [np.random.randn(3) for _ in range(3)]
    
    trilinear_value = forms.multilinear_form(tensor_3d, vectors)
    print(f"\n3중선형 형식 값: {trilinear_value:.6f}")
    
    # 텐서 대칭화
    symmetric_tensor = forms.symmetric_tensor(tensor_3d)
    antisymmetric_tensor = forms.antisymmetric_tensor(tensor_3d)
    
    print(f"\n원본 텐서 크기: {np.linalg.norm(tensor_3d.data):.6f}")
    print(f"대칭 텐서 크기: {np.linalg.norm(symmetric_tensor.data):.6f}")
    print(f"반대칭 텐서 크기: {np.linalg.norm(antisymmetric_tensor.data):.6f}")


def demonstrate_applications():
    """텐서 응용 시연"""
    print("\n\n=== 텐서 응용 시연 ===\n")
    
    apps = TensorApplications()
    
    # 1. 이미지 압축
    print("1. 이미지 압축 시뮬레이션")
    # RGB 이미지 시뮬레이션
    height, width, channels = 64, 64, 3
    image = np.random.rand(height, width, channels)
    
    compression_ranks = (20, 20, 3)
    compression_result = apps.image_compression_3d(image, compression_ranks)
    
    print(f"   원본 크기: {compression_result['original_size']}")
    print(f"   압축 크기: {compression_result['compressed_size']}")
    print(f"   압축 비율: {compression_result['compression_ratio']:.2f}")
    print(f"   PSNR: {compression_result['psnr']:.2f} dB")
    
    # 2. 협업 필터링
    print("\n2. 협업 필터링 시뮬레이션")
    n_users, n_items = 100, 50
    ratings = np.random.randint(1, 6, size=(n_users, n_items)).astype(float)
    # 일부 평점을 결측값으로 설정
    mask = np.random.rand(n_users, n_items) < 0.7
    ratings[~mask] = 0
    
    cf_result = apps.collaborative_filtering(ratings, rank=10)
    print(f"   사용자 인수 크기: {cf_result['user_factors'].shape}")
    print(f"   아이템 인수 크기: {cf_result['item_factors'].shape}")
    print(f"   RMSE: {cf_result['rmse']:.4f}")
    print(f"   압축 비율: {cf_result['compression_ratio']:.2f}")
    
    # 3. 양자 상태 단층촬영
    print("\n3. 양자 상태 단층촬영 시뮬레이션")
    n_qubits = 2
    measurements = np.random.randn(100)  # 더미 측정 데이터
    
    qst_result = apps.quantum_state_tomography(measurements, n_qubits)
    print(f"   시스템 차원: {2**n_qubits}")
    print(f"   충실도: {qst_result['fidelity']:.6f}")
    print(f"   실제 순도: {qst_result['purity_true']:.6f}")
    print(f"   재구성 순도: {qst_result['purity_reconstructed']:.6f}")


def performance_analysis():
    """성능 분석"""
    print("\n\n=== 성능 분석 ===\n")
    
    decomposer = TensorDecomposition(max_iter=20)
    
    sizes = [(10, 10, 10), (20, 20, 20), (30, 30, 30)]
    methods = ['CP', 'Tucker', 'TT']
    
    results = {method: [] for method in methods}
    
    for size in sizes:
        print(f"\n텐서 크기: {size}")
        
        # 테스트 텐서 생성
        tensor_data = np.random.randn(*size)
        test_tensor = Tensor(tensor_data)
        
        # CP 분해
        start_time = time.time()
        cp_result = decomposer.cp_decomposition(test_tensor, rank=5)
        cp_time = time.time() - start_time
        results['CP'].append(cp_time)
        print(f"  CP 분해: {cp_time:.4f}초")
        
        # 터커 분해
        start_time = time.time()
        tucker_ranks = (min(5, s) for s in size)
        tucker_result = decomposer.tucker_decomposition(test_tensor, tuple(tucker_ranks))
        tucker_time = time.time() - start_time
        results['Tucker'].append(tucker_time)
        print(f"  터커 분해: {tucker_time:.4f}초")
        
        # 텐서 트레인 분해
        start_time = time.time()
        tt_result = decomposer.tensor_train_decomposition(test_tensor, max_rank=5)
        tt_time = time.time() - start_time
        results['TT'].append(tt_time)
        print(f"  TT 분해: {tt_time:.4f}초")
    
    # 결과 시각화
    plt.figure(figsize=(10, 6))
    
    sizes_labels = [f"{s[0]}³" for s in sizes]
    x = np.arange(len(sizes))
    width = 0.25
    
    for i, method in enumerate(methods):
        plt.bar(x + i*width, results[method], width, label=method)
    
    plt.xlabel('Tensor Size')
    plt.ylabel('Computation Time (seconds)')
    plt.title('Tensor Decomposition Performance Comparison')
    plt.xticks(x + width, sizes_labels)
    plt.legend()
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    plt.show()
    
    return results


if __name__ == "__main__":
    print("Day 47: 텐서와 다중선형대수 구현")
    print("="*60)
    
    # 1. 기본 텐서 연산
    demonstrate_basic_tensor_operations()
    
    # 2. 텐서 분해
    cp_result, tucker_result, tt_result = demonstrate_tensor_decomposition()
    
    # 3. 다중선형 형식
    demonstrate_multilinear_forms()
    
    # 4. 응용
    demonstrate_applications()
    
    # 5. 성능 분석
    perf_results = performance_analysis()
    
    print("\n\n=== 구현 완료 ===")
    print("텐서와 다중선형대수의 핵심 개념들을 성공적으로 구현했습니다:")
    print("- 기본 텐서 연산: 수축, 모드 곱, 전개/접기")
    print("- 텐서 분해: CP, 터커, 텐서 트레인")
    print("- 다중선형 형식: 대칭화, 반대칭화")
    print("- 실용적 응용: 이미지 압축, 협업 필터링, 양자 상태")
    print("- 성능 최적화와 분석 완료")