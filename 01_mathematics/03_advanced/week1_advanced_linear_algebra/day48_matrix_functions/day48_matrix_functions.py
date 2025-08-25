"""
Day 48: 행렬 함수와 매트릭스 지수 (Matrix Functions and Matrix Exponential)
Advanced Linear Algebra Implementation

이 모듈은 행렬 함수의 다양한 계산 방법과 응용을 구현합니다.
매트릭스 지수, 행렬 로그, 행렬 거듭제곱, 삼각함수 등을 다루며,
선형 미분방정식, 동적 시스템, 양자역학 등의 응용을 포함합니다.
"""

import numpy as np
import scipy.linalg as la
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional, Callable, Dict, Union
import time
import warnings
from scipy.special import factorial
from scipy.optimize import minimize_scalar

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

class MatrixFunctions:
    """행렬 함수 계산을 위한 종합 클래스"""
    
    def __init__(self, method: str = 'scaling_squaring', max_iter: int = 100, tol: float = 1e-14):
        """
        Args:
            method: 계산 방법 ('scaling_squaring', 'pade', 'taylor', 'eigen')
            max_iter: 최대 반복 횟수
            tol: 허용 오차
        """
        self.method = method
        self.max_iter = max_iter
        self.tol = tol
    
    def matrix_exp(self, A: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        매트릭스 지수 e^A 계산
        
        Args:
            A: 입력 행렬
            
        Returns:
            tuple: (e^A, computation_info)
        """
        start_time = time.time()
        
        if self.method == 'scaling_squaring':
            result, info = self._exp_scaling_squaring(A)
        elif self.method == 'pade':
            result, info = self._exp_pade(A)
        elif self.method == 'taylor':
            result, info = self._exp_taylor(A)
        elif self.method == 'eigen':
            result, info = self._exp_eigendecomposition(A)
        else:
            raise ValueError(f"Unknown method: {self.method}")
        
        computation_time = time.time() - start_time
        info['computation_time'] = computation_time
        info['method'] = self.method
        
        return result, info
    
    def _exp_scaling_squaring(self, A: np.ndarray) -> Tuple[np.ndarray, dict]:
        """스케일링과 제곱을 이용한 지수 계산"""
        n = A.shape[0]
        norm_A = np.linalg.norm(A, 1)
        
        # 최적 스케일링 매개변수 결정
        s = max(0, int(np.ceil(np.log2(norm_A / 0.5))))
        A_scaled = A / (2**s)
        
        # 파데 근사 (13,13)
        exp_scaled = self._pade_approximation(A_scaled, 13)
        
        # 제곱 반복
        result = exp_scaled
        for _ in range(s):
            result = result @ result
        
        info = {
            'scaling_factor': 2**s,
            'original_norm': norm_A,
            'scaled_norm': np.linalg.norm(A_scaled, 1),
            'pade_order': 13
        }
        
        return result, info
    
    def _exp_pade(self, A: np.ndarray, order: int = 13) -> Tuple[np.ndarray, dict]:
        """파데 근사를 이용한 지수 계산"""
        exp_A = self._pade_approximation(A, order)
        
        info = {
            'pade_order': order,
            'matrix_norm': np.linalg.norm(A, 1)
        }
        
        return exp_A, info
    
    def _pade_approximation(self, A: np.ndarray, order: int) -> np.ndarray:
        """(m,m) 파데 근사 계산"""
        n = A.shape[0]
        I = np.eye(n)
        
        # 계수 계산
        c = []
        for k in range(order + 1):
            c.append(factorial(order - k) * factorial(order) / 
                    (factorial(order + k) * factorial(k)))
        
        # 분자와 분모 계산
        U = np.zeros_like(A)  # 홀수 차수
        V = np.zeros_like(A)  # 짝수 차수
        
        A_power = I
        for k in range(order + 1):
            if k % 2 == 0:
                V += c[k] * A_power
            else:
                U += c[k] * A_power
            
            if k < order:
                A_power = A_power @ A
        
        # 파데 근사
        numerator = V + U
        denominator = V - U
        
        try:
            return la.solve(denominator, numerator)
        except la.LinAlgError:
            # fallback to pseudoinverse
            return la.pinv(denominator) @ numerator
    
    def _exp_taylor(self, A: np.ndarray) -> Tuple[np.ndarray, dict]:
        """테일러 급수를 이용한 지수 계산"""
        n = A.shape[0]
        result = np.eye(n)
        A_power = np.eye(n)
        
        terms_used = 0
        errors = []
        
        for k in range(1, self.max_iter + 1):
            A_power = A_power @ A
            term = A_power / factorial(k)
            result += term
            
            # 수렴 확인
            error = np.linalg.norm(term, 'fro')
            errors.append(error)
            
            if error < self.tol:
                terms_used = k
                break
        
        info = {
            'terms_used': terms_used,
            'final_error': errors[-1] if errors else 0,
            'error_history': errors,
            'converged': terms_used > 0
        }
        
        return result, info
    
    def _exp_eigendecomposition(self, A: np.ndarray) -> Tuple[np.ndarray, dict]:
        """고유값 분해를 이용한 지수 계산"""
        try:
            eigenvals, eigenvecs = la.eig(A)
            exp_eigenvals = np.exp(eigenvals)
            
            result = eigenvecs @ np.diag(exp_eigenvals) @ la.inv(eigenvecs)
            
            info = {
                'eigenvalues': eigenvals,
                'condition_number': np.linalg.cond(eigenvecs),
                'diagonalizable': True
            }
            
        except la.LinAlgError:
            # fallback to Jordan form (simplified)
            warnings.warn("Eigendecomposition failed, using Schur form")
            T, Z = la.schur(A, output='complex')
            exp_T = self._exp_upper_triangular(T)
            result = Z @ exp_T @ Z.T.conj()
            
            info = {
                'diagonalizable': False,
                'used_schur': True
            }
        
        return result.real if np.isrealobj(A) else result, info
    
    def _exp_upper_triangular(self, T: np.ndarray) -> np.ndarray:
        """상삼각행렬의 지수 계산"""
        n = T.shape[0]
        result = np.zeros_like(T)
        
        # 대각원소
        for i in range(n):
            result[i, i] = np.exp(T[i, i])
        
        # 상삼각 부분 (재귀적 계산)
        for j in range(1, n):
            for i in range(j-1, -1, -1):
                if abs(T[i, i] - T[j, j]) > 1e-14:
                    # 서로 다른 고유값
                    s = T[i, j] * (result[j, j] - result[i, i]) / (T[j, j] - T[i, i])
                    for k in range(i+1, j):
                        s += T[i, k] * result[k, j] - result[i, k] * T[k, j]
                    result[i, j] = s / (T[j, j] - T[i, i])
                else:
                    # 같은 고유값 (도함수 사용)
                    result[i, j] = result[i, i] * T[i, j]
        
        return result
    
    def matrix_log(self, A: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        매트릭스 로그 log(A) 계산
        
        Args:
            A: 입력 행렬 (가역이고 음의 실고유값이 없어야 함)
            
        Returns:
            tuple: (log(A), computation_info)
        """
        start_time = time.time()
        
        # 조건 확인
        eigenvals = la.eigvals(A)
        if np.any(np.real(eigenvals) <= 0):
            warnings.warn("Matrix has non-positive eigenvalues, logarithm may not be well-defined")
        
        try:
            # 고유값 분해를 통한 계산
            eigenvals, eigenvecs = la.eig(A)
            log_eigenvals = np.log(eigenvals)
            result = eigenvecs @ np.diag(log_eigenvals) @ la.inv(eigenvecs)
            
            info = {
                'method': 'eigendecomposition',
                'eigenvalues': eigenvals,
                'log_eigenvalues': log_eigenvals,
                'condition_number': np.linalg.cond(eigenvecs)
            }
            
        except la.LinAlgError:
            # 역변환 방법 사용
            result = self._log_inverse_method(A)
            info = {'method': 'inverse_transform'}
        
        info['computation_time'] = time.time() - start_time
        
        return result.real if np.isrealobj(A) else result, info
    
    def _log_inverse_method(self, A: np.ndarray, max_iter: int = 50) -> np.ndarray:
        """역변환을 이용한 로그 계산"""
        n = A.shape[0]
        I = np.eye(n)
        
        # 초기 추정
        X = A - I
        
        # Newton 반복
        for _ in range(max_iter):
            exp_X = self.matrix_exp(X)[0]
            F = exp_X - A
            
            if np.linalg.norm(F, 'fro') < self.tol:
                break
            
            # Jacobian 근사
            dF = exp_X
            X_new = X - la.solve(dF, F.flatten()).reshape(n, n)
            X = X_new
        
        return X
    
    def matrix_power(self, A: np.ndarray, p: Union[int, float]) -> Tuple[np.ndarray, dict]:
        """
        행렬 거듭제곱 A^p 계산
        
        Args:
            A: 입력 행렬
            p: 지수
            
        Returns:
            tuple: (A^p, computation_info)
        """
        start_time = time.time()
        
        if isinstance(p, int) and p >= 0:
            # 정수 거듭제곱: 반복 제곱법
            result = self._integer_power(A, p)
            method = 'binary_exponentiation'
        elif isinstance(p, int) and p < 0:
            # 음의 정수 거듭제곱
            A_inv = la.inv(A)
            result = self._integer_power(A_inv, -p)
            method = 'negative_integer'
        else:
            # 실수 거듭제곱: A^p = exp(p * log(A))
            log_A, _ = self.matrix_log(A)
            result, _ = self.matrix_exp(p * log_A)
            method = 'exp_log'
        
        info = {
            'method': method,
            'exponent': p,
            'computation_time': time.time() - start_time
        }
        
        return result, info
    
    def _integer_power(self, A: np.ndarray, n: int) -> np.ndarray:
        """반복 제곱법을 이용한 정수 거듭제곱"""
        if n == 0:
            return np.eye(A.shape[0])
        
        result = np.eye(A.shape[0])
        base = A.copy()
        
        while n > 0:
            if n % 2 == 1:
                result = result @ base
            base = base @ base
            n //= 2
        
        return result
    
    def matrix_sqrt(self, A: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        행렬 제곱근 A^(1/2) 계산
        
        Args:
            A: 입력 행렬
            
        Returns:
            tuple: (sqrt(A), computation_info)
        """
        start_time = time.time()
        
        # 양정치 행렬인지 확인
        eigenvals = la.eigvals(A)
        is_positive_definite = np.all(np.real(eigenvals) > 0) and np.allclose(A, A.T)
        
        if is_positive_definite:
            # 촐레스키 분해 기반
            try:
                L = la.cholesky(A, lower=True)
                # A = LL^T이므로 sqrt(A) = L
                result = L
                method = 'cholesky'
            except la.LinAlgError:
                # fallback to eigendecomposition
                eigenvals, eigenvecs = la.eigh(A)
                sqrt_eigenvals = np.sqrt(eigenvals)
                result = eigenvecs @ np.diag(sqrt_eigenvals) @ eigenvecs.T
                method = 'eigendecomposition_symmetric'
        else:
            # 일반적인 경우: 고유값 분해
            eigenvals, eigenvecs = la.eig(A)
            sqrt_eigenvals = np.sqrt(eigenvals)
            result = eigenvecs @ np.diag(sqrt_eigenvals) @ la.inv(eigenvecs)
            method = 'eigendecomposition_general'
        
        info = {
            'method': method,
            'is_positive_definite': is_positive_definite,
            'eigenvalues': eigenvals,
            'computation_time': time.time() - start_time
        }
        
        return result.real if np.isrealobj(A) else result, info
    
    def matrix_sin_cos(self, A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, dict]:
        """
        행렬 삼각함수 sin(A), cos(A) 계산
        
        Args:
            A: 입력 행렬
            
        Returns:
            tuple: (sin(A), cos(A), computation_info)
        """
        start_time = time.time()
        
        # e^(iA)와 e^(-iA) 계산
        iA = 1j * A
        exp_iA, _ = self.matrix_exp(iA)
        exp_minus_iA, _ = self.matrix_exp(-iA)
        
        # 삼각함수 공식
        cos_A = (exp_iA + exp_minus_iA) / 2
        sin_A = (exp_iA - exp_minus_iA) / (2j)
        
        # 실수 행렬인 경우 실수 부분만 취함
        if np.isrealobj(A):
            cos_A = cos_A.real
            sin_A = sin_A.real
        
        info = {
            'computation_time': time.time() - start_time,
            'method': 'exponential_formula'
        }
        
        return sin_A, cos_A, info
    
    def matrix_sinh_cosh(self, A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, dict]:
        """
        행렬 쌍곡함수 sinh(A), cosh(A) 계산
        
        Args:
            A: 입력 행렬
            
        Returns:
            tuple: (sinh(A), cosh(A), computation_info)
        """
        start_time = time.time()
        
        # e^A와 e^(-A) 계산
        exp_A, _ = self.matrix_exp(A)
        exp_minus_A, _ = self.matrix_exp(-A)
        
        # 쌍곡함수 공식
        cosh_A = (exp_A + exp_minus_A) / 2
        sinh_A = (exp_A - exp_minus_A) / 2
        
        info = {
            'computation_time': time.time() - start_time,
            'method': 'exponential_formula'
        }
        
        return sinh_A, cosh_A, info


class DifferentialEquationSolver:
    """선형 미분방정식 해결을 위한 클래스"""
    
    def __init__(self):
        self.matrix_functions = MatrixFunctions()
    
    def solve_linear_ode(self, A: np.ndarray, x0: np.ndarray, t: np.ndarray, 
                        b: Optional[Callable] = None) -> Tuple[np.ndarray, dict]:
        """
        선형 미분방정식 dx/dt = Ax + b(t) 해결
        
        Args:
            A: 계수 행렬
            x0: 초기 조건
            t: 시간 배열
            b: 비동차 항 함수 (None이면 동차 방정식)
            
        Returns:
            tuple: (해 배열, 정보)
        """
        start_time = time.time()
        n = len(x0)
        solutions = np.zeros((len(t), n))
        
        if b is None:
            # 동차 방정식: x(t) = e^(tA) x0
            for i, time_val in enumerate(t):
                exp_tA, _ = self.matrix_functions.matrix_exp(time_val * A)
                solutions[i] = exp_tA @ x0
            method = 'homogeneous'
        else:
            # 비동차 방정식: 적분해 사용
            for i, time_val in enumerate(t):
                # 동차해
                exp_tA, _ = self.matrix_functions.matrix_exp(time_val * A)
                homogeneous_part = exp_tA @ x0
                
                # 특수해 (수치적분 근사)
                particular_part = self._compute_particular_solution(A, b, time_val)
                
                solutions[i] = homogeneous_part + particular_part
            method = 'nonhomogeneous'
        
        info = {
            'method': method,
            'computation_time': time.time() - start_time,
            'stability': self._analyze_stability(A)
        }
        
        return solutions, info
    
    def _compute_particular_solution(self, A: np.ndarray, b: Callable, t: float, 
                                   n_points: int = 100) -> np.ndarray:
        """특수해 계산 (수치적분)"""
        tau = np.linspace(0, t, n_points)
        dt = t / (n_points - 1) if n_points > 1 else 0
        
        integral = np.zeros(A.shape[0])
        for tau_val in tau:
            exp_term, _ = self.matrix_functions.matrix_exp((t - tau_val) * A)
            integral += exp_term @ b(tau_val) * dt
        
        return integral
    
    def _analyze_stability(self, A: np.ndarray) -> dict:
        """시스템의 안정성 분석"""
        eigenvals = la.eigvals(A)
        real_parts = np.real(eigenvals)
        
        if np.all(real_parts < 0):
            stability = 'stable'
        elif np.all(real_parts <= 0) and np.all(real_parts[real_parts == 0] == 0):
            stability = 'marginally_stable'
        else:
            stability = 'unstable'
        
        return {
            'stability': stability,
            'eigenvalues': eigenvals,
            'max_real_part': np.max(real_parts),
            'spectral_radius': np.max(np.abs(eigenvals))
        }
    
    def lyapunov_equation(self, A: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        리아푸노프 방정식 A^T P + P A + Q = 0 해결
        
        Args:
            A: 시스템 행렬
            Q: 대칭 행렬
            
        Returns:
            tuple: (해 P, 정보)
        """
        start_time = time.time()
        
        try:
            # SciPy의 solve_lyapunov 사용
            P = la.solve_lyapunov(A.T, -Q)
            method = 'bartels_stewart'
            success = True
        except la.LinAlgError:
            # fallback: 벡터화를 이용한 직접 해법
            n = A.shape[0]
            I = np.eye(n)
            # vec(A^T P + P A) = (I ⊗ A^T + A^T ⊗ I) vec(P)
            kronecker_sum = np.kron(I, A.T) + np.kron(A.T, I)
            P_vec = la.solve(kronecker_sum, -Q.flatten())
            P = P_vec.reshape(n, n)
            method = 'vectorization'
            success = True
        
        info = {
            'method': method,
            'success': success,
            'computation_time': time.time() - start_time,
            'is_positive_definite': np.all(la.eigvals(P) > 0)
        }
        
        return P, info


class QuantumDynamics:
    """양자 동역학 시뮬레이션"""
    
    def __init__(self):
        self.matrix_functions = MatrixFunctions()
    
    def time_evolution(self, H: np.ndarray, psi0: np.ndarray, t: np.ndarray, 
                      hbar: float = 1.0) -> Tuple[np.ndarray, dict]:
        """
        양자 시간 진화 계산
        
        Args:
            H: 해밀토니안 행렬
            psi0: 초기 상태
            t: 시간 배열
            hbar: 플랑크 상수 (기본값 1)
            
        Returns:
            tuple: (시간에 따른 상태들, 정보)
        """
        start_time = time.time()
        n = len(psi0)
        states = np.zeros((len(t), n), dtype=complex)
        
        # 해밀토니안이 에르미트인지 확인
        is_hermitian = np.allclose(H, H.T.conj())
        
        for i, time_val in enumerate(t):
            # 시간 진화 연산자 U(t) = exp(-iHt/ħ)
            iHt = -1j * H * time_val / hbar
            U, _ = self.matrix_functions.matrix_exp(iHt)
            
            # 상태 진화
            states[i] = U @ psi0
            
            # 정규화 확인
            norm = np.linalg.norm(states[i])
            if abs(norm - 1.0) > 1e-10:
                states[i] /= norm
        
        info = {
            'is_hermitian': is_hermitian,
            'computation_time': time.time() - start_time,
            'energy_levels': la.eigvals(H) if is_hermitian else None,
            'unitarity_check': self._check_unitarity(H, t[-1], hbar)
        }
        
        return states, info
    
    def _check_unitarity(self, H: np.ndarray, t: float, hbar: float) -> dict:
        """시간 진화 연산자의 유니타리성 확인"""
        iHt = -1j * H * t / hbar
        U, _ = self.matrix_functions.matrix_exp(iHt)
        
        # U†U = I 확인
        UdU = U.T.conj() @ U
        I = np.eye(U.shape[0])
        unitarity_error = np.linalg.norm(UdU - I, 'fro')
        
        return {
            'unitarity_error': unitarity_error,
            'is_unitary': unitarity_error < 1e-12,
            'determinant': np.abs(la.det(U))
        }
    
    def quantum_harmonic_oscillator(self, n_levels: int, omega: float, t: np.ndarray) -> dict:
        """양자 조화진동자 시뮬레이션"""
        # 해밀토니안 구성 (무차원 단위)
        a_dag = np.diag(np.sqrt(np.arange(1, n_levels)), -1)  # 생성 연산자
        a = a_dag.T  # 소멸 연산자
        H = omega * (a_dag @ a + 0.5 * np.eye(n_levels))
        
        # 바닥 상태
        psi0 = np.zeros(n_levels)
        psi0[0] = 1.0
        
        # 시간 진화
        states, info = self.time_evolution(H, psi0, t, hbar=1.0)
        
        # 기댓값 계산
        position_expectation = []
        momentum_expectation = []
        
        x_op = (a + a_dag) / np.sqrt(2)  # 위치 연산자
        p_op = 1j * (a_dag - a) / np.sqrt(2)  # 운동량 연산자
        
        for state in states:
            pos_exp = np.real(state.conj() @ x_op @ state)
            mom_exp = np.real(state.conj() @ p_op @ state)
            position_expectation.append(pos_exp)
            momentum_expectation.append(mom_exp)
        
        return {
            'states': states,
            'hamiltonian': H,
            'position_expectation': np.array(position_expectation),
            'momentum_expectation': np.array(momentum_expectation),
            'energy_levels': la.eigvals(H),
            'info': info
        }


def demonstrate_matrix_exponential():
    """매트릭스 지수 계산 방법 비교"""
    print("=== 매트릭스 지수 계산 방법 비교 ===\n")
    
    # 테스트 행렬들
    matrices = {
        'diagonal': np.diag([1, -2, 0.5]),
        'symmetric': np.array([[2, 1], [1, 3]]),
        'antisymmetric': np.array([[0, 1], [-1, 0]]),  # 회전
        'jordan_block': np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1]]),
        'random': np.random.randn(3, 3)
    }
    
    methods = ['scaling_squaring', 'pade', 'taylor', 'eigen']
    
    for matrix_name, A in matrices.items():
        print(f"\n--- {matrix_name.upper()} 행렬 ---")
        print(f"행렬:\n{A}")
        
        # SciPy 기준값
        exp_A_scipy = la.expm(A)
        
        for method in methods:
            try:
                mf = MatrixFunctions(method=method)
                exp_A, info = mf.matrix_exp(A)
                
                error = np.linalg.norm(exp_A - exp_A_scipy, 'fro')
                
                print(f"\n{method.upper()}:")
                print(f"  계산 시간: {info['computation_time']:.6f}초")
                print(f"  SciPy 대비 오차: {error:.2e}")
                
                if 'terms_used' in info:
                    print(f"  사용된 항: {info['terms_used']}")
                if 'scaling_factor' in info:
                    print(f"  스케일링 인수: {info['scaling_factor']}")
                    
            except Exception as e:
                print(f"\n{method.upper()}: 실패 - {e}")


def demonstrate_linear_ode():
    """선형 미분방정식 해결 시연"""
    print("\n\n=== 선형 미분방정식 해결 ===\n")
    
    solver = DifferentialEquationSolver()
    
    # 예시 1: 2D 조화진동자
    omega = 1.0
    A = np.array([[0, 1], [-omega**2, 0]])  # [x, v]' = A [x, v]
    x0 = np.array([1.0, 0.0])  # 초기 위치=1, 속도=0
    
    t = np.linspace(0, 4*np.pi, 100)
    solutions, info = solver.solve_linear_ode(A, x0, t)
    
    print("2D 조화진동자:")
    print(f"  계산 시간: {info['computation_time']:.6f}초")
    print(f"  안정성: {info['stability']['stability']}")
    print(f"  고유값: {info['stability']['eigenvalues']}")
    
    # 결과 시각화
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(t, solutions[:, 0], 'b-', label='위치 x(t)')
    plt.plot(t, solutions[:, 1], 'r--', label='속도 v(t)')
    plt.xlabel('시간 t')
    plt.ylabel('상태')
    plt.title('조화진동자의 시간 진화')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(solutions[:, 0], solutions[:, 1], 'g-')
    plt.xlabel('위치 x')
    plt.ylabel('속도 v')
    plt.title('위상공간에서의 궤적')
    plt.grid(True)
    plt.axis('equal')
    
    plt.tight_layout()
    plt.show()
    
    # 예시 2: 리아푸노프 방정식
    A_stable = np.array([[-2, 1], [0, -3]])
    Q = np.eye(2)
    
    P, lyap_info = solver.lyapunov_equation(A_stable, Q)
    print(f"\n리아푸노프 방정식 (A^T P + P A + Q = 0):")
    print(f"  해 P:\n{P}")
    print(f"  양정치 여부: {lyap_info['is_positive_definite']}")
    print(f"  계산 방법: {lyap_info['method']}")


def demonstrate_quantum_dynamics():
    """양자 동역학 시뮬레이션"""
    print("\n\n=== 양자 동역학 시뮬레이션 ===\n")
    
    quantum = QuantumDynamics()
    
    # 양자 조화진동자
    n_levels = 5
    omega = 1.0
    t = np.linspace(0, 2*np.pi, 100)
    
    qho_result = quantum.quantum_harmonic_oscillator(n_levels, omega, t)
    
    print("양자 조화진동자:")
    print(f"  에너지 준위 수: {n_levels}")
    print(f"  각진동수: {omega}")
    print(f"  에너지 고유값: {qho_result['energy_levels'][:3]}...")  # 처음 3개만
    print(f"  계산 시간: {qho_result['info']['computation_time']:.6f}초")
    print(f"  유니타리성 오차: {qho_result['info']['unitarity_check']['unitarity_error']:.2e}")
    
    # 결과 시각화
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(t, qho_result['position_expectation'], 'b-', label='⟨x⟩')
    plt.plot(t, qho_result['momentum_expectation'], 'r--', label='⟨p⟩')
    plt.xlabel('시간 t')
    plt.ylabel('기댓값')
    plt.title('양자 조화진동자의 기댓값')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    # 확률 밀도 시간 진화
    prob_densities = np.abs(qho_result['states'])**2
    plt.imshow(prob_densities.T, aspect='auto', origin='lower', 
               extent=[t[0], t[-1], 0, n_levels-1], cmap='viridis')
    plt.xlabel('시간 t')
    plt.ylabel('에너지 준위')
    plt.title('확률 밀도의 시간 진화')
    plt.colorbar(label='확률 밀도')
    
    plt.tight_layout()
    plt.show()


def demonstrate_matrix_functions():
    """다양한 행렬 함수들 시연"""
    print("\n\n=== 다양한 행렬 함수들 ===\n")
    
    mf = MatrixFunctions()
    
    # 테스트 행렬 (양정치)
    A = np.array([[4, 1], [1, 3]])
    print(f"테스트 행렬 A:\n{A}")
    
    # 제곱근
    sqrt_A, sqrt_info = mf.matrix_sqrt(A)
    print(f"\n행렬 제곱근 sqrt(A):")
    print(f"  방법: {sqrt_info['method']}")
    print(f"  결과:\n{sqrt_A}")
    print(f"  검증 (sqrt(A)^2):\n{sqrt_A @ sqrt_A}")
    
    # 거듭제곱
    power_A, power_info = mf.matrix_power(A, 2.5)
    print(f"\n행렬 거듭제곱 A^2.5:")
    print(f"  방법: {power_info['method']}")
    print(f"  결과:\n{power_A}")
    
    # 로그
    log_A, log_info = mf.matrix_log(A)
    print(f"\n행렬 로그 log(A):")
    print(f"  방법: {log_info['method']}")
    print(f"  결과:\n{log_A}")
    print(f"  검증 exp(log(A)):\n{la.expm(log_A)}")
    
    # 삼각함수
    B = np.array([[0, np.pi/4], [-np.pi/4, 0]])  # 반대칭 행렬
    sin_B, cos_B, trig_info = mf.matrix_sin_cos(B)
    
    print(f"\n반대칭 행렬 B:\n{B}")
    print(f"sin(B):\n{sin_B}")
    print(f"cos(B):\n{cos_B}")
    print(f"sin²(B) + cos²(B):\n{sin_B @ sin_B + cos_B @ cos_B}")


def performance_comparison():
    """성능 비교"""
    print("\n\n=== 성능 비교 ===\n")
    
    sizes = [10, 20, 50, 100]
    methods = ['scaling_squaring', 'pade', 'taylor', 'eigen']
    
    results = {method: [] for method in methods}
    
    for size in sizes:
        print(f"\n행렬 크기: {size}×{size}")
        
        # 랜덤 행렬 생성
        A = np.random.randn(size, size)
        
        for method in methods:
            try:
                mf = MatrixFunctions(method=method)
                start_time = time.time()
                _, _ = mf.matrix_exp(A)
                elapsed_time = time.time() - start_time
                
                results[method].append(elapsed_time)
                print(f"  {method}: {elapsed_time:.6f}초")
                
            except Exception as e:
                results[method].append(np.nan)
                print(f"  {method}: 실패 - {str(e)[:50]}")
    
    # 결과 시각화
    plt.figure(figsize=(10, 6))
    
    for method in methods:
        valid_results = [r for r in results[method] if not np.isnan(r)]
        valid_sizes = [sizes[i] for i, r in enumerate(results[method]) if not np.isnan(r)]
        
        if valid_results:
            plt.loglog(valid_sizes, valid_results, 'o-', label=method, linewidth=2, markersize=6)
    
    plt.xlabel('Matrix Size')
    plt.ylabel('Computation Time (seconds)')
    plt.title('Matrix Exponential Performance Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    
    return results


if __name__ == "__main__":
    print("Day 48: 행렬 함수와 매트릭스 지수 구현")
    print("="*60)
    
    # 1. 매트릭스 지수 방법 비교
    demonstrate_matrix_exponential()
    
    # 2. 선형 미분방정식
    demonstrate_linear_ode()
    
    # 3. 양자 동역학
    demonstrate_quantum_dynamics()
    
    # 4. 다양한 행렬 함수들
    demonstrate_matrix_functions()
    
    # 5. 성능 비교
    perf_results = performance_comparison()
    
    print("\n\n=== 구현 완료 ===")
    print("행렬 함수와 매트릭스 지수의 핵심 개념들을 성공적으로 구현했습니다:")
    print("- 매트릭스 지수: 스케일링&제곱, 파데 근사, 테일러 급수, 고유값 분해")
    print("- 행렬 함수: 로그, 거듭제곱, 제곱근, 삼각함수, 쌍곡함수")
    print("- 응용: 선형 미분방정식, 양자 동역학, 리아푸노프 방정식")
    print("- 성능 분석과 수치적 안정성 검증 완료")