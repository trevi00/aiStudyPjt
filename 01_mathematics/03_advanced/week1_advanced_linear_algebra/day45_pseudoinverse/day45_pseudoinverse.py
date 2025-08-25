"""
Day 45: 의사역행렬과 무어-펜로즈 역행렬 (Pseudoinverse and Moore-Penrose Inverse)
Advanced Linear Algebra Implementation

이 모듈은 의사역행렬의 다양한 계산 방법과 응용을 구현합니다.
SVD 기반 방법, QR 분해 방법, 반복적 방법 등을 포함하며,
수치적 안정성과 계산 효율성을 비교 분석합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import linalg
from scipy.sparse import csc_matrix, linalg as sparse_linalg
import time
from typing import Tuple, Optional, Union
import warnings

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

class PseudoinverseCalculator:
    """의사역행렬 계산을 위한 종합 클래스"""
    
    def __init__(self, tolerance: float = 1e-12):
        """
        초기화
        
        Args:
            tolerance: 특이값 절단을 위한 허용오차
        """
        self.tolerance = tolerance
        
    def svd_pseudoinverse(self, A: np.ndarray, full_matrices: bool = False) -> Tuple[np.ndarray, dict]:
        """
        SVD를 이용한 의사역행렬 계산
        
        Args:
            A: 입력 행렬
            full_matrices: 전체 SVD vs 축소형 SVD
            
        Returns:
            tuple: (의사역행렬, 계산 정보)
        """
        start_time = time.time()
        
        # SVD 계산
        U, sigma, VT = linalg.svd(A, full_matrices=full_matrices)
        
        # 특이값 절단
        rank = np.sum(sigma > self.tolerance)
        sigma_truncated = sigma[:rank]
        
        # 의사역행렬 계산
        sigma_inv = 1.0 / sigma_truncated
        
        if full_matrices:
            # 전체 SVD 사용
            Sigma_pinv = np.zeros((A.shape[1], A.shape[0]))
            Sigma_pinv[:rank, :rank] = np.diag(sigma_inv)
            A_pinv = VT.T @ Sigma_pinv @ U.T
        else:
            # 축소형 SVD 사용
            U_r = U[:, :rank]
            VT_r = VT[:rank, :]
            A_pinv = VT_r.T @ np.diag(sigma_inv) @ U_r.T
        
        computation_time = time.time() - start_time
        
        info = {
            'method': 'SVD',
            'rank': rank,
            'condition_number': sigma[0] / sigma[rank-1] if rank > 0 else np.inf,
            'computation_time': computation_time,
            'singular_values': sigma,
            'effective_rank': rank
        }
        
        return A_pinv, info
    
    def qr_pseudoinverse(self, A: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        QR 분해를 이용한 의사역행렬 계산 (full column rank 가정)
        
        Args:
            A: 입력 행렬
            
        Returns:
            tuple: (의사역행렬, 계산 정보)
        """
        start_time = time.time()
        
        m, n = A.shape
        
        if m >= n:
            # Tall matrix case
            Q, R = linalg.qr(A, mode='economic')
            
            # R의 조건수 확인
            R_condition = np.linalg.cond(R)
            
            if R_condition < 1/self.tolerance:
                # R이 잘 조건화된 경우
                A_pinv = linalg.solve(R, Q.T)
            else:
                # R이 특이에 가까운 경우 SVD로 fallback
                warnings.warn("QR 방법에서 수치적 불안정성 감지, SVD로 전환")
                return self.svd_pseudoinverse(A)
        else:
            # Wide matrix case
            Q, R = linalg.qr(A.T, mode='economic')
            R_condition = np.linalg.cond(R)
            
            if R_condition < 1/self.tolerance:
                A_pinv = Q @ linalg.solve(R, np.eye(R.shape[0])).T
            else:
                warnings.warn("QR 방법에서 수치적 불안정성 감지, SVD로 전환")
                return self.svd_pseudoinverse(A)
        
        computation_time = time.time() - start_time
        
        info = {
            'method': 'QR',
            'condition_number': R_condition,
            'computation_time': computation_time,
            'matrix_type': 'tall' if m >= n else 'wide'
        }
        
        return A_pinv, info
    
    def normal_equation_pseudoinverse(self, A: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        정규방정식을 이용한 의사역행렬 계산
        A^+ = (A^T A)^{-1} A^T (full column rank)
        또는 A^+ = A^T (A A^T)^{-1} (full row rank)
        
        Args:
            A: 입력 행렬
            
        Returns:
            tuple: (의사역행렬, 계산 정보)
        """
        start_time = time.time()
        
        m, n = A.shape
        
        try:
            if m >= n:
                # (A^T A)^{-1} A^T 형태
                ATA = A.T @ A
                ATA_condition = np.linalg.cond(ATA)
                
                if ATA_condition < 1/self.tolerance:
                    A_pinv = linalg.solve(ATA, A.T)
                    method_used = 'normal_equation_tall'
                else:
                    raise linalg.LinAlgError("조건수가 너무 큼")
            else:
                # A^T (A A^T)^{-1} 형태
                AAT = A @ A.T
                AAT_condition = np.linalg.cond(AAT)
                
                if AAT_condition < 1/self.tolerance:
                    A_pinv = A.T @ linalg.solve(AAT, np.eye(AAT.shape[0]))
                    method_used = 'normal_equation_wide'
                else:
                    raise linalg.LinAlgError("조건수가 너무 큼")
        
        except linalg.LinAlgError:
            warnings.warn("정규방정식 방법 실패, SVD로 전환")
            return self.svd_pseudoinverse(A)
        
        computation_time = time.time() - start_time
        
        info = {
            'method': method_used,
            'condition_number': ATA_condition if m >= n else AAT_condition,
            'computation_time': computation_time
        }
        
        return A_pinv, info
    
    def iterative_pseudoinverse(self, A: np.ndarray, max_iter: int = 100) -> Tuple[np.ndarray, dict]:
        """
        반복적 방법을 이용한 의사역행렬 계산
        X_{k+1} = X_k(2I - AX_k)
        
        Args:
            A: 입력 행렬
            max_iter: 최대 반복 횟수
            
        Returns:
            tuple: (의사역행렬, 계산 정보)
        """
        start_time = time.time()
        
        # 초기값 설정: X_0 = α A^T
        alpha = 1.0 / (np.linalg.norm(A, 2)**2 + 1e-12)
        X = alpha * A.T
        
        residuals = []
        
        for k in range(max_iter):
            # 반복 공식
            AX = A @ X
            X_new = X @ (2 * np.eye(AX.shape[1]) - AX)
            
            # 수렴성 확인
            residual = np.linalg.norm(X_new - X, 'fro')
            residuals.append(residual)
            
            if residual < self.tolerance:
                break
                
            X = X_new
        
        computation_time = time.time() - start_time
        
        info = {
            'method': 'iterative',
            'iterations': k + 1,
            'final_residual': residuals[-1],
            'residual_history': residuals,
            'computation_time': computation_time,
            'converged': residual < self.tolerance
        }
        
        return X, info


class PseudoinverseVerifier:
    """의사역행렬의 무어-펜로즈 조건 검증"""
    
    def __init__(self, tolerance: float = 1e-10):
        self.tolerance = tolerance
    
    def verify_moore_penrose_conditions(self, A: np.ndarray, A_pinv: np.ndarray) -> dict:
        """
        무어-펜로즈 4개 조건 검증
        1. A A^+ A = A
        2. A^+ A A^+ = A^+
        3. (A A^+)^T = A A^+
        4. (A^+ A)^T = A^+ A
        
        Args:
            A: 원 행렬
            A_pinv: 의사역행렬
            
        Returns:
            dict: 각 조건의 만족 여부와 오차
        """
        # 조건 1: A A^+ A = A
        AA_pinv_A = A @ A_pinv @ A
        error1 = np.linalg.norm(AA_pinv_A - A, 'fro')
        condition1 = error1 < self.tolerance
        
        # 조건 2: A^+ A A^+ = A^+
        A_pinv_A_A_pinv = A_pinv @ A @ A_pinv
        error2 = np.linalg.norm(A_pinv_A_A_pinv - A_pinv, 'fro')
        condition2 = error2 < self.tolerance
        
        # 조건 3: (A A^+)^T = A A^+
        AA_pinv = A @ A_pinv
        error3 = np.linalg.norm(AA_pinv.T - AA_pinv, 'fro')
        condition3 = error3 < self.tolerance
        
        # 조건 4: (A^+ A)^T = A^+ A
        A_pinv_A = A_pinv @ A
        error4 = np.linalg.norm(A_pinv_A.T - A_pinv_A, 'fro')
        condition4 = error4 < self.tolerance
        
        return {
            'condition_1': {'satisfied': condition1, 'error': error1},
            'condition_2': {'satisfied': condition2, 'error': error2},
            'condition_3': {'satisfied': condition3, 'error': error3},
            'condition_4': {'satisfied': condition4, 'error': error4},
            'all_satisfied': all([condition1, condition2, condition3, condition4]),
            'max_error': max(error1, error2, error3, error4)
        }
    
    def verify_projection_properties(self, A: np.ndarray, A_pinv: np.ndarray) -> dict:
        """
        투영 행렬의 성질 검증
        P_col = A A^+ (열공간으로의 투영)
        P_row = A^+ A (행공간으로의 투영)
        
        Args:
            A: 원 행렬
            A_pinv: 의사역행렬
            
        Returns:
            dict: 투영 성질 검증 결과
        """
        P_col = A @ A_pinv
        P_row = A_pinv @ A
        
        # 투영행렬은 idempotent해야 함: P^2 = P
        P_col_squared = P_col @ P_col
        P_row_squared = P_row @ P_row
        
        col_idempotent_error = np.linalg.norm(P_col_squared - P_col, 'fro')
        row_idempotent_error = np.linalg.norm(P_row_squared - P_row, 'fro')
        
        # 투영행렬은 대칭이어야 함
        col_symmetric_error = np.linalg.norm(P_col.T - P_col, 'fro')
        row_symmetric_error = np.linalg.norm(P_row.T - P_row, 'fro')
        
        return {
            'column_projection': {
                'idempotent': col_idempotent_error < self.tolerance,
                'symmetric': col_symmetric_error < self.tolerance,
                'idempotent_error': col_idempotent_error,
                'symmetric_error': col_symmetric_error,
                'rank': np.linalg.matrix_rank(P_col)
            },
            'row_projection': {
                'idempotent': row_idempotent_error < self.tolerance,
                'symmetric': row_symmetric_error < self.tolerance,
                'idempotent_error': row_idempotent_error,
                'symmetric_error': row_symmetric_error,
                'rank': np.linalg.matrix_rank(P_row)
            }
        }


class LeastSquaresSolver:
    """의사역행렬을 이용한 최소제곱 문제 해결"""
    
    def __init__(self):
        self.calculator = PseudoinverseCalculator()
    
    def solve_least_squares(self, A: np.ndarray, b: np.ndarray, 
                          method: str = 'svd') -> dict:
        """
        최소제곱 문제 Ax = b 해결
        
        Args:
            A: 설계 행렬
            b: 관측 벡터
            method: 'svd', 'qr', 'normal', 'iterative'
            
        Returns:
            dict: 해와 관련 정보
        """
        # 의사역행렬 계산
        if method == 'svd':
            A_pinv, info = self.calculator.svd_pseudoinverse(A)
        elif method == 'qr':
            A_pinv, info = self.calculator.qr_pseudoinverse(A)
        elif method == 'normal':
            A_pinv, info = self.calculator.normal_equation_pseudoinverse(A)
        elif method == 'iterative':
            A_pinv, info = self.calculator.iterative_pseudoinverse(A)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # 최소제곱해 계산
        x_ls = A_pinv @ b
        
        # 잔차 계산
        residual = A @ x_ls - b
        residual_norm = np.linalg.norm(residual)
        
        # 해의 노름 (최소노름해인지 확인)
        solution_norm = np.linalg.norm(x_ls)
        
        return {
            'solution': x_ls,
            'residual': residual,
            'residual_norm': residual_norm,
            'solution_norm': solution_norm,
            'pseudoinverse': A_pinv,
            'computation_info': info
        }
    
    def compare_methods(self, A: np.ndarray, b: np.ndarray) -> dict:
        """
        여러 방법으로 최소제곱 문제를 풀고 비교
        
        Args:
            A: 설계 행렬
            b: 관측 벡터
            
        Returns:
            dict: 방법별 결과 비교
        """
        methods = ['svd', 'qr', 'normal', 'iterative']
        results = {}
        
        for method in methods:
            try:
                results[method] = self.solve_least_squares(A, b, method)
            except Exception as e:
                results[method] = {'error': str(e)}
        
        return results


class RegularizedPseudoinverse:
    """정규화된 의사역행렬 구현"""
    
    def tikhonov_regularized_solution(self, A: np.ndarray, b: np.ndarray, 
                                    lambda_reg: float) -> dict:
        """
        Tikhonov 정규화 해: (A^T A + λI)^{-1} A^T b
        
        Args:
            A: 설계 행렬
            b: 관측 벡터
            lambda_reg: 정규화 매개변수
            
        Returns:
            dict: 정규화된 해와 관련 정보
        """
        ATA = A.T @ A
        regularized_matrix = ATA + lambda_reg * np.eye(ATA.shape[0])
        
        # 해 계산
        x_reg = linalg.solve(regularized_matrix, A.T @ b)
        
        # 잔차와 정규화 항
        residual = A @ x_reg - b
        residual_norm = np.linalg.norm(residual)**2
        regularization_term = lambda_reg * np.linalg.norm(x_reg)**2
        
        # 총 목적함수 값
        total_cost = residual_norm + regularization_term
        
        return {
            'solution': x_reg,
            'residual_norm_squared': residual_norm,
            'regularization_term': regularization_term,
            'total_cost': total_cost,
            'lambda': lambda_reg
        }
    
    def l_curve_analysis(self, A: np.ndarray, b: np.ndarray, 
                        lambda_range: np.ndarray) -> dict:
        """
        L-curve 분석을 통한 최적 정규화 매개변수 선택
        
        Args:
            A: 설계 행렬
            b: 관측 벡터
            lambda_range: 정규화 매개변수 범위
            
        Returns:
            dict: L-curve 분석 결과
        """
        residual_norms = []
        solution_norms = []
        
        for lambda_reg in lambda_range:
            result = self.tikhonov_regularized_solution(A, b, lambda_reg)
            residual_norms.append(np.sqrt(result['residual_norm_squared']))
            solution_norms.append(np.linalg.norm(result['solution']))
        
        # L-curve의 곡률 계산하여 최적점 찾기
        log_residual = np.log10(residual_norms)
        log_solution = np.log10(solution_norms)
        
        # 곡률 계산 (수치 미분)
        curvatures = []
        for i in range(1, len(lambda_range) - 1):
            # 2차 도함수 근사
            d2r = log_residual[i+1] - 2*log_residual[i] + log_residual[i-1]
            d2s = log_solution[i+1] - 2*log_solution[i] + log_solution[i-1]
            dr = log_residual[i+1] - log_residual[i-1]
            ds = log_solution[i+1] - log_solution[i-1]
            
            curvature = abs(dr * d2s - ds * d2r) / (dr**2 + ds**2)**(3/2)
            curvatures.append(curvature)
        
        # 최대 곡률 지점
        if curvatures:
            optimal_idx = np.argmax(curvatures) + 1  # offset for curvature calculation
            optimal_lambda = lambda_range[optimal_idx]
        else:
            optimal_lambda = lambda_range[len(lambda_range)//2]
        
        return {
            'lambda_range': lambda_range,
            'residual_norms': residual_norms,
            'solution_norms': solution_norms,
            'curvatures': curvatures,
            'optimal_lambda': optimal_lambda,
            'optimal_solution': self.tikhonov_regularized_solution(A, b, optimal_lambda)
        }


def demonstrate_pseudoinverse_methods():
    """의사역행렬 계산 방법들의 시연"""
    print("=== 의사역행렬 계산 방법 비교 ===\n")
    
    calculator = PseudoinverseCalculator()
    verifier = PseudoinverseVerifier()
    
    # 테스트 행렬들
    test_matrices = {
        'full_rank_tall': np.random.randn(8, 5),
        'full_rank_wide': np.random.randn(5, 8),
        'rank_deficient': np.array([[1, 2, 3], [2, 4, 6], [1, 1, 1], [3, 3, 3]]),
        'nearly_singular': np.array([[1, 1], [1, 1.0001]])
    }
    
    methods = ['svd', 'qr', 'normal', 'iterative']
    
    for matrix_name, A in test_matrices.items():
        print(f"\n--- {matrix_name.upper()} 행렬 ({A.shape}) ---")
        print(f"실제 계수: {np.linalg.matrix_rank(A)}")
        
        results = {}
        
        for method in methods:
            try:
                if method == 'svd':
                    A_pinv, info = calculator.svd_pseudoinverse(A)
                elif method == 'qr':
                    A_pinv, info = calculator.qr_pseudoinverse(A)
                elif method == 'normal':
                    A_pinv, info = calculator.normal_equation_pseudoinverse(A)
                elif method == 'iterative':
                    A_pinv, info = calculator.iterative_pseudoinverse(A)
                
                # 무어-펜로즈 조건 검증
                verification = verifier.verify_moore_penrose_conditions(A, A_pinv)
                
                results[method] = {
                    'pseudoinverse': A_pinv,
                    'info': info,
                    'verification': verification
                }
                
                print(f"\n{method.upper()} 방법:")
                print(f"  계산 시간: {info['computation_time']:.6f}초")
                if 'condition_number' in info:
                    print(f"  조건수: {info['condition_number']:.2e}")
                print(f"  MP 조건 만족: {verification['all_satisfied']}")
                print(f"  최대 오차: {verification['max_error']:.2e}")
                
            except Exception as e:
                print(f"\n{method.upper()} 방법: 실패 - {e}")
    
    return results


def demonstrate_least_squares_applications():
    """최소제곱 문제 응용 시연"""
    print("\n\n=== 최소제곱 문제 응용 ===\n")
    
    solver = LeastSquaresSolver()
    
    # 과결정 시스템 생성
    np.random.seed(42)
    m, n = 20, 5
    A_true = np.random.randn(m, n)
    x_true = np.random.randn(n)
    noise = 0.1 * np.random.randn(m)
    b = A_true @ x_true + noise
    
    print(f"과결정 시스템: {A_true.shape}")
    print(f"실제 해: {x_true}")
    print(f"노이즈 수준: {np.linalg.norm(noise):.4f}")
    
    # 여러 방법으로 해결
    results = solver.compare_methods(A_true, b)
    
    print("\n방법별 결과:")
    for method, result in results.items():
        if 'error' not in result:
            x_estimated = result['solution']
            error = np.linalg.norm(x_estimated - x_true)
            print(f"\n{method.upper()}:")
            print(f"  추정 해: {x_estimated}")
            print(f"  참값 오차: {error:.6f}")
            print(f"  잔차 노름: {result['residual_norm']:.6f}")
            print(f"  해 노름: {result['solution_norm']:.6f}")
        else:
            print(f"\n{method.upper()}: {result['error']}")


def demonstrate_regularization():
    """정규화 방법 시연"""
    print("\n\n=== 정규화 방법 시연 ===\n")
    
    regularizer = RegularizedPseudoinverse()
    
    # 잘못 조건화된 문제 생성
    np.random.seed(123)
    n = 10
    A = np.random.randn(n, n)
    # 조건수를 크게 만들기
    U, s, VT = linalg.svd(A)
    s_modified = np.logspace(0, -6, n)  # 큰 조건수
    A_ill = U @ np.diag(s_modified) @ VT
    
    x_true = np.random.randn(n)
    b_clean = A_ill @ x_true
    noise = 0.01 * np.random.randn(n)
    b_noisy = b_clean + noise
    
    print(f"조건수: {np.linalg.cond(A_ill):.2e}")
    print(f"실제 해: {x_true}")
    
    # 정규화 없는 해
    A_pinv, _ = PseudoinverseCalculator().svd_pseudoinverse(A_ill)
    x_no_reg = A_pinv @ b_noisy
    error_no_reg = np.linalg.norm(x_no_reg - x_true)
    
    print(f"\n정규화 없는 해:")
    print(f"  오차: {error_no_reg:.6f}")
    print(f"  해: {x_no_reg}")
    
    # L-curve 분석
    lambda_range = np.logspace(-8, 2, 50)
    l_curve_result = regularizer.l_curve_analysis(A_ill, b_noisy, lambda_range)
    
    optimal_lambda = l_curve_result['optimal_lambda']
    optimal_solution = l_curve_result['optimal_solution']['solution']
    error_reg = np.linalg.norm(optimal_solution - x_true)
    
    print(f"\nL-curve 분석 결과:")
    print(f"  최적 λ: {optimal_lambda:.2e}")
    print(f"  정규화된 해: {optimal_solution}")
    print(f"  오차: {error_reg:.6f}")
    
    # L-curve 시각화
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.loglog(l_curve_result['residual_norms'], l_curve_result['solution_norms'], 'b-o', markersize=3)
    plt.xlabel('Residual Norm ||Ax - b||')
    plt.ylabel('Solution Norm ||x||')
    plt.title('L-curve')
    plt.grid(True)
    
    # 최적점 표시
    opt_idx = np.where(lambda_range == optimal_lambda)[0][0]
    plt.loglog(l_curve_result['residual_norms'][opt_idx], 
              l_curve_result['solution_norms'][opt_idx], 'ro', markersize=8, label=f'Optimal λ={optimal_lambda:.2e}')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.semilogx(lambda_range, l_curve_result['residual_norms'], 'b-', label='Residual Norm')
    plt.semilogx(lambda_range, l_curve_result['solution_norms'], 'r-', label='Solution Norm')
    plt.axvline(optimal_lambda, color='g', linestyle='--', label='Optimal λ')
    plt.xlabel('Regularization Parameter λ')
    plt.ylabel('Norm')
    plt.title('Regularization Parameter Selection')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    return l_curve_result


def performance_benchmark():
    """성능 벤치마크"""
    print("\n\n=== 성능 벤치마크 ===\n")
    
    calculator = PseudoinverseCalculator()
    
    matrix_sizes = [(50, 30), (100, 60), (200, 100), (500, 200)]
    methods = ['svd', 'qr', 'normal']
    
    benchmark_results = {}
    
    for size in matrix_sizes:
        m, n = size
        print(f"\n행렬 크기: {m} × {n}")
        
        # 랜덤 full rank 행렬 생성
        np.random.seed(42)
        A = np.random.randn(m, n)
        
        size_results = {}
        
        for method in methods:
            times = []
            
            # 여러 번 실행하여 평균 시간 측정
            for _ in range(5):
                start_time = time.time()
                
                try:
                    if method == 'svd':
                        _, info = calculator.svd_pseudoinverse(A)
                    elif method == 'qr':
                        _, info = calculator.qr_pseudoinverse(A)
                    elif method == 'normal':
                        _, info = calculator.normal_equation_pseudoinverse(A)
                    
                    times.append(time.time() - start_time)
                except:
                    times.append(np.nan)
            
            avg_time = np.nanmean(times)
            std_time = np.nanstd(times)
            
            size_results[method] = {
                'avg_time': avg_time,
                'std_time': std_time
            }
            
            print(f"  {method.upper()}: {avg_time:.6f} ± {std_time:.6f} 초")
        
        benchmark_results[size] = size_results
    
    return benchmark_results


def numerical_stability_analysis():
    """수치적 안정성 분석"""
    print("\n\n=== 수치적 안정성 분석 ===\n")
    
    calculator = PseudoinverseCalculator()
    verifier = PseudoinverseVerifier()
    
    # 다양한 조건수의 행렬 테스트
    condition_numbers = np.logspace(1, 12, 10)
    
    stability_results = {
        'condition_numbers': condition_numbers,
        'svd_errors': [],
        'qr_errors': [],
        'normal_errors': []
    }
    
    for cond_num in condition_numbers:
        print(f"\n조건수: {cond_num:.2e}")
        
        # 주어진 조건수를 가진 행렬 생성
        n = 10
        U = linalg.orth(np.random.randn(n, n))
        s = np.logspace(0, -np.log10(cond_num), n)
        V = linalg.orth(np.random.randn(n, n))
        A = U @ np.diag(s) @ V.T
        
        actual_cond = np.linalg.cond(A)
        
        methods = ['svd', 'qr', 'normal']
        for method in methods:
            try:
                if method == 'svd':
                    A_pinv, _ = calculator.svd_pseudoinverse(A)
                elif method == 'qr':
                    A_pinv, _ = calculator.qr_pseudoinverse(A)
                elif method == 'normal':
                    A_pinv, _ = calculator.normal_equation_pseudoinverse(A)
                
                # 무어-펜로즈 조건 검증
                verification = verifier.verify_moore_penrose_conditions(A, A_pinv)
                error = verification['max_error']
                
                stability_results[f'{method}_errors'].append(error)
                print(f"  {method.upper()}: {error:.2e}")
                
            except Exception as e:
                stability_results[f'{method}_errors'].append(np.nan)
                print(f"  {method.upper()}: 실패 - {str(e)[:50]}")
    
    # 결과 시각화
    plt.figure(figsize=(10, 6))
    
    for method in ['svd', 'qr', 'normal']:
        errors = stability_results[f'{method}_errors']
        valid_errors = [e for e in errors if not np.isnan(e)]
        valid_conds = [condition_numbers[i] for i, e in enumerate(errors) if not np.isnan(e)]
        
        if valid_errors:
            plt.loglog(valid_conds, valid_errors, 'o-', label=method.upper(), linewidth=2, markersize=6)
    
    plt.xlabel('Condition Number')
    plt.ylabel('Maximum Moore-Penrose Error')
    plt.title('Numerical Stability Analysis')
    plt.legend()
    plt.grid(True)
    plt.show()
    
    return stability_results


if __name__ == "__main__":
    # 모든 시연 실행
    print("Day 45: 의사역행렬과 무어-펜로즈 역행렬 구현")
    print("="*60)
    
    # 1. 기본 방법들 비교
    basic_results = demonstrate_pseudoinverse_methods()
    
    # 2. 최소제곱 응용
    ls_results = demonstrate_least_squares_applications()
    
    # 3. 정규화 방법
    reg_results = demonstrate_regularization()
    
    # 4. 성능 벤치마크
    perf_results = performance_benchmark()
    
    # 5. 수치적 안정성 분석
    stability_results = numerical_stability_analysis()
    
    print("\n\n=== 구현 완료 ===")
    print("의사역행렬의 다양한 계산 방법과 응용을 성공적으로 구현했습니다.")
    print("- SVD 기반 방법: 가장 안정하고 일반적")
    print("- QR 기반 방법: full rank일 때 효율적")
    print("- 정규방정식 방법: 간단하지만 조건수에 민감")
    print("- 반복적 방법: 대규모 희소행렬에 유용")
    print("- 정규화 방법: 잘못 조건화된 문제에서 필수")