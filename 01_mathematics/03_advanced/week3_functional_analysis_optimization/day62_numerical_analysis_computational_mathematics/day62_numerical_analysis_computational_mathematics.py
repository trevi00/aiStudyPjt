#!/usr/bin/env python3
"""
Day 62: 수치해석학과 계산수학 (Numerical Analysis and Computational Mathematics)
현대 계산수학의 핵심 알고리즘과 방법론 구현

주요 내용:
1. 수치 선형대수: LU, QR, SVD 분해
2. 비선형 방정식 해법: Newton-Raphson, quasi-Newton
3. 수치적분과 수치미분
4. ODE/PDE 수치해법
5. 고유값 문제: 거듭제곱법, QR 알고리즘
6. 최적화 알고리즘: 경사하강, 켤레경사, BFGS
7. 몬테카를로 방법과 확률적 알고리즘
8. 고속 변환: FFT, 웨이블릿
9. 오차 분석과 적응적 방법
"""

import numpy as np
import scipy as sp
from scipy import linalg, sparse, optimize, integrate, fft, interpolate, special
from scipy.sparse import csc_matrix, csr_matrix
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Callable, Optional, Union, Any
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyBboxPatch
import seaborn as sns
from dataclasses import dataclass
import time
import warnings
warnings.filterwarnings('ignore')

# 설정
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class NumericalLinearAlgebra:
    """수치 선형대수 클래스"""
    
    @staticmethod
    def lu_decomposition_with_pivoting(A: np.ndarray) -> Dict:
        """부분 피벗팅을 사용한 LU 분해"""
        n = A.shape[0]
        if A.shape[0] != A.shape[1]:
            return {'error': '정사각 행렬이 아닙니다'}
        
        # scipy를 사용한 LU 분해
        P, L, U = linalg.lu(A)
        
        # 수동 구현으로 검증
        A_copy = A.copy()
        perm_vector = list(range(n))
        
        for k in range(n-1):
            # 피벗 선택 (최대 절댓값)
            pivot_row = k + np.argmax(np.abs(A_copy[k:, k]))
            
            if pivot_row != k:
                # 행 교환
                A_copy[[k, pivot_row]] = A_copy[[pivot_row, k]]
                perm_vector[k], perm_vector[pivot_row] = perm_vector[pivot_row], perm_vector[k]
            
            # 소거
            for i in range(k+1, n):
                if abs(A_copy[k, k]) > 1e-14:
                    multiplier = A_copy[i, k] / A_copy[k, k]
                    A_copy[i, k] = multiplier
                    A_copy[i, k+1:] -= multiplier * A_copy[k, k+1:]
        
        # 검증: PA = LU
        reconstruction_error = np.linalg.norm(P @ A - L @ U)
        
        return {
            'P': P, 'L': L, 'U': U,
            'permutation_vector': perm_vector,
            'reconstruction_error': reconstruction_error,
            'determinant': np.prod(np.diag(U)) * linalg.det(P),
            'condition_number': np.linalg.cond(A)
        }
    
    @staticmethod
    def qr_decomposition_householder(A: np.ndarray) -> Dict:
        """하우스홀더 반사를 사용한 QR 분해"""
        m, n = A.shape
        Q = np.eye(m)
        R = A.copy()
        
        householder_vectors = []
        
        for k in range(min(m-1, n)):
            # k번째 열의 k행 이하 부분
            x = R[k:, k]
            
            if np.linalg.norm(x) < 1e-14:
                continue
                
            # 하우스홀더 벡터 계산
            e1 = np.zeros_like(x)
            e1[0] = 1
            
            alpha = -np.sign(x[0]) * np.linalg.norm(x)
            v = x - alpha * e1
            v = v / np.linalg.norm(v) if np.linalg.norm(v) > 1e-14 else v
            
            householder_vectors.append(v)
            
            # 하우스홀더 반사 적용
            H = np.eye(len(v)) - 2 * np.outer(v, v)
            
            # R의 부분행렬에 적용
            R[k:, k:] = H @ R[k:, k:]
            
            # Q 업데이트
            Q_k = np.eye(m)
            Q_k[k:, k:] = H
            Q = Q @ Q_k
        
        # 검증
        reconstruction_error = np.linalg.norm(A - Q @ R)
        orthogonality_error = np.linalg.norm(Q.T @ Q - np.eye(m))
        
        return {
            'Q': Q, 'R': R,
            'householder_vectors': householder_vectors,
            'reconstruction_error': reconstruction_error,
            'orthogonality_error': orthogonality_error
        }
    
    @staticmethod
    def svd_analysis(A: np.ndarray, rank_tolerance: float = 1e-12) -> Dict:
        """특이값 분해와 분석"""
        U, sigma, Vt = linalg.svd(A, full_matrices=False)
        
        # 수치적 계수 계산
        effective_rank = np.sum(sigma > rank_tolerance * sigma[0])
        condition_number = sigma[0] / sigma[-1] if sigma[-1] > rank_tolerance else np.inf
        
        # 최적 저계수 근사
        def low_rank_approximation(k: int) -> Dict:
            if k > len(sigma):
                k = len(sigma)
            
            U_k = U[:, :k]
            sigma_k = sigma[:k]
            Vt_k = Vt[:k, :]
            
            A_k = U_k @ np.diag(sigma_k) @ Vt_k
            approximation_error = np.linalg.norm(A - A_k, ord='fro')
            
            return {
                'approximation': A_k,
                'error': approximation_error,
                'compression_ratio': k / (A.shape[0] * A.shape[1])
            }
        
        return {
            'U': U, 'sigma': sigma, 'Vt': Vt,
            'effective_rank': effective_rank,
            'condition_number': condition_number,
            'frobenius_norm': np.linalg.norm(A, ord='fro'),
            'nuclear_norm': np.sum(sigma),
            'spectral_norm': sigma[0],
            'low_rank_approximation': low_rank_approximation
        }

class NonlinearEquationSolver:
    """비선형 방정식 해법 클래스"""
    
    @staticmethod
    def newton_raphson(func: Callable, jacobian: Callable, x0: np.ndarray,
                      max_iterations: int = 100, tolerance: float = 1e-12) -> Dict:
        """뉴턴-랩슨 방법"""
        x = x0.copy()
        iterations = []
        
        for i in range(max_iterations):
            f_val = func(x)
            f_norm = np.linalg.norm(f_val)
            
            iterations.append({
                'iteration': i,
                'x': x.copy(),
                'f_norm': f_norm,
                'residual': f_val.copy()
            })
            
            if f_norm < tolerance:
                return {
                    'solution': x,
                    'converged': True,
                    'iterations': i + 1,
                    'final_residual': f_norm,
                    'iteration_history': iterations,
                    'convergence_order': 'quadratic'
                }
            
            # 야코비안 계산 및 뉴턴 스텝
            try:
                J = jacobian(x)
                if np.linalg.cond(J) > 1e12:
                    return {
                        'solution': x,
                        'converged': False,
                        'error': '야코비안이 특이에 가깝습니다',
                        'condition_number': np.linalg.cond(J)
                    }
                
                delta_x = linalg.solve(J, -f_val)
                x = x + delta_x
                
            except linalg.LinAlgError:
                return {
                    'solution': x,
                    'converged': False,
                    'error': '야코비안이 특이합니다',
                    'iterations': i + 1
                }
        
        return {
            'solution': x,
            'converged': False,
            'iterations': max_iterations,
            'final_residual': np.linalg.norm(func(x)),
            'iteration_history': iterations[-10:]  # 마지막 10개만
        }
    
    @staticmethod
    def bfgs_optimization(objective: Callable, gradient: Callable, x0: np.ndarray,
                         max_iterations: int = 100, tolerance: float = 1e-8) -> Dict:
        """BFGS 준뉴턴 최적화"""
        x = x0.copy()
        n = len(x0)
        B = np.eye(n)  # 초기 헤시안 근사
        
        iterations = []
        
        for i in range(max_iterations):
            g = gradient(x)
            g_norm = np.linalg.norm(g)
            
            iterations.append({
                'iteration': i,
                'x': x.copy(),
                'objective': objective(x),
                'gradient_norm': g_norm
            })
            
            if g_norm < tolerance:
                return {
                    'solution': x,
                    'converged': True,
                    'iterations': i + 1,
                    'final_gradient_norm': g_norm,
                    'final_objective': objective(x),
                    'iteration_history': iterations
                }
            
            # BFGS 방향 계산
            try:
                p = -linalg.solve(B, g)
            except linalg.LinAlgError:
                p = -g  # 최급강하로 fallback
            
            # 선탐색 (간단한 backtracking)
            alpha = 1.0
            c1 = 1e-4  # Armijo 상수
            
            while (objective(x + alpha * p) > 
                   objective(x) + c1 * alpha * np.dot(g, p)) and alpha > 1e-8:
                alpha *= 0.5
            
            # 업데이트
            s = alpha * p
            x_new = x + s
            g_new = gradient(x_new)
            y = g_new - g
            
            # BFGS 헤시안 업데이트
            if np.dot(s, y) > 1e-12:  # 곡률 조건
                Bs = B @ s
                B = B + np.outer(y, y) / np.dot(y, s) - np.outer(Bs, Bs) / np.dot(s, Bs)
            
            x = x_new
        
        return {
            'solution': x,
            'converged': False,
            'iterations': max_iterations,
            'final_gradient_norm': np.linalg.norm(gradient(x)),
            'final_objective': objective(x),
            'iteration_history': iterations[-10:]
        }

class NumericalIntegration:
    """수치적분 클래스"""
    
    @staticmethod
    def adaptive_simpson(func: Callable, a: float, b: float, 
                        tolerance: float = 1e-10, max_depth: int = 20) -> Dict:
        """적응적 심슨 적분"""
        def simpson_rule(f, x0, x2):
            x1 = (x0 + x2) / 2
            h = (x2 - x0) / 2
            return h/3 * (f(x0) + 4*f(x1) + f(x2))
        
        def adaptive_simpson_recursive(f, a, b, eps, whole, depth):
            c = (a + b) / 2
            left = simpson_rule(f, a, c)
            right = simpson_rule(f, c, b)
            delta = left + right - whole
            
            if depth > max_depth:
                return left + right, depth, 1
            
            if abs(delta) <= 15 * eps:  # 오차 허용
                return left + right + delta/15, depth, 1
            else:
                # 재귀적 세분
                left_result, left_depth, left_evals = adaptive_simpson_recursive(
                    f, a, c, eps/2, left, depth + 1)
                right_result, right_depth, right_evals = adaptive_simpson_recursive(
                    f, c, b, eps/2, right, depth + 1)
                
                return (left_result + right_result, 
                       max(left_depth, right_depth), 
                       left_evals + right_evals + 1)
        
        # 초기 심슨 적분
        initial_simpson = simpson_rule(func, a, b)
        
        # 적응적 적분 실행
        result, max_depth_reached, total_evaluations = adaptive_simpson_recursive(
            func, a, b, tolerance, initial_simpson, 0)
        
        # 검증을 위한 scipy 적분
        scipy_result, scipy_error = integrate.quad(func, a, b)
        
        return {
            'integral': result,
            'scipy_integral': scipy_result,
            'absolute_error': abs(result - scipy_result),
            'tolerance': tolerance,
            'max_depth_reached': max_depth_reached,
            'function_evaluations': total_evaluations,
            'efficiency': abs(result - scipy_result) / total_evaluations
        }
    
    @staticmethod
    def gauss_legendre_quadrature(func: Callable, a: float, b: float, 
                                 order: int = 5) -> Dict:
        """가우스-르장드르 구적법"""
        # scipy에서 제공하는 가우스-르장드르 점과 가중치
        nodes, weights = special.roots_legendre(order)
        
        # [a, b]로 변환
        nodes_transformed = 0.5 * (b - a) * nodes + 0.5 * (a + b)
        weights_transformed = 0.5 * (b - a) * weights
        
        # 구적공식 적용
        integral = sum(w * func(x) for w, x in zip(weights_transformed, nodes_transformed))
        
        # 오차 추정 (더 높은 차수와 비교)
        if order < 10:
            higher_nodes, higher_weights = special.roots_legendre(order + 2)
            higher_nodes_transformed = 0.5 * (b - a) * higher_nodes + 0.5 * (a + b)
            higher_weights_transformed = 0.5 * (b - a) * higher_weights
            higher_integral = sum(w * func(x) for w, x in zip(higher_weights_transformed, higher_nodes_transformed))
            error_estimate = abs(integral - higher_integral)
        else:
            error_estimate = None
        
        # 검증
        scipy_result, _ = integrate.quad(func, a, b)
        
        return {
            'integral': integral,
            'scipy_integral': scipy_result,
            'absolute_error': abs(integral - scipy_result),
            'nodes': nodes_transformed,
            'weights': weights_transformed,
            'order': order,
            'error_estimate': error_estimate,
            'function_evaluations': order
        }
    
    @staticmethod
    def monte_carlo_integration(func: Callable, domain: List[Tuple[float, float]], 
                               num_samples: int = 10000) -> Dict:
        """몬테카를로 적분"""
        dimension = len(domain)
        
        # 영역의 부피
        volume = np.prod([b - a for a, b in domain])
        
        # 균등분포에서 샘플링
        samples = np.random.uniform(
            low=[a for a, b in domain],
            high=[b for a, b in domain],
            size=(num_samples, dimension)
        )
        
        # 함수값 계산
        if dimension == 1:
            function_values = [func(x[0]) for x in samples]
        else:
            function_values = [func(x) for x in samples]
        
        # 몬테카를로 추정
        mean_value = np.mean(function_values)
        integral_estimate = volume * mean_value
        
        # 오차 추정 (표준편차 / √N)
        variance = np.var(function_values)
        standard_error = volume * np.sqrt(variance / num_samples)
        
        return {
            'integral': integral_estimate,
            'standard_error': standard_error,
            'confidence_interval_95': (
                integral_estimate - 1.96 * standard_error,
                integral_estimate + 1.96 * standard_error
            ),
            'samples_used': num_samples,
            'function_values': function_values,
            'volume': volume,
            'mean_function_value': mean_value
        }

class ODESolver:
    """상미분방정식 수치해법 클래스"""
    
    @staticmethod
    def runge_kutta_4(func: Callable, y0: np.ndarray, t_span: Tuple[float, float], 
                     num_points: int = 100) -> Dict:
        """4차 룽게-쿠타 방법"""
        t0, tf = t_span
        h = (tf - t0) / (num_points - 1)
        t_values = np.linspace(t0, tf, num_points)
        
        y_values = [y0.copy()]
        y = y0.copy()
        
        for i in range(num_points - 1):
            t = t_values[i]
            
            # 4차 룽게-쿠타 계수들
            k1 = func(t, y)
            k2 = func(t + h/2, y + h*k1/2)
            k3 = func(t + h/2, y + h*k2/2)
            k4 = func(t + h, y + h*k3)
            
            # 업데이트
            y = y + h/6 * (k1 + 2*k2 + 2*k3 + k4)
            y_values.append(y.copy())
        
        return {
            't_values': t_values,
            'y_values': np.array(y_values),
            'step_size': h,
            'method': 'RK4',
            'order': 4
        }
    
    @staticmethod
    def adams_bashforth_moulton(func: Callable, y0: np.ndarray, t_span: Tuple[float, float],
                               num_points: int = 100, order: int = 4) -> Dict:
        """Adams-Bashforth-Moulton 예측자-수정자 방법"""
        t0, tf = t_span
        h = (tf - t0) / (num_points - 1)
        t_values = np.linspace(t0, tf, num_points)
        
        # RK4로 초기값들 계산
        y_values = []
        f_values = []
        y = y0.copy()
        
        for i in range(order):
            y_values.append(y.copy())
            f_values.append(func(t_values[i], y))
            
            if i < order - 1:
                # RK4 스텝
                k1 = func(t_values[i], y)
                k2 = func(t_values[i] + h/2, y + h*k1/2)
                k3 = func(t_values[i] + h/2, y + h*k2/2)
                k4 = func(t_values[i] + h, y + h*k3)
                y = y + h/6 * (k1 + 2*k2 + 2*k3 + k4)
        
        # Adams 계수들 (4차까지)
        ab_coeffs = {
            1: [1],
            2: [3/2, -1/2],
            3: [23/12, -16/12, 5/12],
            4: [55/24, -59/24, 37/24, -9/24]
        }
        
        am_coeffs = {
            1: [1],
            2: [1/2, 1/2],
            3: [5/12, 8/12, -1/12],
            4: [9/24, 19/24, -5/24, 1/24]
        }
        
        # Adams-Bashforth-Moulton 스텝들
        for i in range(order, num_points):
            t = t_values[i]
            
            # 예측자 (Adams-Bashforth)
            predictor = y_values[-1].copy()
            for j in range(order):
                predictor += h * ab_coeffs[order][j] * f_values[-(j+1)]
            
            # 수정자 (Adams-Moulton)
            f_predictor = func(t, predictor)
            corrector = y_values[-1].copy() + h * am_coeffs[order][0] * f_predictor
            
            for j in range(1, order):
                corrector += h * am_coeffs[order][j] * f_values[-(j)]
            
            y_values.append(corrector)
            f_values.append(func(t, corrector))
            
            # 메모리 관리 (최근 order개만 유지)
            if len(f_values) > order:
                f_values.pop(0)
        
        return {
            't_values': t_values,
            'y_values': np.array(y_values),
            'step_size': h,
            'method': f'ABM{order}',
            'order': order
        }
    
    @staticmethod
    def stability_analysis(A: np.ndarray, dt: float) -> Dict:
        """선형 시스템의 안정성 분석"""
        eigenvals = linalg.eigvals(A)
        
        # A-안정성 영역
        stability_function_values = []
        for lam in eigenvals:
            z = lam * dt
            # 룽게-쿠타 4의 안정성 함수
            R = 1 + z + z**2/2 + z**3/6 + z**4/24
            stability_function_values.append(R)
        
        # 안정성 판정
        is_stable = all(abs(R) <= 1 for R in stability_function_values)
        
        return {
            'eigenvalues': eigenvals,
            'dt': dt,
            'lambda_dt_products': eigenvals * dt,
            'stability_function_values': stability_function_values,
            'is_stable': is_stable,
            'spectral_radius': max(abs(R) for R in stability_function_values),
            'stiffness_ratio': max(abs(eigenvals)) / min(abs(eigenvals)) if min(abs(eigenvals)) > 1e-12 else np.inf
        }

class EigenvalueSolver:
    """고유값 문제 해법 클래스"""
    
    @staticmethod
    def power_iteration(A: np.ndarray, max_iterations: int = 1000, 
                       tolerance: float = 1e-10) -> Dict:
        """거듭제곱법으로 최대 고유값 계산"""
        n = A.shape[0]
        v = np.random.randn(n)
        v = v / np.linalg.norm(v)
        
        iterations = []
        
        for i in range(max_iterations):
            # Av 계산
            Av = A @ v
            
            # Rayleigh 몫 (고유값 근사)
            eigenvalue = np.dot(v, Av)
            
            # 정규화
            v_new = Av / np.linalg.norm(Av)
            
            # 수렴 판정
            convergence_error = np.linalg.norm(v_new - v)
            iterations.append({
                'iteration': i,
                'eigenvalue_estimate': eigenvalue,
                'eigenvector': v.copy(),
                'convergence_error': convergence_error
            })
            
            if convergence_error < tolerance:
                # 검증
                true_eigenvals = linalg.eigvals(A)
                max_true_eigenval = max(true_eigenvals, key=abs)
                
                return {
                    'eigenvalue': eigenvalue,
                    'eigenvector': v_new,
                    'converged': True,
                    'iterations': i + 1,
                    'final_error': convergence_error,
                    'true_max_eigenvalue': max_true_eigenval,
                    'accuracy': abs(eigenvalue - max_true_eigenval),
                    'iteration_history': iterations[-10:]
                }
            
            v = v_new
        
        return {
            'eigenvalue': eigenvalue,
            'eigenvector': v,
            'converged': False,
            'iterations': max_iterations,
            'iteration_history': iterations[-10:]
        }
    
    @staticmethod
    def qr_algorithm(A: np.ndarray, max_iterations: int = 1000, 
                    tolerance: float = 1e-12) -> Dict:
        """QR 알고리즘으로 모든 고유값 계산"""
        A_k = A.copy()
        Q_total = np.eye(A.shape[0])
        
        iterations = []
        
        for i in range(max_iterations):
            # QR 분해
            Q, R = linalg.qr(A_k)
            
            # A_{k+1} = RQ
            A_k = R @ Q
            Q_total = Q_total @ Q
            
            # 수렴 확인 (하삼각 부분의 크기)
            n = A.shape[0]
            subdiagonal_norm = 0.0
            for j in range(n-1):
                subdiagonal_norm += abs(A_k[j+1, j])**2
            subdiagonal_norm = np.sqrt(subdiagonal_norm)
            
            iterations.append({
                'iteration': i,
                'matrix_state': A_k.copy(),
                'subdiagonal_norm': subdiagonal_norm,
                'diagonal_elements': np.diag(A_k).copy()
            })
            
            if subdiagonal_norm < tolerance:
                eigenvalues = np.diag(A_k)
                true_eigenvals = linalg.eigvals(A)
                
                # 정렬하여 비교
                computed_sorted = np.sort(eigenvalues)
                true_sorted = np.sort(true_eigenvals)
                accuracy = np.linalg.norm(computed_sorted - true_sorted)
                
                return {
                    'eigenvalues': eigenvalues,
                    'eigenvectors': Q_total,
                    'converged': True,
                    'iterations': i + 1,
                    'final_matrix': A_k,
                    'true_eigenvalues': true_eigenvals,
                    'accuracy': accuracy,
                    'iteration_history': iterations[-5:]
                }
        
        return {
            'eigenvalues': np.diag(A_k),
            'eigenvectors': Q_total,
            'converged': False,
            'iterations': max_iterations,
            'final_matrix': A_k,
            'iteration_history': iterations[-5:]
        }
    
    @staticmethod
    def lanczos_algorithm(A: np.ndarray, num_iterations: int = 20) -> Dict:
        """란체스 알고리즘 (대칭 행렬용)"""
        n = A.shape[0]
        
        # 초기 벡터
        v1 = np.random.randn(n)
        v1 = v1 / np.linalg.norm(v1)
        
        V = [v1]  # 란체스 벡터들
        alpha = []  # 삼대각 행렬의 대각원소
        beta = []   # 삼대각 행렬의 부대각원소
        
        v_prev = np.zeros(n)
        
        for k in range(num_iterations):
            v_curr = V[k]
            
            # w = Av_k
            w = A @ v_curr
            
            # α_k = v_k^T w
            alpha_k = np.dot(v_curr, w)
            alpha.append(alpha_k)
            
            # w = w - α_k v_k - β_{k-1} v_{k-1}
            w = w - alpha_k * v_curr
            if k > 0:
                w = w - beta[-1] * v_prev
            
            # β_{k+1} = ||w||
            beta_k = np.linalg.norm(w)
            beta.append(beta_k)
            
            if beta_k < 1e-14:  # 행운의 분해
                break
            
            # v_{k+1} = w / β_{k+1}
            v_next = w / beta_k
            V.append(v_next)
            v_prev = v_curr
        
        # 삼대각 행렬 구성
        m = len(alpha)
        T = np.zeros((m, m))
        for i in range(m):
            T[i, i] = alpha[i]
            if i < m - 1:
                T[i, i+1] = beta[i]
                T[i+1, i] = beta[i]
        
        # 삼대각 행렬의 고유값 (Ritz values)
        ritz_values = linalg.eigvals(T)
        
        # 진짜 고유값과 비교
        true_eigenvals = linalg.eigvals(A)
        
        return {
            'tridiagonal_matrix': T,
            'ritz_values': ritz_values,
            'lanczos_vectors': np.array(V).T,
            'alpha_coefficients': alpha,
            'beta_coefficients': beta,
            'true_eigenvalues': true_eigenvals,
            'largest_ritz_value': max(ritz_values),
            'largest_true_eigenvalue': max(true_eigenvals),
            'iterations': m
        }

class FastTransforms:
    """고속 변환 클래스"""
    
    @staticmethod
    def fft_analysis(signal: np.ndarray, sample_rate: float = 1.0) -> Dict:
        """고속 푸리에 변환 분석"""
        n = len(signal)
        
        # FFT 계산
        fft_result = fft.fft(signal)
        freqs = fft.fftfreq(n, d=1/sample_rate)
        
        # 주파수 스펙트럼
        magnitude = np.abs(fft_result)
        phase = np.angle(fft_result)
        power_spectrum = magnitude**2
        
        # 주요 주파수 성분
        peak_indices = []
        threshold = 0.1 * np.max(magnitude)
        for i in range(n//2):  # 양의 주파수만
            if magnitude[i] > threshold:
                peak_indices.append(i)
        
        dominant_frequencies = freqs[peak_indices]
        dominant_magnitudes = magnitude[peak_indices]
        
        # 역변환으로 검증
        reconstructed = fft.ifft(fft_result)
        reconstruction_error = np.linalg.norm(signal - reconstructed.real)
        
        return {
            'fft_coefficients': fft_result,
            'frequencies': freqs,
            'magnitude_spectrum': magnitude,
            'phase_spectrum': phase,
            'power_spectrum': power_spectrum,
            'dominant_frequencies': dominant_frequencies,
            'dominant_magnitudes': dominant_magnitudes,
            'reconstruction_error': reconstruction_error,
            'total_energy': np.sum(power_spectrum)
        }
    
    @staticmethod
    def wavelet_transform(signal: np.ndarray, wavelet: str = 'db4', 
                         levels: int = 4) -> Dict:
        """웨이블릿 변환 (사이파이 사용)"""
        try:
            import pywt
        except ImportError:
            # PyWavelets가 없으면 간단한 하르 웨이블릿 구현
            return FastTransforms._simple_haar_wavelet(signal, levels)
        
        # 웨이블릿 분해
        coeffs = pywt.wavedec(signal, wavelet, level=levels)
        
        # 계수들 분석
        level_energies = []
        level_details = []
        
        for i, coeff in enumerate(coeffs):
            energy = np.sum(coeff**2)
            level_energies.append(energy)
            level_details.append({
                'level': i,
                'length': len(coeff),
                'energy': energy,
                'max_coefficient': np.max(np.abs(coeff))
            })
        
        # 재구성
        reconstructed = pywt.waverec(coeffs, wavelet)
        
        # 압축 시뮬레이션 (작은 계수들 제거)
        coeffs_compressed = []
        total_coeffs = sum(len(c) for c in coeffs)
        threshold = 0.1 * np.std(signal)
        
        for coeff in coeffs:
            coeff_compressed = coeff.copy()
            coeff_compressed[np.abs(coeff_compressed) < threshold] = 0
            coeffs_compressed.append(coeff_compressed)
        
        compressed_signal = pywt.waverec(coeffs_compressed, wavelet)
        compression_ratio = sum(np.count_nonzero(c) for c in coeffs_compressed) / total_coeffs
        
        return {
            'wavelet_coefficients': coeffs,
            'level_details': level_details,
            'level_energies': level_energies,
            'reconstructed_signal': reconstructed,
            'reconstruction_error': np.linalg.norm(signal - reconstructed[:len(signal)]),
            'compressed_signal': compressed_signal,
            'compression_ratio': compression_ratio,
            'compression_error': np.linalg.norm(signal - compressed_signal[:len(signal)])
        }
    
    @staticmethod
    def _simple_haar_wavelet(signal: np.ndarray, levels: int) -> Dict:
        """간단한 하르 웨이블릿 구현"""
        n = len(signal)
        coeffs = [signal.copy()]
        
        current = signal.copy()
        
        for level in range(levels):
            if len(current) < 2:
                break
                
            # 하르 웨이블릿 변환 (간단한 평균과 차이)
            n_curr = len(current)
            n_half = n_curr // 2
            
            averages = np.zeros(n_half)
            differences = np.zeros(n_half)
            
            for i in range(n_half):
                averages[i] = (current[2*i] + current[2*i + 1]) / 2
                differences[i] = (current[2*i] - current[2*i + 1]) / 2
            
            coeffs.append(differences)
            current = averages
        
        coeffs[0] = current  # 마지막 평균들
        
        return {
            'wavelet_coefficients': coeffs,
            'levels': levels,
            'method': 'simple_haar'
        }

class ErrorAnalysis:
    """오차 분석 클래스"""
    
    @staticmethod
    def condition_number_analysis(matrix_generator: Callable, sizes: List[int]) -> Dict:
        """조건수 분석"""
        results = []
        
        for n in sizes:
            A = matrix_generator(n)
            
            # 다양한 조건수 계산
            cond_2 = np.linalg.cond(A, p=2)      # 2-노름 조건수
            cond_1 = np.linalg.cond(A, p=1)      # 1-노름 조건수
            cond_inf = np.linalg.cond(A, p=np.inf)  # ∞-노름 조건수
            cond_fro = np.linalg.cond(A, p='fro') # 프로베니우스 조건수
            
            # 고유값 기반 분석
            eigenvals = linalg.eigvals(A)
            spectral_radius = max(abs(val) for val in eigenvals)
            
            results.append({
                'size': n,
                'condition_number_2': cond_2,
                'condition_number_1': cond_1,
                'condition_number_inf': cond_inf,
                'condition_number_fro': cond_fro,
                'spectral_radius': spectral_radius,
                'eigenvalues': eigenvals
            })
        
        return {'results': results, 'sizes': sizes}
    
    @staticmethod
    def floating_point_error_analysis(operations: List[Callable], 
                                    test_values: List[float]) -> Dict:
        """부동소수점 오차 분석"""
        results = {}
        
        for i, op in enumerate(operations):
            op_name = op.__name__ if hasattr(op, '__name__') else f'operation_{i}'
            results[op_name] = []
            
            for x in test_values:
                try:
                    # 단정밀도 계산
                    x_single = np.float32(x)
                    result_single = float(op(x_single))
                    
                    # 배정밀도 계산
                    x_double = np.float64(x)
                    result_double = float(op(x_double))
                    
                    # 고정밀도 계산 (참값 근사)
                    result_extended = float(op(np.longdouble(x)))
                    
                    # 상대오차 계산
                    if abs(result_extended) > 1e-14:
                        relative_error_single = abs(result_single - result_extended) / abs(result_extended)
                        relative_error_double = abs(result_double - result_extended) / abs(result_extended)
                    else:
                        relative_error_single = abs(result_single - result_extended)
                        relative_error_double = abs(result_double - result_extended)
                    
                    results[op_name].append({
                        'input': x,
                        'single_precision': result_single,
                        'double_precision': result_double,
                        'extended_precision': result_extended,
                        'relative_error_single': relative_error_single,
                        'relative_error_double': relative_error_double
                    })
                    
                except Exception as e:
                    results[op_name].append({
                        'input': x,
                        'error': str(e)
                    })
        
        return results

class AdaptiveMethods:
    """적응적 방법 클래스"""
    
    @staticmethod
    def adaptive_ode_solver(func: Callable, y0: np.ndarray, t_span: Tuple[float, float],
                           rtol: float = 1e-6, atol: float = 1e-9, 
                           initial_step: float = 1e-3) -> Dict:
        """적응적 ODE 해법 (Runge-Kutta-Fehlberg 45)"""
        t0, tf = t_span
        t = t0
        y = y0.copy()
        
        solution_times = [t0]
        solution_values = [y0.copy()]
        step_sizes = []
        error_estimates = []
        
        h = initial_step
        
        # RKF45 계수들
        a = np.array([0, 1/4, 3/8, 12/13, 1, 1/2])
        b = np.array([
            [0, 0, 0, 0, 0, 0],
            [1/4, 0, 0, 0, 0, 0],
            [3/32, 9/32, 0, 0, 0, 0],
            [1932/2197, -7200/2197, 7296/2197, 0, 0, 0],
            [439/216, -8, 3680/513, -845/4104, 0, 0],
            [-8/27, 2, -3544/2565, 1859/4104, -11/40, 0]
        ])
        
        c4 = np.array([25/216, 0, 1408/2565, 2197/4104, -1/5, 0])  # 4차 공식
        c5 = np.array([16/135, 0, 6656/12825, 28561/56430, -9/50, 2/55])  # 5차 공식
        
        while t < tf:
            if t + h > tf:
                h = tf - t
            
            # RKF45 스텝
            k = np.zeros((6, len(y)))
            k[0] = func(t, y)
            
            for i in range(1, 6):
                y_temp = y.copy()
                for j in range(i):
                    y_temp += h * b[i, j] * k[j]
                k[i] = func(t + a[i] * h, y_temp)
            
            # 4차와 5차 근사
            y4 = y + h * sum(c4[i] * k[i] for i in range(6))
            y5 = y + h * sum(c5[i] * k[i] for i in range(6))
            
            # 오차 추정
            error = np.linalg.norm(y5 - y4)
            
            # 허용 오차 계산
            tolerance = atol + rtol * max(np.linalg.norm(y), np.linalg.norm(y5))
            
            if error <= tolerance:
                # 스텝 수락
                t += h
                y = y5.copy()
                solution_times.append(t)
                solution_values.append(y.copy())
                step_sizes.append(h)
                error_estimates.append(error)
                
                # 다음 스텝 크기 조정
                if error > 0:
                    h_new = h * min(2.0, max(0.5, 0.9 * (tolerance / error)**(1/5)))
                else:
                    h_new = h * 2.0
                h = min(h_new, tf - t)
            else:
                # 스텝 거부, 스텝 크기 감소
                h = h * max(0.1, 0.9 * (tolerance / error)**(1/4))
        
        return {
            't_values': np.array(solution_times),
            'y_values': np.array(solution_values),
            'step_sizes': step_sizes,
            'error_estimates': error_estimates,
            'adaptive_steps': len(step_sizes),
            'method': 'RKF45'
        }
    
    @staticmethod
    def richardson_extrapolation(func: Callable, h_values: List[float], 
                               order: int = 2) -> Dict:
        """리차드슨 외삽법"""
        results = []
        
        # 각 스텝 크기에서 계산
        for h in h_values:
            result = func(h)
            results.append(result)
        
        # 외삽법 적용
        # I = I(h) + c₂h² + c₄h⁴ + ...
        extrapolated_values = []
        
        for i in range(len(h_values) - 1):
            h1, h2 = h_values[i], h_values[i+1]
            I1, I2 = results[i], results[i+1]
            
            # 2차 외삽: I ≈ (2^p I(h/2) - I(h)) / (2^p - 1)
            ratio = h1 / h2
            extrapolated = (ratio**order * I2 - I1) / (ratio**order - 1)
            extrapolated_values.append(extrapolated)
        
        # 오차 추정
        if len(extrapolated_values) >= 2:
            error_estimate = abs(extrapolated_values[-1] - extrapolated_values[-2])
        else:
            error_estimate = abs(results[-1] - results[-2]) if len(results) >= 2 else 0
        
        return {
            'h_values': h_values,
            'function_values': results,
            'extrapolated_values': extrapolated_values,
            'best_estimate': extrapolated_values[-1] if extrapolated_values else results[-1],
            'error_estimate': error_estimate,
            'order': order
        }

class HighPerformanceComputing:
    """고성능 컴퓨팅 시뮬레이션 클래스"""
    
    @staticmethod
    def parallel_matrix_multiplication_simulation(A: np.ndarray, B: np.ndarray, 
                                                 num_processes: int = 4) -> Dict:
        """병렬 행렬곱 시뮬레이션"""
        m, k = A.shape
        k2, n = B.shape
        
        if k != k2:
            return {'error': '행렬 차원이 맞지 않습니다'}
        
        # 직렬 계산 시간 측정
        start_time = time.time()
        C_serial = A @ B
        serial_time = time.time() - start_time
        
        # 병렬 시뮬레이션 (블록 분할)
        block_size = max(1, m // num_processes)
        
        start_time = time.time()
        C_parallel = np.zeros((m, n))
        
        # 프로세스별 작업 시뮬레이션
        processing_times = []
        
        for p in range(num_processes):
            start_row = p * block_size
            end_row = min((p + 1) * block_size, m)
            
            if start_row < m:
                process_start = time.time()
                C_parallel[start_row:end_row, :] = A[start_row:end_row, :] @ B
                process_time = time.time() - process_start
                processing_times.append(process_time)
        
        parallel_time = max(processing_times) if processing_times else 0  # 병목시간
        
        # 검증
        verification_error = np.linalg.norm(C_serial - C_parallel)
        
        return {
            'serial_result': C_serial,
            'parallel_result': C_parallel,
            'serial_time': serial_time,
            'parallel_time': parallel_time,
            'speedup': serial_time / parallel_time if parallel_time > 0 else 0,
            'efficiency': (serial_time / parallel_time) / num_processes if parallel_time > 0 else 0,
            'verification_error': verification_error,
            'num_processes': num_processes,
            'processing_times': processing_times
        }
    
    @staticmethod
    def cache_optimization_analysis(matrix_sizes: List[int], 
                                  block_sizes: List[int]) -> Dict:
        """캐시 최적화 분석"""
        results = []
        
        for n in matrix_sizes:
            size_results = {'matrix_size': n, 'block_results': []}
            
            # 테스트 행렬 생성
            A = np.random.randn(n, n)
            B = np.random.randn(n, n)
            
            for block_size in block_sizes:
                if block_size > n:
                    continue
                
                # 블록 행렬곱 시뮬레이션
                start_time = time.time()
                C = np.zeros((n, n))
                
                cache_misses = 0  # 캐시 미스 시뮬레이션
                
                for i in range(0, n, block_size):
                    for j in range(0, n, block_size):
                        for k in range(0, n, block_size):
                            # 블록 경계 계산
                            i_end = min(i + block_size, n)
                            j_end = min(j + block_size, n)
                            k_end = min(k + block_size, n)
                            
                            # 블록 곱셈
                            A_block = A[i:i_end, k:k_end]
                            B_block = B[k:k_end, j:j_end]
                            C[i:i_end, j:j_end] += A_block @ B_block
                            
                            # 캐시 미스 추정 (단순 모델)
                            block_elements = (i_end - i) * (k_end - k) + (k_end - k) * (j_end - j)
                            cache_misses += block_elements
                
                elapsed_time = time.time() - start_time
                
                size_results['block_results'].append({
                    'block_size': block_size,
                    'execution_time': elapsed_time,
                    'estimated_cache_misses': cache_misses,
                    'cache_efficiency': 1.0 / (1.0 + cache_misses / (n**3))
                })
            
            results.append(size_results)
        
        return {'analysis_results': results}

class ComputationalMathematicsVisualizer:
    """계산수학 시각화 클래스"""
    
    def __init__(self):
        self.fig_size = (16, 12)
        
    def plot_numerical_methods_comparison(self, comparison_data: Dict) -> plt.Figure:
        """수치방법들의 비교 시각화"""
        fig, axes = plt.subplots(2, 3, figsize=self.fig_size)
        
        # 1. 조건수 vs 행렬 크기
        if 'condition_analysis' in comparison_data:
            cond_data = comparison_data['condition_analysis']
            sizes = [result['size'] for result in cond_data['results']]
            cond_numbers = [result['condition_number_2'] for result in cond_data['results']]
            
            axes[0, 0].loglog(sizes, cond_numbers, 'bo-', markersize=6)
            axes[0, 0].set_xlabel('Matrix Size')
            axes[0, 0].set_ylabel('Condition Number')
            axes[0, 0].set_title('Condition Number vs Matrix Size')
            axes[0, 0].grid(True, alpha=0.3)
        
        # 2. 고유값 수렴성
        if 'eigenvalue_convergence' in comparison_data:
            eig_data = comparison_data['eigenvalue_convergence']
            iterations = [data['iteration'] for data in eig_data['iteration_history']]
            errors = [data['convergence_error'] for data in eig_data['iteration_history']]
            
            axes[0, 1].semilogy(iterations, errors, 'ro-', markersize=4)
            axes[0, 1].set_xlabel('Iteration')
            axes[0, 1].set_ylabel('Convergence Error')
            axes[0, 1].set_title('Power Iteration Convergence')
            axes[0, 1].grid(True, alpha=0.3)
        
        # 3. 적분 방법 비교
        if 'integration_comparison' in comparison_data:
            int_data = comparison_data['integration_comparison']
            methods = list(int_data.keys())
            errors = [int_data[method].get('absolute_error', 0) for method in methods]
            evaluations = [int_data[method].get('function_evaluations', 0) for method in methods]
            
            for i, (method, error, evals) in enumerate(zip(methods, errors, evaluations)):
                axes[0, 2].scatter(evals, error, s=100, label=method, alpha=0.7)
            
            axes[0, 2].set_xlabel('Function Evaluations')
            axes[0, 2].set_ylabel('Absolute Error')
            axes[0, 2].set_title('Integration Methods: Accuracy vs Cost')
            axes[0, 2].set_yscale('log')
            axes[0, 2].legend()
            axes[0, 2].grid(True, alpha=0.3)
        
        # 4. FFT 주파수 스펙트럼
        if 'fft_analysis' in comparison_data:
            fft_data = comparison_data['fft_analysis']
            freqs = fft_data['frequencies']
            magnitude = fft_data['magnitude_spectrum']
            
            # 양의 주파수만 플롯
            positive_mask = freqs >= 0
            axes[1, 0].plot(freqs[positive_mask], magnitude[positive_mask], 'b-', linewidth=2)
            axes[1, 0].set_xlabel('Frequency')
            axes[1, 0].set_ylabel('Magnitude')
            axes[1, 0].set_title('FFT Magnitude Spectrum')
            axes[1, 0].set_yscale('log')
            axes[1, 0].grid(True, alpha=0.3)
        
        # 5. 최적화 수렴성
        if 'optimization_comparison' in comparison_data:
            opt_data = comparison_data['optimization_comparison']
            
            for method_name, method_data in opt_data.items():
                if 'iteration_history' in method_data:
                    iterations = [data['iteration'] for data in method_data['iteration_history']]
                    objectives = [data.get('objective', data.get('f_norm', 0)) 
                                for data in method_data['iteration_history']]
                    axes[1, 1].semilogy(iterations, objectives, 'o-', 
                                       label=method_name, markersize=4)
            
            axes[1, 1].set_xlabel('Iteration')
            axes[1, 1].set_ylabel('Objective Function / Residual')
            axes[1, 1].set_title('Optimization Methods Convergence')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        # 6. 병렬 성능
        if 'parallel_performance' in comparison_data:
            par_data = comparison_data['parallel_performance']
            num_processes = [data['num_processes'] for data in par_data]
            speedups = [data['speedup'] for data in par_data]
            efficiencies = [data['efficiency'] for data in par_data]
            
            axes[1, 2].plot(num_processes, speedups, 'go-', label='Speedup', markersize=6)
            axes[1, 2].plot(num_processes, num_processes, 'k--', label='Ideal', alpha=0.5)
            
            ax2 = axes[1, 2].twinx()
            ax2.plot(num_processes, efficiencies, 'ro-', label='Efficiency', markersize=6)
            
            axes[1, 2].set_xlabel('Number of Processes')
            axes[1, 2].set_ylabel('Speedup', color='green')
            ax2.set_ylabel('Efficiency', color='red')
            axes[1, 2].set_title('Parallel Performance Analysis')
            axes[1, 2].legend(loc='upper left')
            ax2.legend(loc='upper right')
            axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_error_propagation(self, error_data: Dict) -> plt.Figure:
        """오차 전파 시각화"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # 부동소수점 오차
        if 'floating_point_errors' in error_data:
            fp_data = error_data['floating_point_errors']
            
            for op_name, op_results in fp_data.items():
                inputs = [result['input'] for result in op_results if 'error' not in result]
                single_errors = [result['relative_error_single'] for result in op_results if 'error' not in result]
                double_errors = [result['relative_error_double'] for result in op_results if 'error' not in result]
                
                axes[0, 0].loglog(inputs, single_errors, 'o-', label=f'{op_name} (single)', alpha=0.7)
                axes[0, 0].loglog(inputs, double_errors, 's-', label=f'{op_name} (double)', alpha=0.7)
            
            axes[0, 0].set_xlabel('Input Value')
            axes[0, 0].set_ylabel('Relative Error')
            axes[0, 0].set_title('Floating Point Error Analysis')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
        
        # 적응적 스텝 크기
        if 'adaptive_steps' in error_data:
            adapt_data = error_data['adaptive_steps']
            t_values = adapt_data['t_values']
            step_sizes = adapt_data['step_sizes']
            
            # 시간에 따른 스텝 크기
            axes[0, 1].plot(t_values[1:], step_sizes, 'g-', linewidth=2)
            axes[0, 1].set_xlabel('Time')
            axes[0, 1].set_ylabel('Step Size')
            axes[0, 1].set_title('Adaptive Step Size Control')
            axes[0, 1].set_yscale('log')
            axes[0, 1].grid(True, alpha=0.3)
        
        # 리차드슨 외삽 수렴성
        if 'richardson_data' in error_data:
            rich_data = error_data['richardson_data']
            h_values = rich_data['h_values']
            func_values = rich_data['function_values']
            extrap_values = rich_data['extrapolated_values']
            
            axes[1, 0].loglog(h_values, np.abs(func_values), 'bo-', label='Original')
            if extrap_values:
                axes[1, 0].loglog(h_values[1:], np.abs(extrap_values), 'ro-', label='Extrapolated')
            
            axes[1, 0].set_xlabel('Step Size h')
            axes[1, 0].set_ylabel('|Error|')
            axes[1, 0].set_title('Richardson Extrapolation')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # 스펙트럼 분포
        if 'spectrum_analysis' in error_data:
            spec_data = error_data['spectrum_analysis']
            eigenvals = spec_data['eigenvalues']
            
            axes[1, 1].scatter(np.real(eigenvals), np.imag(eigenvals), 
                             c=np.abs(eigenvals), cmap='viridis', s=50)
            axes[1, 1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
            axes[1, 1].axvline(x=0, color='k', linestyle='--', alpha=0.5)
            axes[1, 1].set_xlabel('Real Part')
            axes[1, 1].set_ylabel('Imaginary Part')
            axes[1, 1].set_title('Eigenvalue Distribution')
            
            # 원점 중심 원 (안정성 영역)
            circle = Circle((0, 0), 1, fill=False, linestyle='--', color='red', alpha=0.5)
            axes[1, 1].add_patch(circle)
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig

# 종합적인 수치해석학 시연
def demonstrate_computational_mathematics():
    """계산수학 종합 시연"""
    print("=== Day 62: 수치해석학과 계산수학 시연 ===\n")
    
    # 1. 수치 선형대수
    print("1. 수치 선형대수")
    print("-" * 40)
    
    # 테스트 행렬 (약간 ill-conditioned)
    n = 5
    A = np.random.randn(n, n)
    A = A + A.T  # 대칭으로 만들기
    A += 0.01 * np.eye(n)  # 정정치로 만들기
    
    # LU 분해
    lu_result = NumericalLinearAlgebra.lu_decomposition_with_pivoting(A)
    print(f"LU 분해 재구성 오차: {lu_result['reconstruction_error']:.2e}")
    print(f"조건수: {lu_result['condition_number']:.2f}")
    
    # QR 분해
    qr_result = NumericalLinearAlgebra.qr_decomposition_householder(A)
    print(f"QR 분해 재구성 오차: {qr_result['reconstruction_error']:.2e}")
    print(f"직교성 오차: {qr_result['orthogonality_error']:.2e}")
    
    # SVD 분석
    svd_result = NumericalLinearAlgebra.svd_analysis(A)
    print(f"효과적 계수: {svd_result['effective_rank']}")
    print(f"조건수 (SVD): {svd_result['condition_number']:.2f}")
    print()
    
    # 2. 비선형 방정식
    print("2. 비선형 방정식 해법")
    print("-" * 40)
    
    # 테스트 함수: f(x) = [x₁² + x₂² - 1, x₁ - x₂²]
    def nonlinear_func(x):
        return np.array([x[0]**2 + x[1]**2 - 1, x[0] - x[1]**2])
    
    def jacobian_func(x):
        return np.array([[2*x[0], 2*x[1]], [1, -2*x[1]]])
    
    # 뉴턴-랩슨
    newton_result = NonlinearEquationSolver.newton_raphson(
        nonlinear_func, jacobian_func, np.array([0.5, 0.5])
    )
    
    print(f"뉴턴-랩슨 수렴: {newton_result['converged']}")
    if newton_result['converged']:
        print(f"해: {newton_result['solution']}")
        print(f"반복 횟수: {newton_result['iterations']}")
        print(f"잔차: {newton_result['final_residual']:.2e}")
    print()
    
    # 3. 최적화
    print("3. 최적화 알고리즘")
    print("-" * 40)
    
    # 로젠브록 함수: f(x) = 100(x₂ - x₁²)² + (1 - x₁)²
    def rosenbrock(x):
        return 100 * (x[1] - x[0]**2)**2 + (1 - x[0])**2
    
    def rosenbrock_grad(x):
        return np.array([
            -400 * x[0] * (x[1] - x[0]**2) - 2 * (1 - x[0]),
            200 * (x[1] - x[0]**2)
        ])
    
    # BFGS 최적화
    bfgs_result = NonlinearEquationSolver.bfgs_optimization(
        rosenbrock, rosenbrock_grad, np.array([-0.5, 0.5])
    )
    
    print(f"BFGS 수렴: {bfgs_result['converged']}")
    if bfgs_result['converged']:
        print(f"최적점: {bfgs_result['solution']}")
        print(f"최적값: {bfgs_result['final_objective']:.2e}")
        print(f"반복 횟수: {bfgs_result['iterations']}")
    print()
    
    # 4. 수치적분
    print("4. 수치적분 방법들")
    print("-" * 40)
    
    # 테스트 함수들
    def test_func1(x):
        return np.sin(x) * np.exp(-x**2)
    
    def test_func2(x):
        return 1 / (1 + x**2)  # 아크탄젠트의 도함수
    
    # 적응적 심슨
    simpson_result1 = NumericalIntegration.adaptive_simpson(test_func1, 0, 2)
    print(f"적응적 심슨 (sin·exp): {simpson_result1['integral']:.8f}")
    print(f"scipy 결과: {simpson_result1['scipy_integral']:.8f}")
    print(f"절대오차: {simpson_result1['absolute_error']:.2e}")
    print(f"함수 계산 횟수: {simpson_result1['function_evaluations']}")
    
    # 가우스-르장드르
    gauss_result = NumericalIntegration.gauss_legendre_quadrature(test_func2, -2, 2, order=8)
    print(f"가우스-르장드르: {gauss_result['integral']:.8f}")
    print(f"절대오차: {gauss_result['absolute_error']:.2e}")
    
    # 몬테카를로
    mc_result = NumericalIntegration.monte_carlo_integration(
        lambda x: x[0]**2 + x[1]**2, [(-1, 1), (-1, 1)], num_samples=50000
    )
    print(f"몬테카를로 2D: {mc_result['integral']:.6f} ± {mc_result['standard_error']:.6f}")
    print(f"이론값 (8/3): {8/3:.6f}")
    print()
    
    # 5. ODE 해법
    print("5. 상미분방정식 수치해법")
    print("-" * 40)
    
    # 테스트 ODE: Lotka-Volterra (predator-prey)
    def lotka_volterra(t, y):
        x, y_prey = y
        return np.array([
            1.5 * x - 1.0 * x * y_prey,  # 먹이 동력학
            -1.0 * y_prey + 0.5 * x * y_prey  # 포식자 동력학
        ])
    
    # RK4
    rk4_result = ODESolver.runge_kutta_4(lotka_volterra, np.array([2.0, 1.0]), (0, 10))
    print(f"RK4 완료: {len(rk4_result['t_values'])} 시간점")
    
    # 적응적 해법
    adaptive_result = AdaptiveMethods.adaptive_ode_solver(
        lotka_volterra, np.array([2.0, 1.0]), (0, 10)
    )
    print(f"적응적 ODE 스텝 수: {adaptive_result['adaptive_steps']}")
    print(f"평균 스텝 크기: {np.mean(adaptive_result['step_sizes']):.4f}")
    print()
    
    # 6. 고유값 문제
    print("6. 고유값 문제")
    print("-" * 40)
    
    # 대칭 테스트 행렬
    A_symmetric = np.array([[4, 1, 0], [1, 3, 1], [0, 1, 2]])
    
    # 거듭제곱법
    power_result = EigenvalueSolver.power_iteration(A_symmetric)
    print(f"거듭제곱법 수렴: {power_result['converged']}")
    if power_result['converged']:
        print(f"최대 고유값: {power_result['eigenvalue']:.6f}")
        print(f"정확도: {power_result['accuracy']:.2e}")
    
    # QR 알고리즘
    qr_eig_result = EigenvalueSolver.qr_algorithm(A_symmetric)
    print(f"QR 알고리즘 수렴: {qr_eig_result['converged']}")
    if qr_eig_result['converged']:
        computed_eigenvals = qr_eig_result['eigenvalues']
        print(f"모든 고유값: {computed_eigenvals}")
        print(f"정확도: {qr_eig_result['accuracy']:.2e}")
    
    # 란체스 알고리즘
    lanczos_result = EigenvalueSolver.lanczos_algorithm(A_symmetric, num_iterations=10)
    print(f"란체스 Ritz 값들: {lanczos_result['ritz_values']}")
    print()
    
    # 7. 고속 변환
    print("7. 고속 변환")
    print("-" * 40)
    
    # 테스트 신호 생성
    t = np.linspace(0, 1, 256, endpoint=False)
    signal = np.sin(2*np.pi*5*t) + 0.5*np.sin(2*np.pi*10*t) + 0.1*np.random.randn(len(t))
    
    # FFT 분석
    fft_result = FastTransforms.fft_analysis(signal, sample_rate=256)
    print(f"주요 주파수: {fft_result['dominant_frequencies'][:3]}")
    print(f"재구성 오차: {fft_result['reconstruction_error']:.2e}")
    
    # 웨이블릿 변환
    wavelet_result = FastTransforms.wavelet_transform(signal, levels=4)
    print(f"웨이블릿 변환 완료: {len(wavelet_result['wavelet_coefficients'])} 레벨")
    if 'compression_ratio' in wavelet_result:
        print(f"압축률: {wavelet_result['compression_ratio']:.2%}")
        print(f"압축 오차: {wavelet_result['compression_error']:.4f}")
    print()
    
    # 8. 고성능 컴퓨팅 시뮬레이션
    print("8. 고성능 컴퓨팅 시뮬레이션")
    print("-" * 40)
    
    # 병렬 행렬곱 시뮬레이션
    A_large = np.random.randn(100, 80)
    B_large = np.random.randn(80, 60)
    
    parallel_results = []
    for num_proc in [1, 2, 4, 8]:
        parallel_result = HighPerformanceComputing.parallel_matrix_multiplication_simulation(
            A_large, B_large, num_processes=num_proc
        )
        parallel_results.append(parallel_result)
        print(f"{num_proc} 프로세스: 가속비 {parallel_result['speedup']:.2f}, "
              f"효율성 {parallel_result['efficiency']:.2%}")
    
    print()
    
    return {
        'linear_algebra': {
            'lu_decomposition': lu_result,
            'qr_decomposition': qr_result,
            'svd_analysis': svd_result
        },
        'nonlinear_equations': {
            'newton_raphson': newton_result,
            'bfgs_optimization': bfgs_result
        },
        'integration': {
            'adaptive_simpson': simpson_result1,
            'gauss_legendre': gauss_result,
            'monte_carlo': mc_result
        },
        'ode_solutions': {
            'rk4': rk4_result,
            'adaptive': adaptive_result
        },
        'eigenvalue_problems': {
            'power_iteration': power_result,
            'qr_algorithm': qr_eig_result,
            'lanczos': lanczos_result
        },
        'fast_transforms': {
            'fft': fft_result,
            'wavelet': wavelet_result
        },
        'high_performance': parallel_results
    }

# 오차 분석 시연
def error_analysis_demonstration():
    """오차 분석 종합 시연"""
    print("=== 오차 분석과 수치적 안정성 ===\n")
    
    # 1. 조건수 분석
    def create_hilbert_matrix(n):
        """힐버트 행렬 (ill-conditioned)"""
        H = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                H[i, j] = 1 / (i + j + 1)
        return H
    
    condition_analysis = ErrorAnalysis.condition_number_analysis(
        create_hilbert_matrix, sizes=[3, 4, 5, 6, 7]
    )
    
    print("힐버트 행렬 조건수:")
    for result in condition_analysis['results']:
        print(f"크기 {result['size']}: κ = {result['condition_number_2']:.2e}")
    print()
    
    # 2. 부동소수점 오차
    def catastrophic_cancellation(x):
        return (x + 1)**2 - x**2 - 2*x  # 이론적으로 1
    
    def stable_version(x):
        return 1.0  # 안정한 버전
    
    def exp_minus_one(x):
        if abs(x) < 1e-8:
            return x + x**2/2 + x**3/6  # 테일러 급수
        else:
            return np.exp(x) - 1
    
    operations = [catastrophic_cancellation, stable_version, exp_minus_one, np.sqrt]
    test_values = [1e-8, 1e-6, 1e-4, 0.1, 1.0]
    
    fp_errors = ErrorAnalysis.floating_point_error_analysis(operations, test_values)
    
    print("부동소수점 오차 분석:")
    for op_name, op_results in fp_errors.items():
        avg_single_error = np.mean([r['relative_error_single'] for r in op_results if 'error' not in r])
        avg_double_error = np.mean([r['relative_error_double'] for r in op_results if 'error' not in r])
        print(f"{op_name}: 단정밀도 {avg_single_error:.2e}, 배정밀도 {avg_double_error:.2e}")
    print()
    
    # 3. 리차드슨 외삽
    def numerical_derivative(h):
        """수치미분: f'(1) where f(x) = sin(x)"""
        x = 1.0
        return (np.sin(x + h) - np.sin(x - h)) / (2 * h)
    
    h_values = [0.1, 0.05, 0.025, 0.0125]
    richardson_result = AdaptiveMethods.richardson_extrapolation(
        numerical_derivative, h_values, order=2
    )
    
    print("리차드슨 외삽법:")
    print(f"최고 추정값: {richardson_result['best_estimate']:.8f}")
    print(f"정확값 cos(1): {np.cos(1):.8f}")
    print(f"오차 추정: {richardson_result['error_estimate']:.2e}")
    print()
    
    return {
        'condition_analysis': condition_analysis,
        'floating_point_errors': fp_errors,
        'richardson_data': richardson_result
    }

# 메인 시각화 함수
def create_comprehensive_computational_visualization():
    """종합적인 계산수학 시각화"""
    
    # 시연 실행
    demo_results = demonstrate_computational_mathematics()
    error_results = error_analysis_demonstration()
    
    # 시각화 객체 생성
    visualizer = ComputationalMathematicsVisualizer()
    
    # 통합 데이터 준비
    visualization_data = {
        'condition_analysis': error_results['condition_analysis'],
        'eigenvalue_convergence': demo_results['eigenvalue_problems']['power_iteration'],
        'integration_comparison': {
            'Adaptive Simpson': demo_results['integration']['adaptive_simpson'],
            'Gauss-Legendre': demo_results['integration']['gauss_legendre'],
            'Monte Carlo': demo_results['integration']['monte_carlo']
        },
        'fft_analysis': demo_results['fast_transforms']['fft'],
        'optimization_comparison': {
            'Newton-Raphson': demo_results['nonlinear_equations']['newton_raphson'],
            'BFGS': demo_results['nonlinear_equations']['bfgs_optimization']
        },
        'parallel_performance': demo_results['high_performance']
    }
    
    # 수치방법 비교 시각화
    methods_fig = visualizer.plot_numerical_methods_comparison(visualization_data)
    methods_fig.suptitle('Numerical Methods Comparison', fontsize=16, fontweight='bold')
    
    # 오차 전파 시각화
    error_viz_data = {
        'floating_point_errors': error_results['floating_point_errors'],
        'adaptive_steps': demo_results['ode_solutions']['adaptive'],
        'richardson_data': error_results['richardson_data'],
        'spectrum_analysis': demo_results['eigenvalue_problems']['qr_algorithm']
    }
    
    error_fig = visualizer.plot_error_propagation(error_viz_data)
    error_fig.suptitle('Error Analysis and Propagation', fontsize=16, fontweight='bold')
    
    # 추가 전문 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # SVD 특이값 분포
    svd_data = demo_results['linear_algebra']['svd_analysis']
    axes[0, 0].semilogy(range(len(svd_data['sigma'])), svd_data['sigma'], 'bo-')
    axes[0, 0].set_xlabel('Index')
    axes[0, 0].set_ylabel('Singular Value')
    axes[0, 0].set_title('SVD: Singular Value Distribution')
    axes[0, 0].grid(True, alpha=0.3)
    
    # ODE 궤적 (Lotka-Volterra)
    ode_data = demo_results['ode_solutions']['rk4']
    y_vals = ode_data['y_values']
    axes[0, 1].plot(y_vals[:, 0], y_vals[:, 1], 'b-', linewidth=2)
    axes[0, 1].scatter(y_vals[0, 0], y_vals[0, 1], c='green', s=100, label='Start')
    axes[0, 1].scatter(y_vals[-1, 0], y_vals[-1, 1], c='red', s=100, label='End')
    axes[0, 1].set_xlabel('Prey Population')
    axes[0, 1].set_ylabel('Predator Population')
    axes[0, 1].set_title('Lotka-Volterra Dynamics (RK4)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 웨이블릿 계수 분포
    wavelet_data = demo_results['fast_transforms']['wavelet']
    if 'level_energies' in wavelet_data:
        levels = range(len(wavelet_data['level_energies']))
        energies = wavelet_data['level_energies']
        axes[0, 2].bar(levels, energies, alpha=0.7)
        axes[0, 2].set_xlabel('Wavelet Level')
        axes[0, 2].set_ylabel('Energy')
        axes[0, 2].set_title('Wavelet Energy Distribution')
        axes[0, 2].set_yscale('log')
    
    # 란체스 삼대각화
    lanczos_data = demo_results['eigenvalue_problems']['lanczos']
    T = lanczos_data['tridiagonal_matrix']
    im = axes[1, 0].imshow(T, cmap='RdBu_r')
    axes[1, 0].set_title('Lanczos Tridiagonal Matrix')
    plt.colorbar(im, ax=axes[1, 0])
    
    # 적응적 스텝 크기
    adaptive_data = demo_results['ode_solutions']['adaptive']
    t_vals = adaptive_data['t_values']
    step_sizes = adaptive_data['step_sizes']
    
    axes[1, 1].plot(t_vals[1:], step_sizes, 'g-', linewidth=2)
    axes[1, 1].set_xlabel('Time')
    axes[1, 1].set_ylabel('Step Size')
    axes[1, 1].set_title('Adaptive Step Size Control')
    axes[1, 1].set_yscale('log')
    axes[1, 1].grid(True, alpha=0.3)
    
    # 병렬 효율성
    parallel_data = demo_results['high_performance']
    processes = [data['num_processes'] for data in parallel_data]
    speedups = [data['speedup'] for data in parallel_data]
    
    axes[1, 2].plot(processes, speedups, 'ro-', linewidth=2, markersize=8)
    axes[1, 2].plot(processes, processes, 'k--', alpha=0.5, label='Ideal')
    axes[1, 2].set_xlabel('Number of Processes')
    axes[1, 2].set_ylabel('Speedup')
    axes[1, 2].set_title('Parallel Speedup Analysis')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig.suptitle('Day 62: Advanced Computational Mathematics', fontsize=20, fontweight='bold', y=0.98)
    
    plt.show()
    
    return demo_results, error_results

if __name__ == "__main__":
    # 계산수학 종합 시연 실행
    computational_results, error_analysis_results = create_comprehensive_computational_visualization()
    
    print("\n" + "="*80)
    print("수치해석학과 계산수학 학습 완료!")
    print("="*80)
    print("\n주요 성과:")
    print("✓ 수치 선형대수: LU, QR, SVD 분해의 안정성과 정확성")
    print("✓ 비선형 방정식: Newton-Raphson과 BFGS의 수렴 특성")
    print("✓ 수치적분: 적응적 방법과 가우스 구적법의 효율성")
    print("✓ ODE 해법: Runge-Kutta와 적응적 스텝 제어")
    print("✓ 고유값 문제: 거듭제곱법, QR 알고리즘, Lanczos 방법")
    print("✓ 고속 변환: FFT와 웨이블릿의 신호 분석 응용")
    print("✓ 오차 분석: 부동소수점 오차와 조건수의 영향")
    print("✓ 고성능 컴퓨팅: 병렬화와 캐시 최적화 전략")
    print("✓ Richardson 외삽법과 적응적 방법의 정확도 향상")
    print("\n이제 현대 과학기술의 모든 계산적 토대를 이해하게 되었습니다!")
    print("Day 63에서는 응용수학과 수학모델링으로 Week 3을 완성합니다.")