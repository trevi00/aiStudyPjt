"""
Day 44: 내적공간과 정규직교기저 (Inner Product Spaces and Orthonormal Bases)
고급 선형대수학 - 기하학적 구조가 부여된 벡터 공간의 이론과 구현

주요 내용:
1. 다양한 내적 정의와 검증
2. 그람-슈미트 정규직교화의 고급 구현
3. 직교투영과 최소제곱 근사
4. QR 분해와 수치적 안정성
5. 대칭행렬의 스펙트럼 분해
6. 무한차원 함수공간에서의 직교성
7. 머신러닝과 신호처리 응용
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from scipy.linalg import qr, svd, eigh, solve
from scipy.sparse import random
import sympy as sp
from abc import ABC, abstractmethod
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8')
np.random.seed(42)

class AbstractInnerProductSpace(ABC):
    """추상적 내적공간의 기본 클래스"""
    
    @abstractmethod
    def inner_product(self, u, v):
        """내적 계산: <u, v>"""
        pass
    
    def norm(self, v):
        """노름 계산: ||v||"""
        return np.sqrt(self.inner_product(v, v))
    
    def distance(self, u, v):
        """거리 계산: ||u - v||"""
        return self.norm(u - v)
    
    def angle(self, u, v):
        """두 벡터 사이의 각도"""
        cos_theta = self.inner_product(u, v) / (self.norm(u) * self.norm(v))
        # 수치 오차 방지
        cos_theta = np.clip(cos_theta, -1.0, 1.0)
        return np.arccos(cos_theta)
    
    def is_orthogonal(self, u, v, tolerance=1e-10):
        """두 벡터가 직교하는지 확인"""
        return abs(self.inner_product(u, v)) < tolerance
    
    def verify_inner_product_axioms(self, test_vectors, test_scalars):
        """내적 공리 검증"""
        u, v, w = test_vectors[:3]
        a, b = test_scalars[:2]
        tolerance = 1e-12
        
        axioms = {}
        
        # 1. 양정치성
        self_inner = self.inner_product(v, v)
        axioms['positive_definiteness'] = self_inner >= -tolerance
        
        # 영벡터가 아닌 경우만 체크 (영벡터는 별도 처리)
        if self.norm(v) > tolerance:
            axioms['positive_definiteness'] &= self_inner > tolerance
        
        # 2. 대칭성
        uv = self.inner_product(u, v)
        vu = self.inner_product(v, u)
        axioms['symmetry'] = abs(uv - vu) < tolerance
        
        # 3. 첫 번째 인수의 선형성
        # <au + bw, v> = a<u,v> + b<w,v>
        left = self.inner_product(a * u + b * w, v)
        right = a * self.inner_product(u, v) + b * self.inner_product(w, v)
        axioms['linearity'] = abs(left - right) < tolerance
        
        # 코시-슈바르츠 부등식 확인
        lhs = abs(self.inner_product(u, v))
        rhs = self.norm(u) * self.norm(v)
        axioms['cauchy_schwarz'] = lhs <= rhs + tolerance
        
        return axioms

class EuclideanInnerProduct(AbstractInnerProductSpace):
    """유클리드 내적공간"""
    
    def __init__(self, dimension):
        self.dim = dimension
    
    def inner_product(self, u, v):
        return np.dot(u.flatten(), v.flatten())

class WeightedInnerProduct(AbstractInnerProductSpace):
    """가중 내적공간"""
    
    def __init__(self, weight_matrix):
        self.W = weight_matrix
        
    def inner_product(self, u, v):
        return np.dot(u.flatten(), self.W @ v.flatten())

class FunctionInnerProduct(AbstractInnerProductSpace):
    """함수 내적공간 (L^2 내적)"""
    
    def __init__(self, interval, n_points=1000):
        self.a, self.b = interval
        self.x = np.linspace(self.a, self.b, n_points)
        self.dx = (self.b - self.a) / (n_points - 1)
        
    def inner_product(self, f_values, g_values):
        """함수값들의 L^2 내적 (수치적분)"""
        return np.trapz(f_values * g_values, self.x)

class MatrixInnerProduct(AbstractInnerProductSpace):
    """행렬공간의 프로베니우스 내적"""
    
    def inner_product(self, A, B):
        return np.trace(A.T @ B)

class AdvancedGramSchmidt:
    """고급 그람-슈미트 정규직교화"""
    
    def __init__(self, inner_product_space):
        self.space = inner_product_space
        
    def classical_gram_schmidt(self, vectors):
        """고전적 그람-슈미트 (CGS)"""
        if len(vectors) == 0:
            return []
        
        orthogonal = []
        
        for v in vectors:
            # 이전 직교벡터들에 대한 투영 제거
            u = v.copy()
            for q in orthogonal:
                proj_coeff = self.space.inner_product(v, q) / self.space.inner_product(q, q)
                u = u - proj_coeff * q
            
            # 영벡터가 아니면 추가
            if self.space.norm(u) > 1e-12:
                orthogonal.append(u)
        
        return orthogonal
    
    def modified_gram_schmidt(self, vectors):
        """수정된 그람-슈미트 (MGS) - 수치적으로 더 안정"""
        if len(vectors) == 0:
            return []
        
        # 벡터들을 복사
        Q = [v.copy() for v in vectors]
        
        for i in range(len(Q)):
            # 이전 벡터들에 대해 직교화
            for j in range(i):
                proj_coeff = self.space.inner_product(Q[i], Q[j]) / self.space.inner_product(Q[j], Q[j])
                Q[i] = Q[i] - proj_coeff * Q[j]
            
            # 정규화
            norm_qi = self.space.norm(Q[i])
            if norm_qi > 1e-12:
                Q[i] = Q[i] / norm_qi
            else:
                # 선형종속인 벡터 제거
                Q.pop(i)
                break
        
        return Q
    
    def householder_qr(self, matrix):
        """하우스홀더 반사를 이용한 QR 분해"""
        A = matrix.copy()
        m, n = A.shape
        
        Q = np.eye(m)
        
        for k in range(min(m-1, n)):
            # k번째 열의 하부분
            x = A[k:, k]
            
            if np.linalg.norm(x) < 1e-12:
                continue
                
            # 하우스홀더 벡터 계산
            e1 = np.zeros_like(x)
            e1[0] = 1
            
            alpha = -np.sign(x[0]) * np.linalg.norm(x)
            u = x - alpha * e1
            
            if np.linalg.norm(u) < 1e-12:
                continue
                
            u = u / np.linalg.norm(u)
            
            # 하우스홀더 행렬 적용
            H_k = np.eye(m)
            H_k[k:, k:] -= 2 * np.outer(u, u)
            
            A = H_k @ A
            Q = Q @ H_k.T
        
        return Q, A
    
    def givens_rotation(self, matrix):
        """기번스 회전을 이용한 QR 분해"""
        A = matrix.copy()
        m, n = A.shape
        Q = np.eye(m)
        
        for j in range(n):
            for i in range(m-1, j, -1):
                if abs(A[i, j]) > 1e-12:
                    # 기번스 회전 행렬 생성
                    a, b = A[i-1, j], A[i, j]
                    r = np.sqrt(a*a + b*b)
                    c, s = a/r, b/r
                    
                    # 회전 적용
                    G = np.eye(m)
                    G[i-1, i-1] = c
                    G[i-1, i] = s
                    G[i, i-1] = -s
                    G[i, i] = c
                    
                    A = G @ A
                    Q = Q @ G.T
        
        return Q, A
    
    def stability_comparison(self, vectors):
        """다양한 방법의 수치적 안정성 비교"""
        results = {}
        
        # 원본 행렬
        A = np.column_stack(vectors)
        
        # 1. Classical Gram-Schmidt
        try:
            orthogonal_cgs = self.classical_gram_schmidt(vectors)
            if orthogonal_cgs:
                Q_cgs = np.column_stack(orthogonal_cgs)
                results['CGS'] = {
                    'orthogonality_error': np.linalg.norm(Q_cgs.T @ Q_cgs - np.eye(Q_cgs.shape[1])),
                    'reconstruction_error': np.linalg.norm(A - Q_cgs @ (Q_cgs.T @ A))
                }
        except:
            results['CGS'] = {'error': 'Failed'}
        
        # 2. Modified Gram-Schmidt
        try:
            orthonormal_mgs = self.modified_gram_schmidt(vectors)
            if orthonormal_mgs:
                Q_mgs = np.column_stack(orthonormal_mgs)
                results['MGS'] = {
                    'orthogonality_error': np.linalg.norm(Q_mgs.T @ Q_mgs - np.eye(Q_mgs.shape[1])),
                    'reconstruction_error': np.linalg.norm(A - Q_mgs @ (Q_mgs.T @ A))
                }
        except:
            results['MGS'] = {'error': 'Failed'}
        
        # 3. Householder QR
        try:
            Q_house, R_house = self.householder_qr(A)
            results['Householder'] = {
                'orthogonality_error': np.linalg.norm(Q_house.T @ Q_house - np.eye(Q_house.shape[1])),
                'reconstruction_error': np.linalg.norm(A - Q_house @ R_house)
            }
        except:
            results['Householder'] = {'error': 'Failed'}
        
        # 4. NumPy QR (참조)
        try:
            Q_numpy, R_numpy = qr(A)
            results['NumPy_QR'] = {
                'orthogonality_error': np.linalg.norm(Q_numpy.T @ Q_numpy - np.eye(Q_numpy.shape[1])),
                'reconstruction_error': np.linalg.norm(A - Q_numpy @ R_numpy)
            }
        except:
            results['NumPy_QR'] = {'error': 'Failed'}
        
        return results

class OrthogonalProjection:
    """직교투영과 최소제곱 근사"""
    
    def __init__(self, inner_product_space):
        self.space = inner_product_space
        
    def project_onto_subspace(self, v, basis_vectors):
        """벡터 v를 부분공간으로 투영"""
        if len(basis_vectors) == 0:
            return np.zeros_like(v)
        
        # 기저가 정규직교인지 확인
        orthonormal_basis = self._ensure_orthonormal(basis_vectors)
        
        # 투영 계산
        projection = np.zeros_like(v)
        for u in orthonormal_basis:
            coeff = self.space.inner_product(v, u)
            projection = projection + coeff * u
        
        return projection
    
    def project_onto_line(self, v, direction):
        """벡터 v를 직선으로 투영"""
        direction_normalized = direction / self.space.norm(direction)
        coeff = self.space.inner_product(v, direction_normalized)
        return coeff * direction_normalized
    
    def _ensure_orthonormal(self, vectors):
        """벡터들이 정규직교인지 확인하고, 아니면 정규직교화"""
        # 간단한 정규직교성 확인
        is_orthonormal = True
        tolerance = 1e-10
        
        for i, u in enumerate(vectors):
            # 단위벡터인지 확인
            if abs(self.space.norm(u) - 1.0) > tolerance:
                is_orthonormal = False
                break
            
            # 직교성 확인
            for j, w in enumerate(vectors):
                if i != j and abs(self.space.inner_product(u, w)) > tolerance:
                    is_orthonormal = False
                    break
            
            if not is_orthonormal:
                break
        
        if is_orthonormal:
            return vectors
        else:
            # 그람-슈미트로 정규직교화
            gs = AdvancedGramSchmidt(self.space)
            return gs.modified_gram_schmidt(vectors)
    
    def least_squares_solution(self, A, b):
        """최소제곱 해 계산"""
        # 정규방정식: A^T A x = A^T b
        ATA = A.T @ A
        ATb = A.T @ b
        
        try:
            # 직접 역행렬
            x = solve(ATA, ATb)
            
            # 해의 품질 확인
            residual = np.linalg.norm(A @ x - b)
            condition_number = np.linalg.cond(ATA)
            
            return {
                'solution': x,
                'residual': residual,
                'condition_number': condition_number
            }
        except np.linalg.LinAlgError:
            # QR 분해를 이용한 대안
            Q, R = qr(A)
            y = Q.T @ b
            x = solve(R, y)
            
            return {
                'solution': x,
                'residual': np.linalg.norm(A @ x - b),
                'method': 'QR_decomposition'
            }

class SpectralDecomposition:
    """스펙트럼 분해와 대칭행렬 분석"""
    
    def __init__(self):
        pass
    
    def symmetric_eigendecomposition(self, A):
        """대칭행렬의 고유값 분해"""
        if not self._is_symmetric(A):
            print("Warning: 행렬이 대칭이 아닙니다.")
        
        # 고유값과 고유벡터 계산 (정렬됨)
        eigenvals, eigenvecs = eigh(A)
        
        # 내림차순으로 정렬
        idx = np.argsort(eigenvals)[::-1]
        eigenvals = eigenvals[idx]
        eigenvecs = eigenvecs[:, idx]
        
        return eigenvals, eigenvecs
    
    def principal_axis_transformation(self, A):
        """주축 변환으로 이차형식 대각화"""
        eigenvals, eigenvecs = self.symmetric_eigendecomposition(A)
        
        # 주축 변환 행렬
        P = eigenvecs
        
        # 대각화된 형태
        D = np.diag(eigenvals)
        
        # 검증: P^T A P = D
        reconstruction_error = np.linalg.norm(P.T @ A @ P - D)
        
        return {
            'eigenvalues': eigenvals,
            'principal_axes': eigenvecs,
            'diagonal_form': D,
            'reconstruction_error': reconstruction_error
        }
    
    def classify_quadratic_form(self, A):
        """이차형식의 분류"""
        eigenvals, _ = self.symmetric_eigendecomposition(A)
        
        positive = np.sum(eigenvals > 1e-10)
        negative = np.sum(eigenvals < -1e-10)
        zero = np.sum(np.abs(eigenvals) <= 1e-10)
        
        if negative == 0 and zero == 0:
            classification = "Positive Definite"
        elif negative == 0:
            classification = "Positive Semidefinite"
        elif positive == 0 and zero == 0:
            classification = "Negative Definite"
        elif positive == 0:
            classification = "Negative Semidefinite"
        else:
            classification = "Indefinite"
        
        return {
            'classification': classification,
            'positive_eigenvals': positive,
            'negative_eigenvals': negative,
            'zero_eigenvals': zero,
            'eigenvalues': eigenvals
        }
    
    def _is_symmetric(self, A, tolerance=1e-12):
        """행렬이 대칭인지 확인"""
        return np.allclose(A, A.T, atol=tolerance)

class FunctionOrthogonality:
    """함수공간에서의 직교성"""
    
    def __init__(self, interval=(-1, 1), n_points=1000):
        self.interval = interval
        self.x = np.linspace(interval[0], interval[1], n_points)
        self.dx = (interval[1] - interval[0]) / (n_points - 1)
        
    def L2_inner_product(self, f_values, g_values, weight=None):
        """L^2 내적"""
        if weight is None:
            integrand = f_values * g_values
        else:
            integrand = f_values * g_values * weight
        
        return np.trapz(integrand, self.x)
    
    def generate_legendre_polynomials(self, max_degree):
        """르장드르 다항식 생성"""
        polynomials = []
        
        # P_0(x) = 1
        P0 = np.ones_like(self.x)
        polynomials.append(P0)
        
        if max_degree >= 1:
            # P_1(x) = x
            P1 = self.x.copy()
            polynomials.append(P1)
        
        # 점화식: (n+1)P_{n+1}(x) = (2n+1)xP_n(x) - nP_{n-1}(x)
        for n in range(1, max_degree):
            P_new = ((2*n + 1) * self.x * polynomials[n] - n * polynomials[n-1]) / (n + 1)
            polynomials.append(P_new)
        
        return polynomials
    
    def verify_legendre_orthogonality(self, max_degree=5):
        """르장드르 다항식의 직교성 검증"""
        polynomials = self.generate_legendre_polynomials(max_degree)
        
        # 직교성 행렬 계산
        n = len(polynomials)
        orthogonality_matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                orthogonality_matrix[i, j] = self.L2_inner_product(polynomials[i], polynomials[j])
        
        return orthogonality_matrix, polynomials
    
    def fourier_series_approximation(self, target_func, n_terms):
        """푸리에 급수 근사"""
        # 주기를 [-π, π]로 조정
        x_fourier = np.linspace(-np.pi, np.pi, len(self.x))
        target_values = target_func(x_fourier)
        
        # 푸리에 계수 계산
        a0 = np.trapz(target_values, x_fourier) / np.pi
        
        fourier_approx = a0 / 2 * np.ones_like(x_fourier)
        
        coefficients = {'a0': a0, 'an': [], 'bn': []}
        
        for n in range(1, n_terms + 1):
            # a_n 계수
            cos_n = np.cos(n * x_fourier)
            an = np.trapz(target_values * cos_n, x_fourier) / np.pi
            coefficients['an'].append(an)
            
            # b_n 계수
            sin_n = np.sin(n * x_fourier)
            bn = np.trapz(target_values * sin_n, x_fourier) / np.pi
            coefficients['bn'].append(bn)
            
            # 근사에 항 추가
            fourier_approx += an * cos_n + bn * sin_n
        
        # 오차 계산
        error = np.sqrt(np.trapz((target_values - fourier_approx)**2, x_fourier))
        
        return {
            'approximation': fourier_approx,
            'x': x_fourier,
            'coefficients': coefficients,
            'error': error
        }

def demonstrate_inner_product_spaces():
    """다양한 내적공간 시연"""
    print("=== 내적공간과 공리 검증 ===\n")
    
    # 테스트 벡터들
    u = np.array([1, 2, 3])
    v = np.array([4, 5, 6])
    w = np.array([7, 8, 9])
    test_vectors = [u, v, w]
    test_scalars = [2, -3]
    
    # 1. 유클리드 내적
    print("1. 유클리드 내적공간")
    euclidean = EuclideanInnerProduct(3)
    axioms = euclidean.verify_inner_product_axioms(test_vectors, test_scalars)
    
    print(f"  내적 <u,v> = {euclidean.inner_product(u, v)}")
    print(f"  노름 ||v|| = {euclidean.norm(v):.3f}")
    print(f"  각도 = {np.degrees(euclidean.angle(u, v)):.1f}°")
    
    for axiom, result in axioms.items():
        status = "✓" if result else "✗"
        print(f"  {axiom}: {status}")
    
    # 2. 가중 내적
    print("\n2. 가중 내적공간")
    W = np.array([[2, 0, 0], [0, 1, 0], [0, 0, 3]])  # 양정치 대각행렬
    weighted = WeightedInnerProduct(W)
    
    print(f"  가중 내적 <u,v>_W = {weighted.inner_product(u, v)}")
    print(f"  가중 노름 ||v||_W = {weighted.norm(v):.3f}")
    
    axioms_weighted = weighted.verify_inner_product_axioms(test_vectors, test_scalars)
    for axiom, result in axioms_weighted.items():
        status = "✓" if result else "✗"
        print(f"  {axiom}: {status}")
    
    # 3. 행렬 내적 (프로베니우스)
    print("\n3. 행렬공간의 프로베니우스 내적")
    matrix_space = MatrixInnerProduct()
    
    A = np.array([[1, 2], [3, 4]])
    B = np.array([[5, 6], [7, 8]])
    
    print(f"  <A,B>_F = {matrix_space.inner_product(A, B)}")
    print(f"  ||A||_F = {matrix_space.norm(A):.3f}")
    
    print("\n" + "="*50)

def demonstrate_gram_schmidt_methods():
    """그람-슈미트 방법들의 비교"""
    print("=== 그람-슈미트 정규직교화 방법 비교 ===\n")
    
    euclidean = EuclideanInnerProduct(4)
    gs = AdvancedGramSchmidt(euclidean)
    
    # 원래 벡터들 (의도적으로 조건수가 나쁜 경우)
    vectors = [
        np.array([1, 0, 0, 0], dtype=float),
        np.array([1, 1e-7, 0, 0], dtype=float),  # 거의 평행
        np.array([0, 0, 1, 0], dtype=float),
        np.array([0, 0, 0, 1], dtype=float)
    ]
    
    print("원래 벡터들:")
    for i, v in enumerate(vectors):
        print(f"  v{i+1} = {v}")
    
    # 벡터들 간의 각도
    print("\n벡터들 간의 각도:")
    for i in range(len(vectors)):
        for j in range(i+1, len(vectors)):
            angle = euclidean.angle(vectors[i], vectors[j])
            print(f"  angle(v{i+1}, v{j+1}) = {np.degrees(angle):.3f}°")
    
    # 수치적 안정성 비교
    print("\n수치적 안정성 비교:")
    stability_results = gs.stability_comparison(vectors)
    
    for method, result in stability_results.items():
        print(f"\n{method}:")
        if 'error' in result:
            print(f"  {result['error']}")
        else:
            print(f"  직교성 오차: {result['orthogonality_error']:.2e}")
            print(f"  재구성 오차: {result['reconstruction_error']:.2e}")
    
    print("\n" + "="*50)

def demonstrate_orthogonal_projection():
    """직교투영과 최소제곱 시연"""
    print("=== 직교투영과 최소제곱 근사 ===\n")
    
    euclidean = EuclideanInnerProduct(3)
    projector = OrthogonalProjection(euclidean)
    
    # 1. 평면으로의 투영
    print("1. 평면으로의 투영")
    v = np.array([3, 4, 5])
    
    # 평면의 기저 (xy-평면)
    plane_basis = [
        np.array([1, 0, 0]),
        np.array([0, 1, 0])
    ]
    
    projection = projector.project_onto_subspace(v, plane_basis)
    orthogonal_component = v - projection
    
    print(f"  원래 벡터: {v}")
    print(f"  투영: {projection}")
    print(f"  직교성분: {orthogonal_component}")
    print(f"  직교성 확인: {euclidean.inner_product(projection, orthogonal_component):.2e}")
    
    # 2. 최소제곱 문제
    print("\n2. 최소제곱 근사")
    
    # 과결정 연립방정식 Ax = b
    np.random.seed(42)
    A = np.random.randn(6, 3)  # 6개 방정식, 3개 미지수
    x_true = np.array([1, -2, 3])
    b_exact = A @ x_true
    b_noisy = b_exact + 0.1 * np.random.randn(6)  # 노이즈 추가
    
    # 최소제곱 해
    ls_result = projector.least_squares_solution(A, b_noisy)
    x_estimated = ls_result['solution']
    
    print(f"  실제 해: {x_true}")
    print(f"  추정 해: {x_estimated}")
    print(f"  오차 노름: {np.linalg.norm(x_true - x_estimated):.6f}")
    print(f"  잔차 노름: {ls_result['residual']:.6f}")
    print(f"  조건수: {ls_result['condition_number']:.2f}")
    
    print("\n" + "="*50)

def demonstrate_spectral_decomposition():
    """스펙트럼 분해 시연"""
    print("=== 대칭행렬의 스펙트럼 분해 ===\n")
    
    decomposer = SpectralDecomposition()
    
    # 대칭행렬 생성
    np.random.seed(42)
    A_random = np.random.randn(4, 4)
    A = A_random + A_random.T  # 대칭화
    
    print("대칭행렬 A:")
    print(A)
    
    # 스펙트럼 분해
    eigenvals, eigenvecs = decomposer.symmetric_eigendecomposition(A)
    
    print(f"\n고유값들:")
    for i, λ in enumerate(eigenvals):
        print(f"  λ_{i+1} = {λ:.6f}")
    
    print(f"\n고유벡터들 (열):")
    print(eigenvecs)
    
    # 직교성 확인
    orthogonality_error = np.linalg.norm(eigenvecs.T @ eigenvecs - np.eye(4))
    print(f"\n고유벡터 직교성 오차: {orthogonality_error:.2e}")
    
    # 재구성 확인
    A_reconstructed = eigenvecs @ np.diag(eigenvals) @ eigenvecs.T
    reconstruction_error = np.linalg.norm(A - A_reconstructed)
    print(f"재구성 오차: {reconstruction_error:.2e}")
    
    # 이차형식 분류
    print("\n이차형식 분류:")
    classification = decomposer.classify_quadratic_form(A)
    print(f"  분류: {classification['classification']}")
    print(f"  양의 고유값: {classification['positive_eigenvals']}")
    print(f"  음의 고유값: {classification['negative_eigenvals']}")
    print(f"  영 고유값: {classification['zero_eigenvals']}")
    
    print("\n" + "="*50)

def demonstrate_function_orthogonality():
    """함수공간에서의 직교성 시연"""
    print("=== 함수공간에서의 직교성 ===\n")
    
    func_space = FunctionOrthogonality(interval=(-1, 1), n_points=1000)
    
    # 1. 르장드르 다항식의 직교성
    print("1. 르장드르 다항식의 직교성")
    
    orthogonality_matrix, legendre_polys = func_space.verify_legendre_orthogonality(max_degree=4)
    
    print("직교성 행렬 <P_i, P_j>:")
    print(orthogonality_matrix)
    
    # 대각성분의 이론값과 비교
    print("\n이론적 노름 제곱값:")
    for n in range(len(legendre_polys)):
        theoretical_norm_sq = 2 / (2*n + 1)
        computed_norm_sq = orthogonality_matrix[n, n]
        print(f"  ||P_{n}||² - 이론: {theoretical_norm_sq:.6f}, 계산: {computed_norm_sq:.6f}")
    
    # 2. 푸리에 급수 근사
    print("\n2. 푸리에 급수 근사")
    
    # 목표 함수: 구간 [-π, π]에서의 사각파
    def square_wave(x):
        return np.where(x < 0, -1, 1)
    
    fourier_result = func_space.fourier_series_approximation(square_wave, n_terms=10)
    
    print(f"  푸리에 계수 a_0 = {fourier_result['coefficients']['a0']:.6f}")
    print("  첫 5개 cos 계수:", [f"{an:.6f}" for an in fourier_result['coefficients']['an'][:5]])
    print("  첫 5개 sin 계수:", [f"{bn:.6f}" for bn in fourier_result['coefficients']['bn'][:5]])
    print(f"  근사 오차: {fourier_result['error']:.6f}")
    
    print("\n" + "="*50)

def create_comprehensive_visualization():
    """포괄적인 시각화"""
    fig, axes = plt.subplots(3, 3, figsize=(18, 15))
    
    # 1. 내적과 각도 시각화
    ax1 = axes[0, 0]
    
    u = np.array([3, 1])
    v = np.array([1, 3])
    
    # 벡터들
    ax1.quiver(0, 0, u[0], u[1], angles='xy', scale_units='xy', scale=1, 
              color='red', width=0.005, label='u')
    ax1.quiver(0, 0, v[0], v[1], angles='xy', scale_units='xy', scale=1, 
              color='blue', width=0.005, label='v')
    
    # 각도 표시
    angles = np.linspace(0, np.arctan2(u[1], u[0]), 100)
    r = 0.5
    ax1.plot(r * np.cos(angles), r * np.sin(angles), 'g--', alpha=0.7)
    
    # 내적의 기하학적 해석
    dot_product = np.dot(u, v)
    angle = np.arccos(dot_product / (np.linalg.norm(u) * np.linalg.norm(v)))
    
    ax1.set_xlim(-0.5, 4)
    ax1.set_ylim(-0.5, 4)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax1.set_title(f'내적과 각도\n<u,v>={dot_product:.1f}, θ={np.degrees(angle):.1f}°')
    
    # 2. 직교투영 시각화
    ax2 = axes[0, 1]
    
    v = np.array([3, 2])
    line_direction = np.array([1, 0.5])
    line_direction = line_direction / np.linalg.norm(line_direction)
    
    # 투영 계산
    proj_v = np.dot(v, line_direction) * line_direction
    
    # 직선
    t = np.linspace(-1, 4, 100)
    line_x = t * line_direction[0]
    line_y = t * line_direction[1]
    ax2.plot(line_x, line_y, 'k--', alpha=0.5, label='투영 직선')
    
    # 벡터들
    ax2.quiver(0, 0, v[0], v[1], angles='xy', scale_units='xy', scale=1, 
              color='red', width=0.005, label='v')
    ax2.quiver(0, 0, proj_v[0], proj_v[1], angles='xy', scale_units='xy', scale=1, 
              color='blue', width=0.005, label='proj_v')
    
    # 직교 성분
    ax2.plot([proj_v[0], v[0]], [proj_v[1], v[1]], 'g-', 
            alpha=0.7, linewidth=2, label='직교성분')
    
    ax2.set_xlim(-0.5, 4)
    ax2.set_ylim(-0.5, 3)
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    ax2.set_title('직교투영')
    
    # 3. 그람-슈미트 과정
    ax3 = axes[0, 2]
    
    # 원래 벡터들
    v1 = np.array([2, 1])
    v2 = np.array([1, 2])
    
    # 그람-슈미트 과정
    u1 = v1 / np.linalg.norm(v1)
    
    proj = np.dot(v2, u1) * u1
    u2_before_norm = v2 - proj
    u2 = u2_before_norm / np.linalg.norm(u2_before_norm)
    
    # 시각화
    ax3.quiver(0, 0, v1[0], v1[1], angles='xy', scale_units='xy', scale=1, 
              color='red', alpha=0.5, width=0.003, label='원래 v1')
    ax3.quiver(0, 0, v2[0], v2[1], angles='xy', scale_units='xy', scale=1, 
              color='blue', alpha=0.5, width=0.003, label='원래 v2')
    
    ax3.quiver(0, 0, u1[0], u1[1], angles='xy', scale_units='xy', scale=1, 
              color='darkred', width=0.005, label='정규직교 u1')
    ax3.quiver(0, 0, u2[0], u2[1], angles='xy', scale_units='xy', scale=1, 
              color='darkblue', width=0.005, label='정규직교 u2')
    
    # 투영 표시
    ax3.quiver(0, 0, proj[0], proj[1], angles='xy', scale_units='xy', scale=1, 
              color='gray', alpha=0.7, width=0.003, label='투영')
    ax3.plot([proj[0], v2[0]], [proj[1], v2[1]], 'g--', alpha=0.7)
    
    ax3.set_xlim(-0.5, 2.5)
    ax3.set_ylim(-0.5, 2.5)
    ax3.set_aspect('equal')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    ax3.set_title('그람-슈미트 정규직교화')
    
    # 4. QR 분해 시각화
    ax4 = axes[1, 0]
    
    np.random.seed(42)
    A = np.random.randn(3, 2)
    Q, R = qr(A)
    
    # Q의 열벡터들 (정규직교)
    q1 = Q[:2, 0]  # 2D로 투영
    q2 = Q[:2, 1]
    
    ax4.quiver(0, 0, q1[0], q1[1], angles='xy', scale_units='xy', scale=1, 
              color='red', width=0.005, label='q1')
    ax4.quiver(0, 0, q2[0], q2[1], angles='xy', scale_units='xy', scale=1, 
              color='blue', width=0.005, label='q2')
    
    # 직교성 확인을 위한 원
    circle = plt.Circle((0, 0), 1, fill=False, alpha=0.3, linestyle='--')
    ax4.add_patch(circle)
    
    ax4.set_xlim(-1.5, 1.5)
    ax4.set_ylim(-1.5, 1.5)
    ax4.set_aspect('equal')
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    ax4.set_title('QR 분해의 Q 행렬 (정규직교)')
    
    # 5. 대칭행렬의 고유벡터들
    ax5 = axes[1, 1]
    
    # 2x2 대칭행렬
    A_sym = np.array([[3, 1], [1, 2]])
    eigenvals, eigenvecs = np.linalg.eigh(A_sym)
    
    # 고유벡터들
    for i, (val, vec) in enumerate(zip(eigenvals, eigenvecs.T)):
        color = ['red', 'blue'][i]
        ax5.quiver(0, 0, vec[0], vec[1], angles='xy', scale_units='xy', scale=1, 
                  color=color, width=0.005, label=f'λ={val:.2f}')
        ax5.quiver(0, 0, -vec[0], -vec[1], angles='xy', scale_units='xy', scale=1, 
                  color=color, width=0.005, alpha=0.5)
    
    # 타원 그리기 (이차형식 x^T A x = 1)
    theta = np.linspace(0, 2*np.pi, 100)
    unit_circle = np.array([np.cos(theta), np.sin(theta)])
    
    # A^(-1/2) 계산
    A_inv_sqrt = eigenvecs @ np.diag(1/np.sqrt(eigenvals)) @ eigenvecs.T
    ellipse_points = A_inv_sqrt @ unit_circle
    
    ax5.plot(ellipse_points[0], ellipse_points[1], 'g-', alpha=0.7, 
            label='x^T A x = 1')
    
    ax5.set_xlim(-1.5, 1.5)
    ax5.set_ylim(-1.5, 1.5)
    ax5.set_aspect('equal')
    ax5.grid(True, alpha=0.3)
    ax5.legend()
    ax5.set_title('대칭행렬의 고유벡터와 이차형식')
    
    # 6. 르장드르 다항식들
    ax6 = axes[1, 2]
    
    x = np.linspace(-1, 1, 1000)
    
    # 처음 몇 개의 르장드르 다항식들
    P0 = np.ones_like(x)
    P1 = x
    P2 = 0.5 * (3*x**2 - 1)
    P3 = 0.5 * (5*x**3 - 3*x)
    
    polynomials = [P0, P1, P2, P3]
    labels = ['P₀(x)=1', 'P₁(x)=x', 'P₂(x)', 'P₃(x)']
    colors = ['red', 'blue', 'green', 'orange']
    
    for i, (P, label, color) in enumerate(zip(polynomials, labels, colors)):
        ax6.plot(x, P, color=color, label=label)
    
    ax6.set_xlim(-1, 1)
    ax6.set_ylim(-1.5, 1.5)
    ax6.grid(True, alpha=0.3)
    ax6.legend()
    ax6.set_xlabel('x')
    ax6.set_ylabel('P_n(x)')
    ax6.set_title('르장드르 다항식들 (직교함수)')
    
    # 7. 푸리에 급수 근사
    ax7 = axes[2, 0]
    
    x_fourier = np.linspace(-np.pi, np.pi, 1000)
    target = np.sign(x_fourier)  # 사각파
    
    # 푸리에 급수 (홀함수이므로 sin 항만)
    fourier_1 = (4/np.pi) * np.sin(x_fourier)
    fourier_3 = fourier_1 + (4/np.pi) * (1/3) * np.sin(3*x_fourier)
    fourier_5 = fourier_3 + (4/np.pi) * (1/5) * np.sin(5*x_fourier)
    
    ax7.plot(x_fourier, target, 'k-', linewidth=2, label='목표함수')
    ax7.plot(x_fourier, fourier_1, 'r--', alpha=0.7, label='n=1')
    ax7.plot(x_fourier, fourier_3, 'b--', alpha=0.7, label='n=3')
    ax7.plot(x_fourier, fourier_5, 'g--', alpha=0.7, label='n=5')
    
    ax7.set_xlim(-np.pi, np.pi)
    ax7.set_ylim(-1.5, 1.5)
    ax7.grid(True, alpha=0.3)
    ax7.legend()
    ax7.set_xlabel('x')
    ax7.set_ylabel('f(x)')
    ax7.set_title('푸리에 급수 근사')
    
    # 8. 조건수와 수치적 안정성
    ax8 = axes[2, 1]
    
    # 다양한 조건수를 가진 행렬들
    condition_numbers = [1, 10, 100, 1000, 10000]
    orthogonality_errors_cgs = []
    orthogonality_errors_mgs = []
    
    for cond_num in condition_numbers:
        # 특정 조건수를 가진 행렬 생성
        U, _, Vt = svd(np.random.randn(4, 4))
        singular_vals = np.linspace(1, 1/cond_num, 4)
        A_cond = U @ np.diag(singular_vals) @ Vt
        
        # 열벡터들 추출
        vectors = [A_cond[:, i] for i in range(4)]
        
        # CGS와 MGS 비교
        euclidean = EuclideanInnerProduct(4)
        gs = AdvancedGramSchmidt(euclidean)
        
        try:
            # Classical Gram-Schmidt
            orthogonal_cgs = gs.classical_gram_schmidt(vectors)
            Q_cgs = np.column_stack(orthogonal_cgs)
            error_cgs = np.linalg.norm(Q_cgs.T @ Q_cgs - np.eye(Q_cgs.shape[1]))
            orthogonality_errors_cgs.append(error_cgs)
        except:
            orthogonality_errors_cgs.append(np.nan)
        
        try:
            # Modified Gram-Schmidt
            orthonormal_mgs = gs.modified_gram_schmidt(vectors)
            Q_mgs = np.column_stack(orthonormal_mgs)
            error_mgs = np.linalg.norm(Q_mgs.T @ Q_mgs - np.eye(Q_mgs.shape[1]))
            orthogonality_errors_mgs.append(error_mgs)
        except:
            orthogonality_errors_mgs.append(np.nan)
    
    ax8.semilogy(condition_numbers, orthogonality_errors_cgs, 'ro-', 
                 label='Classical GS', alpha=0.7)
    ax8.semilogy(condition_numbers, orthogonality_errors_mgs, 'bo-', 
                 label='Modified GS', alpha=0.7)
    
    ax8.set_xlabel('조건수')
    ax8.set_ylabel('직교성 오차')
    ax8.set_title('조건수에 따른 수치적 안정성')
    ax8.legend()
    ax8.grid(True, alpha=0.3)
    
    # 9. PCA를 위한 공분산 행렬의 고유벡터
    ax9 = axes[2, 2]
    
    # 2D 데이터 생성
    np.random.seed(42)
    mean = [0, 0]
    cov = [[3, 1.5], [1.5, 1]]
    data = np.random.multivariate_normal(mean, cov, 200)
    
    # PCA
    data_centered = data - np.mean(data, axis=0)
    cov_matrix = np.cov(data_centered.T)
    eigenvals_pca, eigenvecs_pca = np.linalg.eigh(cov_matrix)
    
    # 데이터 산점도
    ax9.scatter(data[:, 0], data[:, 1], alpha=0.5, s=20)
    
    # 주성분 방향
    center = np.mean(data, axis=0)
    for i in range(2):
        direction = eigenvecs_pca[:, i] * np.sqrt(eigenvals_pca[i]) * 2
        ax9.arrow(center[0], center[1], direction[0], direction[1], 
                 head_width=0.2, head_length=0.2, fc=['red', 'blue'][i], 
                 ec=['red', 'blue'][i], linewidth=2, 
                 label=f'PC{i+1} (λ={eigenvals_pca[i]:.2f})')
    
    ax9.set_aspect('equal')
    ax9.grid(True, alpha=0.3)
    ax9.legend()
    ax9.set_xlabel('x₁')
    ax9.set_ylabel('x₂')
    ax9.set_title('PCA: 공분산 행렬의 고유벡터')
    
    plt.tight_layout()
    plt.show()

def machine_learning_applications():
    """머신러닝 응용 시연"""
    print("=== 머신러닝에서의 내적공간 응용 ===\n")
    
    # 1. 주성분 분석 (PCA)
    print("1. 주성분 분석 (PCA)")
    
    np.random.seed(42)
    # 고차원 데이터 생성 (10차원)
    n_samples, n_features = 100, 10
    
    # 진짜 신호는 3차원
    true_signal = np.random.randn(n_samples, 3)
    # 무작위 변환 행렬
    transform = np.random.randn(3, n_features)
    # 노이즈 추가
    data = true_signal @ transform + 0.1 * np.random.randn(n_samples, n_features)
    
    # PCA 수행
    data_centered = data - np.mean(data, axis=0)
    cov_matrix = np.cov(data_centered.T)
    eigenvals, eigenvecs = np.linalg.eigh(cov_matrix)
    
    # 내림차순 정렬
    idx = np.argsort(eigenvals)[::-1]
    eigenvals = eigenvals[idx]
    eigenvecs = eigenvecs[:, idx]
    
    # 설명된 분산 비율
    explained_variance_ratio = eigenvals / np.sum(eigenvals)
    cumulative_variance = np.cumsum(explained_variance_ratio)
    
    print(f"  처음 3개 주성분의 설명 분산: {explained_variance_ratio[:3]}")
    print(f"  누적 설명 분산: {cumulative_variance[:3]}")
    
    # 차원 축소
    n_components = 3
    data_reduced = data_centered @ eigenvecs[:, :n_components]
    data_reconstructed = data_reduced @ eigenvecs[:, :n_components].T + np.mean(data, axis=0)
    
    # 복원 오차
    reconstruction_error = np.linalg.norm(data - data_reconstructed) / np.linalg.norm(data)
    print(f"  복원 오차 (상대): {reconstruction_error:.4f}")
    
    # 2. 커널 방법의 내적공간 해석
    print("\n2. 커널 방법과 내적공간")
    
    # RBF 커널 행렬 계산
    def rbf_kernel(X1, X2, gamma=1.0):
        """RBF (가우시안) 커널"""
        pairwise_sq_dists = np.sum(X1**2, axis=1, keepdims=True) + \
                           np.sum(X2**2, axis=1) - 2 * X1 @ X2.T
        return np.exp(-gamma * pairwise_sq_dists)
    
    # 작은 데이터셋
    X_small = data[:20, :2]  # 처음 20개 샘플, 2개 특성
    K = rbf_kernel(X_small, X_small, gamma=0.5)
    
    # 커널 행렬의 고유값 분해
    eigenvals_kernel, eigenvecs_kernel = np.linalg.eigh(K)
    eigenvals_kernel = eigenvals_kernel[::-1]  # 내림차순
    eigenvecs_kernel = eigenvecs_kernel[:, ::-1]
    
    print(f"  커널 행렬의 상위 5개 고유값: {eigenvals_kernel[:5]}")
    print(f"  커널 행렬의 대각합 (trace): {np.trace(K):.2f}")
    print(f"  커널 행렬의 조건수: {np.linalg.cond(K):.2f}")
    
    # 3. 코사인 유사도 (정규화된 내적)
    print("\n3. 코사인 유사도")
    
    # 문서-용어 행렬 시뮬레이션
    doc_term_matrix = np.random.randint(0, 10, (5, 8))  # 5개 문서, 8개 용어
    
    # L2 정규화
    doc_norms = np.linalg.norm(doc_term_matrix, axis=1, keepdims=True)
    doc_normalized = doc_term_matrix / (doc_norms + 1e-8)
    
    # 코사인 유사도 행렬
    cosine_similarity = doc_normalized @ doc_normalized.T
    
    print("  문서간 코사인 유사도 행렬:")
    print(cosine_similarity)
    
    print("\n" + "="*50)

def main():
    """메인 함수"""
    print("="*70)
    print("Day 44: 내적공간과 정규직교기저")
    print("고급 선형대수학 - 기하학적 구조가 부여된 벡터 공간")
    print("="*70)
    
    # 1. 내적공간과 공리 검증
    demonstrate_inner_product_spaces()
    
    # 2. 그람-슈미트 방법 비교
    demonstrate_gram_schmidt_methods()
    
    # 3. 직교투영과 최소제곱
    demonstrate_orthogonal_projection()
    
    # 4. 스펙트럼 분해
    demonstrate_spectral_decomposition()
    
    # 5. 함수공간에서의 직교성
    demonstrate_function_orthogonality()
    
    # 6. 포괄적 시각화
    create_comprehensive_visualization()
    
    # 7. 머신러닝 응용
    machine_learning_applications()
    
    print("\n" + "="*70)
    print("내적공간과 정규직교기저 분석 완료!")
    print("="*70)

if __name__ == "__main__":
    main()