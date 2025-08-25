"""
Day 43: 벡터 공간과 부분공간 (Vector Spaces and Subspaces)
고급 선형대수학 - 추상적 벡터 공간의 이론과 구현

주요 내용:
1. 추상적 벡터 공간의 구현과 검증
2. 다양한 벡터 공간 예시들
3. 부분공간의 판정과 생성
4. 선형독립성과 기저 찾기
5. 차원 계산과 직합 분해
6. 그람-슈미트 정규직교화
7. 실제 응용 예시들
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.linalg import orth, null_space
from scipy.sparse import csr_matrix
import sympy as sp
from abc import ABC, abstractmethod
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8')
np.random.seed(42)

class AbstractVectorSpace(ABC):
    """추상적 벡터 공간의 기본 클래스"""
    
    @abstractmethod
    def add(self, u, v):
        """벡터 덧셈: u + v"""
        pass
    
    @abstractmethod
    def scalar_mult(self, a, v):
        """스칼라 곱: a * v"""
        pass
    
    @abstractmethod
    def zero_vector(self):
        """영벡터 반환"""
        pass
    
    @abstractmethod
    def negative(self, v):
        """음벡터: -v"""
        pass
    
    def verify_axioms(self, test_vectors, test_scalars):
        """벡터 공간 공리 검증"""
        u, v, w = test_vectors[:3]
        a, b = test_scalars[:2]
        zero = self.zero_vector()
        
        axioms = {}
        tolerance = 1e-10
        
        # 1. 결합법칙: (u + v) + w = u + (v + w)
        left = self.add(self.add(u, v), w)
        right = self.add(u, self.add(v, w))
        axioms['associativity'] = self._vectors_equal(left, right, tolerance)
        
        # 2. 교환법칙: u + v = v + u
        left = self.add(u, v)
        right = self.add(v, u)
        axioms['commutativity'] = self._vectors_equal(left, right, tolerance)
        
        # 3. 영벡터: v + 0 = v
        result = self.add(v, zero)
        axioms['zero_element'] = self._vectors_equal(v, result, tolerance)
        
        # 4. 역원: v + (-v) = 0
        neg_v = self.negative(v)
        result = self.add(v, neg_v)
        axioms['inverse_element'] = self._vectors_equal(result, zero, tolerance)
        
        # 5. 스칼라 결합법칙: a(bv) = (ab)v
        left = self.scalar_mult(a, self.scalar_mult(b, v))
        right = self.scalar_mult(a * b, v)
        axioms['scalar_associativity'] = self._vectors_equal(left, right, tolerance)
        
        # 6. 스칼라 항등원: 1v = v
        result = self.scalar_mult(1, v)
        axioms['scalar_identity'] = self._vectors_equal(v, result, tolerance)
        
        # 7. 벡터 분배법칙: a(u + v) = au + av
        left = self.scalar_mult(a, self.add(u, v))
        right = self.add(self.scalar_mult(a, u), self.scalar_mult(a, v))
        axioms['vector_distributivity'] = self._vectors_equal(left, right, tolerance)
        
        # 8. 스칼라 분배법칙: (a + b)v = av + bv
        left = self.scalar_mult(a + b, v)
        right = self.add(self.scalar_mult(a, v), self.scalar_mult(b, v))
        axioms['scalar_distributivity'] = self._vectors_equal(left, right, tolerance)
        
        return axioms
    
    @abstractmethod
    def _vectors_equal(self, v1, v2, tolerance):
        """벡터 동등성 검사"""
        pass

class EuclideanSpace(AbstractVectorSpace):
    """유클리드 공간 R^n"""
    
    def __init__(self, dimension):
        self.dim = dimension
        
    def add(self, u, v):
        return u + v
    
    def scalar_mult(self, a, v):
        return a * v
    
    def zero_vector(self):
        return np.zeros(self.dim)
    
    def negative(self, v):
        return -v
    
    def _vectors_equal(self, v1, v2, tolerance):
        return np.allclose(v1, v2, atol=tolerance)
    
    def random_vector(self):
        """임의 벡터 생성"""
        return np.random.randn(self.dim)

class PolynomialSpace(AbstractVectorSpace):
    """다항식 공간 P_n"""
    
    def __init__(self, max_degree):
        self.max_degree = max_degree
        
    def add(self, u, v):
        # 다항식을 계수 벡터로 표현
        result = np.zeros(self.max_degree + 1)
        result[:len(u)] += u
        result[:len(v)] += v
        return result
    
    def scalar_mult(self, a, v):
        return a * v
    
    def zero_vector(self):
        return np.zeros(self.max_degree + 1)
    
    def negative(self, v):
        return -v
    
    def _vectors_equal(self, v1, v2, tolerance):
        # 길이를 맞춤
        max_len = max(len(v1), len(v2))
        v1_padded = np.pad(v1, (0, max_len - len(v1)))
        v2_padded = np.pad(v2, (0, max_len - len(v2)))
        return np.allclose(v1_padded, v2_padded, atol=tolerance)
    
    def random_polynomial(self):
        """임의 다항식 생성 (계수 벡터로)"""
        coeffs = np.random.randn(np.random.randint(1, self.max_degree + 2))
        return coeffs
    
    def evaluate_polynomial(self, coeffs, x):
        """다항식 평가"""
        return np.polyval(coeffs[::-1], x)

class MatrixSpace(AbstractVectorSpace):
    """행렬 공간 M_{m×n}"""
    
    def __init__(self, m, n):
        self.m = m
        self.n = n
        
    def add(self, u, v):
        return u + v
    
    def scalar_mult(self, a, v):
        return a * v
    
    def zero_vector(self):
        return np.zeros((self.m, self.n))
    
    def negative(self, v):
        return -v
    
    def _vectors_equal(self, v1, v2, tolerance):
        return np.allclose(v1, v2, atol=tolerance)
    
    def random_matrix(self):
        """임의 행렬 생성"""
        return np.random.randn(self.m, self.n)

class SubspaceAnalyzer:
    """부분공간 분석 도구"""
    
    def __init__(self, ambient_space):
        self.ambient_space = ambient_space
        
    def is_subspace(self, vectors):
        """주어진 벡터들이 생성하는 집합이 부분공간인지 확인"""
        if len(vectors) == 0:
            return False
            
        # 1. 영벡터 포함 여부
        zero = self.ambient_space.zero_vector()
        contains_zero = self._can_express_as_linear_combination(zero, vectors)
        
        # 2. 덧셈에 대해 닫혀있는지
        closed_under_addition = True
        for i in range(min(3, len(vectors))):  # 샘플 테스트
            for j in range(i+1, min(3, len(vectors))):
                sum_vec = self.ambient_space.add(vectors[i], vectors[j])
                if not self._can_express_as_linear_combination(sum_vec, vectors):
                    closed_under_addition = False
                    break
            if not closed_under_addition:
                break
                
        # 3. 스칼라 곱에 대해 닫혀있는지
        closed_under_scalar_mult = True
        test_scalars = [2, -1, 0.5]
        for vec in vectors[:2]:  # 샘플 테스트
            for scalar in test_scalars:
                scaled_vec = self.ambient_space.scalar_mult(scalar, vec)
                if not self._can_express_as_linear_combination(scaled_vec, vectors):
                    closed_under_scalar_mult = False
                    break
            if not closed_under_scalar_mult:
                break
        
        return contains_zero and closed_under_addition and closed_under_scalar_mult
    
    def _can_express_as_linear_combination(self, target, basis_vectors):
        """target이 basis_vectors의 선형결합으로 표현 가능한지"""
        if len(basis_vectors) == 0:
            return np.allclose(target, self.ambient_space.zero_vector())
        
        # 행렬 형태로 변환하여 최소제곱 해를 구함
        if isinstance(target, np.ndarray) and target.ndim == 1:
            # 벡터인 경우
            A = np.column_stack([v.flatten() if hasattr(v, 'flatten') else v 
                               for v in basis_vectors])
            b = target.flatten() if hasattr(target, 'flatten') else target
        else:
            # 행렬인 경우
            A = np.column_stack([v.flatten() for v in basis_vectors])
            b = target.flatten()
        
        try:
            # 최소제곱해 구하기
            coeffs, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)
            
            # 재구성해서 확인
            reconstructed = sum(c * vec for c, vec in zip(coeffs, basis_vectors))
            return self.ambient_space._vectors_equal(target, reconstructed, 1e-10)
        except:
            return False
    
    def find_basis(self, vectors):
        """주어진 벡터들로부터 기저 찾기"""
        if len(vectors) == 0:
            return []
        
        # 벡터들을 행렬로 변환
        if isinstance(vectors[0], np.ndarray) and vectors[0].ndim == 1:
            matrix = np.column_stack(vectors)
        else:
            matrix = np.column_stack([v.flatten() for v in vectors])
        
        # QR 분해를 이용한 기저 찾기
        Q, R = np.linalg.qr(matrix)
        
        # R의 대각성분이 0이 아닌 열들의 인덱스
        tolerance = 1e-12
        pivot_cols = []
        for i in range(min(R.shape)):
            if abs(R[i, i]) > tolerance:
                pivot_cols.append(i)
        
        return [vectors[i] for i in pivot_cols]
    
    def compute_dimension(self, vectors):
        """부분공간의 차원 계산"""
        basis = self.find_basis(vectors)
        return len(basis)

class LinearIndependenceAnalyzer:
    """선형독립성 분석 도구"""
    
    def __init__(self, vector_space):
        self.space = vector_space
        
    def is_linearly_independent(self, vectors):
        """벡터들이 선형독립인지 확인"""
        if len(vectors) == 0:
            return True
            
        # 영벡터가 포함되어 있으면 선형종속
        zero = self.space.zero_vector()
        for vec in vectors:
            if self.space._vectors_equal(vec, zero, 1e-12):
                return False
        
        # 행렬로 변환
        if isinstance(vectors[0], np.ndarray) and vectors[0].ndim == 1:
            matrix = np.column_stack(vectors)
        else:
            matrix = np.column_stack([v.flatten() for v in vectors])
        
        # 계수(rank) 확인
        rank = np.linalg.matrix_rank(matrix)
        return rank == len(vectors)
    
    def find_linear_dependence(self, vectors):
        """선형종속 관계 찾기"""
        if self.is_linearly_independent(vectors):
            return None, None
        
        # 행렬로 변환
        if isinstance(vectors[0], np.ndarray) and vectors[0].ndim == 1:
            A = np.column_stack(vectors)
        else:
            A = np.column_stack([v.flatten() for v in vectors])
        
        # 영공간 구하기
        null_vec = null_space(A)
        if null_vec.size > 0:
            coefficients = null_vec[:, 0]
            return coefficients, f"선형종속 관계: " + " + ".join([
                f"{c:.3f}*v{i}" for i, c in enumerate(coefficients) if abs(c) > 1e-10
            ]) + " = 0"
        
        return None, None

class GramSchmidtProcess:
    """그람-슈미트 정규직교화"""
    
    def __init__(self, inner_product=None):
        if inner_product is None:
            self.inner_product = lambda u, v: np.dot(u.flatten(), v.flatten())
        else:
            self.inner_product = inner_product
            
    def norm(self, v):
        """벡터의 노름"""
        return np.sqrt(self.inner_product(v, v))
    
    def orthogonalize(self, vectors):
        """직교화 (정규화 안함)"""
        if len(vectors) == 0:
            return []
        
        orthogonal = [vectors[0]]
        
        for i in range(1, len(vectors)):
            v = vectors[i]
            
            # 이전 직교 벡터들에 대한 투영 제거
            for u in orthogonal:
                projection = (self.inner_product(v, u) / self.inner_product(u, u)) * u
                v = v - projection
            
            # 영벡터가 아니면 추가
            if self.norm(v) > 1e-12:
                orthogonal.append(v)
        
        return orthogonal
    
    def orthonormalize(self, vectors):
        """정규직교화"""
        orthogonal = self.orthogonalize(vectors)
        return [v / self.norm(v) for v in orthogonal]
    
    def qr_decomposition(self, matrix):
        """QR 분해"""
        cols = [matrix[:, i] for i in range(matrix.shape[1])]
        Q_cols = self.orthonormalize(cols)
        
        if len(Q_cols) == 0:
            return np.array([]).reshape(matrix.shape[0], 0), np.array([]).reshape(0, matrix.shape[1])
        
        Q = np.column_stack(Q_cols)
        R = Q.T @ matrix
        
        return Q, R

class DirectSumDecomposer:
    """직합 분해 도구"""
    
    def __init__(self, vector_space):
        self.space = vector_space
        
    def is_direct_sum(self, subspace1_basis, subspace2_basis):
        """두 부분공간이 직합을 이루는지 확인"""
        # 교집합이 {0}인지 확인
        intersection_dim = self._compute_intersection_dimension(
            subspace1_basis, subspace2_basis)
        
        return intersection_dim == 0
    
    def _compute_intersection_dimension(self, basis1, basis2):
        """두 부분공간의 교집합 차원 계산"""
        if len(basis1) == 0 or len(basis2) == 0:
            return 0
        
        # 연립 방정식 Ax = 0을 풀어 교집합 구하기
        A1 = np.column_stack([v.flatten() if hasattr(v, 'flatten') else v for v in basis1])
        A2 = np.column_stack([v.flatten() if hasattr(v, 'flatten') else v for v in basis2])
        
        # [A1 -A2] [x1; x2] = 0 형태로 변환
        A_combined = np.column_stack([A1, -A2])
        
        # 영공간의 차원 계산
        rank = np.linalg.matrix_rank(A_combined)
        nullity = A_combined.shape[1] - rank
        
        return max(0, nullity - len(basis2))
    
    def compute_sum_dimension(self, basis1, basis2):
        """합공간의 차원 계산 (차원 공식 사용)"""
        dim1 = len(basis1)
        dim2 = len(basis2)
        intersection_dim = self._compute_intersection_dimension(basis1, basis2)
        
        return dim1 + dim2 - intersection_dim

def demonstrate_vector_space_axioms():
    """벡터 공간 공리 검증 시연"""
    print("=== 벡터 공간 공리 검증 ===\n")
    
    # 1. 유클리드 공간 R^3
    print("1. 유클리드 공간 R^3")
    euclidean_space = EuclideanSpace(3)
    
    test_vectors = [np.array([1, 2, 3]), np.array([4, 5, 6]), np.array([7, 8, 9])]
    test_scalars = [2, -3]
    
    axioms = euclidean_space.verify_axioms(test_vectors, test_scalars)
    
    for axiom, result in axioms.items():
        status = "✓" if result else "✗"
        print(f"  {axiom}: {status}")
    
    print(f"  모든 공리 만족: {'✓' if all(axioms.values()) else '✗'}")
    
    # 2. 다항식 공간 P_2
    print("\n2. 다항식 공간 P_2")
    poly_space = PolynomialSpace(2)
    
    test_polynomials = [
        np.array([1, 2, 1]),    # 1 + 2x + x^2
        np.array([3, -1]),      # 3 - x
        np.array([0, 0, 2])     # 2x^2
    ]
    
    axioms = poly_space.verify_axioms(test_polynomials, test_scalars)
    
    for axiom, result in axioms.items():
        status = "✓" if result else "✗"
        print(f"  {axiom}: {status}")
    
    print(f"  모든 공리 만족: {'✓' if all(axioms.values()) else '✗'}")
    
    # 3. 행렬 공간 M_2×2
    print("\n3. 행렬 공간 M_2×2")
    matrix_space = MatrixSpace(2, 2)
    
    test_matrices = [
        np.array([[1, 2], [3, 4]]),
        np.array([[5, 6], [7, 8]]),
        np.array([[9, 10], [11, 12]])
    ]
    
    axioms = matrix_space.verify_axioms(test_matrices, test_scalars)
    
    for axiom, result in axioms.items():
        status = "✓" if result else "✗"
        print(f"  {axiom}: {status}")
    
    print(f"  모든 공리 만족: {'✓' if all(axioms.values()) else '✗'}")
    
    print("\n" + "="*50)

def demonstrate_subspace_analysis():
    """부분공간 분석 시연"""
    print("=== 부분공간 분석 ===\n")
    
    # R^3에서의 부분공간 분석
    euclidean_space = EuclideanSpace(3)
    analyzer = SubspaceAnalyzer(euclidean_space)
    
    # 1. 평면 (2차원 부분공간)
    print("1. 평면: x + y + z = 0")
    plane_vectors = [
        np.array([1, -1, 0]),   # x - y = 0, z = 0
        np.array([1, 0, -1])    # x - z = 0, y = 0
    ]
    
    is_subspace = analyzer.is_subspace(plane_vectors)
    basis = analyzer.find_basis(plane_vectors)
    dimension = analyzer.compute_dimension(plane_vectors)
    
    print(f"  부분공간 여부: {is_subspace}")
    print(f"  차원: {dimension}")
    print(f"  기저 벡터 수: {len(basis)}")
    
    # 2. 직선 (1차원 부분공간)
    print("\n2. 직선: t(1, 1, 1)")
    line_vectors = [np.array([1, 1, 1])]
    
    is_subspace = analyzer.is_subspace(line_vectors)
    basis = analyzer.find_basis(line_vectors)
    dimension = analyzer.compute_dimension(line_vectors)
    
    print(f"  부분공간 여부: {is_subspace}")
    print(f"  차원: {dimension}")
    print(f"  기저 벡터 수: {len(basis)}")
    
    # 3. 부분공간이 아닌 경우 (원점을 지나지 않는 평면)
    print("\n3. 평면: x + y + z = 1 (부분공간 아님)")
    # 이 평면 위의 벡터들로 근사
    non_subspace_vectors = [
        np.array([1, 0, 0]),
        np.array([0, 1, 0]),
        np.array([0, 0, 1])
    ]
    
    is_subspace = analyzer.is_subspace(non_subspace_vectors)
    print(f"  부분공간 여부: {is_subspace}")
    
    print("\n" + "="*50)

def demonstrate_linear_independence():
    """선형독립성 분석 시연"""
    print("=== 선형독립성 분석 ===\n")
    
    euclidean_space = EuclideanSpace(3)
    li_analyzer = LinearIndependenceAnalyzer(euclidean_space)
    
    # 1. 선형독립인 경우
    print("1. 선형독립 벡터들")
    independent_vectors = [
        np.array([1, 0, 0]),
        np.array([0, 1, 0]),
        np.array([0, 0, 1])
    ]
    
    is_independent = li_analyzer.is_linearly_independent(independent_vectors)
    print(f"  선형독립 여부: {is_independent}")
    
    if not is_independent:
        coeffs, relation = li_analyzer.find_linear_dependence(independent_vectors)
        if relation:
            print(f"  종속 관계: {relation}")
    
    # 2. 선형종속인 경우
    print("\n2. 선형종속 벡터들")
    dependent_vectors = [
        np.array([1, 2, 3]),
        np.array([2, 4, 6]),    # 첫 번째 벡터의 2배
        np.array([3, 1, 2])
    ]
    
    is_independent = li_analyzer.is_linearly_independent(dependent_vectors)
    print(f"  선형독립 여부: {is_independent}")
    
    if not is_independent:
        coeffs, relation = li_analyzer.find_linear_dependence(dependent_vectors)
        if relation:
            print(f"  종속 관계: {relation}")
    
    # 3. 복잡한 종속 관계
    print("\n3. 복잡한 선형종속 관계")
    complex_vectors = [
        np.array([1, 1, 1]),
        np.array([1, 2, 3]),
        np.array([2, 3, 4])     # v1 + v2의 조합
    ]
    
    is_independent = li_analyzer.is_linearly_independent(complex_vectors)
    print(f"  선형독립 여부: {is_independent}")
    
    if not is_independent:
        coeffs, relation = li_analyzer.find_linear_dependence(complex_vectors)
        if relation:
            print(f"  종속 관계: {relation}")
    
    print("\n" + "="*50)

def demonstrate_gram_schmidt():
    """그람-슈미트 정규직교화 시연"""
    print("=== 그람-슈미트 정규직교화 ===\n")
    
    # 표준 내적 사용
    gs = GramSchmidtProcess()
    
    # 선형독립이지만 직교하지 않는 벡터들
    vectors = [
        np.array([1.0, 1.0, 0.0]),
        np.array([1.0, 0.0, 1.0]),
        np.array([0.0, 1.0, 1.0])
    ]
    
    print("원래 벡터들:")
    for i, v in enumerate(vectors):
        print(f"  v{i+1} = {v}")
    
    # 원래 벡터들 간의 내적 확인
    print("\n원래 벡터들 간의 내적:")
    for i in range(len(vectors)):
        for j in range(i+1, len(vectors)):
            dot_product = gs.inner_product(vectors[i], vectors[j])
            print(f"  <v{i+1}, v{j+1}> = {dot_product:.3f}")
    
    # 직교화
    orthogonal = gs.orthogonalize(vectors)
    
    print("\n직교화된 벡터들:")
    for i, u in enumerate(orthogonal):
        norm = gs.norm(u)
        print(f"  u{i+1} = {u}, ||u{i+1}|| = {norm:.3f}")
    
    print("\n직교화된 벡터들 간의 내적:")
    for i in range(len(orthogonal)):
        for j in range(i+1, len(orthogonal)):
            dot_product = gs.inner_product(orthogonal[i], orthogonal[j])
            print(f"  <u{i+1}, u{j+1}> = {dot_product:.6f}")
    
    # 정규직교화
    orthonormal = gs.orthonormalize(vectors)
    
    print("\n정규직교화된 벡터들:")
    for i, e in enumerate(orthonormal):
        norm = gs.norm(e)
        print(f"  e{i+1} = {e}, ||e{i+1}|| = {norm:.6f}")
    
    print("\n정규직교화된 벡터들 간의 내적:")
    for i in range(len(orthonormal)):
        for j in range(i+1, len(orthonormal)):
            dot_product = gs.inner_product(orthonormal[i], orthonormal[j])
            print(f"  <e{i+1}, e{j+1}> = {dot_product:.6f}")
    
    # QR 분해
    A = np.column_stack(vectors)
    Q, R = gs.qr_decomposition(A)
    
    print(f"\nQR 분해:")
    print(f"Q 행렬:\n{Q}")
    print(f"R 행렬:\n{R}")
    print(f"||A - QR|| = {np.linalg.norm(A - Q @ R):.10f}")
    
    print("\n" + "="*50)

def demonstrate_direct_sum():
    """직합 분해 시연"""
    print("=== 직합 분해 ===\n")
    
    euclidean_space = EuclideanSpace(4)
    decomposer = DirectSumDecomposer(euclidean_space)
    
    # 첫 번째 부분공간의 기저
    subspace1_basis = [
        np.array([1, 0, 0, 0]),
        np.array([0, 1, 0, 0])
    ]
    
    # 두 번째 부분공간의 기저
    subspace2_basis = [
        np.array([0, 0, 1, 0]),
        np.array([0, 0, 0, 1])
    ]
    
    print("부분공간 U의 기저:")
    for i, v in enumerate(subspace1_basis):
        print(f"  u{i+1} = {v}")
    
    print("\n부분공간 W의 기저:")
    for i, v in enumerate(subspace2_basis):
        print(f"  w{i+1} = {v}")
    
    is_direct_sum = decomposer.is_direct_sum(subspace1_basis, subspace2_basis)
    sum_dimension = decomposer.compute_sum_dimension(subspace1_basis, subspace2_basis)
    
    print(f"\n직합 여부: {is_direct_sum}")
    print(f"dim(U) = {len(subspace1_basis)}")
    print(f"dim(W) = {len(subspace2_basis)}")
    print(f"dim(U + W) = {sum_dimension}")
    print(f"차원 공식 확인: dim(U) + dim(W) - dim(U ∩ W) = {len(subspace1_basis) + len(subspace2_basis) - (len(subspace1_basis) + len(subspace2_basis) - sum_dimension)}")
    
    # 교집합이 있는 경우
    print("\n--- 교집합이 있는 경우 ---")
    overlapping_subspace2_basis = [
        np.array([1, 0, 1, 0]),  # U와 겹침
        np.array([0, 0, 0, 1])
    ]
    
    print("수정된 부분공간 W'의 기저:")
    for i, v in enumerate(overlapping_subspace2_basis):
        print(f"  w'{i+1} = {v}")
    
    is_direct_sum_overlap = decomposer.is_direct_sum(subspace1_basis, overlapping_subspace2_basis)
    sum_dimension_overlap = decomposer.compute_sum_dimension(subspace1_basis, overlapping_subspace2_basis)
    
    print(f"\n직합 여부: {is_direct_sum_overlap}")
    print(f"dim(U + W') = {sum_dimension_overlap}")
    
    print("\n" + "="*50)

def create_comprehensive_visualization():
    """포괄적인 시각화"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. 2D 벡터 공간에서의 부분공간
    ax1 = axes[0, 0]
    
    # 원점을 지나는 직선들 (1차원 부분공간)
    x = np.linspace(-3, 3, 100)
    
    # 여러 방향의 직선들
    directions = [(1, 0.5), (1, -0.8), (0.3, 1), (-0.7, 1)]
    colors = ['red', 'blue', 'green', 'orange']
    
    for i, (a, b) in enumerate(directions):
        y = b * x
        ax1.plot(x, y, color=colors[i], alpha=0.7, 
                label=f'Span([{a:.1f}, {b:.1f}])')
        # 기저 벡터 표시
        ax1.arrow(0, 0, a, b, head_width=0.1, head_length=0.1, 
                 fc=colors[i], ec=colors[i])
    
    ax1.set_xlim(-3, 3)
    ax1.set_ylim(-3, 3)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_title('R²에서의 1차원 부분공간들')
    ax1.legend()
    ax1.axhline(y=0, color='k', linewidth=0.5)
    ax1.axvline(x=0, color='k', linewidth=0.5)
    
    # 2. 3D 벡터 공간에서의 평면 (2차원 부분공간)
    ax2 = axes[0, 1]
    
    # 평면의 방정식: x + y - z = 0
    xx, yy = np.meshgrid(np.linspace(-2, 2, 10), np.linspace(-2, 2, 10))
    zz = xx + yy  # z = x + y
    
    ax2 = fig.add_subplot(2, 3, 2, projection='3d')
    ax2.plot_surface(xx, yy, zz, alpha=0.6, color='lightblue')
    
    # 평면의 기저 벡터들
    basis1 = np.array([1, 0, 1])
    basis2 = np.array([0, 1, 1])
    
    ax2.quiver(0, 0, 0, basis1[0], basis1[1], basis1[2], 
              color='red', arrow_length_ratio=0.1, linewidth=3)
    ax2.quiver(0, 0, 0, basis2[0], basis2[1], basis2[2], 
              color='blue', arrow_length_ratio=0.1, linewidth=3)
    
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    ax2.set_title('R³에서의 2차원 부분공간 (평면)')
    
    # 3. 선형독립성 시각화
    ax3 = axes[0, 2]
    
    # 선형독립인 벡터들
    v1 = np.array([1, 0.5])
    v2 = np.array([-0.5, 1])
    
    ax3.arrow(0, 0, v1[0], v1[1], head_width=0.1, head_length=0.1, 
             fc='red', ec='red', linewidth=3, label='v1')
    ax3.arrow(0, 0, v2[0], v2[1], head_width=0.1, head_length=0.1, 
             fc='blue', ec='blue', linewidth=3, label='v2')
    
    # 평행사변형 그리기
    parallelogram = np.array([[0, 0], [v1[0], v1[1]], 
                             [v1[0]+v2[0], v1[1]+v2[1]], [v2[0], v2[1]], [0, 0]])
    ax3.plot(parallelogram[:, 0], parallelogram[:, 1], 'k--', alpha=0.5)
    ax3.fill(parallelogram[:-1, 0], parallelogram[:-1, 1], alpha=0.2, color='yellow')
    
    ax3.set_xlim(-1, 2)
    ax3.set_ylim(-1, 2)
    ax3.grid(True, alpha=0.3)
    ax3.set_xlabel('x')
    ax3.set_ylabel('y')
    ax3.set_title('선형독립 벡터들이 생성하는 평행사변형')
    ax3.legend()
    ax3.axhline(y=0, color='k', linewidth=0.5)
    ax3.axvline(x=0, color='k', linewidth=0.5)
    
    # 4. 그람-슈미트 과정 시각화
    ax4 = axes[1, 0]
    
    # 원래 벡터들
    u1 = np.array([2, 1])
    u2 = np.array([1, 2])
    
    # 직교화 과정
    v1 = u1
    proj = np.dot(u2, v1) / np.dot(v1, v1) * v1
    v2 = u2 - proj
    
    # 정규화
    e1 = v1 / np.linalg.norm(v1)
    e2 = v2 / np.linalg.norm(v2)
    
    # 원래 벡터들
    ax4.arrow(0, 0, u1[0], u1[1], head_width=0.1, head_length=0.1, 
             fc='red', ec='red', linewidth=2, alpha=0.5, label='원래 u1')
    ax4.arrow(0, 0, u2[0], u2[1], head_width=0.1, head_length=0.1, 
             fc='blue', ec='blue', linewidth=2, alpha=0.5, label='원래 u2')
    
    # 정규직교 벡터들
    ax4.arrow(0, 0, e1[0], e1[1], head_width=0.1, head_length=0.1, 
             fc='darkred', ec='darkred', linewidth=3, label='정규직교 e1')
    ax4.arrow(0, 0, e2[0], e2[1], head_width=0.1, head_length=0.1, 
             fc='darkblue', ec='darkblue', linewidth=3, label='정규직교 e2')
    
    # 투영 표시
    ax4.arrow(0, 0, proj[0], proj[1], head_width=0.05, head_length=0.05, 
             fc='gray', ec='gray', linewidth=1, alpha=0.7, label='투영')
    ax4.plot([u2[0], proj[0]], [u2[1], proj[1]], 'g--', alpha=0.7, label='수직성분')
    
    ax4.set_xlim(-0.5, 2.5)
    ax4.set_ylim(-0.5, 2.5)
    ax4.grid(True, alpha=0.3)
    ax4.set_xlabel('x')
    ax4.set_ylabel('y')
    ax4.set_title('그람-슈미트 정규직교화 과정')
    ax4.legend()
    ax4.axhline(y=0, color='k', linewidth=0.5)
    ax4.axvline(x=0, color='k', linewidth=0.5)
    ax4.set_aspect('equal')
    
    # 5. 차원과 기저의 관계
    ax5 = axes[1, 1]
    
    dimensions = [1, 2, 3, 4, 5]
    standard_basis_sizes = dimensions
    
    ax5.bar(dimensions, standard_basis_sizes, alpha=0.7, color='skyblue', 
           label='표준 기저 크기')
    
    # 다른 가능한 기저들의 크기 (항상 같음)
    ax5.bar([d + 0.3 for d in dimensions], standard_basis_sizes, 
           alpha=0.7, color='orange', width=0.3, label='다른 기저 크기')
    
    ax5.set_xlabel('벡터공간의 차원')
    ax5.set_ylabel('기저의 크기')
    ax5.set_title('차원과 기저 크기의 관계')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. 부분공간들의 포함관계
    ax6 = axes[1, 2]
    
    # 동심원으로 포함관계 표현
    circles = []
    dimensions = [0, 1, 2, 3]
    colors = ['black', 'red', 'blue', 'green']
    labels = ['점 {0}', '직선 (1차원)', '평면 (2차원)', '공간 (3차원)']
    
    for i, (dim, color, label) in enumerate(zip(dimensions, colors, labels)):
        if dim == 0:
            ax6.plot(0, 0, 'ko', markersize=8, label=label)
        else:
            circle = plt.Circle((0, 0), dim * 0.8, fill=False, 
                              color=color, linewidth=2, alpha=0.7, label=label)
            ax6.add_patch(circle)
    
    ax6.set_xlim(-3, 3)
    ax6.set_ylim(-3, 3)
    ax6.set_xlabel('x')
    ax6.set_ylabel('y')
    ax6.set_title('부분공간들의 포함관계')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    ax6.set_aspect('equal')
    
    plt.tight_layout()
    plt.show()

def advanced_applications_demo():
    """고급 응용 예시"""
    print("=== 고급 응용 예시 ===\n")
    
    # 1. 함수 공간에서의 응용
    print("1. 함수 공간에서의 근사")
    
    # 다항식 공간에서 sin(x) 근사
    x_points = np.linspace(0, np.pi, 20)
    y_target = np.sin(x_points)
    
    # 다항식 기저: 1, x, x^2, x^3
    degree = 3
    A = np.column_stack([x_points**i for i in range(degree + 1)])
    
    # 최소제곱 해
    coeffs = np.linalg.lstsq(A, y_target, rcond=None)[0]
    
    print(f"다항식 근사 계수: {coeffs}")
    
    # 근사 오차
    y_approx = A @ coeffs
    error = np.linalg.norm(y_target - y_approx)
    print(f"근사 오차: {error:.6f}")
    
    # 2. 이미지 압축에서의 응용
    print("\n2. 이미지 데이터의 부분공간 투영")
    
    # 간단한 8x8 이미지 시뮬레이션
    np.random.seed(42)
    image = np.random.randint(0, 256, (8, 8))
    
    # 이미지를 벡터로 변환
    image_vector = image.flatten()
    
    # 무작위 부분공간에 투영
    projection_dim = 20  # 64차원에서 20차원으로
    random_basis = np.random.randn(64, projection_dim)
    Q, _ = np.linalg.qr(random_basis)  # 정규직교 기저
    
    # 투영
    projected = Q @ (Q.T @ image_vector)
    
    # 압축률과 복원 오차
    compression_ratio = projection_dim / 64
    reconstruction_error = np.linalg.norm(image_vector - projected)
    
    print(f"압축률: {compression_ratio:.2%}")
    print(f"복원 오차: {reconstruction_error:.2f}")
    
    # 3. 머신러닝에서의 특성 공간
    print("\n3. 특성공간에서의 선형분리")
    
    # 2차원 데이터가 원래는 선형분리 불가능
    np.random.seed(42)
    n_points = 100
    
    # 원형 데이터
    angles = np.random.uniform(0, 2*np.pi, n_points)
    radii = np.random.uniform(0.5, 1.5, n_points)
    
    X1 = radii * np.cos(angles)
    X2 = radii * np.sin(angles)
    
    # 내부/외부로 라벨링
    labels = (radii > 1.0).astype(int)
    
    # 고차원 특성공간으로 매핑: [x1, x2, x1^2, x2^2, x1*x2]
    feature_matrix = np.column_stack([
        X1, X2, X1**2, X2**2, X1*X2
    ])
    
    # 새로운 특성공간에서의 선형분리 가능성 확인
    from sklearn.svm import SVC
    svm = SVC(kernel='linear')
    svm.fit(feature_matrix, labels)
    accuracy = svm.score(feature_matrix, labels)
    
    print(f"특성공간에서의 선형분리 정확도: {accuracy:.2%}")
    
    print("\n" + "="*50)

def main():
    """메인 함수"""
    print("="*70)
    print("Day 43: 벡터 공간과 부분공간")
    print("고급 선형대수학 - 추상적 벡터 공간의 이론과 구현")
    print("="*70)
    
    # 1. 벡터 공간 공리 검증
    demonstrate_vector_space_axioms()
    
    # 2. 부분공간 분석
    demonstrate_subspace_analysis()
    
    # 3. 선형독립성 분석
    demonstrate_linear_independence()
    
    # 4. 그람-슈미트 정규직교화
    demonstrate_gram_schmidt()
    
    # 5. 직합 분해
    demonstrate_direct_sum()
    
    # 6. 시각화
    create_comprehensive_visualization()
    
    # 7. 고급 응용
    advanced_applications_demo()
    
    print("\n" + "="*70)
    print("벡터 공간과 부분공간 분석 완료!")
    print("="*70)

if __name__ == "__main__":
    main()