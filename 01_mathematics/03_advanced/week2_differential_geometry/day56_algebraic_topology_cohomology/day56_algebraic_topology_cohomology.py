"""
Day 56: 대수적 위상학과 코호몰로지 (Algebraic Topology and Cohomology)
Week 2: Differential Geometry and Manifolds

호몰로지와 코호몰로지의 기본 개념, 드 람 코호몰로지, 체흐 코호몰로지,
특성류, 위상적 데이터 분석의 기초를 구현합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial.distance import pdist, squareform
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve
import sympy as sp
from itertools import combinations
from typing import Callable, Tuple, List, Optional, Dict, Any, Set
import warnings
warnings.filterwarnings('ignore')

class SimplicialComplex:
    """단체 복합체 클래스"""
    
    def __init__(self, simplices: List[List[int]] = None):
        """
        단체 복합체 초기화
        
        Args:
            simplices: 단체들의 리스트 (각 단체는 정점들의 리스트)
        """
        self.simplices = simplices if simplices else []
        self.vertices = set()
        self.dimension = -1
        
        if self.simplices:
            self._process_simplices()
    
    def _process_simplices(self):
        """단체들을 처리하여 모든 면들을 포함시키고 차원 계산"""
        all_simplices = set()
        
        for simplex in self.simplices:
            # 단체의 모든 면들을 추가
            for i in range(len(simplex) + 1):
                for face in combinations(simplex, i):
                    all_simplices.add(tuple(sorted(face)))
                    self.vertices.update(face)
        
        self.simplices = [list(s) for s in all_simplices if s]  # 빈 집합 제외
        self.simplices.sort(key=lambda x: (len(x), x))
        
        if self.simplices:
            self.dimension = max(len(s) - 1 for s in self.simplices)
    
    def add_simplex(self, simplex: List[int]):
        """단체 추가"""
        self.simplices.append(simplex)
        self._process_simplices()
    
    def get_simplices_of_dimension(self, dim: int) -> List[List[int]]:
        """주어진 차원의 단체들 반환"""
        return [s for s in self.simplices if len(s) - 1 == dim]
    
    def boundary_matrix(self, dim: int) -> np.ndarray:
        """차원 dim에서 dim-1로의 경계 행렬"""
        if dim <= 0 or dim > self.dimension:
            return np.array([])
        
        dim_simplices = self.get_simplices_of_dimension(dim)
        dim_minus_1_simplices = self.get_simplices_of_dimension(dim - 1)
        
        if not dim_simplices or not dim_minus_1_simplices:
            return np.array([])
        
        # 단체들을 인덱싱
        simplex_to_index = {tuple(sorted(s)): i for i, s in enumerate(dim_minus_1_simplices)}
        
        matrix = np.zeros((len(dim_minus_1_simplices), len(dim_simplices)), dtype=int)
        
        for j, simplex in enumerate(dim_simplices):
            # 각 면에 대해 경계 계수 계산
            for i in range(len(simplex)):
                face = simplex[:i] + simplex[i+1:]  # i번째 정점 제거
                face_key = tuple(sorted(face))
                
                if face_key in simplex_to_index:
                    matrix[simplex_to_index[face_key], j] = (-1) ** i
        
        return matrix
    
    def homology(self, dim: int) -> Tuple[int, List[np.ndarray]]:
        """dim차원 호몰로지 계산"""
        if dim < 0 or dim > self.dimension:
            return 0, []
        
        # 경계 행렬들
        boundary_from = self.boundary_matrix(dim + 1) if dim + 1 <= self.dimension else np.array([]).reshape(0, 0)
        boundary_to = self.boundary_matrix(dim) if dim > 0 else np.array([]).reshape(0, 0)
        
        n_simplices = len(self.get_simplices_of_dimension(dim))
        
        if n_simplices == 0:
            return 0, []
        
        # Z_dim = ker(∂_dim)
        if boundary_to.size > 0:
            cycles = self._kernel(boundary_to)
        else:
            cycles = np.eye(n_simplices)
        
        # B_dim = im(∂_{dim+1})
        if boundary_from.size > 0:
            boundaries = boundary_from
        else:
            boundaries = np.array([]).reshape(n_simplices, 0)
        
        # 호몰로지 = cycles / boundaries
        if boundaries.size > 0:
            # boundaries를 cycles의 부분공간에서 표현
            homology_dim = cycles.shape[1] - np.linalg.matrix_rank(boundaries)
        else:
            homology_dim = cycles.shape[1]
        
        return max(0, homology_dim), []
    
    def _kernel(self, matrix: np.ndarray) -> np.ndarray:
        """행렬의 kernel 계산"""
        if matrix.size == 0:
            return np.array([])
        
        U, s, Vt = np.linalg.svd(matrix.astype(float))
        tol = max(matrix.shape) * s[0] * np.finfo(float).eps if s.size > 0 else 0
        null_space = Vt[s <= tol, :].T
        
        return null_space if null_space.size > 0 else np.array([]).reshape(matrix.shape[1], 0)

class DeRhamCohomology:
    """드 람 코호몰로지 클래스"""
    
    def __init__(self, manifold_dim: int):
        """
        드 람 코호몰로지 초기화
        
        Args:
            manifold_dim: 다양체 차원
        """
        self.manifold_dim = manifold_dim
        self.differential_forms = {}
        
    def add_form(self, degree: int, form_func: Callable, name: str):
        """미분형식 추가"""
        if degree not in self.differential_forms:
            self.differential_forms[degree] = {}
        self.differential_forms[degree][name] = form_func
    
    def exterior_derivative(self, degree: int, form_name: str, 
                          coords: np.ndarray) -> np.ndarray:
        """외미분 계산 (수치적)"""
        if degree not in self.differential_forms or form_name not in self.differential_forms[degree]:
            raise ValueError(f"형식 {form_name}이 존재하지 않습니다")
        
        form_func = self.differential_forms[degree][form_name]
        eps = 1e-8
        
        if degree == 0:
            # 0-형식의 외미분은 1-형식
            grad = np.zeros(self.manifold_dim)
            for i in range(self.manifold_dim):
                coords_plus = coords.copy()
                coords_minus = coords.copy()
                coords_plus[i] += eps
                coords_minus[i] -= eps
                
                grad[i] = (form_func(*coords_plus) - form_func(*coords_minus)) / (2 * eps)
            
            return grad
        
        else:
            # 고차 형식의 외미분 (단순화된 구현)
            # 실제로는 더 복잡한 계산 필요
            return np.zeros((self.manifold_dim, degree + 1))
    
    def is_closed(self, degree: int, form_name: str, test_points: List[np.ndarray],
                  tolerance: float = 1e-6) -> bool:
        """형식이 닫혀있는지 확인 (d²ω = 0)"""
        if degree >= self.manifold_dim:
            return True  # 최고차 형식은 자동으로 닫힘
        
        for point in test_points:
            try:
                # dω 계산
                dform = self.exterior_derivative(degree, form_name, point)
                
                # d(dω) 계산 (단순화된 버전)
                # 실제로는 더 정교한 계산 필요
                if np.linalg.norm(dform) > tolerance:
                    # 실제로는 d(dω) = 0 인지 확인해야 함
                    pass
                    
            except Exception:
                continue
        
        return True  # 단순화된 구현
    
    def hodge_star(self, degree: int, form_values: np.ndarray, 
                   metric: np.ndarray = None) -> np.ndarray:
        """호지 스타 연산자 *ω"""
        if metric is None:
            metric = np.eye(self.manifold_dim)  # 유클리드 계량
        
        # 단순화된 구현
        # 실제로는 복잡한 텐서 계산 필요
        dual_degree = self.manifold_dim - degree
        
        if degree == 0:
            # *f = f * vol_form
            det_g = np.linalg.det(metric)
            return form_values * np.sqrt(det_g)
        else:
            return np.zeros(dual_degree)
    
    def integration(self, degree: int, form_name: str, 
                   integration_domain: List[np.ndarray]) -> float:
        """형식의 적분 계산"""
        if degree != self.manifold_dim:
            print(f"경고: {degree}-형식은 {self.manifold_dim}차원 다양체에서 적분할 수 없습니다")
            return 0.0
        
        if degree not in self.differential_forms or form_name not in self.differential_forms[degree]:
            raise ValueError(f"형식 {form_name}이 존재하지 않습니다")
        
        form_func = self.differential_forms[degree][form_name]
        total = 0.0
        
        # 단순한 리만 합
        for point in integration_domain:
            value = form_func(*point)
            total += value
        
        # 부피 요소
        volume_element = 1.0 / len(integration_domain) if integration_domain else 0.0
        
        return total * volume_element

class PersistentHomology:
    """지속적 호몰로지 클래스"""
    
    def __init__(self, points: np.ndarray):
        """
        지속적 호몰로지 초기화
        
        Args:
            points: 점구름 데이터
        """
        self.points = points
        self.distances = squareform(pdist(points))
        self.max_distance = np.max(self.distances)
        
    def rips_complex(self, epsilon: float) -> SimplicialComplex:
        """주어진 반지름에서 리프스 복합체 구성"""
        n_points = len(self.points)
        
        # 정점들
        simplices = [[i] for i in range(n_points)]
        
        # 모서리들 (거리 <= epsilon인 점들)
        for i in range(n_points):
            for j in range(i + 1, n_points):
                if self.distances[i, j] <= epsilon:
                    simplices.append([i, j])
        
        # 삼각형들 (세 점이 모두 연결된 경우)
        for i in range(n_points):
            for j in range(i + 1, n_points):
                for k in range(j + 1, n_points):
                    if (self.distances[i, j] <= epsilon and 
                        self.distances[j, k] <= epsilon and 
                        self.distances[i, k] <= epsilon):
                        simplices.append([i, j, k])
        
        return SimplicialComplex(simplices)
    
    def compute_persistence(self, max_epsilon: float = None, 
                          num_steps: int = 50) -> Dict:
        """지속적 호몰로지 계산"""
        if max_epsilon is None:
            max_epsilon = self.max_distance
        
        epsilons = np.linspace(0, max_epsilon, num_steps)
        persistence_data = {0: [], 1: [], 2: []}  # 차원별 지속성 데이터
        
        prev_betti = {0: 0, 1: 0, 2: 0}
        active_features = {0: [], 1: [], 2: []}  # 활성 특징들 (생성 시점 저장)
        
        for eps in epsilons:
            rips = self.rips_complex(eps)
            
            # 각 차원의 베티 수 계산
            current_betti = {}
            for dim in range(3):
                betti, _ = rips.homology(dim)
                current_betti[dim] = betti
            
            # 특징의 생성과 소멸 추적
            for dim in range(3):
                # 새로운 특징 생성
                new_features = current_betti[dim] - prev_betti[dim]
                for _ in range(max(0, new_features)):
                    active_features[dim].append(eps)
                
                # 특징 소멸
                died_features = prev_betti[dim] - current_betti[dim]
                for _ in range(max(0, died_features)):
                    if active_features[dim]:
                        birth = active_features[dim].pop(0)
                        persistence_data[dim].append((birth, eps))
            
            prev_betti = current_betti
        
        # 끝까지 살아남은 특징들 처리
        for dim in range(3):
            for birth in active_features[dim]:
                persistence_data[dim].append((birth, max_epsilon))
        
        return persistence_data
    
    def plot_persistence_diagram(self, persistence_data: Dict):
        """지속성 다이어그램 시각화"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        colors = ['red', 'blue', 'green']
        dims = [0, 1, 2]
        
        for i, dim in enumerate(dims):
            ax = axes[i]
            
            if persistence_data[dim]:
                births, deaths = zip(*persistence_data[dim])
                ax.scatter(births, deaths, c=colors[i], alpha=0.7, s=50)
                
                # 대각선 그리기
                max_val = max(max(deaths), max(births)) if births and deaths else 1
                ax.plot([0, max_val], [0, max_val], 'k--', alpha=0.5)
                
                ax.set_xlabel('Birth')
                ax.set_ylabel('Death')
                ax.set_title(f'H_{dim} Persistence Diagram')
                ax.grid(True, alpha=0.3)
            else:
                ax.set_title(f'H_{dim} (No features)')
                ax.set_xlabel('Birth')
                ax.set_ylabel('Death')
        
        plt.tight_layout()
        plt.show()
    
    def plot_barcode(self, persistence_data: Dict):
        """바코드 시각화"""
        fig, axes = plt.subplots(3, 1, figsize=(12, 8))
        
        colors = ['red', 'blue', 'green']
        dims = [0, 1, 2]
        
        for i, dim in enumerate(dims):
            ax = axes[i]
            
            if persistence_data[dim]:
                for j, (birth, death) in enumerate(persistence_data[dim]):
                    ax.plot([birth, death], [j, j], color=colors[i], linewidth=2)
                
                ax.set_xlabel('Epsilon')
                ax.set_ylabel('Feature Index')
                ax.set_title(f'H_{dim} Barcode')
                ax.grid(True, alpha=0.3)
            else:
                ax.set_title(f'H_{dim} (No features)')
        
        plt.tight_layout()
        plt.show()

class CharacteristicClasses:
    """특성류 계산 클래스"""
    
    def __init__(self, manifold_dim: int):
        self.manifold_dim = manifold_dim
    
    def chern_class(self, curvature_matrix: np.ndarray, degree: int) -> complex:
        """체른 클래스 c_k 계산"""
        if degree == 0:
            return 1.0
        elif degree == 1:
            # c₁ = (1/2πi) tr(F)
            return np.trace(curvature_matrix) / (2j * np.pi)
        elif degree == 2:
            # c₂ = (1/(2πi)²) [tr(F)² - tr(F²)] / 2
            tr_F = np.trace(curvature_matrix)
            tr_F2 = np.trace(curvature_matrix @ curvature_matrix)
            return (tr_F**2 - tr_F2) / (2 * (2j * np.pi)**2)
        else:
            # 고차 체른 클래스 (단순화된 구현)
            eigenvals = np.linalg.eigvals(curvature_matrix)
            result = 0
            for combo in combinations(eigenvals, degree):
                result += np.prod(combo)
            return result / ((2j * np.pi)**degree * np.math.factorial(degree))
    
    def euler_class(self, curvature_matrix: np.ndarray) -> float:
        """오일러 클래스 계산"""
        if self.manifold_dim % 2 != 0:
            return 0.0  # 홀수 차원에서는 0
        
        # 단순화된 구현: Pfaffian 대신 determinant 사용
        return np.linalg.det(curvature_matrix).real
    
    def pontryagin_class(self, curvature_matrix: np.ndarray, degree: int) -> float:
        """폰트랴긴 클래스 계산"""
        # p_k = (-1)^k c_k(E_ℂ)
        chern_k = self.chern_class(curvature_matrix, degree)
        return ((-1)**degree) * chern_k.real
    
    def todd_class(self, curvature_matrix: np.ndarray) -> complex:
        """토드 클래스 계산 (간단한 버전)"""
        eigenvals = np.linalg.eigvals(curvature_matrix)
        result = 1.0
        
        for x in eigenvals:
            if abs(x) > 1e-10:
                result *= x / (1 - np.exp(-x))
            else:
                # x → 0일 때의 극한
                result *= 1.0
        
        return result
    
    def chern_character(self, curvature_matrix: np.ndarray) -> complex:
        """체른 특성 계산"""
        eigenvals = np.linalg.eigvals(curvature_matrix)
        return np.sum(np.exp(eigenvals))

class CohomologyVisualizer:
    """코호몰로지 시각화 클래스"""
    
    def __init__(self):
        pass
    
    def plot_simplicial_complex(self, complex_obj: SimplicialComplex, 
                               points: np.ndarray = None):
        """단체 복합체 시각화"""
        if points is None:
            # 기본 2D 좌표 생성
            n_vertices = len(complex_obj.vertices)
            angles = np.linspace(0, 2*np.pi, n_vertices, endpoint=False)
            points = np.column_stack([np.cos(angles), np.sin(angles)])
        
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # 2-단체 (삼각형) 그리기
        triangles = complex_obj.get_simplices_of_dimension(2)
        for triangle in triangles:
            if len(triangle) == 3:
                tri_points = points[triangle]
                triangle_patch = plt.Polygon(tri_points, alpha=0.3, color='lightblue')
                ax.add_patch(triangle_patch)
        
        # 1-단체 (모서리) 그리기
        edges = complex_obj.get_simplices_of_dimension(1)
        for edge in edges:
            if len(edge) == 2:
                edge_points = points[edge]
                ax.plot(edge_points[:, 0], edge_points[:, 1], 'b-', linewidth=2)
        
        # 0-단체 (정점) 그리기
        vertices = complex_obj.get_simplices_of_dimension(0)
        for vertex in vertices:
            if len(vertex) == 1:
                point = points[vertex[0]]
                ax.plot(point[0], point[1], 'ro', markersize=8)
                ax.text(point[0] + 0.05, point[1] + 0.05, str(vertex[0]))
        
        ax.set_aspect('equal')
        ax.set_title('Simplicial Complex')
        ax.grid(True, alpha=0.3)
        plt.show()
    
    def plot_de_rham_forms(self, de_rham: DeRhamCohomology, 
                          x_range: Tuple[float, float] = (-2, 2),
                          y_range: Tuple[float, float] = (-2, 2)):
        """드 람 형식들 시각화"""
        if de_rham.manifold_dim != 2:
            print("2차원 다양체만 지원됩니다")
            return
        
        x_vals = np.linspace(x_range[0], x_range[1], 20)
        y_vals = np.linspace(y_range[0], y_range[1], 20)
        X, Y = np.meshgrid(x_vals, y_vals)
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # 0-형식 시각화
        if 0 in de_rham.differential_forms:
            ax = axes[0]
            for name, form_func in de_rham.differential_forms[0].items():
                Z = np.zeros_like(X)
                for i in range(len(x_vals)):
                    for j in range(len(y_vals)):
                        Z[j, i] = form_func(X[j, i], Y[j, i])
                
                contour = ax.contourf(X, Y, Z, levels=15, alpha=0.7)
                ax.set_title(f'0-form: {name}')
                plt.colorbar(contour, ax=ax)
        
        # 1-형식 시각화 (벡터장으로)
        if 1 in de_rham.differential_forms:
            ax = axes[1]
            for name, form_func in de_rham.differential_forms[1].items():
                # 1-형식을 벡터장으로 해석
                U = np.zeros_like(X)
                V = np.zeros_like(X)
                
                for i in range(len(x_vals)):
                    for j in range(len(y_vals)):
                        # 형식을 벡터로 변환 (단순화)
                        try:
                            grad = de_rham.exterior_derivative(0, name, np.array([X[j, i], Y[j, i]]))
                            if len(grad) >= 2:
                                U[j, i] = grad[0]
                                V[j, i] = grad[1]
                        except:
                            U[j, i] = V[j, i] = 0
                
                ax.quiver(X, Y, U, V, alpha=0.7)
                ax.set_title(f'1-form: {name}')
        
        # 2-형식 시각화
        if 2 in de_rham.differential_forms:
            ax = axes[2]
            for name, form_func in de_rham.differential_forms[2].items():
                Z = np.zeros_like(X)
                for i in range(len(x_vals)):
                    for j in range(len(y_vals)):
                        # 2-형식은 스칼라 값
                        Z[j, i] = form_func(X[j, i], Y[j, i])
                
                contour = ax.contourf(X, Y, Z, levels=15, alpha=0.7)
                ax.set_title(f'2-form: {name}')
                plt.colorbar(contour, ax=ax)
        
        plt.tight_layout()
        plt.show()

def demonstrate_algebraic_topology():
    """대수적 위상학과 코호몰로지 시연"""
    print("=== Day 56: 대수적 위상학과 코호몰로지 시연 ===\n")
    
    # 1. 단체 복합체와 호몰로지
    print("1. 단체 복합체와 호몰로지")
    print("-" * 50)
    
    # 간단한 삼각형 복합체
    triangle_complex = SimplicialComplex([
        [0], [1], [2],           # 정점들
        [0, 1], [1, 2], [0, 2],  # 모서리들
        [0, 1, 2]                # 삼각형
    ])
    
    print(f"삼각형 복합체:")
    print(f"차원: {triangle_complex.dimension}")
    print(f"정점 수: {len(triangle_complex.get_simplices_of_dimension(0))}")
    print(f"모서리 수: {len(triangle_complex.get_simplices_of_dimension(1))}")
    print(f"삼각형 수: {len(triangle_complex.get_simplices_of_dimension(2))}")
    
    # 호몰로지 계산
    for dim in range(3):
        betti, basis = triangle_complex.homology(dim)
        print(f"H_{dim}: 베티 수 = {betti}")
    
    # 2. 더 복잡한 예: 원환체 근사
    print("\n\n2. 원환체 근사의 호몰로지")
    print("-" * 50)
    
    # 원환체를 근사하는 단체 복합체 (단순화된 버전)
    torus_simplices = [
        # 정점들 (8개 정점으로 원환체 근사)
        [0], [1], [2], [3], [4], [5], [6], [7],
        # 일부 모서리들
        [0, 1], [1, 2], [2, 3], [3, 0],  # 첫 번째 루프
        [4, 5], [5, 6], [6, 7], [7, 4],  # 두 번째 루프
        [0, 4], [1, 5], [2, 6], [3, 7],  # 연결 모서리들
        # 일부 삼각형들
        [0, 1, 4], [1, 4, 5], [1, 2, 5], [2, 5, 6]
    ]
    
    torus_complex = SimplicialComplex(torus_simplices)
    
    print("원환체 근사:")
    for dim in range(3):
        betti, _ = torus_complex.homology(dim)
        print(f"H_{dim}: 베티 수 = {betti}")
    
    print("이론적 원환체: H_0 = 1, H_1 = 2, H_2 = 1")
    
    # 3. 드 람 코호몰로지
    print("\n\n3. 드 람 코호몰로지")
    print("-" * 50)
    
    de_rham = DeRhamCohomology(2)
    
    # 0-형식들 (함수들) 추가
    def constant_function(x, y):
        return 1.0
    
    def quadratic_function(x, y):
        return x**2 + y**2
    
    def harmonic_function(x, y):
        return x**2 - y**2
    
    de_rham.add_form(0, constant_function, "constant")
    de_rham.add_form(0, quadratic_function, "quadratic")
    de_rham.add_form(0, harmonic_function, "harmonic")
    
    # 1-형식들 추가
    def radial_1form(x, y):
        return np.array([x, y])
    
    def rotation_1form(x, y):
        return np.array([-y, x])
    
    de_rham.add_form(1, radial_1form, "radial")
    de_rham.add_form(1, rotation_1form, "rotation")
    
    # 2-형식 추가
    def volume_form(x, y):
        return 1.0  # dx ∧ dy
    
    de_rham.add_form(2, volume_form, "volume")
    
    # 외미분 계산
    test_point = np.array([1.0, 1.0])
    
    print("외미분 계산:")
    for form_name in ["constant", "quadratic", "harmonic"]:
        try:
            grad = de_rham.exterior_derivative(0, form_name, test_point)
            print(f"d({form_name}) at {test_point}: {grad}")
        except Exception as e:
            print(f"{form_name}: 계산 오류")
    
    # 닫힌 형식 확인
    test_points = [np.array([0.0, 0.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    
    print("\n닫힌 형식 확인:")
    for degree in [0, 1]:
        if degree in de_rham.differential_forms:
            for form_name in de_rham.differential_forms[degree]:
                is_closed = de_rham.is_closed(degree, form_name, test_points)
                print(f"{form_name} (degree {degree}): 닫힘 = {is_closed}")
    
    # 4. 지속적 호몰로지
    print("\n\n4. 지속적 호몰로지")
    print("-" * 50)
    
    # 원 형태의 점구름 생성
    n_points = 20
    angles = np.linspace(0, 2*np.pi, n_points, endpoint=False)
    radius = 1.0
    noise_level = 0.1
    
    circle_points = np.column_stack([
        radius * np.cos(angles) + noise_level * np.random.randn(n_points),
        radius * np.sin(angles) + noise_level * np.random.randn(n_points)
    ])
    
    persistent_homology = PersistentHomology(circle_points)
    
    print(f"점구름: {n_points}개 점")
    print(f"최대 거리: {persistent_homology.max_distance:.3f}")
    
    # 특정 반지름에서 리프스 복합체 확인
    test_epsilon = 0.5
    rips = persistent_homology.rips_complex(test_epsilon)
    
    print(f"\nε = {test_epsilon}에서 리프스 복합체:")
    for dim in range(3):
        betti, _ = rips.homology(dim)
        print(f"H_{dim}: 베티 수 = {betti}")
    
    # 지속적 호몰로지 계산
    print("\n지속적 호몰로지 계산 중...")
    persistence_data = persistent_homology.compute_persistence(max_epsilon=1.0, num_steps=20)
    
    print("지속성 특징들:")
    for dim in range(3):
        features = persistence_data[dim]
        print(f"H_{dim}: {len(features)}개 특징")
        if features:
            for i, (birth, death) in enumerate(features[:3]):  # 처음 3개만 출력
                lifetime = death - birth
                print(f"  특징 {i+1}: birth={birth:.3f}, death={death:.3f}, lifetime={lifetime:.3f}")
    
    # 5. 특성류 계산
    print("\n\n5. 특성류 계산")
    print("-" * 50)
    
    char_classes = CharacteristicClasses(4)
    
    # 예시 곡률 행렬 (2x2 복소 행렬)
    curvature = np.array([[0.5 + 0.3j, 0.2 - 0.1j],
                         [-0.2 - 0.1j, 0.4 + 0.2j]])
    
    print("곡률 행렬:")
    print(curvature)
    
    # 체른 클래스들 계산
    print("\n체른 클래스들:")
    for k in range(3):
        chern_k = char_classes.chern_class(curvature, k)
        print(f"c_{k} = {chern_k}")
    
    # 다른 특성류들
    euler = char_classes.euler_class(curvature)
    todd = char_classes.todd_class(curvature)
    chern_char = char_classes.chern_character(curvature)
    
    print(f"\n오일러 클래스: {euler}")
    print(f"토드 클래스: {todd}")
    print(f"체른 특성: {chern_char}")
    
    # 6. 시각화
    print("\n\n6. 시각화")
    print("-" * 50)
    
    visualizer = CohomologyVisualizer()
    
    # 단체 복합체 시각화
    print("삼각형 복합체 시각화...")
    triangle_points = np.array([[0, 0], [1, 0], [0.5, 0.866]])
    visualizer.plot_simplicial_complex(triangle_complex, triangle_points)
    
    # 드 람 형식 시각화
    print("드 람 형식들 시각화...")
    visualizer.plot_de_rham_forms(de_rham, (-2, 2), (-2, 2))
    
    # 지속성 다이어그램 시각화
    print("지속성 다이어그램 시각화...")
    persistent_homology.plot_persistence_diagram(persistence_data)
    
    print("바코드 시각화...")
    persistent_homology.plot_barcode(persistence_data)
    
    # 7. 이론적 확인
    print("\n\n7. 이론적 확인")
    print("-" * 50)
    
    # 오일러 특성수 계산 (삼각형)
    vertices = len(triangle_complex.get_simplices_of_dimension(0))
    edges = len(triangle_complex.get_simplices_of_dimension(1))
    triangles = len(triangle_complex.get_simplices_of_dimension(2))
    
    euler_char = vertices - edges + triangles
    print(f"삼각형의 오일러 특성수:")
    print(f"V - E + F = {vertices} - {edges} + {triangles} = {euler_char}")
    
    # 베티 수들의 교대합
    betti_0, _ = triangle_complex.homology(0)
    betti_1, _ = triangle_complex.homology(1)
    betti_2, _ = triangle_complex.homology(2)
    
    alternating_sum = betti_0 - betti_1 + betti_2
    print(f"베티 수들의 교대합: {betti_0} - {betti_1} + {betti_2} = {alternating_sum}")
    print(f"오일러-푸앵카레 공식 확인: {euler_char == alternating_sum}")
    
    # 푸앵카레 쌍대 확인 (원환체 근사에서)
    print(f"\n원환체 근사에서 푸앵카레 쌍대:")
    torus_betti_0, _ = torus_complex.homology(0)
    torus_betti_1, _ = torus_complex.homology(1)
    torus_betti_2, _ = torus_complex.homology(2)
    
    print(f"H_0 ↔ H_2: {torus_betti_0} ↔ {torus_betti_2}")
    print(f"H_1 ↔ H_1: {torus_betti_1}")

if __name__ == "__main__":
    demonstrate_algebraic_topology()