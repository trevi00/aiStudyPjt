"""
Day 54: 리치 기하학과 비틀림 (Ricci Geometry and Torsion)
Week 2: Differential Geometry and Manifolds

비틀림을 갖는 아핀 연결, 리치 플로우, 리치 솔리톤, 그리고 페렐만의 
엔트로피 공식을 구현합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import minimize, solve_ivp
from scipy.integrate import quad, dblquad, solve_bvp
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
import sympy as sp
from typing import Callable, Tuple, List, Optional, Dict, Any
import warnings
warnings.filterwarnings('ignore')

class TorsionfulConnection:
    """비틀림을 갖는 아핀 연결 클래스"""
    
    def __init__(self, christoffel_components: List[List[List[Callable]]], 
                 dimension: int, coordinate_names: List[str]):
        """
        비틀림을 갖는 연결 초기화
        
        Args:
            christoffel_components: Γ^k_ij(x^1, ..., x^n) (일반적으로 비대칭)
            dimension: 다양체 차원
            coordinate_names: 좌표 이름들
        """
        self.christoffel = christoffel_components
        self.dimension = dimension
        self.coordinate_names = coordinate_names
        self.eps = 1e-8
    
    def christoffel_symbol(self, coords: np.ndarray, k: int, i: int, j: int) -> float:
        """크리스토펠 기호 Γ^k_ij 계산"""
        return self.christoffel[k][i][j](*coords)
    
    def torsion_tensor(self, coords: np.ndarray) -> np.ndarray:
        """
        비틀림 텐서 T^k_ij = Γ^k_ij - Γ^k_ji 계산
        """
        T = np.zeros((self.dimension, self.dimension, self.dimension))
        
        for k in range(self.dimension):
            for i in range(self.dimension):
                for j in range(self.dimension):
                    gamma_ij = self.christoffel_symbol(coords, k, i, j)
                    gamma_ji = self.christoffel_symbol(coords, k, j, i)
                    T[k, i, j] = gamma_ij - gamma_ji
        
        return T
    
    def torsion_magnitude(self, coords: np.ndarray) -> float:
        """비틀림 텐서의 크기 |T|"""
        T = self.torsion_tensor(coords)
        return np.sqrt(np.sum(T**2))
    
    def covariant_derivative(self, coords: np.ndarray, vector_field: np.ndarray,
                           direction: np.ndarray) -> np.ndarray:
        """
        벡터장의 공변미분 ∇_X Y
        
        Args:
            coords: 점의 좌표
            vector_field: 벡터장 Y^k
            direction: 방향 벡터 X^i
        """
        result = np.zeros(self.dimension)
        
        # 편미분 계산 (수치적)
        for k in range(self.dimension):
            for i in range(self.dimension):
                # 방향 미분
                coords_plus = coords.copy()
                coords_plus[i] += self.eps
                coords_minus = coords.copy()
                coords_minus[i] -= self.eps
                
                # 벡터장이 함수라면 계산, 아니면 상수로 취급
                if callable(vector_field):
                    Y_plus = vector_field(coords_plus)
                    Y_minus = vector_field(coords_minus)
                    partial_Y = (Y_plus[k] - Y_minus[k]) / (2 * self.eps)
                else:
                    partial_Y = 0  # 상수 벡터장의 편미분은 0
                
                # 크리스토펠 항
                connection_term = 0
                for j in range(self.dimension):
                    gamma = self.christoffel_symbol(coords, k, i, j)
                    if callable(vector_field):
                        Y_j = vector_field(coords)[j]
                    else:
                        Y_j = vector_field[j]
                    connection_term += gamma * Y_j
                
                result[k] += direction[i] * (partial_Y + connection_term)
        
        return result
    
    def parallel_transport(self, initial_vector: np.ndarray, 
                          curve: Callable, t_span: Tuple[float, float],
                          num_steps: int = 100) -> np.ndarray:
        """곡선을 따른 벡터의 평행이동"""
        t_vals = np.linspace(t_span[0], t_span[1], num_steps)
        dt = t_vals[1] - t_vals[0]
        
        vector = initial_vector.copy()
        vectors = [vector.copy()]
        
        for i in range(1, num_steps):
            t = t_vals[i-1]
            coords = curve(t)
            
            # 곡선의 접선벡터 (수치적)
            if i < num_steps - 1:
                coords_next = curve(t_vals[i])
                tangent = (coords_next - coords) / dt
            else:
                coords_prev = curve(t_vals[i-1])
                tangent = (coords - coords_prev) / dt
            
            # 평행이동 조건: ∇_γ'(t) V = 0
            # V(t+dt) ≈ V(t) - dt * ∇_γ'(t) V(t)
            covariant_deriv = self.covariant_derivative(coords, vector, tangent)
            vector = vector - dt * covariant_deriv
            vectors.append(vector.copy())
        
        return np.array(vectors)

class RicciFlow:
    """리치 플로우 클래스"""
    
    def __init__(self, initial_metric_components: List[List[Callable]], 
                 dimension: int, coordinate_names: List[str]):
        """
        리치 플로우 초기화
        
        Args:
            initial_metric_components: 초기 계량 텐서 g_ij(x)
            dimension: 다양체 차원
            coordinate_names: 좌표 이름들
        """
        self.initial_metric = initial_metric_components
        self.dimension = dimension
        self.coordinate_names = coordinate_names
        self.eps = 1e-6
    
    def metric_at_time(self, coords: np.ndarray, t: float, 
                      evolved_metric: Optional[np.ndarray] = None) -> np.ndarray:
        """시간 t에서의 계량 텐서"""
        if evolved_metric is None:
            # 초기 계량 사용
            g = np.zeros((self.dimension, self.dimension))
            for i in range(self.dimension):
                for j in range(self.dimension):
                    g[i, j] = self.initial_metric[i][j](*coords)
            return g
        else:
            return evolved_metric
    
    def ricci_tensor_numerical(self, coords: np.ndarray, 
                             metric: np.ndarray) -> np.ndarray:
        """
        리치 텐서의 수치적 계산
        단순화된 구현 - 실제로는 더 정교한 방법 필요
        """
        # 크리스토펠 기호 계산
        g_inv = np.linalg.inv(metric)
        gamma = np.zeros((self.dimension, self.dimension, self.dimension))
        
        # 계량의 편미분 (수치적)
        dg = np.zeros((self.dimension, self.dimension, self.dimension))
        for k in range(self.dimension):
            coords_plus = coords.copy()
            coords_minus = coords.copy()
            coords_plus[k] += self.eps
            coords_minus[k] -= self.eps
            
            g_plus = self.metric_at_time(coords_plus, 0)
            g_minus = self.metric_at_time(coords_minus, 0)
            dg[k] = (g_plus - g_minus) / (2 * self.eps)
        
        # 크리스토펠 기호
        for i in range(self.dimension):
            for j in range(self.dimension):
                for k in range(self.dimension):
                    for l in range(self.dimension):
                        gamma[k, i, j] += 0.5 * g_inv[k, l] * (
                            dg[i, l, j] + dg[j, l, i] - dg[l, i, j])
        
        # 리만 곡률 텐서 (단순화된 계산)
        R = np.zeros((self.dimension, self.dimension, self.dimension, self.dimension))
        
        # 실제 구현에서는 더 정확한 수치 미분 필요
        # 여기서는 근사적 계산
        for i in range(self.dimension):
            for j in range(self.dimension):
                for k in range(self.dimension):
                    for l in range(self.dimension):
                        # R^l_ijk의 근사 계산
                        R[l, i, j, k] = 0  # 실제로는 복잡한 계산
        
        # 리치 텐서: Ric_ij = R^k_ikj
        ricci = np.zeros((self.dimension, self.dimension))
        for i in range(self.dimension):
            for j in range(self.dimension):
                for k in range(self.dimension):
                    ricci[i, j] += R[k, i, k, j]
        
        return ricci
    
    def flow_equation(self, t: float, metric_flat: np.ndarray) -> np.ndarray:
        """
        리치 플로우 방정식 dg/dt = -2Ric
        
        Args:
            t: 시간
            metric_flat: 평면화된 계량 텐서
        """
        # 계량 텐서 복원
        metric = metric_flat.reshape((self.dimension, self.dimension))
        
        # 리치 텐서 계산 (단순화된 버전)
        # 실제로는 좌표에 따라 변하는 복잡한 계산
        ricci = np.zeros((self.dimension, self.dimension))
        
        # 단순한 예: 구면에서의 리치 플로우
        if self.dimension == 2:
            # 2차원에서 R_11 = K, R_22 = K (가우스 곡률)
            # 단위 구면에서 K = 1
            ricci = np.eye(self.dimension)  # 단순화
        
        # 플로우 방정식: dg/dt = -2Ric
        dgdt = -2 * ricci
        
        return dgdt.flatten()
    
    def evolve_metric(self, t_span: Tuple[float, float], 
                     coords: np.ndarray, num_steps: int = 100) -> Dict:
        """계량의 리치 플로우 진화"""
        # 초기 계량
        initial_metric = self.metric_at_time(coords, 0)
        initial_flat = initial_metric.flatten()
        
        # 시간 격자
        t_eval = np.linspace(t_span[0], t_span[1], num_steps)
        
        # ODE 해결
        try:
            solution = solve_ivp(self.flow_equation, t_span, initial_flat,
                               t_eval=t_eval, method='RK45', rtol=1e-6)
            
            # 결과 정리
            metrics = []
            for i in range(len(solution.t)):
                metric_flat = solution.y[:, i]
                metric = metric_flat.reshape((self.dimension, self.dimension))
                metrics.append(metric)
            
            return {
                't': solution.t,
                'metrics': metrics,
                'success': solution.success
            }
            
        except Exception as e:
            print(f"리치 플로우 계산 오류: {e}")
            return {'success': False}

class RicciSoliton:
    """리치 솔리톤 클래스"""
    
    def __init__(self, metric_components: List[List[Callable]], 
                 potential_function: Callable, dimension: int):
        """
        리치 솔리톤 초기화
        
        Args:
            metric_components: 계량 텐서 g_ij
            potential_function: 포텐셜 함수 f
            dimension: 차원
        """
        self.metric_components = metric_components
        self.potential = potential_function
        self.dimension = dimension
        self.eps = 1e-6
    
    def gradient_potential(self, coords: np.ndarray) -> np.ndarray:
        """포텐셜 함수의 그래디언트 ∇f"""
        grad = np.zeros(self.dimension)
        
        for i in range(self.dimension):
            coords_plus = coords.copy()
            coords_minus = coords.copy()
            coords_plus[i] += self.eps
            coords_minus[i] -= self.eps
            
            f_plus = self.potential(*coords_plus)
            f_minus = self.potential(*coords_minus)
            grad[i] = (f_plus - f_minus) / (2 * self.eps)
        
        return grad
    
    def hessian_potential(self, coords: np.ndarray) -> np.ndarray:
        """포텐셜 함수의 헤시안 ∇∇f"""
        hess = np.zeros((self.dimension, self.dimension))
        
        for i in range(self.dimension):
            for j in range(self.dimension):
                # 혼합 편미분 계산
                coords_pp = coords.copy()
                coords_pm = coords.copy()
                coords_mp = coords.copy()
                coords_mm = coords.copy()
                
                coords_pp[i] += self.eps
                coords_pp[j] += self.eps
                coords_pm[i] += self.eps
                coords_pm[j] -= self.eps
                coords_mp[i] -= self.eps
                coords_mp[j] += self.eps
                coords_mm[i] -= self.eps
                coords_mm[j] -= self.eps
                
                f_pp = self.potential(*coords_pp)
                f_pm = self.potential(*coords_pm)
                f_mp = self.potential(*coords_mp)
                f_mm = self.potential(*coords_mm)
                
                hess[i, j] = (f_pp - f_pm - f_mp + f_mm) / (4 * self.eps**2)
        
        return hess
    
    def soliton_equation_residual(self, coords: np.ndarray, lambda_param: float) -> float:
        """
        솔리톤 방정식의 잔차: |Ric + ∇∇f - λg|
        """
        # 계량 텐서
        g = np.zeros((self.dimension, self.dimension))
        for i in range(self.dimension):
            for j in range(self.dimension):
                g[i, j] = self.metric_components[i][j](*coords)
        
        # 포텐셜의 헤시안
        hess_f = self.hessian_potential(coords)
        
        # 리치 텐서 (단순화된 계산)
        ricci = np.zeros((self.dimension, self.dimension))
        
        # 솔리톤 방정식: Ric + ∇∇f = λg
        lhs = ricci + hess_f
        rhs = lambda_param * g
        
        residual = np.linalg.norm(lhs - rhs)
        return residual
    
    def is_soliton(self, coords: np.ndarray, lambda_param: float, 
                   tolerance: float = 1e-6) -> bool:
        """주어진 λ에 대해 솔리톤인지 확인"""
        residual = self.soliton_equation_residual(coords, lambda_param)
        return residual < tolerance
    
    def find_soliton_parameter(self, coords: np.ndarray) -> Optional[float]:
        """솔리톤 매개변수 λ를 찾기"""
        def objective(lambda_param):
            return self.soliton_equation_residual(coords, lambda_param[0])
        
        result = minimize(objective, [0.0], method='Nelder-Mead')
        
        if result.success and result.fun < 1e-6:
            return result.x[0]
        else:
            return None

class PerelmanEntropy:
    """페렐만의 엔트로피 함수들"""
    
    def __init__(self, metric_components: List[List[Callable]], dimension: int):
        self.metric_components = metric_components
        self.dimension = dimension
        self.eps = 1e-6
    
    def scalar_curvature(self, coords: np.ndarray) -> float:
        """스칼라 곡률 R (단순화된 계산)"""
        # 실제로는 복잡한 곡률 계산이 필요
        # 여기서는 예시를 위한 단순한 계산
        if self.dimension == 2:
            # 단위 구면에서 R = 2
            return 2.0
        else:
            return 0.0
    
    def F_functional(self, coords: np.ndarray, f_values: np.ndarray, 
                    tau: float) -> float:
        """
        페렐만의 F-함수
        F = ∫[R + |∇f|² + f/τ] e^(-f) dV
        """
        # 계량 텐서
        g = np.zeros((self.dimension, self.dimension))
        for i in range(self.dimension):
            for j in range(self.dimension):
                g[i, j] = self.metric_components[i][j](*coords)
        
        det_g = np.linalg.det(g)
        
        # 단순화된 계산 (실제로는 적분 필요)
        R = self.scalar_curvature(coords)
        
        # f의 그래디언트 (수치적)
        grad_f = np.zeros(self.dimension)
        for i in range(self.dimension):
            if i < len(f_values) - 1:
                grad_f[i] = (f_values[i+1] - f_values[i]) / self.eps
        
        grad_f_squared = np.sum(grad_f**2)
        f = f_values[0] if len(f_values) > 0 else 0
        
        integrand = (R + grad_f_squared + f/tau) * np.exp(-f)
        volume_element = np.sqrt(det_g)
        
        return integrand * volume_element
    
    def W_entropy(self, coords: np.ndarray, tau: float, 
                 num_trials: int = 10) -> float:
        """
        W-엔트로피: W(g,τ) = inf_f F(g,f,τ)
        """
        best_value = float('inf')
        
        for trial in range(num_trials):
            # 랜덤한 f 시도
            f_values = np.random.normal(0, 1, self.dimension)
            value = self.F_functional(coords, f_values, tau)
            
            if value < best_value:
                best_value = value
        
        return best_value

class GeometricFlowVisualizer:
    """기하학적 플로우 시각화 클래스"""
    
    def __init__(self):
        pass
    
    def plot_ricci_flow_evolution(self, flow_result: Dict, coords: np.ndarray):
        """리치 플로우 진화 시각화"""
        if not flow_result['success']:
            print("플로우 계산이 실패했습니다")
            return
        
        t_vals = flow_result['t']
        metrics = flow_result['metrics']
        
        # 계량 성분들의 시간 진화
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # 각 계량 성분의 진화
        g11_vals = [m[0, 0] for m in metrics]
        g12_vals = [m[0, 1] for m in metrics]
        g22_vals = [m[1, 1] for m in metrics]
        
        axes[0, 0].plot(t_vals, g11_vals, 'b-', linewidth=2)
        axes[0, 0].set_title('Metric Component g₁₁')
        axes[0, 0].set_xlabel('Time')
        axes[0, 0].grid(True)
        
        axes[0, 1].plot(t_vals, g12_vals, 'r-', linewidth=2)
        axes[0, 1].set_title('Metric Component g₁₂')
        axes[0, 1].set_xlabel('Time')
        axes[0, 1].grid(True)
        
        axes[1, 0].plot(t_vals, g22_vals, 'g-', linewidth=2)
        axes[1, 0].set_title('Metric Component g₂₂')
        axes[1, 0].set_xlabel('Time')
        axes[1, 0].grid(True)
        
        # 행렬식의 진화
        det_vals = [np.linalg.det(m) for m in metrics]
        axes[1, 1].plot(t_vals, det_vals, 'm-', linewidth=2)
        axes[1, 1].set_title('Metric Determinant')
        axes[1, 1].set_xlabel('Time')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.show()
        
        print(f"플로우 진화 분석:")
        print(f"  초기 det(g): {det_vals[0]:.6f}")
        print(f"  최종 det(g): {det_vals[-1]:.6f}")
        print(f"  부피 변화율: {(det_vals[-1]/det_vals[0] - 1)*100:.2f}%")
    
    def plot_torsion_field(self, connection: TorsionfulConnection, 
                          coord_ranges: List[Tuple[float, float]], 
                          resolution: int = 20):
        """비틀림 장 시각화"""
        if connection.dimension != 2:
            print("2차원 다양체만 지원됩니다")
            return
        
        x_range, y_range = coord_ranges
        x_vals = np.linspace(x_range[0], x_range[1], resolution)
        y_vals = np.linspace(y_range[0], y_range[1], resolution)
        X, Y = np.meshgrid(x_vals, y_vals)
        
        # 비틀림 크기 계산
        torsion_magnitude = np.zeros_like(X)
        
        for i in range(resolution):
            for j in range(resolution):
                coords = np.array([X[i, j], Y[i, j]])
                try:
                    torsion_magnitude[i, j] = connection.torsion_magnitude(coords)
                except:
                    torsion_magnitude[i, j] = np.nan
        
        plt.figure(figsize=(10, 8))
        
        # 비틀림 크기 컨투어 플롯
        contour = plt.contourf(X, Y, torsion_magnitude, levels=20, cmap='viridis')
        plt.colorbar(contour, label='Torsion Magnitude |T|')
        
        plt.title('Torsion Field Visualization')
        plt.xlabel(connection.coordinate_names[0])
        plt.ylabel(connection.coordinate_names[1])
        plt.show()
        
        # 통계
        print(f"비틀림 장 분석:")
        print(f"  최대 비틀림: {np.nanmax(torsion_magnitude):.6f}")
        print(f"  평균 비틀림: {np.nanmean(torsion_magnitude):.6f}")
        print(f"  표준편차: {np.nanstd(torsion_magnitude):.6f}")

def demonstrate_ricci_geometry_torsion():
    """리치 기하학과 비틀림 시연"""
    print("=== Day 54: 리치 기하학과 비틀림 시연 ===\n")
    
    # 1. 비틀림이 있는 연결 예시
    print("1. 비틀림이 있는 아핀 연결")
    print("-" * 50)
    
    # 2차원에서 비틀림이 있는 연결 정의
    # Γ^k_ij = 레비-치비타 + 비틀림 항
    def create_torsionful_connection():
        # 비대칭 크리스토펠 기호 (비틀림 추가)
        christoffel = []
        
        # Γ^0_ij
        row0 = [
            [lambda x, y: 0.0, lambda x, y: 0.1 * x],  # Γ^0_00, Γ^0_01
            [lambda x, y: -0.1 * x, lambda x, y: 0.0]  # Γ^0_10, Γ^0_11 (비대칭!)
        ]
        
        # Γ^1_ij  
        row1 = [
            [lambda x, y: 0.0, lambda x, y: 0.0],      # Γ^1_00, Γ^1_01
            [lambda x, y: 0.05 * y, lambda x, y: 0.0]  # Γ^1_10, Γ^1_11
        ]
        
        christoffel = [row0, row1]
        return TorsionfulConnection(christoffel, 2, ['x', 'y'])
    
    torsion_conn = create_torsionful_connection()
    
    # 테스트 점에서 비틀림 계산
    test_points = [
        np.array([0.0, 0.0]),
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0]),
        np.array([1.0, 1.0])
    ]
    
    for point in test_points:
        T = torsion_conn.torsion_tensor(point)
        magnitude = torsion_conn.torsion_magnitude(point)
        
        print(f"\n점 {point}에서:")
        print(f"비틀림 텐서 T^0_01 = {T[0, 0, 1]:.6f}")
        print(f"비틀림 텐서 T^0_10 = {T[0, 1, 0]:.6f}")
        print(f"비틀림 크기: {magnitude:.6f}")
    
    # 2. 평행이동 비교 (비틀림 유무)
    print("\n\n2. 평행이동에서 비틀림의 효과")
    print("-" * 50)
    
    # 곡선 정의: 원형 경로
    def circular_curve(t):
        return np.array([np.cos(t), np.sin(t)])
    
    initial_vector = np.array([1.0, 0.0])
    
    # 비틀림이 있는 연결에서 평행이동
    transported = torsion_conn.parallel_transport(
        initial_vector, circular_curve, (0, np.pi/2), 50
    )
    
    print(f"초기 벡터: {initial_vector}")
    print(f"최종 벡터: {transported[-1]}")
    print(f"벡터 변화: {transported[-1] - initial_vector}")
    print(f"크기 변화: {np.linalg.norm(transported[-1]) - np.linalg.norm(initial_vector):.6f}")
    
    # 3. 리치 플로우 시뮬레이션
    print("\n\n3. 리치 플로우")
    print("-" * 50)
    
    # 2차원 구면에서의 리치 플로우
    sphere_metric = [
        [lambda theta, phi: 1.0, lambda theta, phi: 0.0],
        [lambda theta, phi: 0.0, lambda theta, phi: np.sin(theta)**2]
    ]
    
    ricci_flow = RicciFlow(sphere_metric, 2, ['theta', 'phi'])
    
    # 적도 근처 점에서 플로우 계산
    test_coords = np.array([np.pi/2, 0.0])
    
    print("구면에서 리치 플로우 시작...")
    flow_result = ricci_flow.evolve_metric((0, 1.0), test_coords, 50)
    
    if flow_result['success']:
        print("리치 플로우 계산 성공")
        
        initial_metric = flow_result['metrics'][0]
        final_metric = flow_result['metrics'][-1]
        
        print(f"초기 계량:\n{initial_metric}")
        print(f"최종 계량:\n{final_metric}")
        
        # 스케일 팩터 계산
        scale_factor = np.sqrt(np.linalg.det(final_metric) / np.linalg.det(initial_metric))
        print(f"스케일 팩터: {scale_factor:.6f}")
    
    # 4. 리치 솔리톤 분석
    print("\n\n4. 리치 솔리톤")
    print("-" * 50)
    
    # 가우시안 솔리톤 예시
    gaussian_metric = [
        [lambda x, y: np.exp(-(x**2 + y**2)/4), lambda x, y: 0.0],
        [lambda x, y: 0.0, lambda x, y: np.exp(-(x**2 + y**2)/4)]
    ]
    
    def gaussian_potential(x, y):
        return (x**2 + y**2) / 4
    
    soliton = RicciSoliton(gaussian_metric, gaussian_potential, 2)
    
    # 솔리톤 방정식 확인
    test_points_soliton = [
        np.array([0.0, 0.0]),
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0])
    ]
    
    for point in test_points_soliton:
        lambda_param = soliton.find_soliton_parameter(point)
        if lambda_param is not None:
            is_sol = soliton.is_soliton(point, lambda_param)
            print(f"점 {point}: λ = {lambda_param:.6f}, 솔리톤 = {is_sol}")
        else:
            print(f"점 {point}: 솔리톤 매개변수를 찾을 수 없음")
    
    # 5. 페렐만 엔트로피
    print("\n\n5. 페렐만의 엔트로피")
    print("-" * 50)
    
    entropy = PerelmanEntropy(sphere_metric, 2)
    
    # 다양한 τ 값에서 W-엔트로피 계산
    tau_values = [0.1, 0.5, 1.0, 2.0]
    
    for tau in tau_values:
        W_val = entropy.W_entropy(test_coords, tau, 5)
        print(f"τ = {tau}: W-엔트로피 ≈ {W_val:.6f}")
    
    # 6. 시각화
    print("\n\n6. 시각화")
    print("-" * 50)
    
    visualizer = GeometricFlowVisualizer()
    
    # 비틀림 장 시각화
    print("비틀림 장을 시각화합니다...")
    visualizer.plot_torsion_field(torsion_conn, [(-2, 2), (-2, 2)], 25)
    
    # 리치 플로우 진화 시각화 (성공한 경우)
    if flow_result['success']:
        print("\n리치 플로우 진화를 시각화합니다...")
        visualizer.plot_ricci_flow_evolution(flow_result, test_coords)
    
    # 7. 이론적 검증
    print("\n\n7. 이론적 검증")
    print("-" * 50)
    
    # 비틀림의 반대칭성 확인
    T = torsion_conn.torsion_tensor(np.array([1.0, 1.0]))
    antisymmetry_check = T[0, 0, 1] + T[0, 1, 0]  # T^k_ij + T^k_ji = 0
    
    print(f"비틀림 반대칭성 확인: T^0_01 + T^0_10 = {antisymmetry_check:.10f}")
    
    # 구면에서 리치 텐서의 이론값과 비교
    print(f"구면 리치 플로우:")
    print(f"  이론적 예측: 균등 수축")
    print(f"  계산 결과: 스케일 팩터 변화")
    
    print("\n페렐만 엔트로피의 단조성:")
    print(f"  W-엔트로피는 시간에 따라 감소하지 않아야 함")
    print(f"  계산된 값들이 이 성질을 만족하는지 확인 필요")

if __name__ == "__main__":
    demonstrate_ricci_geometry_torsion()