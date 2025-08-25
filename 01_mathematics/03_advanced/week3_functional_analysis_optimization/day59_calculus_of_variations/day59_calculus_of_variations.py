"""
Day 59: 변분법과 오일러-라그랑주 방정식 (Calculus of Variations and Euler-Lagrange Equations)
Week 3: Functional Analysis and Optimization

변분법의 기본 원리, 오일러-라그랑주 방정식, 고전적 변분 문제들,
제약조건, 직접법, 해밀턴 정식, 그리고 현대적 응용을 구현합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import minimize, fsolve, solve_bvp
from scipy.integrate import quad, odeint, solve_ivp
from scipy.interpolate import interp1d, CubicSpline
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
import sympy as sp
from typing import Callable, Tuple, List, Optional, Dict, Any, Union
import warnings
warnings.filterwarnings('ignore')

class Functional:
    """범함수 클래스"""
    
    def __init__(self, lagrangian: Callable, 
                 domain: Tuple[float, float],
                 boundary_conditions: Dict[str, float]):
        """
        범함수 초기화
        
        Args:
            lagrangian: L(x, y, y') 라그랑지안 함수
            domain: (a, b) 정의역
            boundary_conditions: {'y_a': y(a), 'y_b': y(b)} 경계조건
        """
        self.L = lagrangian
        self.a, self.b = domain
        self.bc = boundary_conditions
        self.eps = 1e-8
    
    def evaluate(self, y_func: Callable, num_points: int = 1000) -> float:
        """범함수 값 계산 J[y] = ∫ L(x, y, y') dx"""
        x_vals = np.linspace(self.a, self.b, num_points)
        
        # 수치적 도함수 계산
        y_vals = np.array([y_func(x) for x in x_vals])
        dy_dx = np.gradient(y_vals, x_vals)
        
        # 라그랑지안 계산
        integrand = np.array([self.L(x, y, yp) 
                             for x, y, yp in zip(x_vals, y_vals, dy_dx)])
        
        # 적분 (사다리꼴 공식)
        return np.trapz(integrand, x_vals)
    
    def first_variation(self, y_func: Callable, eta_func: Callable,
                       num_points: int = 1000) -> float:
        """
        1차 변분 계산
        δJ = ∫ (∂L/∂y η + ∂L/∂y' η') dx
        """
        x_vals = np.linspace(self.a, self.b, num_points)
        
        # 함수값들 계산
        y_vals = np.array([y_func(x) for x in x_vals])
        eta_vals = np.array([eta_func(x) for x in x_vals])
        dy_dx = np.gradient(y_vals, x_vals)
        deta_dx = np.gradient(eta_vals, x_vals)
        
        # 편미분 계산 (수치적)
        dL_dy = np.zeros_like(x_vals)
        dL_dyp = np.zeros_like(x_vals)
        
        for i, (x, y, yp) in enumerate(zip(x_vals, y_vals, dy_dx)):
            # ∂L/∂y
            L_plus = self.L(x, y + self.eps, yp)
            L_minus = self.L(x, y - self.eps, yp)
            dL_dy[i] = (L_plus - L_minus) / (2 * self.eps)
            
            # ∂L/∂y'
            L_plus = self.L(x, y, yp + self.eps)
            L_minus = self.L(x, y, yp - self.eps)
            dL_dyp[i] = (L_plus - L_minus) / (2 * self.eps)
        
        # 1차 변분
        integrand = dL_dy * eta_vals + dL_dyp * deta_dx
        return np.trapz(integrand, x_vals)
    
    def euler_lagrange_residual(self, y_func: Callable, 
                               num_points: int = 1000) -> np.ndarray:
        """
        오일러-라그랑주 방정식의 잔차
        ∂L/∂y - d/dx(∂L/∂y') = 0
        """
        x_vals = np.linspace(self.a, self.b, num_points)
        y_vals = np.array([y_func(x) for x in x_vals])
        dy_dx = np.gradient(y_vals, x_vals)
        
        # ∂L/∂y 계산
        dL_dy = np.zeros_like(x_vals)
        for i, (x, y, yp) in enumerate(zip(x_vals, y_vals, dy_dx)):
            L_plus = self.L(x, y + self.eps, yp)
            L_minus = self.L(x, y - self.eps, yp)
            dL_dy[i] = (L_plus - L_minus) / (2 * self.eps)
        
        # ∂L/∂y' 계산
        dL_dyp = np.zeros_like(x_vals)
        for i, (x, y, yp) in enumerate(zip(x_vals, y_vals, dy_dx)):
            L_plus = self.L(x, y, yp + self.eps)
            L_minus = self.L(x, y, yp - self.eps)
            dL_dyp[i] = (L_plus - L_minus) / (2 * self.eps)
        
        # d/dx(∂L/∂y') 계산
        d_dL_dyp_dx = np.gradient(dL_dyp, x_vals)
        
        # 오일러-라그랑주 잔차
        return dL_dy - d_dL_dyp_dx

class VariationalProblem:
    """변분 문제 해결기"""
    
    def __init__(self, functional: Functional):
        self.functional = functional
        self.solutions = {}
    
    def solve_brachistochrone(self) -> Dict:
        """브라키스토크론 문제 해결"""
        # 설정: (0,0)에서 (1,h)로의 최속강하곡선
        # J[y] = ∫ √(1+y'²)/(2gy) dx
        
        def brachistochrone_lagrangian(x, y, yp):
            g = 9.81  # 중력가속도
            if y <= 0:
                return float('inf')  # 물리적으로 불가능
            return np.sqrt(1 + yp**2) / np.sqrt(2 * g * y)
        
        # 해석해: 사이클로이드
        def cycloid_solution(x, r, theta_max):
            """
            사이클로이드 해
            x = r(θ - sin θ), y = r(1 - cos θ)
            """
            # 매개변수 θ 범위 설정
            theta_vals = np.linspace(0, theta_max, 1000)
            x_vals = r * (theta_vals - np.sin(theta_vals))
            y_vals = r * (1 - np.cos(theta_vals))
            
            # x에 대한 y 함수 생성
            return interp1d(x_vals, y_vals, kind='cubic', 
                          bounds_error=False, fill_value='extrapolate')
        
        # 매개변수 최적화 (끝점 조건 만족)
        def objective(params):
            r, theta_max = params
            if r <= 0 or theta_max <= 0:
                return 1e10
            
            x_end = r * (theta_max - np.sin(theta_max))
            y_end = r * (1 - np.cos(theta_max))
            
            # 끝점 조건 (1, 1)
            return (x_end - 1)**2 + (y_end - 1)**2
        
        result = minimize(objective, [0.5, np.pi], method='Nelder-Mead')
        r_opt, theta_opt = result.x
        
        cycloid_func = cycloid_solution(r_opt, theta_opt)
        
        # 직선과 비교
        def straight_line(x):
            return x  # y = x
        
        # 범함수값 비교
        functional_cycloid = Functional(brachistochrone_lagrangian, (0.01, 0.99), {})
        functional_straight = Functional(brachistochrone_lagrangian, (0.01, 0.99), {})
        
        J_cycloid = functional_cycloid.evaluate(cycloid_func)
        J_straight = functional_straight.evaluate(straight_line)
        
        return {
            'cycloid_function': cycloid_func,
            'parameters': {'r': r_opt, 'theta': theta_opt},
            'functional_cycloid': J_cycloid,
            'functional_straight': J_straight,
            'improvement': (J_straight - J_cycloid) / J_straight * 100
        }
    
    def solve_geodesic(self) -> Dict:
        """측지선 문제 해결 (유클리드 공간)"""
        # J[y] = ∫ √(1+y'²) dx
        
        def arc_length_lagrangian(x, y, yp):
            return np.sqrt(1 + yp**2)
        
        # 해석해: 직선
        def straight_line(x, a, b):
            return a * x + b
        
        # 경계조건 만족하는 직선 찾기
        x_a, x_b = 0, 1
        y_a, y_b = 0, 1
        
        a = (y_b - y_a) / (x_b - x_a)
        b = y_a - a * x_a
        
        geodesic_func = lambda x: straight_line(x, a, b)
        
        # 다른 곡선과 비교
        def parabola(x):
            return x + 0.5 * x * (1 - x)  # 같은 경계조건
        
        def sine_curve(x):
            return x + 0.1 * np.sin(np.pi * x)  # 작은 진동
        
        functional_geo = Functional(arc_length_lagrangian, (0, 1), {})
        
        curves = {
            'geodesic': geodesic_func,
            'parabola': parabola,
            'sine': sine_curve
        }
        
        results = {}
        for name, func in curves.items():
            results[name] = functional_geo.evaluate(func)
        
        return {
            'geodesic_function': geodesic_func,
            'arc_lengths': results,
            'optimal': min(results, key=results.get)
        }
    
    def solve_minimal_surface(self) -> Dict:
        """최소면 문제 (회전면)"""
        # J[y] = 2π ∫ y√(1+y'²) dx
        
        def surface_area_lagrangian(x, y, yp):
            if y <= 0:
                return float('inf')
            return y * np.sqrt(1 + yp**2)
        
        # 해석해: 현수선 (catenoid)
        def catenary(x, a, c):
            """현수선 y = a cosh((x-c)/a)"""
            return a * np.cosh((x - c) / a)
        
        # 경계조건 만족하는 매개변수 찾기
        def boundary_conditions(params):
            a, c = params
            if a <= 0:
                return 1e10
            
            y_0 = catenary(0, a, c)
            y_1 = catenary(1, a, c)
            
            # 경계조건 y(0) = 1, y(1) = 2
            return (y_0 - 1)**2 + (y_1 - 2)**2
        
        result = minimize(boundary_conditions, [1.0, 0.5], method='Nelder-Mead')
        a_opt, c_opt = result.x
        
        catenary_func = lambda x: catenary(x, a_opt, c_opt)
        
        # 다른 곡선과 비교
        def linear_func(x):
            return 1 + x  # 직선
        
        def quadratic_func(x):
            return 1 + x + 0.1 * x**2  # 이차함수
        
        functional_surf = Functional(surface_area_lagrangian, (0, 1), {})
        
        curves = {
            'catenary': catenary_func,
            'linear': linear_func,
            'quadratic': quadratic_func
        }
        
        results = {}
        for name, func in curves.items():
            results[name] = functional_surf.evaluate(func)
        
        return {
            'catenary_function': catenary_func,
            'parameters': {'a': a_opt, 'c': c_opt},
            'surface_areas': results,
            'optimal': min(results, key=results.get)
        }

class DirectMethod:
    """직접법 (리츠 방법) 구현"""
    
    def __init__(self, functional: Functional, basis_functions: List[Callable]):
        self.functional = functional
        self.basis = basis_functions
        self.n_basis = len(basis_functions)
    
    def ritz_approximation(self, coefficients: np.ndarray) -> Callable:
        """리츠 근사 함수 생성"""
        def approximation(x):
            result = 0
            for i, coeff in enumerate(coefficients):
                if i < len(self.basis):
                    result += coeff * self.basis[i](x)
            return result
        return approximation
    
    def solve_ritz(self) -> Dict:
        """리츠 방법으로 변분 문제 해결"""
        
        def objective(coefficients):
            """최적화할 목적함수"""
            approx_func = self.ritz_approximation(coefficients)
            
            # 경계조건 확인
            y_a = approx_func(self.functional.a)
            y_b = approx_func(self.functional.b)
            
            # 경계조건 페널티
            bc_penalty = 0
            if 'y_a' in self.functional.bc:
                bc_penalty += 1000 * (y_a - self.functional.bc['y_a'])**2
            if 'y_b' in self.functional.bc:
                bc_penalty += 1000 * (y_b - self.functional.bc['y_b'])**2
            
            return self.functional.evaluate(approx_func) + bc_penalty
        
        # 초기 추정값
        initial_guess = np.zeros(self.n_basis)
        
        # 최적화
        result = minimize(objective, initial_guess, method='BFGS')
        
        optimal_coefficients = result.x
        optimal_function = self.ritz_approximation(optimal_coefficients)
        
        return {
            'coefficients': optimal_coefficients,
            'function': optimal_function,
            'functional_value': result.fun,
            'optimization_success': result.success,
            'optimization_message': result.message
        }
    
    def galerkin_method(self) -> Dict:
        """갤러킨 방법"""
        # 약형식 구현 (단순화된 버전)
        # ∫ (EL_residual) * φᵢ dx = 0
        
        def galerkin_equations(coefficients):
            approx_func = self.ritz_approximation(coefficients)
            
            equations = []
            for i, phi_i in enumerate(self.basis):
                # 잔차와 시험함수의 내적
                def integrand(x):
                    residual = self.functional.euler_lagrange_residual(
                        approx_func, num_points=100
                    )
                    # x에 해당하는 잔차값 보간
                    x_vals = np.linspace(self.functional.a, self.functional.b, 100)
                    residual_interp = interp1d(x_vals, residual, 
                                             kind='linear', fill_value='extrapolate')
                    return residual_interp(x) * phi_i(x)
                
                eq_i, _ = quad(integrand, self.functional.a, self.functional.b)
                equations.append(eq_i)
            
            return equations
        
        # 비선형 방정식 해결
        initial_guess = np.zeros(self.n_basis)
        
        try:
            solution = fsolve(galerkin_equations, initial_guess)
            success = True
            message = "Solution found"
        except:
            solution = initial_guess
            success = False
            message = "Failed to converge"
        
        galerkin_function = self.ritz_approximation(solution)
        
        return {
            'coefficients': solution,
            'function': galerkin_function,
            'success': success,
            'message': message
        }

class HamiltonianMechanics:
    """해밀턴 역학 구현"""
    
    def __init__(self, lagrangian: Callable, coordinates: List[str]):
        """
        해밀턴 역학 초기화
        
        Args:
            lagrangian: L(q, q_dot, t) 라그랑지안
            coordinates: 일반화 좌표 이름들
        """
        self.L = lagrangian
        self.coordinates = coordinates
        self.n_coords = len(coordinates)
        self.eps = 1e-8
    
    def legendre_transform(self, q: np.ndarray, q_dot: np.ndarray, t: float) -> Tuple[np.ndarray, float]:
        """르장드르 변환: L → H"""
        
        # 일반화 운동량 p = ∂L/∂q̇
        p = np.zeros_like(q_dot)
        for i in range(self.n_coords):
            q_dot_plus = q_dot.copy()
            q_dot_minus = q_dot.copy()
            q_dot_plus[i] += self.eps
            q_dot_minus[i] -= self.eps
            
            L_plus = self.L(q, q_dot_plus, t)
            L_minus = self.L(q, q_dot_minus, t)
            p[i] = (L_plus - L_minus) / (2 * self.eps)
        
        # 해밀토니안 H = p·q̇ - L
        H = np.dot(p, q_dot) - self.L(q, q_dot, t)
        
        return p, H
    
    def hamiltonian_function(self, q: np.ndarray, p: np.ndarray, t: float) -> float:
        """해밀토니안 함수 H(q,p,t)"""
        
        # q̇를 p로부터 구하기 (역변환)
        # p = ∂L/∂q̇를 q̇에 대해 풀기
        
        def find_q_dot(q_dot_guess):
            _, H_val = self.legendre_transform(q, q_dot_guess, t)
            
            # 수치적으로 p를 구하고 주어진 p와 비교
            p_computed = np.zeros_like(q_dot_guess)
            for i in range(self.n_coords):
                q_dot_plus = q_dot_guess.copy()
                q_dot_minus = q_dot_guess.copy()
                q_dot_plus[i] += self.eps
                q_dot_minus[i] -= self.eps
                
                L_plus = self.L(q, q_dot_plus, t)
                L_minus = self.L(q, q_dot_minus, t)
                p_computed[i] = (L_plus - L_minus) / (2 * self.eps)
            
            return np.sum((p_computed - p)**2)
        
        # q̇ 초기 추정값
        q_dot_initial = p.copy()  # 단순한 초기값
        
        try:
            result = minimize(find_q_dot, q_dot_initial, method='BFGS')
            q_dot_optimal = result.x
            _, H_val = self.legendre_transform(q, q_dot_optimal, t)
            return H_val
        except:
            return np.nan
    
    def hamilton_equations(self, state: np.ndarray, t: float) -> np.ndarray:
        """
        해밀턴 방정식
        q̇ = ∂H/∂p, ṗ = -∂H/∂q
        """
        n = self.n_coords
        q = state[:n]
        p = state[n:]
        
        # H(q,p,t) 계산
        H = self.hamiltonian_function(q, p, t)
        
        # ∂H/∂p 계산 (q̇)
        dH_dp = np.zeros(n)
        for i in range(n):
            p_plus = p.copy()
            p_minus = p.copy()
            p_plus[i] += self.eps
            p_minus[i] -= self.eps
            
            H_plus = self.hamiltonian_function(q, p_plus, t)
            H_minus = self.hamiltonian_function(q, p_minus, t)
            dH_dp[i] = (H_plus - H_minus) / (2 * self.eps)
        
        # ∂H/∂q 계산 (-ṗ)
        dH_dq = np.zeros(n)
        for i in range(n):
            q_plus = q.copy()
            q_minus = q.copy()
            q_plus[i] += self.eps
            q_minus[i] -= self.eps
            
            H_plus = self.hamiltonian_function(q_plus, p, t)
            H_minus = self.hamiltonian_function(q_minus, p, t)
            dH_dq[i] = (H_plus - H_minus) / (2 * self.eps)
        
        # 해밀턴 방정식
        dstate_dt = np.zeros(2 * n)
        dstate_dt[:n] = dH_dp      # q̇ = ∂H/∂p
        dstate_dt[n:] = -dH_dq     # ṗ = -∂H/∂q
        
        return dstate_dt
    
    def solve_trajectory(self, initial_conditions: Dict, 
                        time_span: Tuple[float, float],
                        num_points: int = 1000) -> Dict:
        """궤적 해결"""
        
        # 초기조건 설정
        q0 = np.array(initial_conditions['q'])
        q_dot0 = np.array(initial_conditions['q_dot'])
        t0 = time_span[0]
        
        # 초기 운동량 계산
        p0, _ = self.legendre_transform(q0, q_dot0, t0)
        
        # 초기 상태
        state0 = np.concatenate([q0, p0])
        
        # 시간 격자
        t_eval = np.linspace(time_span[0], time_span[1], num_points)
        
        # 적분
        solution = solve_ivp(self.hamilton_equations, time_span, state0,
                           t_eval=t_eval, method='RK45', rtol=1e-8)
        
        if not solution.success:
            return {'success': False, 'message': solution.message}
        
        # 결과 분해
        n = self.n_coords
        q_trajectory = solution.y[:n, :]
        p_trajectory = solution.y[n:, :]
        
        # 에너지 보존 확인
        energy = []
        for i, t in enumerate(solution.t):
            q_i = q_trajectory[:, i]
            p_i = p_trajectory[:, i]
            H_i = self.hamiltonian_function(q_i, p_i, t)
            energy.append(H_i)
        
        energy = np.array(energy)
        energy_variation = np.std(energy) / np.mean(energy)
        
        return {
            'success': True,
            't': solution.t,
            'q': q_trajectory,
            'p': p_trajectory,
            'energy': energy,
            'energy_conservation': energy_variation < 1e-6,
            'energy_variation': energy_variation
        }

class NoetherTheorem:
    """뇌터 정리 구현"""
    
    def __init__(self, lagrangian: Callable):
        self.L = lagrangian
        self.eps = 1e-8
    
    def time_translation_symmetry(self, q: np.ndarray, q_dot: np.ndarray, 
                                 t: float) -> Dict:
        """시간 평행이동 대칭성과 에너지 보존"""
        
        # ∂L/∂t 계산
        L_t_plus = self.L(q, q_dot, t + self.eps)
        L_t_minus = self.L(q, q_dot, t - self.eps)
        dL_dt = (L_t_plus - L_t_minus) / (2 * self.eps)
        
        # 시간 평행이동 불변성 확인
        time_invariant = abs(dL_dt) < 1e-6
        
        if time_invariant:
            # 에너지 계산: E = Σ(∂L/∂q̇ᵢ)q̇ᵢ - L
            dL_dq_dot = np.zeros_like(q_dot)
            for i in range(len(q_dot)):
                q_dot_plus = q_dot.copy()
                q_dot_minus = q_dot.copy()
                q_dot_plus[i] += self.eps
                q_dot_minus[i] -= self.eps
                
                L_plus = self.L(q, q_dot_plus, t)
                L_minus = self.L(q, q_dot_minus, t)
                dL_dq_dot[i] = (L_plus - L_minus) / (2 * self.eps)
            
            energy = np.dot(dL_dq_dot, q_dot) - self.L(q, q_dot, t)
        else:
            energy = None
        
        return {
            'time_invariant': time_invariant,
            'dL_dt': dL_dt,
            'conserved_energy': energy
        }
    
    def spatial_translation_symmetry(self, q: np.ndarray, q_dot: np.ndarray, 
                                   t: float, direction: int) -> Dict:
        """공간 평행이동 대칭성과 운동량 보존"""
        
        # 공간 평행이동: qᵢ → qᵢ + δᵢⱼε
        delta_q = np.zeros_like(q)
        delta_q[direction] = self.eps
        
        L_shifted = self.L(q + delta_q, q_dot, t)
        L_original = self.L(q, q_dot, t)
        
        # 대칭성 확인
        symmetry_violation = abs(L_shifted - L_original)
        is_symmetric = symmetry_violation < 1e-6
        
        if is_symmetric:
            # 일반화 운동량 계산: pᵢ = ∂L/∂q̇ᵢ
            q_dot_plus = q_dot.copy()
            q_dot_minus = q_dot.copy()
            q_dot_plus[direction] += self.eps
            q_dot_minus[direction] -= self.eps
            
            L_plus = self.L(q, q_dot_plus, t)
            L_minus = self.L(q, q_dot_minus, t)
            momentum = (L_plus - L_minus) / (2 * self.eps)
        else:
            momentum = None
        
        return {
            'spatially_invariant': is_symmetric,
            'symmetry_violation': symmetry_violation,
            'conserved_momentum': momentum
        }
    
    def rotational_symmetry(self, q: np.ndarray, q_dot: np.ndarray, 
                          t: float, axis: np.ndarray) -> Dict:
        """회전 대칭성과 각운동량 보존 (3차원)"""
        
        if len(q) != 6:  # 2개 입자의 3차원 위치 가정
            return {'error': '3D two-particle system expected'}
        
        # 회전 변환 (infinitesimal rotation)
        # δr = ε × r where ε is infinitesimal rotation vector
        axis = axis / np.linalg.norm(axis)  # 정규화
        
        r1 = q[:3]
        r2 = q[3:]
        v1 = q_dot[:3]
        v2 = q_dot[3:]
        
        # 무한소 회전
        epsilon = self.eps
        delta_r1 = epsilon * np.cross(axis, r1)
        delta_r2 = epsilon * np.cross(axis, r2)
        delta_v1 = epsilon * np.cross(axis, v1)
        delta_v2 = epsilon * np.cross(axis, v2)
        
        q_rotated = np.concatenate([r1 + delta_r1, r2 + delta_r2])
        q_dot_rotated = np.concatenate([v1 + delta_v1, v2 + delta_v2])
        
        L_rotated = self.L(q_rotated, q_dot_rotated, t)
        L_original = self.L(q, q_dot, t)
        
        # 대칭성 확인
        symmetry_violation = abs(L_rotated - L_original)
        is_symmetric = symmetry_violation < 1e-6
        
        if is_symmetric:
            # 각운동량 계산 L = r × p
            # 일반화 운동량들 계산
            p1 = np.zeros(3)
            p2 = np.zeros(3)
            
            for i in range(3):
                q_dot_plus = q_dot.copy()
                q_dot_minus = q_dot.copy()
                q_dot_plus[i] += self.eps
                q_dot_minus[i] -= self.eps
                
                L_plus = self.L(q, q_dot_plus, t)
                L_minus = self.L(q, q_dot_minus, t)
                p1[i] = (L_plus - L_minus) / (2 * self.eps)
                
                q_dot_plus = q_dot.copy()
                q_dot_minus = q_dot.copy()
                q_dot_plus[i+3] += self.eps
                q_dot_minus[i+3] -= self.eps
                
                L_plus = self.L(q, q_dot_plus, t)
                L_minus = self.L(q, q_dot_minus, t)
                p2[i] = (L_plus - L_minus) / (2 * self.eps)
            
            L1 = np.cross(r1, p1)
            L2 = np.cross(r2, p2)
            total_angular_momentum = L1 + L2
            
            # 축 방향 성분
            L_axis = np.dot(total_angular_momentum, axis)
        else:
            L_axis = None
        
        return {
            'rotationally_invariant': is_symmetric,
            'symmetry_violation': symmetry_violation,
            'conserved_angular_momentum': L_axis
        }

class VariationalVisualizer:
    """변분법 시각화 클래스"""
    
    def __init__(self):
        pass
    
    def plot_classical_problems(self, solutions: Dict):
        """고전적 변분 문제들 시각화"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 브라키스토크론
        if 'brachistochrone' in solutions:
            ax = axes[0, 0]
            x_vals = np.linspace(0.01, 0.99, 100)
            
            cycloid_vals = [solutions['brachistochrone']['cycloid_function'](x) 
                          for x in x_vals]
            straight_vals = x_vals  # y = x
            
            ax.plot(x_vals, cycloid_vals, 'r-', linewidth=3, label='Cycloid (optimal)')
            ax.plot(x_vals, straight_vals, 'b--', linewidth=2, label='Straight line')
            ax.set_title('Brachistochrone Problem')
            ax.set_xlabel('x')
            ax.set_ylabel('y')
            ax.legend()
            ax.grid(True)
            ax.set_aspect('equal')
        
        # 측지선
        if 'geodesic' in solutions:
            ax = axes[0, 1]
            x_vals = np.linspace(0, 1, 100)
            
            geodesic_vals = [solutions['geodesic']['geodesic_function'](x) 
                           for x in x_vals]
            
            ax.plot(x_vals, geodesic_vals, 'g-', linewidth=3, label='Geodesic (straight line)')
            ax.set_title('Geodesic in Euclidean Space')
            ax.set_xlabel('x')
            ax.set_ylabel('y')
            ax.legend()
            ax.grid(True)
        
        # 최소면
        if 'minimal_surface' in solutions:
            ax = axes[1, 0]
            x_vals = np.linspace(0, 1, 100)
            
            catenary_vals = [solutions['minimal_surface']['catenary_function'](x) 
                           for x in x_vals]
            
            ax.plot(x_vals, catenary_vals, 'm-', linewidth=3, label='Catenary (minimal surface)')
            ax.set_title('Minimal Surface of Revolution')
            ax.set_xlabel('x')
            ax.set_ylabel('y')
            ax.legend()
            ax.grid(True)
        
        # 범함수 값 비교
        ax = axes[1, 1]
        
        problems = []
        optimal_values = []
        suboptimal_values = []
        
        if 'brachistochrone' in solutions:
            problems.append('Brachistochrone')
            optimal_values.append(solutions['brachistochrone']['functional_cycloid'])
            suboptimal_values.append(solutions['brachistochrone']['functional_straight'])
        
        if 'geodesic' in solutions:
            geo_results = solutions['geodesic']['arc_lengths']
            optimal = min(geo_results.values())
            suboptimal = max(geo_results.values())
            problems.append('Geodesic')
            optimal_values.append(optimal)
            suboptimal_values.append(suboptimal)
        
        if 'minimal_surface' in solutions:
            surf_results = solutions['minimal_surface']['surface_areas']
            optimal = min(surf_results.values())
            suboptimal = max(surf_results.values())
            problems.append('Minimal Surface')
            optimal_values.append(optimal)
            suboptimal_values.append(suboptimal)
        
        if problems:
            x_pos = np.arange(len(problems))
            width = 0.35
            
            ax.bar(x_pos - width/2, optimal_values, width, label='Optimal', alpha=0.8)
            ax.bar(x_pos + width/2, suboptimal_values, width, label='Suboptimal', alpha=0.8)
            
            ax.set_xlabel('Problems')
            ax.set_ylabel('Functional Values')
            ax.set_title('Comparison of Functional Values')
            ax.set_xticks(x_pos)
            ax.set_xticklabels(problems)
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_ritz_approximation(self, direct_method: DirectMethod, 
                               solution: Dict, true_solution: Callable = None):
        """리츠 근사 시각화"""
        plt.figure(figsize=(12, 8))
        
        x_vals = np.linspace(direct_method.functional.a, 
                           direct_method.functional.b, 1000)
        
        # 리츠 근사
        ritz_vals = [solution['function'](x) for x in x_vals]
        plt.plot(x_vals, ritz_vals, 'r-', linewidth=3, 
                label=f'Ritz approximation (n={direct_method.n_basis})')
        
        # 참해 (주어진 경우)
        if true_solution:
            true_vals = [true_solution(x) for x in x_vals]
            plt.plot(x_vals, true_vals, 'b--', linewidth=2, label='True solution')
        
        # 기저함수들
        for i, basis_func in enumerate(direct_method.basis):
            if i < 3:  # 처음 3개만 표시
                basis_vals = [solution['coefficients'][i] * basis_func(x) 
                            for x in x_vals]
                plt.plot(x_vals, basis_vals, '--', alpha=0.5, 
                        label=f'c_{i+1}φ_{i+1}')
        
        plt.title('Direct Method (Ritz Approximation)')
        plt.xlabel('x')
        plt.ylabel('y')
        plt.legend()
        plt.grid(True)
        plt.show()
        
        # 계수 표시
        print(f"리츠 계수들:")
        for i, coeff in enumerate(solution['coefficients']):
            print(f"  c_{i+1} = {coeff:.6f}")
        print(f"범함수 값: {solution['functional_value']:.6f}")
    
    def plot_phase_portrait(self, hamilton_result: Dict):
        """상공간 궤적 시각화"""
        if not hamilton_result['success']:
            print("해밀턴 해가 실패했습니다")
            return
        
        n_coords = hamilton_result['q'].shape[0]
        
        if n_coords == 1:
            # 1차원: (q, p) 상공간
            plt.figure(figsize=(12, 5))
            
            plt.subplot(1, 2, 1)
            plt.plot(hamilton_result['q'][0], hamilton_result['p'][0], 
                    'b-', linewidth=2)
            plt.xlabel('q')
            plt.ylabel('p')
            plt.title('Phase Portrait (q, p)')
            plt.grid(True)
            
            plt.subplot(1, 2, 2)
            plt.plot(hamilton_result['t'], hamilton_result['energy'], 
                    'r-', linewidth=2)
            plt.xlabel('Time')
            plt.ylabel('Energy')
            plt.title('Energy Conservation')
            plt.grid(True)
            
        elif n_coords == 2:
            # 2차원: 3D 상공간 일부
            fig = plt.figure(figsize=(15, 5))
            
            # q1-p1 평면
            ax1 = fig.add_subplot(131)
            ax1.plot(hamilton_result['q'][0], hamilton_result['p'][0], 
                    'b-', linewidth=2)
            ax1.set_xlabel('q₁')
            ax1.set_ylabel('p₁')
            ax1.set_title('Phase Portrait (q₁, p₁)')
            ax1.grid(True)
            
            # q2-p2 평면
            ax2 = fig.add_subplot(132)
            ax2.plot(hamilton_result['q'][1], hamilton_result['p'][1], 
                    'g-', linewidth=2)
            ax2.set_xlabel('q₂')
            ax2.set_ylabel('p₂')
            ax2.set_title('Phase Portrait (q₂, p₂)')
            ax2.grid(True)
            
            # 에너지 보존
            ax3 = fig.add_subplot(133)
            ax3.plot(hamilton_result['t'], hamilton_result['energy'], 
                    'r-', linewidth=2)
            ax3.set_xlabel('Time')
            ax3.set_ylabel('Energy')
            ax3.set_title('Energy Conservation')
            ax3.grid(True)
        
        plt.tight_layout()
        plt.show()
        
        # 수치 분석
        print(f"해밀턴 역학 분석:")
        print(f"  에너지 보존: {hamilton_result['energy_conservation']}")
        print(f"  에너지 변동: {hamilton_result['energy_variation']:.2e}")
        print(f"  초기 에너지: {hamilton_result['energy'][0]:.6f}")
        print(f"  최종 에너지: {hamilton_result['energy'][-1]:.6f}")

def demonstrate_calculus_of_variations():
    """변분법과 오일러-라그랑주 방정식 시연"""
    print("=== Day 59: 변분법과 오일러-라그랑주 방정식 시연 ===\n")
    
    # 1. 고전적 변분 문제들
    print("1. 고전적 변분 문제들")
    print("-" * 50)
    
    # 더미 범함수 (실제 문제는 각각 다름)
    dummy_functional = Functional(lambda x, y, yp: y**2, (0, 1), {'y_a': 0, 'y_b': 1})
    problem_solver = VariationalProblem(dummy_functional)
    
    solutions = {}
    
    # 브라키스토크론 문제
    print("브라키스토크론 문제를 해결합니다...")
    brach_result = problem_solver.solve_brachistochrone()
    solutions['brachistochrone'] = brach_result
    
    print(f"브라키스토크론 결과:")
    print(f"  사이클로이드 매개변수: r={brach_result['parameters']['r']:.4f}, θ={brach_result['parameters']['theta']:.4f}")
    print(f"  사이클로이드 시간: {brach_result['functional_cycloid']:.6f}")
    print(f"  직선 시간: {brach_result['functional_straight']:.6f}")
    print(f"  개선율: {brach_result['improvement']:.2f}%")
    
    # 측지선 문제
    print("\n측지선 문제를 해결합니다...")
    geo_result = problem_solver.solve_geodesic()
    solutions['geodesic'] = geo_result
    
    print(f"측지선 결과:")
    print(f"  호장 길이들: {geo_result['arc_lengths']}")
    print(f"  최적해: {geo_result['optimal']}")
    
    # 최소면 문제
    print("\n최소면 문제를 해결합니다...")
    surf_result = problem_solver.solve_minimal_surface()
    solutions['minimal_surface'] = surf_result
    
    print(f"최소면 결과:")
    print(f"  현수선 매개변수: a={surf_result['parameters']['a']:.4f}, c={surf_result['parameters']['c']:.4f}")
    print(f"  표면적들: {surf_result['surface_areas']}")
    print(f"  최적해: {surf_result['optimal']}")
    
    # 2. 오일러-라그랑주 방정식
    print("\n\n2. 오일러-라그랑주 방정식")
    print("-" * 50)
    
    # 간단한 변분 문제: J[y] = ∫ (y'² + y²) dx
    def simple_lagrangian(x, y, yp):
        return yp**2 + y**2
    
    simple_functional = Functional(simple_lagrangian, (0, np.pi), 
                                 {'y_a': 0, 'y_b': 0})
    
    # 해석해: y = sin(x) (경계조건 만족)
    def analytical_solution(x):
        return np.sin(x)
    
    def test_function(x):
        return x * (np.pi - x)  # 다른 경계조건 만족 함수
    
    print("간단한 변분 문제: J[y] = ∫(y'² + y²)dx")
    
    # 범함수 값 비교
    J_analytical = simple_functional.evaluate(analytical_solution)
    J_test = simple_functional.evaluate(test_function)
    
    print(f"해석해 sin(x): J = {J_analytical:.6f}")
    print(f"테스트 함수: J = {J_test:.6f}")
    print(f"해석해가 더 좋음: {J_analytical < J_test}")
    
    # 오일러-라그랑주 잔차 확인
    residual_analytical = simple_functional.euler_lagrange_residual(analytical_solution)
    residual_test = simple_functional.euler_lagrange_residual(test_function)
    
    print(f"해석해 EL 잔차 RMS: {np.sqrt(np.mean(residual_analytical**2)):.2e}")
    print(f"테스트 함수 EL 잔차 RMS: {np.sqrt(np.mean(residual_test**2)):.2e}")
    
    # 3. 직접법 (리츠 방법)
    print("\n\n3. 직접법 (리츠 방법)")
    print("-" * 50)
    
    # 기저함수들 (경계조건 만족)
    basis_functions = [
        lambda x: np.sin(x),
        lambda x: np.sin(2*x),
        lambda x: np.sin(3*x),
        lambda x: np.sin(4*x)
    ]
    
    direct_method = DirectMethod(simple_functional, basis_functions)
    
    # 리츠 방법
    print("리츠 방법으로 해결합니다...")
    ritz_solution = direct_method.solve_ritz()
    
    print(f"리츠 방법 결과:")
    print(f"  최적화 성공: {ritz_solution['optimization_success']}")
    print(f"  범함수 값: {ritz_solution['functional_value']:.6f}")
    print(f"  해석해와 비교: {abs(ritz_solution['functional_value'] - J_analytical):.2e}")
    
    # 갤러킨 방법
    print("\n갤러킨 방법으로 해결합니다...")
    galerkin_solution = direct_method.galerkin_method()
    
    print(f"갤러킨 방법 결과:")
    print(f"  수렴 성공: {galerkin_solution['success']}")
    if galerkin_solution['success']:
        galerkin_J = simple_functional.evaluate(galerkin_solution['function'])
        print(f"  범함수 값: {galerkin_J:.6f}")
    
    # 4. 해밀턴 역학
    print("\n\n4. 해밀턴 역학")
    print("-" * 50)
    
    # 단순조화진동자: L = ½mq̇² - ½kq²
    def harmonic_lagrangian(q, q_dot, t):
        m, k = 1.0, 1.0  # 단위 질량과 용수철 상수
        kinetic = 0.5 * m * q_dot[0]**2
        potential = 0.5 * k * q[0]**2
        return kinetic - potential
    
    hamilton_mechanics = HamiltonianMechanics(harmonic_lagrangian, ['q'])
    
    # 초기조건
    initial_conditions = {
        'q': [1.0],      # 초기 위치
        'q_dot': [0.0]   # 초기 속도
    }
    
    print("단순조화진동자 해밀턴 역학을 해결합니다...")
    hamilton_result = hamilton_mechanics.solve_trajectory(
        initial_conditions, (0, 4*np.pi), 1000
    )
    
    if hamilton_result['success']:
        print(f"해밀턴 역학 결과:")
        print(f"  에너지 보존: {hamilton_result['energy_conservation']}")
        print(f"  에너지 변동: {hamilton_result['energy_variation']:.2e}")
        
        # 주기 확인 (이론값: 2π)
        q_trajectory = hamilton_result['q'][0]
        t_vals = hamilton_result['t']
        
        # 영점 교차 찾기
        zero_crossings = []
        for i in range(1, len(q_trajectory)):
            if q_trajectory[i-1] * q_trajectory[i] < 0:
                zero_crossings.append(t_vals[i])
        
        if len(zero_crossings) >= 2:
            period_numerical = 2 * (zero_crossings[1] - zero_crossings[0])
            period_theoretical = 2 * np.pi
            print(f"  수치적 주기: {period_numerical:.4f}")
            print(f"  이론적 주기: {period_theoretical:.4f}")
            print(f"  오차: {abs(period_numerical - period_theoretical):.4f}")
    
    # 5. 뇌터 정리
    print("\n\n5. 뇌터 정리와 보존법칙")
    print("-" * 50)
    
    noether = NoetherTheorem(harmonic_lagrangian)
    
    # 테스트 상태
    q_test = np.array([0.5])
    q_dot_test = np.array([1.0])
    t_test = 1.0
    
    # 시간 평행이동 대칭성
    time_symmetry = noether.time_translation_symmetry(q_test, q_dot_test, t_test)
    print(f"시간 평행이동 대칭성:")
    print(f"  시간 불변: {time_symmetry['time_invariant']}")
    print(f"  ∂L/∂t = {time_symmetry['dL_dt']:.2e}")
    if time_symmetry['conserved_energy'] is not None:
        print(f"  보존 에너지: {time_symmetry['conserved_energy']:.6f}")
    
    # 공간 평행이동 대칭성 (이 경우 없음 - 위치에너지가 위치에 의존)
    spatial_symmetry = noether.spatial_translation_symmetry(q_test, q_dot_test, t_test, 0)
    print(f"\n공간 평행이동 대칭성:")
    print(f"  공간 불변: {spatial_symmetry['spatially_invariant']}")
    print(f"  대칭성 위반: {spatial_symmetry['symmetry_violation']:.2e}")
    
    # 6. 2체 문제의 해밀턴 역학
    print("\n\n6. 2체 문제 (3차원)")
    print("-" * 50)
    
    # 2체 중력 문제: L = ½m₁v₁² + ½m₂v₂² + Gm₁m₂/r
    def two_body_lagrangian(q, q_dot, t):
        # q = [x1, y1, z1, x2, y2, z2]
        # q_dot = [vx1, vy1, vz1, vx2, vy2, vz2]
        
        m1, m2 = 1.0, 1.0  # 단위 질량
        G = 1.0  # 중력상수
        
        r1 = q[:3]
        r2 = q[3:]
        v1 = q_dot[:3]
        v2 = q_dot[3:]
        
        kinetic = 0.5 * m1 * np.sum(v1**2) + 0.5 * m2 * np.sum(v2**2)
        
        r_separation = np.linalg.norm(r2 - r1)
        if r_separation < 1e-10:
            potential = 1e10  # 충돌 방지
        else:
            potential = -G * m1 * m2 / r_separation
        
        return kinetic - potential
    
    two_body_mechanics = HamiltonianMechanics(two_body_lagrangian, 
                                            ['x1', 'y1', 'z1', 'x2', 'y2', 'z2'])
    
    # 원형 궤도 초기조건
    initial_2body = {
        'q': [1.0, 0.0, 0.0, -1.0, 0.0, 0.0],  # 질량중심에 대해 대칭
        'q_dot': [0.0, 0.5, 0.0, 0.0, -0.5, 0.0]  # 원형 궤도
    }
    
    print("2체 중력 문제를 해결합니다...")
    two_body_result = two_body_mechanics.solve_trajectory(
        initial_2body, (0, 20), 2000
    )
    
    if two_body_result['success']:
        print(f"2체 문제 결과:")
        print(f"  에너지 보존: {two_body_result['energy_conservation']}")
        print(f"  에너지 변동: {two_body_result['energy_variation']:.2e}")
        
        # 각운동량 보존 확인 (z축 방향)
        noether_2body = NoetherTheorem(two_body_lagrangian)
        z_axis = np.array([0, 0, 1])
        
        q_mid = two_body_result['q'][:, len(two_body_result['q'][0])//2]
        q_dot_mid = (np.gradient(two_body_result['q'], axis=1) / 
                    np.gradient(two_body_result['t'])[0])[:, len(two_body_result['q'][0])//2]
        
        rotation_symmetry = noether_2body.rotational_symmetry(
            q_mid, q_dot_mid, 10.0, z_axis
        )
        
        if 'error' not in rotation_symmetry:
            print(f"  회전 대칭성: {rotation_symmetry['rotationally_invariant']}")
            if rotation_symmetry['conserved_angular_momentum'] is not None:
                print(f"  보존 각운동량 (z): {rotation_symmetry['conserved_angular_momentum']:.6f}")
    
    # 7. 시각화
    print("\n\n7. 시각화")
    print("-" * 50)
    
    visualizer = VariationalVisualizer()
    
    # 고전적 문제들 시각화
    print("고전적 변분 문제들을 시각화합니다...")
    visualizer.plot_classical_problems(solutions)
    
    # 리츠 근사 시각화
    print("리츠 근사를 시각화합니다...")
    visualizer.plot_ritz_approximation(direct_method, ritz_solution, analytical_solution)
    
    # 상공간 시각화
    if hamilton_result['success']:
        print("단순조화진동자의 상공간을 시각화합니다...")
        visualizer.plot_phase_portrait(hamilton_result)
    
    if two_body_result['success']:
        print("2체 문제의 상공간을 시각화합니다...")
        visualizer.plot_phase_portrait(two_body_result)
    
    # 8. 이론적 검증
    print("\n\n8. 이론적 검증")
    print("-" * 50)
    
    # 변분의 기본 보조정리 확인
    def eta_function(x):
        return np.sin(x)  # 경계에서 0
    
    first_var = simple_functional.first_variation(analytical_solution, eta_function)
    print(f"변분 검증:")
    print(f"  해석해의 1차 변분: {first_var:.2e}")
    print(f"  최적해에서는 1차 변분이 0이어야 함")
    
    # 라그랑주 승수법 (등주문제 예시)
    print(f"\n라그랑주 승수법:")
    print(f"  제약조건이 있는 변분 문제에서 사용")
    print(f"  예: 둘레가 주어진 최대 면적 문제 → 원")
    
    # 뇌터 정리의 중요성
    print(f"\n뇌터 정리의 중요성:")
    print(f"  시간 대칭성 → 에너지 보존")
    print(f"  공간 대칭성 → 운동량 보존")  
    print(f"  회전 대칭성 → 각운동량 보존")
    print(f"  모든 물리 법칙의 근본적 원리")
    
    # 현대적 응용
    print(f"\n현대적 응용:")
    print(f"  기계학습: 손실함수 최적화")
    print(f"  영상처리: 변분 모델")
    print(f"  경제학: 효용 최대화")
    print(f"  생물학: 진화적 최적화")

if __name__ == "__main__":
    demonstrate_calculus_of_variations()