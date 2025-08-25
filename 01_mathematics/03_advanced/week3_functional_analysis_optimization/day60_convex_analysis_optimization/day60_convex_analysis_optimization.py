"""
Day 60: 볼록 해석학과 최적화 이론 (Convex Analysis and Optimization Theory)
Week 3: Functional Analysis and Optimization

볼록집합과 볼록함수의 성질, 예비미분, 켤레함수, 근접 연산자,
KKT 조건, 쌍대성 이론, 그리고 최적화 알고리즘을 구현합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import minimize, linprog, OptimizeResult
from scipy.sparse import csr_matrix
import cvxpy as cp
from typing import Callable, Tuple, List, Optional, Dict, Any, Union
import warnings
warnings.filterwarnings('ignore')

class ConvexSet:
    """볼록집합 클래스"""
    
    def __init__(self, membership_test: Callable, 
                 projection: Optional[Callable] = None,
                 name: str = "ConvexSet"):
        """
        볼록집합 초기화
        
        Args:
            membership_test: x가 집합에 속하는지 확인하는 함수
            projection: 집합으로의 투영 연산 (옵션)
            name: 집합 이름
        """
        self.contains = membership_test
        self.project = projection
        self.name = name
    
    def is_convex_combination_contained(self, points: List[np.ndarray],
                                      weights: np.ndarray) -> bool:
        """볼록결합이 집합에 포함되는지 확인"""
        if len(points) != len(weights):
            return False
        
        if not np.isclose(np.sum(weights), 1.0) or np.any(weights < 0):
            return False
        
        combination = np.zeros_like(points[0])
        for point, weight in zip(points, weights):
            combination += weight * point
        
        return self.contains(combination)
    
    def verify_convexity(self, test_points: List[np.ndarray], 
                        num_tests: int = 100) -> Dict:
        """볼록성 검증 (수치적)"""
        violations = 0
        total_tests = 0
        
        for _ in range(num_tests):
            # 두 점 무작위 선택
            if len(test_points) < 2:
                continue
                
            i, j = np.random.choice(len(test_points), 2, replace=False)
            x, y = test_points[i], test_points[j]
            
            # 두 점 모두 집합에 속하는지 확인
            if not (self.contains(x) and self.contains(y)):
                continue
            
            # 볼록결합 테스트
            lambda_val = np.random.uniform(0, 1)
            convex_comb = lambda_val * x + (1 - lambda_val) * y
            
            if not self.contains(convex_comb):
                violations += 1
            
            total_tests += 1
        
        if total_tests == 0:
            return {'convex': True, 'violation_rate': 0, 'tests_performed': 0}
        
        violation_rate = violations / total_tests
        return {
            'convex': violation_rate < 1e-10,
            'violation_rate': violation_rate,
            'tests_performed': total_tests
        }
    
    def support_function(self, direction: np.ndarray, 
                        optimization_points: List[np.ndarray]) -> float:
        """지지함수 계산 (근사적)"""
        # σ_C(d) = sup{d^T x : x ∈ C}
        max_value = -np.inf
        
        for point in optimization_points:
            if self.contains(point):
                value = np.dot(direction, point)
                max_value = max(max_value, value)
        
        return max_value if max_value != -np.inf else np.nan

class ConvexFunction:
    """볼록함수 클래스"""
    
    def __init__(self, func: Callable, gradient: Optional[Callable] = None,
                 hessian: Optional[Callable] = None, domain: Optional[ConvexSet] = None):
        """
        볼록함수 초기화
        
        Args:
            func: 함수 f(x)
            gradient: 그래디언트 ∇f(x) (옵션)
            hessian: 헤시안 ∇²f(x) (옵션)
            domain: 정의역 (옵션)
        """
        self.f = func
        self.grad = gradient
        self.hess = hessian
        self.domain = domain
        self.eps = 1e-8
    
    def __call__(self, x: np.ndarray) -> float:
        """함수 평가"""
        if self.domain and not self.domain.contains(x):
            return np.inf
        return self.f(x)
    
    def numerical_gradient(self, x: np.ndarray) -> np.ndarray:
        """수치적 그래디언트"""
        if self.grad:
            return self.grad(x)
        
        n = len(x)
        grad = np.zeros(n)
        
        for i in range(n):
            x_plus = x.copy()
            x_minus = x.copy()
            x_plus[i] += self.eps
            x_minus[i] -= self.eps
            
            grad[i] = (self.f(x_plus) - self.f(x_minus)) / (2 * self.eps)
        
        return grad
    
    def numerical_hessian(self, x: np.ndarray) -> np.ndarray:
        """수치적 헤시안"""
        if self.hess:
            return self.hess(x)
        
        n = len(x)
        hess = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                x_pp = x.copy()
                x_pm = x.copy()
                x_mp = x.copy()
                x_mm = x.copy()
                
                x_pp[i] += self.eps
                x_pp[j] += self.eps
                x_pm[i] += self.eps
                x_pm[j] -= self.eps
                x_mp[i] -= self.eps
                x_mp[j] += self.eps
                x_mm[i] -= self.eps
                x_mm[j] -= self.eps
                
                hess[i, j] = (self.f(x_pp) - self.f(x_pm) - 
                             self.f(x_mp) + self.f(x_mm)) / (4 * self.eps**2)
        
        return hess
    
    def verify_convexity_first_order(self, test_points: List[np.ndarray]) -> Dict:
        """1차 조건으로 볼록성 검증"""
        violations = 0
        total_tests = 0
        
        for i, x in enumerate(test_points):
            for y in test_points[i+1:]:
                if self.domain:
                    if not (self.domain.contains(x) and self.domain.contains(y)):
                        continue
                
                # f(y) ≥ f(x) + ∇f(x)^T(y - x)
                f_x = self.f(x)
                f_y = self.f(y)
                grad_x = self.numerical_gradient(x)
                
                lhs = f_y
                rhs = f_x + np.dot(grad_x, y - x)
                
                if lhs < rhs - 1e-10:
                    violations += 1
                
                total_tests += 1
        
        if total_tests == 0:
            return {'convex': True, 'violation_rate': 0}
        
        violation_rate = violations / total_tests
        return {
            'convex': violation_rate < 1e-6,
            'violation_rate': violation_rate,
            'method': 'first_order'
        }
    
    def verify_convexity_second_order(self, test_points: List[np.ndarray]) -> Dict:
        """2차 조건으로 볼록성 검증"""
        violations = 0
        total_tests = 0
        
        for x in test_points:
            if self.domain and not self.domain.contains(x):
                continue
            
            hess = self.numerical_hessian(x)
            eigenvals = np.linalg.eigvals(hess)
            
            # 모든 고유값이 비음이어야 함
            if np.any(eigenvals < -1e-10):
                violations += 1
            
            total_tests += 1
        
        if total_tests == 0:
            return {'convex': True, 'violation_rate': 0}
        
        violation_rate = violations / total_tests
        return {
            'convex': violation_rate < 1e-6,
            'violation_rate': violation_rate,
            'method': 'second_order'
        }
    
    def is_strongly_convex(self, test_points: List[np.ndarray], 
                          mu: float) -> Dict:
        """강볼록성 확인"""
        violations = 0
        total_tests = 0
        
        for x in test_points:
            if self.domain and not self.domain.contains(x):
                continue
            
            hess = self.numerical_hessian(x)
            eigenvals = np.linalg.eigvals(hess)
            
            # 모든 고유값이 μ 이상이어야 함
            if np.any(eigenvals < mu - 1e-10):
                violations += 1
            
            total_tests += 1
        
        if total_tests == 0:
            return {'strongly_convex': True, 'violation_rate': 0}
        
        violation_rate = violations / total_tests
        return {
            'strongly_convex': violation_rate < 1e-6,
            'violation_rate': violation_rate,
            'modulus': mu
        }

class Subdifferential:
    """예비미분 클래스"""
    
    def __init__(self, convex_function: ConvexFunction):
        self.f = convex_function
        self.eps = 1e-8
    
    def compute_subdifferential(self, x: np.ndarray, 
                               method: str = 'numerical') -> List[np.ndarray]:
        """예비미분 계산"""
        if method == 'gradient' and self.f.grad:
            # 미분가능한 점에서는 그래디언트가 유일한 예비그래디언트
            return [self.f.numerical_gradient(x)]
        
        elif method == 'numerical':
            # 수치적 방법으로 예비그래디언트 근사
            subgradients = []
            
            # 여러 방향에서 방향미분 계산
            n = len(x)
            directions = []
            
            # 좌표축 방향들
            for i in range(n):
                e_i = np.zeros(n)
                e_i[i] = 1.0
                directions.append(e_i)
                directions.append(-e_i)
            
            # 무작위 방향들
            for _ in range(10):
                d = np.random.normal(0, 1, n)
                d = d / np.linalg.norm(d)
                directions.append(d)
            
            # 방향미분들로부터 예비그래디언트 구성
            directional_derivatives = []
            for d in directions:
                # f'(x; d) = lim_{t→0+} [f(x+td) - f(x)]/t
                t_vals = [1e-6, 1e-7, 1e-8]
                deriv_estimates = []
                
                for t in t_vals:
                    if self.f.domain and not self.f.domain.contains(x + t * d):
                        deriv_estimates.append(np.inf)
                    else:
                        deriv = (self.f(x + t * d) - self.f(x)) / t
                        deriv_estimates.append(deriv)
                
                # 가장 작은 추정값 사용 (상방향극한)
                min_deriv = min([d for d in deriv_estimates if np.isfinite(d)])
                if np.isfinite(min_deriv):
                    directional_derivatives.append((d, min_deriv))
            
            # 최소제곱법으로 예비그래디언트 근사
            if len(directional_derivatives) >= n:
                A = np.array([d for d, _ in directional_derivatives])
                b = np.array([deriv for _, deriv in directional_derivatives])
                
                try:
                    g = np.linalg.lstsq(A, b, rcond=None)[0]
                    subgradients.append(g)
                except:
                    # 실패시 그래디언트 사용
                    if self.f.grad:
                        subgradients.append(self.f.numerical_gradient(x))
            
            return subgradients if subgradients else [np.zeros(n)]
    
    def verify_subdifferential_property(self, x: np.ndarray, g: np.ndarray,
                                       test_points: List[np.ndarray]) -> bool:
        """예비미분 성질 확인: f(y) ≥ f(x) + g^T(y-x)"""
        f_x = self.f(x)
        
        for y in test_points:
            if self.f.domain and not self.f.domain.contains(y):
                continue
            
            f_y = self.f(y)
            linear_approx = f_x + np.dot(g, y - x)
            
            if f_y < linear_approx - 1e-10:
                return False
        
        return True
    
    def fermat_rule_check(self, x_star: np.ndarray, 
                         tolerance: float = 1e-6) -> Dict:
        """페르마 규칙 확인: 0 ∈ ∂f(x*)이면 x*는 최솟값"""
        subgrads = self.compute_subdifferential(x_star)
        
        # 0에 가장 가까운 예비그래디언트 찾기
        min_norm = float('inf')
        closest_subgrad = None
        
        for g in subgrads:
            norm_g = np.linalg.norm(g)
            if norm_g < min_norm:
                min_norm = norm_g
                closest_subgrad = g
        
        zero_in_subdiff = min_norm < tolerance
        
        return {
            'zero_in_subdifferential': zero_in_subdiff,
            'closest_subgradient_norm': min_norm,
            'closest_subgradient': closest_subgrad,
            'likely_optimum': zero_in_subdiff
        }

class ConjugateFunction:
    """켤레함수 클래스"""
    
    def __init__(self, convex_function: ConvexFunction):
        self.f = convex_function
    
    def compute_conjugate(self, y: np.ndarray, 
                         optimization_points: List[np.ndarray]) -> float:
        """켤레함수 계산: f*(y) = sup_x {y^T x - f(x)}"""
        max_value = -np.inf
        
        for x in optimization_points:
            if self.f.domain and not self.f.domain.contains(x):
                continue
            
            value = np.dot(y, x) - self.f(x)
            max_value = max(max_value, value)
        
        return max_value if max_value != -np.inf else np.inf
    
    def young_inequality_check(self, x: np.ndarray, y: np.ndarray,
                              optimization_points: List[np.ndarray]) -> Dict:
        """Young 부등식 확인: f(x) + f*(y) ≥ x^T y"""
        f_x = self.f(x)
        f_star_y = self.compute_conjugate(y, optimization_points)
        
        lhs = f_x + f_star_y
        rhs = np.dot(x, y)
        
        inequality_satisfied = lhs >= rhs - 1e-10
        gap = lhs - rhs
        
        return {
            'inequality_satisfied': inequality_satisfied,
            'lhs': lhs,
            'rhs': rhs,
            'gap': gap
        }
    
    def fenchel_moreau_check(self, test_points: List[np.ndarray],
                           optimization_points: List[np.ndarray]) -> Dict:
        """Fenchel-Moreau 정리 확인: f** = f (적절한 조건 하에서)"""
        errors = []
        
        for x in test_points:
            if self.f.domain and not self.f.domain.contains(x):
                continue
            
            # f**(x) = sup_y {x^T y - f*(y)}
            f_x = self.f(x)
            
            max_value = -np.inf
            for y in optimization_points:
                f_star_y = self.compute_conjugate(y, optimization_points)
                if np.isfinite(f_star_y):
                    value = np.dot(x, y) - f_star_y
                    max_value = max(max_value, value)
            
            f_double_star_x = max_value if max_value != -np.inf else np.inf
            
            if np.isfinite(f_x) and np.isfinite(f_double_star_x):
                error = abs(f_x - f_double_star_x)
                errors.append(error)
        
        if not errors:
            return {'fenchel_moreau_holds': False, 'average_error': np.inf}
        
        average_error = np.mean(errors)
        max_error = np.max(errors)
        
        return {
            'fenchel_moreau_holds': average_error < 1e-6,
            'average_error': average_error,
            'max_error': max_error,
            'num_tests': len(errors)
        }

class ProximalOperator:
    """근접 연산자 클래스"""
    
    def __init__(self, convex_function: ConvexFunction):
        self.f = convex_function
    
    def compute_prox(self, v: np.ndarray, gamma: float = 1.0,
                    method: str = 'optimization') -> np.ndarray:
        """
        근접 연산자 계산: prox_γf(v) = argmin_x {f(x) + (1/2γ)||x-v||²}
        """
        if method == 'optimization':
            def objective(x):
                return self.f(x) + (1.0 / (2 * gamma)) * np.sum((x - v)**2)
            
            # 초기값으로 v 사용
            result = minimize(objective, v, method='BFGS')
            
            if result.success:
                return result.x
            else:
                # BFGS 실패시 Nelder-Mead 시도
                result = minimize(objective, v, method='Nelder-Mead')
                return result.x if result.success else v
        
        elif method == 'closed_form':
            # 특정 함수들의 닫힌형 해 (구현 예시)
            return self._closed_form_prox(v, gamma)
    
    def _closed_form_prox(self, v: np.ndarray, gamma: float) -> np.ndarray:
        """특정 함수들의 닫힌형 근접 연산자"""
        # 이 구현에서는 단순히 v를 반환 (실제로는 함수에 따라 다름)
        return v
    
    def verify_prox_properties(self, test_points: List[np.ndarray],
                              gamma: float = 1.0) -> Dict:
        """근접 연산자 성질 확인"""
        results = {}
        
        # 1. 비확장성: ||prox(x) - prox(y)|| ≤ ||x - y||
        nonexpansive_violations = 0
        nonexpansive_tests = 0
        
        for i, x in enumerate(test_points[:5]):
            for y in test_points[i+1:6]:
                prox_x = self.compute_prox(x, gamma)
                prox_y = self.compute_prox(y, gamma)
                
                dist_prox = np.linalg.norm(prox_x - prox_y)
                dist_orig = np.linalg.norm(x - y)
                
                if dist_prox > dist_orig + 1e-10:
                    nonexpansive_violations += 1
                
                nonexpansive_tests += 1
        
        results['nonexpansive'] = {
            'satisfied': nonexpansive_violations == 0,
            'violation_rate': nonexpansive_violations / max(nonexpansive_tests, 1)
        }
        
        # 2. 고정점 조건: x = prox(x) ⟺ 0 ∈ ∂f(x)
        fixed_point_results = []
        subdiff = Subdifferential(self.f)
        
        for x in test_points[:3]:
            prox_x = self.compute_prox(x, gamma)
            is_fixed_point = np.linalg.norm(x - prox_x) < 1e-6
            
            fermat_check = subdiff.fermat_rule_check(x)
            zero_in_subdiff = fermat_check['zero_in_subdifferential']
            
            fixed_point_results.append({
                'point': x,
                'is_fixed_point': is_fixed_point,
                'zero_in_subdiff': zero_in_subdiff,
                'consistent': is_fixed_point == zero_in_subdiff
            })
        
        results['fixed_point'] = fixed_point_results
        
        return results
    
    def moreau_decomposition(self, x: np.ndarray, 
                           conjugate: ConjugateFunction,
                           optimization_points: List[np.ndarray]) -> Dict:
        """Moreau 분해: x = prox_f(x) + prox_f*(x)"""
        
        # prox_f(x)
        prox_f = self.compute_prox(x)
        
        # f*의 근접 연산자 (f*도 볼록함수라고 가정)
        # 실제로는 f*를 ConvexFunction으로 만들어야 함
        def f_star_func(y):
            return conjugate.compute_conjugate(y, optimization_points)
        
        f_star = ConvexFunction(f_star_func)
        prox_f_star_op = ProximalOperator(f_star)
        prox_f_star = prox_f_star_op.compute_prox(x)
        
        # 분해 확인
        decomposition = prox_f + prox_f_star
        error = np.linalg.norm(x - decomposition)
        
        # 직교성 확인
        orthogonality = np.abs(np.dot(prox_f, prox_f_star))
        
        return {
            'prox_f': prox_f,
            'prox_f_star': prox_f_star,
            'decomposition_error': error,
            'orthogonality_violation': orthogonality,
            'moreau_identity_holds': error < 1e-6
        }

class KKTConditions:
    """KKT 조건 클래스"""
    
    def __init__(self, objective: ConvexFunction,
                 inequality_constraints: List[ConvexFunction],
                 equality_constraints: List[Callable]):
        """
        KKT 조건 초기화
        
        Args:
            objective: 목적함수 f₀(x)
            inequality_constraints: 부등식 제약 [f₁(x), ..., fₘ(x)]
            equality_constraints: 등식 제약 [h₁(x), ..., hₚ(x)]
        """
        self.f0 = objective
        self.fi = inequality_constraints
        self.hj = equality_constraints
        self.m = len(inequality_constraints)
        self.p = len(equality_constraints)
    
    def check_kkt_conditions(self, x: np.ndarray, 
                           lambda_vals: np.ndarray,
                           nu_vals: np.ndarray) -> Dict:
        """KKT 조건 확인"""
        results = {}
        
        # 1. 정류성 조건: ∇f₀ + Σλᵢ∇fᵢ + Σνⱼ∇hⱼ = 0
        grad_f0 = self.f0.numerical_gradient(x)
        
        grad_lagrangian = grad_f0.copy()
        
        for i, fi in enumerate(self.fi):
            grad_fi = fi.numerical_gradient(x)
            grad_lagrangian += lambda_vals[i] * grad_fi
        
        for j, hj in enumerate(self.hj):
            # 수치적 그래디언트
            n = len(x)
            grad_hj = np.zeros(n)
            eps = 1e-8
            
            for k in range(n):
                x_plus = x.copy()
                x_minus = x.copy()
                x_plus[k] += eps
                x_minus[k] -= eps
                
                grad_hj[k] = (hj(x_plus) - hj(x_minus)) / (2 * eps)
            
            grad_lagrangian += nu_vals[j] * grad_hj
        
        stationarity_error = np.linalg.norm(grad_lagrangian)
        results['stationarity'] = {
            'error': stationarity_error,
            'satisfied': stationarity_error < 1e-6
        }
        
        # 2. 원시 실행가능성
        inequality_violations = []
        for i, fi in enumerate(self.fi):
            fi_val = fi(x)
            if fi_val > 1e-10:
                inequality_violations.append(fi_val)
        
        equality_violations = []
        for j, hj in enumerate(self.hj):
            hj_val = abs(hj(x))
            if hj_val > 1e-10:
                equality_violations.append(hj_val)
        
        results['primal_feasibility'] = {
            'inequality_violations': inequality_violations,
            'equality_violations': equality_violations,
            'feasible': len(inequality_violations) == 0 and len(equality_violations) == 0
        }
        
        # 3. 쌍대 실행가능성: λᵢ ≥ 0
        dual_violations = []
        for i, lam in enumerate(lambda_vals):
            if lam < -1e-10:
                dual_violations.append(lam)
        
        results['dual_feasibility'] = {
            'violations': dual_violations,
            'feasible': len(dual_violations) == 0
        }
        
        # 4. 보완 여분성: λᵢfᵢ(x) = 0
        complementarity_violations = []
        for i, fi in enumerate(self.fi):
            fi_val = fi(x)
            violation = abs(lambda_vals[i] * fi_val)
            if violation > 1e-10:
                complementarity_violations.append(violation)
        
        results['complementary_slackness'] = {
            'violations': complementarity_violations,
            'satisfied': len(complementarity_violations) == 0
        }
        
        # 전체 KKT 조건
        all_satisfied = (results['stationarity']['satisfied'] and
                        results['primal_feasibility']['feasible'] and
                        results['dual_feasibility']['feasible'] and
                        results['complementary_slackness']['satisfied'])
        
        results['kkt_satisfied'] = all_satisfied
        
        return results
    
    def solve_kkt_system(self, x0: np.ndarray) -> Dict:
        """KKT 시스템 해결 (간단한 경우)"""
        # 이차계획법의 경우 KKT 조건이 선형시스템
        # 일반적인 경우는 더 복잡한 해법 필요
        
        try:
            # CVXPY를 사용한 해결 시도
            n = len(x0)
            x = cp.Variable(n)
            
            # 목적함수 (이차근사)
            f0_val = self.f0(x0)
            grad_f0 = self.f0.numerical_gradient(x0)
            hess_f0 = self.f0.numerical_hessian(x0)
            
            objective = f0_val + grad_f0.T @ (x - x0) + 0.5 * cp.quad_form(x - x0, hess_f0)
            
            constraints = []
            
            # 부등식 제약 (선형근사)
            for fi in self.fi:
                fi_val = fi(x0)
                grad_fi = fi.numerical_gradient(x0)
                constraints.append(fi_val + grad_fi.T @ (x - x0) <= 0)
            
            # 등식 제약 (선형근사)
            for hj in self.hj:
                hj_val = hj(x0)
                grad_hj = np.zeros(n)
                eps = 1e-8
                
                for k in range(n):
                    x_plus = x0.copy()
                    x_minus = x0.copy()
                    x_plus[k] += eps
                    x_minus[k] -= eps
                    
                    grad_hj[k] = (hj(x_plus) - hj(x_minus)) / (2 * eps)
                
                constraints.append(hj_val + grad_hj.T @ (x - x0) == 0)
            
            # 문제 해결
            prob = cp.Problem(cp.Minimize(objective), constraints)
            prob.solve()
            
            if prob.status == cp.OPTIMAL:
                return {
                    'success': True,
                    'x_optimal': x.value,
                    'optimal_value': prob.value,
                    'dual_vars': prob.solution.dual_vars if hasattr(prob.solution, 'dual_vars') else None
                }
            else:
                return {'success': False, 'status': prob.status}
                
        except Exception as e:
            return {'success': False, 'error': str(e)}

class OptimizationAlgorithms:
    """최적화 알고리즘 클래스"""
    
    def __init__(self):
        pass
    
    def gradient_descent(self, f: ConvexFunction, x0: np.ndarray,
                        step_size: float = 0.01, max_iters: int = 1000,
                        tolerance: float = 1e-6) -> Dict:
        """그래디언트 하강법"""
        x = x0.copy()
        history = [x.copy()]
        f_values = [f(x)]
        gradients = []
        
        for iteration in range(max_iters):
            grad = f.numerical_gradient(x)
            gradients.append(grad.copy())
            
            # 종료 조건
            if np.linalg.norm(grad) < tolerance:
                break
            
            # 업데이트
            x = x - step_size * grad
            history.append(x.copy())
            f_values.append(f(x))
        
        return {
            'x_optimal': x,
            'f_optimal': f(x),
            'iterations': iteration + 1,
            'converged': np.linalg.norm(gradients[-1]) < tolerance,
            'history': np.array(history),
            'f_values': np.array(f_values),
            'final_gradient_norm': np.linalg.norm(gradients[-1])
        }
    
    def proximal_gradient(self, f: ConvexFunction, g: ConvexFunction,
                         x0: np.ndarray, step_size: float = 0.01,
                         max_iters: int = 1000, tolerance: float = 1e-6) -> Dict:
        """근접 그래디언트 방법"""
        x = x0.copy()
        history = [x.copy()]
        f_values = [f(x) + g(x)]
        
        prox_g = ProximalOperator(g)
        
        for iteration in range(max_iters):
            # 그래디언트 스텝
            grad_f = f.numerical_gradient(x)
            y = x - step_size * grad_f
            
            # 근접 스텝
            x_new = prox_g.compute_prox(y, step_size)
            
            # 수렴 확인
            if np.linalg.norm(x_new - x) < tolerance:
                break
            
            x = x_new
            history.append(x.copy())
            f_values.append(f(x) + g(x))
        
        return {
            'x_optimal': x,
            'f_optimal': f(x) + g(x),
            'iterations': iteration + 1,
            'converged': iteration < max_iters - 1,
            'history': np.array(history),
            'f_values': np.array(f_values)
        }
    
    def admm(self, f: ConvexFunction, g: ConvexFunction, A: np.ndarray,
            x0: np.ndarray, z0: np.ndarray, rho: float = 1.0,
            max_iters: int = 1000, tolerance: float = 1e-6) -> Dict:
        """ADMM (Alternating Direction Method of Multipliers)"""
        # min f(x) + g(z) s.t. Ax = z
        
        x = x0.copy()
        z = z0.copy()
        u = np.zeros_like(A @ x)  # 쌍대 변수
        
        history_x = [x.copy()]
        history_z = [z.copy()]
        residuals = []
        
        for iteration in range(max_iters):
            # x-업데이트: min f(x) + (ρ/2)||Ax - z + u||²
            def x_objective(x_var):
                residual = A @ x_var - z + u
                return f(x_var) + 0.5 * rho * np.sum(residual**2)
            
            result_x = minimize(x_objective, x, method='BFGS')
            if result_x.success:
                x = result_x.x
            
            # z-업데이트: min g(z) + (ρ/2)||Ax - z + u||²
            def z_objective(z_var):
                residual = A @ x - z_var + u
                return g(z_var) + 0.5 * rho * np.sum(residual**2)
            
            result_z = minimize(z_objective, z, method='BFGS')
            if result_z.success:
                z = result_z.x
            
            # u-업데이트
            u = u + (A @ x - z)
            
            # 잔차 계산
            primal_residual = np.linalg.norm(A @ x - z)
            dual_residual = np.linalg.norm(rho * A.T @ (z - history_z[-1]) if len(history_z) > 1 else 0)
            
            residuals.append((primal_residual, dual_residual))
            history_x.append(x.copy())
            history_z.append(z.copy())
            
            # 수렴 확인
            if primal_residual < tolerance and dual_residual < tolerance:
                break
        
        return {
            'x_optimal': x,
            'z_optimal': z,
            'u_optimal': u,
            'iterations': iteration + 1,
            'converged': iteration < max_iters - 1,
            'history_x': np.array(history_x),
            'history_z': np.array(history_z),
            'residuals': residuals
        }

class ConvexOptimizationVisualizer:
    """볼록 최적화 시각화 클래스"""
    
    def __init__(self):
        pass
    
    def plot_convex_function_2d(self, f: ConvexFunction, 
                               x_range: Tuple[float, float],
                               y_range: Tuple[float, float]):
        """2D 볼록함수 시각화"""
        x_vals = np.linspace(x_range[0], x_range[1], 100)
        y_vals = np.linspace(y_range[0], y_range[1], 100)
        X, Y = np.meshgrid(x_vals, y_vals)
        
        Z = np.zeros_like(X)
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                Z[i, j] = f(np.array([X[i, j], Y[i, j]]))
        
        fig = plt.figure(figsize=(15, 5))
        
        # 3D 표면
        ax1 = fig.add_subplot(131, projection='3d')
        surf = ax1.plot_surface(X, Y, Z, cmap='viridis', alpha=0.7)
        ax1.set_xlabel('x₁')
        ax1.set_ylabel('x₂')
        ax1.set_zlabel('f(x₁, x₂)')
        ax1.set_title('3D Surface')
        
        # 등고선
        ax2 = fig.add_subplot(132)
        contour = ax2.contour(X, Y, Z, levels=20)
        ax2.clabel(contour, inline=True, fontsize=8)
        ax2.set_xlabel('x₁')
        ax2.set_ylabel('x₂')
        ax2.set_title('Contour Plot')
        ax2.grid(True)
        
        # 등고선 (색칠)
        ax3 = fig.add_subplot(133)
        contourf = ax3.contourf(X, Y, Z, levels=20, cmap='viridis')
        fig.colorbar(contourf, ax=ax3)
        ax3.set_xlabel('x₁')
        ax3.set_ylabel('x₂')
        ax3.set_title('Filled Contour')
        
        plt.tight_layout()
        plt.show()
    
    def plot_optimization_path(self, algorithm_result: Dict, 
                              f: ConvexFunction = None):
        """최적화 경로 시각화"""
        history = algorithm_result['history']
        f_values = algorithm_result['f_values']
        
        if history.shape[1] == 2:  # 2D 문제
            plt.figure(figsize=(12, 5))
            
            # 최적화 경로
            plt.subplot(1, 2, 1)
            plt.plot(history[:, 0], history[:, 1], 'bo-', markersize=4, linewidth=2)
            plt.plot(history[0, 0], history[0, 1], 'go', markersize=8, label='Start')
            plt.plot(history[-1, 0], history[-1, 1], 'ro', markersize=8, label='End')
            
            # 등고선 추가 (함수가 주어진 경우)
            if f is not None:
                x_range = (history[:, 0].min() - 1, history[:, 0].max() + 1)
                y_range = (history[:, 1].min() - 1, history[:, 1].max() + 1)
                x_vals = np.linspace(x_range[0], x_range[1], 50)
                y_vals = np.linspace(y_range[0], y_range[1], 50)
                X, Y = np.meshgrid(x_vals, y_vals)
                
                Z = np.zeros_like(X)
                for i in range(X.shape[0]):
                    for j in range(X.shape[1]):
                        Z[i, j] = f(np.array([X[i, j], Y[i, j]]))
                
                plt.contour(X, Y, Z, levels=15, alpha=0.6)
            
            plt.xlabel('x₁')
            plt.ylabel('x₂')
            plt.title('Optimization Path')
            plt.legend()
            plt.grid(True)
            
            # 함수값 수렴
            plt.subplot(1, 2, 2)
            plt.semilogy(f_values, 'b-', linewidth=2)
            plt.xlabel('Iteration')
            plt.ylabel('Function Value')
            plt.title('Convergence')
            plt.grid(True)
            
        else:  # 고차원 문제
            plt.figure(figsize=(10, 4))
            
            # 함수값 수렴
            plt.subplot(1, 2, 1)
            plt.semilogy(f_values, 'b-', linewidth=2)
            plt.xlabel('Iteration')
            plt.ylabel('Function Value')
            plt.title('Function Value Convergence')
            plt.grid(True)
            
            # 매개변수 변화
            plt.subplot(1, 2, 2)
            for i in range(min(5, history.shape[1])):  # 처음 5개 차원만
                plt.plot(history[:, i], label=f'x_{i+1}')
            plt.xlabel('Iteration')
            plt.ylabel('Parameter Value')
            plt.title('Parameter Evolution')
            plt.legend()
            plt.grid(True)
        
        plt.tight_layout()
        plt.show()
        
        # 수치 분석
        print(f"최적화 결과:")
        print(f"  반복 횟수: {algorithm_result['iterations']}")
        print(f"  수렴 여부: {algorithm_result['converged']}")
        print(f"  최적 함수값: {algorithm_result['f_optimal']:.6f}")
        print(f"  최적점: {algorithm_result['x_optimal']}")
    
    def plot_kkt_analysis(self, kkt_result: Dict):
        """KKT 조건 분석 시각화"""
        conditions = ['Stationarity', 'Primal Feasibility', 
                     'Dual Feasibility', 'Complementary Slackness']
        
        satisfied = [
            kkt_result['stationarity']['satisfied'],
            kkt_result['primal_feasibility']['feasible'],
            kkt_result['dual_feasibility']['feasible'],
            kkt_result['complementary_slackness']['satisfied']
        ]
        
        errors = [
            kkt_result['stationarity']['error'],
            len(kkt_result['primal_feasibility']['inequality_violations']) + 
            len(kkt_result['primal_feasibility']['equality_violations']),
            len(kkt_result['dual_feasibility']['violations']),
            len(kkt_result['complementary_slackness']['violations'])
        ]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # 만족도
        colors = ['green' if s else 'red' for s in satisfied]
        ax1.bar(conditions, [1 if s else 0 for s in satisfied], color=colors, alpha=0.7)
        ax1.set_ylabel('Satisfied (1) / Violated (0)')
        ax1.set_title('KKT Conditions Satisfaction')
        ax1.set_ylim([0, 1.2])
        
        # 오차/위반 수
        ax2.bar(conditions, errors, alpha=0.7)
        ax2.set_ylabel('Error/Violation Count')
        ax2.set_title('KKT Conditions Errors')
        ax2.set_yscale('log')
        
        for ax in [ax1, ax2]:
            ax.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
        
        print(f"KKT 조건 분석:")
        print(f"  전체 만족: {kkt_result['kkt_satisfied']}")
        for condition, status in zip(conditions, satisfied):
            print(f"  {condition}: {'✓' if status else '✗'}")

def demonstrate_convex_analysis_optimization():
    """볼록 해석학과 최적화 이론 시연"""
    print("=== Day 60: 볼록 해석학과 최적화 이론 시연 ===\n")
    
    # 1. 볼록집합의 성질
    print("1. 볼록집합의 성질")
    print("-" * 50)
    
    # 볼록집합들 정의
    def unit_ball_2d(x):
        return np.linalg.norm(x) <= 1.0
    
    def simplex_2d(x):
        return x[0] >= 0 and x[1] >= 0 and x[0] + x[1] <= 1
    
    def halfspace(x):
        return x[0] + 2*x[1] <= 3
    
    # 볼록집합 객체 생성
    unit_ball = ConvexSet(unit_ball_2d, name="Unit Ball")
    simplex = ConvexSet(simplex_2d, name="Unit Simplex")
    half_space = ConvexSet(halfspace, name="Half Space")
    
    # 테스트 점들
    test_points_2d = [
        np.array([0.0, 0.0]),
        np.array([0.5, 0.3]),
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0]),
        np.array([-0.5, 0.5]),
        np.array([0.3, 0.4]),
        np.array([2.0, 1.0])
    ]
    
    for conv_set in [unit_ball, simplex, half_space]:
        convexity_result = conv_set.verify_convexity(test_points_2d, 50)
        print(f"\n{conv_set.name}:")
        print(f"  볼록성: {convexity_result['convex']}")
        print(f"  위반률: {convexity_result['violation_rate']:.2e}")
        print(f"  테스트 수: {convexity_result['tests_performed']}")
        
        # 지지함수 계산
        direction = np.array([1.0, 1.0])
        support_val = conv_set.support_function(direction, test_points_2d)
        print(f"  지지함수 σ([1,1]): {support_val:.4f}")
    
    # 2. 볼록함수의 성질
    print("\n\n2. 볼록함수의 성질")
    print("-" * 50)
    
    # 볼록함수들 정의
    def quadratic_func(x):
        return 0.5 * x[0]**2 + x[1]**2 + x[0]*x[1] + 2*x[0] - x[1]
    
    def quadratic_grad(x):
        return np.array([x[0] + x[1] + 2, 2*x[1] + x[0] - 1])
    
    def quadratic_hess(x):
        return np.array([[1, 1], [1, 2]])
    
    def absolute_sum(x):
        return np.sum(np.abs(x))
    
    def max_function(x):
        return np.max([x[0]**2, x[1]**2, (x[0] - x[1])**2])
    
    # 볼록함수 객체 생성
    quadratic = ConvexFunction(quadratic_func, quadratic_grad, quadratic_hess)
    l1_norm = ConvexFunction(absolute_sum)
    max_func = ConvexFunction(max_function)
    
    functions = [
        ("Quadratic", quadratic),
        ("L1 Norm", l1_norm),
        ("Max Function", max_func)
    ]
    
    for name, func in functions:
        print(f"\n{name} 함수:")
        
        # 1차 조건으로 볼록성 검증
        first_order = func.verify_convexity_first_order(test_points_2d)
        print(f"  1차 조건 볼록성: {first_order['convex']}")
        print(f"  위반률: {first_order['violation_rate']:.2e}")
        
        # 2차 조건으로 볼록성 검증 (미분가능한 경우)
        if func.hess:
            second_order = func.verify_convexity_second_order(test_points_2d)
            print(f"  2차 조건 볼록성: {second_order['convex']}")
        
        # 강볼록성 확인
        if func.hess:
            strong_convex = func.is_strongly_convex(test_points_2d, 0.5)
            print(f"  강볼록성 (μ=0.5): {strong_convex['strongly_convex']}")
    
    # 3. 예비미분
    print("\n\n3. 예비미분 (Subdifferential)")
    print("-" * 50)
    
    # L1 노름의 예비미분 분석
    subdiff_l1 = Subdifferential(l1_norm)
    
    test_points_subdiff = [
        np.array([1.0, 2.0]),   # 미분가능점
        np.array([0.0, 1.0]),   # 일부 좌표 0
        np.array([0.0, 0.0])    # 원점 (비미분가능)
    ]
    
    for point in test_points_subdiff:
        print(f"\n점 {point}에서의 예비미분:")
        
        subgrads = subdiff_l1.compute_subdifferential(point)
        print(f"  예비그래디언트들: {[g for g in subgrads]}")
        
        # 예비미분 성질 확인
        for g in subgrads:
            is_valid = subdiff_l1.verify_subdifferential_property(point, g, test_points_2d)
            print(f"  {g}: 유효성 = {is_valid}")
        
        # 페르마 규칙 확인
        fermat = subdiff_l1.fermat_rule_check(point)
        print(f"  최적점 가능성: {fermat['likely_optimum']}")
        print(f"  0에 가장 가까운 예비그래디언트 노름: {fermat['closest_subgradient_norm']:.6f}")
    
    # 4. 켤레함수
    print("\n\n4. 켤레함수 (Convex Conjugate)")
    print("-" * 50)
    
    # 이차함수의 켤레함수
    conjugate_quad = ConjugateFunction(quadratic)
    
    # 켤레함수 계산용 최적화 점들
    optimization_points = [np.array([x, y]) for x in np.linspace(-3, 3, 10) 
                          for y in np.linspace(-3, 3, 10)]
    
    # 여러 점에서 켤레함수 계산
    test_y_points = [
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0]),
        np.array([1.0, 1.0]),
        np.array([-1.0, 0.5])
    ]
    
    for y in test_y_points:
        f_star_y = conjugate_quad.compute_conjugate(y, optimization_points)
        print(f"f*({y}) = {f_star_y:.4f}")
        
        # Young 부등식 확인
        x_test = np.array([0.5, -0.3])
        young_result = conjugate_quad.young_inequality_check(x_test, y, optimization_points)
        print(f"  Young 부등식 (x={x_test}): {young_result['inequality_satisfied']}")
        print(f"    간격: {young_result['gap']:.6f}")
    
    # Fenchel-Moreau 정리 확인
    fenchel_moreau = conjugate_quad.fenchel_moreau_check(test_points_2d[:4], optimization_points)
    print(f"\nFenchel-Moreau 정리:")
    print(f"  성립: {fenchel_moreau['fenchel_moreau_holds']}")
    print(f"  평균 오차: {fenchel_moreau['average_error']:.2e}")
    
    # 5. 근접 연산자
    print("\n\n5. 근접 연산자 (Proximal Operator)")
    print("-" * 50)
    
    # L1 노름의 근접 연산자 (soft thresholding)
    prox_l1 = ProximalOperator(l1_norm)
    
    test_v_points = [
        np.array([2.0, -1.5]),
        np.array([0.5, 0.3]),
        np.array([-0.2, 0.8])
    ]
    
    gamma_values = [0.1, 0.5, 1.0]
    
    for v in test_v_points:
        print(f"\nv = {v}:")
        for gamma in gamma_values:
            prox_result = prox_l1.compute_prox(v, gamma)
            print(f"  prox_{gamma}(v) = {prox_result}")
    
    # 근접 연산자 성질 확인
    prox_properties = prox_l1.verify_prox_properties(test_points_2d[:5], gamma=1.0)
    print(f"\n근접 연산자 성질:")
    print(f"  비확장성: {prox_properties['nonexpansive']['satisfied']}")
    
    # Moreau 분해
    conjugate_l1 = ConjugateFunction(l1_norm)
    moreau_result = prox_l1.moreau_decomposition(np.array([1.5, -2.0]), 
                                               conjugate_l1, optimization_points)
    print(f"  Moreau 분해 성립: {moreau_result['moreau_identity_holds']}")
    print(f"  분해 오차: {moreau_result['decomposition_error']:.2e}")
    
    # 6. 제약 최적화와 KKT 조건
    print("\n\n6. KKT 조건")
    print("-" * 50)
    
    # 간단한 제약 최적화 문제
    # min x₁² + x₂² s.t. x₁ + x₂ - 1 ≥ 0, x₁ ≥ 0, x₂ ≥ 0
    
    def objective_simple(x):
        return x[0]**2 + x[1]**2
    
    def constraint1(x):
        return -(x[0] + x[1] - 1)  # x₁ + x₂ - 1 ≥ 0 → -(x₁ + x₂ - 1) ≤ 0
    
    def constraint2(x):
        return -x[0]  # x₁ ≥ 0 → -x₁ ≤ 0
    
    def constraint3(x):
        return -x[1]  # x₂ ≥ 0 → -x₂ ≤ 0
    
    obj_func = ConvexFunction(objective_simple)
    constraints = [
        ConvexFunction(constraint1),
        ConvexFunction(constraint2),
        ConvexFunction(constraint3)
    ]
    
    kkt_system = KKTConditions(obj_func, constraints, [])
    
    # 후보해와 라그랑주 승수들
    x_candidate = np.array([0.5, 0.5])
    lambda_candidate = np.array([1.0, 0.0, 0.0])
    nu_candidate = np.array([])
    
    print(f"후보해: {x_candidate}")
    print(f"라그랑주 승수: {lambda_candidate}")
    
    kkt_result = kkt_system.check_kkt_conditions(x_candidate, lambda_candidate, nu_candidate)
    
    print(f"\nKKT 조건 확인:")
    print(f"  전체 만족: {kkt_result['kkt_satisfied']}")
    print(f"  정류성: {kkt_result['stationarity']['satisfied']} (오차: {kkt_result['stationarity']['error']:.2e})")
    print(f"  원시 실행가능성: {kkt_result['primal_feasibility']['feasible']}")
    print(f"  쌍대 실행가능성: {kkt_result['dual_feasibility']['feasible']}")
    print(f"  보완 여분성: {kkt_result['complementary_slackness']['satisfied']}")
    
    # 7. 최적화 알고리즘
    print("\n\n7. 최적화 알고리즘")
    print("-" * 50)
    
    algorithms = OptimizationAlgorithms()
    
    # 그래디언트 하강법
    print("그래디언트 하강법:")
    x0 = np.array([2.0, -1.0])
    gd_result = algorithms.gradient_descent(quadratic, x0, step_size=0.1, max_iters=100)
    
    print(f"  시작점: {x0}")
    print(f"  최적점: {gd_result['x_optimal']}")
    print(f"  최적 함수값: {gd_result['f_optimal']:.6f}")
    print(f"  반복 횟수: {gd_result['iterations']}")
    print(f"  수렴: {gd_result['converged']}")
    
    # 근접 그래디언트 방법 (composite optimization)
    print(f"\n근접 그래디언트 방법:")
    
    # f(x) = ½||x||² (smooth), g(x) = λ||x||₁ (non-smooth)
    def smooth_part(x):
        return 0.5 * np.sum(x**2)
    
    def smooth_grad(x):
        return x
    
    smooth_f = ConvexFunction(smooth_part, smooth_grad)
    
    # L1 정규화 강도
    lambda_reg = 0.5
    def l1_reg(x):
        return lambda_reg * np.sum(np.abs(x))
    
    l1_g = ConvexFunction(l1_reg)
    
    pg_result = algorithms.proximal_gradient(smooth_f, l1_g, x0, step_size=0.1, max_iters=100)
    
    print(f"  복합 최적화: min ½||x||² + {lambda_reg}||x||₁")
    print(f"  최적점: {pg_result['x_optimal']}")
    print(f"  최적 함수값: {pg_result['f_optimal']:.6f}")
    print(f"  반복 횟수: {pg_result['iterations']}")
    
    # 8. 시각화
    print("\n\n8. 시각화")
    print("-" * 50)
    
    visualizer = ConvexOptimizationVisualizer()
    
    # 볼록함수 시각화
    print("이차 함수를 시각화합니다...")
    visualizer.plot_convex_function_2d(quadratic, (-3, 3), (-3, 3))
    
    # 최적화 경로 시각화
    print("그래디언트 하강법 경로를 시각화합니다...")
    visualizer.plot_optimization_path(gd_result, quadratic)
    
    print("근접 그래디언트 방법 경로를 시각화합니다...")
    visualizer.plot_optimization_path(pg_result)
    
    # KKT 조건 시각화
    print("KKT 조건 분석을 시각화합니다...")
    visualizer.plot_kkt_analysis(kkt_result)
    
    # 9. 이론적 검증
    print("\n\n9. 이론적 검증")
    print("-" * 50)
    
    # 볼록성과 최적화의 관계
    print("볼록성의 중요성:")
    print("  - 모든 국소 최솟값이 전역 최솟값")
    print("  - 1차 조건이 최적성의 충분조건")
    print("  - 효율적인 알고리즘의 수렴성 보장")
    
    # 쌍대성의 중요성
    print(f"\n쌍대성의 중요성:")
    print("  - 원문제와 쌍대문제의 최적값 관계")
    print("  - 라그랑주 승수의 경제적 해석")
    print("  - 민감도 분석과 안정성")
    
    # 현대적 응용
    print(f"\n현대적 응용:")
    print("  - 기계학습: SVM, Lasso, 딥러닝 정규화")
    print("  - 신호처리: 압축센싱, 이미지 복원")
    print("  - 경제학: 균형 이론, 게임이론")
    print("  - 제어이론: 모델 예측 제어, 강건 제어")
    
    print(f"\n볼록 해석학의 위력:")
    print("  - 수학적 아름다움: 기하학과 해석학의 조화")
    print("  - 실용적 가치: 전역 최적화의 보장")
    print("  - 알고리즘적 효율성: 다항 시간 해법")
    print("  - 이론적 완벽성: 쌍대성과 최적성 조건")

if __name__ == "__main__":
    demonstrate_convex_analysis_optimization()