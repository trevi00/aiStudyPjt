"""
Day 24: 제약 최적화 해결 방법 (Constrained Optimization Methods) 구현

페널티 방법, 배리어 방법, 증강 라그랑주 방법, SQP 등 
다양한 제약 최적화 알고리즘의 구현과 비교입니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize, differential_evolution
from scipy.linalg import solve, cholesky, LinAlgError
import warnings
warnings.filterwarnings('ignore')

class PenaltyMethod:
    """페널티 방법 (Penalty Methods) 구현"""
    
    def __init__(self, tol=1e-6, max_penalty=1e8):
        self.tol = tol
        self.max_penalty = max_penalty
        self.history = []
        
    def exterior_penalty(self, f, g_eq=None, g_ineq=None, x0=None, 
                        rho_schedule=None):
        """외부 페널티 방법"""
        
        if x0 is None:
            x0 = np.zeros(2)
            
        if rho_schedule is None:
            rho_schedule = [1, 10, 100, 1000, 10000]
            
        x = x0.copy()
        self.history = []
        
        print("외부 페널티 방법 시작")
        print("=" * 50)
        
        for i, rho in enumerate(rho_schedule):
            print(f"\\n페널티 매개변수: ρ = {rho}")
            
            # 페널티 목적함수 정의
            def penalty_objective(x):
                obj = f(x)
                
                # 등식 제약 페널티
                if g_eq:
                    eq_penalty = sum(gi(x)**2 for gi in g_eq)
                    obj += rho * eq_penalty
                
                # 부등식 제약 페널티
                if g_ineq:
                    ineq_penalty = sum(max(0, hi(x))**2 for hi in g_ineq)
                    obj += rho * ineq_penalty
                
                return obj
            
            # 무제약 최적화 수행
            result = minimize(penalty_objective, x, method='BFGS', 
                            options={'gtol': self.tol})
            
            x = result.x
            
            # 제약 위반 확인
            eq_violation = 0
            if g_eq:
                eq_violation = max(abs(gi(x)) for gi in g_eq)
                
            ineq_violation = 0
            if g_ineq:
                ineq_violation = max(max(0, hi(x)) for hi in g_ineq)
                
            total_violation = max(eq_violation, ineq_violation)
            
            print(f"현재 해: x = {x}")
            print(f"목적함수: f(x) = {f(x):.6f}")
            print(f"제약 위반: {total_violation:.6f}")
            
            # 기록 저장
            self.history.append({
                'iteration': i,
                'rho': rho,
                'x': x.copy(),
                'f_value': f(x),
                'constraint_violation': total_violation,
                'penalty_value': penalty_objective(x)
            })
            
            # 수렴 확인
            if total_violation < self.tol:
                print(f"\\n수렴! 총 {i+1}회 반복")
                break
                
            if rho > self.max_penalty:
                print(f"\\n최대 페널티 매개변수에 도달. 종료.")
                break
        
        return {
            'x': x,
            'f_value': f(x),
            'constraint_violation': total_violation,
            'history': self.history,
            'success': total_violation < self.tol
        }
    
    def exact_penalty_l1(self, f, g_eq=None, g_ineq=None, x0=None, sigma=1.0):
        """L1 정확 페널티 방법 (비미분성으로 인해 간단 구현)"""
        
        if x0 is None:
            x0 = np.zeros(2)
            
        def l1_penalty_objective(x):
            obj = f(x)
            
            # L1 페널티
            if g_eq:
                obj += sigma * sum(abs(gi(x)) for gi in g_eq)
            if g_ineq:
                obj += sigma * sum(max(0, hi(x)) for hi in g_ineq)
                
            return obj
        
        # 비미분성 때문에 derivative-free 방법 사용
        result = differential_evolution(l1_penalty_objective, 
                                      bounds=[(-5, 5)] * len(x0),
                                      seed=42)
        
        return {
            'x': result.x,
            'f_value': f(result.x),
            'penalty_value': result.fun,
            'success': result.success
        }

class BarrierMethod:
    """배리어 방법 (Barrier Methods) 구현"""
    
    def __init__(self, tol=1e-6, mu_schedule=None):
        self.tol = tol
        self.mu_schedule = mu_schedule or [1.0, 0.1, 0.01, 0.001, 1e-4]
        self.history = []
        
    def log_barrier(self, f, g_ineq, x0):
        """로그 배리어 방법"""
        
        # 초기 내부점 확인
        if not self._is_interior_point(x0, g_ineq):
            print("초기점이 내부점이 아닙니다. 내부점을 찾는 중...")
            x0 = self._find_interior_point(g_ineq)
            if x0 is None:
                raise ValueError("내부점을 찾을 수 없습니다.")
        
        x = x0.copy()
        self.history = []
        
        print("로그 배리어 방법 시작")
        print("=" * 50)
        
        for i, mu in enumerate(self.mu_schedule):
            print(f"\\n배리어 매개변수: μ = {mu}")
            
            # 배리어 목적함수 정의
            def barrier_objective(x):
                if not self._is_interior_point(x, g_ineq):
                    return np.inf
                    
                obj = f(x)
                barrier = -mu * sum(np.log(-hi(x)) for hi in g_ineq)
                return obj + barrier
            
            # 배리어 목적함수 최적화
            try:
                result = minimize(barrier_objective, x, method='BFGS',
                                options={'gtol': self.tol * mu})
                
                if result.success:
                    x = result.x
                else:
                    print(f"최적화 실패: {result.message}")
                    break
                    
            except Exception as e:
                print(f"최적화 중 오류: {e}")
                break
            
            # 상태 출력
            print(f"현재 해: x = {x}")
            print(f"목적함수: f(x) = {f(x):.6f}")
            
            # 제약값들 출력
            constraint_values = [hi(x) for hi in g_ineq]
            print(f"제약값들: {[f'{val:.6f}' for val in constraint_values]}")
            
            # 기록 저장
            self.history.append({
                'iteration': i,
                'mu': mu,
                'x': x.copy(),
                'f_value': f(x),
                'barrier_value': barrier_objective(x),
                'constraint_values': constraint_values
            })
        
        return {
            'x': x,
            'f_value': f(x),
            'history': self.history,
            'success': True
        }
    
    def _is_interior_point(self, x, g_ineq, margin=1e-8):
        """점이 내부점인지 확인"""
        return all(hi(x) < -margin for hi in g_ineq)
    
    def _find_interior_point(self, g_ineq):
        """간단한 내부점 찾기 (휴리스틱)"""
        
        # 여러 랜덤 점에서 시도
        for _ in range(100):
            x_trial = np.random.randn(2)  # 2D 가정
            if self._is_interior_point(x_trial, g_ineq):
                return x_trial
                
        # 원점에서 시작해서 이동
        x = np.zeros(2)
        step_size = 0.1
        
        for _ in range(100):
            if self._is_interior_point(x, g_ineq):
                return x
            
            # 제약 위반을 줄이는 방향으로 이동
            gradient = np.zeros_like(x)
            for hi in g_ineq:
                if hi(x) > 0:  # 위반된 제약
                    grad_hi = self._numerical_gradient(hi, x)
                    gradient -= grad_hi
            
            if np.linalg.norm(gradient) > 0:
                x += step_size * gradient / np.linalg.norm(gradient)
        
        return None
    
    def _numerical_gradient(self, f, x, h=1e-8):
        """수치적 그래디언트"""
        grad = np.zeros_like(x)
        for i in range(len(x)):
            x_plus = x.copy()
            x_minus = x.copy()
            x_plus[i] += h
            x_minus[i] -= h
            grad[i] = (f(x_plus) - f(x_minus)) / (2 * h)
        return grad

class AugmentedLagrangianMethod:
    """증강 라그랑주 방법 구현"""
    
    def __init__(self, tol=1e-6, rho_init=1.0, rho_max=1e6):
        self.tol = tol
        self.rho_init = rho_init
        self.rho_max = rho_max
        self.history = []
        
    def solve(self, f, g_eq=None, g_ineq=None, x0=None, max_iter=20):
        """증강 라그랑주 방법의 메인 알고리즘"""
        
        if x0 is None:
            x0 = np.zeros(2)
            
        x = x0.copy()
        
        # 라그랑주 승수 초기화
        lambda_eq = np.zeros(len(g_eq)) if g_eq else np.array([])
        mu_ineq = np.ones(len(g_ineq)) if g_ineq else np.array([])
        
        rho = self.rho_init
        self.history = []
        
        print("증강 라그랑주 방법 시작")
        print("=" * 50)
        
        for k in range(max_iter):
            print(f"\\n반복 {k+1}: ρ = {rho}")
            
            # 증강 라그랑주 함수 정의
            def augmented_lagrangian(x):
                obj = f(x)
                
                # 등식 제약 항
                if g_eq is not None and len(g_eq) > 0:
                    g_vals = np.array([gi(x) for gi in g_eq])
                    obj += np.dot(lambda_eq, g_vals)
                    obj += (rho / 2) * np.sum(g_vals**2)
                
                # 부등식 제약 항 (max 형태)
                if g_ineq is not None and len(g_ineq) > 0:
                    for i, hi in enumerate(g_ineq):
                        h_val = hi(x)
                        term = mu_ineq[i] + rho * h_val
                        if term > 0:
                            obj += (term**2) / (2 * rho) - (mu_ineq[i]**2) / (2 * rho)
                
                return obj
            
            # 증강 라그랑주 함수 최적화
            result = minimize(augmented_lagrangian, x, method='BFGS',
                            options={'gtol': self.tol})
            
            if not result.success:
                print(f"내부 최적화 실패: {result.message}")
                break
                
            x = result.x
            
            # 제약값 계산
            eq_violations = []
            if g_eq:
                eq_violations = [gi(x) for gi in g_eq]
                
            ineq_violations = []
            if g_ineq:
                ineq_violations = [max(0, hi(x)) for hi in g_ineq]
            
            # 상태 출력
            print(f"현재 해: x = {x}")
            print(f"목적함수: f(x) = {f(x):.6f}")
            if eq_violations:
                print(f"등식 위반: {[f'{v:.6f}' for v in eq_violations]}")
            if ineq_violations:
                print(f"부등식 위반: {[f'{v:.6f}' for v in ineq_violations]}")
            
            # 기록 저장
            self.history.append({
                'iteration': k,
                'x': x.copy(),
                'f_value': f(x),
                'lambda_eq': lambda_eq.copy(),
                'mu_ineq': mu_ineq.copy(),
                'rho': rho,
                'eq_violations': eq_violations,
                'ineq_violations': ineq_violations
            })
            
            # 수렴 확인
            max_violation = 0
            if eq_violations:
                max_violation = max(max_violation, max(abs(v) for v in eq_violations))
            if ineq_violations:
                max_violation = max(max_violation, max(ineq_violations))
            
            if max_violation < self.tol:
                print(f"\\n수렴! 총 {k+1}회 반복")
                break
            
            # 라그랑주 승수 업데이트
            if g_eq:
                lambda_eq += rho * np.array(eq_violations)
                
            if g_ineq:
                for i, hi in enumerate(g_ineq):
                    mu_ineq[i] = max(0, mu_ineq[i] + rho * hi(x))
            
            # 페널티 매개변수 업데이트 (필요시)
            if max_violation > 0.1 * self.tol and rho < self.rho_max:
                rho = min(10 * rho, self.rho_max)
                print(f"페널티 매개변수 증가: ρ = {rho}")
        
        return {
            'x': x,
            'f_value': f(x),
            'lambda_eq': lambda_eq,
            'mu_ineq': mu_ineq,
            'constraint_violation': max_violation,
            'history': self.history,
            'success': max_violation < self.tol
        }

class SimpleSQP:
    """간단한 SQP (Sequential Quadratic Programming) 구현"""
    
    def __init__(self, tol=1e-6):
        self.tol = tol
        self.history = []
        
    def solve(self, f, g_eq=None, g_ineq=None, x0=None, max_iter=50):
        """SQP 메인 알고리즘 (단순화된 버전)"""
        
        if x0 is None:
            x0 = np.zeros(2)
            
        x = x0.copy()
        n = len(x)
        
        # 헤시안 근사 초기화 (단위행렬)
        B = np.eye(n)
        
        self.history = []
        
        print("단순 SQP 방법 시작")
        print("=" * 50)
        
        for k in range(max_iter):
            print(f"\\n반복 {k+1}")
            
            # 현재 점에서의 함수값과 그래디언트
            f_val = f(x)
            grad_f = self._numerical_gradient(f, x)
            
            # 제약값과 그래디언트
            g_vals = []
            grad_g = []
            if g_eq:
                g_vals = [gi(x) for gi in g_eq]
                grad_g = [self._numerical_gradient(gi, x) for gi in g_eq]
            
            h_vals = []
            grad_h = []
            if g_ineq:
                h_vals = [hi(x) for hi in g_ineq]
                grad_h = [self._numerical_gradient(hi, x) for hi in g_ineq]
            
            print(f"현재 점: x = {x}")
            print(f"목적함수: f(x) = {f_val:.6f}")
            
            # QP 부문제 해결 (단순화: scipy.optimize.minimize 사용)
            def qp_objective(d):
                return np.dot(grad_f, d) + 0.5 * np.dot(d, np.dot(B, d))
            
            # QP 제약조건 설정
            constraints = []
            if g_eq and grad_g:
                for i, (g_val, g_grad) in enumerate(zip(g_vals, grad_g)):
                    def eq_constraint(d, gval=g_val, ggrad=g_grad):
                        return gval + np.dot(ggrad, d)
                    constraints.append({'type': 'eq', 'fun': eq_constraint})
            
            if g_ineq and grad_h:
                for i, (h_val, h_grad) in enumerate(zip(h_vals, grad_h)):
                    def ineq_constraint(d, hval=h_val, hgrad=h_grad):
                        return -(hval + np.dot(hgrad, d))  # ≤ 0 형태로
                    constraints.append({'type': 'ineq', 'fun': ineq_constraint})
            
            # QP 해결
            qp_result = minimize(qp_objective, np.zeros(n), 
                               constraints=constraints, method='SLSQP')
            
            if not qp_result.success:
                print(f"QP 부문제 해결 실패: {qp_result.message}")
                break
            
            d = qp_result.x
            
            # 선형 탐색 (단순화: 고정 스텝)
            alpha = 1.0
            
            # Armijo 조건 확인 (매우 단순화)
            phi = lambda a: f(x + a * d)  # 메리트 함수 (단순화)
            
            for _ in range(10):  # 백트래킹
                if phi(alpha) <= phi(0) + 1e-4 * alpha * np.dot(grad_f, d):
                    break
                alpha *= 0.5
            
            # 업데이트
            x_new = x + alpha * d
            
            # BFGS 업데이트 (단순화)
            s = x_new - x
            grad_f_new = self._numerical_gradient(f, x_new)
            y = grad_f_new - grad_f
            
            if np.dot(s, y) > 1e-8:  # 곡률 조건
                rho = 1.0 / np.dot(y, s)
                I = np.eye(n)
                B = (I - rho * np.outer(s, y)) @ B @ (I - rho * np.outer(y, s)) + rho * np.outer(s, s)
            
            # 기록 저장
            constraint_violation = 0
            if g_vals:
                constraint_violation = max(constraint_violation, max(abs(v) for v in g_vals))
            if h_vals:
                constraint_violation = max(constraint_violation, max(max(0, v) for v in h_vals))
            
            self.history.append({
                'iteration': k,
                'x': x.copy(),
                'f_value': f_val,
                'constraint_violation': constraint_violation,
                'step_size': alpha,
                'qp_step_norm': np.linalg.norm(d)
            })
            
            x = x_new
            
            # 수렴 확인
            if np.linalg.norm(d) < self.tol and constraint_violation < self.tol:
                print(f"\\n수렴! 총 {k+1}회 반복")
                break
        
        return {
            'x': x,
            'f_value': f(x),
            'history': self.history,
            'success': np.linalg.norm(d) < self.tol
        }
    
    def _numerical_gradient(self, func, x, h=1e-8):
        """수치적 그래디언트"""
        grad = np.zeros_like(x)
        for i in range(len(x)):
            x_plus = x.copy()
            x_minus = x.copy()
            x_plus[i] += h
            x_minus[i] -= h
            grad[i] = (func(x_plus) - func(x_minus)) / (2 * h)
        return grad

class OptimizationComparison:
    """다양한 최적화 방법 비교"""
    
    def __init__(self):
        self.results = {}
        
    def compare_methods(self, f, g_eq=None, g_ineq=None, x0=None, 
                       methods=['penalty', 'barrier', 'auglag', 'sqp']):
        """여러 방법으로 같은 문제 해결하고 비교"""
        
        if x0 is None:
            x0 = np.zeros(2)
            
        self.results = {}
        
        print("\\n" + "=" * 80)
        print("제약 최적화 방법 비교")
        print("=" * 80)
        
        # 1. 페널티 방법
        if 'penalty' in methods:
            print("\\n🔸 페널티 방법")
            try:
                penalty_solver = PenaltyMethod()
                self.results['penalty'] = penalty_solver.exterior_penalty(
                    f, g_eq, g_ineq, x0)
            except Exception as e:
                print(f"페널티 방법 실패: {e}")
                self.results['penalty'] = {'success': False, 'error': str(e)}
        
        # 2. 배리어 방법 (부등식 제약만 있을 때)
        if 'barrier' in methods and g_ineq and not g_eq:
            print("\\n🔸 배리어 방법")
            try:
                barrier_solver = BarrierMethod()
                self.results['barrier'] = barrier_solver.log_barrier(f, g_ineq, x0)
            except Exception as e:
                print(f"배리어 방법 실패: {e}")
                self.results['barrier'] = {'success': False, 'error': str(e)}
        
        # 3. 증강 라그랑주 방법
        if 'auglag' in methods:
            print("\\n🔸 증강 라그랑주 방법")
            try:
                auglag_solver = AugmentedLagrangianMethod()
                self.results['auglag'] = auglag_solver.solve(f, g_eq, g_ineq, x0)
            except Exception as e:
                print(f"증강 라그랑주 방법 실패: {e}")
                self.results['auglag'] = {'success': False, 'error': str(e)}
        
        # 4. SQP 방법
        if 'sqp' in methods:
            print("\\n🔸 SQP 방법")
            try:
                sqp_solver = SimpleSQP()
                self.results['sqp'] = sqp_solver.solve(f, g_eq, g_ineq, x0)
            except Exception as e:
                print(f"SQP 방법 실패: {e}")
                self.results['sqp'] = {'success': False, 'error': str(e)}
        
        # 5. SciPy 기준 (SLSQP)
        if 'scipy' in methods:
            print("\\n🔸 SciPy SLSQP (기준)")
            try:
                constraints = []
                if g_eq:
                    for gi in g_eq:
                        constraints.append({'type': 'eq', 'fun': gi})
                if g_ineq:
                    for hi in g_ineq:
                        constraints.append({'type': 'ineq', 'fun': lambda x, h=hi: -h(x)})
                
                scipy_result = minimize(f, x0, method='SLSQP', constraints=constraints)
                self.results['scipy'] = {
                    'x': scipy_result.x,
                    'f_value': scipy_result.fun,
                    'success': scipy_result.success,
                    'message': scipy_result.message
                }
            except Exception as e:
                print(f"SciPy 방법 실패: {e}")
                self.results['scipy'] = {'success': False, 'error': str(e)}
        
        return self.results
    
    def print_comparison_summary(self):
        """비교 결과 요약 출력"""
        
        if not self.results:
            print("비교 결과가 없습니다.")
            return
        
        print("\\n" + "=" * 80)
        print("결과 요약")
        print("=" * 80)
        
        print(f"{'방법':<15} {'성공':<8} {'최적값':<12} {'해 (x1, x2)':<20} {'비고'}")
        print("-" * 80)
        
        for method_name, result in self.results.items():
            if result.get('success', False):
                x_str = f"({result['x'][0]:.4f}, {result['x'][1]:.4f})"
                f_val = f"{result['f_value']:.6f}"
                constraint_viol = result.get('constraint_violation', 0)
                note = f"위반: {constraint_viol:.2e}" if constraint_viol > 1e-6 else "OK"
            else:
                x_str = "실패"
                f_val = "N/A"
                note = result.get('error', '')[:20]
            
            success_str = "✓" if result.get('success', False) else "✗"
            print(f"{method_name:<15} {success_str:<8} {f_val:<12} {x_str:<20} {note}")
    
    def plot_convergence_comparison(self):
        """수렴 과정 비교 시각화"""
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 목적함수 값 수렴
        for method_name, result in self.results.items():
            if result.get('success') and 'history' in result:
                history = result['history']
                if history:
                    iterations = [h.get('iteration', i) for i, h in enumerate(history)]
                    f_values = [h['f_value'] for h in history if 'f_value' in h]
                    if f_values:
                        ax1.plot(iterations[:len(f_values)], f_values, 'o-', 
                                label=method_name, linewidth=2, markersize=4)
        
        ax1.set_xlabel('Iteration')
        ax1.set_ylabel('Objective Function Value')
        ax1.set_title('Objective Function Convergence')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. 제약 위반 감소
        for method_name, result in self.results.items():
            if result.get('success') and 'history' in result:
                history = result['history']
                if history:
                    iterations = [h.get('iteration', i) for i, h in enumerate(history)]
                    violations = [h.get('constraint_violation', 0) for h in history]
                    if violations and max(violations) > 0:
                        ax2.semilogy(iterations[:len(violations)], 
                                   [max(v, 1e-12) for v in violations], 
                                   'o-', label=method_name, linewidth=2, markersize=4)
        
        ax2.set_xlabel('Iteration')
        ax2.set_ylabel('Constraint Violation (log scale)')
        ax2.set_title('Constraint Violation Reduction')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 해의 궤적 (2D인 경우)
        for method_name, result in self.results.items():
            if result.get('success') and 'history' in result:
                history = result['history']
                if history and len(history[0].get('x', [])) == 2:
                    x_path = [h['x'] for h in history if 'x' in h]
                    if x_path:
                        x_coords = [x[0] for x in x_path]
                        y_coords = [x[1] for x in x_path]
                        ax3.plot(x_coords, y_coords, 'o-', label=method_name, 
                                linewidth=2, markersize=4, alpha=0.8)
                        ax3.plot(x_coords[0], y_coords[0], 's', markersize=8, 
                                label=f'{method_name} start')
                        ax3.plot(x_coords[-1], y_coords[-1], '*', markersize=10,
                                label=f'{method_name} end')
        
        ax3.set_xlabel('x₁')
        ax3.set_ylabel('x₂')
        ax3.set_title('Solution Path in Variable Space')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. 성능 지표 (반복 횟수 등)
        methods = []
        iterations = []
        f_values = []
        
        for method_name, result in self.results.items():
            if result.get('success'):
                methods.append(method_name)
                # 반복 횟수 계산
                if 'history' in result and result['history']:
                    iterations.append(len(result['history']))
                else:
                    iterations.append(1)  # 기본값
                f_values.append(result.get('f_value', 0))
        
        if methods:
            x_pos = np.arange(len(methods))
            bars = ax4.bar(x_pos, iterations, alpha=0.7)
            ax4.set_xlabel('Method')
            ax4.set_ylabel('Number of Iterations')
            ax4.set_title('Computational Efficiency')
            ax4.set_xticks(x_pos)
            ax4.set_xticklabels(methods, rotation=45)
            
            # 막대 위에 최적값 표시
            for i, (bar, f_val) in enumerate(zip(bars, f_values)):
                ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                        f'f*={f_val:.3f}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        return fig

def example_1_simple_quadratic():
    """예제 1: 간단한 이차함수 제약 최적화"""
    print("\\n" + "=" * 80)
    print("예제 1: 간단한 이차함수 제약 최적화")
    print("min f(x,y) = (x-2)² + (y-1)²")
    print("s.t. g(x,y) = x + 2y - 3 ≤ 0")
    print("     h(x,y) = -x ≤ 0  (x ≥ 0)")
    print("=" * 80)
    
    # 문제 정의
    def f(x):
        return (x[0] - 2)**2 + (x[1] - 1)**2
    
    def g1(x):  # x + 2y - 3 ≤ 0
        return x[0] + 2*x[1] - 3
    
    def g2(x):  # -x ≤ 0  (x ≥ 0)
        return -x[0]
    
    g_ineq = [g1, g2]
    x0 = np.array([1.0, 0.5])
    
    # 분석적 해
    print("\\n분석적 해:")
    print("제약 조건을 고려하면 x* = (1, 1), f* = 1")
    
    # 방법 비교
    comparator = OptimizationComparison()
    results = comparator.compare_methods(f, g_ineq=g_ineq, x0=x0, 
                                       methods=['penalty', 'barrier', 'auglag', 'scipy'])
    
    comparator.print_comparison_summary()
    
    # 시각화
    fig = comparator.plot_convergence_comparison()
    plt.show()
    
    return results

def example_2_portfolio_optimization():
    """예제 2: 포트폴리오 최적화"""
    print("\\n" + "=" * 80)
    print("예제 2: 포트폴리오 최적화")
    print("min ½wᵀΣw")
    print("s.t. wᵀμ = r₀")
    print("     wᵀ1 = 1")
    print("     w ≥ 0")
    print("=" * 80)
    
    # 데이터 설정
    np.random.seed(42)
    n_assets = 3
    mu = np.array([0.08, 0.12, 0.15])  # 기대수익률
    
    # 공분산 행렬
    A = np.random.randn(n_assets, n_assets)
    Sigma = A @ A.T * 0.01
    
    target_return = 0.11
    
    # 함수 정의
    def f(w):
        return 0.5 * w @ Sigma @ w
    
    def g_return(w):  # wᵀμ - r₀ = 0
        return w @ mu - target_return
    
    def g_budget(w):  # wᵀ1 - 1 = 0
        return np.sum(w) - 1
    
    def g_long_only(w, i):  # -wᵢ ≤ 0 (wᵢ ≥ 0)
        return -w[i]
    
    g_eq = [g_return, g_budget]
    g_ineq = [lambda w, i=i: g_long_only(w, i) for i in range(n_assets)]
    
    x0 = np.ones(n_assets) / n_assets  # 균등 투자
    
    print(f"\\n자산 수: {n_assets}")
    print(f"기대수익률: {mu}")
    print(f"목표수익률: {target_return}")
    
    # 방법 비교
    comparator = OptimizationComparison()
    results = comparator.compare_methods(f, g_eq=g_eq, g_ineq=g_ineq, x0=x0,
                                       methods=['penalty', 'auglag', 'scipy'])
    
    comparator.print_comparison_summary()
    
    # 최적 포트폴리오 분석
    if 'scipy' in results and results['scipy'].get('success'):
        w_opt = results['scipy']['x']
        print(f"\\n최적 포트폴리오:")
        for i, weight in enumerate(w_opt):
            print(f"자산 {i+1}: {weight:.4f} ({weight*100:.2f}%)")
        print(f"실제 수익률: {w_opt @ mu:.4f}")
        print(f"리스크(표준편차): {np.sqrt(2 * results['scipy']['f_value']):.4f}")
    
    return results

def example_3_nonlinear_constraints():
    """예제 3: 비선형 제약 최적화"""
    print("\\n" + "=" * 80)
    print("예제 3: 비선형 제약 최적화")
    print("min f(x,y) = x² + y²")
    print("s.t. g(x,y) = x² + y² - 1 ≤ 0  (원 내부)")
    print("     h(x,y) = x + y - 1 = 0")
    print("=" * 80)
    
    def f(x):
        return x[0]**2 + x[1]**2
    
    def g1(x):  # x² + y² - 1 ≤ 0
        return x[0]**2 + x[1]**2 - 1
    
    def h1(x):  # x + y - 1 = 0
        return x[0] + x[1] - 1
    
    g_ineq = [g1]
    g_eq = [h1]
    x0 = np.array([0.6, 0.4])  # 실행 가능한 초기점
    
    print("\\n분석적 해:")
    print("라그랑주 승수법으로 x* = (0.5, 0.5), f* = 0.5")
    
    # 방법 비교
    comparator = OptimizationComparison()
    results = comparator.compare_methods(f, g_eq=g_eq, g_ineq=g_ineq, x0=x0,
                                       methods=['penalty', 'auglag', 'sqp', 'scipy'])
    
    comparator.print_comparison_summary()
    
    # 기하학적 시각화
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    # 등고선
    x = np.linspace(-2, 2, 100)
    y = np.linspace(-2, 2, 100)
    X, Y = np.meshgrid(x, y)
    Z = X**2 + Y**2
    
    contour = ax.contour(X, Y, Z, levels=20, alpha=0.6)
    ax.clabel(contour, inline=True, fontsize=8)
    
    # 제약 조건
    # 원: x² + y² = 1
    circle = plt.Circle((0, 0), 1, fill=False, color='red', linewidth=2, label='x²+y²≤1')
    ax.add_patch(circle)
    
    # 직선: x + y = 1
    x_line = np.linspace(-2, 2, 100)
    y_line = 1 - x_line
    ax.plot(x_line, y_line, 'b-', linewidth=2, label='x+y=1')
    
    # 해들 표시
    colors = ['green', 'orange', 'purple', 'brown']
    for i, (method_name, result) in enumerate(results.items()):
        if result.get('success') and 'x' in result:
            x_opt = result['x']
            ax.plot(x_opt[0], x_opt[1], 'o', color=colors[i % len(colors)], 
                   markersize=8, label=f'{method_name}: ({x_opt[0]:.3f}, {x_opt[1]:.3f})')
    
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_xlabel('x₁')
    ax.set_ylabel('x₂')
    ax.set_title('Nonlinear Constrained Optimization')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    plt.show()
    
    return results

def algorithm_comparison_analysis():
    """알고리즘 특성 비교 분석"""
    print("\\n" + "=" * 80)
    print("제약 최적화 알고리즘 특성 비교")
    print("=" * 80)
    
    comparison_data = {
        '방법': ['페널티', '배리어', '증강 라그랑주', 'SQP', '내부점'],
        '수렴속도': ['선형', '선형', '초선형', '이차', '다항시간'],
        '전역수렴': ['보장', '조건부', '보장', '조건부', '보장'],
        '메모리': ['O(n)', 'O(n)', 'O(n)', 'O(n²)', 'O(n²)'],
        '구현난이도': ['낮음', '보통', '보통', '높음', '높음'],
        '제약유형': ['모든 유형', '부등식만', '모든 유형', '모든 유형', '부등식만'],
        '수치안정성': ['낮음', '보통', '높음', '보통', '높음']
    }
    
    # 표 형태로 출력
    print(f"{'항목':<12}", end='')
    for method in comparison_data['방법']:
        print(f"{method:<12}", end='')
    print()
    print("-" * (12 + 12 * len(comparison_data['방법'])))
    
    for key, values in comparison_data.items():
        if key != '방법':
            print(f"{key:<12}", end='')
            for value in values:
                print(f"{value:<12}", end='')
            print()
    
    print("\\n권장 사용 상황:")
    print("- 페널티: 간단한 문제, 프로토타이핑")
    print("- 배리어: 볼록 부등식 제약, 내부점 접근")  
    print("- 증강 라그랑주: 일반적 비선형 제약, 대규모")
    print("- SQP: 고정밀 해 필요, 중소규모")
    print("- 내부점: 볼록 문제, 이론적 보장 필요")

def main():
    """메인 실행 함수"""
    print("Day 24: 제약 최적화 해결 방법")
    print("페널티, 배리어, 증강 라그랑주, SQP 등 다양한 방법의 구현과 비교")
    
    # 예제들 실행
    example_1_simple_quadratic()
    example_2_portfolio_optimization() 
    example_3_nonlinear_constraints()
    algorithm_comparison_analysis()
    
    print("\\n" + "=" * 60)
    print("Day 24 완료!")
    print("다양한 제약 최적화 해결 방법을 완전히 마스터했습니다.")
    print("다음: Day 25 - SVM의 수학적 배경")
    print("=" * 60)

if __name__ == "__main__":
    main()