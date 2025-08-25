"""
Day 23: KKT 조건 (Karush-Kuhn-Tucker Conditions) 구현

부등식 제약이 있는 일반적인 최적화 문제를 위한 KKT 조건의 이론과 실제 구현입니다.
활성 집합 방법, 상보성 조건, 다양한 응용 사례를 다룹니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from scipy.optimize import minimize, LinearConstraint, NonlinearConstraint
from scipy.optimize import differential_evolution
import warnings
warnings.filterwarnings('ignore')

class KKTSolver:
    """KKT 조건을 이용한 제약 최적화 해결기"""
    
    def __init__(self, tol=1e-6):
        self.tol = tol
        self.history = []
        
    def numerical_gradient(self, f, x, h=1e-8):
        """수치적 그래디언트 계산"""
        grad = np.zeros_like(x)
        for i in range(len(x)):
            x_plus = x.copy()
            x_minus = x.copy()
            x_plus[i] += h
            x_minus[i] -= h
            grad[i] = (f(x_plus) - f(x_minus)) / (2 * h)
        return grad
    
    def check_kkt_conditions(self, f, g_eq, g_ineq, x, lam, mu):
        """KKT 조건들을 수치적으로 확인"""
        
        # 그래디언트 계산
        grad_f = self.numerical_gradient(f, x)
        
        grad_g_eq = []
        if g_eq:
            for gi in g_eq:
                grad_g_eq.append(self.numerical_gradient(gi, x))
        
        grad_g_ineq = []
        if g_ineq:
            for hi in g_ineq:
                grad_g_ineq.append(self.numerical_gradient(hi, x))
        
        # 1. 정상성 조건 (Stationarity)
        stationarity = grad_f.copy()
        if grad_g_eq and len(lam) > 0:
            stationarity += sum(lam[i] * grad_g_eq[i] for i in range(len(grad_g_eq)))
        if grad_g_ineq and len(mu) > 0:
            stationarity += sum(mu[i] * grad_g_ineq[i] for i in range(len(grad_g_ineq)))
        
        # 2. 원시 허용성 (Primal Feasibility)
        eq_feasible = True
        eq_violations = []
        if g_eq:
            for gi in g_eq:
                violation = abs(gi(x))
                eq_violations.append(violation)
                if violation > self.tol:
                    eq_feasible = False
        
        ineq_feasible = True
        ineq_violations = []
        if g_ineq:
            for hi in g_ineq:
                violation = max(0, hi(x))
                ineq_violations.append(violation)
                if violation > self.tol:
                    ineq_feasible = False
        
        # 3. 대우 허용성 (Dual Feasibility)
        dual_feasible = all(mu_i >= -self.tol for mu_i in mu) if mu else True
        
        # 4. 상보성 (Complementary Slackness)
        complementarity = True
        comp_violations = []
        if g_ineq and mu:
            for i, hi in enumerate(g_ineq):
                comp_viol = abs(mu[i] * hi(x))
                comp_violations.append(comp_viol)
                if comp_viol > self.tol:
                    complementarity = False
        
        return {
            'stationarity_norm': np.linalg.norm(stationarity),
            'stationarity_satisfied': np.linalg.norm(stationarity) < self.tol,
            'eq_feasible': eq_feasible,
            'eq_violations': eq_violations,
            'ineq_feasible': ineq_feasible,
            'ineq_violations': ineq_violations,
            'dual_feasible': dual_feasible,
            'complementarity': complementarity,
            'comp_violations': comp_violations,
            'all_satisfied': (np.linalg.norm(stationarity) < self.tol and 
                            eq_feasible and ineq_feasible and 
                            dual_feasible and complementarity)
        }
    
    def find_active_set(self, g_ineq, x):
        """점 x에서의 활성 집합 찾기"""
        active_set = []
        if g_ineq:
            for i, hi in enumerate(g_ineq):
                if abs(hi(x)) < self.tol:
                    active_set.append(i)
        return active_set
    
    def solve_with_scipy(self, f, g_eq=None, g_ineq=None, x0=None, bounds=None):
        """SciPy를 이용한 KKT 문제 해결"""
        
        if x0 is None:
            x0 = np.zeros(2)  # 기본값
            
        constraints = []
        
        # 등식 제약
        if g_eq:
            for gi in g_eq:
                constraints.append({'type': 'eq', 'fun': gi})
        
        # 부등식 제약
        if g_ineq:
            for hi in g_ineq:
                constraints.append({'type': 'ineq', 'fun': lambda x, h=hi: -h(x)})
        
        # 최적화 실행
        result = minimize(f, x0, method='SLSQP', constraints=constraints, 
                         bounds=bounds, options={'ftol': self.tol})
        
        return result

class ActiveSetSolver:
    """활성 집합 방법을 이용한 제약 최적화 해결기"""
    
    def __init__(self, tol=1e-6, max_iter=100):
        self.tol = tol
        self.max_iter = max_iter
        self.history = []
        
    def solve_equality_constrained(self, f, grad_f, hess_f, g_active, grad_g_active, x):
        """활성 제약들만 고려한 등식 제약 문제 해결 (뉴턴 단계)"""
        
        # KKT 시스템 구성: [H  G^T] [p]   = [-∇f]
        #                   [G   0 ] [λ]     [-g ]
        
        n = len(x)
        H = hess_f(x)
        grad_f_val = grad_f(x)
        
        if not g_active:
            # 제약이 없으면 무제약 뉴턴 방법
            p = -np.linalg.solve(H, grad_f_val)
            return p, np.array([])
        
        m = len(g_active)
        G = np.array([grad_gi(x) for grad_gi in grad_g_active])
        g_vals = np.array([gi(x) for gi in g_active])
        
        # KKT 행렬 구성
        kkt_matrix = np.block([[H, G.T], [G, np.zeros((m, m))]])
        kkt_rhs = np.concatenate([-grad_f_val, -g_vals])
        
        try:
            solution = np.linalg.solve(kkt_matrix, kkt_rhs)
            p = solution[:n]  # 스텝
            lam = solution[n:]  # 라그랑주 승수
            return p, lam
        except np.linalg.LinAlgError:
            # 특이 행렬인 경우 최소자승해
            solution = np.linalg.lstsq(kkt_matrix, kkt_rhs, rcond=None)[0]
            p = solution[:n]
            lam = solution[n:]
            return p, lam
    
    def solve_active_set(self, f, grad_f, hess_f, g_ineq, grad_g_ineq, x0):
        """활성 집합 방법으로 부등식 제약 최적화 해결"""
        
        x = x0.copy()
        n = len(x)
        m = len(g_ineq) if g_ineq else 0
        
        # 초기 활성 집합 결정
        active_set = []
        for i in range(m):
            if abs(g_ineq[i](x)) < self.tol:
                active_set.append(i)
        
        self.history = [{'x': x.copy(), 'active_set': active_set.copy(), 
                        'f_value': f(x)}]
        
        for iteration in range(self.max_iter):
            # 활성 제약들로 등식 제약 문제 구성
            g_active = [g_ineq[i] for i in active_set] if active_set else []
            grad_g_active = [grad_g_ineq[i] for i in active_set] if active_set else []
            
            # 등식 제약 문제 해결
            p, lam = self.solve_equality_constrained(
                f, grad_f, hess_f, g_active, grad_g_active, x)
            
            # 스텝이 충분히 작으면 종료
            if np.linalg.norm(p) < self.tol:
                # 라그랑주 승수 확인
                if not active_set or all(lam[i] >= -self.tol for i in range(len(lam))):
                    print(f"Active Set Method converged in {iteration + 1} iterations")
                    break
                else:
                    # 음수 승수를 가진 제약 제거
                    remove_idx = np.argmin(lam)
                    constraint_to_remove = active_set[remove_idx]
                    active_set.remove(constraint_to_remove)
                    print(f"Iteration {iteration + 1}: Removed constraint {constraint_to_remove}")
                    continue
            
            # 선형 탐색
            alpha = 1.0
            
            # 새로운 제약 위반 확인
            for i in range(m):
                if i not in active_set:
                    # α를 조정하여 제약 위반 방지
                    g_val = g_ineq[i](x)
                    grad_g_val = grad_g_ineq[i](x)
                    denominator = np.dot(grad_g_val, p)
                    
                    if denominator > self.tol:  # 제약을 향해 이동
                        alpha_max = max(0, -g_val / denominator)
                        if alpha_max < alpha:
                            alpha = alpha_max
                            new_constraint = i
            
            # 스텝 수행
            x_new = x + alpha * p
            
            # 새로운 제약이 활성화되는지 확인
            if alpha < 1.0:
                active_set.append(new_constraint)
                active_set.sort()
                print(f"Iteration {iteration + 1}: Added constraint {new_constraint}")
            
            x = x_new
            self.history.append({'x': x.copy(), 'active_set': active_set.copy(), 
                               'f_value': f(x)})
            
            print(f"Iteration {iteration + 1}: x = {x}, f = {f(x):.6f}, active = {active_set}")
            
        return {
            'x': x,
            'f_value': f(x),
            'active_set': active_set,
            'iterations': iteration + 1,
            'history': self.history
        }

class KKTVisualizer:
    """KKT 조건과 제약 최적화 시각화"""
    
    def __init__(self):
        self.fig = None
        self.ax = None
    
    def plot_2d_constraints(self, f, g_eq=None, g_ineq=None, 
                           x_range=(-3, 3), y_range=(-3, 3), solution=None):
        """2D 제약 최적화 문제 시각화"""
        
        fig, ax = plt.subplots(1, 1, figsize=(12, 10))
        
        # 격자 생성
        x = np.linspace(x_range[0], x_range[1], 200)
        y = np.linspace(y_range[0], y_range[1], 200)
        X, Y = np.meshgrid(x, y)
        
        # 목적함수 등고선
        Z = np.array([[f([X[i,j], Y[i,j]]) for j in range(X.shape[1])] 
                     for i in range(X.shape[0])])
        
        contour = ax.contour(X, Y, Z, levels=20, alpha=0.6, colors='blue')
        ax.clabel(contour, inline=True, fontsize=8)
        
        # 등식 제약
        if g_eq:
            for i, gi in enumerate(g_eq):
                G = np.array([[gi([X[i,j], Y[i,j]]) for j in range(X.shape[1])] 
                             for i in range(X.shape[0])])
                ax.contour(X, Y, G, levels=[0], colors='red', linewidths=2,
                          linestyles='-', label=f'Equality {i+1}')
        
        # 부등식 제약
        if g_ineq:
            for i, hi in enumerate(g_ineq):
                H = np.array([[hi([X[i,j], Y[i,j]]) for j in range(X.shape[1])] 
                             for i in range(X.shape[0])])
                ax.contour(X, Y, H, levels=[0], colors='orange', linewidths=2,
                          linestyles='--', label=f'Inequality {i+1}')
                # 허용 영역 표시
                ax.contourf(X, Y, H, levels=[-1000, 0], colors=['lightgreen'], alpha=0.3)
        
        # 해가 있으면 표시
        if solution is not None:
            ax.plot(solution['x'][0], solution['x'][1], 
                   'ro', markersize=12, label=f"Optimal\nf* = {solution.get('f_value', f(solution['x'])):.3f}")
        
        ax.set_xlabel('x₁', fontsize=12)
        ax.set_ylabel('x₂', fontsize=12)
        ax.set_title('KKT Constrained Optimization Problem', fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        return fig, ax
    
    def plot_active_set_evolution(self, history, g_ineq):
        """활성 집합 방법의 진화 과정 시각화"""
        
        if not history:
            return
            
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 목적함수 값 변화
        iterations = range(len(history))
        f_values = [entry['f_value'] for entry in history]
        
        ax1.plot(iterations, f_values, 'bo-', linewidth=2, markersize=6)
        ax1.set_xlabel('Iteration')
        ax1.set_ylabel('Objective Function Value')
        ax1.set_title('Convergence of Objective Function')
        ax1.grid(True, alpha=0.3)
        
        # 활성 집합 변화
        n_constraints = len(g_ineq) if g_ineq else 0
        active_matrix = np.zeros((len(history), n_constraints))
        
        for i, entry in enumerate(history):
            for j in entry['active_set']:
                active_matrix[i, j] = 1
        
        im = ax2.imshow(active_matrix.T, aspect='auto', cmap='RdYlBu', 
                       interpolation='nearest')
        ax2.set_xlabel('Iteration')
        ax2.set_ylabel('Constraint Index')
        ax2.set_title('Active Set Evolution')
        ax2.set_yticks(range(n_constraints))
        
        # 컬러바
        cbar = plt.colorbar(im, ax=ax2)
        cbar.set_label('Active (1) / Inactive (0)')
        
        plt.tight_layout()
        return fig, (ax1, ax2)
    
    def plot_kkt_geometry_2d(self, f, g_ineq, x_opt, mu_opt):
        """2D에서 KKT 조건의 기하학적 의미 시각화"""
        
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        
        # 목적함수와 제약 조건 시각화
        self.plot_2d_constraints(f, g_ineq=g_ineq, 
                                solution={'x': x_opt}, x_range=(-2, 3), y_range=(-2, 3))
        
        # 그래디언트 벡터들 계산 및 표시
        def numerical_gradient(func, x, h=1e-6):
            grad = np.zeros(len(x))
            for i in range(len(x)):
                x_plus = x.copy()
                x_minus = x.copy()
                x_plus[i] += h
                x_minus[i] -= h
                grad[i] = (func(x_plus) - func(x_minus)) / (2 * h)
            return grad
        
        # 목적함수 그래디언트
        grad_f = numerical_gradient(f, x_opt)
        
        # 활성 제약들의 그래디언트
        active_constraints = []
        active_gradients = []
        
        for i, hi in enumerate(g_ineq):
            if abs(hi(x_opt)) < 1e-6 and mu_opt[i] > 1e-6:
                active_constraints.append(i)
                grad_hi = numerical_gradient(hi, x_opt)
                active_gradients.append(grad_hi)
        
        # 그래디언트 벡터들 그리기
        scale = 0.3
        
        # 목적함수 그래디언트 (파란색)
        ax.arrow(x_opt[0], x_opt[1], scale * grad_f[0], scale * grad_f[1],
                head_width=0.1, head_length=0.1, fc='blue', ec='blue',
                linewidth=2, label='∇f')
        
        # 활성 제약들의 그래디언트 (빨간색)
        for i, (idx, grad_hi) in enumerate(zip(active_constraints, active_gradients)):
            ax.arrow(x_opt[0], x_opt[1], scale * grad_hi[0], scale * grad_hi[1],
                    head_width=0.1, head_length=0.1, fc='red', ec='red',
                    linewidth=2, alpha=0.7, label=f'∇g_{idx+1}' if i == 0 else "")
        
        # KKT 조합 (초록색)
        kkt_combination = sum(mu_opt[idx] * grad for idx, grad in zip(active_constraints, active_gradients))
        ax.arrow(x_opt[0], x_opt[1], -scale * kkt_combination[0], -scale * kkt_combination[1],
                head_width=0.1, head_length=0.1, fc='green', ec='green',
                linewidth=2, label='-∑μᵢ∇gᵢ')
        
        ax.legend()
        ax.set_title('KKT Conditions: ∇f + ∑μᵢ∇gᵢ = 0')
        
        return fig, ax

def example_1_simple_inequality():
    """예제 1: 간단한 부등식 제약"""
    print("=" * 60)
    print("예제 1: 간단한 부등식 제약 최적화")
    print("min f(x,y) = (x-1)² + (y-1)²")
    print("s.t. g(x,y) = x + y - 1 ≤ 0")
    print("=" * 60)
    
    # 함수 정의
    def f(x):
        return (x[0] - 1)**2 + (x[1] - 1)**2
    
    def g1(x):
        return x[0] + x[1] - 1
    
    g_ineq = [g1]
    
    # 분석적 해
    print("분석적 해:")
    print("제약이 없다면: x* = (1, 1), f* = 0")
    print("제약 g(1,1) = 1 > 0 이므로 제약 위반")
    print("실제 해: x* = (0.5, 0.5), f* = 0.5")
    
    # KKT 솔버로 해결
    solver = KKTSolver()
    result = solver.solve_with_scipy(f, g_ineq=g_ineq, x0=np.array([1.0, 1.0]))
    
    print(f"\\n수치적 해:")
    print(f"x* = ({result.x[0]:.6f}, {result.x[1]:.6f})")
    print(f"f* = {result.fun:.6f}")
    print(f"성공: {result.success}")
    
    # KKT 조건 확인
    x_opt = result.x
    # KKT 승수 근사 (제약의 그래디언트와 목적함수 그래디언트로부터)
    grad_f = np.array([2*(x_opt[0]-1), 2*(x_opt[1]-1)])
    grad_g1 = np.array([1, 1])
    
    # 상보성에서 mu 계산
    if abs(g1(x_opt)) < 1e-6:  # 활성 제약
        mu1 = -np.dot(grad_f, grad_g1) / np.dot(grad_g1, grad_g1)
    else:
        mu1 = 0
    
    mu = [mu1]
    
    print(f"\\nKKT 승수: μ = [{mu[0]:.6f}]")
    
    # KKT 조건 검증
    kkt_check = solver.check_kkt_conditions(f, [], g_ineq, x_opt, [], mu)
    print(f"\\nKKT 조건 확인:")
    print(f"정상성: {kkt_check['stationarity_satisfied']}")
    print(f"부등식 허용성: {kkt_check['ineq_feasible']}")
    print(f"대우 허용성: {kkt_check['dual_feasible']}")
    print(f"상보성: {kkt_check['complementarity']}")
    
    # 시각화
    visualizer = KKTVisualizer()
    fig, ax = visualizer.plot_2d_constraints(f, g_ineq=g_ineq, 
                                           solution=result, 
                                           x_range=(-0.5, 2), y_range=(-0.5, 2))
    plt.show()
    
    return result, mu

def example_2_multiple_inequalities():
    """예제 2: 다중 부등식 제약"""
    print("\\n" + "=" * 60)
    print("예제 2: 다중 부등식 제약 최적화")
    print("min f(x,y) = x² + y²")
    print("s.t. g₁(x,y) = x + y - 1 ≤ 0")
    print("     g₂(x,y) = -x ≤ 0  (x ≥ 0)")
    print("     g₃(x,y) = -y ≤ 0  (y ≥ 0)")
    print("=" * 60)
    
    # 함수 정의
    def f(x):
        return x[0]**2 + x[1]**2
    
    def g1(x):  # x + y - 1 ≤ 0
        return x[0] + x[1] - 1
    
    def g2(x):  # -x ≤ 0 (x ≥ 0)
        return -x[0]
    
    def g3(x):  # -y ≤ 0 (y ≥ 0)
        return -x[1]
    
    g_ineq = [g1, g2, g3]
    
    # 해석적 분석
    print("해석적 분석:")
    print("케이스 1: 내부점 - 모든 제약이 비활성 → x* = (0, 0)")
    print("하지만 g₁(0,0) = -1 < 0, g₂(0,0) = 0, g₃(0,0) = 0")
    print("실제로는 g₁만 활성 → x* = (0.5, 0.5)")
    
    # 수치해
    solver = KKTSolver()
    result = solver.solve_with_scipy(f, g_ineq=g_ineq, x0=np.array([0.1, 0.1]))
    
    print(f"\\n수치적 해:")
    print(f"x* = ({result.x[0]:.6f}, {result.x[1]:.6f})")
    print(f"f* = {result.fun:.6f}")
    
    # 활성 집합 확인
    x_opt = result.x
    active_set = solver.find_active_set(g_ineq, x_opt)
    print(f"활성 집합: {active_set}")
    
    # 제약값들 출력
    print(f"\\n제약값들:")
    for i, gi in enumerate(g_ineq):
        print(f"g{i+1}(x*) = {gi(x_opt):.6f}")
    
    # 시각화
    visualizer = KKTVisualizer()
    fig, ax = visualizer.plot_2d_constraints(f, g_ineq=g_ineq, 
                                           solution=result,
                                           x_range=(-0.5, 2), y_range=(-0.5, 2))
    plt.show()
    
    return result

def example_3_active_set_method():
    """예제 3: 활성 집합 방법 시연"""
    print("\\n" + "=" * 60)
    print("예제 3: 활성 집합 방법")
    print("min f(x,y) = (x-2)² + (y-2)²")
    print("s.t. g₁: x + 2y - 3 ≤ 0")
    print("     g₂: 2x + y - 3 ≤ 0")
    print("     g₃: -x ≤ 0")
    print("     g₄: -y ≤ 0")
    print("=" * 60)
    
    # 함수들 정의
    def f(x):
        return (x[0] - 2)**2 + (x[1] - 2)**2
    
    def grad_f(x):
        return np.array([2*(x[0] - 2), 2*(x[1] - 2)])
    
    def hess_f(x):
        return 2 * np.eye(2)
    
    # 제약 함수들
    def g1(x): return x[0] + 2*x[1] - 3
    def g2(x): return 2*x[0] + x[1] - 3
    def g3(x): return -x[0]
    def g4(x): return -x[1]
    
    g_ineq = [g1, g2, g3, g4]
    
    # 제약 그래디언트들
    def grad_g1(x): return np.array([1, 2])
    def grad_g2(x): return np.array([2, 1])
    def grad_g3(x): return np.array([-1, 0])
    def grad_g4(x): return np.array([0, -1])
    
    grad_g_ineq = [grad_g1, grad_g2, grad_g3, grad_g4]
    
    # 활성 집합 방법으로 해결
    active_solver = ActiveSetSolver()
    x0 = np.array([0.5, 0.5])  # 허용 가능한 초기점
    
    print(f"초기점: x₀ = {x0}")
    print(f"초기 목적함수값: f(x₀) = {f(x0):.6f}")
    
    result = active_solver.solve_active_set(
        f, grad_f, hess_f, g_ineq, grad_g_ineq, x0)
    
    print(f"\\n활성 집합 방법 결과:")
    print(f"최적점: x* = ({result['x'][0]:.6f}, {result['x'][1]:.6f})")
    print(f"최적값: f* = {result['f_value']:.6f}")
    print(f"최종 활성 집합: {result['active_set']}")
    print(f"반복 횟수: {result['iterations']}")
    
    # SciPy 결과와 비교
    solver = KKTSolver()
    scipy_result = solver.solve_with_scipy(f, g_ineq=g_ineq, x0=x0)
    
    print(f"\\nSciPy 결과 (비교용):")
    print(f"x* = ({scipy_result.x[0]:.6f}, {scipy_result.x[1]:.6f})")
    print(f"f* = {scipy_result.fun:.6f}")
    
    # 시각화
    visualizer = KKTVisualizer()
    
    # 제약 조건과 해
    fig1, ax1 = visualizer.plot_2d_constraints(f, g_ineq=g_ineq, 
                                              solution=result,
                                              x_range=(-0.5, 3), y_range=(-0.5, 3))
    
    # 활성 집합 진화 과정에 경로 추가
    history = result['history']
    x_path = [entry['x'] for entry in history]
    x_coords = [x[0] for x in x_path]
    y_coords = [x[1] for x in x_path]
    
    ax1.plot(x_coords, y_coords, 'go-', markersize=6, linewidth=2, 
            alpha=0.8, label='Active Set Path')
    ax1.legend()
    
    plt.show()
    
    # 수렴 과정 시각화
    if len(history) > 1:
        fig2, axes = visualizer.plot_active_set_evolution(history, g_ineq)
        plt.show()
    
    return result

def example_4_portfolio_with_kkt():
    """예제 4: 포트폴리오 최적화에서의 KKT 조건"""
    print("\\n" + "=" * 60)
    print("예제 4: 포트폴리오 최적화의 KKT 조건")
    print("min ½wᵀΣw")
    print("s.t. wᵀμ ≥ r₀  (목표 수익률)")
    print("     wᵀ1 = 1   (투자 비중 합)")
    print("     wᵢ ≥ 0    (공매도 금지)")
    print("=" * 60)
    
    # 시장 데이터
    np.random.seed(42)
    n_assets = 4
    
    # 기대 수익률
    mu = np.array([0.08, 0.12, 0.15, 0.10])
    
    # 공분산 행렬 (양의 정부호)
    A = np.random.randn(n_assets, n_assets)
    Sigma = A @ A.T * 0.005  # 작은 변동성
    
    target_return = 0.11
    
    print(f"자산 수: {n_assets}")
    print(f"기대 수익률: {mu}")
    print(f"목표 수익률: {target_return}")
    
    # 최적화 문제 설정
    def f(w):
        return 0.5 * w @ Sigma @ w
    
    # 제약 조건들
    def g_eq(w):  # 예산 제약: sum(w) = 1
        return np.sum(w) - 1
    
    def g_return(w):  # 수익률 제약: w^T μ ≥ r₀ → -(w^T μ - r₀) ≤ 0
        return -(w @ mu - target_return)
    
    def g_long_only(w, i):  # 공매도 금지: -wᵢ ≤ 0
        return -w[i]
    
    g_eq_list = [g_eq]
    g_ineq_list = [g_return] + [lambda w, i=i: g_long_only(w, i) for i in range(n_assets)]
    
    # SciPy로 해결
    solver = KKTSolver()
    
    # 등식 제약과 부등식 제약 분리
    constraints = [
        {'type': 'eq', 'fun': g_eq},
        {'type': 'ineq', 'fun': lambda w: w @ mu - target_return},  # 수익률 제약
    ]
    
    # 변수 경계 (공매도 금지)
    bounds = [(0, None) for _ in range(n_assets)]
    
    x0 = np.ones(n_assets) / n_assets  # 균등 투자
    result = minimize(f, x0, method='SLSQP', constraints=constraints, bounds=bounds)
    
    w_optimal = result.x
    risk_optimal = np.sqrt(2 * result.fun)
    return_optimal = w_optimal @ mu
    
    print(f"\\n최적 포트폴리오:")
    for i, weight in enumerate(w_optimal):
        print(f"자산 {i+1}: {weight:.4f} ({weight*100:.2f}%)")
    
    print(f"\\n포트폴리오 성과:")
    print(f"위험(표준편차): {risk_optimal:.4f}")
    print(f"실현 수익률: {return_optimal:.4f}")
    print(f"목표 수익률: {target_return:.4f}")
    print(f"투자 비중 합: {np.sum(w_optimal):.6f}")
    
    # KKT 조건 분석
    print(f"\\nKKT 분석:")
    
    # 활성 제약 확인
    budget_violation = abs(np.sum(w_optimal) - 1)
    return_violation = max(0, target_return - w_optimal @ mu)
    
    print(f"예산 제약 위반: {budget_violation:.6f}")
    print(f"수익률 제약 위반: {return_violation:.6f}")
    
    # 공매도 제약 확인
    active_long_only = []
    for i in range(n_assets):
        if abs(w_optimal[i]) < 1e-6:
            active_long_only.append(i)
    
    print(f"활성 공매도 제약 (0 투자): {active_long_only}")
    
    # 시각화 (3D 자산의 경우)
    if n_assets == 3:
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # 단체 제약 (삼각형)
        vertices = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]])
        ax.plot(vertices[:, 0], vertices[:, 1], vertices[:, 2], 'k-', linewidth=2)
        
        # 최적점
        ax.scatter([w_optimal[0]], [w_optimal[1]], [w_optimal[2]], 
                  c='red', s=100, label='Optimal Portfolio')
        
        ax.set_xlabel('Asset 1 Weight')
        ax.set_ylabel('Asset 2 Weight')
        ax.set_zlabel('Asset 3 Weight')
        ax.set_title('Portfolio Weights in Simplex')
        ax.legend()
        
        plt.show()
    
    return w_optimal

def kkt_conditions_summary():
    """KKT 조건의 종합 정리"""
    print("\\n" + "=" * 80)
    print("KKT 조건 종합 정리")
    print("=" * 80)
    
    print("""
일반적인 제약 최적화 문제:
    min f(x)
    s.t. gᵢ(x) = 0,  i ∈ E  (등식 제약)
         hⱼ(x) ≤ 0,  j ∈ I  (부등식 제약)

KKT 조건 (1차 필요조건):
    1. 정상성 (Stationarity):
       ∇f(x*) + Σᵢ λᵢ∇gᵢ(x*) + Σⱼ μⱼ∇hⱼ(x*) = 0

    2. 원시 허용성 (Primal Feasibility):
       gᵢ(x*) = 0,  i ∈ E
       hⱼ(x*) ≤ 0,  j ∈ I

    3. 대우 허용성 (Dual Feasibility):
       μⱼ ≥ 0,  j ∈ I

    4. 상보성 (Complementary Slackness):
       μⱼhⱼ(x*) = 0,  j ∈ I

핵심 아이디어:
    - 등식 제약: 항상 활성 (λᵢ는 부호 자유)
    - 부등식 제약: 활성일 때만 영향 (μⱼ ≥ 0)
    - 상보성: 제약이 느슨하면 승수는 0

기하학적 의미:
    ∇f(x*)는 허용 집합의 법선 원뿔에 속함
    ∇f(x*) ∈ cone{∇gᵢ(x*), ∇hⱼ(x*) : j active}

적용 분야:
    - SVM (서포트 벡터 머신)
    - 포트폴리오 최적화
    - 제어 시스템 설계
    - 경제학 (미시경제 이론)
    """)

def main():
    """메인 실행 함수"""
    print("Day 23: KKT 조건 (Karush-Kuhn-Tucker Conditions)")
    print("부등식 제약이 포함된 일반적인 제약 최적화의 이론과 실제")
    
    # 예제들 실행
    example_1_simple_inequality()
    example_2_multiple_inequalities()
    example_3_active_set_method()
    example_4_portfolio_with_kkt()
    kkt_conditions_summary()
    
    print("\\n" + "=" * 60)
    print("Day 23 완료!")
    print("KKT 조건과 활성 집합 방법을 완전히 마스터했습니다.")
    print("다음: Day 24 - 제약 최적화 문제 해결 방법")
    print("=" * 60)

if __name__ == "__main__":
    main()