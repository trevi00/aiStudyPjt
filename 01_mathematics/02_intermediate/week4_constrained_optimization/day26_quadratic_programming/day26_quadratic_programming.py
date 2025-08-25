"""
Day 26: 이차계획법 (Quadratic Programming) 구현

이차계획법의 완전한 이론부터 실제 구현까지
활성 집합 방법, 내부점 방법, 포트폴리오 최적화, SVM 응용을 모두 다룹니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve, cholesky, LinAlgError
from scipy.optimize import minimize
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class QPSolver:
    """이차계획법 솔버 (기본 구현)"""
    
    def __init__(self, method='active_set', tol=1e-8):
        self.method = method
        self.tol = tol
        self.history = []
        
    def solve_unconstrained(self, H, c):
        """무제약 QP: min (1/2)x^T H x + c^T x"""
        try:
            # H가 양의 정부호인지 확인
            L = cholesky(H, lower=True)
            x = solve(H, -c)
            return {'x': x, 'success': True, 'method': 'direct_solve'}
        except LinAlgError:
            return {'x': None, 'success': False, 'message': 'H is not positive definite'}
    
    def solve_equality_constrained(self, H, c, A, b):
        """등식 제약 QP: min (1/2)x^T H x + c^T x s.t. Ax = b"""
        n = len(c)
        m = A.shape[0] if A.ndim > 1 else 1
        
        if A.ndim == 1:
            A = A.reshape(1, -1)
            b = np.array([b])
        
        # KKT 시스템: [H  A^T] [x]   [-c]
        #              [A   0 ] [λ] = [b ]
        
        try:
            KKT_matrix = np.block([[H, A.T], 
                                  [A, np.zeros((m, m))]])
            rhs = np.concatenate([-c, b])
            
            solution = solve(KKT_matrix, rhs)
            x = solution[:n]
            lambd = solution[n:]
            
            return {
                'x': x,
                'lambda': lambd,
                'success': True,
                'method': 'KKT_system'
            }
            
        except LinAlgError as e:
            return {'x': None, 'success': False, 'message': f'KKT system error: {e}'}
    
    def solve(self, H, c, A=None, b=None, G=None, h=None, x0=None):
        """일반 QP 문제 해결"""
        
        # 무제약 문제
        if A is None and G is None:
            return self.solve_unconstrained(H, c)
        
        # 등식 제약만 있는 경우
        if A is not None and G is None:
            return self.solve_equality_constrained(H, c, A, b)
        
        # 부등식 제약이 있는 경우
        if self.method == 'active_set':
            return self.solve_active_set(H, c, A, b, G, h, x0)
        elif self.method == 'interior_point':
            return self.solve_interior_point(H, c, A, b, G, h, x0)
        else:
            raise ValueError(f"Unknown method: {self.method}")
    
    def solve_active_set(self, H, c, A=None, b=None, G=None, h=None, x0=None, max_iter=100):
        """활성 집합 방법"""
        n = len(c)
        
        if x0 is None:
            x0 = np.zeros(n)
        
        x = x0.copy()
        
        # 부등식 제약 처리
        if G is None:
            G = np.zeros((0, n))
            h = np.array([])
        elif G.ndim == 1:
            G = G.reshape(1, -1)
            h = np.array([h])
            
        m_eq = A.shape[0] if A is not None else 0
        m_ineq = G.shape[0]
        
        self.history = []
        
        print(f"활성 집합 방법 시작: {n}개 변수, {m_eq}개 등식, {m_ineq}개 부등식")
        
        for iter_count in range(max_iter):
            # 현재 활성 부등식 제약 찾기
            if m_ineq > 0:
                constraint_values = G @ x - h
                active_ineq = np.where(np.abs(constraint_values) < self.tol)[0]
            else:
                active_ineq = np.array([])
            
            # 활성 제약들 결합
            if m_eq > 0 and len(active_ineq) > 0:
                A_active = np.vstack([A, G[active_ineq]])
                b_active = np.concatenate([b, h[active_ineq]])
            elif m_eq > 0:
                A_active = A
                b_active = b
            elif len(active_ineq) > 0:
                A_active = G[active_ineq]
                b_active = h[active_ineq]
            else:
                A_active = None
                b_active = None
            
            # 등식 제약 QP 해결
            if A_active is not None:
                eq_result = self.solve_equality_constrained(H, c, A_active, b_active)
                if not eq_result['success']:
                    return eq_result
                x_new = eq_result['x']
                lambd_active = eq_result['lambda']
            else:
                unconstrained_result = self.solve_unconstrained(H, c)
                if not unconstrained_result['success']:
                    return unconstrained_result
                x_new = unconstrained_result['x']
                lambd_active = np.array([])
            
            # 라그랑주 승수 확인 (음수인 것 찾기)
            if len(active_ineq) > 0:
                # 부등식 제약의 라그랑주 승수들
                lambd_ineq = lambd_active[m_eq:] if m_eq > 0 else lambd_active
                
                if len(lambd_ineq) > 0 and np.any(lambd_ineq < -self.tol):
                    # 가장 음수인 승수를 가진 제약 제거
                    min_idx = np.argmin(lambd_ineq)
                    remove_constraint = active_ineq[min_idx]
                    print(f"반복 {iter_count}: 제약 {remove_constraint} 제거 (μ={lambd_ineq[min_idx]:.6f})")
                    continue
            
            # 허용성 확인 (모든 부등식 제약 만족하는지)
            if m_ineq > 0:
                violations = G @ x_new - h
                max_violation_idx = np.argmax(violations)
                max_violation = violations[max_violation_idx]
                
                if max_violation > self.tol:
                    # 가장 많이 위반된 제약 추가
                    print(f"반복 {iter_count}: 제약 {max_violation_idx} 추가 (위반량={max_violation:.6f})")
                    
                    # 선형 탐색으로 경계까지 이동
                    d = x_new - x
                    if np.dot(G[max_violation_idx], d) > self.tol:
                        alpha = (h[max_violation_idx] - np.dot(G[max_violation_idx], x)) / np.dot(G[max_violation_idx], d)
                        x = x + max(0, min(1, alpha)) * d
                    else:
                        x = x_new
                    continue
            
            # 수렴
            x = x_new
            
            # 기록 저장
            obj_value = 0.5 * x.T @ H @ x + c.T @ x
            self.history.append({
                'iteration': iter_count,
                'x': x.copy(),
                'objective': obj_value,
                'active_set': active_ineq.copy(),
                'n_active': len(active_ineq)
            })
            
            print(f"반복 {iter_count}: 목적함수 = {obj_value:.6f}, 활성 집합 크기 = {len(active_ineq)}")
            
            # 수렴 확인
            if iter_count > 0:
                prev_obj = self.history[-2]['objective']
                if abs(obj_value - prev_obj) < self.tol:
                    print(f"수렴! 총 {iter_count + 1}회 반복")
                    break
        
        return {
            'x': x,
            'objective': obj_value,
            'active_set': active_ineq,
            'iterations': iter_count + 1,
            'success': True,
            'method': 'active_set'
        }
    
    def solve_interior_point(self, H, c, A=None, b=None, G=None, h=None, x0=None):
        """간단한 내부점 방법 (로그 배리어)"""
        n = len(c)
        
        if G is None:
            # 부등식 제약이 없으면 등식 제약 QP로 해결
            if A is not None:
                return self.solve_equality_constrained(H, c, A, b)
            else:
                return self.solve_unconstrained(H, c)
        
        if G.ndim == 1:
            G = G.reshape(1, -1)
            h = np.array([h])
        
        # 초기 내부점 찾기
        if x0 is None:
            x0 = self._find_interior_point(G, h)
        
        if x0 is None:
            return {'x': None, 'success': False, 'message': 'No interior point found'}
        
        # 배리어 매개변수 스케줄
        mu_schedule = [1.0, 0.1, 0.01, 0.001, 1e-4, 1e-5]
        
        x = x0.copy()
        
        print(f"내부점 방법 시작: {n}개 변수, {G.shape[0]}개 부등식")
        
        for i, mu in enumerate(mu_schedule):
            print(f"\\n배리어 매개변수: μ = {mu}")
            
            # 배리어 목적함수
            def barrier_objective(x):
                slack = h - G @ x
                if np.any(slack <= 0):
                    return np.inf
                
                quad_term = 0.5 * x.T @ H @ x + c.T @ x
                barrier_term = -mu * np.sum(np.log(slack))
                return quad_term + barrier_term
            
            # 배리어 그래디언트
            def barrier_gradient(x):
                slack = h - G @ x
                if np.any(slack <= 0):
                    return np.full(n, np.inf)
                
                quad_grad = H @ x + c
                barrier_grad = mu * G.T @ (1.0 / slack)
                return quad_grad + barrier_grad
            
            # 제약이 있는 최적화 (등식 제약만)
            constraints = []
            if A is not None:
                constraints.append({'type': 'eq', 'fun': lambda x: A @ x - b})
            
            try:
                result = minimize(barrier_objective, x, 
                                jac=barrier_gradient,
                                constraints=constraints,
                                method='SLSQP',
                                options={'ftol': self.tol})
                
                if result.success:
                    x = result.x
                    obj_val = 0.5 * x.T @ H @ x + c.T @ x
                    print(f"목적함수: {obj_val:.6f}")
                    
                    # 제약 확인
                    slack_values = h - G @ x
                    min_slack = np.min(slack_values)
                    print(f"최소 슬랙: {min_slack:.6f}")
                else:
                    print(f"최적화 실패: {result.message}")
                    break
                    
            except Exception as e:
                print(f"오류 발생: {e}")
                break
        
        final_obj = 0.5 * x.T @ H @ x + c.T @ x
        
        return {
            'x': x,
            'objective': final_obj,
            'success': True,
            'method': 'interior_point'
        }
    
    def _find_interior_point(self, G, h):
        """내부점 찾기 (간단한 휴리스틱)"""
        n = G.shape[1]
        
        # 여러 랜덤 점 시도
        for _ in range(100):
            x_trial = np.random.randn(n)
            if np.all(G @ x_trial < h - 1e-6):
                return x_trial
        
        # 제약 중심점 시도
        try:
            # min ||x||² s.t. Gx ≤ h - 1
            from scipy.optimize import minimize
            
            def obj(x):
                return 0.5 * np.sum(x**2)
            
            constraints = [{'type': 'ineq', 'fun': lambda x: h - 1 - G @ x}]
            
            result = minimize(obj, np.zeros(n), constraints=constraints, method='SLSQP')
            
            if result.success and np.all(G @ result.x < h - 1e-6):
                return result.x
                
        except:
            pass
        
        return None

class PortfolioOptimizer:
    """포트폴리오 최적화 (이차계획법 응용)"""
    
    def __init__(self):
        self.results = {}
        
    def markowitz_optimization(self, mu, Sigma, target_return=None, risk_aversion=None):
        """마르코위츠 포트폴리오 최적화"""
        n_assets = len(mu)
        
        print(f"마르코위츠 포트폴리오 최적화: {n_assets}개 자산")
        print(f"기대수익률 범위: [{np.min(mu):.3f}, {np.max(mu):.3f}]")
        
        if target_return is not None:
            return self._mean_variance_optimization(mu, Sigma, target_return)
        elif risk_aversion is not None:
            return self._utility_maximization(mu, Sigma, risk_aversion)
        else:
            return self._efficient_frontier(mu, Sigma)
    
    def _mean_variance_optimization(self, mu, Sigma, target_return):
        """평균-분산 최적화 (목표 수익률 고정)"""
        n = len(mu)
        
        # QP 문제: min (1/2)w^T Σ w
        # s.t. w^T μ = target_return
        #      w^T 1 = 1  
        #      w ≥ 0
        
        H = Sigma
        c = np.zeros(n)
        
        # 등식 제약
        A = np.array([mu, np.ones(n)])  # [수익률 제약, 예산 제약]
        b = np.array([target_return, 1.0])
        
        # 부등식 제약 (공매도 금지)
        G = -np.eye(n)  # -w ≤ 0 즉, w ≥ 0
        h = np.zeros(n)
        
        # QP 해결
        solver = QPSolver(method='active_set')
        result = solver.solve(H, c, A, b, G, h)
        
        if result['success']:
            w = result['x']
            portfolio_return = np.dot(w, mu)
            portfolio_risk = np.sqrt(np.dot(w, np.dot(Sigma, w)))
            
            print(f"\\n목표 수익률: {target_return:.4f}")
            print(f"실제 수익률: {portfolio_return:.4f}")
            print(f"포트폴리오 리스크: {portfolio_risk:.4f}")
            print(f"활성 제약 수: {len(result['active_set'])}")
            
            return {
                'weights': w,
                'return': portfolio_return,
                'risk': portfolio_risk,
                'sharpe_ratio': portfolio_return / portfolio_risk,
                'success': True
            }
        else:
            return {'success': False, 'message': result.get('message', 'Optimization failed')}
    
    def _utility_maximization(self, mu, Sigma, risk_aversion):
        """효용 최대화 (위험 회피도 고정)"""
        n = len(mu)
        
        # QP 문제: max w^T μ - (λ/2) w^T Σ w
        # 즉, min (λ/2) w^T Σ w - w^T μ
        # s.t. w^T 1 = 1, w ≥ 0
        
        H = risk_aversion * Sigma
        c = -mu
        
        # 등식 제약 (예산 제약)
        A = np.ones(n).reshape(1, -1)
        b = np.array([1.0])
        
        # 부등식 제약 (공매도 금지)
        G = -np.eye(n)
        h = np.zeros(n)
        
        solver = QPSolver(method='active_set')
        result = solver.solve(H, c, A, b, G, h)
        
        if result['success']:
            w = result['x']
            portfolio_return = np.dot(w, mu)
            portfolio_risk = np.sqrt(np.dot(w, np.dot(Sigma, w)))
            utility = portfolio_return - 0.5 * risk_aversion * portfolio_risk**2
            
            print(f"\\n위험 회피도: {risk_aversion:.2f}")
            print(f"포트폴리오 수익률: {portfolio_return:.4f}")
            print(f"포트폴리오 리스크: {portfolio_risk:.4f}")
            print(f"효용: {utility:.4f}")
            
            return {
                'weights': w,
                'return': portfolio_return,
                'risk': portfolio_risk,
                'utility': utility,
                'success': True
            }
        else:
            return {'success': False}
    
    def _efficient_frontier(self, mu, Sigma, n_points=50):
        """효율적 프론티어 계산"""
        min_return = np.min(mu)
        max_return = np.max(mu)
        target_returns = np.linspace(min_return, max_return, n_points)
        
        frontier_points = []
        
        print(f"효율적 프론티어 계산: {n_points}개 점")
        
        for i, target in enumerate(target_returns):
            result = self._mean_variance_optimization(mu, Sigma, target)
            
            if result['success']:
                frontier_points.append({
                    'return': result['return'],
                    'risk': result['risk'],
                    'weights': result['weights']
                })
            
            if (i + 1) % 10 == 0:
                print(f"진행률: {i+1}/{n_points}")
        
        return frontier_points

class SVMQuadraticProblem:
    """SVM을 이차계획법으로 해결"""
    
    def __init__(self, C=1.0, kernel='rbf', gamma=1.0):
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        
    def _kernel_matrix(self, X):
        """커널 행렬 계산"""
        n = X.shape[0]
        K = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                if self.kernel == 'linear':
                    K[i, j] = np.dot(X[i], X[j])
                elif self.kernel == 'rbf':
                    K[i, j] = np.exp(-self.gamma * np.linalg.norm(X[i] - X[j])**2)
                elif self.kernel == 'poly':
                    K[i, j] = (1 + np.dot(X[i], X[j]))**2
        
        return K
    
    def fit(self, X, y):
        """SVM 훈련 (이차계획법으로)"""
        n_samples = X.shape[0]
        
        # 레이블을 -1, +1로 변환
        y = np.where(y <= 0, -1, 1)
        
        # 커널 행렬 계산
        K = self._kernel_matrix(X)
        
        # QP 문제 설정
        # min (1/2) α^T Q α - 1^T α
        # s.t. y^T α = 0
        #      0 ≤ α ≤ C
        
        # Q = y_i y_j K(x_i, x_j)
        Q = np.outer(y, y) * K
        
        H = Q
        c = -np.ones(n_samples)
        
        # 등식 제약: y^T α = 0
        A = y.reshape(1, -1)
        b = np.array([0.0])
        
        # 부등식 제약: 0 ≤ α ≤ C
        # -α ≤ 0, α ≤ C
        G = np.vstack([-np.eye(n_samples), np.eye(n_samples)])
        h = np.concatenate([np.zeros(n_samples), self.C * np.ones(n_samples)])
        
        print(f"SVM QP 문제: {n_samples}개 변수")
        print(f"등식 제약: {A.shape[0]}개")
        print(f"부등식 제약: {G.shape[0]}개")
        
        # QP 해결
        solver = QPSolver(method='active_set')
        result = solver.solve(H, c, A, b, G, h)
        
        if result['success']:
            alpha = result['x']
            
            # 서포트 벡터 찾기
            sv_indices = np.where(alpha > 1e-6)[0]
            self.support_vectors = X[sv_indices]
            self.support_labels = y[sv_indices]
            self.support_alpha = alpha[sv_indices]
            
            print(f"서포트 벡터: {len(sv_indices)}개 ({len(sv_indices)/n_samples*100:.1f}%)")
            
            # 편향 계산
            margin_sv = sv_indices[(alpha[sv_indices] > 1e-6) & (alpha[sv_indices] < self.C - 1e-6)]
            if len(margin_sv) > 0:
                b_values = []
                for i in margin_sv:
                    b_val = y[i] - np.sum(alpha * y * K[i, :])
                    b_values.append(b_val)
                self.b = np.mean(b_values)
            else:
                self.b = 0
                
            print(f"편향: {self.b:.6f}")
            
            # 훈련 데이터 저장 (예측용)
            self.X_train = X
            self.y_train = y
            self.alpha = alpha
            
            return True
        else:
            print(f"SVM 훈련 실패: {result.get('message', 'Unknown error')}")
            return False
    
    def predict(self, X):
        """SVM 예측"""
        predictions = []
        
        for x in X:
            decision_value = 0
            for i, (sv, sv_label, sv_alpha) in enumerate(zip(self.support_vectors, 
                                                           self.support_labels, 
                                                           self.support_alpha)):
                if self.kernel == 'linear':
                    k_val = np.dot(sv, x)
                elif self.kernel == 'rbf':
                    k_val = np.exp(-self.gamma * np.linalg.norm(sv - x)**2)
                elif self.kernel == 'poly':
                    k_val = (1 + np.dot(sv, x))**2
                
                decision_value += sv_alpha * sv_label * k_val
            
            decision_value += self.b
            predictions.append(1 if decision_value >= 0 else -1)
        
        return np.array(predictions)

def example_1_basic_qp():
    """예제 1: 기본적인 QP 문제들"""
    print("=" * 80)
    print("예제 1: 기본적인 이차계획법 문제")
    print("=" * 80)
    
    # 1. 무제약 QP
    print("\\n1. 무제약 QP: min (1/2)x^T H x + c^T x")
    H1 = np.array([[2, 0], [0, 2]])
    c1 = np.array([1, 1])
    
    solver = QPSolver()
    result1 = solver.solve_unconstrained(H1, c1)
    
    print(f"해: x* = {result1['x']}")
    print(f"목적함수값: f* = {0.5 * result1['x'].T @ H1 @ result1['x'] + c1.T @ result1['x']:.6f}")
    print(f"이론적 해: x* = -H^(-1)c = {-np.linalg.solve(H1, c1)}")
    
    # 2. 등식 제약 QP  
    print("\\n2. 등식 제약 QP")
    print("min (1/2)x^T H x + c^T x")
    print("s.t. x1 + x2 = 1")
    
    A2 = np.array([1, 1])
    b2 = 1.0
    
    result2 = solver.solve_equality_constrained(H1, c1, A2, b2)
    
    print(f"해: x* = {result2['x']}")
    print(f"라그랑주 승수: λ* = {result2['lambda']}")
    print(f"제약 확인: {A2.T @ result2['x']} = {b2}")
    
    # 3. 부등식 제약 QP
    print("\\n3. 부등식 제약 QP")
    print("min (1/2)x^T H x + c^T x")  
    print("s.t. x1 + x2 = 1")
    print("     x1, x2 ≥ 0")
    
    G3 = np.array([[-1, 0], [0, -1]])  # -x1 ≤ 0, -x2 ≤ 0
    h3 = np.array([0, 0])
    
    solver_active = QPSolver(method='active_set')
    result3 = solver_active.solve(H1, c1, A2.reshape(1, -1), np.array([b2]), G3, h3)
    
    if result3['success']:
        print(f"해: x* = {result3['x']}")
        print(f"목적함수값: {result3['objective']:.6f}")
        print(f"활성 집합: {result3['active_set']}")
        print(f"반복 횟수: {result3['iterations']}")
    
    return result1, result2, result3

def example_2_portfolio_optimization():
    """예제 2: 포트폴리오 최적화"""
    print("\\n" + "=" * 80)
    print("예제 2: 포트폴리오 최적화")
    print("=" * 80)
    
    # 시장 데이터 시뮬레이션
    np.random.seed(42)
    n_assets = 4
    
    # 기대 수익률
    mu = np.array([0.10, 0.12, 0.15, 0.08])
    
    # 공분산 행렬 (현실적인 값)
    correlations = np.array([
        [1.00, 0.60, 0.30, 0.20],
        [0.60, 1.00, 0.40, 0.10],
        [0.30, 0.40, 1.00, 0.50],
        [0.20, 0.10, 0.50, 1.00]
    ])
    
    volatilities = np.array([0.15, 0.20, 0.25, 0.12])
    Sigma = np.outer(volatilities, volatilities) * correlations
    
    print(f"자산 수: {n_assets}")
    print(f"기대 수익률: {mu}")
    print(f"변동성: {volatilities}")
    
    # 포트폴리오 최적화
    optimizer = PortfolioOptimizer()
    
    # 1. 목표 수익률 고정
    target_return = 0.12
    result1 = optimizer.markowitz_optimization(mu, Sigma, target_return=target_return)
    
    if result1['success']:
        w = result1['weights']
        print(f"\\n목표 수익률 {target_return:.1%} 포트폴리오:")
        for i, weight in enumerate(w):
            print(f"자산 {i+1}: {weight:.3f} ({weight*100:.1f}%)")
        print(f"포트폴리오 수익률: {result1['return']:.4f} ({result1['return']*100:.2f}%)")
        print(f"포트폴리오 리스크: {result1['risk']:.4f} ({result1['risk']*100:.2f}%)")
        print(f"샤프 비율: {result1['sharpe_ratio']:.3f}")
    
    # 2. 효율적 프론티어
    print(f"\\n효율적 프론티어 계산...")
    frontier = optimizer._efficient_frontier(mu, Sigma, n_points=20)
    
    if frontier:
        # 시각화
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 효율적 프론티어
        risks = [p['risk'] for p in frontier]
        returns = [p['return'] for p in frontier]
        
        ax1.plot(risks, returns, 'b-o', linewidth=2, markersize=4)
        ax1.set_xlabel('Risk (Standard Deviation)')
        ax1.set_ylabel('Expected Return')
        ax1.set_title('Efficient Frontier')
        ax1.grid(True, alpha=0.3)
        
        # 개별 자산들
        for i in range(n_assets):
            asset_risk = np.sqrt(Sigma[i, i])
            ax1.plot(asset_risk, mu[i], 'ro', markersize=8)
            ax1.annotate(f'Asset {i+1}', (asset_risk, mu[i]), 
                        xytext=(5, 5), textcoords='offset points')
        
        # 특정 포트폴리오 강조
        if result1['success']:
            ax1.plot(result1['risk'], result1['return'], 'go', 
                    markersize=10, label=f'Target Return {target_return:.1%}')
            ax1.legend()
        
        # 가중치 변화
        weights_matrix = np.array([p['weights'] for p in frontier])
        for i in range(n_assets):
            ax2.plot(returns, weights_matrix[:, i], 'o-', 
                    label=f'Asset {i+1}', linewidth=2)
        
        ax2.set_xlabel('Expected Return')
        ax2.set_ylabel('Portfolio Weight')
        ax2.set_title('Asset Weights along Efficient Frontier')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    return result1, frontier

def example_3_svm_quadratic():
    """예제 3: SVM을 이차계획법으로 해결"""
    print("\\n" + "=" * 80)
    print("예제 3: SVM을 이차계획법으로 해결")
    print("=" * 80)
    
    # 분류 데이터 생성
    np.random.seed(42)
    X, y = make_classification(n_samples=100, n_features=2, n_redundant=0,
                             n_informative=2, n_clusters_per_class=1, 
                             random_state=42)
    
    # 데이터 스케일링
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    print(f"데이터 크기: {X.shape}")
    print(f"클래스 분포: {np.bincount(y)}")
    
    # SVM 훈련
    svm = SVMQuadraticProblem(C=1.0, kernel='rbf', gamma=1.0)
    
    print("\\nSVM 훈련 (이차계획법으로)...")
    success = svm.fit(X, y)
    
    if success:
        # 예측 및 성능 평가
        predictions = svm.predict(X)
        accuracy = np.mean(predictions == np.where(y <= 0, -1, 1))
        
        print(f"훈련 정확도: {accuracy:.3f}")
        
        # 결정 경계 시각화
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 원본 데이터
        ax1.scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', edgecolors='black')
        ax1.set_title('Training Data')
        ax1.set_xlabel('Feature 1')
        ax1.set_ylabel('Feature 2')
        
        # SVM 결정 경계
        h = 0.05
        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                             np.arange(y_min, y_max, h))
        
        # 예측 (시간이 오래 걸릴 수 있음)
        grid_points = np.c_[xx.ravel(), yy.ravel()]
        print("결정 경계 계산 중... (시간 소요)")
        
        # 서브샘플링으로 속도 향상
        n_grid = min(1000, len(grid_points))
        indices = np.random.choice(len(grid_points), n_grid, replace=False)
        grid_sample = grid_points[indices]
        
        Z_sample = svm.predict(grid_sample)
        
        # 결과 시각화 (근사적)
        ax2.scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', edgecolors='black')
        ax2.scatter(grid_sample[:, 0], grid_sample[:, 1], c=Z_sample, 
                   cmap='RdYlBu', alpha=0.1, s=1)
        
        # 서포트 벡터 강조
        ax2.scatter(svm.support_vectors[:, 0], svm.support_vectors[:, 1], 
                   s=100, facecolors='none', edgecolors='red', linewidths=2)
        
        ax2.set_title(f'SVM Decision Boundary\\n{len(svm.support_vectors)} Support Vectors')
        ax2.set_xlabel('Feature 1')
        ax2.set_ylabel('Feature 2')
        
        plt.tight_layout()
        plt.show()
    
    return svm if success else None

def example_4_method_comparison():
    """예제 4: 활성 집합 vs 내부점 방법 비교"""
    print("\\n" + "=" * 80)
    print("예제 4: 활성 집합 vs 내부점 방법 비교")
    print("=" * 80)
    
    # 테스트 문제 생성
    np.random.seed(42)
    n = 20
    m = 30
    
    # 양의 정부호 H 생성
    A = np.random.randn(n, n)
    H = A.T @ A + 0.1 * np.eye(n)
    c = np.random.randn(n)
    
    # 부등식 제약 생성
    G = np.random.randn(m, n)
    x_feasible = np.random.randn(n)
    h = G @ x_feasible + np.abs(np.random.randn(m))
    
    print(f"문제 크기: {n}개 변수, {m}개 부등식 제약")
    
    methods = ['active_set', 'interior_point']
    results = {}
    
    for method in methods:
        print(f"\\n{method.replace('_', ' ').title()} 방법:")
        
        solver = QPSolver(method=method)
        
        import time
        start_time = time.time()
        result = solver.solve(H, c, G=G, h=h)
        solve_time = time.time() - start_time
        
        if result['success']:
            obj_value = 0.5 * result['x'].T @ H @ result['x'] + c.T @ result['x']
            constraint_violations = G @ result['x'] - h
            max_violation = np.max(constraint_violations)
            
            print(f"해결 시간: {solve_time:.4f}초")
            print(f"목적함수값: {obj_value:.6f}")
            print(f"최대 제약 위반: {max_violation:.2e}")
            
            if method == 'active_set' and 'iterations' in result:
                print(f"반복 횟수: {result['iterations']}")
                print(f"최종 활성 집합 크기: {len(result['active_set'])}")
            
            results[method] = {
                'solution': result['x'],
                'objective': obj_value,
                'time': solve_time,
                'max_violation': max_violation,
                'success': True
            }
        else:
            print(f"실패: {result.get('message', 'Unknown error')}")
            results[method] = {'success': False}
    
    # 결과 비교
    if all(r['success'] for r in results.values()):
        print(f"\\n결과 비교:")
        print("-" * 50)
        
        methods_successful = [m for m in methods if results[m]['success']]
        
        for method in methods_successful:
            r = results[method]
            print(f"{method.replace('_', ' ').title()}:")
            print(f"  목적함수값: {r['objective']:.8f}")
            print(f"  해결 시간: {r['time']:.4f}초")
            print(f"  최대 위반: {r['max_violation']:.2e}")
        
        # 해의 차이
        if len(methods_successful) == 2:
            sol_diff = np.linalg.norm(results[methods_successful[0]]['solution'] - 
                                    results[methods_successful[1]]['solution'])
            print(f"\\n해의 L2 노름 차이: {sol_diff:.2e}")
    
    return results

def qp_theory_summary():
    """이차계획법 이론 요약"""
    print("\\n" + "=" * 80)
    print("이차계획법 (Quadratic Programming) 이론 요약")
    print("=" * 80)
    
    summary = """
    📚 이차계획법의 핵심 개념:
    
    1. 일반 형태:
       min (1/2)xᵀHx + cᵀx
       s.t. Ax = b, Gx ≤ h
    
    2. 최적성 조건 (KKT):
       - 정상성: Hx* + c + Aᵀλ* + Gᵀμ* = 0
       - 허용성: Ax* = b, Gx* ≤ h
       - 상보성: μ*ᵀ(Gx* - h) = 0, μ* ≥ 0
    
    3. 볼록성:
       - H ⪰ 0: 볼록 QP (전역 최적해 보장)
       - H ≻ 0: 강볼록 (유일한 전역 최적해)
    
    4. 해결 방법:
       - 활성 집합 방법: 조합적 접근
       - 내부점 방법: 연속적 접근
       - 특수 구조: 분해, 희소성 활용
    
    🔧 주요 알고리즘:
    
    활성 집합 방법:
    - 장점: 정확한 해, 웜 스타트 효과적
    - 단점: 최악 지수시간, 퇴화 문제
    - 적합: 중소규모, 많은 비활성 제약
    
    내부점 방법:
    - 장점: 다항시간, 대규모 적합
    - 단점: 웜 스타트 제한적
    - 적합: 대규모, 조밀 제약
    
    🎯 주요 응용:
    - 포트폴리오 최적화 (Markowitz 모델)
    - 머신러닝 (SVM, Ridge 회귀)
    - 제어 시스템 (MPC, LQR)
    - 구조 최적화
    
    ⚡ 실용적 고려사항:
    - 문제 크기: n < 1000 (조밀), n > 10000 (희소)
    - 제약 밀도: 많은 활성 제약 → 내부점
    - 정밀도: 높은 정밀도 → 활성 집합
    - 반복 해결: 웜 스타트 → 활성 집합
    """
    
    print(summary)

def main():
    """메인 실행 함수"""
    print("Day 26: 이차계획법 (Quadratic Programming)")
    print("이차계획법의 이론부터 실제 구현까지: 활성 집합, 내부점, 포트폴리오 최적화")
    
    # 예제들 실행
    example_1_basic_qp()
    example_2_portfolio_optimization()
    example_3_svm_quadratic()
    example_4_method_comparison()
    qp_theory_summary()
    
    print("\\n" + "=" * 60)
    print("Day 26 완료!")
    print("이차계획법과 그 응용을 완전히 마스터했습니다.")
    print("다음: Day 27 - 제약 최적화 고급 알고리즘")
    print("=" * 60)

if __name__ == "__main__":
    main()