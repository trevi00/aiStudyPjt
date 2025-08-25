"""
Day 22: 라그랑주 승수법 (Lagrange Multipliers) 구현

제약 조건이 있는 최적화 문제를 라그랑주 승수법으로 해결하는 완전한 구현입니다.
이론적 이해와 실제 응용을 모두 다룹니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import minimize, fsolve
import warnings
warnings.filterwarnings('ignore')

class LagrangeMultiplierSolver:
    """라그랑주 승수법을 이용한 제약 최적화 해결기"""
    
    def __init__(self):
        self.history = []  # 최적화 과정 기록
        
    def solve_analytical(self, objective_func, constraint_func, 
                        obj_grad, const_grad, x0):
        """해석적 방법으로 라그랑주 문제 해결"""
        
        def lagrange_system(vars):
            """라그랑주 시스템: ∇f + λ∇g = 0, g = 0"""
            x = vars[:-1]
            lam = vars[-1]
            
            # 1차 조건
            grad_L_x = obj_grad(x) + lam * const_grad(x)
            # 제약 조건
            constraint = constraint_func(x)
            
            return np.concatenate([grad_L_x, [constraint]])
        
        # 초기값: [x0, λ0]
        initial_vars = np.concatenate([x0, [0.0]])
        
        # 연립방정식 해결
        solution = fsolve(lagrange_system, initial_vars)
        
        x_star = solution[:-1]
        lambda_star = solution[-1]
        
        return {
            'x': x_star,
            'lambda': lambda_star,
            'f_value': objective_func(x_star),
            'constraint_value': constraint_func(x_star),
            'success': True
        }
    
    def solve_numerical(self, objective_func, constraint_func, x0, method='SLSQP'):
        """수치적 방법으로 제약 최적화 문제 해결"""
        
        # 제약 조건 정의
        constraints = {'type': 'eq', 'fun': constraint_func}
        
        # 최적화 실행
        result = minimize(objective_func, x0, 
                         method=method, 
                         constraints=constraints,
                         options={'disp': False})
        
        return {
            'x': result.x,
            'f_value': result.fun,
            'constraint_value': constraint_func(result.x),
            'success': result.success,
            'message': result.message
        }
    
    def verify_optimality(self, objective_func, constraint_func,
                         obj_grad, const_grad, x_star, lambda_star):
        """최적성 조건 검증"""
        
        # 1차 필요조건 확인
        grad_L_x = obj_grad(x_star) + lambda_star * const_grad(x_star)
        first_order_error = np.linalg.norm(grad_L_x)
        
        # 제약 조건 만족 확인
        constraint_error = abs(constraint_func(x_star))
        
        print(f"1차 조건 오차: {first_order_error:.2e}")
        print(f"제약 조건 오차: {constraint_error:.2e}")
        
        return {
            'first_order_satisfied': first_order_error < 1e-6,
            'constraint_satisfied': constraint_error < 1e-6,
            'first_order_error': first_order_error,
            'constraint_error': constraint_error
        }

class OptimizationVisualizer:
    """최적화 문제 시각화"""
    
    def __init__(self):
        self.fig = None
        self.ax = None
    
    def plot_2d_problem(self, objective_func, constraint_func, 
                       x_range, y_range, solution=None):
        """2D 제약 최적화 문제 시각화"""
        
        fig, ax = plt.subplots(1, 1, figsize=(12, 10))
        
        # 격자 생성
        x = np.linspace(x_range[0], x_range[1], 100)
        y = np.linspace(y_range[0], y_range[1], 100)
        X, Y = np.meshgrid(x, y)
        
        # 목적함수 등고선
        try:
            Z = objective_func(np.stack([X, Y], axis=-1))
            if Z.shape != X.shape:
                Z = np.array([[objective_func([X[i,j], Y[i,j]]) 
                              for j in range(X.shape[1])] 
                             for i in range(X.shape[0])])
        except:
            Z = np.array([[objective_func([X[i,j], Y[i,j]]) 
                          for j in range(X.shape[1])] 
                         for i in range(X.shape[0])])
        
        contour = ax.contour(X, Y, Z, levels=20, alpha=0.6)
        ax.clabel(contour, inline=True, fontsize=8)
        
        # 제약 조건 곡선
        try:
            G = constraint_func(np.stack([X, Y], axis=-1))
            if G.shape != X.shape:
                G = np.array([[constraint_func([X[i,j], Y[i,j]]) 
                              for j in range(X.shape[1])] 
                             for i in range(X.shape[0])])
        except:
            G = np.array([[constraint_func([X[i,j], Y[i,j]]) 
                          for j in range(X.shape[1])] 
                         for i in range(X.shape[0])])
        
        ax.contour(X, Y, G, levels=[0], colors='red', linewidths=3, 
                  linestyles='-', label='Constraint g(x)=0')
        
        # 해가 있으면 표시
        if solution is not None:
            ax.plot(solution['x'][0], solution['x'][1], 
                   'ro', markersize=10, label=f"Optimal point\nf* = {solution['f_value']:.3f}")
        
        ax.set_xlabel('x₁')
        ax.set_ylabel('x₂')
        ax.set_title('Constrained Optimization: Objective Function and Constraint')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        return fig, ax
    
    def plot_lagrangian_surface(self, lagrangian_func, x_range, lambda_range):
        """라그랑주 함수의 표면 시각화"""
        
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # 격자 생성 (x, λ)
        x = np.linspace(x_range[0], x_range[1], 50)
        lam = np.linspace(lambda_range[0], lambda_range[1], 50)
        X, L = np.meshgrid(x, lam)
        
        # 라그랑주 함수 계산
        Z = np.array([[lagrangian_func([X[i,j]], L[i,j]) 
                      for j in range(X.shape[1])] 
                     for i in range(X.shape[0])])
        
        # 표면 그리기
        surf = ax.plot_surface(X, L, Z, cmap='viridis', alpha=0.7)
        
        ax.set_xlabel('x')
        ax.set_ylabel('λ (Lagrange Multiplier)')
        ax.set_zlabel('L(x, λ)')
        ax.set_title('Lagrangian Function Surface')
        
        fig.colorbar(surf)
        
        return fig, ax

def example_1_simple_quadratic():
    """예제 1: 간단한 이차함수 최적화"""
    print("=" * 60)
    print("예제 1: 간단한 이차함수 최적화")
    print("min f(x,y) = x² + y²")
    print("s.t. g(x,y) = x + y - 1 = 0")
    print("=" * 60)
    
    # 함수들 정의
    def objective(x):
        return x[0]**2 + x[1]**2
    
    def constraint(x):
        return x[0] + x[1] - 1
    
    def obj_grad(x):
        return np.array([2*x[0], 2*x[1]])
    
    def const_grad(x):
        return np.array([1, 1])
    
    # 해석적 해 (이론값: x* = (0.5, 0.5), λ* = -1)
    print("이론적 해: x* = (0.5, 0.5), λ* = -1, f* = 0.5")
    
    # 라그랑주 승수법으로 해결
    solver = LagrangeMultiplierSolver()
    
    # 해석적 해법
    x0 = np.array([0.0, 1.0])  # 초기점
    result_analytical = solver.solve_analytical(
        objective, constraint, obj_grad, const_grad, x0)
    
    print(f"\\n해석적 해법 결과:")
    print(f"x* = ({result_analytical['x'][0]:.6f}, {result_analytical['x'][1]:.6f})")
    print(f"λ* = {result_analytical['lambda']:.6f}")
    print(f"f* = {result_analytical['f_value']:.6f}")
    
    # 수치적 해법
    result_numerical = solver.solve_numerical(objective, constraint, x0)
    
    print(f"\\n수치적 해법 결과:")
    print(f"x* = ({result_numerical['x'][0]:.6f}, {result_numerical['x'][1]:.6f})")
    print(f"f* = {result_numerical['f_value']:.6f}")
    print(f"성공: {result_numerical['success']}")
    
    # 최적성 조건 검증
    print(f"\\n최적성 조건 검증:")
    verification = solver.verify_optimality(
        objective, constraint, obj_grad, const_grad,
        result_analytical['x'], result_analytical['lambda'])
    
    # 시각화
    visualizer = OptimizationVisualizer()
    fig, ax = visualizer.plot_2d_problem(
        objective, constraint, 
        x_range=(-1, 2), y_range=(-1, 2),
        solution=result_analytical)
    plt.show()
    
    return result_analytical

def example_2_constrained_least_squares():
    """예제 2: 제약 조건이 있는 최소제곱법"""
    print("\\n" + "=" * 60)
    print("예제 2: 제약 조건이 있는 최소제곱법")
    print("min ||Ax - b||²")
    print("s.t. Cᵀx = d")
    print("=" * 60)
    
    # 문제 데이터 생성
    np.random.seed(42)
    n = 4  # 변수 개수
    m = 6  # 관측치 개수
    
    A = np.random.randn(m, n)
    b = np.random.randn(m)
    C = np.random.randn(n, 2)  # 2개 제약
    d = np.array([1.0, 0.5])
    
    # 함수들 정의
    def objective(x):
        residual = A @ x - b
        return 0.5 * np.dot(residual, residual)
    
    def constraint(x):
        return C.T @ x - d
    
    def obj_grad(x):
        return A.T @ (A @ x - b)
    
    def const_grad(x):
        return C
    
    # 해석적 해 (선형 시스템)
    print("해석적 해법:")
    
    # KKT 시스템: [AᵀA  C  ] [x] = [Aᵀb]
    #              [Cᵀ   0  ] [λ]   [d  ]
    
    ATA = A.T @ A
    ATb = A.T @ b
    
    # KKT 행렬 구성
    kkt_matrix = np.block([[ATA, C], [C.T, np.zeros((2, 2))]])
    kkt_rhs = np.concatenate([ATb, d])
    
    # 해결
    solution = np.linalg.solve(kkt_matrix, kkt_rhs)
    x_analytical = solution[:n]
    lambda_analytical = solution[n:]
    
    print(f"해석적 해: x* = {x_analytical}")
    print(f"라그랑주 승수: λ* = {lambda_analytical}")
    print(f"목적함수 값: f* = {objective(x_analytical):.6f}")
    print(f"제약 조건: g(x*) = {constraint(x_analytical)}")
    
    # 수치적 해법으로 검증
    solver = LagrangeMultiplierSolver()
    
    def scalar_constraint_1(x):
        return C.T[0] @ x - d[0]
    
    def scalar_constraint_2(x):
        return C.T[1] @ x - d[1]
    
    constraints = [
        {'type': 'eq', 'fun': scalar_constraint_1},
        {'type': 'eq', 'fun': scalar_constraint_2}
    ]
    
    x0 = np.zeros(n)
    result = minimize(objective, x0, constraints=constraints)
    
    print(f"\\n수치적 해법:")
    print(f"x* = {result.x}")
    print(f"f* = {result.fun:.6f}")
    print(f"제약 조건 확인: {C.T @ result.x - d}")
    
    # 오차 분석
    error = np.linalg.norm(x_analytical - result.x)
    print(f"해석적 해와 수치적 해의 차이: {error:.2e}")
    
    return x_analytical, lambda_analytical

def example_3_portfolio_optimization():
    """예제 3: 포트폴리오 최적화"""
    print("\\n" + "=" * 60)
    print("예제 3: 마르코위츠 포트폴리오 최적화")
    print("min wᵀΣw  (위험 최소화)")
    print("s.t. wᵀμ = r₀  (목표 수익률)")
    print("     wᵀ1 = 1   (투자 비중 합)")
    print("=" * 60)
    
    # 시장 데이터 시뮬레이션
    np.random.seed(42)
    n_assets = 4
    
    # 기대수익률
    mu = np.array([0.10, 0.12, 0.15, 0.08])  
    
    # 공분산 행렬 (양의 정부호)
    A = np.random.randn(n_assets, n_assets)
    Sigma = A @ A.T * 0.01  # 작은 변동성으로 스케일링
    
    # 목표 수익률
    target_return = 0.11
    
    print(f"자산 수: {n_assets}")
    print(f"기대 수익률: {mu}")
    print(f"목표 수익률: {target_return}")
    
    # 최적화 문제 설정
    def objective(w):
        return 0.5 * w.T @ Sigma @ w
    
    def constraint_return(w):
        return w.T @ mu - target_return
    
    def constraint_budget(w):
        return np.sum(w) - 1.0
    
    # 제약 조건들
    constraints = [
        {'type': 'eq', 'fun': constraint_return},
        {'type': 'eq', 'fun': constraint_budget}
    ]
    
    # 초기 균등 투자
    w0 = np.ones(n_assets) / n_assets
    
    # 최적화 실행
    result = minimize(objective, w0, constraints=constraints)
    
    w_optimal = result.x
    risk_optimal = np.sqrt(2 * result.fun)  # 표준편차
    return_optimal = w_optimal.T @ mu
    
    print(f"\\n최적 포트폴리오:")
    for i, weight in enumerate(w_optimal):
        print(f"자산 {i+1}: {weight:.3f} ({weight*100:.1f}%)")
    
    print(f"\\n포트폴리오 성과:")
    print(f"기대 수익률: {return_optimal:.4f}")
    print(f"위험(표준편차): {risk_optimal:.4f}")
    print(f"투자 비중 합: {np.sum(w_optimal):.6f}")
    
    # 효율적 프론티어 구성
    target_returns = np.linspace(0.08, 0.15, 20)
    efficient_frontier = []
    
    for target in target_returns:
        def temp_constraint(w):
            return w.T @ mu - target
        
        temp_constraints = [
            {'type': 'eq', 'fun': temp_constraint},
            {'type': 'eq', 'fun': constraint_budget}
        ]
        
        temp_result = minimize(objective, w0, constraints=temp_constraints)
        if temp_result.success:
            risk = np.sqrt(2 * temp_result.fun)
            efficient_frontier.append((risk, target))
    
    # 효율적 프론티어 시각화
    if efficient_frontier:
        risks, returns = zip(*efficient_frontier)
        
        plt.figure(figsize=(10, 6))
        plt.plot(risks, returns, 'b-', linewidth=2, label='Efficient Frontier')
        plt.plot(risk_optimal, return_optimal, 'ro', markersize=8, 
                label=f'Optimal Portfolio (r={target_return:.2f})')
        plt.xlabel('Risk (Standard Deviation)')
        plt.ylabel('Expected Return')
        plt.title('Markowitz Efficient Frontier')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
    
    return w_optimal

def example_4_pca_constrained_view():
    """예제 4: PCA를 제약 최적화로 보기"""
    print("\\n" + "=" * 60)
    print("예제 4: PCA를 제약 최적화 관점에서 해결")
    print("max wᵀCw  (분산 최대화)")
    print("s.t. ||w||² = 1  (단위벡터 제약)")
    print("=" * 60)
    
    # 데이터 생성
    np.random.seed(42)
    n_samples, n_features = 100, 3
    
    # 상관관계가 있는 데이터 생성
    true_components = np.array([[1, 1, 0], [1, -1, 0], [0, 0, 1]]).T
    latent = np.random.randn(n_samples, n_features)
    X = latent @ true_components.T + 0.1 * np.random.randn(n_samples, n_features)
    
    # 데이터 중심화
    X_centered = X - np.mean(X, axis=0)
    
    # 공분산 행렬
    C = np.cov(X_centered.T)
    
    print(f"데이터 크기: {X.shape}")
    print(f"공분산 행렬:\\n{C}")
    
    # 제약 최적화 문제로 첫 번째 주성분 찾기
    def objective(w):
        return -w.T @ C @ w  # 최소화 문제로 변환 (음수)
    
    def constraint(w):
        return np.dot(w, w) - 1.0  # ||w||² = 1
    
    # 초기 벡터
    w0 = np.random.randn(n_features)
    w0 = w0 / np.linalg.norm(w0)
    
    # 최적화 실행
    constraint_dict = {'type': 'eq', 'fun': constraint}
    result = minimize(objective, w0, constraints=[constraint_dict])
    
    w_optimal = result.x
    eigenvalue_approx = w_optimal.T @ C @ w_optimal
    
    print(f"\\n제약 최적화 결과:")
    print(f"첫 번째 주성분: {w_optimal}")
    print(f"최대 분산: {eigenvalue_approx:.6f}")
    
    # NumPy 고유값 분해와 비교
    eigenvals, eigenvecs = np.linalg.eigh(C)
    # 내림차순 정렬
    idx = np.argsort(eigenvals)[::-1]
    eigenvals = eigenvals[idx]
    eigenvecs = eigenvecs[:, idx]
    
    first_eigenvec = eigenvecs[:, 0]
    first_eigenval = eigenvals[0]
    
    print(f"\\nNumPy 고유값 분해 결과:")
    print(f"첫 번째 고유벡터: {first_eigenvec}")
    print(f"첫 번째 고유값: {first_eigenval:.6f}")
    
    # 방향 일치 확인 (부호는 임의)
    if np.dot(w_optimal, first_eigenvec) < 0:
        first_eigenvec = -first_eigenvec
    
    error = np.linalg.norm(w_optimal - first_eigenvec)
    print(f"\\n두 방법의 차이: {error:.2e}")
    
    # 시각화: 데이터와 주성분들
    if n_features == 3:
        fig = plt.figure(figsize=(12, 5))
        
        # 원본 데이터
        ax1 = fig.add_subplot(121, projection='3d')
        ax1.scatter(X_centered[:, 0], X_centered[:, 1], X_centered[:, 2], 
                   alpha=0.6, s=30)
        
        # 주성분들 표시
        origin = np.zeros(3)
        scale = 2 * np.sqrt(eigenvals)
        
        for i in range(3):
            direction = eigenvecs[:, i] * scale[i]
            ax1.quiver(origin[0], origin[1], origin[2],
                      direction[0], direction[1], direction[2],
                      color=['red', 'green', 'blue'][i], 
                      arrow_length_ratio=0.1, linewidth=3,
                      label=f'PC{i+1} (λ={eigenvals[i]:.3f})')
        
        ax1.set_xlabel('X₁')
        ax1.set_ylabel('X₂')
        ax1.set_zlabel('X₃')
        ax1.set_title('Original Data with Principal Components')
        ax1.legend()
        
        # PCA 투영 데이터
        ax2 = fig.add_subplot(122)
        X_pca = X_centered @ eigenvecs[:, :2]  # 2D 투영
        ax2.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.6, s=30)
        ax2.set_xlabel('First Principal Component')
        ax2.set_ylabel('Second Principal Component') 
        ax2.set_title('Data Projected to First Two PCs')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    return w_optimal, first_eigenvec

def lagrange_multiplier_geometric_interpretation():
    """라그랑주 승수의 기하학적 해석 시각화"""
    print("\\n" + "=" * 60)
    print("라그랑주 승수의 기하학적 해석")
    print("=" * 60)
    
    # 간단한 2D 문제
    def f(x, y):
        return x**2 + 2*y**2
    
    def g(x, y):
        return x + y - 1
    
    # 그래디언트들
    def grad_f(x, y):
        return np.array([2*x, 4*y])
    
    def grad_g(x, y):
        return np.array([1, 1])
    
    # 이론적 해: x* = (2/3, 1/3), λ* = -4/3
    x_star = 2/3
    y_star = 1/3
    lambda_star = -4/3
    
    print(f"이론적 해: x* = ({x_star:.3f}, {y_star:.3f})")
    print(f"라그랑주 승수: λ* = {lambda_star:.3f}")
    
    # 시각화
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 첫 번째 서브플롯: 등고선과 제약 조건
    x = np.linspace(-1, 2, 200)
    y = np.linspace(-1, 2, 200)
    X, Y = np.meshgrid(x, y)
    Z = f(X, Y)
    
    # 목적함수 등고선
    contour1 = ax1.contour(X, Y, Z, levels=20, alpha=0.6, colors='blue')
    ax1.clabel(contour1, inline=True, fontsize=8)
    
    # 제약 조건
    y_constraint = 1 - x
    ax1.plot(x, y_constraint, 'r-', linewidth=3, label='Constraint: x + y = 1')
    
    # 최적점
    ax1.plot(x_star, y_star, 'go', markersize=12, label='Optimal Point')
    
    # 그래디언트 벡터들
    gf = grad_f(x_star, y_star)
    gg = grad_g(x_star, y_star)
    
    scale = 0.3
    ax1.arrow(x_star, y_star, scale*gf[0], scale*gf[1], 
             head_width=0.05, head_length=0.05, fc='blue', ec='blue',
             label='∇f')
    ax1.arrow(x_star, y_star, scale*gg[0], scale*gg[1], 
             head_width=0.05, head_length=0.05, fc='red', ec='red',
             label='∇g')
    ax1.arrow(x_star, y_star, scale*lambda_star*gg[0], scale*lambda_star*gg[1], 
             head_width=0.05, head_length=0.05, fc='orange', ec='orange',
             label='λ∇g')
    
    ax1.set_xlim(-0.5, 1.5)
    ax1.set_ylim(-0.5, 1.5)
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_title('Geometric Interpretation: ∇f = -λ∇g')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 두 번째 서브플롯: 라그랑주 함수의 임계점
    def lagrangian_1d(x):
        y = 1 - x  # 제약 조건에서 y를 x의 함수로
        return f(x, y)  # 제약 조건을 만족하는 라그랑주 함수
    
    x_range = np.linspace(-1, 2, 200)
    L_values = [lagrangian_1d(x) for x in x_range]
    
    ax2.plot(x_range, L_values, 'b-', linewidth=2, label='f(x, 1-x)')
    ax2.axvline(x_star, color='green', linestyle='--', linewidth=2, 
               label=f'Optimal x* = {x_star:.3f}')
    ax2.plot(x_star, lagrangian_1d(x_star), 'go', markersize=10)
    
    ax2.set_xlabel('x')
    ax2.set_ylabel('Objective Value')
    ax2.set_title('Objective Function along Constraint')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 그래디언트 평행성 확인
    print(f"\\n그래디언트 평행성 확인:")
    print(f"∇f({x_star:.3f}, {y_star:.3f}) = {grad_f(x_star, y_star)}")
    print(f"∇g({x_star:.3f}, {y_star:.3f}) = {grad_g(x_star, y_star)}")
    print(f"λ*∇g = {lambda_star:.3f} × {grad_g(x_star, y_star)} = {lambda_star * grad_g(x_star, y_star)}")
    print(f"∇f + λ*∇g = {grad_f(x_star, y_star) + lambda_star * grad_g(x_star, y_star)}")

def main():
    """메인 실행 함수"""
    print("Day 22: 라그랑주 승수법 (Lagrange Multipliers)")
    print("제약 최적화의 기초와 다양한 응용 사례들")
    
    # 예제들 실행
    example_1_simple_quadratic()
    example_2_constrained_least_squares()
    example_3_portfolio_optimization()
    example_4_pca_constrained_view()
    lagrange_multiplier_geometric_interpretation()
    
    print("\\n" + "=" * 60)
    print("Day 22 완료!")
    print("라그랑주 승수법의 이론과 응용을 완전히 마스터했습니다.")
    print("다음: Day 23 - KKT 조건과 부등식 제약")
    print("=" * 60)

if __name__ == "__main__":
    main()