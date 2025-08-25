"""
Day 89: 반군 이론과 해석적 반군
C₀-반군의 성질과 해석적 반군을 구현하고 시각화
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm, norm, eig
from scipy.sparse import diags, eye
from scipy.integrate import quad, solve_ivp
from scipy.special import factorial
import warnings
warnings.filterwarnings('ignore')

class SemigroupTheory:
    """반군 이론과 해석적 반군 클래스"""
    
    def __init__(self):
        """초기화"""
        self.results = {}
        print("=== 반군 이론과 해석적 반군 ===")
        print("C₀-반군, 생성자, 해석적 반군의 구현")
        print("-" * 50)
    
    # 1. 기본 반군의 구현과 성질
    def basic_semigroup_demo(self):
        """기본 반군의 구현과 성질 확인"""
        print("\n1. 기본 반군의 성질")
        print("-" * 40)
        
        # 간단한 대각 행렬로 반군 구현
        n = 4
        eigenvals = np.array([-2, -1, -0.5, 0.1])
        A = np.diag(eigenvals)
        
        # 반군 T(t) = e^{tA}
        time_points = np.array([0, 0.5, 1.0, 2.0, 5.0])
        semigroup_matrices = []
        
        print(f"생성자 A (대각행렬):")
        print(f"고유값: {eigenvals}")
        
        print(f"\n반군의 성질 확인:")
        for t in time_points:
            T_t = expm(t * A)
            semigroup_matrices.append(T_t)
            norm_T_t = norm(T_t, 2)
            print(f"t = {t:3.1f}: ||T(t)|| = {norm_T_t:.4f}")
        
        # 반군 성질 T(s+t) = T(s)T(t) 확인
        s, t = 1.0, 1.5
        T_s = expm(s * A)
        T_t = expm(t * A)
        T_s_plus_t = expm((s + t) * A)
        T_s_T_t = T_s @ T_t
        
        semigroup_error = norm(T_s_plus_t - T_s_T_t, 'fro')
        print(f"\n반군 성질 확인 T({s}) * T({t}) = T({s+t}):")
        print(f"오차: {semigroup_error:.2e}")
        
        # 강연속성 확인: lim_{t→0+} T(t)x = x
        x0 = np.array([1, -1, 0.5, 2])
        continuity_errors = []
        small_times = np.array([0.1, 0.01, 0.001, 0.0001])
        
        for dt in small_times:
            T_dt = expm(dt * A)
            error = norm(T_dt @ x0 - x0)
            continuity_errors.append(error)
        
        print(f"\n강연속성 확인 ||T(t)x - x|| (t→0+):")
        for i, dt in enumerate(small_times):
            print(f"  t = {dt:6.4f}: 오차 = {continuity_errors[i]:.2e}")
        
        # 성장 지수 계산
        growth_bound = max(eigenvals)  # s(A) = max Re(λ)
        theoretical_bound = np.exp(growth_bound * np.array(time_points))
        actual_norms = [norm(T, 2) for T in semigroup_matrices]
        
        print(f"\n성장 특성:")
        print(f"스펙트럼 바운드 s(A) = {growth_bound:.2f}")
        print(f"이론적 성장 vs 실제 노름:")
        for i, t in enumerate(time_points):
            theoretical = theoretical_bound[i]
            actual = actual_norms[i]
            print(f"  t = {t:3.1f}: e^{{s(A)t}} = {theoretical:8.4f}, ||T(t)|| = {actual:8.4f}")
        
        self.results['basic_semigroup'] = {
            'generator': A,
            'eigenvalues': eigenvals,
            'time_points': time_points,
            'semigroup_matrices': semigroup_matrices,
            'continuity_errors': continuity_errors,
            'growth_bound': growth_bound,
            'actual_norms': actual_norms,
            'theoretical_norms': theoretical_bound
        }
        
        return A, semigroup_matrices, growth_bound
    
    # 2. Hille-Yosida 정리 검증
    def hille_yosida_demo(self):
        """Hille-Yosida 정리의 조건 확인"""
        print("\n2. Hille-Yosida 정리 검증")
        print("-" * 40)
        
        # 수축 반군 생성자 (모든 고유값의 실부 ≤ 0)
        n = 5
        A_contraction = np.array([
            [-1, 0.2, 0, 0, 0],
            [0.1, -0.8, 0.3, 0, 0],
            [0, 0.2, -1.2, 0.1, 0],
            [0, 0, 0.4, -0.9, 0.2],
            [0, 0, 0, 0.3, -0.6]
        ])
        
        # 레솔벤트 조건 확인: ||(λI - A)^{-1}|| ≤ 1/λ for λ > 0
        lambda_values = np.logspace(-1, 1, 20)  # 0.1 to 10
        resolvent_norms = []
        theoretical_bounds = []
        
        print(f"수축 반군 생성자의 레솔벤트 조건 확인:")
        print(f"조건: ||(λI - A)^{{-1}}|| ≤ 1/λ (λ > 0)")
        
        for lam in lambda_values:
            try:
                resolvent = np.linalg.inv(lam * np.eye(n) - A_contraction)
                resolvent_norm = norm(resolvent, 2)
                theoretical_bound = 1 / lam
                
                resolvent_norms.append(resolvent_norm)
                theoretical_bounds.append(theoretical_bound)
                
                condition_satisfied = resolvent_norm <= theoretical_bound + 1e-10
                status = "✓" if condition_satisfied else "✗"
                
                if lam in [0.1, 0.5, 1.0, 5.0]:
                    print(f"  λ = {lam:4.1f}: ||R(λ)|| = {resolvent_norm:6.3f}, "
                          f"1/λ = {theoretical_bound:6.3f} {status}")
            
            except np.linalg.LinAlgError:
                print(f"  λ = {lam:4.1f}: 레솔벤트가 존재하지 않음")
        
        # Yosida 근사: T_n(t) = (I - tA/n)^{-n}
        t = 1.0
        ns = [5, 10, 20, 50, 100]
        yosida_approximations = []
        
        T_exact = expm(t * A_contraction)
        
        print(f"\nYosida 근사 T_n(t) = (I - tA/n)^{{-n}} (t = {t}):")
        for n_approx in ns:
            try:
                Tn = np.linalg.matrix_power(
                    np.linalg.inv(np.eye(n) - t * A_contraction / n_approx), 
                    n_approx
                )
                approximation_error = norm(Tn - T_exact, 'fro')
                yosida_approximations.append(Tn)
                
                print(f"  n = {n_approx:3d}: 오차 = {approximation_error:.2e}")
            
            except np.linalg.LinAlgError:
                print(f"  n = {n_approx:3d}: 근사가 발산")
        
        self.results['hille_yosida'] = {
            'generator': A_contraction,
            'lambda_values': lambda_values,
            'resolvent_norms': resolvent_norms,
            'theoretical_bounds': theoretical_bounds,
            'yosida_ns': ns,
            'yosida_approximations': yosida_approximations,
            'exact_semigroup': T_exact
        }
        
        return A_contraction, resolvent_norms, yosida_approximations
    
    # 3. Stone의 정리와 유니타리 반군
    def stone_theorem_demo(self):
        """Stone의 정리: 유니타리 반군과 자기수반 생성자"""
        print("\n3. Stone의 정리와 유니타리 반군")
        print("-" * 40)
        
        # 자기수반 생성자 (실제로는 반대칭: iA가 자기수반)
        n = 4
        # 반대칭 행렬 생성 (A = -A^T)
        antisymmetric = np.array([
            [0, 1, 0.5, 0],
            [-1, 0, 0, 0.3],
            [-0.5, 0, 0, -0.2],
            [0, -0.3, 0.2, 0]
        ])
        
        A_skew = antisymmetric
        
        # 유니타리 반군 U(t) = e^{itA} where A is self-adjoint
        # 여기서는 A가 반대칭이므로 U(t) = e^{tA}가 직교행렬
        
        time_points = np.linspace(0, 2*np.pi, 8)
        unitary_group = []
        unitarity_errors = []
        
        print(f"반대칭 생성자 A:")
        print(f"A + A^T = 0 확인: ||A + A^T|| = {norm(A_skew + A_skew.T, 'fro'):.2e}")
        
        print(f"\n유니타리군의 성질 확인:")
        for t in time_points:
            U_t = expm(t * A_skew)
            unitary_group.append(U_t)
            
            # 유니타리 조건: U^T U = I 확인
            unitarity_check = U_t.T @ U_t
            unitarity_error = norm(unitarity_check - np.eye(n), 'fro')
            unitarity_errors.append(unitarity_error)
            
            # 행렬식이 1인지 확인
            det_U = np.linalg.det(U_t)
            
            if t in [0, np.pi/2, np.pi, 3*np.pi/2]:
                print(f"  t = {t:6.3f}: ||U^T U - I|| = {unitarity_error:.2e}, "
                      f"det(U) = {det_U:.4f}")
        
        # 군 성질 확인: U(s)U(t) = U(s+t)
        s, t = np.pi/3, np.pi/4
        U_s = expm(s * A_skew)
        U_t = expm(t * A_skew)
        U_s_plus_t = expm((s + t) * A_skew)
        U_s_U_t = U_s @ U_t
        
        group_error = norm(U_s_plus_t - U_s_U_t, 'fro')
        print(f"\n군 성질 확인 U({s:.3f})U({t:.3f}) = U({s+t:.3f}):")
        print(f"오차: {group_error:.2e}")
        
        # 고유값이 단위원 위에 있는지 확인
        eigenvals_A = np.linalg.eigvals(A_skew)
        eigenvals_U = []
        
        for t in [1.0]:  # 특정 시간에서의 확인
            U_t = expm(t * A_skew)
            eigenvals_U_t = np.linalg.eigvals(U_t)
            eigenvals_U.extend(eigenvals_U_t)
        
        print(f"\n스펙트럼 분석:")
        print(f"생성자 A의 고유값 (허수): {eigenvals_A}")
        print(f"U(1)의 고유값 크기:")
        for i, ev in enumerate(eigenvals_U[:n]):  # 첫 n개만
            magnitude = abs(ev)
            print(f"  |λ_{i}| = {magnitude:.6f}")
        
        self.results['stone_theorem'] = {
            'generator': A_skew,
            'time_points': time_points,
            'unitary_group': unitary_group,
            'unitarity_errors': unitarity_errors,
            'eigenvalues_generator': eigenvals_A,
            'group_property_error': group_error
        }
        
        return A_skew, unitary_group, unitarity_errors
    
    # 4. 해석적 반군과 부문별 작용소
    def analytic_semigroup_demo(self):
        """해석적 반군의 성질과 정칙성"""
        print("\n4. 해석적 반군과 부문별 작용소")
        print("-" * 40)
        
        # 부문별 작용소 예시: -Laplacian with Dirichlet boundary conditions
        n = 20
        # 1D 이산 라플라시안 -Δ (디리클레 경계조건)
        main_diag = 2 * np.ones(n)
        off_diag = -1 * np.ones(n-1)
        minus_laplacian = diags([off_diag, main_diag, off_diag], [-1, 0, 1]).toarray()
        
        # 스케일링 (양의 고유값을 위해)
        A_sectorial = minus_laplacian
        
        eigenvals = np.linalg.eigvals(A_sectorial)
        eigenvals = np.sort(eigenvals.real)
        
        print(f"부문별 작용소 (-Δ, 이산화):")
        print(f"행렬 크기: {n}×{n}")
        print(f"최소 고유값: {eigenvals[0]:.4f}")
        print(f"최대 고유값: {eigenvals[-1]:.4f}")
        
        # 해석적 반군의 특성: 즉시 정칙화
        # ||A^k T(t)|| ≤ C_k t^{-k} e^{ωt}
        
        time_points = np.array([0.01, 0.1, 0.5, 1.0])
        powers = [0, 1, 2, 3]
        
        print(f"\n해석적 반군의 정칙성:")
        print(f"||A^k T(t)|| 의 t 의존성")
        
        regularization_data = {}
        
        for k in powers:
            norms_at_times = []
            for t in time_points:
                T_t = expm(-t * A_sectorial)  # e^{-tA}
                if k == 0:
                    norm_val = norm(T_t, 2)
                else:
                    A_k_T_t = np.linalg.matrix_power(A_sectorial, k) @ T_t
                    norm_val = norm(A_k_T_t, 2)
                
                norms_at_times.append(norm_val)
            
            regularization_data[k] = norms_at_times
            
            print(f"  k = {k}:")
            for i, t in enumerate(time_points):
                theoretical_decay = t**(-k) if k > 0 and t > 0 else 1
                actual_norm = norms_at_times[i]
                print(f"    t = {t:5.2f}: ||A^{k} T(t)|| = {actual_norm:8.4f}")
        
        # 복소 평면에서의 확장 (섹터 조건)
        # 부문별 조건: (λI - A)^{-1}이 섹터에서 유계
        angles = np.linspace(np.pi/6, np.pi - np.pi/6, 10)
        r_values = np.logspace(0, 1, 5)
        
        sectorial_condition_data = []
        
        print(f"\n부문별 조건 확인:")
        print(f"섹터 {np.pi/6:.3f} ≤ |arg(λ)| ≤ {np.pi - np.pi/6:.3f} 에서 레솔벤트 유계성")
        
        for r in [1.0, 5.0]:  # 몇 개의 r 값만
            max_norm_at_r = 0
            for angle in angles:
                lambda_complex = r * np.exp(1j * angle)
                try:
                    resolvent = np.linalg.inv(lambda_complex * np.eye(n) - A_sectorial)
                    resolvent_norm = norm(resolvent, 2)
                    max_norm_at_r = max(max_norm_at_r, resolvent_norm)
                except:
                    max_norm_at_r = np.inf
                    break
            
            bound_satisfied = max_norm_at_r <= 10 / r  # 임의의 상수 10
            status = "✓" if bound_satisfied else "✗"
            print(f"  r = {r:3.1f}: max ||(λI-A)^{{-1}}|| = {max_norm_at_r:6.3f}, "
                  f"bound = {10/r:6.3f} {status}")
        
        self.results['analytic_semigroup'] = {
            'sectorial_operator': A_sectorial,
            'eigenvalues': eigenvals,
            'time_points': time_points,
            'regularization_data': regularization_data,
            'powers': powers
        }
        
        return A_sectorial, regularization_data
    
    # 5. 발전방정식과 Duhamel 공식
    def evolution_equation_demo(self):
        """발전방정식과 Duhamel 적분공식"""
        print("\n5. 발전방정식과 Duhamel 공식")
        print("-" * 40)
        
        # 간단한 2x2 시스템
        A = np.array([[-1, 0.5], [0.2, -0.8]])
        
        # 동차 방정식: u'(t) = Au(t), u(0) = u0
        u0 = np.array([1, -0.5])
        
        # 해석적 해: u(t) = e^{tA} u0
        t_span = (0, 5)
        t_eval = np.linspace(0, 5, 51)
        
        # 수치적 해 (scipy.integrate.solve_ivp 사용)
        def system_ode(t, u):
            return A @ u
        
        sol_homogeneous = solve_ivp(system_ode, t_span, u0, t_eval=t_eval, 
                                  method='RK45', atol=1e-8, rtol=1e-8)
        
        # 해석적 해와 비교
        analytical_solutions = []
        for t in t_eval:
            u_analytical = expm(t * A) @ u0
            analytical_solutions.append(u_analytical)
        
        analytical_solutions = np.array(analytical_solutions).T
        
        # 오차 계산
        homogeneous_errors = []
        for i, t in enumerate(t_eval):
            error = norm(sol_homogeneous.y[:, i] - analytical_solutions[:, i])
            homogeneous_errors.append(error)
        
        max_error = max(homogeneous_errors)
        print(f"동차 방정식 u'(t) = Au(t):")
        print(f"수치해와 해석해의 최대 오차: {max_error:.2e}")
        
        # 비동차 방정식: u'(t) = Au(t) + f(t)
        # f(t) = [sin(t), cos(t)]^T
        def forcing_function(t):
            return np.array([np.sin(t), np.cos(t)])
        
        def nonhomogeneous_ode(t, u):
            return A @ u + forcing_function(t)
        
        sol_nonhomogeneous = solve_ivp(nonhomogeneous_ode, t_span, u0, t_eval=t_eval,
                                     method='RK45', atol=1e-8, rtol=1e-8)
        
        # Duhamel 공식: u(t) = e^{tA}u0 + ∫₀ᵗ e^{(t-s)A} f(s) ds
        def duhamel_solution(t):
            # 동차 부분
            homogeneous_part = expm(t * A) @ u0
            
            # 비동차 부분 (수치적 적분)
            def integrand(s):
                return expm((t - s) * A) @ forcing_function(s)
            
            # 벡터 함수의 적분 (성분별로)
            integral_part = np.zeros(2)
            for i in range(2):
                def integrand_component_i(s):
                    return integrand(s)[i]
                
                integral_part[i], _ = quad(integrand_component_i, 0, t, limit=100)
            
            return homogeneous_part + integral_part
        
        # Duhamel 공식과 수치해 비교 (몇 개 시점에서)
        comparison_times = [1.0, 2.0, 3.0, 4.0]
        print(f"\nDuhamel 공식 검증:")
        
        for t in comparison_times:
            idx = np.argmin(abs(t_eval - t))
            numerical_sol = sol_nonhomogeneous.y[:, idx]
            duhamel_sol = duhamel_solution(t)
            error = norm(numerical_sol - duhamel_sol)
            
            print(f"  t = {t:3.1f}: ||u_수치 - u_Duhamel|| = {error:.2e}")
        
        # 안정성 분석
        eigenvals_A = np.linalg.eigvals(A)
        spectral_bound = max(eigenvals_A.real)
        
        print(f"\n안정성 분석:")
        print(f"생성자 A의 고유값: {eigenvals_A}")
        print(f"스펙트럼 바운드 s(A) = {spectral_bound:.4f}")
        
        if spectral_bound < 0:
            print("시스템이 지수적으로 안정함")
        else:
            print("시스템이 불안정함")
        
        self.results['evolution_equation'] = {
            'generator': A,
            'initial_condition': u0,
            'time_grid': t_eval,
            'homogeneous_solution': sol_homogeneous.y,
            'nonhomogeneous_solution': sol_nonhomogeneous.y,
            'analytical_solution': analytical_solutions,
            'homogeneous_errors': homogeneous_errors,
            'eigenvalues': eigenvals_A,
            'spectral_bound': spectral_bound
        }
        
        return A, sol_homogeneous, sol_nonhomogeneous
    
    # 6. 소산 작용소와 Lumer-Phillips 정리
    def dissipative_operators_demo(self):
        """소산 작용소와 수축 반군"""
        print("\n6. 소산 작용소와 Lumer-Phillips 정리")
        print("-" * 40)
        
        # 소산 작용소 예시: 확산 작용소
        n = 10
        # 1D 확산: ∂u/∂t = ∂²u/∂x² (디리클레 경계조건)
        dx = 1.0 / (n + 1)
        
        # 이산 라플라시안 Δ
        main_diag = -2 * np.ones(n) / dx**2
        off_diag = 1 * np.ones(n-1) / dx**2
        laplacian = diags([off_diag, main_diag, off_diag], [-1, 0, 1]).toarray()
        
        A_diffusion = laplacian  # ∂u/∂t = Δu
        
        # 소산성 확인: Re⟨Ax, x⟩ ≤ 0
        eigenvals_diffusion = np.linalg.eigvals(A_diffusion)
        eigenvals_diffusion = np.sort(eigenvals_diffusion.real)
        
        print(f"확산 작용소 (이산 라플라시안):")
        print(f"그리드 점 개수: {n}")
        print(f"고유값 범위: [{eigenvals_diffusion[0]:.4f}, {eigenvals_diffusion[-1]:.4f}]")
        
        # 소산성 조건 확인: 모든 고유값이 ≤ 0
        is_dissipative = all(ev <= 1e-12 for ev in eigenvals_diffusion)
        print(f"소산성 조건 (모든 고유값 ≤ 0): {is_dissipative}")
        
        # 레솔벤트 조건 확인: Range(λI - A) = X for λ > 0
        lambda_test_values = [0.1, 1.0, 5.0, 10.0]
        
        print(f"\nLumer-Phillips 정리의 조건들:")
        for lam in lambda_test_values:
            lambda_I_minus_A = lam * np.eye(n) - A_diffusion
            
            # 조건수 확인 (잘 조건화되어 있으면 전사임을 시사)
            cond_num = np.linalg.cond(lambda_I_minus_A)
            det_val = np.linalg.det(lambda_I_minus_A)
            
            # 레솔벤트 노름
            try:
                resolvent = np.linalg.inv(lambda_I_minus_A)
                resolvent_norm = norm(resolvent, 2)
                range_full = cond_num < 1e10  # 수치적 기준
                
                print(f"  λ = {lam:4.1f}: ||R(λ)|| = {resolvent_norm:8.4f}, "
                      f"cond = {cond_num:.2e}, 전사성: {range_full}")
            
            except np.linalg.LinAlgError:
                print(f"  λ = {lam:4.1f}: 특이행렬 (레솔벤트 존재하지 않음)")
        
        # 수축 반군 생성 및 확인
        time_points = np.array([0, 0.1, 0.5, 1.0, 2.0])
        semigroup_norms = []
        
        print(f"\n수축 반군 성질:")
        for t in time_points:
            T_t = expm(t * A_diffusion)
            T_norm = norm(T_t, 2)
            semigroup_norms.append(T_norm)
            
            is_contraction = T_norm <= 1 + 1e-10
            status = "✓" if is_contraction else "✗"
            print(f"  t = {t:3.1f}: ||T(t)|| = {T_norm:.6f} ≤ 1 {status}")
        
        # 확산 방정식의 해
        # 초기조건: 가우시안
        x_grid = np.linspace(0, 1, n+2)[1:-1]  # 내부점만
        initial_condition = np.exp(-50 * (x_grid - 0.5)**2)  # 중앙 가우시안
        initial_condition = initial_condition / norm(initial_condition)  # 정규화
        
        # 시간에 따른 확산
        diffusion_solutions = []
        for t in time_points:
            if t == 0:
                u_t = initial_condition
            else:
                T_t = expm(t * A_diffusion)
                u_t = T_t @ initial_condition
            diffusion_solutions.append(u_t)
        
        # 질량 보존 확인 (수치적 적분)
        masses = []
        for sol in diffusion_solutions:
            mass = np.trapz(sol, x_grid)  # 사다리꼴 적분
            masses.append(mass)
        
        print(f"\n확산 과정에서의 질량 보존:")
        for i, (t, mass) in enumerate(zip(time_points, masses)):
            print(f"  t = {t:3.1f}: 총 질량 = {mass:.6f}")
        
        self.results['dissipative_operators'] = {
            'diffusion_operator': A_diffusion,
            'eigenvalues': eigenvals_diffusion,
            'time_points': time_points,
            'semigroup_norms': semigroup_norms,
            'grid': x_grid,
            'initial_condition': initial_condition,
            'diffusion_solutions': diffusion_solutions,
            'masses': masses
        }
        
        return A_diffusion, diffusion_solutions, masses
    
    # 7. 스펙트럼 사상 정리
    def spectral_mapping_demo(self):
        """스펙트럼 사상 정리의 구현"""
        print("\n7. 스펙트럼 사상 정리")
        print("-" * 40)
        
        # 생성자 A와 반군 T(t)의 스펙트럼 관계
        A = np.array([
            [-2, 1, 0.5],
            [0.3, -1.5, 0],
            [0, 0.4, -0.8]
        ])
        
        eigenvals_A = np.linalg.eigvals(A)
        eigenvals_A = eigenvals_A[np.argsort(eigenvals_A.real)]  # 실부 기준 정렬
        
        time_values = [0.5, 1.0, 2.0, 5.0]
        
        print(f"생성자 A의 고유값:")
        for i, ev in enumerate(eigenvals_A):
            print(f"  λ_{i} = {ev:.4f}")
        
        print(f"\n스펙트럼 사상 정리: σ(T(t)) ⊆ e^{{tσ(A)}} ∪ {{0}}")
        
        for t in time_values:
            T_t = expm(t * A)
            eigenvals_T_t = np.linalg.eigvals(T_t)
            eigenvals_T_t = eigenvals_T_t[np.argsort(np.abs(eigenvals_T_t))][::-1]
            
            # 이론적 예측: e^{tλ_i}
            theoretical_eigenvals = np.exp(t * eigenvals_A)
            
            print(f"\nt = {t:3.1f}:")
            print(f"  T(t)의 고유값 vs e^{{tλ_i}}:")
            
            for i in range(len(eigenvals_A)):
                actual = eigenvals_T_t[i]
                predicted = theoretical_eigenvals[i]
                error = abs(actual - predicted)
                
                print(f"    μ_{i} = {actual:.6f}, e^{{tλ_{i}}} = {predicted:.6f}, "
                      f"오차 = {error:.2e}")
        
        # 스펙트럼 반지름의 관계
        # r(T(t)) = e^{t·s(A)} where s(A) = max{Re λ : λ ∈ σ(A)}
        spectral_bound_A = max(eigenvals_A.real)
        
        print(f"\n스펙트럼 반지름 관계:")
        print(f"s(A) = max Re λ = {spectral_bound_A:.6f}")
        
        for t in time_values:
            T_t = expm(t * A)
            eigenvals_T_t = np.linalg.eigvals(T_t)
            spectral_radius_T_t = max(abs(ev) for ev in eigenvals_T_t)
            theoretical_radius = np.exp(t * spectral_bound_A)
            
            error = abs(spectral_radius_T_t - theoretical_radius)
            print(f"  t = {t:3.1f}: r(T(t)) = {spectral_radius_T_t:.6f}, "
                  f"e^{{ts(A)}} = {theoretical_radius:.6f}, 오차 = {error:.2e}")
        
        # 본질적 스펙트럼 (유한차원에서는 공집합)
        n = A.shape[0]
        print(f"\n본질적 스펙트럼 (유한차원):")
        print(f"σ_ess(A) = ∅ (유한차원 공간)")
        print(f"σ_ess(T(t)) = {{0}} (콤팩트 작용소)")
        
        self.results['spectral_mapping'] = {
            'generator': A,
            'generator_eigenvalues': eigenvals_A,
            'time_values': time_values,
            'spectral_bound': spectral_bound_A
        }
        
        return A, eigenvals_A, spectral_bound_A


def demonstrate_semigroup_theory():
    """반군 이론 데모"""
    print("반군 이론과 해석적 반군 데모 시작...")
    
    sg = SemigroupTheory()
    
    # 1. 기본 반군 성질
    A1, T_matrices, growth = sg.basic_semigroup_demo()
    
    # 2. Hille-Yosida 정리
    A2, resolvent_norms, yosida_approx = sg.hille_yosida_demo()
    
    # 3. Stone의 정리
    A3, unitary_group, unit_errors = sg.stone_theorem_demo()
    
    # 4. 해석적 반군
    A4, regularity_data = sg.analytic_semigroup_demo()
    
    # 5. 발전방정식
    A5, sol_homo, sol_nonhomo = sg.evolution_equation_demo()
    
    # 6. 소산 작용소
    A6, diffusion_sols, masses = sg.dissipative_operators_demo()
    
    # 7. 스펙트럼 사상
    A7, eigenvals_A, spec_bound = sg.spectral_mapping_demo()
    
    return sg


def create_visualizations():
    """반군 이론 시각화"""
    sg = demonstrate_semigroup_theory()
    
    fig, axes = plt.subplots(3, 3, figsize=(20, 16))
    fig.suptitle('반군 이론과 해석적 반군', fontsize=16, fontweight='bold')
    
    # 1. 기본 반군의 성장
    if 'basic_semigroup' in sg.results:
        basic_data = sg.results['basic_semigroup']
        t_vals = basic_data['time_points']
        actual_norms = basic_data['actual_norms']
        theoretical_norms = basic_data['theoretical_norms']
        
        axes[0, 0].semilogy(t_vals, actual_norms, 'bo-', alpha=0.8, label='실제 ||T(t)||')
        axes[0, 0].semilogy(t_vals, theoretical_norms, 'r--', alpha=0.8, label='이론적 상한')
        axes[0, 0].set_xlabel('시간 t')
        axes[0, 0].set_ylabel('노름 (로그 스케일)')
        axes[0, 0].set_title('반군의 성장')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Hille-Yosida 조건
    if 'hille_yosida' in sg.results:
        hy_data = sg.results['hille_yosida']
        lambdas = hy_data['lambda_values']
        resolvent_norms = hy_data['resolvent_norms']
        bounds = hy_data['theoretical_bounds']
        
        axes[0, 1].loglog(lambdas, resolvent_norms, 'bo-', alpha=0.7, label='||R(λ)||')
        axes[0, 1].loglog(lambdas, bounds, 'r--', alpha=0.7, label='1/λ')
        axes[0, 1].set_xlabel('λ')
        axes[0, 1].set_ylabel('레솔벤트 노름')
        axes[0, 1].set_title('Hille-Yosida 조건')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 유니타리성 오차
    if 'stone_theorem' in sg.results:
        stone_data = sg.results['stone_theorem']
        t_vals = stone_data['time_points']
        unit_errors = stone_data['unitarity_errors']
        
        axes[0, 2].semilogy(t_vals, unit_errors, 'go-', alpha=0.8)
        axes[0, 2].set_xlabel('시간 t')
        axes[0, 2].set_ylabel('유니타리성 오차 (로그)')
        axes[0, 2].set_title('Stone 정리: 유니타리 군')
        axes[0, 2].grid(True, alpha=0.3)
    
    # 4. 해석적 반군의 정칙성
    if 'analytic_semigroup' in sg.results:
        analytic_data = sg.results['analytic_semigroup']
        t_vals = analytic_data['time_points']
        reg_data = analytic_data['regularization_data']
        powers = analytic_data['powers']
        
        for k in powers:
            if k > 0:  # k=0은 너무 단조로움
                norms = reg_data[k]
                axes[1, 0].loglog(t_vals, norms, 'o-', alpha=0.8, label=f'||A^{k} T(t)||')
        
        axes[1, 0].set_xlabel('시간 t (로그)')
        axes[1, 0].set_ylabel('노름 (로그)')
        axes[1, 0].set_title('해석적 반군의 정칙성')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    # 5. 발전방정식 해
    if 'evolution_equation' in sg.results:
        evol_data = sg.results['evolution_equation']
        t_grid = evol_data['time_grid']
        homo_sol = evol_data['homogeneous_solution']
        nonhomo_sol = evol_data['nonhomogeneous_solution']
        
        axes[1, 1].plot(t_grid, homo_sol[0, :], 'b-', alpha=0.8, label='동차 u₁')
        axes[1, 1].plot(t_grid, homo_sol[1, :], 'b--', alpha=0.8, label='동차 u₂')
        axes[1, 1].plot(t_grid, nonhomo_sol[0, :], 'r-', alpha=0.8, label='비동차 u₁')
        axes[1, 1].plot(t_grid, nonhomo_sol[1, :], 'r--', alpha=0.8, label='비동차 u₂')
        axes[1, 1].set_xlabel('시간 t')
        axes[1, 1].set_ylabel('해 u(t)')
        axes[1, 1].set_title('발전방정식의 해')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    
    # 6. 확산 과정
    if 'dissipative_operators' in sg.results:
        diss_data = sg.results['dissipative_operators']
        grid = diss_data['grid']
        solutions = diss_data['diffusion_solutions']
        t_vals = diss_data['time_points']
        
        for i, t in enumerate([0, 1, 3, 4]):  # 일부만 플롯
            if i < len(solutions):
                axes[1, 2].plot(grid, solutions[i], alpha=0.8, 
                               label=f't = {t_vals[i]:.1f}')
        
        axes[1, 2].set_xlabel('위치 x')
        axes[1, 2].set_ylabel('농도 u(x,t)')
        axes[1, 2].set_title('확산 방정식')
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)
    
    # 7. 수축 반군의 노름
    if 'dissipative_operators' in sg.results:
        diss_data = sg.results['dissipative_operators']
        t_vals = diss_data['time_points']
        sg_norms = diss_data['semigroup_norms']
        
        axes[2, 0].plot(t_vals, sg_norms, 'ro-', alpha=0.8, label='||T(t)||')
        axes[2, 0].axhline(y=1, color='black', linestyle='--', alpha=0.5, label='수축 경계')
        axes[2, 0].set_xlabel('시간 t')
        axes[2, 0].set_ylabel('반군 노름')
        axes[2, 0].set_title('수축 반군 성질')
        axes[2, 0].legend()
        axes[2, 0].grid(True, alpha=0.3)
        axes[2, 0].set_ylim([0, 1.1])
    
    # 8. 질량 보존
    if 'dissipative_operators' in sg.results:
        diss_data = sg.results['dissipative_operators']
        t_vals = diss_data['time_points']
        masses = diss_data['masses']
        
        axes[2, 1].plot(t_vals, masses, 'go-', alpha=0.8)
        axes[2, 1].set_xlabel('시간 t')
        axes[2, 1].set_ylabel('총 질량')
        axes[2, 1].set_title('확산에서의 질량 보존')
        axes[2, 1].grid(True, alpha=0.3)
    
    # 9. 스펙트럼 사상
    if 'spectral_mapping' in sg.results:
        spec_data = sg.results['spectral_mapping']
        eigenvals = spec_data['generator_eigenvalues']
        
        # 생성자의 고유값을 복소평면에 플롯
        real_parts = eigenvals.real
        imag_parts = eigenvals.imag
        
        axes[2, 2].scatter(real_parts, imag_parts, c='red', s=100, alpha=0.8, 
                          label='σ(A)', zorder=5)
        axes[2, 2].axvline(x=0, color='black', alpha=0.3)
        axes[2, 2].axhline(y=0, color='black', alpha=0.3)
        axes[2, 2].set_xlabel('실부')
        axes[2, 2].set_ylabel('허부')
        axes[2, 2].set_title('생성자의 스펙트럼')
        axes[2, 2].legend()
        axes[2, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # 데모 실행
    demonstrate_semigroup_theory()
    
    # 시각화
    create_visualizations()
    
    print("\n" + "="*80)
    print("반군 이론과 해석적 반군 학습이 완료되었습니다!")
    print("="*80)