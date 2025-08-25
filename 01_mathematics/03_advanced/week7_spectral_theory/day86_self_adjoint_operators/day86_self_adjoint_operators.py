"""
Day 86: 자기수반 작용소와 스펙트럼 정리
자기수반 작용소의 성질과 스펙트럼 정리를 구현하고 시각화
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh, eigvalsh, norm
from scipy.sparse import diags
from scipy.integrate import quad
from scipy.special import legendre, hermite
import warnings
warnings.filterwarnings('ignore')

class SelfAdjointOperators:
    """자기수반 작용소와 스펙트럼 정리 클래스"""
    
    def __init__(self):
        """초기화"""
        self.results = {}
        print("=== 자기수반 작용소와 스펙트럼 정리 ===")
        print("스펙트럼 정리와 함수 계산의 구현")
        print("-" * 50)
    
    # 1. 자기수반성 검증과 스펙트럼 분해
    def spectral_decomposition_demo(self, n=5):
        """자기수반 행렬의 스펙트럼 분해 데모"""
        print("\n1. 자기수반 행렬의 스펙트럼 분해")
        print("-" * 40)
        
        # 대칭 행렬 생성
        A_rand = np.random.randn(n, n)
        A_symmetric = (A_rand + A_rand.T) / 2
        
        # 스펙트럼 분해
        eigenvals, eigenvecs = eigh(A_symmetric)
        
        # 스펙트럼 분해 재구성 확인
        A_reconstructed = eigenvecs @ np.diag(eigenvals) @ eigenvecs.T
        reconstruction_error = np.linalg.norm(A_symmetric - A_reconstructed, 'fro')
        
        # 직교성 확인
        orthogonality_check = np.linalg.norm(eigenvecs.T @ eigenvecs - np.eye(n), 'fro')
        
        print(f"원래 행렬:\n{A_symmetric}")
        print(f"고유값: {eigenvals}")
        print(f"재구성 오차: {reconstruction_error:.2e}")
        print(f"고유벡터 직교성 오차: {orthogonality_check:.2e}")
        
        # 투영 작용소들 생성
        projections = []
        for i in range(n):
            v = eigenvecs[:, i:i+1]  # 열 벡터로 유지
            P_i = v @ v.T  # 외적으로 투영 행렬 생성
            projections.append(P_i)
        
        # 스펙트럼 분해: A = Σ λᵢPᵢ
        A_spectral = sum(eigenvals[i] * projections[i] for i in range(n))
        spectral_error = np.linalg.norm(A_symmetric - A_spectral, 'fro')
        
        print(f"스펙트럼 분해 오차: {spectral_error:.2e}")
        
        self.results['spectral_decomposition'] = {
            'matrix': A_symmetric,
            'eigenvalues': eigenvals,
            'eigenvectors': eigenvecs,
            'projections': projections,
            'reconstruction_error': reconstruction_error
        }
        
        return eigenvals, eigenvecs, projections
    
    # 2. 함수 계산 (Matrix Functions)
    def matrix_functions_demo(self):
        """행렬 함수 계산 데모"""
        print("\n2. 행렬 함수 계산")
        print("-" * 40)
        
        # 3x3 대칭 행렬
        A = np.array([[2, -1, 0], 
                     [-1, 2, -1], 
                     [0, -1, 2]])
        
        # 스펙트럼 분해
        eigenvals, eigenvecs = eigh(A)
        
        # 다양한 함수들 계산
        functions = {
            'exponential': np.exp,
            'sine': np.sin,
            'cosine': np.cos,
            'square_root': lambda x: np.sqrt(np.abs(x)) * np.sign(x),
            'logarithm': lambda x: np.log(np.abs(x) + 1e-10) if np.abs(x) > 1e-10 else -10
        }
        
        matrix_functions = {}
        
        for name, func in functions.items():
            # f(A) = U f(Λ) U^T
            func_eigenvals = np.array([func(lam) if np.abs(lam) > 1e-10 else 0 
                                     for lam in eigenvals])
            func_A = eigenvecs @ np.diag(func_eigenvals) @ eigenvecs.T
            matrix_functions[name] = func_A
            
            print(f"\n{name.capitalize()} of A:")
            print(f"고유값에 함수 적용: {func_eigenvals}")
            print(f"결과 행렬 노름: {np.linalg.norm(func_A, 'fro'):.4f}")
        
        # 함수의 성질 확인: exp(A + B) ≠ exp(A)exp(B) (일반적으로)
        # 하지만 교환가능한 경우는 성립
        
        # sin²(A) + cos²(A) = I 확인
        sin_A = matrix_functions['sine']
        cos_A = matrix_functions['cosine']
        trig_identity = sin_A @ sin_A + cos_A @ cos_A
        identity_error = np.linalg.norm(trig_identity - np.eye(3), 'fro')
        
        print(f"\nsin²(A) + cos²(A) = I 확인:")
        print(f"항등식 오차: {identity_error:.2e}")
        
        self.results['matrix_functions'] = {
            'original_matrix': A,
            'eigenvalues': eigenvals,
            'matrix_functions': matrix_functions,
            'trig_identity_error': identity_error
        }
        
        return matrix_functions
    
    # 3. 변분 원리 (Variational Principles)
    def variational_principles_demo(self, n=6):
        """변분 원리와 레일리 몫 데모"""
        print("\n3. 변분 원리와 레일리 몫")
        print("-" * 40)
        
        # 대칭 삼대각 행렬 (이산 라플라시안)
        main_diag = 2 * np.ones(n)
        off_diag = -1 * np.ones(n-1)
        A = diags([off_diag, main_diag, off_diag], [-1, 0, 1]).toarray()
        
        # 정확한 고유값들
        true_eigenvals = eigvalsh(A)
        
        # 레일리 몫으로 고유값 근사
        def rayleigh_quotient(A, x):
            """레일리 몫 R(x) = x^T A x / x^T x"""
            return (x.T @ A @ x) / (x.T @ x)
        
        # 랜덤 벡터들로 레일리 몫 계산
        n_samples = 1000
        rayleigh_values = []
        
        for _ in range(n_samples):
            x = np.random.randn(n)
            x = x / np.linalg.norm(x)
            rq = rayleigh_quotient(A, x)
            rayleigh_values.append(rq)
        
        rayleigh_values = np.array(rayleigh_values)
        
        # 통계 분석
        rq_min = np.min(rayleigh_values)
        rq_max = np.max(rayleigh_values)
        
        print(f"삼대각 행렬 크기: {n}×{n}")
        print(f"정확한 최소 고유값: {true_eigenvals[0]:.6f}")
        print(f"정확한 최대 고유값: {true_eigenvals[-1]:.6f}")
        print(f"레일리 몫 최소값: {rq_min:.6f}")
        print(f"레일리 몫 최대값: {rq_max:.6f}")
        print(f"최소 고유값 오차: {abs(rq_min - true_eigenvals[0]):.6f}")
        print(f"최대 고유값 오차: {abs(rq_max - true_eigenvals[-1]):.6f}")
        
        # Power Method로 최대 고유값 근사
        def power_method(A, max_iter=100, tol=1e-6):
            """거듭제곱법으로 최대 고유값과 고유벡터 계산"""
            n = A.shape[0]
            x = np.random.randn(n)
            x = x / np.linalg.norm(x)
            
            eigenval_estimates = []
            
            for i in range(max_iter):
                x_new = A @ x
                eigenval = x.T @ x_new
                x_new = x_new / np.linalg.norm(x_new)
                
                eigenval_estimates.append(eigenval)
                
                if np.linalg.norm(x_new - x) < tol:
                    break
                    
                x = x_new
            
            return eigenval, x, eigenval_estimates
        
        max_eigenval, max_eigenvec, power_estimates = power_method(A)
        
        print(f"\nPower Method 결과:")
        print(f"추정 최대 고유값: {max_eigenval:.6f}")
        print(f"실제 최대 고유값: {true_eigenvals[-1]:.6f}")
        print(f"오차: {abs(max_eigenval - true_eigenvals[-1]):.6f}")
        print(f"반복 횟수: {len(power_estimates)}")
        
        self.results['variational_principles'] = {
            'matrix': A,
            'true_eigenvalues': true_eigenvals,
            'rayleigh_values': rayleigh_values,
            'power_method_estimates': power_estimates,
            'final_estimate': max_eigenval
        }
        
        return rayleigh_values, power_estimates
    
    # 4. 연속 스펙트럼 시뮬레이션
    def continuous_spectrum_simulation(self, n=100):
        """연속 스펙트럼의 시뮬레이션 (대형 행렬 근사)"""
        print("\n4. 연속 스펙트럼 시뮬레이션")
        print("-" * 40)
        
        # -d²/dx² + x² 작용소 (조화 진동자) 근사
        L = 10  # 구간 [-L/2, L/2]
        x = np.linspace(-L/2, L/2, n)
        dx = x[1] - x[0]
        
        # 2차 미분 근사 (유한차분)
        # -d²/dx² ≈ (-u_{i-1} + 2u_i - u_{i+1})/dx²
        second_deriv = (-1/dx**2) * diags([1, -2, 1], [-1, 0, 1], shape=(n, n))
        
        # 포텐셜: V(x) = x²
        potential = diags([x**2], [0])
        
        # 해밀토니안: H = -d²/dx² + x²
        H = -second_deriv + potential
        H_dense = H.toarray()
        
        # 고유값 계산 (처음 몇 개만)
        k = min(20, n-2)  # 계산할 고유값 개수
        eigenvals = eigvalsh(H_dense)[:k]
        
        # 조화 진동자의 이론적 고유값: (n + 1/2)ħω, ω=1이면 n + 1/2
        theoretical_eigenvals = np.arange(k) + 0.5
        
        print(f"조화 진동자 해밀토니안 근사")
        print(f"그리드 점 개수: {n}")
        print(f"구간: [{-L/2:.1f}, {L/2:.1f}]")
        print(f"계산된 처음 10개 고유값:")
        for i in range(min(10, len(eigenvals))):
            print(f"  E_{i}: {eigenvals[i]:.4f} (이론: {theoretical_eigenvals[i]:.1f})")
        
        # 고유값 간격 분석
        if len(eigenvals) > 1:
            spacings = np.diff(eigenvals[:10])  # 처음 10개의 간격
            mean_spacing = np.mean(spacings)
            print(f"\n평균 고유값 간격: {mean_spacing:.4f}")
            print(f"이론적 간격 (조화진동자): 1.0")
        
        # 스펙트럼 밀도 분석
        eigenval_density = np.histogram(eigenvals, bins=20, density=True)
        
        self.results['continuous_spectrum'] = {
            'hamiltonian': H_dense,
            'eigenvalues': eigenvals,
            'theoretical_eigenvalues': theoretical_eigenvals[:len(eigenvals)],
            'grid': x,
            'potential': x**2,
            'eigenvalue_density': eigenval_density
        }
        
        return eigenvals, theoretical_eigenvals
    
    # 5. 스펙트럼 측도 근사
    def spectral_measure_approximation(self):
        """스펙트럼 측도의 수치적 근사"""
        print("\n5. 스펙트럼 측도 근사")
        print("-" * 40)
        
        # 간단한 3x3 대칭 행렬
        A = np.array([[3, 1, 0], 
                     [1, 2, 1], 
                     [0, 1, 1]])
        
        eigenvals, eigenvecs = eigh(A)
        
        # 초기 벡터
        x0 = np.array([1, 0, 0])  # 첫 번째 기저 벡터
        
        # 스펙트럼 측도 ⟨x₀, E(λ)x₀⟩ 계산
        # E(λ) = Σᵢ χ_{(-∞,λ]}(λᵢ) |vᵢ⟩⟨vᵢ|
        
        def spectral_measure(lam):
            """스펙트럼 측도 함수"""
            measure = 0
            for i, eigenval in enumerate(eigenvals):
                if eigenval <= lam:
                    v_i = eigenvecs[:, i]
                    measure += (x0 @ v_i)**2
            return measure
        
        # λ 값들에 대해 스펙트럼 측도 계산
        lambda_values = np.linspace(eigenvals[0] - 0.5, eigenvals[-1] + 0.5, 200)
        measure_values = [spectral_measure(lam) for lam in lambda_values]
        
        # 점프의 크기들 (고유값에서의 점프)
        jumps = []
        for i, eigenval in enumerate(eigenvals):
            v_i = eigenvecs[:, i]
            jump_size = (x0 @ v_i)**2
            jumps.append((eigenval, jump_size))
        
        print(f"행렬의 고유값: {eigenvals}")
        print(f"초기 벡터: {x0}")
        print(f"스펙트럼 측도의 점프들:")
        for eigenval, jump in jumps:
            print(f"  λ = {eigenval:.4f}에서 점프 크기: {jump:.4f}")
        
        # 전체 측도가 ||x₀||² = 1인지 확인
        total_measure = sum(jump for _, jump in jumps)
        print(f"전체 측도: {total_measure:.4f} (||x₀||² = {np.linalg.norm(x0)**2:.4f})")
        
        # 이차형식 ⟨x₀, Ax₀⟩을 스펙트럼 적분으로 계산
        quadratic_form_direct = x0.T @ A @ x0
        quadratic_form_spectral = sum(eigenval * jump for eigenval, jump in jumps)
        
        print(f"이차형식 (직접): {quadratic_form_direct:.4f}")
        print(f"이차형식 (스펙트럼): {quadratic_form_spectral:.4f}")
        print(f"차이: {abs(quadratic_form_direct - quadratic_form_spectral):.2e}")
        
        self.results['spectral_measure'] = {
            'matrix': A,
            'eigenvalues': eigenvals,
            'eigenvectors': eigenvecs,
            'initial_vector': x0,
            'lambda_values': lambda_values,
            'measure_values': measure_values,
            'jumps': jumps
        }
        
        return lambda_values, measure_values, jumps
    
    # 6. 양자역학적 응용: 무한 우물
    def infinite_well_quantum_demo(self, n=50, L=1.0):
        """무한 퍼텐셜 우물에서의 양자역학적 해"""
        print("\n6. 양자역학적 응용: 무한 퍼텐셜 우물")
        print("-" * 40)
        
        # 구간 [0, L]에서 디리클레 경계조건
        x = np.linspace(0, L, n+2)[1:-1]  # 경계점 제외
        dx = L / (n + 1)
        
        # -d²/dx² 작용소 (디리클레 경계조건)
        main_diag = 2 * np.ones(n)
        off_diag = -1 * np.ones(n-1)
        H = (1/dx**2) * diags([off_diag, main_diag, off_diag], [-1, 0, 1]).toarray()
        
        # 고유값과 고유함수
        eigenvals, eigenfuncs = eigh(H)
        
        # 정규화 (수치적 적분을 위한)
        for i in range(len(eigenfuncs[0])):
            # 수치적 적분으로 정규화
            norm_sq = np.trapz(eigenfuncs[:, i]**2, x)
            eigenfuncs[:, i] /= np.sqrt(norm_sq * dx)
        
        # 이론적 고유값: (nπ/L)², n = 1, 2, 3, ...
        theoretical_eigenvals = [(n_mode * np.pi / L)**2 for n_mode in range(1, len(eigenvals)+1)]
        
        # 이론적 고유함수: √(2/L) sin(nπx/L)
        def theoretical_eigenfunction(x_val, n_mode, L):
            return np.sqrt(2/L) * np.sin(n_mode * np.pi * x_val / L)
        
        print(f"무한 퍼텐셜 우물 (길이 L = {L})")
        print(f"그리드 점 개수: {n}")
        print(f"처음 5개 에너지 준위:")
        
        for i in range(min(5, len(eigenvals))):
            numerical = eigenvals[i]
            theoretical = theoretical_eigenvals[i]
            error = abs(numerical - theoretical)
            print(f"  E_{i+1}: {numerical:.6f} (이론: {theoretical:.6f}, 오차: {error:.2e})")
        
        # 파동함수 비교 (첫 번째 몇 개)
        wavefunction_errors = []
        for i in range(min(3, len(eigenfuncs[0]))):
            theoretical_wf = np.array([theoretical_eigenfunction(x_val, i+1, L) for x_val in x])
            
            # 부호 맞추기 (고유함수는 부호까지 유일하지 않음)
            if np.dot(eigenfuncs[:, i], theoretical_wf) < 0:
                eigenfuncs[:, i] *= -1
            
            error = np.linalg.norm(eigenfuncs[:, i] - theoretical_wf)
            wavefunction_errors.append(error)
        
        print(f"\n파동함수 오차 (L² 노름):")
        for i, error in enumerate(wavefunction_errors):
            print(f"  ψ_{i+1}: {error:.4f}")
        
        self.results['infinite_well'] = {
            'hamiltonian': H,
            'grid': x,
            'eigenvalues': eigenvals,
            'theoretical_eigenvalues': theoretical_eigenvals,
            'eigenfunctions': eigenfuncs,
            'wavefunction_errors': wavefunction_errors
        }
        
        return eigenvals, eigenfuncs, x
    
    # 7. 섭동 이론 시뮬레이션
    def perturbation_theory_simulation(self):
        """자기수반 작용소의 섭동 이론"""
        print("\n7. 섭동 이론 시뮬레이션")
        print("-" * 40)
        
        # 기본 해밀토니안 H₀ (조화 진동자)
        H0 = np.array([[0.5, 0, 0],
                      [0, 1.5, 0], 
                      [0, 0, 2.5]])
        
        # 섭동 V (비대각 항)
        V = np.array([[0, 0.1, 0],
                     [0.1, 0, 0.1],
                     [0, 0.1, 0]])
        
        # 섭동 매개변수 범위
        epsilon_values = np.linspace(0, 1.0, 21)
        
        # 각 ε에 대해 H(ε) = H₀ + εV의 고유값 계산
        eigenvals_perturbed = []
        
        for eps in epsilon_values:
            H_eps = H0 + eps * V
            evals = eigvalsh(H_eps)
            eigenvals_perturbed.append(evals)
        
        eigenvals_perturbed = np.array(eigenvals_perturbed)
        
        # 1차 섭동 이론 예측
        # λₙ⁽¹⁾ = ⟨ψₙ⁽⁰⁾|V|ψₙ⁽⁰⁾⟩
        eigenvals_0, eigenvecs_0 = eigh(H0)
        
        first_order_corrections = []
        for i in range(3):
            v_n = eigenvecs_0[:, i]
            correction = v_n.T @ V @ v_n
            first_order_corrections.append(correction)
        
        # 1차 섭동 예측
        perturbation_predictions = []
        for eps in epsilon_values:
            pred = eigenvals_0 + eps * np.array(first_order_corrections)
            perturbation_predictions.append(pred)
        
        perturbation_predictions = np.array(perturbation_predictions)
        
        print(f"기본 고유값: {eigenvals_0}")
        print(f"1차 섭동 보정: {first_order_corrections}")
        
        # 정확한 해와 섭동 이론 비교
        print(f"\nε = 0.5에서의 비교:")
        idx_half = 10  # ε = 0.5에 해당
        exact = eigenvals_perturbed[idx_half]
        predicted = perturbation_predictions[idx_half]
        
        for i in range(3):
            error = abs(exact[i] - predicted[i])
            print(f"  고유값 {i+1}: 정확해 {exact[i]:.6f}, 섭동 {predicted[i]:.6f}, 오차 {error:.6f}")
        
        self.results['perturbation_theory'] = {
            'H0': H0,
            'V': V,
            'epsilon_values': epsilon_values,
            'exact_eigenvalues': eigenvals_perturbed,
            'perturbation_predictions': perturbation_predictions,
            'unperturbed_eigenvalues': eigenvals_0,
            'first_order_corrections': first_order_corrections
        }
        
        return epsilon_values, eigenvals_perturbed, perturbation_predictions

def demonstrate_self_adjoint_operators():
    """자기수반 작용소 데모"""
    print("자기수반 작용소와 스펙트럼 정리 데모 시작...")
    
    sa = SelfAdjointOperators()
    
    # 1. 스펙트럼 분해
    eigenvals, eigenvecs, projections = sa.spectral_decomposition_demo(n=4)
    
    # 2. 행렬 함수 계산
    matrix_funcs = sa.matrix_functions_demo()
    
    # 3. 변분 원리
    rayleigh_vals, power_estimates = sa.variational_principles_demo(n=8)
    
    # 4. 연속 스펙트럼 시뮬레이션
    cont_eigenvals, theoretical_vals = sa.continuous_spectrum_simulation(n=80)
    
    # 5. 스펙트럼 측도
    lambda_vals, measure_vals, jumps = sa.spectral_measure_approximation()
    
    # 6. 양자역학적 응용
    well_eigenvals, well_eigenfuncs, x_grid = sa.infinite_well_quantum_demo(n=60)
    
    # 7. 섭동 이론
    eps_vals, exact_evals, pert_predictions = sa.perturbation_theory_simulation()
    
    return sa

def create_visualizations():
    """자기수반 작용소 시각화"""
    sa = demonstrate_self_adjoint_operators()
    
    fig, axes = plt.subplots(3, 3, figsize=(20, 16))
    fig.suptitle('자기수반 작용소와 스펙트럼 정리', fontsize=16, fontweight='bold')
    
    # 1. 스펙트럼 분해 시각화
    if 'spectral_decomposition' in sa.results:
        spec_data = sa.results['spectral_decomposition']
        eigenvals = spec_data['eigenvalues']
        
        axes[0, 0].stem(range(len(eigenvals)), eigenvals, basefmt=" ")
        axes[0, 0].set_xlabel('고유값 인덱스')
        axes[0, 0].set_ylabel('고유값')
        axes[0, 0].set_title('스펙트럼 분해')
        axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 변분 원리 - 레일리 몫 분포
    if 'variational_principles' in sa.results:
        var_data = sa.results['variational_principles']
        rayleigh_vals = var_data['rayleigh_values']
        true_evals = var_data['true_eigenvalues']
        
        axes[0, 1].hist(rayleigh_vals, bins=50, alpha=0.7, density=True, 
                       label='레일리 몫 분포')
        for i, eval_val in enumerate(true_evals):
            axes[0, 1].axvline(eval_val, color='red', alpha=0.8, 
                              linestyle='--', label=f'λ_{i+1}' if i < 3 else "")
        axes[0, 1].set_xlabel('레일리 몫 값')
        axes[0, 1].set_ylabel('밀도')
        axes[0, 1].set_title('레일리 몫 분포')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Power Method 수렴
    if 'variational_principles' in sa.results:
        var_data = sa.results['variational_principles']
        power_estimates = var_data['power_method_estimates']
        true_max = var_data['true_eigenvalues'][-1]
        
        iterations = range(len(power_estimates))
        axes[0, 2].plot(iterations, power_estimates, 'bo-', alpha=0.7, 
                       label='Power Method')
        axes[0, 2].axhline(true_max, color='red', linestyle='--', 
                          label=f'실제값: {true_max:.4f}')
        axes[0, 2].set_xlabel('반복 횟수')
        axes[0, 2].set_ylabel('고유값 추정')
        axes[0, 2].set_title('Power Method 수렴')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
    
    # 4. 연속 스펙트럼 근사
    if 'continuous_spectrum' in sa.results:
        cont_data = sa.results['continuous_spectrum']
        eigenvals = cont_data['eigenvalues'][:15]  # 처음 15개
        theoretical = cont_data['theoretical_eigenvalues'][:15]
        
        indices = range(len(eigenvals))
        axes[1, 0].plot(indices, eigenvals, 'bo-', alpha=0.7, label='수치해')
        axes[1, 0].plot(indices, theoretical, 'r--', alpha=0.7, label='이론해')
        axes[1, 0].set_xlabel('양자수 n')
        axes[1, 0].set_ylabel('에너지 E_n')
        axes[1, 0].set_title('조화진동자 에너지 준위')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    # 5. 스펙트럼 측도
    if 'spectral_measure' in sa.results:
        measure_data = sa.results['spectral_measure']
        lambda_vals = measure_data['lambda_values']
        measure_vals = measure_data['measure_values']
        jumps = measure_data['jumps']
        
        axes[1, 1].plot(lambda_vals, measure_vals, 'b-', alpha=0.8, linewidth=2)
        for eigenval, jump in jumps:
            axes[1, 1].axvline(eigenval, color='red', alpha=0.6, linestyle='--')
            axes[1, 1].plot(eigenval, 0, 'ro', markersize=8*jump*10)
        axes[1, 1].set_xlabel('λ')
        axes[1, 1].set_ylabel('⟨x₀, E(λ)x₀⟩')
        axes[1, 1].set_title('스펙트럼 측도')
        axes[1, 1].grid(True, alpha=0.3)
    
    # 6. 무한 우물 파동함수
    if 'infinite_well' in sa.results:
        well_data = sa.results['infinite_well']
        x_grid = well_data['grid']
        eigenfuncs = well_data['eigenfunctions']
        
        for i in range(min(3, eigenfuncs.shape[1])):
            axes[1, 2].plot(x_grid, eigenfuncs[:, i], alpha=0.8, 
                           label=f'ψ_{i+1}')
        axes[1, 2].set_xlabel('위치 x')
        axes[1, 2].set_ylabel('파동함수')
        axes[1, 2].set_title('무한 우물 파동함수')
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)
    
    # 7. 섭동 이론
    if 'perturbation_theory' in sa.results:
        pert_data = sa.results['perturbation_theory']
        eps_vals = pert_data['epsilon_values']
        exact_evals = pert_data['exact_eigenvalues']
        pert_pred = pert_data['perturbation_predictions']
        
        for i in range(3):
            axes[2, 0].plot(eps_vals, exact_evals[:, i], 'o-', alpha=0.7, 
                           label=f'정확해 λ_{i+1}')
            axes[2, 0].plot(eps_vals, pert_pred[:, i], '--', alpha=0.7, 
                           label=f'섭동 λ_{i+1}')
        axes[2, 0].set_xlabel('섭동 강도 ε')
        axes[2, 0].set_ylabel('고유값')
        axes[2, 0].set_title('섭동 이론')
        axes[2, 0].legend()
        axes[2, 0].grid(True, alpha=0.3)
    
    # 8. 고유값 간격 분포
    if 'continuous_spectrum' in sa.results:
        cont_data = sa.results['continuous_spectrum']
        eigenvals = cont_data['eigenvalues']
        spacings = np.diff(eigenvals[:20])  # 처음 20개의 간격
        
        axes[2, 1].hist(spacings, bins=10, alpha=0.7, edgecolor='black')
        axes[2, 1].axvline(1.0, color='red', linestyle='--', 
                          label='이론값 (1.0)')
        axes[2, 1].set_xlabel('고유값 간격')
        axes[2, 1].set_ylabel('빈도')
        axes[2, 1].set_title('고유값 간격 분포')
        axes[2, 1].legend()
        axes[2, 1].grid(True, alpha=0.3)
    
    # 9. 함수 계산 시각화 (sin, cos 비교)
    if 'matrix_functions' in sa.results:
        func_data = sa.results['matrix_functions']
        A = func_data['original_matrix']
        
        # A의 고유값들
        eigenvals = np.linalg.eigvals(A)
        
        # 함수들을 고유값에 적용
        lambda_range = np.linspace(eigenvals.min()-0.5, eigenvals.max()+0.5, 100)
        sin_vals = np.sin(lambda_range)
        cos_vals = np.cos(lambda_range)
        
        axes[2, 2].plot(lambda_range, sin_vals, 'b-', alpha=0.8, label='sin(λ)')
        axes[2, 2].plot(lambda_range, cos_vals, 'r-', alpha=0.8, label='cos(λ)')
        axes[2, 2].scatter(eigenvals, np.sin(eigenvals), color='blue', s=100, 
                          zorder=5, label='sin(고유값)')
        axes[2, 2].scatter(eigenvals, np.cos(eigenvals), color='red', s=100, 
                          zorder=5, label='cos(고유값)')
        axes[2, 2].set_xlabel('λ')
        axes[2, 2].set_ylabel('함수값')
        axes[2, 2].set_title('함수 계산')
        axes[2, 2].legend()
        axes[2, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # 데모 실행
    demonstrate_self_adjoint_operators()
    
    # 시각화
    create_visualizations()
    
    print("\n" + "="*80)
    print("자기수반 작용소와 스펙트럼 정리 학습이 완료되었습니다!")
    print("="*80)