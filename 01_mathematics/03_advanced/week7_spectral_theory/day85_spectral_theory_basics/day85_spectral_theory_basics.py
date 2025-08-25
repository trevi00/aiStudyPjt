"""
Day 85: 스펙트럼 이론 기초와 선형작용소
스펙트럼 이론의 기본 개념들을 구현하고 시각화하여 이해를 돕는 프로그램
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eig, eigvals, norm, svd
from scipy.sparse import diags
from scipy.integrate import quad
import warnings
warnings.filterwarnings('ignore')

class SpectralTheoryBasics:
    """스펙트럼 이론 기초 클래스"""
    
    def __init__(self):
        """초기화"""
        self.results = {}
        print("=== 스펙트럼 이론 기초와 선형작용소 ===")
        print("기본 개념들의 구현과 시각화")
        print("-" * 50)
    
    # 1. 유한차원에서의 스펙트럼 분석
    def finite_dimensional_spectrum(self, n=5):
        """유한차원 행렬의 스펙트럼 분석"""
        print("\n1. 유한차원 행렬의 스펙트럼 분석")
        print("-" * 40)
        
        # 다양한 종류의 행렬들
        matrices = {}
        
        # 1) 대칭 행렬 (Hermitian)
        A_sym = np.random.randn(n, n)
        A_sym = (A_sym + A_sym.T) / 2
        matrices['Symmetric'] = A_sym
        
        # 2) 반대칭 행렬 (Skew-Hermitian)
        A_skew = np.random.randn(n, n)
        A_skew = (A_skew - A_skew.T) / 2
        matrices['Skew-Symmetric'] = A_skew
        
        # 3) 직교 행렬 (Orthogonal/Unitary)
        Q, _ = np.linalg.qr(np.random.randn(n, n))
        matrices['Orthogonal'] = Q
        
        # 4) 일반 행렬
        A_general = np.random.randn(n, n)
        matrices['General'] = A_general
        
        # 각 행렬의 스펙트럼 분석
        spectrum_analysis = {}
        
        for name, A in matrices.items():
            eigenvals = eigvals(A)
            
            # 스펙트럼 반지름
            spectral_radius = np.max(np.abs(eigenvals))
            
            # 행렬 노름들
            frobenius_norm = np.linalg.norm(A, 'fro')
            spectral_norm = np.linalg.norm(A, 2)
            
            # 조건수
            cond_number = np.linalg.cond(A)
            
            spectrum_analysis[name] = {
                'eigenvalues': eigenvals,
                'spectral_radius': spectral_radius,
                'frobenius_norm': frobenius_norm,
                'spectral_norm': spectral_norm,
                'condition_number': cond_number
            }
            
            print(f"\n{name} 행렬:")
            print(f"  고유값: {eigenvals}")
            print(f"  스펙트럼 반지름: {spectral_radius:.4f}")
            print(f"  스펙트럼 노름: {spectral_norm:.4f}")
            print(f"  조건수: {cond_number:.4f}")
        
        self.results['finite_spectrum'] = {
            'matrices': matrices,
            'analysis': spectrum_analysis
        }
        
        return spectrum_analysis
    
    # 2. 레솔벤트 함수 계산
    def resolvent_function(self, A, lambda_points):
        """레솔벤트 함수 R(λ, A) = (A - λI)^(-1) 계산"""
        print("\n2. 레솔벤트 함수 분석")
        print("-" * 40)
        
        n = A.shape[0]
        I = np.eye(n)
        
        resolvents = []
        resolvent_norms = []
        valid_lambdas = []
        
        for lam in lambda_points:
            try:
                # A - λI 계산
                A_lambda = A - lam * I
                
                # 역행렬이 존재하는지 확인
                det_val = np.linalg.det(A_lambda)
                
                if np.abs(det_val) > 1e-10:  # 특이행렬이 아닌 경우
                    R_lambda = np.linalg.inv(A_lambda)
                    resolvents.append(R_lambda)
                    resolvent_norms.append(np.linalg.norm(R_lambda, 2))
                    valid_lambdas.append(lam)
                
            except np.linalg.LinAlgError:
                # 특이행렬인 경우 건너뛰기
                continue
        
        valid_lambdas = np.array(valid_lambdas)
        resolvent_norms = np.array(resolvent_norms)
        
        # 스펙트럼 근처에서 레솔벤트 노름이 큰 값을 가지는지 확인
        eigenvals = eigvals(A)
        
        print(f"계산된 레솔벤트 점의 수: {len(valid_lambdas)}")
        print(f"행렬의 고유값: {eigenvals}")
        print(f"최대 레솔벤트 노름: {np.max(resolvent_norms):.4f}")
        
        self.results['resolvent'] = {
            'lambda_points': valid_lambdas,
            'resolvent_norms': resolvent_norms,
            'eigenvalues': eigenvals
        }
        
        return valid_lambdas, resolvent_norms, eigenvals
    
    # 3. 스펙트럼 반지름 검증 (Gelfand 공식)
    def gelfand_formula_verification(self, A, max_power=10):
        """겔파트 공식 r(A) = lim_{n→∞} ||A^n||^(1/n) 검증"""
        print("\n3. 겔파트 공식 검증")
        print("-" * 40)
        
        # 이론적 스펙트럼 반지름
        eigenvals = eigvals(A)
        theoretical_radius = np.max(np.abs(eigenvals))
        
        # A^n의 노름들 계산
        powers = range(1, max_power + 1)
        norms = []
        radius_estimates = []
        
        A_power = np.eye(A.shape[0])
        
        for n in powers:
            A_power = A_power @ A
            norm_n = np.linalg.norm(A_power, 2)
            norms.append(norm_n)
            radius_estimates.append(norm_n**(1/n))
        
        print(f"이론적 스펙트럼 반지름: {theoretical_radius:.6f}")
        print(f"겔파트 공식 추정값들: {radius_estimates[-5:]}")  # 마지막 5개 값
        print(f"최종 추정값: {radius_estimates[-1]:.6f}")
        print(f"오차: {abs(radius_estimates[-1] - theoretical_radius):.6f}")
        
        self.results['gelfand'] = {
            'powers': powers,
            'norms': norms,
            'radius_estimates': radius_estimates,
            'theoretical_radius': theoretical_radius
        }
        
        return powers, radius_estimates, theoretical_radius
    
    # 4. 콤팩트 작용소 시뮬레이션
    def compact_operator_simulation(self, n=50):
        """콤팩트 작용소의 스펙트럼 특성 시뮬레이션"""
        print("\n4. 콤팩트 작용소 시뮬레이션")
        print("-" * 40)
        
        # 적분 커널로부터 콤팩트 작용소 생성
        # K(x,y) = exp(-|x-y|) 형태의 커널을 이산화
        
        x = np.linspace(0, 1, n)
        dx = x[1] - x[0]
        
        # 커널 행렬 생성
        K = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                K[i, j] = np.exp(-abs(x[i] - x[j])) * dx
        
        # 고유값 계산
        eigenvals = eigvals(K)
        eigenvals = np.sort(np.abs(eigenvals))[::-1]  # 절댓값 기준 내림차순
        
        # 콤팩트 작용소의 특성 확인
        # 1) 고유값이 0으로 수렴
        # 2) 고유값들이 급속히 감소
        
        # 고유값 감소율 분석
        decay_rate = []
        for i in range(1, min(20, len(eigenvals))):
            if eigenvals[i] > 0:
                decay_rate.append(eigenvals[i-1] / eigenvals[i])
        
        print(f"생성된 콤팩트 작용소 크기: {n}×{n}")
        print(f"0이 아닌 고유값 개수: {np.sum(np.abs(eigenvals) > 1e-10)}")
        print(f"최대 고유값: {eigenvals[0]:.6f}")
        print(f"고유값 감소율 (처음 5개): {decay_rate[:5]}")
        
        self.results['compact_operator'] = {
            'kernel_matrix': K,
            'eigenvalues': eigenvals,
            'decay_rates': decay_rate,
            'grid': x
        }
        
        return eigenvals, decay_rate
    
    # 5. 미분작용소의 스펙트럼 (유한차분 근사)
    def differential_operator_spectrum(self, n=100, boundary='dirichlet'):
        """미분작용소의 스펙트럼 (유한차분 근사)"""
        print("\n5. 미분작용소 스펙트럼")
        print("-" * 40)
        
        # -d²/dx² 작용소를 [0, π] 구간에서 근사
        h = np.pi / (n + 1)
        x = np.linspace(h, np.pi - h, n)
        
        if boundary == 'dirichlet':
            # 디리클레 경계조건: u(0) = u(π) = 0
            # -u''를 유한차분으로 근사: (-u_{i-1} + 2u_i - u_{i+1})/h²
            
            main_diag = 2 * np.ones(n)
            off_diag = -1 * np.ones(n-1)
            
            L = (1/h**2) * diags([off_diag, main_diag, off_diag], 
                                [-1, 0, 1], shape=(n, n)).toarray()
            
            # 고유값 계산
            eigenvals = eigvals(L)
            eigenvals = np.sort(eigenvals)
            
            # 이론적 고유값: k² (k = 1, 2, 3, ...)
            theoretical_eigenvals = np.arange(1, n+1)**2
            
            print(f"경계조건: 디리클레")
            print(f"그리드 점 개수: {n}")
            print(f"첫 5개 수치 고유값: {eigenvals[:5]}")
            print(f"첫 5개 이론 고유값: {theoretical_eigenvals[:5]}")
            print(f"오차 (첫 5개): {np.abs(eigenvals[:5] - theoretical_eigenvals[:5])}")
            
        elif boundary == 'periodic':
            # 주기적 경계조건
            main_diag = 2 * np.ones(n)
            off_diag = -1 * np.ones(n-1)
            
            L = (1/h**2) * diags([off_diag, main_diag, off_diag], 
                                [-1, 0, 1], shape=(n, n)).toarray()
            
            # 주기적 경계조건을 위한 모서리 원소들
            L[0, -1] = -1/h**2
            L[-1, 0] = -1/h**2
            
            eigenvals = eigvals(L)
            eigenvals = np.sort(eigenvals)
            
            print(f"경계조건: 주기적")
            print(f"첫 5개 고유값: {eigenvals[:5]}")
        
        self.results['differential_operator'] = {
            'eigenvalues': eigenvals,
            'grid': x,
            'boundary_condition': boundary,
            'operator_matrix': L
        }
        
        return eigenvals, x
    
    # 6. 섭동 이론 예시
    def perturbation_theory_demo(self, epsilon_values=None):
        """간단한 섭동 이론 예시"""
        print("\n6. 섭동 이론 데모")
        print("-" * 40)
        
        if epsilon_values is None:
            epsilon_values = np.linspace(0, 0.5, 21)
        
        # 기본 행렬 A₀
        A0 = np.array([[2, 0], [0, 3]])
        
        # 섭동 A₁
        A1 = np.array([[0, 1], [1, 0]])
        
        eigenvals_perturbed = []
        
        for eps in epsilon_values:
            # A(ε) = A₀ + εA₁
            A_eps = A0 + eps * A1
            evals = eigvals(A_eps)
            evals = np.sort(evals)  # 정렬하여 연속성 확보
            eigenvals_perturbed.append(evals)
        
        eigenvals_perturbed = np.array(eigenvals_perturbed)
        
        # 1차 섭동 이론 예측
        # λ₁(ε) ≈ λ₁⁽⁰⁾ + ε⟨v₁⁽⁰⁾|A₁|v₁⁽⁰⁾⟩
        evals0, evecs0 = eig(A0)
        
        # 기본 고유값들
        lambda1_0, lambda2_0 = 2, 3
        
        # 1차 보정: ⟨v₁⁽⁰⁾|A₁|v₁⁽⁰⁾⟩ = 0 (대각선 원소가 0이므로)
        # 따라서 주요 보정은 2차부터 나타남
        
        print(f"기본 고유값: {lambda1_0}, {lambda2_0}")
        print(f"섭동 강도 범위: {epsilon_values[0]:.2f} ~ {epsilon_values[-1]:.2f}")
        print(f"ε=0.1일 때 고유값: {eigenvals_perturbed[2]}")  # ε=0.1에 해당
        print(f"ε=0.5일 때 고유값: {eigenvals_perturbed[-1]}")
        
        self.results['perturbation'] = {
            'epsilon_values': epsilon_values,
            'eigenvalues': eigenvals_perturbed,
            'unperturbed_eigenvalues': [lambda1_0, lambda2_0],
            'base_matrix': A0,
            'perturbation_matrix': A1
        }
        
        return epsilon_values, eigenvals_perturbed
    
    # 7. 수치적 레인지와 스펙트럼
    def numerical_range_demo(self, A):
        """수치적 레인지 (Numerical Range) 계산"""
        print("\n7. 수치적 레인지 분석")
        print("-" * 40)
        
        # 수치적 레인지: W(A) = {⟨Ax, x⟩ : ||x|| = 1}
        
        # 단위구 위의 점들 생성 (복소수 버전)
        n_points = 1000
        theta = np.linspace(0, 2*np.pi, n_points)
        
        numerical_range = []
        
        if np.iscomplexobj(A):
            # 복소 행렬의 경우
            for i in range(n_points):
                for j in range(n_points):
                    # 단위 벡터 생성
                    x = np.array([np.exp(1j*theta[i]), np.exp(1j*theta[j])])
                    x = x / np.linalg.norm(x)
                    
                    # ⟨Ax, x⟩ 계산
                    val = np.vdot(x, A @ x)
                    numerical_range.append(val)
        else:
            # 실수 행렬의 경우
            for i in range(n_points):
                for j in range(n_points):
                    x = np.array([np.cos(theta[i]), np.sin(theta[i])])
                    if A.shape[0] > 2:
                        # 고차원의 경우 더 많은 성분 추가
                        x = np.random.randn(A.shape[0])
                        x = x / np.linalg.norm(x)
                    
                    val = x.T @ A @ x
                    numerical_range.append(val)
        
        numerical_range = np.array(numerical_range)
        
        # 스펙트럼과 비교
        spectrum = eigvals(A)
        
        print(f"수치적 레인지의 실수부 범위: [{np.real(numerical_range).min():.4f}, {np.real(numerical_range).max():.4f}]")
        print(f"수치적 레인지의 허수부 범위: [{np.imag(numerical_range).min():.4f}, {np.imag(numerical_range).max():.4f}]")
        print(f"스펙트럼: {spectrum}")
        
        self.results['numerical_range'] = {
            'numerical_range': numerical_range,
            'spectrum': spectrum,
            'matrix': A
        }
        
        return numerical_range, spectrum

def demonstrate_spectral_theory():
    """스펙트럼 이론 기초 데모"""
    print("스펙트럼 이론 기초 데모 시작...")
    
    st = SpectralTheoryBasics()
    
    # 1. 유한차원 스펙트럼 분석
    spectrum_analysis = st.finite_dimensional_spectrum(n=4)
    
    # 2. 레솔벤트 함수 분석
    A_example = np.array([[1, 2], [0, 3]])
    lambda_points = np.linspace(-1, 5, 100)
    lambdas, res_norms, evals = st.resolvent_function(A_example, lambda_points)
    
    # 3. 겔파트 공식 검증
    A_test = np.array([[0.5, 0.2], [0.1, 0.8]])
    powers, estimates, theoretical = st.gelfand_formula_verification(A_test, max_power=15)
    
    # 4. 콤팩트 작용소 시뮬레이션
    compact_evals, decay_rates = st.compact_operator_simulation(n=30)
    
    # 5. 미분작용소 스펙트럼
    diff_evals, x_grid = st.differential_operator_spectrum(n=50)
    
    # 6. 섭동 이론
    eps_vals, perturbed_evals = st.perturbation_theory_demo()
    
    # 7. 수치적 레인지
    A_num_range = np.array([[2, 1], [1, 1]])
    num_range, spectrum = st.numerical_range_demo(A_num_range)
    
    return st

def create_visualizations():
    """스펙트럼 이론 시각화"""
    st = demonstrate_spectral_theory()
    
    fig, axes = plt.subplots(3, 3, figsize=(18, 16))
    fig.suptitle('스펙트럼 이론 기초 시각화', fontsize=16, fontweight='bold')
    
    # 1. 다양한 행렬들의 고유값 분포
    if 'finite_spectrum' in st.results:
        analysis = st.results['finite_spectrum']['analysis']
        
        for i, (name, data) in enumerate(analysis.items()):
            if i < 4:  # 처음 4개만
                evals = data['eigenvalues']
                row, col = i // 2, i % 2
                if row < 2:  # 처음 2행만 사용
                    axes[row, col].scatter(np.real(evals), np.imag(evals), 
                                         s=100, alpha=0.7, label=name)
                    axes[row, col].set_xlabel('실수부')
                    axes[row, col].set_ylabel('허수부')
                    axes[row, col].set_title(f'{name} 행렬의 고유값')
                    axes[row, col].grid(True, alpha=0.3)
                    axes[row, col].legend()
    
    # 2. 레솔벤트 노름
    if 'resolvent' in st.results:
        res_data = st.results['resolvent']
        lambdas = res_data['lambda_points']
        norms = res_data['resolvent_norms']
        evals = res_data['eigenvalues']
        
        axes[0, 2].semilogy(np.real(lambdas), norms, 'b-', alpha=0.7, label='||R(λ,A)||')
        axes[0, 2].scatter(np.real(evals), [1]*len(evals), 
                          color='red', s=100, marker='x', label='고유값')
        axes[0, 2].set_xlabel('λ (실수부)')
        axes[0, 2].set_ylabel('||R(λ,A)||')
        axes[0, 2].set_title('레솔벤트 노름')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
    
    # 3. 겔파트 공식 수렴
    if 'gelfand' in st.results:
        gelf_data = st.results['gelfand']
        powers = gelf_data['powers']
        estimates = gelf_data['radius_estimates']
        theoretical = gelf_data['theoretical_radius']
        
        axes[1, 2].plot(powers, estimates, 'bo-', alpha=0.7, label='||A^n||^(1/n)')
        axes[1, 2].axhline(y=theoretical, color='red', linestyle='--', 
                          label=f'이론값: {theoretical:.4f}')
        axes[1, 2].set_xlabel('n')
        axes[1, 2].set_ylabel('스펙트럼 반지름 추정')
        axes[1, 2].set_title('겔파트 공식 수렴')
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)
    
    # 4. 콤팩트 작용소 고유값 감소
    if 'compact_operator' in st.results:
        compact_data = st.results['compact_operator']
        evals = compact_data['eigenvalues']
        
        indices = range(1, min(21, len(evals)+1))
        axes[2, 0].semilogy(indices, np.abs(evals[:20]), 'ro-', alpha=0.7)
        axes[2, 0].set_xlabel('고유값 순서')
        axes[2, 0].set_ylabel('|고유값|')
        axes[2, 0].set_title('콤팩트 작용소 고유값 감소')
        axes[2, 0].grid(True, alpha=0.3)
    
    # 5. 미분작용소 고유값
    if 'differential_operator' in st.results:
        diff_data = st.results['differential_operator']
        evals = diff_data['eigenvalues']
        
        indices = range(1, min(21, len(evals)+1))
        theoretical = np.arange(1, 21)**2
        
        axes[2, 1].plot(indices, evals[:20], 'bo-', alpha=0.7, label='수치해')
        axes[2, 1].plot(indices, theoretical[:20], 'r--', alpha=0.7, label='이론해')
        axes[2, 1].set_xlabel('고유값 순서')
        axes[2, 1].set_ylabel('고유값')
        axes[2, 1].set_title('미분작용소 고유값')
        axes[2, 1].legend()
        axes[2, 1].grid(True, alpha=0.3)
    
    # 6. 섭동된 고유값들
    if 'perturbation' in st.results:
        pert_data = st.results['perturbation']
        eps_vals = pert_data['epsilon_values']
        evals_pert = pert_data['eigenvalues']
        
        axes[2, 2].plot(eps_vals, evals_pert[:, 0], 'b-', alpha=0.7, label='λ₁(ε)')
        axes[2, 2].plot(eps_vals, evals_pert[:, 1], 'r-', alpha=0.7, label='λ₂(ε)')
        axes[2, 2].set_xlabel('섭동 강도 ε')
        axes[2, 2].set_ylabel('고유값')
        axes[2, 2].set_title('섭동 이론')
        axes[2, 2].legend()
        axes[2, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def advanced_spectral_examples():
    """고급 스펙트럼 이론 예시들"""
    print("\n" + "="*60)
    print("고급 스펙트럼 이론 예시들")
    print("="*60)
    
    # 1. 삼대각 행렬의 스펙트럼 (이산 라플라시안)
    print("\n1. 삼대각 행렬의 스펙트럼")
    print("-" * 40)
    
    n = 20
    # 삼대각 행렬: T_{i,j} = 2δ_{i,j} - δ_{i,j+1} - δ_{i,j-1}
    main_diag = 2 * np.ones(n)
    off_diag = -1 * np.ones(n-1)
    T = diags([off_diag, main_diag, off_diag], [-1, 0, 1]).toarray()
    
    evals_T = eigvals(T)
    evals_T = np.sort(evals_T)
    
    # 이론적 고유값: 2 - 2cos(kπ/(n+1)), k=1,2,...,n
    k_values = np.arange(1, n+1)
    theoretical_evals = 2 - 2*np.cos(k_values*np.pi/(n+1))
    
    print(f"삼대각 행렬 크기: {n}×{n}")
    print(f"수치 고유값 (처음 5개): {evals_T[:5]}")
    print(f"이론 고유값 (처음 5개): {theoretical_evals[:5]}")
    print(f"최대 오차: {np.max(np.abs(evals_T - theoretical_evals)):.2e}")
    
    # 2. 순환 행렬의 스펙트럼
    print("\n2. 순환 행렬의 스펙트럼")
    print("-" * 40)
    
    # 순환 행렬 생성: 첫 번째 행이 [c₀, c₁, ..., c_{n-1}]
    n = 8
    c = np.array([2, -1, 0, 0, 0, 0, 0, -1])  # 첫 번째 행
    
    # 순환 행렬 구성
    C = np.zeros((n, n))
    for i in range(n):
        C[i, :] = np.roll(c, i)
    
    evals_C = eigvals(C)
    
    # 순환 행렬의 고유값은 DFT로 계산 가능
    # λₖ = Σⱼ cⱼ ω^{jk}, ω = exp(2πi/n)
    omega = np.exp(2j * np.pi / n)
    theoretical_evals_C = []
    for k in range(n):
        eigenval = sum(c[j] * omega**(j*k) for j in range(n))
        theoretical_evals_C.append(eigenval)
    
    theoretical_evals_C = np.array(theoretical_evals_C)
    
    print(f"순환 행렬 크기: {n}×{n}")
    print(f"수치 고유값: {evals_C}")
    print(f"DFT 고유값: {theoretical_evals_C}")
    
    # 3. 랜덤 행렬의 스펙트럼 분포
    print("\n3. 랜덤 행렬의 스펙트럼 분포")
    print("-" * 40)
    
    n = 50
    num_matrices = 100
    
    # Gaussian Orthogonal Ensemble (GOE)
    eigenval_spacings = []
    
    for _ in range(num_matrices):
        # 가우시안 랜덤 행렬 생성
        A = np.random.randn(n, n)
        A = (A + A.T) / 2  # 대칭화
        
        evals = eigvals(A)
        evals = np.sort(evals)
        
        # 인접한 고유값들 사이의 간격
        spacings = np.diff(evals)
        eigenval_spacings.extend(spacings)
    
    eigenval_spacings = np.array(eigenval_spacings)
    
    print(f"랜덤 행렬 개수: {num_matrices}")
    print(f"행렬 크기: {n}×{n}")
    print(f"고유값 간격 통계:")
    print(f"  평균: {np.mean(eigenval_spacings):.4f}")
    print(f"  표준편차: {np.std(eigenval_spacings):.4f}")
    print(f"  최소값: {np.min(eigenval_spacings):.4f}")
    print(f"  최대값: {np.max(eigenval_spacings):.4f}")

if __name__ == "__main__":
    # 기본 데모
    demonstrate_spectral_theory()
    
    # 시각화
    create_visualizations()
    
    # 고급 예시들
    advanced_spectral_examples()
    
    print("\n" + "="*80)
    print("스펙트럼 이론 기초 학습이 완료되었습니다!")
    print("="*80)