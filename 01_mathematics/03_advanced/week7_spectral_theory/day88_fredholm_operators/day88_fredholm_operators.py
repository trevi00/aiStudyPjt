"""
Day 88: Fredholm 작용소와 지수 이론
Fredholm 작용소의 성질과 지수 이론을 구현하고 시각화
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import svd, norm, solve, lstsq
from scipy.sparse import diags, eye
from scipy.integrate import quad
import warnings
warnings.filterwarnings('ignore')

class FredholmOperators:
    """Fredholm 작용소와 지수 이론 클래스"""
    
    def __init__(self):
        """초기화"""
        self.results = {}
        print("=== Fredholm 작용소와 지수 이론 ===")
        print("Fredholm 작용소, 지수, 본질적 스펙트럼의 구현")
        print("-" * 50)
    
    # 1. Fredholm 작용소의 기본 성질
    def fredholm_properties_demo(self, n=10):
        """Fredholm 작용소의 기본 성질 데모"""
        print("\n1. Fredholm 작용소의 기본 성질")
        print("-" * 40)
        
        # 유한계수 작용소 (Fredholm)
        u = np.random.randn(n, 1)
        v = np.random.randn(n, 1)
        T_finite_rank = u @ v.T  # 계수 1인 작용소
        
        # SVD를 통한 분석
        U, s, Vt = svd(T_finite_rank)
        
        print(f"유한계수 작용소 (계수 1):")
        print(f"특이값들: {s[:5]}")  # 처음 5개만 표시
        print(f"영이 아닌 특이값 개수: {np.sum(s > 1e-10)}")
        print(f"핵의 차원 (수치적): {np.sum(s <= 1e-10)}")
        print(f"치역의 차원: {np.sum(s > 1e-10)}")
        
        # Fredholm 지수 계산: ind(T) = dim(ker(T)) - codim(range(T))
        kernel_dim = np.sum(s <= 1e-10)
        range_dim = np.sum(s > 1e-10)
        codim_range = n - range_dim
        fredholm_index = kernel_dim - codim_range
        
        print(f"Fredholm 지수: {fredholm_index}")
        
        # 콤팩트 섭동 추가
        K_compact = np.random.randn(n, n) * 0.01  # 작은 콤팩트 섭동
        T_perturbed = T_finite_rank + K_compact
        
        U_p, s_p, Vt_p = svd(T_perturbed)
        kernel_dim_p = np.sum(s_p <= 1e-8)
        range_dim_p = np.sum(s_p > 1e-8)
        codim_range_p = n - range_dim_p
        fredholm_index_p = kernel_dim_p - codim_range_p
        
        print(f"\n콤팩트 섭동 후:")
        print(f"핵의 차원: {kernel_dim_p}")
        print(f"여핵의 차원: {codim_range_p}")
        print(f"Fredholm 지수: {fredholm_index_p}")
        print(f"지수 불변성 확인: {fredholm_index == fredholm_index_p}")
        
        self.results['fredholm_properties'] = {
            'original_operator': T_finite_rank,
            'perturbed_operator': T_perturbed,
            'original_singular_values': s,
            'perturbed_singular_values': s_p,
            'original_index': fredholm_index,
            'perturbed_index': fredholm_index_p
        }
        
        return T_finite_rank, fredholm_index, T_perturbed, fredholm_index_p
    
    # 2. 미분작용소의 Fredholm 지수
    def differential_operator_index(self, n=50):
        """미분작용소의 Fredholm 지수 계산"""
        print("\n2. 미분작용소의 Fredholm 지수")
        print("-" * 40)
        
        # 구간 [0, 1]에서 d/dx 작용소
        # 주기 경계조건: f(0) = f(1)
        x = np.linspace(0, 1, n+1)[:-1]  # 주기적이므로 마지막 점 제외
        dx = 1 / n
        
        # 1차 미분 작용소 (중앙차분)
        # df/dx ≈ (f_{i+1} - f_{i-1}) / (2dx)
        D = np.zeros((n, n))
        for i in range(n):
            D[i, (i+1) % n] = 1 / (2*dx)
            D[i, (i-1) % n] = -1 / (2*dx)
        
        # SVD 분석
        U, s, Vt = svd(D)
        
        print(f"1차 미분작용소 (주기 경계조건):")
        print(f"특이값들 (처음 10개): {s[:10]}")
        
        # 영공간 분석 (상수함수)
        kernel_vectors = Vt[s < 1e-10]
        print(f"핵의 차원: {len(kernel_vectors)}")
        
        # 치역 분석 (적분이 0인 함수들)
        range_codim = len(kernel_vectors)  # 자기수반이 아니므로 별도 계산 필요
        fredholm_index = len(kernel_vectors) - range_codim
        
        print(f"Fredholm 지수: {fredholm_index}")
        
        # 2차 미분작용소: -d²/dx²
        # 디리클레 경계조건: f(0) = f(1) = 0
        x_dirichlet = np.linspace(0, 1, n+2)[1:-1]  # 경계점 제외
        dx_d = 1 / (n+1)
        
        # -d²/dx² ≈ -(f_{i+1} - 2f_i + f_{i-1})/dx²
        D2 = np.zeros((n, n))
        for i in range(n):
            D2[i, i] = -2 / dx_d**2
            if i > 0:
                D2[i, i-1] = 1 / dx_d**2
            if i < n-1:
                D2[i, i+1] = 1 / dx_d**2
        
        # 고유값 분석 (D2는 자기수반)
        eigenvals = np.linalg.eigvals(D2)
        eigenvals = np.sort(eigenvals)
        
        print(f"\n2차 미분작용소 (디리클레 경계조건):")
        print(f"처음 5개 고유값: {eigenvals[:5]}")
        print(f"음의 고유값 개수: {np.sum(eigenvals < -1e-10)}")
        print(f"핵의 차원: {np.sum(np.abs(eigenvals) < 1e-10)}")
        
        # 이론적 고유값: -k²π² (k=1,2,3,...)
        theoretical_eigenvals = [-k**2 * np.pi**2 for k in range(1, 6)]
        print(f"이론적 고유값 (처음 5개): {theoretical_eigenvals}")
        
        self.results['differential_operators'] = {
            'first_derivative': D,
            'second_derivative': D2,
            'first_deriv_singular_values': s,
            'second_deriv_eigenvalues': eigenvals,
            'theoretical_eigenvalues': theoretical_eigenvals,
            'grid_periodic': x,
            'grid_dirichlet': x_dirichlet
        }
        
        return D, D2, s, eigenvals
    
    # 3. 적분방정식의 Fredholm 대안
    def fredholm_alternative_demo(self):
        """Fredholm 적분방정식의 대안 정리 데모"""
        print("\n3. Fredholm 적분방정식의 대안")
        print("-" * 40)
        
        # 적분방정식: f(x) - λ∫₀¹ k(x,t)f(t)dt = g(x)
        # 커널: k(x,t) = xy (분리가능한 커널)
        
        n = 20
        x = np.linspace(0, 1, n)
        dx = 1 / (n-1)
        
        # 적분작용소 K: (Kf)(x) = ∫₀¹ xy f(y) dy = x ∫₀¹ y f(y) dy
        K = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                K[i, j] = x[i] * x[j] * dx
        
        # 고유값 문제 K의 분석
        eigenvals, eigenvecs = np.linalg.eig(K)
        eigenvals = eigenvals.real
        eigenvecs = eigenvecs.real
        
        # 큰 고유값들만 선택 (수치 오차 제거)
        significant_idx = np.abs(eigenvals) > 1e-10
        eigenvals = eigenvals[significant_idx]
        eigenvecs = eigenvecs[:, significant_idx]
        
        print(f"적분작용소 K의 고유값: {eigenvals}")
        
        # λ값들에 대한 Fredholm 대안 테스트
        lambda_values = [0.5, 1.0, 2.0]
        if len(eigenvals) > 0:
            lambda_values.append(1.0 / eigenvals[0])  # 특이한 λ 값
        
        for lam in lambda_values:
            print(f"\nλ = {lam:.4f}에 대한 분석:")
            
            # (I - λK) 계산
            I_minus_lambda_K = np.eye(n) - lam * K
            
            # 조건수와 특이값 분석
            U, s, Vt = svd(I_minus_lambda_K)
            condition_number = s[0] / s[-1] if s[-1] > 1e-15 else np.inf
            
            print(f"  조건수: {condition_number:.2e}")
            print(f"  최소 특이값: {s[-1]:.2e}")
            print(f"  핵의 차원 (근사): {np.sum(s < 1e-10)}")
            
            # 무작위 g에 대한 해의 존재성 테스트
            g = np.random.randn(n)
            
            if s[-1] > 1e-10:  # 역행렬 존재
                f_solution = solve(I_minus_lambda_K, g)
                residual = norm(I_minus_lambda_K @ f_solution - g)
                print(f"  해의 잔차: {residual:.2e}")
            else:
                print(f"  특이 λ값: 해가 존재하지 않거나 무수히 많음")
        
        self.results['fredholm_alternative'] = {
            'kernel_matrix': K,
            'eigenvalues': eigenvals,
            'eigenvectors': eigenvecs,
            'grid': x,
            'lambda_test_values': lambda_values
        }
        
        return K, eigenvals, lambda_values
    
    # 4. 본질적 스펙트럼 계산
    def essential_spectrum_demo(self, n=30):
        """본질적 스펙트럼의 계산과 시각화"""
        print("\n4. 본질적 스펙트럼")
        print("-" * 40)
        
        # 예제: 이산 슈뢰딩거 작용소
        # H = -Δ + V(x) where Δ는 이산 라플라시안
        x = np.linspace(-5, 5, n)
        dx = 10 / (n-1)
        
        # 이산 라플라시안 -Δ
        minus_laplacian = (1/dx**2) * diags([1, -2, 1], [-1, 0, 1], shape=(n, n))
        
        # 포텐셜 V(x) = x²/(1+x²) (유계)
        V_bounded = diags([x[i]**2 / (1 + x[i]**2) for i in range(n)], [0])
        
        # 해밀토니안 H₁ = -Δ + V_bounded
        H1 = minus_laplacian + V_bounded
        H1_dense = H1.toarray()
        
        # 고유값 계산
        eigenvals_1 = np.linalg.eigvals(H1_dense)
        eigenvals_1 = np.sort(eigenvals_1.real)
        
        # 비교: 자유 라플라시안 -Δ
        H0 = minus_laplacian
        H0_dense = H0.toarray()
        eigenvals_0 = np.linalg.eigvals(H0_dense)
        eigenvals_0 = np.sort(eigenvals_0.real)
        
        print(f"자유 라플라시안의 스펙트럼 범위: [{eigenvals_0[0]:.4f}, {eigenvals_0[-1]:.4f}]")
        print(f"섭동된 해밀토니안의 스펙트럼 범위: [{eigenvals_1[0]:.4f}, {eigenvals_1[-1]:.4f}]")
        
        # 본질적 스펙트럼 근사 (Weyl의 정리에 의해 콤팩트 섭동에 불변)
        # 유계 포텐셜은 콤팩트 섭동이므로 본질적 스펙트럼은 보존됨
        essential_spectrum_approx = [eigenvals_0[0], eigenvals_0[-1]]
        
        print(f"본질적 스펙트럼 (근사): [{essential_spectrum_approx[0]:.4f}, {essential_spectrum_approx[1]:.4f}]")
        
        # 이산 스펙트럼 (본질적 스펙트럼 밖의 고립된 고유값들)
        discrete_spectrum = eigenvals_1[eigenvals_1 < essential_spectrum_approx[0] - 0.1]
        
        print(f"이산 스펙트럼 (고립된 고유값들): {len(discrete_spectrum)}개")
        if len(discrete_spectrum) > 0:
            print(f"  값들: {discrete_spectrum}")
        
        # 스펙트럼 간격 분석
        level_spacings = np.diff(eigenvals_1)
        mean_spacing = np.mean(level_spacings)
        
        print(f"평균 준위 간격: {mean_spacing:.4f}")
        
        self.results['essential_spectrum'] = {
            'hamiltonian_free': H0_dense,
            'hamiltonian_perturbed': H1_dense,
            'eigenvalues_free': eigenvals_0,
            'eigenvalues_perturbed': eigenvals_1,
            'potential': x**2 / (1 + x**2),
            'grid': x,
            'essential_spectrum': essential_spectrum_approx,
            'discrete_spectrum': discrete_spectrum,
            'level_spacings': level_spacings
        }
        
        return eigenvals_0, eigenvals_1, discrete_spectrum
    
    # 5. 지수 이론의 응용: 타원형 편미분방정식
    def elliptic_pde_index_demo(self):
        """타원형 편미분방정식에서의 지수 이론"""
        print("\n5. 타원형 편미분방정식의 지수")
        print("-" * 40)
        
        # 2D에서 라플라시안: Δu = ∂²u/∂x² + ∂²u/∂y²
        # 사각형 영역 [0,1] × [0,1]에서 디리클레 경계조건
        
        nx, ny = 15, 15
        x = np.linspace(0, 1, nx+2)[1:-1]  # 내부점만
        y = np.linspace(0, 1, ny+2)[1:-1]
        dx, dy = 1/(nx+1), 1/(ny+1)
        
        # 2D 인덱스 -> 1D 인덱스 변환
        def idx(i, j):
            return i * ny + j
        
        n_total = nx * ny
        L = np.zeros((n_total, n_total))
        
        # 5점 스텐실로 라플라시안 구성
        for i in range(nx):
            for j in range(ny):
                k = idx(i, j)
                L[k, k] = -2/dx**2 - 2/dy**2  # 중앙점
                
                # x 방향 이웃
                if i > 0:
                    L[k, idx(i-1, j)] = 1/dx**2
                if i < nx-1:
                    L[k, idx(i+1, j)] = 1/dx**2
                
                # y 방향 이웃
                if j > 0:
                    L[k, idx(i, j-1)] = 1/dy**2
                if j < ny-1:
                    L[k, idx(i, j+1)] = 1/dy**2
        
        # 고유값 계산
        eigenvals = np.linalg.eigvals(L)
        eigenvals = np.sort(eigenvals.real)
        
        # 이론적 고유값: λ_{m,n} = π²(m²/a² + n²/b²)
        # 여기서 a=b=1이므로 λ_{m,n} = π²(m² + n²)
        theoretical_eigenvals = []
        for m in range(1, 6):
            for n in range(1, 6):
                theoretical_eigenvals.append(-np.pi**2 * (m**2 + n**2))
        
        theoretical_eigenvals = sorted(theoretical_eigenvals)
        
        print(f"2D 라플라시안 (디리클레 경계조건)")
        print(f"그리드 크기: {nx} × {ny}")
        print(f"전체 자유도: {n_total}")
        print(f"처음 5개 고유값 (수치): {eigenvals[:5]}")
        print(f"처음 5개 고유값 (이론): {theoretical_eigenvals[:5]}")
        
        # Fredholm 지수 (타원형 작용소는 일반적으로 지수 0)
        # 디리클레 문제: Δu = f에서 핵과 여핵이 모두 {0}
        kernel_dim = np.sum(np.abs(eigenvals) < 1e-10)
        print(f"핵의 차원: {kernel_dim}")
        print(f"Fredholm 지수: {kernel_dim} (타원형 작용소)")
        
        # Green 함수 근사 (첫 번째 고유함수와 고유값 이용)
        if eigenvals[0] < -1e-10:
            first_eigenval = eigenvals[0]
            print(f"Green 함수의 특이성: G(x,y) ~ -1/{abs(first_eigenval):.4f} log|x-y|")
        
        self.results['elliptic_pde'] = {
            'laplacian_2d': L,
            'eigenvalues': eigenvals,
            'theoretical_eigenvalues': theoretical_eigenvals[:len(eigenvals)],
            'grid_x': x,
            'grid_y': y,
            'kernel_dimension': kernel_dim
        }
        
        return L, eigenvals, theoretical_eigenvals
    
    # 6. 스펙트럼 흐름과 연속성
    def spectral_flow_demo(self):
        """스펙트럼 흐름의 시뮬레이션"""
        print("\n6. 스펙트럼 흐름")
        print("-" * 40)
        
        # 매개변수화된 자기수반 작용소 패밀리
        # H(t) = H₀ + t*V, t ∈ [0, 1]
        
        n = 8
        # 기본 해밀토니안 (대각)
        H0 = np.diag([-2, -1, 0, 1, 2, 3, 4, 5])
        
        # 섭동 (반대각)
        V = np.zeros((n, n))
        for i in range(n-1):
            V[i, i+1] = 0.5
            V[i+1, i] = 0.5
        
        # 매개변수 t에 대한 고유값 추적
        t_values = np.linspace(0, 1, 21)
        eigenval_paths = []
        
        for t in t_values:
            H_t = H0 + t * V
            evals = np.linalg.eigvals(H_t)
            evals = np.sort(evals.real)
            eigenval_paths.append(evals)
        
        eigenval_paths = np.array(eigenval_paths)
        
        # 0을 지나는 고유값들 계산
        zero_crossings = []
        for i in range(n):
            eigenval_track = eigenval_paths[:, i]
            # 부호 변화 감지
            sign_changes = np.where(np.diff(np.sign(eigenval_track)) != 0)[0]
            for crossing_idx in sign_changes:
                t_cross = t_values[crossing_idx]
                zero_crossings.append((i, t_cross))
        
        print(f"자기수반 작용소 패밀리 H(t) = H₀ + tV")
        print(f"매개변수 범위: t ∈ [0, 1]")
        print(f"행렬 크기: {n}×{n}")
        
        print(f"\n0을 지나는 고유값들:")
        spectral_flow = 0
        for eigenval_idx, t_cross in zero_crossings:
            print(f"  고유값 {eigenval_idx}: t ≈ {t_cross:.3f}에서 0 통과")
            
            # 스펙트럼 흐름 계산 (0을 위에서 아래로 지나면 +1, 아래서 위로 지나면 -1)
            if eigenval_idx < len(eigenval_paths[0]) - 1:
                before = eigenval_paths[int(t_cross * len(t_values)), eigenval_idx]
                after_idx = min(int(t_cross * len(t_values)) + 1, len(t_values) - 1)
                after = eigenval_paths[after_idx, eigenval_idx]
                
                if before > 0 and after < 0:
                    spectral_flow += 1
                elif before < 0 and after > 0:
                    spectral_flow -= 1
        
        print(f"\n스펙트럼 흐름: {spectral_flow}")
        
        # 지수와의 관계 확인
        # 자기수반 경우: 스펙트럼 흐름 = dim(ker(H(0))⁺) - dim(ker(H(1))⁺)
        positive_evals_0 = np.sum(eigenval_paths[0] > 1e-10)
        positive_evals_1 = np.sum(eigenval_paths[-1] > 1e-10)
        
        print(f"H(0)에서 양의 고유값 개수: {positive_evals_0}")
        print(f"H(1)에서 양의 고유값 개수: {positive_evals_1}")
        print(f"차이: {positive_evals_0 - positive_evals_1}")
        
        self.results['spectral_flow'] = {
            'H0': H0,
            'V': V,
            't_values': t_values,
            'eigenvalue_paths': eigenval_paths,
            'zero_crossings': zero_crossings,
            'spectral_flow': spectral_flow
        }
        
        return t_values, eigenval_paths, spectral_flow
    
    # 7. K-이론과의 연결
    def k_theory_connection_demo(self):
        """K-이론과 Fredholm 지수의 연결"""
        print("\n7. K-이론과의 연결")
        print("-" * 40)
        
        # Bott 주기성의 간단한 예시
        # S¹에서의 벡터 다발과 Fredholm 작용소
        
        n = 16  # S¹의 이산화
        theta = np.linspace(0, 2*np.pi, n+1)[:-1]  # 주기적
        
        # 복소 선형 번들의 연결 1-형식
        # A(θ) = i * m * dθ (정수 m은 권선수)
        m = 2  # 권선수
        
        # 공변 도함수 ∇ = d + iA
        # 이산화: (∇f)ⱼ = (fⱼ₊₁ - fⱼ)/dθ + im*fⱼ
        dtheta = 2*np.pi / n
        
        covariant_deriv = np.zeros((n, n), dtype=complex)
        for j in range(n):
            covariant_deriv[j, j] = 1j * m  # 연결 항
            covariant_deriv[j, (j+1) % n] = 1 / dtheta  # 도함수
            covariant_deriv[j, j] -= 1 / dtheta
        
        # Fredholm 지수 계산 (Atiyah-Singer)
        # 1차원 복소 다발에서: ind(∇) = -∫(curvature)/2π = -m
        
        print(f"S¹ 위의 복소 선형 번들")
        print(f"권선수 m = {m}")
        print(f"예상 Fredholm 지수: {-m}")
        
        # 수치적 계산
        eigenvals = np.linalg.eigvals(covariant_deriv)
        
        # 영에 가까운 고유값들 찾기
        small_eigenvals = eigenvals[np.abs(eigenvals) < 1e-10]
        kernel_dim = len(small_eigenvals)
        
        print(f"수치적 핵의 차원: {kernel_dim}")
        
        # 수반 작용소 (복소 켤레 전치)
        covariant_deriv_adj = covariant_deriv.conj().T
        eigenvals_adj = np.linalg.eigvals(covariant_deriv_adj)
        small_eigenvals_adj = eigenvals_adj[np.abs(eigenvals_adj) < 1e-10]
        cokernel_dim = len(small_eigenvals_adj)
        
        numerical_index = kernel_dim - cokernel_dim
        print(f"수치적 Fredholm 지수: {numerical_index}")
        
        # 여러 권선수에 대한 계산
        winding_numbers = range(-3, 4)
        indices = []
        
        for m_test in winding_numbers:
            # 새로운 공변 도함수
            covar_test = np.zeros((n, n), dtype=complex)
            for j in range(n):
                covar_test[j, j] = 1j * m_test
                covar_test[j, (j+1) % n] = 1 / dtheta
                covar_test[j, j] -= 1 / dtheta
            
            # 핵과 여핵 계산
            evals = np.linalg.eigvals(covar_test)
            evals_adj = np.linalg.eigvals(covar_test.conj().T)
            
            ker_dim = np.sum(np.abs(evals) < 1e-8)
            coker_dim = np.sum(np.abs(evals_adj) < 1e-8)
            index = ker_dim - coker_dim
            
            indices.append(index)
        
        print(f"\n권선수와 Fredholm 지수의 관계:")
        for m_val, idx in zip(winding_numbers, indices):
            theoretical_idx = -m_val
            print(f"  m = {m_val:2d}: 지수 = {idx:2d} (이론: {theoretical_idx:2d})")
        
        self.results['k_theory'] = {
            'winding_numbers': winding_numbers,
            'fredholm_indices': indices,
            'theta_grid': theta,
            'covariant_derivative': covariant_deriv
        }
        
        return winding_numbers, indices
    
    # 8. Fredholm 결정자
    def fredholm_determinant_demo(self):
        """Fredholm 결정자의 계산"""
        print("\n8. Fredholm 결정자")
        print("-" * 40)
        
        # 추적 클래스 작용소 T = I + K (K는 trace class)
        n = 6
        
        # trace class 작용소 K 구성 (특이값이 빠르게 감소)
        singular_vals = np.array([0.5, 0.2, 0.1, 0.05, 0.01, 0.005])
        U = np.random.randn(n, n)
        U, _ = np.linalg.qr(U)  # 직교행렬
        V = np.random.randn(n, n)  
        V, _ = np.linalg.qr(V)  # 직교행렬
        
        K = U @ np.diag(singular_vals) @ V.T
        
        # Fredholm 결정자 det(I + K)
        I_plus_K = np.eye(n) + K
        fredholm_det = np.linalg.det(I_plus_K)
        
        # 고유값을 통한 계산: det(I + K) = ∏(1 + λᵢ)
        eigenvals_K = np.linalg.eigvals(K)
        det_via_eigenvals = np.prod(1 + eigenvals_K)
        
        print(f"trace class 작용소 K:")
        print(f"특이값: {singular_vals}")
        print(f"추적: {np.trace(K):.6f}")
        print(f"Hilbert-Schmidt 노름: {np.linalg.norm(K, 'fro'):.6f}")
        
        print(f"\nFredholm 결정자:")
        print(f"det(I + K) = {fredholm_det:.6f}")
        print(f"∏(1 + λᵢ) = {det_via_eigenvals:.6f}")
        print(f"차이: {abs(fredholm_det - det_via_eigenvals):.2e}")
        
        # 지수와의 관계: d/dt log det(I + tK)|_{t=0} = tr(K)
        trace_K = np.trace(K)
        
        # 수치 미분으로 확인
        dt = 1e-6
        det_t = np.linalg.det(np.eye(n) + dt * K)
        det_0 = np.linalg.det(np.eye(n))
        numerical_derivative = (det_t - det_0) / dt
        
        print(f"\n지수와의 관계:")
        print(f"tr(K) = {trace_K:.6f}")
        print(f"d/dt log det(I + tK)|_{t=0} ≈ {numerical_derivative:.6f}")
        print(f"차이: {abs(trace_K - numerical_derivative):.2e}")
        
        # 정규화된 Fredholm 결정자 (regularized)
        # det_ζ(I + K) = det(I + K) exp(-tr(K))
        regularized_det = fredholm_det * np.exp(-trace_K)
        
        print(f"\n정규화된 Fredholm 결정자:")
        print(f"det_ζ(I + K) = {regularized_det:.6f}")
        
        self.results['fredholm_determinant'] = {
            'trace_class_operator': K,
            'singular_values': singular_vals,
            'eigenvalues': eigenvals_K,
            'fredholm_determinant': fredholm_det,
            'trace': trace_K,
            'regularized_determinant': regularized_det
        }
        
        return K, fredholm_det, trace_K


def demonstrate_fredholm_operators():
    """Fredholm 작용소 데모"""
    print("Fredholm 작용소와 지수 이론 데모 시작...")
    
    fo = FredholmOperators()
    
    # 1. Fredholm 작용소 기본 성질
    T_orig, idx_orig, T_pert, idx_pert = fo.fredholm_properties_demo(n=8)
    
    # 2. 미분작용소의 지수
    D1, D2, s_vals, eigenvals = fo.differential_operator_index(n=40)
    
    # 3. Fredholm 대안
    K_integral, K_eigenvals, lambda_tests = fo.fredholm_alternative_demo()
    
    # 4. 본질적 스펙트럼
    spec_free, spec_pert, disc_spec = fo.essential_spectrum_demo(n=25)
    
    # 5. 타원형 PDE 지수
    L_2d, L_eigenvals, L_theoretical = fo.elliptic_pde_index_demo()
    
    # 6. 스펙트럼 흐름
    t_vals, eigenval_paths, flow = fo.spectral_flow_demo()
    
    # 7. K-이론 연결
    windings, f_indices = fo.k_theory_connection_demo()
    
    # 8. Fredholm 결정자
    K_trace, f_det, trace_val = fo.fredholm_determinant_demo()
    
    return fo


def create_visualizations():
    """Fredholm 작용소 시각화"""
    fo = demonstrate_fredholm_operators()
    
    fig, axes = plt.subplots(3, 3, figsize=(20, 16))
    fig.suptitle('Fredholm 작용소와 지수 이론', fontsize=16, fontweight='bold')
    
    # 1. Fredholm 작용소의 특이값 분해
    if 'fredholm_properties' in fo.results:
        fred_data = fo.results['fredholm_properties']
        s_orig = fred_data['original_singular_values']
        s_pert = fred_data['perturbed_singular_values']
        
        indices = range(len(s_orig))
        axes[0, 0].semilogy(indices, s_orig, 'bo-', alpha=0.7, label='원본')
        axes[0, 0].semilogy(indices, s_pert, 'ro-', alpha=0.7, label='섭동 후')
        axes[0, 0].set_xlabel('특이값 인덱스')
        axes[0, 0].set_ylabel('특이값 (로그 스케일)')
        axes[0, 0].set_title('Fredholm 작용소의 특이값')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 미분작용소 고유값
    if 'differential_operators' in fo.results:
        diff_data = fo.results['differential_operators']
        eigenvals = diff_data['second_deriv_eigenvalues'][:15]  # 처음 15개
        theoretical = diff_data['theoretical_eigenvalues'][:15]
        
        indices = range(len(eigenvals))
        axes[0, 1].plot(indices, eigenvals, 'bo-', alpha=0.7, label='수치해')
        axes[0, 1].plot(indices, theoretical, 'r--', alpha=0.7, label='이론해')
        axes[0, 1].set_xlabel('모드 번호')
        axes[0, 1].set_ylabel('고유값')
        axes[0, 1].set_title('2차 미분작용소 고유값')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 본질적 스펙트럼 vs 이산 스펙트럼
    if 'essential_spectrum' in fo.results:
        ess_data = fo.results['essential_spectrum']
        evals_free = ess_data['eigenvalues_free']
        evals_pert = ess_data['eigenvalues_perturbed']
        
        axes[0, 2].hist(evals_free, bins=20, alpha=0.5, label='자유 해밀토니안', density=True)
        axes[0, 2].hist(evals_pert, bins=20, alpha=0.5, label='섭동된 해밀토니안', density=True)
        axes[0, 2].set_xlabel('고유값')
        axes[0, 2].set_ylabel('밀도')
        axes[0, 2].set_title('본질적 스펙트럼')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
    
    # 4. 스펙트럼 흐름
    if 'spectral_flow' in fo.results:
        flow_data = fo.results['spectral_flow']
        t_vals = flow_data['t_values']
        eigenval_paths = flow_data['eigenvalue_paths']
        
        for i in range(eigenval_paths.shape[1]):
            axes[1, 0].plot(t_vals, eigenval_paths[:, i], alpha=0.8)
        
        axes[1, 0].axhline(0, color='red', linestyle='--', alpha=0.8, linewidth=2)
        axes[1, 0].set_xlabel('매개변수 t')
        axes[1, 0].set_ylabel('고유값')
        axes[1, 0].set_title('스펙트럼 흐름')
        axes[1, 0].grid(True, alpha=0.3)
    
    # 5. K-이론 연결 (권선수 vs 지수)
    if 'k_theory' in fo.results:
        k_data = fo.results['k_theory']
        windings = k_data['winding_numbers']
        indices = k_data['fredholm_indices']
        theoretical = [-w for w in windings]  # 이론적 지수
        
        axes[1, 1].plot(windings, indices, 'bo-', alpha=0.8, label='수치 계산')
        axes[1, 1].plot(windings, theoretical, 'r--', alpha=0.8, label='이론값')
        axes[1, 1].set_xlabel('권선수 m')
        axes[1, 1].set_ylabel('Fredholm 지수')
        axes[1, 1].set_title('K-이론: 권선수와 지수')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    
    # 6. 적분작용소 고유값
    if 'fredholm_alternative' in fo.results:
        alt_data = fo.results['fredholm_alternative']
        K_matrix = alt_data['kernel_matrix']
        eigenvals = alt_data['eigenvalues']
        
        if len(eigenvals) > 0:
            indices = range(len(eigenvals))
            axes[1, 2].stem(indices, eigenvals, basefmt=" ")
            axes[1, 2].set_xlabel('고유값 인덱스')
            axes[1, 2].set_ylabel('고유값')
            axes[1, 2].set_title('적분작용소 K의 고유값')
            axes[1, 2].grid(True, alpha=0.3)
    
    # 7. 2D 라플라시안 고유값 비교
    if 'elliptic_pde' in fo.results:
        elliptic_data = fo.results['elliptic_pde']
        numerical = elliptic_data['eigenvalues'][:20]
        theoretical = elliptic_data['theoretical_eigenvalues'][:20]
        
        axes[2, 0].plot(numerical, 'bo-', alpha=0.7, label='수치해')
        axes[2, 0].plot(theoretical, 'r--', alpha=0.7, label='이론해')
        axes[2, 0].set_xlabel('모드 인덱스')
        axes[2, 0].set_ylabel('고유값')
        axes[2, 0].set_title('2D 라플라시안 고유값')
        axes[2, 0].legend()
        axes[2, 0].grid(True, alpha=0.3)
    
    # 8. Fredholm 결정자 특이값
    if 'fredholm_determinant' in fo.results:
        det_data = fo.results['fredholm_determinant']
        singular_vals = det_data['singular_values']
        
        axes[2, 1].semilogy(range(len(singular_vals)), singular_vals, 'go-', alpha=0.8)
        axes[2, 1].set_xlabel('인덱스')
        axes[2, 1].set_ylabel('특이값 (로그 스케일)')
        axes[2, 1].set_title('Trace Class 작용소의 특이값')
        axes[2, 1].grid(True, alpha=0.3)
    
    # 9. 본질적 스펙트럼의 준위 간격 분포
    if 'essential_spectrum' in fo.results:
        ess_data = fo.results['essential_spectrum']
        spacings = ess_data['level_spacings']
        
        axes[2, 2].hist(spacings, bins=15, alpha=0.7, edgecolor='black')
        axes[2, 2].set_xlabel('고유값 간격')
        axes[2, 2].set_ylabel('빈도')
        axes[2, 2].set_title('준위 간격 분포')
        axes[2, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # 데모 실행
    demonstrate_fredholm_operators()
    
    # 시각화
    create_visualizations()
    
    print("\n" + "="*80)
    print("Fredholm 작용소와 지수 이론 학습이 완료되었습니다!")
    print("="*80)