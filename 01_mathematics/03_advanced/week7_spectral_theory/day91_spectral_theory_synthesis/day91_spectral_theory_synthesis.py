"""
Day 91: Week 7 종합과 스펙트럼 이론 전망
Week 7에서 다룬 모든 스펙트럼 이론 내용의 종합적 분석과 시각화
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh, eigvals, svd, norm, expm
from scipy.sparse import diags
from scipy.special import factorial
import warnings
warnings.filterwarnings('ignore')

class SpectralTheorySynthesis:
    """Week 7 스펙트럼 이론 종합 분석 클래스"""
    
    def __init__(self):
        """초기화"""
        self.results = {}
        print("=== Week 7 스펙트럼 이론 종합 ===")
        print("스펙트럼 이론의 통합적 이해와 미래 전망")
        print("-" * 50)
    
    # 1. 스펙트럼 이론의 핵심 개념들 비교
    def spectral_concepts_comparison(self):
        """스펙트럼 이론의 핵심 개념들 비교 분석"""
        print("\n1. 스펙트럼 이론 핵심 개념 비교")
        print("-" * 40)
        
        # 다양한 행렬 유형들의 스펙트럼 비교
        n = 6
        
        # 1) 일반 행렬 (복소 고유값)
        A_general = np.random.randn(n, n)
        eigenvals_general = eigvals(A_general)
        
        # 2) 대칭 행렬 (실 고유값)
        A_symmetric = np.random.randn(n, n)
        A_symmetric = (A_symmetric + A_symmetric.T) / 2
        eigenvals_symmetric = eigvals(A_symmetric)
        
        # 3) 반대칭 행렬 (순허수 고유값)
        A_antisymmetric = np.random.randn(n, n)
        A_antisymmetric = (A_antisymmetric - A_antisymmetric.T) / 2
        eigenvals_antisymmetric = eigvals(A_antisymmetric)
        
        # 4) 유니타리 행렬 (단위원 위 고유값)
        Q, _ = np.linalg.qr(np.random.randn(n, n))
        eigenvals_unitary = eigvals(Q)
        
        # 5) 양정치 행렬 (양의 실 고유값)
        A_temp = np.random.randn(n, n)
        A_positive = A_temp.T @ A_temp + np.eye(n)
        eigenvals_positive = eigvals(A_positive)
        
        print("행렬 유형별 스펙트럼 특성:")
        print(f"일반 행렬 - 스펙트럼 반지름: {max(abs(eigenvals_general)):.4f}")
        print(f"대칭 행렬 - 모든 고유값 실수: {all(abs(ev.imag) < 1e-12 for ev in eigenvals_symmetric)}")
        print(f"반대칭 행렬 - 순허수 확인: {all(abs(ev.real) < 1e-12 for ev in eigenvals_antisymmetric)}")
        print(f"유니타리 행렬 - 단위원 위: {all(abs(abs(ev) - 1) < 1e-12 for ev in eigenvals_unitary)}")
        print(f"양정치 행렬 - 최소 고유값: {min(eigenvals_positive.real):.4f}")
        
        # 스펙트럼 정리의 각기 다른 형태들
        print(f"\n스펙트럼 정리의 형태들:")
        
        # 자기수반 작용소: 실 스펙트럼
        evals_sym, evecs_sym = eigh(A_symmetric)
        reconstruction_symmetric = evecs_sym @ np.diag(evals_sym) @ evecs_sym.T
        error_symmetric = norm(A_symmetric - reconstruction_symmetric, 'fro')
        print(f"대칭 행렬 재구성 오차: {error_symmetric:.2e}")
        
        # 정규 행렬 (일반적인 대각화)
        A_normal = A_symmetric + 1j * A_antisymmetric
        evals_normal, evecs_normal = np.linalg.eig(A_normal)
        reconstruction_normal = evecs_normal @ np.diag(evals_normal) @ evecs_normal.conj().T
        error_normal = norm(A_normal - reconstruction_normal, 'fro')
        print(f"정규 행렬 재구성 오차: {error_normal:.2e}")
        
        self.results['spectral_concepts'] = {
            'general_eigenvals': eigenvals_general,
            'symmetric_eigenvals': eigenvals_symmetric,
            'antisymmetric_eigenvals': eigenvals_antisymmetric,
            'unitary_eigenvals': eigenvals_unitary,
            'positive_eigenvals': eigenvals_positive,
            'reconstruction_errors': {
                'symmetric': error_symmetric,
                'normal': error_normal
            }
        }
        
        return eigenvals_general, eigenvals_symmetric, eigenvals_unitary
    
    # 2. 콤팩트성과 Fredholm 성질의 비교
    def compactness_fredholm_analysis(self):
        """콤팩트 작용소와 Fredholm 작용소의 비교 분석"""
        print("\n2. 콤팩트성 vs Fredholm 성질")
        print("-" * 40)
        
        n = 20
        
        # 콤팩트 작용소: 특이값이 빠르게 감소
        singular_values_compact = 1.0 / np.arange(1, n+1)**2  # 1/k² 감소
        U = np.random.randn(n, n)
        V = np.random.randn(n, n)
        U, _ = np.linalg.qr(U)
        V, _ = np.linalg.qr(V)
        
        K_compact = U @ np.diag(singular_values_compact) @ V.T
        
        # Fredholm 작용소: I + 콤팩트
        F_fredholm = np.eye(n) + 0.1 * K_compact
        
        # 특이값 분석
        _, s_compact, _ = svd(K_compact)
        _, s_fredholm, _ = svd(F_fredholm)
        
        print("콤팩트 작용소 K:")
        print(f"  특이값 감소율: {s_compact[:5]}")
        print(f"  rank(K): {np.sum(s_compact > 1e-10)}")
        print(f"  ||K||: {s_compact[0]:.4f}")
        
        print("\nFredholm 작용소 F = I + 0.1K:")
        print(f"  특이값: {s_fredholm[:5]}")
        print(f"  최소 특이값: {s_fredholm[-1]:.6f}")
        print(f"  조건수: {s_fredholm[0]/s_fredholm[-1]:.2e}")
        
        # Fredholm 지수 계산 (유한차원에서는 0)
        kernel_dim_K = np.sum(s_compact < 1e-12)
        kernel_dim_F = np.sum(s_fredholm < 1e-12)
        
        fredholm_index_K = kernel_dim_K - (n - np.sum(s_compact > 1e-12))
        fredholm_index_F = kernel_dim_F - (n - np.sum(s_fredholm > 1e-12))
        
        print(f"\nFredholm 지수:")
        print(f"  ind(K): {fredholm_index_K}")
        print(f"  ind(F): {fredholm_index_F}")
        
        # 콤팩트 섭동에 대한 본질적 스펙트럼의 불변성
        A_base = np.diag(np.linspace(-2, 2, n))  # 기본 대각 작용소
        A_perturbed = A_base + 0.5 * K_compact   # 콤팩트 섭동
        
        evals_base = np.diag(A_base)
        evals_perturbed = eigvals(A_perturbed)
        evals_perturbed = np.sort(evals_perturbed.real)
        
        print(f"\n본질적 스펙트럼의 불변성:")
        print(f"  기본 스펙트럼 범위: [{evals_base[0]:.3f}, {evals_base[-1]:.3f}]")
        print(f"  섭동된 스펙트럼 범위: [{evals_perturbed[0]:.3f}, {evals_perturbed[-1]:.3f}]")
        
        # Weyl의 정리: 본질적 스펙트럼은 콤팩트 섭동에 불변
        essential_spectrum_shift = abs(evals_perturbed[-1] - evals_base[-1])
        print(f"  본질적 스펙트럼 이동: {essential_spectrum_shift:.4f}")
        
        self.results['compactness_fredholm'] = {
            'compact_operator': K_compact,
            'fredholm_operator': F_fredholm,
            'singular_values_compact': s_compact,
            'singular_values_fredholm': s_fredholm,
            'base_spectrum': evals_base,
            'perturbed_spectrum': evals_perturbed,
            'essential_spectrum_shift': essential_spectrum_shift
        }
        
        return s_compact, s_fredholm, evals_base, evals_perturbed
    
    # 3. 반군과 스펙트럼 사상의 종합
    def semigroup_spectral_mapping_synthesis(self):
        """반군 이론과 스펙트럼 사상 정리의 종합"""
        print("\n3. 반군과 스펙트럼 사상 종합")
        print("-" * 40)
        
        # 생성자 A의 다양한 형태
        generators = {}
        
        # 1) 안정한 생성자 (모든 고유값의 실부 < 0)
        A_stable = np.array([
            [-1, 0.2, 0],
            [0.1, -1.5, 0.3],
            [0, 0.2, -0.8]
        ])
        
        # 2) 임계 안정한 생성자 (하나의 고유값이 0)
        A_marginal = np.array([
            [0, 1, 0],
            [0, 0, 1],
            [0, -1, -1]
        ])
        
        # 3) 보존 생성자 (반대칭, 유니타리 반군 생성)
        A_conservative = np.array([
            [0, 1, 0],
            [-1, 0, 0.5],
            [0, -0.5, 0]
        ])
        
        generators = {
            'stable': A_stable,
            'marginal': A_marginal, 
            'conservative': A_conservative
        }
        
        print("생성자들의 스펙트럼 분석:")
        
        for name, A in generators.items():
            eigenvals_A = eigvals(A)
            spectral_bound = max(eigenvals_A.real)
            
            print(f"\n{name.capitalize()} 생성자:")
            print(f"  고유값: {eigenvals_A}")
            print(f"  스펙트럼 바운드 s(A): {spectral_bound:.4f}")
            
            # 반군의 시간별 노름 계산
            time_points = np.array([0, 0.5, 1.0, 2.0, 5.0])
            semigroup_norms = []
            theoretical_bounds = []
            
            for t in time_points:
                T_t = expm(t * A)
                norm_T_t = norm(T_t, 2)
                theoretical_bound = np.exp(spectral_bound * t)
                
                semigroup_norms.append(norm_T_t)
                theoretical_bounds.append(theoretical_bound)
            
            print(f"  반군 노름 vs 이론적 바운드:")
            for i, t in enumerate(time_points):
                print(f"    t={t:3.1f}: ||T(t)||={semigroup_norms[i]:.4f}, "
                      f"e^{{s(A)t}}={theoretical_bounds[i]:.4f}")
            
            # 스펙트럼 사상 확인: σ(T(t)) ⊆ e^{tσ(A)}
            t_test = 1.0
            T_test = expm(t_test * A)
            eigenvals_T = eigvals(T_test)
            predicted_eigenvals = np.exp(t_test * eigenvals_A)
            
            print(f"  스펙트럼 사상 (t={t_test}):")
            print(f"    σ(T(t)): {eigenvals_T}")
            print(f"    e^{{tσ(A)}}: {predicted_eigenvals}")
        
        # 반군의 장기 거동 분석
        print(f"\n장기 거동 분석:")
        t_long = np.linspace(0, 10, 100)
        
        for name, A in generators.items():
            spectral_bound = max(eigvals(A).real)
            
            if spectral_bound < -1e-10:
                behavior = "지수적 감쇠"
            elif abs(spectral_bound) < 1e-10:
                behavior = "임계적/정상상태"  
            else:
                behavior = "지수적 발산"
            
            print(f"  {name}: {behavior} (s(A) = {spectral_bound:.4f})")
        
        self.results['semigroup_spectral'] = {
            'generators': generators,
            'time_evolution': {
                name: [expm(t * A) for t in time_points] 
                for name, A in generators.items()
            },
            'spectral_bounds': {
                name: max(eigvals(A).real) 
                for name, A in generators.items()
            }
        }
        
        return generators, time_points
    
    # 4. 양자역학적 스펙트럼의 특별한 성질들
    def quantum_spectral_properties(self):
        """양자역학에서 나타나는 특별한 스펙트럼 성질들"""
        print("\n4. 양자역학적 스펙트럼 성질")
        print("-" * 40)
        
        # Pauli 행렬들과 그들의 조합
        sigma_x = np.array([[0, 1], [1, 0]])
        sigma_y = np.array([[0, -1j], [1j, 0]])
        sigma_z = np.array([[1, 0], [0, -1]])
        
        pauli_matrices = {'x': sigma_x, 'y': sigma_y, 'z': sigma_z}
        
        print("Pauli 행렬들의 스펙트럼 성질:")
        for name, sigma in pauli_matrices.items():
            eigenvals = eigvals(sigma).real
            print(f"  σ_{name}: 고유값 = {eigenvals}, 노름 = {norm(sigma, 2):.1f}")
        
        # 교환자와 반교환자 관계
        print(f"\nPauli 행렬들의 대수적 관계:")
        
        # 교환자 [σᵢ, σⱼ] = 2iεᵢⱼₖσₖ
        commutator_xy = sigma_x @ sigma_y - sigma_y @ sigma_x
        expected_commutator = 2j * sigma_z
        print(f"[σₓ, σᵧ] = 2iσᵤ 확인: {np.allclose(commutator_xy, expected_commutator)}")
        
        # 반교환자 {σᵢ, σⱼ} = 2δᵢⱼI
        anticommutator_xx = sigma_x @ sigma_x + sigma_x @ sigma_x
        expected_anticommutator = 4 * np.eye(2)
        print(f"{{σₓ, σₓ}} = 4I 확인: {np.allclose(anticommutator_xx, expected_anticommutator)}")
        
        # 다중 큐비트 시스템
        print(f"\n다중 큐비트 시스템의 스펙트럼:")
        
        # 2큐비트 시스템의 얽힘 해밀토니안
        # H = σᵤ ⊗ σᵤ + σᵧ ⊗ σᵧ (Heisenberg 결합)
        H_heisenberg = (np.kron(sigma_x, sigma_x) + 
                       np.kron(sigma_y, sigma_y) + 
                       np.kron(sigma_z, sigma_z))
        
        eigenvals_H, eigenvecs_H = eigh(H_heisenberg)
        
        print(f"Heisenberg 해밀토니안:")
        print(f"  고유값: {eigenvals_H}")
        print(f"  축퇴도: 단일상태(1), 삼중상태(3)")
        
        # 얽힘 엔트로피 계산
        print(f"\nBell 상태들의 얽힘 엔트로피:")
        
        # Bell 기저 상태들
        phi_plus = np.array([1, 0, 0, 1]) / np.sqrt(2)   # |00⟩ + |11⟩
        phi_minus = np.array([1, 0, 0, -1]) / np.sqrt(2)  # |00⟩ - |11⟩
        psi_plus = np.array([0, 1, 1, 0]) / np.sqrt(2)   # |01⟩ + |10⟩
        psi_minus = np.array([0, 1, -1, 0]) / np.sqrt(2)  # |01⟩ - |10⟩
        
        bell_states = [phi_plus, phi_minus, psi_plus, psi_minus]
        bell_names = ['Φ⁺', 'Φ⁻', 'Ψ⁺', 'Ψ⁻']
        
        for i, (name, state) in enumerate(zip(bell_names, bell_states)):
            # 축약 밀도 행렬 (첫 번째 큐비트에 대해)
            state_matrix = state.reshape(2, 2)
            reduced_density = state_matrix @ state_matrix.T
            
            # von Neumann 엔트로피
            eigenvals_rho = eigvals(reduced_density).real
            eigenvals_rho = eigenvals_rho[eigenvals_rho > 1e-15]
            entropy = -np.sum(eigenvals_rho * np.log2(eigenvals_rho + 1e-16))
            
            print(f"  |{name}⟩: 얽힘 엔트로피 = {entropy:.4f} bits")
        
        # 불확정성 원리의 스펙트럼적 해석
        print(f"\n불확정성 원리:")
        
        # 조화진동자 바닥상태에서의 위치-운동량 불확정성
        # 무차원 단위에서 Δx = Δp = 1/√2
        delta_x_min = 1/np.sqrt(2)
        delta_p_min = 1/np.sqrt(2)
        uncertainty_product = delta_x_min * delta_p_min
        heisenberg_limit = 0.5
        
        print(f"  최소 불확정성 상태:")
        print(f"    Δx = {delta_x_min:.4f}")
        print(f"    Δp = {delta_p_min:.4f}")
        print(f"    ΔxΔp = {uncertainty_product:.4f}")
        print(f"    Heisenberg 한계: {heisenberg_limit:.1f}")
        print(f"    한계 달성: {abs(uncertainty_product - heisenberg_limit) < 1e-10}")
        
        self.results['quantum_spectral'] = {
            'pauli_matrices': pauli_matrices,
            'heisenberg_hamiltonian': H_heisenberg,
            'heisenberg_eigenvalues': eigenvals_H,
            'bell_states': bell_states,
            'uncertainty_principle': {
                'delta_x': delta_x_min,
                'delta_p': delta_p_min,
                'product': uncertainty_product,
                'limit': heisenberg_limit
            }
        }
        
        return H_heisenberg, eigenvals_H, bell_states
    
    # 5. 현대 응용에서의 스펙트럼 방법들
    def modern_applications_demo(self):
        """현대 응용 분야에서의 스펙트럼 방법들"""
        print("\n5. 현대 응용의 스펙트럼 방법")
        print("-" * 40)
        
        # 1) 그래프 라플라시안과 스펙트럼 클러스터링
        print("그래프 스펙트럼 이론:")
        
        # 간단한 그래프 (4개 노드)
        # 인접 행렬
        A_graph = np.array([
            [0, 1, 1, 0],
            [1, 0, 1, 1],
            [1, 1, 0, 1],
            [0, 1, 1, 0]
        ])
        
        # 도수 행렬
        D_graph = np.diag(np.sum(A_graph, axis=1))
        
        # 라플라시안 행렬 L = D - A
        L_graph = D_graph - A_graph
        
        # 정규화된 라플라시안
        D_sqrt_inv = np.diag(1 / np.sqrt(np.diag(D_graph)))
        L_normalized = D_sqrt_inv @ L_graph @ D_sqrt_inv
        
        eigenvals_L, eigenvecs_L = eigh(L_normalized)
        
        print(f"  라플라시안 고유값: {eigenvals_L}")
        print(f"  최소 고유값 (항상 0): {eigenvals_L[0]:.2e}")
        print(f"  Fiedler 고유값 (연결성): {eigenvals_L[1]:.4f}")
        
        # 2) 주성분 분석 (PCA)의 스펙트럼 관점
        print(f"\nPCA의 스펙트럼 이론:")
        
        # 가상의 데이터 (2D 가우시안)
        n_samples = 100
        mean = np.array([0, 0])
        cov = np.array([[2, 1.5], [1.5, 1]])
        
        data = np.random.multivariate_normal(mean, cov, n_samples)
        data_centered = data - np.mean(data, axis=0)
        
        # 공분산 행렬
        cov_matrix = data_centered.T @ data_centered / (n_samples - 1)
        
        # 공분산 행렬의 고유값 분해
        eigenvals_pca, eigenvecs_pca = eigh(cov_matrix)
        eigenvals_pca = eigenvals_pca[::-1]  # 내림차순
        eigenvecs_pca = eigenvecs_pca[:, ::-1]
        
        # 분산 설명률
        variance_explained = eigenvals_pca / np.sum(eigenvals_pca)
        
        print(f"  주성분 고유값: {eigenvals_pca}")
        print(f"  분산 설명률: {variance_explained}")
        print(f"  첫 번째 주성분이 설명하는 분산: {variance_explained[0]:.1%}")
        
        # 3) 양자 기계학습: 양자 커널
        print(f"\n양자 기계학습:")
        
        # 양자 특징 맵의 개념적 시뮬레이션
        # |x⟩ → |φ(x)⟩ = exp(iS(x))|0⟩ (양자 특징 맵)
        
        def quantum_kernel(x1, x2, gamma=1.0):
            """양자 커널의 고전적 근사"""
            # 간단한 RBF 커널로 근사
            return np.exp(-gamma * np.linalg.norm(x1 - x2)**2)
        
        # 샘플 데이터 포인트들
        sample_points = np.array([[0, 0], [1, 1], [2, 0], [0, 2]])
        n_points = len(sample_points)
        
        # 커널 행렬 구성
        K_quantum = np.zeros((n_points, n_points))
        for i in range(n_points):
            for j in range(n_points):
                K_quantum[i, j] = quantum_kernel(sample_points[i], sample_points[j])
        
        # 커널 행렬의 고유값 (양정치 확인)
        eigenvals_kernel = eigvals(K_quantum).real
        
        print(f"  양자 커널 행렬 고유값: {eigenvals_kernel}")
        print(f"  양정치 확인: {all(ev >= -1e-12 for ev in eigenvals_kernel)}")
        print(f"  커널 행렬 대각합: {np.trace(K_quantum):.4f}")
        
        # 4) 스펙트럼 기반 이상 탐지
        print(f"\n스펙트럼 이상 탐지:")
        
        # 정상 데이터와 이상 데이터가 섞인 행렬
        n_normal = 80
        n_anomaly = 20
        
        # 정상 데이터: 저차원 부공간에 집중
        normal_data = np.random.randn(n_normal, 5) @ np.random.randn(5, 10)
        
        # 이상 데이터: 무작위 노이즈
        anomaly_data = 5 * np.random.randn(n_anomaly, 10)
        
        # 전체 데이터
        all_data = np.vstack([normal_data, anomaly_data])
        
        # SVD 분해
        U, s, Vt = svd(all_data, full_matrices=False)
        
        # 특이값 기반 차원 축소 (상위 k개)
        k_components = 5
        data_reconstructed = U[:, :k_components] @ np.diag(s[:k_components]) @ Vt[:k_components, :]
        
        # 재구성 오차 (이상 탐지 점수)
        reconstruction_errors = np.linalg.norm(all_data - data_reconstructed, axis=1)
        
        # 임계값 설정 (상위 20%를 이상으로 분류)
        threshold = np.percentile(reconstruction_errors, 80)
        detected_anomalies = reconstruction_errors > threshold
        
        print(f"  데이터 차원: {all_data.shape}")
        print(f"  주요 특이값 (처음 5개): {s[:5]}")
        print(f"  재구성에 사용된 성분 수: {k_components}")
        print(f"  이상 탐지 임계값: {threshold:.4f}")
        print(f"  탐지된 이상 개수: {np.sum(detected_anomalies)}")
        
        # 실제 이상치와의 비교 (마지막 20개가 이상치)
        true_anomalies = np.zeros(100, dtype=bool)
        true_anomalies[-20:] = True
        
        # 정확도 계산
        true_positive = np.sum(detected_anomalies & true_anomalies)
        false_positive = np.sum(detected_anomalies & ~true_anomalies)
        precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) > 0 else 0
        recall = true_positive / np.sum(true_anomalies)
        
        print(f"  정밀도: {precision:.3f}")
        print(f"  재현율: {recall:.3f}")
        
        self.results['modern_applications'] = {
            'graph_laplacian': {
                'adjacency': A_graph,
                'laplacian': L_normalized,
                'eigenvalues': eigenvals_L
            },
            'pca_analysis': {
                'covariance_matrix': cov_matrix,
                'eigenvalues': eigenvals_pca,
                'variance_explained': variance_explained
            },
            'quantum_kernel': K_quantum,
            'anomaly_detection': {
                'singular_values': s,
                'reconstruction_errors': reconstruction_errors,
                'precision': precision,
                'recall': recall
            }
        }
        
        return eigenvals_L, eigenvals_pca, reconstruction_errors
    
    # 6. 미래 전망과 열린 문제들
    def future_perspectives_analysis(self):
        """스펙트럼 이론의 미래 전망과 열린 문제들"""
        print("\n6. 미래 전망과 열린 문제")
        print("-" * 40)
        
        # 양자 컴퓨팅에서의 스펙트럼 이론
        print("양자 컴퓨팅과 스펙트럼 이론:")
        
        # 양자 고유값 추정 알고리즘 시뮬레이션
        # 해밀토니안 H의 고유값을 양자적으로 추정
        
        # 예시 해밀토니안 (Pauli 행렬들의 선형결합)
        H_quantum = 0.5 * np.array([[1, 1], [1, -1]])  # (σ_z + σ_x)/2
        
        eigenvals_exact = eigvals(H_quantum).real
        
        # 양자 위상 추정의 고전적 시뮬레이션
        # 실제 양자 컴퓨터에서는 더 복잡한 과정
        
        print(f"  양자 해밀토니안 고유값: {eigenvals_exact}")
        print(f"  양자 위상 추정으로 측정 가능한 값들")
        print(f"  (실제 구현시 확률적 결과 얻음)")
        
        # 변분 양자 고유값 해법 (VQE) 개념
        print(f"\n변분 양자 고유값 해법 (VQE):")
        
        # 파라미터화된 양자 상태 |ψ(θ)⟩
        # 바닥상태 에너지 E₀ = min_θ ⟨ψ(θ)|H|ψ(θ)⟩
        
        def parametrized_state(theta):
            """파라미터화된 양자 상태"""
            return np.array([np.cos(theta/2), np.sin(theta/2)])
        
        def energy_expectation(theta, H):
            """에너지 기댓값"""
            psi = parametrized_state(theta)
            return psi.conj().T @ H @ psi
        
        # 최적화 (간단한 그리드 서치)
        theta_range = np.linspace(0, 2*np.pi, 100)
        energies = [energy_expectation(theta, H_quantum).real for theta in theta_range]
        
        min_energy_idx = np.argmin(energies)
        optimal_theta = theta_range[min_energy_idx]
        min_energy_vqe = energies[min_energy_idx]
        
        ground_state_energy_exact = np.min(eigenvals_exact)
        
        print(f"  VQE 최적화 결과:")
        print(f"    최적 매개변수 θ: {optimal_theta:.4f}")
        print(f"    VQE 바닥상태 에너지: {min_energy_vqe:.6f}")
        print(f"    정확한 바닥상태 에너지: {ground_state_energy_exact:.6f}")
        print(f"    오차: {abs(min_energy_vqe - ground_state_energy_exact):.2e}")
        
        # 기계학습과 스펙트럼 이론의 융합
        print(f"\n기계학습에서의 스펙트럼 방법 발전:")
        
        # 신경망의 스펙트럼 분석 (가상 예제)
        # 실제로는 매우 큰 차원의 가중치 행렬들
        
        # 간단한 신경망 가중치 행렬
        W_layer1 = np.random.randn(10, 5) / np.sqrt(5)  # Xavier 초기화
        W_layer2 = np.random.randn(5, 3) / np.sqrt(3)
        
        # 각 층의 특이값 분포
        _, s1, _ = svd(W_layer1)
        _, s2, _ = svd(W_layer2)
        
        print(f"  신경망 가중치의 특이값 분포:")
        print(f"    Layer 1 특이값: {s1}")
        print(f"    Layer 2 특이값: {s2}")
        print(f"    Layer 1 스펙트럼 노름: {s1[0]:.4f}")
        print(f"    Layer 2 스펙트럼 노름: {s2[0]:.4f}")
        
        # 스펙트럼 정규화의 효과
        # 각 층의 스펙트럼 노름을 1로 제한
        W1_normalized = W_layer1 / s1[0] if s1[0] > 1 else W_layer1
        W2_normalized = W_layer2 / s2[0] if s2[0] > 1 else W_layer2
        
        print(f"  정규화 후 스펙트럼 노름:")
        print(f"    Layer 1: {np.linalg.norm(W1_normalized, 2):.4f}")
        print(f"    Layer 2: {np.linalg.norm(W2_normalized, 2):.4f}")
        
        # 고차원 데이터의 스펙트럼 분석 도전
        print(f"\n고차원 데이터 분석의 도전:")
        
        # 차원의 저주와 스펙트럼 방법
        dimensions = [10, 100, 1000]
        condition_numbers = []
        
        for d in dimensions:
            # 고차원 무작위 행렬
            A_high_dim = np.random.randn(d, d)
            A_high_dim = A_high_dim @ A_high_dim.T  # 양정치로 만들기
            
            eigenvals_hd = eigvals(A_high_dim).real
            cond_num = max(eigenvals_hd) / min(eigenvals_hd)
            condition_numbers.append(cond_num)
        
        print(f"  차원별 조건수:")
        for d, cond in zip(dimensions, condition_numbers):
            print(f"    차원 {d:4d}: 조건수 = {cond:.2e}")
        
        print(f"\n미해결 문제들과 연구 방향:")
        print(f"  • 양-밀스 질량 간극 문제")
        print(f"  • 다체 양자 시스템의 열화")
        print(f"  • 양자 기계학습의 이론적 기초")
        print(f"  • 고차원 스펙트럼 분석의 효율적 알고리즘")
        print(f"  • 비선형 스펙트럼 이론의 발전")
        
        self.results['future_perspectives'] = {
            'quantum_eigenvalue_estimation': {
                'hamiltonian': H_quantum,
                'exact_eigenvalues': eigenvals_exact,
                'vqe_result': min_energy_vqe,
                'optimal_theta': optimal_theta
            },
            'neural_network_spectra': {
                'layer1_singular_values': s1,
                'layer2_singular_values': s2,
                'normalized_weights': [W1_normalized, W2_normalized]
            },
            'high_dimensional_challenges': {
                'dimensions': dimensions,
                'condition_numbers': condition_numbers
            }
        }
        
        return eigenvals_exact, min_energy_vqe, condition_numbers


def demonstrate_spectral_theory_synthesis():
    """스펙트럼 이론 종합 데모"""
    print("Week 7 스펙트럼 이론 종합 분석 시작...")
    
    sts = SpectralTheorySynthesis()
    
    # 1. 스펙트럼 개념 비교
    general_evals, symmetric_evals, unitary_evals = sts.spectral_concepts_comparison()
    
    # 2. 콤팩트성과 Fredholm 분석
    s_compact, s_fredholm, base_spectrum, perturbed_spectrum = sts.compactness_fredholm_analysis()
    
    # 3. 반군과 스펙트럼 사상
    generators, time_points = sts.semigroup_spectral_mapping_synthesis()
    
    # 4. 양자역학적 성질
    H_heisenberg, heisenberg_evals, bell_states = sts.quantum_spectral_properties()
    
    # 5. 현대 응용
    graph_evals, pca_evals, anomaly_errors = sts.modern_applications_demo()
    
    # 6. 미래 전망
    quantum_evals, vqe_energy, high_dim_conds = sts.future_perspectives_analysis()
    
    return sts


def create_comprehensive_visualizations():
    """포괄적인 스펙트럼 이론 시각화"""
    sts = demonstrate_spectral_theory_synthesis()
    
    fig, axes = plt.subplots(4, 3, figsize=(24, 20))
    fig.suptitle('Week 7 스펙트럼 이론 종합 분석', fontsize=18, fontweight='bold')
    
    # 1. 다양한 행렬 유형의 고유값 분포 (복소평면)
    if 'spectral_concepts' in sts.results:
        concept_data = sts.results['spectral_concepts']
        
        # 복소평면에서 고유값 시각화
        eigenval_types = [
            ('일반', concept_data['general_eigenvals'], 'blue'),
            ('대칭', concept_data['symmetric_eigenvals'], 'red'),
            ('유니타리', concept_data['unitary_eigenvals'], 'green')
        ]
        
        for name, evals, color in eigenval_types:
            real_parts = evals.real
            imag_parts = evals.imag
            axes[0, 0].scatter(real_parts, imag_parts, alpha=0.7, label=name, color=color)
        
        # 단위원 그리기
        theta = np.linspace(0, 2*np.pi, 100)
        axes[0, 0].plot(np.cos(theta), np.sin(theta), 'k--', alpha=0.3, label='단위원')
        
        axes[0, 0].set_xlabel('실부')
        axes[0, 0].set_ylabel('허부')
        axes[0, 0].set_title('행렬 유형별 고유값 분포')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].set_aspect('equal')
    
    # 2. 콤팩트 작용소와 Fredholm 작용소의 특이값 비교
    if 'compactness_fredholm' in sts.results:
        cf_data = sts.results['compactness_fredholm']
        s_compact = cf_data['singular_values_compact']
        s_fredholm = cf_data['singular_values_fredholm']
        
        indices = range(1, len(s_compact) + 1)
        axes[0, 1].loglog(indices, s_compact, 'b-o', alpha=0.7, label='콤팩트 작용소 K')
        axes[0, 1].loglog(indices, s_fredholm, 'r-s', alpha=0.7, label='Fredholm 작용소 I+0.1K')
        
        # 이론적 감소율 (1/k²)
        theoretical_decay = 1.0 / np.array(indices)**2
        axes[0, 1].loglog(indices, theoretical_decay, 'k--', alpha=0.5, label='1/k²')
        
        axes[0, 1].set_xlabel('특이값 인덱스')
        axes[0, 1].set_ylabel('특이값')
        axes[0, 1].set_title('콤팩트 vs Fredholm 특이값')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 본질적 스펙트럼의 안정성
    if 'compactness_fredholm' in sts.results:
        cf_data = sts.results['compactness_fredholm']
        base_spectrum = cf_data['base_spectrum']
        perturbed_spectrum = cf_data['perturbed_spectrum']
        
        axes[0, 2].hist(base_spectrum, bins=15, alpha=0.5, label='기본 스펙트럼', color='blue')
        axes[0, 2].hist(perturbed_spectrum, bins=15, alpha=0.5, label='섭동된 스펙트럼', color='red')
        axes[0, 2].set_xlabel('고유값')
        axes[0, 2].set_ylabel('밀도')
        axes[0, 2].set_title('본질적 스펙트럼의 안정성')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
    
    # 4. 반군의 시간 발전
    if 'semigroup_spectral' in sts.results:
        sg_data = sts.results['semigroup_spectral']
        spectral_bounds = sg_data['spectral_bounds']
        
        # 스펙트럼 바운드별 분류
        names = list(spectral_bounds.keys())
        bounds = list(spectral_bounds.values())
        colors = ['red', 'orange', 'blue']
        
        bars = axes[1, 0].bar(names, bounds, color=colors, alpha=0.7)
        axes[1, 0].axhline(0, color='black', linestyle='-', alpha=0.5)
        axes[1, 0].set_ylabel('스펙트럼 바운드 s(A)')
        axes[1, 0].set_title('반군 생성자의 스펙트럼 바운드')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 바운드에 따른 거동 라벨
        for bar, bound in zip(bars, bounds):
            height = bar.get_height()
            if bound < -0.1:
                label = '안정'
            elif abs(bound) < 0.1:
                label = '임계'
            else:
                label = '불안정'
            axes[1, 0].text(bar.get_x() + bar.get_width()/2., height,
                           label, ha='center', va='bottom')
    
    # 5. 양자 시스템의 에너지 준위
    if 'quantum_spectral' in sts.results:
        qs_data = sts.results['quantum_spectral']
        heisenberg_eigenvalues = qs_data['heisenberg_eigenvalues']
        
        # Heisenberg 해밀토니안의 에너지 준위
        axes[1, 1].stem(range(len(heisenberg_eigenvalues)), heisenberg_eigenvalues, 
                       basefmt=" ", linefmt='b-', markerfmt='bo')
        axes[1, 1].set_xlabel('준위 인덱스')
        axes[1, 1].set_ylabel('에너지')
        axes[1, 1].set_title('Heisenberg 모델 에너지 준위')
        axes[1, 1].grid(True, alpha=0.3)
        
        # 축퇴 표시
        unique_energies, counts = np.unique(np.round(heisenberg_eigenvalues, 6), return_counts=True)
        for energy, count in zip(unique_energies, counts):
            if count > 1:
                y_pos = energy
                axes[1, 1].annotate(f'축퇴도: {count}', 
                                   xy=(0, y_pos), xytext=(10, y_pos),
                                   arrowprops=dict(arrowstyle='->', alpha=0.5))
    
    # 6. Bell 상태의 얽힘 엔트로피
    if 'quantum_spectral' in sts.results:
        # Bell 상태들의 얽힘 엔트로피 (모두 최대 얽힘이므로 1)
        bell_names = ['Φ⁺', 'Φ⁻', 'Ψ⁺', 'Ψ⁻']
        entropies = [1.0, 1.0, 1.0, 1.0]  # Bell 상태들은 모두 최대 얽힘
        
        axes[1, 2].bar(bell_names, entropies, color='purple', alpha=0.7)
        axes[1, 2].set_ylabel('얽힘 엔트로피 (bits)')
        axes[1, 2].set_title('Bell 상태의 얽힘 엔트로피')
        axes[1, 2].set_ylim(0, 1.2)
        axes[1, 2].grid(True, alpha=0.3)
    
    # 7. 그래프 라플라시안 스펙트럼
    if 'modern_applications' in sts.results:
        ma_data = sts.results['modern_applications']
        graph_eigenvals = ma_data['graph_laplacian']['eigenvalues']
        
        axes[2, 0].stem(range(len(graph_eigenvals)), graph_eigenvals, 
                       basefmt=" ", linefmt='g-', markerfmt='go')
        axes[2, 0].set_xlabel('고유값 인덱스')
        axes[2, 0].set_ylabel('고유값')
        axes[2, 0].set_title('그래프 라플라시안 스펙트럼')
        axes[2, 0].grid(True, alpha=0.3)
    
    # 8. PCA 분산 설명률
    if 'modern_applications' in sts.results:
        ma_data = sts.results['modern_applications']
        variance_explained = ma_data['pca_analysis']['variance_explained']
        
        axes[2, 1].bar(range(len(variance_explained)), variance_explained, 
                      color='orange', alpha=0.7)
        axes[2, 1].set_xlabel('주성분')
        axes[2, 1].set_ylabel('분산 설명률')
        axes[2, 1].set_title('PCA 분산 설명률')
        axes[2, 1].grid(True, alpha=0.3)
        
        # 누적 분산 설명률
        cumulative_variance = np.cumsum(variance_explained)
        axes_twin = axes[2, 1].twinx()
        axes_twin.plot(range(len(cumulative_variance)), cumulative_variance, 
                      'ro-', alpha=0.7, label='누적')
        axes_twin.set_ylabel('누적 분산 설명률')
        axes_twin.legend()
    
    # 9. 이상 탐지 결과
    if 'modern_applications' in sts.results:
        ma_data = sts.results['modern_applications']
        reconstruction_errors = ma_data['anomaly_detection']['reconstruction_errors']
        
        # 정상 데이터 (처음 80개)와 이상 데이터 (마지막 20개) 구분
        normal_errors = reconstruction_errors[:80]
        anomaly_errors = reconstruction_errors[80:]
        
        axes[2, 2].hist(normal_errors, bins=20, alpha=0.5, label='정상 데이터', color='blue')
        axes[2, 2].hist(anomaly_errors, bins=20, alpha=0.5, label='이상 데이터', color='red')
        axes[2, 2].set_xlabel('재구성 오차')
        axes[2, 2].set_ylabel('빈도')
        axes[2, 2].set_title('스펙트럼 기반 이상 탐지')
        axes[2, 2].legend()
        axes[2, 2].grid(True, alpha=0.3)
    
    # 10. VQE 에너지 최적화
    if 'future_perspectives' in sts.results:
        fp_data = sts.results['future_perspectives']
        
        # VQE 최적화 과정 시뮬레이션
        theta_range = np.linspace(0, 2*np.pi, 100)
        H_quantum = fp_data['quantum_eigenvalue_estimation']['hamiltonian']
        
        def energy_expectation(theta, H):
            psi = np.array([np.cos(theta/2), np.sin(theta/2)])
            return (psi.conj().T @ H @ psi).real
        
        energies = [energy_expectation(theta, H_quantum) for theta in theta_range]
        
        axes[3, 0].plot(theta_range, energies, 'b-', linewidth=2, label='E(θ)')
        
        # 최적점 표시
        optimal_theta = fp_data['quantum_eigenvalue_estimation']['optimal_theta']
        optimal_energy = fp_data['quantum_eigenvalue_estimation']['vqe_result']
        axes[3, 0].plot(optimal_theta, optimal_energy, 'ro', markersize=10, label='VQE 최적해')
        
        # 정확한 바닥상태 에너지
        exact_energy = min(fp_data['quantum_eigenvalue_estimation']['exact_eigenvalues'])
        axes[3, 0].axhline(exact_energy, color='red', linestyle='--', alpha=0.7, label='정확한 값')
        
        axes[3, 0].set_xlabel('매개변수 θ')
        axes[3, 0].set_ylabel('에너지 기댓값')
        axes[3, 0].set_title('VQE 에너지 최적화')
        axes[3, 0].legend()
        axes[3, 0].grid(True, alpha=0.3)
    
    # 11. 신경망 가중치의 특이값 분포
    if 'future_perspectives' in sts.results:
        fp_data = sts.results['future_perspectives']
        s1 = fp_data['neural_network_spectra']['layer1_singular_values']
        s2 = fp_data['neural_network_spectra']['layer2_singular_values']
        
        axes[3, 1].semilogy(range(1, len(s1)+1), s1, 'bo-', alpha=0.7, label='Layer 1')
        axes[3, 1].semilogy(range(1, len(s2)+1), s2, 'ro-', alpha=0.7, label='Layer 2')
        axes[3, 1].set_xlabel('특이값 인덱스')
        axes[3, 1].set_ylabel('특이값 (로그 스케일)')
        axes[3, 1].set_title('신경망 가중치 특이값')
        axes[3, 1].legend()
        axes[3, 1].grid(True, alpha=0.3)
    
    # 12. 고차원에서의 조건수 증가
    if 'future_perspectives' in sts.results:
        fp_data = sts.results['future_perspectives']
        dimensions = fp_data['high_dimensional_challenges']['dimensions']
        condition_numbers = fp_data['high_dimensional_challenges']['condition_numbers']
        
        axes[3, 2].loglog(dimensions, condition_numbers, 'go-', linewidth=2, markersize=8)
        axes[3, 2].set_xlabel('차원')
        axes[3, 2].set_ylabel('조건수 (로그 스케일)')
        axes[3, 2].set_title('고차원에서의 조건수 증가')
        axes[3, 2].grid(True, alpha=0.3)
        
        # 이론적 스케일링 (참고용)
        theoretical_scaling = np.array(dimensions)**0.5  # 예시 스케일링
        axes[3, 2].loglog(dimensions, theoretical_scaling * 1e3, 'k--', alpha=0.5, label='√d 스케일링')
        axes[3, 2].legend()
    
    plt.tight_layout()
    plt.show()
    
    # Week 7 요약 출력
    print("\n" + "="*80)
    print("WEEK 7 스펙트럼 이론 완료!")
    print("="*80)
    print("📚 학습한 주요 내용:")
    print("   Day 85: 스펙트럼 이론 기초와 선형작용소")
    print("   Day 86: 자기수반 작용소와 스펙트럼 정리") 
    print("   Day 87: 콤팩트 작용소의 스펙트럼 이론")
    print("   Day 88: Fredholm 작용소와 지수 이론")
    print("   Day 89: 반군 이론과 해석적 반군")
    print("   Day 90: 양자역학의 스펙트럼 이론")
    print("   Day 91: 종합과 미래 전망")
    print("\n🔬 핵심 성취:")
    print("   ✅ 추상적 스펙트럼 이론의 체계적 이해")
    print("   ✅ 유한차원에서 무한차원으로의 자연스러운 확장")
    print("   ✅ 순수수학과 응용수학의 아름다운 조화")
    print("   ✅ 양자물리학에서 기계학습까지 광범위한 응용")
    print("\n🚀 미래 전망:")
    print("   • 양자 컴퓨팅과 양자 기계학습")
    print("   • 고차원 데이터 분석과 스펙트럼 방법")
    print("   • 비교환 기하학과 현대 물리학")
    print("   • 인공지능과 스펙트럼 이론의 융합")
    print("="*80)


if __name__ == "__main__":
    # 데모 실행
    demonstrate_spectral_theory_synthesis()
    
    # 포괄적 시각화
    create_comprehensive_visualizations()