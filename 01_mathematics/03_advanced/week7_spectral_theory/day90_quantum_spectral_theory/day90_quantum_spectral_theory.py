"""
Day 90: 양자역학의 스펙트럼 이론
양자역학에서의 스펙트럼 이론과 관측가능량을 구현하고 시각화
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh, expm, norm
from scipy.special import hermite, genlaguerre, sph_harm, factorial
from scipy.integrate import quad
from scipy.sparse import diags
import warnings
warnings.filterwarnings('ignore')

class QuantumSpectralTheory:
    """양자역학의 스펙트럼 이론 클래스"""
    
    def __init__(self):
        """초기화"""
        self.results = {}
        print("=== 양자역학의 스펙트럼 이론 ===")
        print("관측가능량, 에너지 준위, 양자 상태의 스펙트럼 분석")
        print("-" * 50)
    
    # 1. 양자 조화 진동자의 스펙트럼
    def quantum_harmonic_oscillator(self, n_max=10, n_grid=200):
        """양자 조화 진동자의 스펙트럼과 파동함수"""
        print("\n1. 양자 조화 진동자")
        print("-" * 40)
        
        # 무차원 좌표 설정
        x_max = 6
        x = np.linspace(-x_max, x_max, n_grid)
        dx = x[1] - x[0]
        
        # 해밀토니안 행렬 구성 (무차원 단위: ℏω = 1)
        # H = -d²/dx² + x² (운동에너지 + 퍼텐셜 에너지)
        
        # 운동에너지 부분: -d²/dx²
        kinetic = -2 * np.eye(n_grid) + np.eye(n_grid, k=1) + np.eye(n_grid, k=-1)
        kinetic = kinetic / dx**2
        
        # 퍼텐셜 에너지 부분: x²
        potential = np.diag(x**2)
        
        # 전체 해밀토니안
        H = kinetic + potential
        
        # 고유값과 고유함수 계산
        eigenvals, eigenvecs = eigh(H)
        
        # 이론적 고유값: E_n = n + 1/2
        theoretical_energies = np.arange(n_max + 1) + 0.5
        
        print(f"수치해석 vs 이론값 비교 (처음 {n_max+1}개 준위):")
        for n in range(n_max + 1):
            numerical = eigenvals[n]
            theoretical = theoretical_energies[n]
            error = abs(numerical - theoretical)
            print(f"  n={n}: E_수치={numerical:.6f}, E_이론={theoretical:.1f}, "
                  f"오차={error:.2e}")
        
        # 파동함수 정규화 및 위상 맞추기
        normalized_wavefunctions = []
        for n in range(n_max + 1):
            psi = eigenvecs[:, n]
            
            # 수치적 정규화
            norm_factor = np.sqrt(np.trapz(psi**2, x))
            psi = psi / norm_factor
            
            # 위상 맞추기 (첫 번째 최대값을 양수로)
            max_idx = np.argmax(np.abs(psi))
            if psi[max_idx] < 0:
                psi = -psi
            
            normalized_wavefunctions.append(psi)
        
        # 이론적 파동함수와 비교 (처음 몇 개)
        def hermite_polynomial(n, x):
            """Hermite 다항식 (물리학자 정의)"""
            return hermite(n)(x)
        
        def theoretical_wavefunction(n, x):
            """이론적 조화진동자 파동함수"""
            normalization = (1/np.pi)**(1/4) / np.sqrt(2**n * factorial(n))
            return normalization * hermite_polynomial(n, x) * np.exp(-x**2/2)
        
        wavefunction_errors = []
        for n in range(min(5, n_max + 1)):  # 처음 5개만 비교
            psi_numerical = normalized_wavefunctions[n]
            psi_theoretical = theoretical_wavefunction(n, x)
            
            # L² 노름으로 오차 계산
            error = np.sqrt(np.trapz((psi_numerical - psi_theoretical)**2, x))
            wavefunction_errors.append(error)
        
        print(f"\n파동함수 오차 (L² 노름):")
        for n, error in enumerate(wavefunction_errors):
            print(f"  ψ_{n}: {error:.4f}")
        
        # 불확정성 원리 확인
        print(f"\n불확정성 원리 확인:")
        for n in range(min(3, n_max + 1)):
            psi = normalized_wavefunctions[n]
            
            # 위치 기댓값과 분산
            x_expectation = np.trapz(psi * x * psi, x)
            x2_expectation = np.trapz(psi * x**2 * psi, x)
            delta_x = np.sqrt(x2_expectation - x_expectation**2)
            
            # 운동량 분산 (ψ'의 수치 미분 이용)
            psi_derivative = np.gradient(psi, dx)
            p2_expectation = np.trapz(psi * (-psi_derivative), x)  # -iℏd/dx의 제곱
            delta_p = np.sqrt(p2_expectation)  # 운동량 기댓값은 0
            
            uncertainty_product = delta_x * delta_p
            
            print(f"  n={n}: Δx={delta_x:.4f}, Δp={delta_p:.4f}, "
                  f"ΔxΔp={uncertainty_product:.4f} (≥0.5)")
        
        self.results['harmonic_oscillator'] = {
            'grid': x,
            'eigenvalues': eigenvals[:n_max+1],
            'theoretical_energies': theoretical_energies,
            'wavefunctions': normalized_wavefunctions,
            'wavefunction_errors': wavefunction_errors,
            'hamiltonian': H
        }
        
        return eigenvals[:n_max+1], normalized_wavefunctions
    
    # 2. 수소 원자 유사 시스템 (1차원 근사)
    def hydrogen_like_atom_1d(self, Z=1, n_grid=300):
        """1차원에서 수소 유사 원자의 스펙트럼"""
        print("\n2. 수소 유사 원자 (1D 근사)")
        print("-" * 40)
        
        # 1차원 쿨롱 포텐셜: V(x) = -Z/|x| (원자 단위)
        x_max = 50
        x = np.linspace(-x_max, x_max, n_grid)
        x[x == 0] = 1e-10  # 특이점 제거
        dx = x[1] - x[0]
        
        # 해밀토니안 구성 (원자 단위: ℏ = me = e = 1)
        # H = -½d²/dx² - Z/|x|
        
        # 운동에너지
        kinetic = -0.5 * (-2 * np.eye(n_grid) + np.eye(n_grid, k=1) + np.eye(n_grid, k=-1)) / dx**2
        
        # 쿨롱 포텐셜
        coulomb_potential = -Z / np.abs(x)
        potential = np.diag(coulomb_potential)
        
        H = kinetic + potential
        
        # 고유값 계산 (음의 고유값만, 속박 상태)
        eigenvals, eigenvecs = eigh(H)
        
        # 속박 상태 (음의 에너지) 찾기
        bound_states = eigenvals < -0.001  # 약간의 여유
        bound_eigenvals = eigenvals[bound_states]
        bound_eigenvecs = eigenvecs[:, bound_states]
        
        n_bound = len(bound_eigenvals)
        
        print(f"발견된 속박 상태 개수: {n_bound}")
        print(f"속박 상태 에너지:")
        for i, E in enumerate(bound_eigenvals[:10]):  # 처음 10개만
            # 이론적 값 (3D): E_n = -Z²/2n² (n=1,2,3,...)
            # 1D에서는 다를 수 있지만 참고용
            theoretical_3d = -Z**2 / (2 * (i+1)**2)
            print(f"  상태 {i+1}: E = {E:.6f} (3D 이론: {theoretical_3d:.6f})")
        
        # 파동함수 분석
        print(f"\n파동함수 특성:")
        for i in range(min(3, n_bound)):
            psi = bound_eigenvecs[:, i]
            
            # 정규화
            norm_factor = np.sqrt(np.trapz(psi**2, x))
            psi = psi / norm_factor
            
            # 대칭성 확인 (우함수/기함수)
            psi_flipped = np.flip(psi)
            symmetry = np.mean(psi * psi_flipped)
            antisymmetry = np.mean(psi * (-psi_flipped))
            
            if abs(symmetry) > abs(antisymmetry):
                symmetry_type = "우함수 (짝)"
            else:
                symmetry_type = "기함수 (홀)"
            
            print(f"  상태 {i+1}: {symmetry_type}")
        
        # 비리얼 정리 확인: ⟨T⟩ = -½⟨V⟩
        print(f"\n비리얼 정리 확인:")
        for i in range(min(3, n_bound)):
            psi = bound_eigenvecs[:, i] / np.sqrt(np.trapz(bound_eigenvecs[:, i]**2, x))
            
            # 운동에너지 기댓값
            psi_derivative = np.gradient(psi, dx)
            kinetic_expectation = -0.5 * np.trapz(psi * np.gradient(psi_derivative, dx), x)
            
            # 포텐셜 에너지 기댓값
            potential_expectation = np.trapz(psi * coulomb_potential * psi, x)
            
            # 전체 에너지
            total_energy = bound_eigenvals[i]
            
            virial_ratio = kinetic_expectation / (-0.5 * potential_expectation)
            
            print(f"  상태 {i+1}: ⟨T⟩={kinetic_expectation:.4f}, "
                  f"⟨V⟩={potential_expectation:.4f}, "
                  f"E={total_energy:.4f}, 비리얼 비={virial_ratio:.3f}")
        
        self.results['hydrogen_like'] = {
            'grid': x,
            'bound_eigenvalues': bound_eigenvals,
            'bound_eigenvectors': bound_eigenvecs,
            'coulomb_potential': coulomb_potential,
            'n_bound_states': n_bound
        }
        
        return bound_eigenvals, bound_eigenvecs
    
    # 3. 각운동량과 스핀
    def angular_momentum_spin_demo(self):
        """각운동량과 스핀의 스펙트럼 성질"""
        print("\n3. 각운동량과 스핀")
        print("-" * 40)
        
        # Pauli 행렬
        sigma_x = np.array([[0, 1], [1, 0]], dtype=complex)
        sigma_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
        sigma_z = np.array([[1, 0], [0, -1]], dtype=complex)
        
        print("Pauli 행렬의 스펙트럼 성질:")
        
        for name, sigma in [('σ_x', sigma_x), ('σ_y', sigma_y), ('σ_z', sigma_z)]:
            eigenvals, eigenvecs = eigh(sigma)
            print(f"\n{name}:")
            print(f"  고유값: {eigenvals}")
            print(f"  고유벡터:")
            for i, (val, vec) in enumerate(zip(eigenvals, eigenvecs.T)):
                print(f"    λ={val:+.0f}: |{vec[0]:+.3f}{vec[1]:+.3f}j⟩")
        
        # 스핀-½ 상태들
        spin_up = np.array([1, 0])
        spin_down = np.array([0, 1])
        
        # 임의 방향의 스핀 상태
        theta = np.pi/3  # 60도
        phi = np.pi/4    # 45도
        
        spin_arbitrary = (np.cos(theta/2) * spin_up + 
                         np.sin(theta/2) * np.exp(1j*phi) * spin_down)
        
        print(f"\n임의 방향 스핀 상태 (θ={theta:.3f}, φ={phi:.3f}):")
        print(f"|ψ⟩ = {spin_arbitrary[0]:.3f}|↑⟩ + {spin_arbitrary[1]:.3f}|↓⟩")
        
        # 측정 확률 계산
        prob_up = abs(np.vdot(spin_up, spin_arbitrary))**2
        prob_down = abs(np.vdot(spin_down, spin_arbitrary))**2
        
        print(f"측정 확률:")
        print(f"  P(↑) = {prob_up:.4f}")
        print(f"  P(↓) = {prob_down:.4f}")
        print(f"  합계: {prob_up + prob_down:.4f}")
        
        # 각운동량 결합: L=1, S=1/2 → J=1/2, 3/2
        print(f"\n각운동량 결합 (L=1, S=1/2):")
        
        # L=1 상태들: |1,1⟩, |1,0⟩, |1,-1⟩
        # S=1/2 상태들: |1/2,1/2⟩, |1/2,-1/2⟩
        # 총 6개 상태
        
        # J² 고유값들
        j_values = [1/2, 3/2]
        for j in j_values:
            j_squared_eigenval = j * (j + 1)
            degeneracy = int(2*j + 1)
            print(f"  J = {j}: J² 고유값 = {j_squared_eigenval:.3f}, "
                  f"축퇴도 = {degeneracy}")
        
        # 두 스핀-½의 결합
        print(f"\n두 스핀-½의 결합:")
        
        # 기저 상태들
        up_up = np.kron(spin_up, spin_up)      # |↑↑⟩
        up_down = np.kron(spin_up, spin_down)   # |↑↓⟩
        down_up = np.kron(spin_down, spin_up)   # |↓↑⟩
        down_down = np.kron(spin_down, spin_down) # |↓↓⟩
        
        # 삼중상태 (S=1)와 단일상태 (S=0)
        triplet_1 = up_up                                    # |1,1⟩
        triplet_0 = (up_down + down_up) / np.sqrt(2)       # |1,0⟩
        triplet_m1 = down_down                              # |1,-1⟩
        singlet = (up_down - down_up) / np.sqrt(2)          # |0,0⟩
        
        print(f"  삼중상태 (S=1):")
        print(f"    |1,1⟩  = |↑↑⟩")
        print(f"    |1,0⟩  = (|↑↓⟩ + |↓↑⟩)/√2")
        print(f"    |1,-1⟩ = |↓↓⟩")
        print(f"  단일상태 (S=0):")
        print(f"    |0,0⟩  = (|↑↓⟩ - |↓↑⟩)/√2")
        
        # 전체 스핀 작용소 S_total = S₁ + S₂
        S_total_squared = np.zeros((4, 4), dtype=complex)
        
        # S₁ᵢ + S₂ᵢ 형태로 구성
        for sigma in [sigma_x, sigma_y, sigma_z]:
            S1_i = 0.5 * np.kron(sigma, np.eye(2))
            S2_i = 0.5 * np.kron(np.eye(2), sigma)
            S_total_i = S1_i + S2_i
            S_total_squared += S_total_i @ S_total_i
        
        # S² 고유값 확인
        eigenvals_S2, eigenvecs_S2 = eigh(S_total_squared)
        
        print(f"\n전체 스핀 S² 고유값:")
        for i, val in enumerate(eigenvals_S2):
            s_quantum_number = (-1 + np.sqrt(1 + 4*val)) / 2  # s(s+1) = val에서 s 계산
            print(f"  λ_{i} = {val:.3f}, s = {s_quantum_number:.1f}")
        
        self.results['angular_momentum_spin'] = {
            'pauli_matrices': {'x': sigma_x, 'y': sigma_y, 'z': sigma_z},
            'spin_states': {
                'up': spin_up, 'down': spin_down, 
                'arbitrary': spin_arbitrary
            },
            'two_spin_system': {
                'triplet_states': [triplet_1, triplet_0, triplet_m1],
                'singlet_state': singlet,
                'S_total_squared': S_total_squared,
                'S2_eigenvalues': eigenvals_S2
            }
        }
        
        return eigenvals_S2, eigenvecs_S2
    
    # 4. 불확정성 원리의 일반화
    def generalized_uncertainty_demo(self):
        """불확정성 원리의 일반화된 형태"""
        print("\n4. 일반화된 불확정성 원리")
        print("-" * 40)
        
        # 두 작용소 A, B에 대한 Robertson 불확정성 관계
        # ΔA · ΔB ≥ (1/2)|⟨[A,B]⟩|
        
        # 예시 1: 위치와 운동량 (조화진동자 바닥상태)
        print("1. 위치-운동량 불확정성 (조화진동자 바닥상태):")
        
        # 조화진동자 바닥상태에서의 해석적 결과
        # ⟨x²⟩ = 1/2, ⟨p²⟩ = 1/2 (무차원 단위)
        delta_x_ground = np.sqrt(1/2)
        delta_p_ground = np.sqrt(1/2)
        commutator_xp = 1  # [x,p] = i (무차원 단위에서 ℏ=1)
        
        uncertainty_product_xp = delta_x_ground * delta_p_ground
        uncertainty_bound_xp = 0.5 * abs(commutator_xp)
        
        print(f"  Δx = {delta_x_ground:.4f}")
        print(f"  Δp = {delta_p_ground:.4f}")
        print(f"  ΔxΔp = {uncertainty_product_xp:.4f}")
        print(f"  하한: (1/2)|⟨[x,p]⟩| = {uncertainty_bound_xp:.4f}")
        print(f"  관계식 만족: {uncertainty_product_xp >= uncertainty_bound_xp}")
        
        # 예시 2: L_x, L_y, L_z (각운동량 성분들)
        print("\n2. 각운동량 성분들의 불확정성:")
        
        # J=1 시스템에서의 각운동량 행렬들
        # J_z의 고유상태에서 J_x, J_y의 불확정성
        
        # J=1 각운동량 행렬들
        sqrt2 = np.sqrt(2)
        
        J_x = (1/sqrt2) * np.array([
            [0, 1, 0],
            [1, 0, 1],
            [0, 1, 0]
        ])
        
        J_y = (1j/sqrt2) * np.array([
            [0, -1, 0],
            [1, 0, -1],
            [0, 1, 0]
        ])
        
        J_z = np.array([
            [1, 0, 0],
            [0, 0, 0],
            [0, 0, -1]
        ])
        
        # J_z의 고유상태 |m⟩ (m = 1, 0, -1)
        state_m1 = np.array([1, 0, 0])  # |1⟩
        state_0 = np.array([0, 1, 0])   # |0⟩
        state_m_1 = np.array([0, 0, 1]) # |-1⟩
        
        states = [("m=+1", state_m1), ("m=0", state_0), ("m=-1", state_m_1)]
        
        for state_name, state in states:
            # J_x, J_y의 기댓값과 분산
            Jx_expectation = np.real(np.vdot(state, J_x @ state))
            Jy_expectation = np.real(np.vdot(state, J_y @ state))
            
            Jx2_expectation = np.real(np.vdot(state, J_x @ J_x @ state))
            Jy2_expectation = np.real(np.vdot(state, J_y @ J_y @ state))
            
            delta_Jx = np.sqrt(Jx2_expectation - Jx_expectation**2)
            delta_Jy = np.sqrt(Jy2_expectation - Jy_expectation**2)
            
            # [J_x, J_y] = i J_z의 기댓값
            Jz_expectation = np.real(np.vdot(state, J_z @ state))
            commutator_JxJy = Jz_expectation  # [J_x, J_y] = i J_z에서 i는 상수
            
            uncertainty_product_J = delta_Jx * delta_Jy
            uncertainty_bound_J = 0.5 * abs(commutator_JxJy)
            
            print(f"  상태 |{state_name}⟩:")
            print(f"    ΔJ_x = {delta_Jx:.4f}, ΔJ_y = {delta_Jy:.4f}")
            print(f"    ΔJ_x·ΔJ_y = {uncertainty_product_J:.4f}")
            print(f"    하한: (1/2)|⟨J_z⟩| = {uncertainty_bound_J:.4f}")
        
        # 예시 3: 에너지-시간 불확정성 (간접적)
        print("\n3. 에너지-시간 불확정성 (개념적):")
        print("  ΔE·Δt ≥ ℏ/2")
        print("  여기서 Δt는 상태가 유의미하게 변화하는 시간")
        
        # 준위 너비와 수명의 관계 (예시)
        lifetime_examples = [1e-15, 1e-12, 1e-9, 1e-6]  # 초
        hbar = 1.0545718e-34  # J·s
        
        print("  준위 수명과 에너지 불확정성:")
        for tau in lifetime_examples:
            delta_E = hbar / (2 * tau)  # J
            delta_E_eV = delta_E / 1.602176e-19  # eV
            
            print(f"    τ = {tau:.0e} s → ΔE ≈ {delta_E_eV:.2e} eV")
        
        self.results['uncertainty_principle'] = {
            'position_momentum': {
                'delta_x': delta_x_ground,
                'delta_p': delta_p_ground,
                'product': uncertainty_product_xp,
                'bound': uncertainty_bound_xp
            },
            'angular_momentum': {
                'J_matrices': {'x': J_x, 'y': J_y, 'z': J_z},
                'states': states
            },
            'energy_time_examples': {
                'lifetimes': lifetime_examples,
                'energy_widths': [hbar/(2*tau) for tau in lifetime_examples]
            }
        }
        
        return J_x, J_y, J_z
    
    # 5. 양자 얽힘과 스펙트럼
    def quantum_entanglement_spectrum(self):
        """양자 얽힘의 스펙트럼 성질"""
        print("\n5. 양자 얽힘과 스펙트럼")
        print("-" * 40)
        
        # Bell 상태들
        print("1. Bell 상태들:")
        
        # 기저 상태들
        up = np.array([1, 0])
        down = np.array([0, 1])
        
        # 두 큐비트 기저
        basis_00 = np.kron(up, up)
        basis_01 = np.kron(up, down) 
        basis_10 = np.kron(down, up)
        basis_11 = np.kron(down, down)
        
        # Bell 상태들
        phi_plus = (basis_00 + basis_11) / np.sqrt(2)   # |Φ⁺⟩
        phi_minus = (basis_00 - basis_11) / np.sqrt(2)  # |Φ⁻⟩
        psi_plus = (basis_01 + basis_10) / np.sqrt(2)   # |Ψ⁺⟩
        psi_minus = (basis_01 - basis_10) / np.sqrt(2)  # |Ψ⁻⟩
        
        bell_states = [
            ("Φ⁺", phi_plus),
            ("Φ⁻", phi_minus), 
            ("Ψ⁺", psi_plus),
            ("Ψ⁻", psi_minus)
        ]
        
        print("  Bell 기저:")
        for name, state in bell_states:
            print(f"    |{name}⟩ = {state}")
        
        # Schmidt 분해와 얽힘 엔트로피
        print("\n2. Schmidt 분해와 얽힘 엔트로피:")
        
        for name, state in bell_states:
            # 상태를 2x2 행렬로 재구성 (Schmidt 분해용)
            state_matrix = state.reshape(2, 2)
            
            # SVD로 Schmidt 분해
            U, schmidt_coeffs, Vh = np.linalg.svd(state_matrix)
            
            # 축약 밀도 행렬 (첫 번째 큐비트에 대해)
            reduced_density = np.zeros((2, 2), dtype=complex)
            for i, coeff in enumerate(schmidt_coeffs):
                if coeff > 1e-10:  # 0이 아닌 계수만
                    reduced_density += coeff**2 * np.outer(U[:, i], U[:, i].conj())
            
            # 고유값 계산 (엔트로피 계산용)
            eigenvals_rho = np.linalg.eigvals(reduced_density)
            eigenvals_rho = eigenvals_rho.real
            eigenvals_rho = eigenvals_rho[eigenvals_rho > 1e-10]  # 양수만
            
            # von Neumann 엔트로피
            entropy = -np.sum(eigenvals_rho * np.log2(eigenvals_rho + 1e-16))
            
            print(f"  |{name}⟩:")
            print(f"    Schmidt 계수: {schmidt_coeffs}")
            print(f"    축약 밀도행렬 고유값: {eigenvals_rho}")
            print(f"    얽힘 엔트로피: {entropy:.4f} bits")
        
        # 부분 얽힌 상태
        print("\n3. 부분 얽힌 상태:")
        
        # 매개변수화된 상태: |ψ(θ)⟩ = cos(θ)|00⟩ + sin(θ)|11⟩
        theta_values = np.linspace(0, np.pi/2, 6)
        
        for theta in theta_values:
            partial_state = np.cos(theta) * basis_00 + np.sin(theta) * basis_11
            
            # Schmidt 분해
            state_matrix = partial_state.reshape(2, 2)
            U, schmidt_coeffs, Vh = np.linalg.svd(state_matrix)
            
            # 축약 밀도 행렬
            reduced_density = np.zeros((2, 2), dtype=complex)
            for i, coeff in enumerate(schmidt_coeffs):
                if coeff > 1e-10:
                    reduced_density += coeff**2 * np.outer(U[:, i], U[:, i].conj())
            
            # 얽힘 엔트로피
            eigenvals_rho = np.linalg.eigvals(reduced_density).real
            eigenvals_rho = eigenvals_rho[eigenvals_rho > 1e-10]
            entropy = -np.sum(eigenvals_rho * np.log2(eigenvals_rho + 1e-16))
            
            concurrence = 2 * abs(np.cos(theta) * np.sin(theta))  # 해석적 결과
            
            print(f"  θ = {theta:.3f} rad ({theta*180/np.pi:.1f}°):")
            print(f"    얽힘 엔트로피: {entropy:.4f}")
            print(f"    Concurrence: {concurrence:.4f}")
        
        # Bell 부등식 위배
        print("\n4. Bell 부등식과 양자 비국소성:")
        
        # CHSH 부등식: |E(a,b) - E(a,b') + E(a',b) + E(a',b')| ≤ 2
        # 양자역학에서 최대 위배: 2√2 ≈ 2.828
        
        # |Φ⁺⟩ 상태에서의 CHSH 값 계산 (이론적)
        max_violation = 2 * np.sqrt(2)
        
        print(f"  고전적 상한: 2")
        print(f"  양자역학적 최대값: {max_violation:.3f}")
        print(f"  Tsirelson의 부등식: ≤ 2√2")
        
        self.results['quantum_entanglement'] = {
            'bell_states': dict(bell_states),
            'schmidt_decomposition': schmidt_coeffs,
            'entanglement_spectrum': eigenvals_rho,
            'partial_entanglement': theta_values,
            'chsh_violation': max_violation
        }
        
        return bell_states, entropy
    
    # 6. 양자 터널링과 레조넌스
    def quantum_tunneling_resonance(self, n_grid=400):
        """양자 터널링과 레조넌스 현상"""
        print("\n6. 양자 터널링과 레조넌스")
        print("-" * 40)
        
        # 사각 장벽 포텐셜에서의 터널링
        x_max = 10
        x = np.linspace(-x_max, x_max, n_grid)
        dx = x[1] - x[0]
        
        # 포텐셜 구성: 사각 장벽
        V0 = 2.0  # 장벽 높이
        a = 1.0   # 장벽 반폭
        
        potential = np.zeros_like(x)
        barrier_region = np.abs(x) < a
        potential[barrier_region] = V0
        
        print(f"사각 장벽 포텐셜:")
        print(f"  장벽 높이: V₀ = {V0}")
        print(f"  장벽 폭: 2a = {2*a}")
        
        # 해밀토니안 구성
        kinetic = -0.5 * (-2 * np.eye(n_grid) + np.eye(n_grid, k=1) + np.eye(n_grid, k=-1)) / dx**2
        V_matrix = np.diag(potential)
        H = kinetic + V_matrix
        
        # 에너지 준위 계산
        eigenvals, eigenvecs = eigh(H)
        
        # 장벽 아래와 위의 에너지
        below_barrier = eigenvals < V0
        above_barrier = eigenvals >= V0
        
        n_below = np.sum(below_barrier)
        n_above = np.sum(above_barrier)
        
        print(f"\n에너지 준위 분석:")
        print(f"  장벽 아래 (E < V₀): {n_below}개 준위")
        print(f"  장벽 위 (E ≥ V₀): {n_above}개 준위")
        
        # 장벽 아래의 속박 상태들 분석
        bound_eigenvals = eigenvals[below_barrier][:10]  # 처음 10개
        bound_eigenvecs = eigenvecs[:, below_barrier][:, :10]
        
        print(f"\n속박 상태들:")
        for i, E in enumerate(bound_eigenvals):
            print(f"  n={i}: E = {E:.6f}")
        
        # 터널링 확률 분석 (파동함수의 지수적 감쇠)
        print(f"\n터널링 분석:")
        for i in range(min(3, len(bound_eigenvals))):
            E = bound_eigenvals[i]
            psi = bound_eigenvecs[:, i]
            
            # 장벽 내부에서의 파동함수 감쇠
            barrier_indices = np.where(barrier_region)[0]
            if len(barrier_indices) > 0:
                psi_in_barrier = np.abs(psi[barrier_indices])
                max_barrier_amplitude = np.max(psi_in_barrier)
                min_barrier_amplitude = np.min(psi_in_barrier)
                
                # 투과계수의 근사적 추정
                if min_barrier_amplitude > 1e-10:
                    transmission_estimate = (min_barrier_amplitude / max_barrier_amplitude)**2
                else:
                    transmission_estimate = 0
                
                # 이론적 투과계수 (WKB 근사)
                if E < V0:
                    kappa = np.sqrt(2 * (V0 - E))  # 장벽 내부 감쇠 상수
                    transmission_wkb = np.exp(-2 * kappa * a)
                else:
                    transmission_wkb = 1  # 장벽 위 에너지
                
                print(f"  상태 {i} (E={E:.4f}):")
                print(f"    수치적 투과 추정: {transmission_estimate:.2e}")
                print(f"    WKB 근사: {transmission_wkb:.2e}")
        
        # 레조넌스 찾기 (준-속박 상태)
        # 복소 에너지는 직접 계산하기 어려우므로 준위 간격으로 추정
        print(f"\n레조넌스 분석:")
        if len(bound_eigenvals) > 1:
            level_spacings = np.diff(bound_eigenvals)
            mean_spacing = np.mean(level_spacings)
            
            print(f"  평균 준위 간격: Δ = {mean_spacing:.6f}")
            print(f"  준위 간격 분포: {level_spacings[:5]}")
            
            # 좁은 간격은 레조넌스를 시사할 수 있음
            narrow_spacings = level_spacings[level_spacings < 0.5 * mean_spacing]
            if len(narrow_spacings) > 0:
                print(f"  좁은 간격 (레조넌스 후보): {len(narrow_spacings)}개")
        
        # 이중 우물 포텐셜 (터널링 분열)
        print(f"\n이중 우물 포텐셜:")
        
        # 이중 우물: V(x) = 0.5x² + λδ(x) (δ함수 근사를 스파이크로)
        lambda_coupling = 1.0
        double_well_potential = 0.1 * x**2
        
        # 중앙 스파이크 (δ함수 근사)
        spike_width = 3  # 격자점 개수
        center_idx = len(x) // 2
        spike_indices = range(center_idx - spike_width//2, center_idx + spike_width//2 + 1)
        for idx in spike_indices:
            if 0 <= idx < len(double_well_potential):
                double_well_potential[idx] += lambda_coupling / spike_width
        
        # 이중 우물 해밀토니안
        H_double_well = kinetic + np.diag(double_well_potential)
        
        # 낮은 에너지 준위들
        eigenvals_dw, eigenvecs_dw = eigh(H_double_well)
        
        print(f"  처음 4개 에너지 준위:")
        for i in range(4):
            print(f"    E_{i} = {eigenvals_dw[i]:.6f}")
        
        # 터널링 분열 (doublet 간격)
        if len(eigenvals_dw) >= 2:
            tunneling_splitting = eigenvals_dw[1] - eigenvals_dw[0]
            print(f"  터널링 분열: Δ_tunnel = {tunneling_splitting:.6f}")
        
        self.results['quantum_tunneling'] = {
            'grid': x,
            'barrier_potential': potential,
            'bound_eigenvalues': bound_eigenvals,
            'double_well_potential': double_well_potential,
            'double_well_eigenvalues': eigenvals_dw[:10],
            'tunneling_splitting': tunneling_splitting if 'tunneling_splitting' in locals() else 0
        }
        
        return bound_eigenvals, potential


def demonstrate_quantum_spectral_theory():
    """양자역학 스펙트럼 이론 데모"""
    print("양자역학의 스펙트럼 이론 데모 시작...")
    
    qst = QuantumSpectralTheory()
    
    # 1. 양자 조화 진동자
    ho_eigenvals, ho_wavefunctions = qst.quantum_harmonic_oscillator(n_max=8)
    
    # 2. 수소 유사 원자
    h_eigenvals, h_wavefunctions = qst.hydrogen_like_atom_1d(Z=1)
    
    # 3. 각운동량과 스핀
    Jx, Jy, Jz = qst.angular_momentum_spin_demo()
    
    # 4. 불확정성 원리
    qst.generalized_uncertainty_demo()
    
    # 5. 양자 얽힘
    bell_states, entanglement_entropy = qst.quantum_entanglement_spectrum()
    
    # 6. 양자 터널링
    tunneling_eigenvals, barrier_potential = qst.quantum_tunneling_resonance()
    
    return qst


def create_visualizations():
    """양자역학 스펙트럼 이론 시각화"""
    qst = demonstrate_quantum_spectral_theory()
    
    fig, axes = plt.subplots(3, 3, figsize=(20, 16))
    fig.suptitle('양자역학의 스펙트럼 이론', fontsize=16, fontweight='bold')
    
    # 1. 조화진동자 파동함수
    if 'harmonic_oscillator' in qst.results:
        ho_data = qst.results['harmonic_oscillator']
        x = ho_data['grid']
        wavefunctions = ho_data['wavefunctions']
        
        for n in range(min(4, len(wavefunctions))):
            psi = wavefunctions[n]
            axes[0, 0].plot(x, psi + n, alpha=0.8, label=f'n={n}')
        
        axes[0, 0].set_xlabel('위치 x')
        axes[0, 0].set_ylabel('ψ_n(x) + n')
        axes[0, 0].set_title('조화진동자 파동함수')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 조화진동자 에너지 준위
    if 'harmonic_oscillator' in qst.results:
        ho_data = qst.results['harmonic_oscillator']
        eigenvals = ho_data['eigenvalues']
        theoretical = ho_data['theoretical_energies']
        
        n_levels = range(len(eigenvals))
        axes[0, 1].scatter(n_levels, eigenvals, color='blue', alpha=0.8, label='수치해')
        axes[0, 1].plot(n_levels, theoretical, 'r--', alpha=0.8, label='이론값 (n+1/2)')
        axes[0, 1].set_xlabel('양자수 n')
        axes[0, 1].set_ylabel('에너지')
        axes[0, 1].set_title('조화진동자 에너지 준위')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 수소 유사 원자 파동함수
    if 'hydrogen_like' in qst.results:
        h_data = qst.results['hydrogen_like']
        x = h_data['grid']
        potential = h_data['coulomb_potential']
        wavefunctions = h_data['bound_eigenvectors']
        
        # 포텐셜 플롯 (스케일 조정)
        potential_scaled = potential / max(abs(potential)) * 2
        axes[0, 2].plot(x, potential_scaled, 'k--', alpha=0.5, label='V(x)/max|V|')
        
        # 처음 3개 파동함수
        for i in range(min(3, wavefunctions.shape[1])):
            psi = wavefunctions[:, i]
            psi_normalized = psi / max(abs(psi))  # 정규화
            axes[0, 2].plot(x, psi_normalized + i*0.5, alpha=0.8, label=f'ψ_{i}')
        
        axes[0, 2].set_xlabel('위치 x')
        axes[0, 2].set_ylabel('파동함수')
        axes[0, 2].set_title('수소 유사 원자 (1D)')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
        axes[0, 2].set_xlim(-10, 10)
    
    # 4. 각운동량 J=1 스펙트럼
    if 'angular_momentum_spin' in qst.results:
        am_data = qst.results['angular_momentum_spin']
        J_matrices = am_data['pauli_matrices']
        
        # Pauli 행렬들의 고유값
        pauli_names = ['σ_x', 'σ_y', 'σ_z']
        eigenvalues_pauli = []
        
        for name in ['x', 'y', 'z']:
            sigma = J_matrices[name]
            eigenvals = np.linalg.eigvals(sigma).real
            eigenvalues_pauli.append(eigenvals)
        
        # 고유값 플롯
        for i, (name, eigenvals) in enumerate(zip(pauli_names, eigenvalues_pauli)):
            x_pos = [i] * len(eigenvals)
            axes[1, 0].scatter(x_pos, eigenvals, alpha=0.8, s=100, label=name)
        
        axes[1, 0].set_xticks(range(3))
        axes[1, 0].set_xticklabels(pauli_names)
        axes[1, 0].set_ylabel('고유값')
        axes[1, 0].set_title('Pauli 행렬 스펙트럼')
        axes[1, 0].axhline(0, color='black', alpha=0.3)
        axes[1, 0].grid(True, alpha=0.3)
    
    # 5. 얽힘 엔트로피
    if 'quantum_entanglement' in qst.results:
        # 부분 얽힘 상태의 엔트로피 계산 (데모용 간단 계산)
        theta_range = np.linspace(0, np.pi/2, 20)
        entropies = []
        
        for theta in theta_range:
            # cos²(θ), sin²(θ) 분포의 엔트로피
            p1 = np.cos(theta)**2
            p2 = np.sin(theta)**2
            if p1 > 1e-10 and p2 > 1e-10:
                entropy = -(p1 * np.log2(p1) + p2 * np.log2(p2))
            else:
                entropy = 0
            entropies.append(entropy)
        
        axes[1, 1].plot(theta_range * 180/np.pi, entropies, 'g-', linewidth=2)
        axes[1, 1].set_xlabel('각도 θ (도)')
        axes[1, 1].set_ylabel('얽힘 엔트로피 (bits)')
        axes[1, 1].set_title('양자 얽힘 엔트로피')
        axes[1, 1].grid(True, alpha=0.3)
    
    # 6. 양자 터널링 포텐셜
    if 'quantum_tunneling' in qst.results:
        tunnel_data = qst.results['quantum_tunneling']
        x = tunnel_data['grid']
        barrier_V = tunnel_data['barrier_potential']
        eigenvals = tunnel_data['bound_eigenvalues']
        
        # 포텐셜과 에너지 준위
        axes[1, 2].plot(x, barrier_V, 'k-', linewidth=2, label='장벽 포텐셜')
        
        # 에너지 준위들 (수평선)
        for i, E in enumerate(eigenvals[:5]):
            axes[1, 2].axhline(E, color=f'C{i}', alpha=0.7, 
                              label=f'E_{i}={E:.3f}')
        
        axes[1, 2].set_xlabel('위치 x')
        axes[1, 2].set_ylabel('에너지')
        axes[1, 2].set_title('양자 터널링')
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)
        axes[1, 2].set_xlim(-5, 5)
    
    # 7. 에너지 준위 간격 분포
    if 'harmonic_oscillator' in qst.results:
        ho_data = qst.results['harmonic_oscillator']
        eigenvals = ho_data['eigenvalues']
        
        # 준위 간격
        spacings = np.diff(eigenvals)
        
        axes[2, 0].hist(spacings, bins=10, alpha=0.7, edgecolor='black')
        axes[2, 0].axvline(1.0, color='red', linestyle='--', 
                          label='이론값 (1.0)')
        axes[2, 0].set_xlabel('에너지 준위 간격')
        axes[2, 0].set_ylabel('빈도')
        axes[2, 0].set_title('준위 간격 분포')
        axes[2, 0].legend()
        axes[2, 0].grid(True, alpha=0.3)
    
    # 8. 불확정성 원리 시각화
    uncertainty_x = np.linspace(0.1, 2, 50)
    uncertainty_p = 0.5 / uncertainty_x  # ΔxΔp = ℏ/2 = 0.5
    
    axes[2, 1].plot(uncertainty_x, uncertainty_p, 'b-', linewidth=2, 
                   label='ΔxΔp = ℏ/2')
    axes[2, 1].fill_between(uncertainty_x, uncertainty_p, alpha=0.3, 
                           label='허용 영역')
    axes[2, 1].set_xlabel('위치 불확정성 Δx')
    axes[2, 1].set_ylabel('운동량 불확정성 Δp')
    axes[2, 1].set_title('Heisenberg 불확정성 원리')
    axes[2, 1].legend()
    axes[2, 1].grid(True, alpha=0.3)
    
    # 9. 스핀 상태 블로흐 구면 (2D 투영)
    phi_range = np.linspace(0, 2*np.pi, 100)
    
    # 블로흐 구면의 적도 (xy 평면)
    x_bloch = np.cos(phi_range)
    y_bloch = np.sin(phi_range)
    
    axes[2, 2].plot(x_bloch, y_bloch, 'k-', alpha=0.5, label='블로흐 원')
    
    # 특별한 상태들
    axes[2, 2].scatter([0, 0, 1, -1], [0, 0, 0, 0], c=['red', 'blue', 'green', 'orange'], 
                      s=100, label='스핀 상태들')
    axes[2, 2].set_xlabel('⟨σ_x⟩')
    axes[2, 2].set_ylabel('⟨σ_y⟩')
    axes[2, 2].set_title('블로흐 구면 (xy 투영)')
    axes[2, 2].set_aspect('equal')
    axes[2, 2].grid(True, alpha=0.3)
    axes[2, 2].set_xlim(-1.2, 1.2)
    axes[2, 2].set_ylim(-1.2, 1.2)
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # 데모 실행
    demonstrate_quantum_spectral_theory()
    
    # 시각화
    create_visualizations()
    
    print("\n" + "="*80)
    print("양자역학의 스펙트럼 이론 학습이 완료되었습니다!")
    print("="*80)