"""
Day 82: 양자 정보기하학 구현
Quantum Information Geometry Implementation

양자 상태, 양자 정보 측도, 양자 발산들을 Python으로 구현하고 분석합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import linalg, optimize
from scipy.special import factorial
import seaborn as sns
from typing import Callable, Tuple, Optional, List, Dict, Union
import warnings
warnings.filterwarnings('ignore')

class QuantumState:
    """양자 상태를 나타내는 클래스"""
    
    def __init__(self, density_matrix: np.ndarray):
        """
        밀도 행렬로 양자 상태 초기화
        Args:
            density_matrix: 밀도 행렬 (에르미트, 양의 반정치, 대각합=1)
        """
        self.rho = np.array(density_matrix, dtype=complex)
        self.dim = self.rho.shape[0]
        self._validate()
    
    def _validate(self):
        """밀도 행렬의 유효성 검사"""
        # 에르미트 행렬 체크
        if not np.allclose(self.rho, self.rho.conj().T):
            print("Warning: Density matrix is not Hermitian")
        
        # 양의 반정치 체크
        eigenvals = np.linalg.eigvals(self.rho)
        if np.any(eigenvals < -1e-10):
            print("Warning: Density matrix is not positive semidefinite")
        
        # 정규화 체크
        trace = np.trace(self.rho)
        if not np.isclose(trace, 1.0):
            print(f"Warning: Trace is {trace}, not 1")
    
    @classmethod
    def pure_state(cls, state_vector: np.ndarray):
        """순수 상태로부터 생성"""
        psi = np.array(state_vector, dtype=complex)
        psi = psi / np.linalg.norm(psi)
        rho = np.outer(psi.conj(), psi)
        return cls(rho)
    
    @classmethod
    def maximally_mixed(cls, dim: int):
        """최대 혼합 상태"""
        return cls(np.eye(dim) / dim)
    
    @classmethod
    def bloch_state(cls, theta: float, phi: float):
        """블로흐 구에서의 순수 상태 (2-레벨 시스템)"""
        psi = np.array([np.cos(theta/2), 
                       np.exp(1j*phi) * np.sin(theta/2)])
        return cls.pure_state(psi)
    
    @classmethod
    def thermal_state(cls, hamiltonian: np.ndarray, beta: float):
        """열적 상태"""
        H = np.array(hamiltonian)
        exp_neg_beta_H = linalg.expm(-beta * H)
        Z = np.trace(exp_neg_beta_H)
        return cls(exp_neg_beta_H / Z)
    
    def is_pure(self, tol: float = 1e-10) -> bool:
        """순수 상태인지 확인"""
        return np.abs(np.trace(self.rho @ self.rho) - 1) < tol
    
    def purity(self) -> float:
        """순도 계산"""
        return np.real(np.trace(self.rho @ self.rho))
    
    def bloch_vector(self) -> np.ndarray:
        """블로흐 벡터 (2-레벨 시스템만)"""
        if self.dim != 2:
            raise ValueError("Bloch vector only defined for 2-level systems")
        
        # 파울리 행렬
        sigma_x = np.array([[0, 1], [1, 0]])
        sigma_y = np.array([[0, -1j], [1j, 0]])
        sigma_z = np.array([[1, 0], [0, -1]])
        
        r_x = np.real(np.trace(self.rho @ sigma_x))
        r_y = np.real(np.trace(self.rho @ sigma_y))
        r_z = np.real(np.trace(self.rho @ sigma_z))
        
        return np.array([r_x, r_y, r_z])

class QuantumInformation:
    """양자 정보 측도들"""
    
    @staticmethod
    def von_neumann_entropy(state: QuantumState) -> float:
        """폰 노이만 엔트로피"""
        eigenvals = np.real(np.linalg.eigvals(state.rho))
        eigenvals = eigenvals[eigenvals > 1e-16]  # 0인 고유값 제거
        return -np.sum(eigenvals * np.log2(eigenvals))
    
    @staticmethod
    def quantum_relative_entropy(state1: QuantumState, state2: QuantumState) -> float:
        """양자 상대 엔트로피"""
        rho, sigma = state1.rho, state2.rho
        
        # sigma의 지지집합에서 rho가 0이 아닌지 확인
        sigma_eigenvals, sigma_eigenvecs = np.linalg.eigh(sigma)
        sigma_support = sigma_eigenvals > 1e-12
        
        if sigma_support.sum() == 0:
            return np.inf
        
        # 로그 행렬 계산
        def matrix_log(A):
            eigenvals, eigenvecs = np.linalg.eigh(A)
            eigenvals = np.maximum(eigenvals, 1e-16)
            return eigenvecs @ np.diag(np.log(eigenvals)) @ eigenvecs.conj().T
        
        log_rho = matrix_log(rho)
        log_sigma = matrix_log(sigma)
        
        return np.real(np.trace(rho @ (log_rho - log_sigma)))
    
    @staticmethod
    def quantum_mutual_information(state_AB: QuantumState, 
                                 dim_A: int, dim_B: int) -> float:
        """양자 상호 정보"""
        rho_AB = state_AB.rho
        
        # 부분 추적
        rho_A = QuantumInformation.partial_trace(rho_AB, dim_A, dim_B, trace_over='B')
        rho_B = QuantumInformation.partial_trace(rho_AB, dim_A, dim_B, trace_over='A')
        
        state_A = QuantumState(rho_A)
        state_B = QuantumState(rho_B)
        
        S_A = QuantumInformation.von_neumann_entropy(state_A)
        S_B = QuantumInformation.von_neumann_entropy(state_B)
        S_AB = QuantumInformation.von_neumann_entropy(state_AB)
        
        return S_A + S_B - S_AB
    
    @staticmethod
    def partial_trace(rho: np.ndarray, dim_A: int, dim_B: int, 
                     trace_over: str = 'B') -> np.ndarray:
        """부분 추적"""
        rho = rho.reshape(dim_A, dim_B, dim_A, dim_B)
        
        if trace_over == 'B':
            return np.trace(rho, axis1=1, axis2=3)
        elif trace_over == 'A':
            return np.trace(rho, axis1=0, axis2=2)
        else:
            raise ValueError("trace_over must be 'A' or 'B'")
    
    @staticmethod
    def entanglement_entropy(state_AB: QuantumState, 
                           dim_A: int, dim_B: int) -> float:
        """얽힘 엔트로피"""
        rho_A = QuantumInformation.partial_trace(state_AB.rho, dim_A, dim_B, 'B')
        state_A = QuantumState(rho_A)
        return QuantumInformation.von_neumann_entropy(state_A)

class QuantumDistances:
    """양자 거리와 발산 측도들"""
    
    @staticmethod
    def trace_distance(state1: QuantumState, state2: QuantumState) -> float:
        """추적 거리"""
        diff = state1.rho - state2.rho
        eigenvals = np.real(np.linalg.eigvals(diff @ diff.conj().T))
        return 0.5 * np.sum(np.sqrt(eigenvals))
    
    @staticmethod
    def fidelity(state1: QuantumState, state2: QuantumState) -> float:
        """충실도"""
        rho, sigma = state1.rho, state2.rho
        
        # sqrt(rho) 계산
        eigenvals, eigenvecs = np.linalg.eigh(rho)
        eigenvals = np.maximum(eigenvals, 0)
        sqrt_rho = eigenvecs @ np.diag(np.sqrt(eigenvals)) @ eigenvecs.conj().T
        
        # sqrt(sqrt(rho) * sigma * sqrt(rho)) 계산
        intermediate = sqrt_rho @ sigma @ sqrt_rho
        eigenvals_int = np.real(np.linalg.eigvals(intermediate))
        eigenvals_int = np.maximum(eigenvals_int, 0)
        
        return np.sum(np.sqrt(eigenvals_int))
    
    @staticmethod
    def bures_distance(state1: QuantumState, state2: QuantumState) -> float:
        """부레스 거리"""
        F = QuantumDistances.fidelity(state1, state2)
        return np.sqrt(2 * (1 - F))
    
    @staticmethod
    def quantum_js_divergence(state1: QuantumState, state2: QuantumState) -> float:
        """양자 젠슨-샤논 발산"""
        rho, sigma = state1.rho, state2.rho
        mixed_state = QuantumState(0.5 * (rho + sigma))
        
        S_mix = QuantumInformation.von_neumann_entropy(mixed_state)
        S_rho = QuantumInformation.von_neumann_entropy(state1)
        S_sigma = QuantumInformation.von_neumann_entropy(state2)
        
        return S_mix - 0.5 * (S_rho + S_sigma)
    
    @staticmethod
    def quantum_chi_squared(state1: QuantumState, state2: QuantumState) -> float:
        """양자 χ² 발산 (근사)"""
        rho, sigma = state1.rho, state2.rho
        
        # σ^(-1/2) 계산
        eigenvals, eigenvecs = np.linalg.eigh(sigma)
        eigenvals_inv = np.where(eigenvals > 1e-12, 1/eigenvals, 0)
        sigma_inv_sqrt = eigenvecs @ np.diag(np.sqrt(eigenvals_inv)) @ eigenvecs.conj().T
        
        # χ² 발산 계산
        diff = sigma_inv_sqrt @ (rho - sigma) @ sigma_inv_sqrt
        return np.real(np.trace(diff @ diff))

class QuantumFisherInformation:
    """양자 피셔 정보"""
    
    @staticmethod
    def symmetric_logarithmic_derivative(rho: np.ndarray, 
                                       drho_dtheta: np.ndarray) -> np.ndarray:
        """대칭 로그 미분 계산"""
        # L such that drho/dtheta = (L*rho + rho*L)/2
        # 이는 일반적으로 복잡한 최적화 문제
        
        # 간단한 근사: rho가 가역인 경우
        try:
            rho_inv = np.linalg.pinv(rho)
            L = 2 * rho_inv @ drho_dtheta
            return L
        except:
            return np.zeros_like(rho)
    
    @staticmethod
    def quantum_fisher_information(state_parameterized: Callable[[float], QuantumState],
                                 theta: float, delta: float = 1e-6) -> float:
        """양자 피셔 정보 (수치적 계산)"""
        # 수치적 미분으로 drho/dtheta 계산
        state_plus = state_parameterized(theta + delta)
        state_minus = state_parameterized(theta - delta)
        
        drho_dtheta = (state_plus.rho - state_minus.rho) / (2 * delta)
        
        state_theta = state_parameterized(theta)
        rho = state_theta.rho
        
        # 대칭 로그 미분
        L = QuantumFisherInformation.symmetric_logarithmic_derivative(rho, drho_dtheta)
        
        # 양자 피셔 정보
        return np.real(np.trace(rho @ L @ L))

class QuantumGeometry:
    """양자 기하학 관련 계산"""
    
    @staticmethod
    def fubini_study_metric(psi1: np.ndarray, psi2: np.ndarray) -> float:
        """푸부니-스투디 메트릭 (infinitesimal distance)"""
        psi1 = psi1 / np.linalg.norm(psi1)
        psi2 = psi2 / np.linalg.norm(psi2)
        
        # |<psi1|psi2>|^2
        overlap_squared = np.abs(np.vdot(psi1, psi2))**2
        
        # Fubini-Study distance^2 = 2(1 - |<psi1|psi2>|^2)
        return 2 * (1 - overlap_squared)
    
    @staticmethod
    def berry_phase(states: List[np.ndarray]) -> float:
        """베리 위상 계산 (닫힌 경로)"""
        phase = 0.0
        n_states = len(states)
        
        for i in range(n_states):
            psi1 = states[i] / np.linalg.norm(states[i])
            psi2 = states[(i + 1) % n_states] / np.linalg.norm(states[(i + 1) % n_states])
            
            # 위상 인수
            overlap = np.vdot(psi1, psi2)
            phase += np.angle(overlap)
        
        return np.mod(phase, 2 * np.pi)
    
    @staticmethod
    def quantum_metric_tensor(state_family: Callable[[np.ndarray], np.ndarray],
                            params: np.ndarray, delta: float = 1e-6) -> np.ndarray:
        """양자 메트릭 텐서 (수치적 계산)"""
        n_params = len(params)
        metric = np.zeros((n_params, n_params))
        
        for i in range(n_params):
            for j in range(n_params):
                # 편미분 계산
                params_ij = params.copy()
                params_i = params.copy()
                params_j = params.copy()
                params_base = params.copy()
                
                params_ij[i] += delta
                params_ij[j] += delta
                params_i[i] += delta
                params_j[j] += delta
                
                psi_ij = state_family(params_ij)
                psi_i = state_family(params_i)
                psi_j = state_family(params_j)
                psi_base = state_family(params_base)
                
                # 2차 편미분의 실부
                overlap_ij = np.vdot(psi_base, psi_ij)
                overlap_i = np.vdot(psi_base, psi_i)
                overlap_j = np.vdot(psi_base, psi_j)
                overlap_base = np.vdot(psi_base, psi_base)
                
                second_deriv = (overlap_ij - overlap_i - overlap_j + overlap_base) / (delta**2)
                metric[i, j] = np.real(second_deriv)
        
        return metric

def demonstrate_quantum_states():
    """양자 상태와 블로흐 구 시연"""
    print("=== 양자 상태와 블로흐 구 ===")
    
    # 다양한 양자 상태들
    states = {}
    
    # 순수 상태들
    states['|0⟩'] = QuantumState.pure_state([1, 0])
    states['|1⟩'] = QuantumState.pure_state([0, 1])
    states['|+⟩'] = QuantumState.pure_state([1/np.sqrt(2), 1/np.sqrt(2)])
    states['|-⟩'] = QuantumState.pure_state([1/np.sqrt(2), -1/np.sqrt(2)])
    states['|+i⟩'] = QuantumState.pure_state([1/np.sqrt(2), 1j/np.sqrt(2)])
    
    # 혼합 상태들
    states['최대혼합'] = QuantumState.maximally_mixed(2)
    states['부분혼합'] = QuantumState(0.7 * np.array([[1, 0], [0, 0]]) + 
                                   0.3 * np.array([[0, 0], [0, 1]]))
    
    plt.figure(figsize=(15, 10))
    
    # 블로흐 구 시각화
    ax = plt.subplot(2, 3, 1, projection='3d')
    
    # 단위구 그리기
    u = np.linspace(0, 2 * np.pi, 50)
    v = np.linspace(0, np.pi, 50)
    x_sphere = np.outer(np.cos(u), np.sin(v))
    y_sphere = np.outer(np.sin(u), np.sin(v))
    z_sphere = np.outer(np.ones(np.size(u)), np.cos(v))
    
    ax.plot_surface(x_sphere, y_sphere, z_sphere, alpha=0.1, color='gray')
    
    # 좌표축
    ax.plot([0, 1.2], [0, 0], [0, 0], 'r-', linewidth=2, label='X')
    ax.plot([0, 0], [0, 1.2], [0, 0], 'g-', linewidth=2, label='Y')
    ax.plot([0, 0], [0, 0], [0, 1.2], 'b-', linewidth=2, label='Z')
    
    # 상태들의 블로흐 벡터
    colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink']
    
    for i, (name, state) in enumerate(states.items()):
        if state.dim == 2:
            try:
                bloch_vec = state.bloch_vector()
                ax.scatter(bloch_vec[0], bloch_vec[1], bloch_vec[2], 
                          s=100, c=colors[i % len(colors)], label=name)
                
                # 원점에서 벡터로 선 그리기
                ax.plot([0, bloch_vec[0]], [0, bloch_vec[1]], [0, bloch_vec[2]], 
                       color=colors[i % len(colors)], alpha=0.6)
            except:
                pass
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('블로흐 구')
    ax.legend()
    
    # 순도 비교
    plt.subplot(2, 3, 2)
    state_names = list(states.keys())
    purities = [states[name].purity() for name in state_names]
    
    plt.bar(range(len(state_names)), purities, alpha=0.7)
    plt.xticks(range(len(state_names)), state_names, rotation=45)
    plt.ylabel('순도')
    plt.title('양자 상태의 순도')
    plt.grid(True)
    
    # 엔트로피 비교
    plt.subplot(2, 3, 3)
    entropies = [QuantumInformation.von_neumann_entropy(states[name]) 
                for name in state_names]
    
    plt.bar(range(len(state_names)), entropies, alpha=0.7, color='orange')
    plt.xticks(range(len(state_names)), state_names, rotation=45)
    plt.ylabel('폰 노이만 엔트로피')
    plt.title('양자 엔트로피')
    plt.grid(True)
    
    # 거리 행렬 (충실도)
    plt.subplot(2, 3, 4)
    n_states = len(state_names)
    fidelity_matrix = np.zeros((n_states, n_states))
    
    for i in range(n_states):
        for j in range(n_states):
            fidelity_matrix[i, j] = QuantumDistances.fidelity(
                states[state_names[i]], states[state_names[j]])
    
    im = plt.imshow(fidelity_matrix, cmap='viridis', vmin=0, vmax=1)
    plt.colorbar(im)
    plt.xticks(range(n_states), state_names, rotation=45)
    plt.yticks(range(n_states), state_names)
    plt.title('충실도 행렬')
    
    # 거리 행렬 (추적 거리)
    plt.subplot(2, 3, 5)
    trace_distance_matrix = np.zeros((n_states, n_states))
    
    for i in range(n_states):
        for j in range(n_states):
            trace_distance_matrix[i, j] = QuantumDistances.trace_distance(
                states[state_names[i]], states[state_names[j]])
    
    im2 = plt.imshow(trace_distance_matrix, cmap='plasma', vmin=0, vmax=1)
    plt.colorbar(im2)
    plt.xticks(range(n_states), state_names, rotation=45)
    plt.yticks(range(n_states), state_names)
    plt.title('추적 거리 행렬')
    
    # 열적 상태 분석
    plt.subplot(2, 3, 6)
    
    # 간단한 해밀토니안 (스핀-z)
    H = np.array([[1, 0], [0, -1]])
    temperatures = np.linspace(0.1, 5, 50)
    thermal_entropies = []
    thermal_purities = []
    
    for T in temperatures:
        beta = 1 / T
        thermal_state = QuantumState.thermal_state(H, beta)
        thermal_entropies.append(QuantumInformation.von_neumann_entropy(thermal_state))
        thermal_purities.append(thermal_state.purity())
    
    plt.plot(temperatures, thermal_entropies, 'b-', linewidth=2, label='엔트로피')
    plt.plot(temperatures, thermal_purities, 'r-', linewidth=2, label='순도')
    plt.xlabel('온도')
    plt.ylabel('값')
    plt.title('열적 상태의 온도 의존성')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    # 수치 결과 출력
    print("\n상태별 특성:")
    for name, state in states.items():
        print(f"{name}:")
        print(f"  순도: {state.purity():.4f}")
        print(f"  엔트로피: {QuantumInformation.von_neumann_entropy(state):.4f}")
        if state.dim == 2:
            try:
                bloch_vec = state.bloch_vector()
                print(f"  블로흐 벡터: [{bloch_vec[0]:.3f}, {bloch_vec[1]:.3f}, {bloch_vec[2]:.3f}]")
            except:
                pass
        print()

def demonstrate_quantum_entanglement():
    """양자 얽힘과 측정 시연"""
    print("\n=== 양자 얽힘과 측정 ===")
    
    # 다양한 2-큐비트 상태들
    states_2qubit = {}
    
    # 분리가능 상태
    states_2qubit['분리가능'] = QuantumState(np.kron(
        np.array([[1, 0], [0, 0]]),  # |0⟩⟨0|
        np.array([[1, 0], [0, 0]])   # |0⟩⟨0|
    ))
    
    # 벨 상태들
    bell_00 = np.array([1, 0, 0, 1]) / np.sqrt(2)  # (|00⟩ + |11⟩)/√2
    bell_01 = np.array([0, 1, 1, 0]) / np.sqrt(2)  # (|01⟩ + |10⟩)/√2
    bell_10 = np.array([1, 0, 0, -1]) / np.sqrt(2) # (|00⟩ - |11⟩)/√2
    bell_11 = np.array([0, 1, -1, 0]) / np.sqrt(2) # (|01⟩ - |10⟩)/√2
    
    states_2qubit['Φ⁺'] = QuantumState.pure_state(bell_00)
    states_2qubit['Ψ⁺'] = QuantumState.pure_state(bell_01)
    states_2qubit['Φ⁻'] = QuantumState.pure_state(bell_10)
    states_2qubit['Ψ⁻'] = QuantumState.pure_state(bell_11)
    
    # 부분적으로 얽힌 상태
    partial_entangled = np.array([np.sqrt(0.7), 0, 0, np.sqrt(0.3)])
    states_2qubit['부분얽힘'] = QuantumState.pure_state(partial_entangled)
    
    # 베르너 상태 (혼합 얽힘 상태)
    p = 0.7
    werner_state = p * np.outer(bell_00.conj(), bell_00) + (1-p) * np.eye(4)/4
    states_2qubit['베르너'] = QuantumState(werner_state)
    
    plt.figure(figsize=(15, 10))
    
    # 얽힘 엔트로피
    plt.subplot(2, 3, 1)
    state_names = list(states_2qubit.keys())
    entanglement_entropies = []
    
    for name in state_names:
        state = states_2qubit[name]
        ent_entropy = QuantumInformation.entanglement_entropy(state, 2, 2)
        entanglement_entropies.append(ent_entropy)
    
    plt.bar(range(len(state_names)), entanglement_entropies, alpha=0.7)
    plt.xticks(range(len(state_names)), state_names, rotation=45)
    plt.ylabel('얽힘 엔트로피')
    plt.title('2-큐비트 상태의 얽힘 엔트로피')
    plt.grid(True)
    
    # 상호 정보
    plt.subplot(2, 3, 2)
    mutual_informations = []
    
    for name in state_names:
        state = states_2qubit[name]
        mutual_info = QuantumInformation.quantum_mutual_information(state, 2, 2)
        mutual_informations.append(mutual_info)
    
    plt.bar(range(len(state_names)), mutual_informations, alpha=0.7, color='orange')
    plt.xticks(range(len(state_names)), state_names, rotation=45)
    plt.ylabel('양자 상호 정보')
    plt.title('2-큐비트 상태의 상호 정보')
    plt.grid(True)
    
    # 순도 vs 얽힘 엔트로피
    plt.subplot(2, 3, 3)
    purities = [states_2qubit[name].purity() for name in state_names]
    
    plt.scatter(purities, entanglement_entropies, s=100, alpha=0.7)
    for i, name in enumerate(state_names):
        plt.annotate(name, (purities[i], entanglement_entropies[i]), 
                    xytext=(5, 5), textcoords='offset points')
    
    plt.xlabel('순도')
    plt.ylabel('얽힘 엔트로피')
    plt.title('순도 vs 얽힘 엔트로피')
    plt.grid(True)
    
    # 베르너 상태의 매개변수 의존성
    plt.subplot(2, 3, 4)
    p_values = np.linspace(0, 1, 50)
    werner_entropies = []
    werner_purities = []
    werner_mutual_infos = []
    
    for p in p_values:
        werner = p * np.outer(bell_00.conj(), bell_00) + (1-p) * np.eye(4)/4
        state = QuantumState(werner)
        
        werner_entropies.append(QuantumInformation.entanglement_entropy(state, 2, 2))
        werner_purities.append(state.purity())
        werner_mutual_infos.append(QuantumInformation.quantum_mutual_information(state, 2, 2))
    
    plt.plot(p_values, werner_entropies, 'b-', linewidth=2, label='얽힘 엔트로피')
    plt.plot(p_values, werner_mutual_infos, 'r-', linewidth=2, label='상호 정보')
    plt.xlabel('p (Bell state weight)')
    plt.ylabel('정보량')
    plt.title('베르너 상태의 얽힘 특성')
    plt.legend()
    plt.grid(True)
    
    # 부분 상태들의 스펙트럼
    plt.subplot(2, 3, 5)
    
    # Φ⁺ 상태의 부분 상태 스펙트럼
    bell_state = states_2qubit['Φ⁺']
    rho_A = QuantumInformation.partial_trace(bell_state.rho, 2, 2, 'B')
    eigenvals_A = np.real(np.linalg.eigvals(rho_A))
    eigenvals_A = np.sort(eigenvals_A)[::-1]
    
    plt.bar(range(len(eigenvals_A)), eigenvals_A, alpha=0.7, 
           label='Φ⁺ (최대 얽힘)')
    
    # 부분 얽힘 상태의 부분 상태 스펙트럼
    partial_state = states_2qubit['부분얽힘']
    rho_A_partial = QuantumInformation.partial_trace(partial_state.rho, 2, 2, 'B')
    eigenvals_A_partial = np.real(np.linalg.eigvals(rho_A_partial))
    eigenvals_A_partial = np.sort(eigenvals_A_partial)[::-1]
    
    plt.bar(range(len(eigenvals_A_partial)), eigenvals_A_partial, alpha=0.7, 
           label='부분 얽힌 상태')
    
    plt.xlabel('고유값 순서')
    plt.ylabel('고유값')
    plt.title('축소 밀도 행렬의 스펙트럼')
    plt.legend()
    plt.grid(True)
    
    # 거리 측도들 비교
    plt.subplot(2, 3, 6)
    
    # 기준 상태 (분리가능 상태)
    reference_state = states_2qubit['분리가능']
    
    distances = {
        '추적 거리': [],
        '부레스 거리': [],
        '충실도': []
    }
    
    for name in state_names:
        state = states_2qubit[name]
        distances['추적 거리'].append(QuantumDistances.trace_distance(reference_state, state))
        distances['부레스 거리'].append(QuantumDistances.bures_distance(reference_state, state))
        distances['충실도'].append(1 - QuantumDistances.fidelity(reference_state, state))  # 1-충실도
    
    x = np.arange(len(state_names))
    width = 0.25
    
    for i, (dist_name, values) in enumerate(distances.items()):
        plt.bar(x + i*width, values, width, alpha=0.7, label=dist_name)
    
    plt.xlabel('상태')
    plt.ylabel('거리')
    plt.title('분리가능 상태로부터의 거리')
    plt.xticks(x + width, state_names, rotation=45)
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    # 수치 결과
    print("\n2-큐비트 상태 분석:")
    for name in state_names:
        state = states_2qubit[name]
        ent_entropy = QuantumInformation.entanglement_entropy(state, 2, 2)
        mutual_info = QuantumInformation.quantum_mutual_information(state, 2, 2)
        purity = state.purity()
        
        print(f"{name}:")
        print(f"  얽힘 엔트로피: {ent_entropy:.4f}")
        print(f"  상호 정보: {mutual_info:.4f}")
        print(f"  순도: {purity:.4f}")
        print()

def demonstrate_berry_phase():
    """베리 위상과 기하학적 위상 시연"""
    print("\n=== 베리 위상과 기하학적 위상 ===")
    
    # 스핀-1/2 시스템의 자기장 회전
    def spin_state(theta, phi):
        """구면좌표계에서 스핀 상태"""
        return np.array([np.cos(theta/2), 
                        np.exp(1j*phi) * np.sin(theta/2)])
    
    # 위도 고정, 경도 변화 (베리 위상 계산)
    n_points = 100
    fixed_theta = np.pi/3  # 60도 위도
    phis = np.linspace(0, 2*np.pi, n_points)
    
    states_circle = [spin_state(fixed_theta, phi) for phi in phis]
    berry_phase = QuantumGeometry.berry_phase(states_circle)
    
    print(f"θ = {fixed_theta:.3f}에서 φ 원주를 따른 베리 위상: {berry_phase:.6f}")
    print(f"이론값: π(1 - cos(θ)) = {np.pi * (1 - np.cos(fixed_theta)):.6f}")
    
    plt.figure(figsize=(15, 10))
    
    # 구면에서의 경로
    ax = plt.subplot(2, 3, 1, projection='3d')
    
    # 단위구
    u = np.linspace(0, 2 * np.pi, 50)
    v = np.linspace(0, np.pi, 50)
    x_sphere = np.outer(np.cos(u), np.sin(v))
    y_sphere = np.outer(np.sin(u), np.sin(v))
    z_sphere = np.outer(np.ones(np.size(u)), np.cos(v))
    
    ax.plot_surface(x_sphere, y_sphere, z_sphere, alpha=0.1, color='gray')
    
    # 베리 위상 경로
    x_path = np.sin(fixed_theta) * np.cos(phis)
    y_path = np.sin(fixed_theta) * np.sin(phis)
    z_path = np.cos(fixed_theta) * np.ones_like(phis)
    
    ax.plot(x_path, y_path, z_path, 'r-', linewidth=3, label='베리 경로')
    ax.scatter([0], [0], [1], s=100, c='blue', label='북극')
    ax.scatter([0], [0], [-1], s=100, c='green', label='남극')
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('블로흐 구에서의 베리 경로')
    ax.legend()
    
    # 다양한 위도에서의 베리 위상
    plt.subplot(2, 3, 2)
    
    thetas = np.linspace(0.1, np.pi-0.1, 50)
    berry_phases_theory = []
    berry_phases_numerical = []
    
    for theta in thetas:
        # 이론값
        berry_theory = np.pi * (1 - np.cos(theta))
        berry_phases_theory.append(berry_theory)
        
        # 수치 계산
        phis_theta = np.linspace(0, 2*np.pi, 100)
        states_theta = [spin_state(theta, phi) for phi in phis_theta]
        berry_numerical = QuantumGeometry.berry_phase(states_theta)
        berry_phases_numerical.append(berry_numerical)
    
    plt.plot(thetas, berry_phases_theory, 'b-', linewidth=2, label='이론값')
    plt.plot(thetas, berry_phases_numerical, 'ro', markersize=4, alpha=0.7, label='수치 계산')
    plt.axhline(y=np.pi, color='red', linestyle='--', alpha=0.5, label='π')
    plt.axhline(y=2*np.pi, color='red', linestyle='--', alpha=0.5, label='2π')
    
    plt.xlabel('θ (위도)')
    plt.ylabel('베리 위상')
    plt.title('위도에 따른 베리 위상')
    plt.legend()
    plt.grid(True)
    
    # 푸부니-스투디 메트릭
    plt.subplot(2, 3, 3)
    
    # 두 근처 상태 간의 푸부니-스투디 거리
    theta_center = np.pi/2
    phi_center = 0
    
    delta_range = np.logspace(-3, -1, 20)
    fs_distances = []
    
    for delta in delta_range:
        state1 = spin_state(theta_center, phi_center)
        state2 = spin_state(theta_center + delta, phi_center)
        
        fs_dist = QuantumGeometry.fubini_study_metric(state1, state2)
        fs_distances.append(np.sqrt(fs_dist))
    
    plt.loglog(delta_range, fs_distances, 'bo-', label='수치 계산')
    plt.loglog(delta_range, 2*delta_range, 'r--', label='2δ (이론적 기울기)')
    
    plt.xlabel('매개변수 변화 δ')
    plt.ylabel('푸부니-스투디 거리')
    plt.title('푸부니-스투디 메트릭')
    plt.legend()
    plt.grid(True)
    
    # 위상 축적
    plt.subplot(2, 3, 4)
    
    # 경로를 따른 위상 축적
    n_steps = 100
    phis_acc = np.linspace(0, 2*np.pi, n_steps)
    
    dynamic_phases = []
    geometric_phases = []
    
    for i in range(len(phis_acc)):
        # 부분 경로
        partial_phis = phis_acc[:i+1]
        partial_states = [spin_state(fixed_theta, phi) for phi in partial_phis]
        
        if len(partial_states) > 1:
            # 기하학적 위상 (베리 위상)
            if i == len(phis_acc) - 1:  # 닫힌 경로
                geom_phase = QuantumGeometry.berry_phase(partial_states)
            else:
                geom_phase = 0  # 열린 경로는 베리 위상 정의되지 않음
            
            geometric_phases.append(geom_phase)
        else:
            geometric_phases.append(0)
        
        # 동역학적 위상 (여기서는 0으로 가정)
        dynamic_phases.append(0)
    
    plt.plot(phis_acc, geometric_phases, 'r-', linewidth=2, label='기하학적 위상')
    plt.plot(phis_acc, dynamic_phases, 'b-', linewidth=2, label='동역학적 위상')
    
    plt.xlabel('경로 매개변수 φ')
    plt.ylabel('위상')
    plt.title('경로를 따른 위상 축적')
    plt.legend()
    plt.grid(True)
    
    # 고체 각과 베리 위상
    plt.subplot(2, 3, 5)
    
    # 다양한 경로에 대한 베리 위상과 둘러싸는 고체각
    theta_values = np.linspace(0.1, np.pi-0.1, 20)
    solid_angles = []
    berry_phases_paths = []
    
    for theta in theta_values:
        # 고체각 (구면 모자의 고체각)
        solid_angle = 2 * np.pi * (1 - np.cos(theta))
        solid_angles.append(solid_angle)
        
        # 베리 위상
        berry_phase = np.pi * (1 - np.cos(theta))
        berry_phases_paths.append(berry_phase)
    
    plt.plot(solid_angles, berry_phases_paths, 'go-', linewidth=2)
    plt.plot([0, 4*np.pi], [0, 2*np.pi], 'r--', alpha=0.7, label='베리 위상 = 고체각/2')
    
    plt.xlabel('고체각')
    plt.ylabel('베리 위상')
    plt.title('고체각과 베리 위상의 관계')
    plt.legend()
    plt.grid(True)
    
    # 베리 곡률
    plt.subplot(2, 3, 6)
    
    # 구면에서의 베리 곡률 시각화
    theta_grid = np.linspace(0.1, np.pi-0.1, 20)
    phi_grid = np.linspace(0, 2*np.pi, 20)
    THETA, PHI = np.meshgrid(theta_grid, phi_grid)
    
    # 베리 곡률 = sin(θ)/2 (구면에서)
    berry_curvature = np.sin(THETA) / 2
    
    plt.contourf(PHI, THETA, berry_curvature, levels=20, cmap='viridis')
    plt.colorbar(label='베리 곡률')
    plt.xlabel('φ')
    plt.ylabel('θ')
    plt.title('구면에서의 베리 곡률')
    
    plt.tight_layout()
    plt.show()

def demonstrate_quantum_fisher_information():
    """양자 피셔 정보 시연"""
    print("\n=== 양자 피셔 정보 ===")
    
    # 매개변수화된 양자 상태 예제들
    
    # 1. 회전된 스핀 상태
    def rotated_spin_state(theta):
        """θ만큼 회전된 스핀-1/2 상태"""
        return QuantumState.pure_state([np.cos(theta/2), np.sin(theta/2)])
    
    # 2. 압축된 스핀 상태 (squeezed)
    def squeezed_state(r):
        """압축 매개변수 r을 가진 상태"""
        psi = np.array([np.cosh(r/2), np.sinh(r/2)])
        return QuantumState.pure_state(psi / np.linalg.norm(psi))
    
    # 3. 열적 상태
    def thermal_state_param(beta):
        """온도 매개변수를 가진 열적 상태"""
        H = np.array([[1, 0], [0, -1]])  # σ_z
        return QuantumState.thermal_state(H, beta)
    
    plt.figure(figsize=(15, 10))
    
    # 회전 스핀 상태의 양자 피셔 정보
    plt.subplot(2, 3, 1)
    
    thetas = np.linspace(0, 2*np.pi, 50)
    qfi_rotation = []
    
    for theta in thetas:
        qfi = QuantumFisherInformation.quantum_fisher_information(
            rotated_spin_state, theta)
        qfi_rotation.append(qfi)
    
    plt.plot(thetas, qfi_rotation, 'b-', linewidth=2)
    plt.axhline(y=4, color='red', linestyle='--', label='이론값 (4)')
    plt.xlabel('회전각 θ')
    plt.ylabel('양자 피셔 정보')
    plt.title('회전 스핀 상태의 QFI')
    plt.legend()
    plt.grid(True)
    
    # 압축 상태의 양자 피셔 정보
    plt.subplot(2, 3, 2)
    
    rs = np.linspace(-2, 2, 30)
    qfi_squeezed = []
    
    for r in rs:
        try:
            qfi = QuantumFisherInformation.quantum_fisher_information(
                squeezed_state, r)
            qfi_squeezed.append(qfi)
        except:
            qfi_squeezed.append(0)
    
    plt.plot(rs, qfi_squeezed, 'g-', linewidth=2)
    plt.xlabel('압축 매개변수 r')
    plt.ylabel('양자 피셔 정보')
    plt.title('압축 상태의 QFI')
    plt.grid(True)
    
    # 열적 상태의 양자 피셔 정보
    plt.subplot(2, 3, 3)
    
    betas = np.linspace(0.1, 5, 50)
    qfi_thermal = []
    classical_fi_thermal = []
    
    for beta in betas:
        # 양자 피셔 정보
        qfi = QuantumFisherInformation.quantum_fisher_information(
            thermal_state_param, beta)
        qfi_thermal.append(qfi)
        
        # 고전 피셔 정보 (근사)
        # 열적 상태의 고전 피셔 정보는 더 작음
        classical_fi = qfi * np.tanh(beta)**2  # 근사
        classical_fi_thermal.append(classical_fi)
    
    plt.plot(betas, qfi_thermal, 'r-', linewidth=2, label='양자 피셔 정보')
    plt.plot(betas, classical_fi_thermal, 'b--', linewidth=2, label='고전 피셔 정보 (근사)')
    plt.xlabel('역온도 β')
    plt.ylabel('피셔 정보')
    plt.title('열적 상태의 피셔 정보')
    plt.legend()
    plt.grid(True)
    
    # 코히런트 상태의 위상 추정
    plt.subplot(2, 3, 4)
    
    # 코히런트 상태 |α⟩ = |α e^{iφ}⟩에서 위상 φ 추정
    alpha = 2.0
    phases = np.linspace(0, 2*np.pi, 50)
    
    def coherent_state(phi):
        """위상 φ를 가진 코히런트 상태 (2-레벨 근사)"""
        # 간단한 2-레벨 근사
        alpha_complex = alpha * np.exp(1j * phi)
        psi = np.array([1, alpha_complex]) / np.sqrt(1 + abs(alpha_complex)**2)
        return QuantumState.pure_state(psi)
    
    qfi_coherent = []
    for phi in phases:
        qfi = QuantumFisherInformation.quantum_fisher_information(
            coherent_state, phi)
        qfi_coherent.append(qfi)
    
    plt.plot(phases, qfi_coherent, 'purple', linewidth=2)
    plt.axhline(y=4*alpha**2, color='orange', linestyle='--', 
               label=f'이론값 (4α² = {4*alpha**2})')
    plt.xlabel('위상 φ')
    plt.ylabel('양자 피셔 정보')
    plt.title('코히런트 상태의 위상 추정 QFI')
    plt.legend()
    plt.grid(True)
    
    # 하이젠베르크 한계 vs 표준 양자 한계
    plt.subplot(2, 3, 5)
    
    n_particles = np.arange(1, 21)
    heisenberg_limit = 1 / n_particles**2  # Δφ ∝ 1/N
    standard_quantum_limit = 1 / n_particles  # Δφ ∝ 1/√N
    
    plt.loglog(n_particles, heisenberg_limit, 'r-', linewidth=2, 
              label='하이젠베르크 한계 (1/N²)')
    plt.loglog(n_particles, standard_quantum_limit, 'b--', linewidth=2, 
              label='표준 양자 한계 (1/N)')
    
    plt.xlabel('입자 수 N')
    plt.ylabel('위상 불확실성 Δφ')
    plt.title('양자 센싱 한계들')
    plt.legend()
    plt.grid(True)
    
    # 스핀 압축과 피셔 정보
    plt.subplot(2, 3, 6)
    
    # 집단 스핀 상태에서의 압축
    N_spins = np.arange(1, 21)
    classical_variance = 0.25 * N_spins  # N/4 (코히런트 스핀 상태)
    squeezed_variance = 0.25 * N_spins**0.5  # ∝ √N (압축된 상태)
    
    plt.semilogy(N_spins, classical_variance, 'b-', linewidth=2, 
                label='코히런트 스핀 상태')
    plt.semilogy(N_spins, squeezed_variance, 'r-', linewidth=2, 
                label='압축된 스핀 상태')
    
    plt.xlabel('스핀 수 N')
    plt.ylabel('분산')
    plt.title('집단 스핀 상태의 압축')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    print(f"양자 피셔 정보 분석 완료!")
    print(f"회전 상태 QFI (평균): {np.mean(qfi_rotation):.4f}")
    print(f"코히런트 상태 QFI (평균): {np.mean(qfi_coherent):.4f}")
    print(f"이론적 하이젠베르크 한계: 1/N² 스케일링")

def main():
    """메인 실행 함수"""
    print("Day 82: 양자 정보기하학")
    print("=" * 50)
    
    # 양자 상태와 블로흐 구
    demonstrate_quantum_states()
    
    # 양자 얽힘과 측정
    demonstrate_quantum_entanglement()
    
    # 베리 위상과 기하학적 위상
    demonstrate_berry_phase()
    
    # 양자 피셔 정보
    demonstrate_quantum_fisher_information()
    
    print("\n양자 정보기하학 학습 완료!")
    print("양자 상태의 기하학적 구조와 정보 이론적 성질을 이해했습니다.")

if __name__ == "__main__":
    main()