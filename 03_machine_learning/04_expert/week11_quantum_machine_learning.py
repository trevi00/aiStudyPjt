"""
11주차: 양자 머신러닝 (Quantum Machine Learning)

이 모듈은 양자 컴퓨팅과 머신러닝의 융합 분야를 다룹니다.
양자 컴퓨팅 기초부터 실용적인 양자 머신러닝 알고리즘까지 포괄합니다.

주요 내용:
- 양자 컴퓨팅 기초
- 양자 알고리즘 (Grover, Shor)
- 양자 머신러닝 알고리즘
- NISQ 시대의 하이브리드 알고리즘
- Qiskit 실습
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple, Dict, Optional, Callable, Union
from dataclasses import dataclass
import warnings
import logging
from abc import ABC, abstractmethod

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister, transpile
    from qiskit.circuit import Parameter, ParameterVector
    from qiskit.algorithms import VQE
    from qiskit.algorithms.optimizers import SPSA, COBYLA
    from qiskit_machine_learning.algorithms import VQC
    from qiskit_machine_learning.neural_networks import CircuitQNN
    QISKIT_AVAILABLE = True
except ImportError:
    QISKIT_AVAILABLE = False
    logger.warning("Qiskit not available. Using simulation implementations.")

try:
    import scipy
    from scipy.optimize import minimize
    from scipy.linalg import eigh
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

@dataclass
class QuantumState:
    """양자 상태를 표현하는 클래스"""
    amplitudes: np.ndarray
    n_qubits: int
    
    def __post_init__(self):
        self.amplitudes = np.array(self.amplitudes, dtype=complex)
        assert len(self.amplitudes) == 2**self.n_qubits
        
    def normalize(self):
        """상태 벡터 정규화"""
        norm = np.sqrt(np.sum(np.abs(self.amplitudes)**2))
        self.amplitudes /= norm
        
    def measure_probability(self, state_index: int) -> float:
        """특정 상태의 측정 확률"""
        return np.abs(self.amplitudes[state_index])**2
    
    def get_classical_probabilities(self) -> np.ndarray:
        """모든 고전 상태의 확률 분포"""
        return np.abs(self.amplitudes)**2

class QuantumComputingBasics:
    """양자 컴퓨팅 기초 구현"""
    
    def __init__(self):
        self.name = "QuantumComputingBasics"
        
    def create_qubit_state(self, alpha: complex, beta: complex) -> QuantumState:
        """단일 큐비트 상태 생성"""
        state = QuantumState([alpha, beta], 1)
        state.normalize()
        return state
    
    def create_superposition_state(self, n_qubits: int) -> QuantumState:
        """균등한 중첩 상태 생성"""
        amplitudes = np.ones(2**n_qubits) / np.sqrt(2**n_qubits)
        return QuantumState(amplitudes, n_qubits)
    
    def apply_pauli_x(self, state: QuantumState, qubit_idx: int = 0) -> QuantumState:
        """파울리 X 게이트 적용 (비트 플립)"""
        n_states = 2**state.n_qubits
        new_amplitudes = state.amplitudes.copy()
        
        for i in range(n_states):
            if (i >> qubit_idx) & 1:
                j = i & ~(1 << qubit_idx)
                new_amplitudes[j], new_amplitudes[i] = new_amplitudes[i], new_amplitudes[j]
        
        return QuantumState(new_amplitudes, state.n_qubits)
    
    def apply_hadamard(self, state: QuantumState, qubit_idx: int = 0) -> QuantumState:
        """하다마드 게이트 적용 (중첩 생성)"""
        new_amplitudes = np.zeros_like(state.amplitudes, dtype=complex)
        
        for i in range(len(state.amplitudes)):
            if (i >> qubit_idx) & 1 == 0:
                j = i | (1 << qubit_idx)
                new_amplitudes[i] += state.amplitudes[i] / np.sqrt(2)
                new_amplitudes[j] += state.amplitudes[i] / np.sqrt(2)
            else:
                j = i & ~(1 << qubit_idx)
                new_amplitudes[j] += state.amplitudes[i] / np.sqrt(2)
                new_amplitudes[i] -= state.amplitudes[i] / np.sqrt(2)
                
        return QuantumState(new_amplitudes, state.n_qubits)
    
    def measure_state(self, state: QuantumState, num_shots: int = 1000) -> Dict[str, int]:
        """양자 상태 측정 시뮬레이션"""
        probabilities = state.get_classical_probabilities()
        outcomes = np.random.choice(len(probabilities), size=num_shots, p=probabilities)
        
        results = {}
        for outcome in outcomes:
            bit_string = format(outcome, f'0{state.n_qubits}b')
            results[bit_string] = results.get(bit_string, 0) + 1
            
        return dict(sorted(results.items()))

class QuantumAlgorithms:
    """고전적인 양자 알고리즘 구현"""
    
    def __init__(self):
        self.name = "QuantumAlgorithms"
        
    def grovers_algorithm_simulation(self, database_size: int, target_item: int, 
                                   max_iterations: int = None) -> Tuple[int, List[float]]:
        """Grover 알고리즘 시뮬레이션"""
        if max_iterations is None:
            max_iterations = int(np.pi/4 * np.sqrt(database_size))
        
        n_qubits = int(np.ceil(np.log2(database_size)))
        state = QuantumState(np.ones(2**n_qubits) / np.sqrt(2**n_qubits), n_qubits)
        
        success_probabilities = []
        
        for iteration in range(max_iterations + 1):
            prob = state.measure_probability(target_item)
            success_probabilities.append(prob)
            
            if iteration < max_iterations:
                state = self._grover_iteration(state, target_item, database_size)
        
        final_measurement = np.random.choice(
            len(state.amplitudes), 
            p=state.get_classical_probabilities()
        )
        
        return final_measurement, success_probabilities
    
    def _grover_iteration(self, state: QuantumState, target: int, db_size: int) -> QuantumState:
        """Grover 반복 연산"""
        amplitudes = state.amplitudes.copy()
        
        amplitudes[target] *= -1
        
        mean_amplitude = np.mean(amplitudes[:db_size])
        for i in range(db_size):
            amplitudes[i] = 2 * mean_amplitude - amplitudes[i]
        
        return QuantumState(amplitudes, state.n_qubits)
    
    def quantum_fourier_transform(self, state: QuantumState) -> QuantumState:
        """양자 푸리에 변환 시뮬레이션"""
        n = state.n_qubits
        N = 2**n
        
        input_amplitudes = state.amplitudes[:N]
        
        output_amplitudes = np.zeros(N, dtype=complex)
        omega = np.exp(2j * np.pi / N)
        
        for k in range(N):
            for j in range(N):
                output_amplitudes[k] += input_amplitudes[j] * (omega ** (-j * k))
        
        output_amplitudes /= np.sqrt(N)
        
        full_amplitudes = np.zeros_like(state.amplitudes)
        full_amplitudes[:N] = output_amplitudes
        
        return QuantumState(full_amplitudes, state.n_qubits)
    
    def shors_algorithm_classical_part(self, N: int) -> List[int]:
        """Shor 알고리즘의 고전적 부분 (소인수분해 전처리)"""
        if N <= 1:
            return []
        
        factors = []
        d = 2
        while d * d <= N:
            while N % d == 0:
                factors.append(d)
                N //= d
            d += 1
        if N > 1:
            factors.append(N)
        
        return factors

class QuantumMachineLearning:
    """양자 머신러닝 알고리즘 구현"""
    
    def __init__(self, n_qubits: int = 4):
        self.n_qubits = n_qubits
        self.name = "QuantumMachineLearning"
    
    def quantum_support_vector_machine(self, X_train: np.ndarray, y_train: np.ndarray,
                                     X_test: np.ndarray, kernel_type: str = 'linear') -> np.ndarray:
        """양자 SVM 시뮬레이션"""
        n_train = len(X_train)
        
        K_train = self._compute_quantum_kernel_matrix(X_train, X_train, kernel_type)
        
        def objective(alpha):
            return 0.5 * np.dot(alpha, np.dot(K_train * np.outer(y_train, y_train), alpha)) - np.sum(alpha)
        
        constraints = {'type': 'eq', 'fun': lambda alpha: np.dot(alpha, y_train)}
        bounds = [(0, 1) for _ in range(n_train)]
        
        if SCIPY_AVAILABLE:
            result = minimize(objective, np.ones(n_train) / n_train, 
                            method='SLSQP', bounds=bounds, constraints=constraints)
            alpha = result.x
        else:
            alpha = np.ones(n_train) / n_train
        
        support_vectors = alpha > 1e-6
        alpha_sv = alpha[support_vectors]
        X_sv = X_train[support_vectors]
        y_sv = y_train[support_vectors]
        
        K_test = self._compute_quantum_kernel_matrix(X_test, X_sv, kernel_type)
        predictions = np.sign(np.dot(K_test, alpha_sv * y_sv))
        
        return predictions
    
    def _compute_quantum_kernel_matrix(self, X1: np.ndarray, X2: np.ndarray, 
                                     kernel_type: str) -> np.ndarray:
        """양자 커널 행렬 계산"""
        if kernel_type == 'linear':
            return np.dot(X1, X2.T)
        elif kernel_type == 'quantum':
            K = np.zeros((len(X1), len(X2)))
            for i, x1 in enumerate(X1):
                for j, x2 in enumerate(X2):
                    K[i, j] = self._quantum_feature_map_overlap(x1, x2)
            return K
        else:
            gamma = 0.1
            K = np.zeros((len(X1), len(X2)))
            for i, x1 in enumerate(X1):
                for j, x2 in enumerate(X2):
                    K[i, j] = np.exp(-gamma * np.linalg.norm(x1 - x2)**2)
            return K
    
    def _quantum_feature_map_overlap(self, x1: np.ndarray, x2: np.ndarray) -> float:
        """양자 특성 맵 오버랩 계산"""
        diff = x1 - x2
        return np.exp(-0.5 * np.sum(diff**2))
    
    def variational_quantum_classifier(self, X_train: np.ndarray, y_train: np.ndarray,
                                     X_test: np.ndarray, n_layers: int = 3) -> Tuple[np.ndarray, List[float]]:
        """변분 양자 분류기"""
        n_features = X_train.shape[1]
        n_params = n_layers * (n_features + self.n_qubits)
        
        params = np.random.uniform(0, 2*np.pi, n_params)
        
        cost_history = []
        learning_rate = 0.01
        n_epochs = 50
        
        for epoch in range(n_epochs):
            predictions = np.array([self._vqc_forward(x, params, n_layers) for x in X_train])
            cost = np.mean((predictions - y_train)**2)
            cost_history.append(cost)
            
            gradients = self._compute_parameter_gradients(X_train, y_train, params, n_layers)
            params -= learning_rate * gradients
        
        test_predictions = np.array([self._vqc_forward(x, params, n_layers) for x in X_test])
        
        return np.sign(test_predictions), cost_history
    
    def _vqc_forward(self, x: np.ndarray, params: np.ndarray, n_layers: int) -> float:
        """VQC 순전파"""
        state = QuantumState(np.zeros(2**self.n_qubits), self.n_qubits)
        state.amplitudes[0] = 1.0
        
        param_idx = 0
        for layer in range(n_layers):
            for i, xi in enumerate(x[:self.n_qubits]):
                angle = xi * params[param_idx]
                state = self._apply_rotation_y(state, i, angle)
                param_idx += 1
            
            for i in range(self.n_qubits):
                angle = params[param_idx]
                state = self._apply_rotation_y(state, i, angle)
                param_idx += 1
        
        return self._measure_expectation_z(state, 0)
    
    def _apply_rotation_y(self, state: QuantumState, qubit_idx: int, angle: float) -> QuantumState:
        """Y 회전 게이트 적용"""
        cos_half = np.cos(angle / 2)
        sin_half = np.sin(angle / 2)
        
        new_amplitudes = state.amplitudes.copy()
        
        for i in range(len(state.amplitudes)):
            if (i >> qubit_idx) & 1 == 0:
                j = i | (1 << qubit_idx)
                old_i, old_j = new_amplitudes[i], new_amplitudes[j]
                new_amplitudes[i] = cos_half * old_i - sin_half * old_j
                new_amplitudes[j] = sin_half * old_i + cos_half * old_j
        
        return QuantumState(new_amplitudes, state.n_qubits)
    
    def _measure_expectation_z(self, state: QuantumState, qubit_idx: int) -> float:
        """Z 측정의 기댓값"""
        expectation = 0.0
        for i, amplitude in enumerate(state.amplitudes):
            prob = np.abs(amplitude)**2
            if (i >> qubit_idx) & 1 == 0:
                expectation += prob
            else:
                expectation -= prob
        return expectation
    
    def _compute_parameter_gradients(self, X: np.ndarray, y: np.ndarray, 
                                   params: np.ndarray, n_layers: int) -> np.ndarray:
        """매개변수 기울기 계산 (매개변수 이동 규칙 사용)"""
        gradients = np.zeros_like(params)
        delta = np.pi / 2
        
        for i in range(len(params)):
            params_plus = params.copy()
            params_minus = params.copy()
            params_plus[i] += delta
            params_minus[i] -= delta
            
            pred_plus = np.mean([(self._vqc_forward(x, params_plus, n_layers) - y[j])**2 
                               for j, x in enumerate(X)])
            pred_minus = np.mean([(self._vqc_forward(x, params_minus, n_layers) - y[j])**2 
                                for j, x in enumerate(X)])
            
            gradients[i] = (pred_plus - pred_minus) / 2
            
        return gradients

class NISQAlgorithms:
    """NISQ 시대 하이브리드 알고리즘"""
    
    def __init__(self, n_qubits: int = 4):
        self.n_qubits = n_qubits
        self.name = "NISQAlgorithms"
    
    def quantum_approximate_optimization(self, cost_hamiltonian: np.ndarray, 
                                       n_layers: int = 2) -> Tuple[np.ndarray, List[float]]:
        """QAOA (Quantum Approximate Optimization Algorithm)"""
        n_params = 2 * n_layers
        params = np.random.uniform(0, 2*np.pi, n_params)
        
        cost_history = []
        
        for iteration in range(30):
            cost = self._evaluate_qaoa_cost(params, cost_hamiltonian, n_layers)
            cost_history.append(cost)
            
            gradients = self._compute_qaoa_gradients(params, cost_hamiltonian, n_layers)
            params -= 0.1 * gradients
        
        final_state = self._qaoa_state_preparation(params, cost_hamiltonian, n_layers)
        
        return final_state.amplitudes, cost_history
    
    def _evaluate_qaoa_cost(self, params: np.ndarray, hamiltonian: np.ndarray, n_layers: int) -> float:
        """QAOA 비용 함수 평가"""
        state = self._qaoa_state_preparation(params, hamiltonian, n_layers)
        n_states = len(state.amplitudes)
        if hamiltonian.shape[0] != n_states:
            hamiltonian_resized = hamiltonian[:n_states, :n_states]
        else:
            hamiltonian_resized = hamiltonian
        return np.real(np.conj(state.amplitudes).T @ hamiltonian_resized @ state.amplitudes)
    
    def _qaoa_state_preparation(self, params: np.ndarray, hamiltonian: np.ndarray, n_layers: int) -> QuantumState:
        """QAOA 상태 준비"""
        n_states = 2**self.n_qubits
        state = QuantumState(np.ones(n_states) / np.sqrt(n_states), self.n_qubits)
        
        for layer in range(n_layers):
            gamma = params[2*layer]
            beta = params[2*layer + 1]
            
            # 해밀토니언 크기를 상태 크기에 맞춤
            if hamiltonian.shape[0] != n_states:
                hamiltonian_resized = hamiltonian[:n_states, :n_states]
            else:
                hamiltonian_resized = hamiltonian
            
            cost_evolution = self._matrix_exponential(-1j * gamma * hamiltonian_resized)
            mixer_matrix = self._create_mixer_hamiltonian()
            mixer_evolution = self._matrix_exponential(-1j * beta * mixer_matrix)
            
            state.amplitudes = cost_evolution @ state.amplitudes
            state.amplitudes = mixer_evolution @ state.amplitudes
        
        return state
    
    def _matrix_exponential(self, matrix: np.ndarray) -> np.ndarray:
        """행렬 지수 계산"""
        if SCIPY_AVAILABLE:
            from scipy.linalg import expm
            return expm(matrix)
        else:
            eigenvals, eigenvecs = np.linalg.eigh(matrix)
            return eigenvecs @ np.diag(np.exp(eigenvals)) @ eigenvecs.T.conj()
    
    def _create_mixer_hamiltonian(self) -> np.ndarray:
        """믹서 해밀토니언 생성"""
        n_states = 2**self.n_qubits
        mixer = np.zeros((n_states, n_states), dtype=complex)
        
        for i in range(n_states):
            for j in range(self.n_qubits):
                flipped = i ^ (1 << j)
                mixer[i, flipped] += 1.0
        
        return mixer
    
    def _compute_qaoa_gradients(self, params: np.ndarray, hamiltonian: np.ndarray, n_layers: int) -> np.ndarray:
        """QAOA 기울기 계산"""
        gradients = np.zeros_like(params)
        delta = 0.01
        
        for i in range(len(params)):
            params_plus = params.copy()
            params_minus = params.copy()
            params_plus[i] += delta
            params_minus[i] -= delta
            
            cost_plus = self._evaluate_qaoa_cost(params_plus, hamiltonian, n_layers)
            cost_minus = self._evaluate_qaoa_cost(params_minus, hamiltonian, n_layers)
            
            gradients[i] = (cost_plus - cost_minus) / (2 * delta)
        
        return gradients
    
    def variational_quantum_eigensolver(self, hamiltonian: np.ndarray, 
                                      n_layers: int = 3) -> Tuple[float, np.ndarray]:
        """VQE (Variational Quantum Eigensolver)"""
        n_params = n_layers * self.n_qubits * 3
        params = np.random.uniform(0, 2*np.pi, n_params)
        
        best_energy = float('inf')
        best_params = params.copy()
        
        for iteration in range(50):
            energy = self._evaluate_vqe_energy(params, hamiltonian, n_layers)
            
            if energy < best_energy:
                best_energy = energy
                best_params = params.copy()
            
            gradients = self._compute_vqe_gradients(params, hamiltonian, n_layers)
            params -= 0.1 * gradients
        
        final_state = self._vqe_state_preparation(best_params, n_layers)
        
        return best_energy, final_state.amplitudes
    
    def _evaluate_vqe_energy(self, params: np.ndarray, hamiltonian: np.ndarray, n_layers: int) -> float:
        """VQE 에너지 평가"""
        state = self._vqe_state_preparation(params, n_layers)
        return np.real(np.conj(state.amplitudes).T @ hamiltonian @ state.amplitudes)
    
    def _vqe_state_preparation(self, params: np.ndarray, n_layers: int) -> QuantumState:
        """VQE 상태 준비 (하드웨어 효율적 ansatz)"""
        n_states = 2**self.n_qubits
        state = QuantumState(np.zeros(n_states), self.n_qubits)
        state.amplitudes[0] = 1.0
        
        param_idx = 0
        for layer in range(n_layers):
            for qubit in range(self.n_qubits):
                for gate in ['RX', 'RY', 'RZ']:
                    angle = params[param_idx]
                    if gate == 'RX':
                        state = self._apply_rotation_x(state, qubit, angle)
                    elif gate == 'RY':
                        state = self._apply_rotation_y(state, qubit, angle)
                    else:
                        state = self._apply_rotation_z(state, qubit, angle)
                    param_idx += 1
        
        return state
    
    def _apply_rotation_x(self, state: QuantumState, qubit_idx: int, angle: float) -> QuantumState:
        """X 회전 게이트"""
        cos_half = np.cos(angle / 2)
        sin_half = -1j * np.sin(angle / 2)
        
        new_amplitudes = state.amplitudes.copy()
        
        for i in range(len(state.amplitudes)):
            if (i >> qubit_idx) & 1 == 0:
                j = i | (1 << qubit_idx)
                old_i, old_j = new_amplitudes[i], new_amplitudes[j]
                new_amplitudes[i] = cos_half * old_i + sin_half * old_j
                new_amplitudes[j] = sin_half * old_i + cos_half * old_j
        
        return QuantumState(new_amplitudes, state.n_qubits)
    
    def _apply_rotation_y(self, state: QuantumState, qubit_idx: int, angle: float) -> QuantumState:
        """Y 회전 게이트"""
        cos_half = np.cos(angle / 2)
        sin_half = np.sin(angle / 2)
        
        new_amplitudes = state.amplitudes.copy()
        
        for i in range(len(state.amplitudes)):
            if (i >> qubit_idx) & 1 == 0:
                j = i | (1 << qubit_idx)
                old_i, old_j = new_amplitudes[i], new_amplitudes[j]
                new_amplitudes[i] = cos_half * old_i - sin_half * old_j
                new_amplitudes[j] = sin_half * old_i + cos_half * old_j
        
        return QuantumState(new_amplitudes, state.n_qubits)
    
    def _apply_rotation_z(self, state: QuantumState, qubit_idx: int, angle: float) -> QuantumState:
        """Z 회전 게이트"""
        phase_0 = np.exp(-1j * angle / 2)
        phase_1 = np.exp(1j * angle / 2)
        
        new_amplitudes = state.amplitudes.copy()
        
        for i in range(len(state.amplitudes)):
            if (i >> qubit_idx) & 1 == 0:
                new_amplitudes[i] *= phase_0
            else:
                new_amplitudes[i] *= phase_1
        
        return QuantumState(new_amplitudes, state.n_qubits)
    
    def _compute_vqe_gradients(self, params: np.ndarray, hamiltonian: np.ndarray, n_layers: int) -> np.ndarray:
        """VQE 기울기 계산"""
        gradients = np.zeros_like(params)
        delta = 0.01
        
        for i in range(len(params)):
            params_plus = params.copy()
            params_minus = params.copy()
            params_plus[i] += delta
            params_minus[i] -= delta
            
            energy_plus = self._evaluate_vqe_energy(params_plus, hamiltonian, n_layers)
            energy_minus = self._evaluate_vqe_energy(params_minus, hamiltonian, n_layers)
            
            gradients[i] = (energy_plus - energy_minus) / (2 * delta)
        
        return gradients

class QuantumCircuitSimulator:
    """양자 회로 시뮬레이터"""
    
    def __init__(self, n_qubits: int):
        self.n_qubits = n_qubits
        self.n_states = 2**n_qubits
        self.state = QuantumState(np.zeros(self.n_states), n_qubits)
        self.state.amplitudes[0] = 1.0
        self.circuit_history = []
    
    def reset(self):
        """회로 초기화"""
        self.state = QuantumState(np.zeros(self.n_states), self.n_qubits)
        self.state.amplitudes[0] = 1.0
        self.circuit_history = []
    
    def h(self, qubit: int):
        """하다마드 게이트"""
        basics = QuantumComputingBasics()
        self.state = basics.apply_hadamard(self.state, qubit)
        self.circuit_history.append(f"H({qubit})")
    
    def x(self, qubit: int):
        """파울리 X 게이트"""
        basics = QuantumComputingBasics()
        self.state = basics.apply_pauli_x(self.state, qubit)
        self.circuit_history.append(f"X({qubit})")
    
    def ry(self, qubit: int, angle: float):
        """Y 회전 게이트"""
        nisq = NISQAlgorithms(self.n_qubits)
        self.state = nisq._apply_rotation_y(self.state, qubit, angle)
        self.circuit_history.append(f"RY({qubit}, {angle:.3f})")
    
    def measure_all(self, shots: int = 1000) -> Dict[str, int]:
        """모든 큐비트 측정"""
        basics = QuantumComputingBasics()
        return basics.measure_state(self.state, shots)
    
    def get_statevector(self) -> np.ndarray:
        """상태 벡터 반환"""
        return self.state.amplitudes
    
    def get_circuit_depth(self) -> int:
        """회로 깊이 반환"""
        return len(self.circuit_history)

def demonstrate_quantum_computing():
    """양자 컴퓨팅 기초 데모"""
    print("=== 양자 컴퓨팅 기초 ===")
    
    basics = QuantumComputingBasics()
    
    print("\n1. 단일 큐비트 상태:")
    qubit = basics.create_qubit_state(1/np.sqrt(2), 1/np.sqrt(2))
    print(f"   |+> 상태: {qubit.amplitudes}")
    
    print("\n2. 하다마드 게이트 적용:")
    zero_state = basics.create_qubit_state(1, 0)
    plus_state = basics.apply_hadamard(zero_state, 0)
    print(f"   H|0> = {plus_state.amplitudes}")
    
    print("\n3. 2큐비트 중첩 상태:")
    superposition = basics.create_superposition_state(2)
    print(f"   균등 중첩: {superposition.amplitudes}")
    
    print("\n4. 측정 결과:")
    measurements = basics.measure_state(superposition, 1000)
    for state, count in list(measurements.items())[:4]:
        print(f"   |{state}>: {count}회 ({count/10:.1f}%)")

def demonstrate_quantum_algorithms():
    """양자 알고리즘 데모"""
    print("\n=== 양자 알고리즘 ===")
    
    algorithms = QuantumAlgorithms()
    
    print("\n1. Grover 알고리즘:")
    database_size = 16
    target = 10
    result, probabilities = algorithms.grovers_algorithm_simulation(database_size, target)
    print(f"   데이터베이스 크기: {database_size}")
    print(f"   찾는 항목: {target}")
    print(f"   찾은 결과: {result}")
    print(f"   성공 확률 변화: {[f'{p:.3f}' for p in probabilities[::2]]}")
    
    print("\n2. 양자 푸리에 변환:")
    test_state = QuantumState([1, 1, 0, 0], 2)
    test_state.normalize()
    qft_result = algorithms.quantum_fourier_transform(test_state)
    print(f"   입력 상태: {test_state.amplitudes}")
    print(f"   QFT 결과: {qft_result.amplitudes}")
    
    print("\n3. Shor 알고리즘 (고전적 부분):")
    number = 15
    factors = algorithms.shors_algorithm_classical_part(number)
    print(f"   {number}의 소인수: {factors}")

def demonstrate_quantum_machine_learning():
    """양자 머신러닝 데모"""
    print("\n=== 양자 머신러닝 ===")
    
    np.random.seed(42)
    X_train = np.random.randn(20, 2)
    y_train = np.sign(X_train[:, 0] + X_train[:, 1])
    X_test = np.random.randn(10, 2)
    y_test = np.sign(X_test[:, 0] + X_test[:, 1])
    
    qml = QuantumMachineLearning(n_qubits=2)
    
    print("\n1. 양자 SVM:")
    predictions = qml.quantum_support_vector_machine(X_train, y_train, X_test, 'quantum')
    accuracy = np.mean(predictions == y_test)
    print(f"   테스트 정확도: {accuracy:.2f}")
    
    print("\n2. 변분 양자 분류기:")
    vqc_predictions, cost_history = qml.variational_quantum_classifier(X_train, y_train, X_test)
    vqc_accuracy = np.mean(vqc_predictions == y_test)
    print(f"   테스트 정확도: {vqc_accuracy:.2f}")
    print(f"   최종 비용: {cost_history[-1]:.4f}")

def demonstrate_nisq_algorithms():
    """NISQ 알고리즘 데모"""
    print("\n=== NISQ 알고리즘 ===")
    
    nisq = NISQAlgorithms(n_qubits=3)
    
    print("\n1. QAOA (Max-Cut 문제):")
    n_states = 2**nisq.n_qubits
    cost_hamiltonian = np.random.randn(n_states, n_states)
    cost_hamiltonian = (cost_hamiltonian + cost_hamiltonian.T) / 2
    
    final_state, cost_history = nisq.quantum_approximate_optimization(cost_hamiltonian, n_layers=2)
    print(f"   최종 비용: {cost_history[-1]:.4f}")
    print(f"   최적해 확률: {max(np.abs(final_state)**2):.3f}")
    
    print("\n2. VQE (기저 상태 찾기):")
    hamiltonian = np.random.randn(n_states, n_states)
    hamiltonian = (hamiltonian + hamiltonian.T) / 2
    
    ground_energy, ground_state = nisq.variational_quantum_eigensolver(hamiltonian)
    true_ground_energy = np.min(np.linalg.eigvals(hamiltonian))
    print(f"   VQE 기저 에너지: {ground_energy:.4f}")
    print(f"   실제 기저 에너지: {true_ground_energy:.4f}")
    print(f"   오차: {abs(ground_energy - true_ground_energy):.4f}")

def demonstrate_quantum_circuit():
    """양자 회로 시뮬레이터 데모"""
    print("\n=== 양자 회로 시뮬레이터 ===")
    
    print("\n1. 벨 상태 생성:")
    circuit = QuantumCircuitSimulator(2)
    circuit.h(0)
    circuit.x(1)
    measurements = circuit.measure_all(1000)
    print(f"   회로: {' -> '.join(circuit.circuit_history)}")
    for state, count in measurements.items():
        if count > 0:
            print(f"   |{state}>: {count}회")
    
    print("\n2. 매개변수화된 회로:")
    circuit.reset()
    circuit.h(0)
    circuit.ry(1, np.pi/4)
    statevector = circuit.get_statevector()
    print(f"   상태 벡터: {[f'{amp:.3f}' for amp in statevector[:4]]}")
    print(f"   회로 깊이: {circuit.get_circuit_depth()}")

def create_visualizations():
    """시각화 생성"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    basics = QuantumComputingBasics()
    algorithms = QuantumAlgorithms()
    qml = QuantumMachineLearning()
    nisq = NISQAlgorithms()
    
    superposition = basics.create_superposition_state(3)
    probabilities = superposition.get_classical_probabilities()
    states = [f'|{format(i, "03b")}>' for i in range(8)]
    axes[0, 0].bar(states, probabilities)
    axes[0, 0].set_title('3-Qubit 균등 중첩 상태')
    axes[0, 0].set_ylabel('확률')
    
    _, grover_probs = algorithms.grovers_algorithm_simulation(16, 10)
    axes[0, 1].plot(grover_probs, 'bo-')
    axes[0, 1].set_title('Grover 알고리즘 성공 확률')
    axes[0, 1].set_xlabel('반복 횟수')
    axes[0, 1].set_ylabel('성공 확률')
    
    np.random.seed(42)
    X = np.random.randn(50, 2)
    y = np.sign(X[:, 0] + X[:, 1])
    colors = ['red' if label == -1 else 'blue' for label in y]
    axes[0, 2].scatter(X[:, 0], X[:, 1], c=colors, alpha=0.7)
    axes[0, 2].set_title('양자 SVM 데이터')
    axes[0, 2].set_xlabel('Feature 1')
    axes[0, 2].set_ylabel('Feature 2')
    
    X_train_small = X[:20]
    y_train_small = y[:20]
    X_test_small = X[20:30]
    _, vqc_cost = qml.variational_quantum_classifier(X_train_small, y_train_small, X_test_small)
    axes[1, 0].plot(vqc_cost, 'g-')
    axes[1, 0].set_title('VQC 훈련 손실')
    axes[1, 0].set_xlabel('에포크')
    axes[1, 0].set_ylabel('손실')
    
    n_states_viz = 2**nisq.n_qubits
    hamiltonian = np.random.randn(n_states_viz, n_states_viz)
    hamiltonian = (hamiltonian + hamiltonian.T) / 2
    _, qaoa_cost = nisq.quantum_approximate_optimization(hamiltonian)
    axes[1, 1].plot(qaoa_cost, 'r-')
    axes[1, 1].set_title('QAOA 최적화')
    axes[1, 1].set_xlabel('반복 횟수')
    axes[1, 1].set_ylabel('비용')
    
    circuit = QuantumCircuitSimulator(2)
    circuit.h(0)
    circuit.ry(1, np.pi/3)
    measurements = circuit.measure_all(1000)
    states = list(measurements.keys())
    counts = list(measurements.values())
    axes[1, 2].bar(states, counts)
    axes[1, 2].set_title('양자 회로 측정 결과')
    axes[1, 2].set_ylabel('측정 횟수')
    
    plt.tight_layout()
    plt.savefig('quantum_ml_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """메인 실행 함수"""
    print("양자 머신러닝 마스터클래스")
    print("=" * 50)
    
    print(f"Qiskit 사용 가능: {QISKIT_AVAILABLE}")
    print(f"SciPy 사용 가능: {SCIPY_AVAILABLE}")
    
    try:
        demonstrate_quantum_computing()
        demonstrate_quantum_algorithms()
        demonstrate_quantum_machine_learning()
        demonstrate_nisq_algorithms()
        demonstrate_quantum_circuit()
        
        print("\n=== 성능 비교 ===")
        
        np.random.seed(42)
        X = np.random.randn(100, 2)
        y = np.sign(X[:, 0] + X[:, 1] + 0.1 * np.random.randn(100))
        
        X_train, X_test = X[:80], X[80:]
        y_train, y_test = y[:80], y[80:]
        
        qml = QuantumMachineLearning(n_qubits=2)
        
        qsvm_pred = qml.quantum_support_vector_machine(X_train, y_train, X_test, 'quantum')
        qsvm_accuracy = np.mean(qsvm_pred == y_test)
        
        linear_pred = qml.quantum_support_vector_machine(X_train, y_train, X_test, 'linear')
        linear_accuracy = np.mean(linear_pred == y_test)
        
        vqc_pred, _ = qml.variational_quantum_classifier(X_train, y_train, X_test)
        vqc_accuracy = np.mean(vqc_pred == y_test)
        
        print(f"\n분류 성능 비교:")
        print(f"  선형 SVM: {linear_accuracy:.3f}")
        print(f"  양자 SVM: {qsvm_accuracy:.3f}")
        print(f"  VQC: {vqc_accuracy:.3f}")
        
        print("\n=== 양자 우위 분석 ===")
        print("양자 머신러닝의 잠재적 장점:")
        print("1. 지수적 차원의 힐베르트 공간")
        print("2. 양자 간섭과 중첩을 통한 병렬 처리")
        print("3. 양자 커널을 통한 고차원 특성 맵")
        print("4. 하이브리드 고전-양자 알고리즘")
        
        print("\n현재 NISQ 시대의 제약:")
        print("1. 노이즈와 결어긋남 (decoherence)")
        print("2. 제한된 큐비트 수와 게이트 정확도")  
        print("3. 높은 측정 오버헤드")
        print("4. 고전 시뮬레이션 비교 우위 부족")
        
        create_visualizations()
        
        print(f"\n분석 완료! 시각화가 'quantum_ml_analysis.png'로 저장되었습니다.")
        
    except Exception as e:
        logger.error(f"실행 중 오류 발생: {str(e)}")
        raise

if __name__ == "__main__":
    main()