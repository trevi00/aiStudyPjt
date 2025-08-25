"""
1주차: 퍼셉트론과 신경망 기초

이 모듈은 딥러닝의 기본 구성 요소인 퍼셉트론과 다층 신경망을 다룹니다.
생물학적 영감에서 시작하여 인공 신경망의 기본 원리를 학습합니다.

주요 내용:
- 생물학적 뉴런과 인공 뉴런
- 퍼셉트론의 원리와 한계
- 다층 퍼셉트론 (MLP)
- 활성화 함수 (시그모이드, 탄젠트, ReLU)
- 논리 게이트 구현 (AND, OR, XOR)
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple, Callable, Optional
import warnings
from dataclasses import dataclass

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

@dataclass
class TrainingConfig:
    """훈련 설정"""
    learning_rate: float = 0.1
    epochs: int = 1000
    tolerance: float = 1e-6
    verbose: bool = True

class ActivationFunction:
    """활성화 함수 클래스"""
    
    @staticmethod
    def sigmoid(x: np.ndarray, derivative: bool = False) -> np.ndarray:
        """시그모이드 함수"""
        if derivative:
            s = ActivationFunction.sigmoid(x)
            return s * (1 - s)
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    @staticmethod
    def tanh(x: np.ndarray, derivative: bool = False) -> np.ndarray:
        """하이퍼볼릭 탄젠트 함수"""
        if derivative:
            return 1 - np.tanh(x)**2
        return np.tanh(x)
    
    @staticmethod
    def relu(x: np.ndarray, derivative: bool = False) -> np.ndarray:
        """ReLU 함수"""
        if derivative:
            return (x > 0).astype(float)
        return np.maximum(0, x)
    
    @staticmethod
    def leaky_relu(x: np.ndarray, alpha: float = 0.01, derivative: bool = False) -> np.ndarray:
        """Leaky ReLU 함수"""
        if derivative:
            return np.where(x > 0, 1.0, alpha)
        return np.where(x > 0, x, alpha * x)
    
    @staticmethod
    def linear(x: np.ndarray, derivative: bool = False) -> np.ndarray:
        """선형 함수 (identity)"""
        if derivative:
            return np.ones_like(x)
        return x

class BiologicalNeuron:
    """생물학적 뉴런 시뮬레이션"""
    
    def __init__(self, threshold: float = -55.0, rest_potential: float = -70.0):
        self.threshold = threshold  # 역치 전압 (mV)
        self.rest_potential = rest_potential  # 휴지 전압 (mV)
        self.membrane_potential = rest_potential
        self.inputs = []
        self.weights = []
    
    def add_synapse(self, weight: float):
        """시냅스 추가"""
        self.weights.append(weight)
    
    def receive_input(self, inputs: List[float]) -> bool:
        """입력 신호 처리 및 활성화 결정"""
        if len(inputs) != len(self.weights):
            raise ValueError("입력 개수와 가중치 개수가 일치하지 않습니다")
        
        # 가중 합계 계산
        weighted_sum = sum(inp * weight for inp, weight in zip(inputs, self.weights))
        
        # 막 전위 업데이트
        self.membrane_potential = self.rest_potential + weighted_sum
        
        # 역치 초과 시 발화
        if self.membrane_potential >= self.threshold:
            self.fire()
            return True
        return False
    
    def fire(self):
        """뉴런 발화"""
        print(f"뉴런 발화! 막 전위: {self.membrane_potential:.1f}mV")
        # 발화 후 휴지 전압으로 복귀
        self.membrane_potential = self.rest_potential

class Perceptron:
    """단층 퍼셉트론"""
    
    def __init__(self, num_inputs: int, activation_func: str = 'step'):
        self.weights = np.random.normal(0, 0.1, num_inputs + 1)  # +1 for bias
        self.activation_func = activation_func
        self.training_history = []
    
    def activation(self, x: float) -> float:
        """활성화 함수"""
        if self.activation_func == 'step':
            return 1.0 if x >= 0 else 0.0
        elif self.activation_func == 'sigmoid':
            return ActivationFunction.sigmoid(np.array([x]))[0]
        elif self.activation_func == 'tanh':
            return ActivationFunction.tanh(np.array([x]))[0]
        else:
            return x  # linear
    
    def predict(self, inputs: np.ndarray) -> float:
        """예측"""
        # 단일 샘플 처리
        if inputs.ndim == 1:
            # bias를 위해 1을 추가
            inputs_with_bias = np.append(inputs, 1)
            # 가중 합계 계산
            weighted_sum = np.dot(self.weights, inputs_with_bias)
            return self.activation(weighted_sum)
        else:
            # 다중 샘플 처리
            predictions = []
            for sample in inputs:
                inputs_with_bias = np.append(sample, 1)
                weighted_sum = np.dot(self.weights, inputs_with_bias)
                predictions.append(self.activation(weighted_sum))
            return np.array(predictions)
    
    def train(self, X: np.ndarray, y: np.ndarray, config: TrainingConfig) -> List[float]:
        """퍼셉트론 훈련"""
        errors = []
        
        for epoch in range(config.epochs):
            total_error = 0
            
            for i in range(len(X)):
                # 예측
                prediction = self.predict(X[i])
                # 오차 계산
                error = y[i] - prediction
                total_error += abs(error)
                
                # 가중치 업데이트 (퍼셉트론 규칙)
                if error != 0:
                    inputs_with_bias = np.append(X[i], 1)
                    self.weights += config.learning_rate * error * inputs_with_bias
            
            errors.append(total_error)
            
            # 수렴 체크
            if total_error <= config.tolerance:
                if config.verbose:
                    print(f"수렴 완료: {epoch + 1} 에포크")
                break
        
        self.training_history = errors
        return errors

class MultiLayerPerceptron:
    """다층 퍼셉트론 (MLP)"""
    
    def __init__(self, layer_sizes: List[int], activation: str = 'sigmoid'):
        self.layer_sizes = layer_sizes
        self.num_layers = len(layer_sizes)
        self.activation_name = activation
        
        # 가중치와 바이어스 초기화
        self.weights = []
        self.biases = []
        
        for i in range(self.num_layers - 1):
            # He 초기화 (ReLU용) 또는 Xavier 초기화 (sigmoid/tanh용)
            if activation == 'relu':
                w = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * np.sqrt(2.0 / layer_sizes[i])
            else:
                w = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * np.sqrt(1.0 / layer_sizes[i])
            
            self.weights.append(w)
            self.biases.append(np.zeros((1, layer_sizes[i+1])))
        
        # 훈련 기록
        self.training_history = {'loss': [], 'accuracy': []}
    
    def get_activation_function(self) -> Callable:
        """활성화 함수 반환"""
        activation_map = {
            'sigmoid': ActivationFunction.sigmoid,
            'tanh': ActivationFunction.tanh,
            'relu': ActivationFunction.relu,
            'linear': ActivationFunction.linear
        }
        return activation_map.get(self.activation_name, ActivationFunction.sigmoid)
    
    def forward(self, X: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """순전파"""
        activations = [X]
        z_values = []
        
        activation_func = self.get_activation_function()
        
        for i in range(self.num_layers - 1):
            z = np.dot(activations[i], self.weights[i]) + self.biases[i]
            z_values.append(z)
            
            if i == self.num_layers - 2:  # 출력층
                a = activation_func(z) if self.activation_name != 'linear' else z
            else:  # 은닉층
                a = activation_func(z)
            
            activations.append(a)
        
        return activations, z_values
    
    def backward(self, X: np.ndarray, y: np.ndarray, activations: List[np.ndarray], 
                z_values: List[np.ndarray]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """역전파"""
        m = X.shape[0]
        weight_gradients = []
        bias_gradients = []
        
        activation_func = self.get_activation_function()
        
        # 출력층 오차
        if self.activation_name == 'linear':
            delta = activations[-1] - y
        else:
            delta = (activations[-1] - y) * activation_func(z_values[-1], derivative=True)
        
        # 역방향으로 전파
        for i in range(self.num_layers - 2, -1, -1):
            # 그래디언트 계산
            dW = np.dot(activations[i].T, delta) / m
            db = np.sum(delta, axis=0, keepdims=True) / m
            
            weight_gradients.insert(0, dW)
            bias_gradients.insert(0, db)
            
            # 이전 층의 오차 계산
            if i > 0:
                delta = np.dot(delta, self.weights[i].T) * activation_func(z_values[i-1], derivative=True)
        
        return weight_gradients, bias_gradients
    
    def train(self, X: np.ndarray, y: np.ndarray, config: TrainingConfig) -> dict:
        """신경망 훈련"""
        losses = []
        accuracies = []
        
        for epoch in range(config.epochs):
            # 순전파
            activations, z_values = self.forward(X)
            
            # 손실 계산
            if self.activation_name == 'linear':
                loss = np.mean((activations[-1] - y)**2)  # MSE
            else:
                # 이진 분류용 이진 교차 엔트로피
                epsilon = 1e-15
                predictions = np.clip(activations[-1], epsilon, 1 - epsilon)
                loss = -np.mean(y * np.log(predictions) + (1 - y) * np.log(1 - predictions))
            
            losses.append(loss)
            
            # 정확도 계산 (분류 문제의 경우)
            if self.activation_name != 'linear':
                predictions_binary = (activations[-1] > 0.5).astype(int)
                accuracy = np.mean(predictions_binary == y)
                accuracies.append(accuracy)
            
            # 역전파
            weight_grads, bias_grads = self.backward(X, y, activations, z_values)
            
            # 가중치 업데이트
            for i in range(self.num_layers - 1):
                self.weights[i] -= config.learning_rate * weight_grads[i]
                self.biases[i] -= config.learning_rate * bias_grads[i]
            
            # 진행 상황 출력
            if config.verbose and (epoch + 1) % 100 == 0:
                if self.activation_name != 'linear':
                    print(f"에포크 {epoch + 1}: 손실 = {loss:.4f}, 정확도 = {accuracy:.4f}")
                else:
                    print(f"에포크 {epoch + 1}: 손실 = {loss:.4f}")
        
        self.training_history = {'loss': losses, 'accuracy': accuracies}
        return self.training_history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """예측"""
        activations, _ = self.forward(X)
        return activations[-1]

class LogicGateSimulator:
    """논리 게이트 시뮬레이터"""
    
    @staticmethod
    def get_gate_data(gate_type: str) -> Tuple[np.ndarray, np.ndarray]:
        """논리 게이트 데이터 생성"""
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        
        if gate_type.upper() == 'AND':
            y = np.array([[0], [0], [0], [1]])
        elif gate_type.upper() == 'OR':
            y = np.array([[0], [1], [1], [1]])
        elif gate_type.upper() == 'XOR':
            y = np.array([[0], [1], [1], [0]])
        elif gate_type.upper() == 'NAND':
            y = np.array([[1], [1], [1], [0]])
        elif gate_type.upper() == 'NOR':
            y = np.array([[1], [0], [0], [0]])
        else:
            raise ValueError(f"지원하지 않는 게이트 타입: {gate_type}")
        
        return X, y
    
    @staticmethod
    def test_gate(model, gate_type: str, X: np.ndarray, y: np.ndarray) -> dict:
        """논리 게이트 테스트"""
        predictions = model.predict(X)
        
        # 예측값을 배열로 변환
        if np.isscalar(predictions):
            predictions = np.array([predictions])
        elif not isinstance(predictions, np.ndarray):
            predictions = np.array(predictions)
            
        if hasattr(model, 'activation_func') and model.activation_func == 'step':
            predictions_binary = predictions
        else:
            predictions_binary = (predictions > 0.5).astype(int)
        
        # y를 같은 형태로 맞춤
        y_flat = y.flatten()
        pred_flat = predictions_binary.flatten()
        
        accuracy = np.mean(pred_flat == y_flat)
        
        results = {
            'gate_type': gate_type,
            'accuracy': accuracy,
            'predictions': pred_flat,
            'targets': y_flat,
            'continuous_predictions': predictions.flatten()
        }
        
        return results

def demonstrate_biological_neuron():
    """생물학적 뉴런 시뮬레이션"""
    print("=== 생물학적 뉴런 시뮬레이션 ===")
    
    # 뉴런 생성
    neuron = BiologicalNeuron(threshold=-55.0, rest_potential=-70.0)
    
    # 시냅스 연결 (가중치)
    neuron.add_synapse(15.0)  # 흥분성 시냅스
    neuron.add_synapse(10.0)  # 흥분성 시냅스
    neuron.add_synapse(-5.0)  # 억제성 시냅스
    
    # 다양한 입력 패턴 테스트
    test_inputs = [
        [1, 0, 0],  # 첫 번째만 활성
        [1, 1, 0],  # 첫 번째, 두 번째 활성
        [1, 1, 1],  # 모두 활성 (억제 포함)
        [0, 0, 1],  # 억제만 활성
    ]
    
    for i, inputs in enumerate(test_inputs):
        print(f"\n테스트 {i+1}: 입력 {inputs}")
        fired = neuron.receive_input(inputs)
        if not fired:
            print(f"뉴런 미발화. 막 전위: {neuron.membrane_potential:.1f}mV")

def demonstrate_perceptron():
    """퍼셉트론 시연"""
    print("\n=== 퍼셉트론 논리 게이트 구현 ===")
    
    gates = ['AND', 'OR', 'NAND', 'NOR']
    results = {}
    
    config = TrainingConfig(learning_rate=0.1, epochs=100, verbose=False)
    
    for gate in gates:
        print(f"\n{gate} 게이트 학습:")
        
        # 데이터 준비
        X, y = LogicGateSimulator.get_gate_data(gate)
        y = y.flatten()  # 퍼셉트론용 1D 배열
        
        # 퍼셉트론 훈련
        perceptron = Perceptron(num_inputs=2, activation_func='step')
        errors = perceptron.train(X, y, config)
        
        # 테스트
        test_results = LogicGateSimulator.test_gate(perceptron, gate, X, y.reshape(-1, 1))
        results[gate] = test_results
        
        print(f"정확도: {test_results['accuracy']:.2f}")
        print(f"수렴: {len(errors)} 에포크")
        
        # 진리표 출력
        print("진리표:")
        for i in range(len(X)):
            inputs = X[i]
            target = y[i]
            pred = test_results['predictions'][i]
            print(f"  {inputs[0]} {gate} {inputs[1]} = {target} (예측: {pred})")
    
    # XOR 시도 (실패 예상)
    print(f"\nXOR 게이트 학습 (단층 퍼셉트론으로는 불가능):")
    X, y = LogicGateSimulator.get_gate_data('XOR')
    y = y.flatten()
    
    perceptron_xor = Perceptron(num_inputs=2, activation_func='step')
    errors_xor = perceptron_xor.train(X, y, TrainingConfig(epochs=1000, verbose=False))
    test_results_xor = LogicGateSimulator.test_gate(perceptron_xor, 'XOR', X, y.reshape(-1, 1))
    
    print(f"XOR 정확도: {test_results_xor['accuracy']:.2f}")
    print(f"훈련 에포크: {len(errors_xor)}")
    print("→ 단층 퍼셉트론으로는 XOR 문제를 해결할 수 없습니다!")
    
    return results

def demonstrate_mlp():
    """다층 퍼셉트론 시연"""
    print("\n=== 다층 퍼셉트론으로 XOR 문제 해결 ===")
    
    # XOR 데이터
    X, y = LogicGateSimulator.get_gate_data('XOR')
    
    # MLP 생성 (2-4-1 구조)
    mlp = MultiLayerPerceptron([2, 4, 1], activation='sigmoid')
    
    # 훈련
    config = TrainingConfig(learning_rate=1.0, epochs=5000, verbose=False)
    history = mlp.train(X, y, config)
    
    # 테스트
    predictions = mlp.predict(X)
    predictions_binary = (predictions > 0.5).astype(int)
    accuracy = np.mean(predictions_binary == y)
    
    print(f"XOR MLP 정확도: {accuracy:.4f}")
    print(f"최종 손실: {history['loss'][-1]:.4f}")
    
    # 진리표 출력
    print("\nXOR 진리표:")
    for i in range(len(X)):
        inputs = X[i]
        target = y[i, 0]
        pred_continuous = predictions[i, 0]
        pred_binary = predictions_binary[i, 0]
        print(f"  {inputs[0]} XOR {inputs[1]} = {target} (예측: {pred_binary}, 확률: {pred_continuous:.4f})")
    
    return mlp, history

def compare_activation_functions():
    """활성화 함수 비교"""
    print("\n=== 활성화 함수 비교 ===")
    
    # XOR 문제로 활성화 함수 비교
    X, y = LogicGateSimulator.get_gate_data('XOR')
    activations = ['sigmoid', 'tanh', 'relu']
    results = {}
    
    config = TrainingConfig(learning_rate=0.5, epochs=2000, verbose=False)
    
    for activation in activations:
        print(f"\n{activation.upper()} 활성화 함수:")
        
        mlp = MultiLayerPerceptron([2, 6, 1], activation=activation)
        history = mlp.train(X, y, config)
        
        predictions = mlp.predict(X)
        predictions_binary = (predictions > 0.5).astype(int)
        accuracy = np.mean(predictions_binary == y)
        
        results[activation] = {
            'accuracy': accuracy,
            'final_loss': history['loss'][-1],
            'history': history
        }
        
        print(f"  정확도: {accuracy:.4f}")
        print(f"  최종 손실: {history['loss'][-1]:.4f}")
        print(f"  수렴 속도: {len(history['loss'])} 에포크")
    
    return results

def create_visualizations():
    """시각화 생성"""
    fig = plt.figure(figsize=(16, 12))
    
    # 1. 활성화 함수 비교
    ax1 = plt.subplot(2, 3, 1)
    x = np.linspace(-5, 5, 100)
    
    ax1.plot(x, ActivationFunction.sigmoid(x), label='Sigmoid', linewidth=2)
    ax1.plot(x, ActivationFunction.tanh(x), label='Tanh', linewidth=2)
    ax1.plot(x, ActivationFunction.relu(x), label='ReLU', linewidth=2)
    ax1.plot(x, ActivationFunction.leaky_relu(x), label='Leaky ReLU', linewidth=2)
    
    ax1.set_title('Activation Functions')
    ax1.set_xlabel('Input')
    ax1.set_ylabel('Output')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. 활성화 함수 도함수
    ax2 = plt.subplot(2, 3, 2)
    
    ax2.plot(x, ActivationFunction.sigmoid(x, derivative=True), label='Sigmoid\'', linewidth=2)
    ax2.plot(x, ActivationFunction.tanh(x, derivative=True), label='Tanh\'', linewidth=2)
    ax2.plot(x, ActivationFunction.relu(x, derivative=True), label='ReLU\'', linewidth=2)
    
    ax2.set_title('Activation Function Derivatives')
    ax2.set_xlabel('Input')
    ax2.set_ylabel('Derivative')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. XOR 문제 시각화
    ax3 = plt.subplot(2, 3, 3)
    X, y = LogicGateSimulator.get_gate_data('XOR')
    
    # XOR 데이터 포인트
    colors = ['red' if label == 0 else 'blue' for label in y.flatten()]
    ax3.scatter(X[:, 0], X[:, 1], c=colors, s=200, alpha=0.8)
    
    # 포인트에 레이블 추가
    for i, (x_coord, y_coord, label) in enumerate(zip(X[:, 0], X[:, 1], y.flatten())):
        ax3.annotate(f'({int(x_coord)},{int(y_coord)})={int(label)}', 
                    (x_coord, y_coord), 
                    xytext=(10, 10), 
                    textcoords='offset points')
    
    ax3.set_xlim(-0.5, 1.5)
    ax3.set_ylim(-0.5, 1.5)
    ax3.set_xlabel('Input 1')
    ax3.set_ylabel('Input 2')
    ax3.set_title('XOR Problem')
    ax3.grid(True, alpha=0.3)
    
    # 4. 퍼셉트론 vs MLP 성능 비교
    ax4 = plt.subplot(2, 3, 4)
    
    # 논리 게이트 성능 시뮬레이션
    gates = ['AND', 'OR', 'NAND', 'NOR', 'XOR']
    perceptron_acc = [1.0, 1.0, 1.0, 1.0, 0.5]  # XOR은 실패
    mlp_acc = [1.0, 1.0, 1.0, 1.0, 1.0]  # 모두 성공
    
    x_pos = np.arange(len(gates))
    width = 0.35
    
    ax4.bar(x_pos - width/2, perceptron_acc, width, label='Perceptron', alpha=0.8)
    ax4.bar(x_pos + width/2, mlp_acc, width, label='MLP', alpha=0.8)
    
    ax4.set_xlabel('Logic Gates')
    ax4.set_ylabel('Accuracy')
    ax4.set_title('Perceptron vs MLP Performance')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(gates)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. MLP 구조 시각화
    ax5 = plt.subplot(2, 3, 5)
    
    # 신경망 구조 그리기 (2-4-1)
    layer_sizes = [2, 4, 1]
    layer_positions = [0, 2, 4]
    
    # 뉴런 그리기
    for i, (size, x_pos) in enumerate(zip(layer_sizes, layer_positions)):
        y_positions = np.linspace(-1, 1, size)
        for j, y_pos in enumerate(y_positions):
            circle = plt.Circle((x_pos, y_pos), 0.2, color='lightblue', ec='blue')
            ax5.add_patch(circle)
            
            # 입력/출력 레이블
            if i == 0:
                ax5.text(x_pos-0.5, y_pos, f'X{j+1}', ha='center', va='center')
            elif i == len(layer_sizes) - 1:
                ax5.text(x_pos+0.5, y_pos, 'Y', ha='center', va='center')
    
    # 연결선 그리기
    for i in range(len(layer_sizes) - 1):
        x1, x2 = layer_positions[i], layer_positions[i+1]
        y1_positions = np.linspace(-1, 1, layer_sizes[i])
        y2_positions = np.linspace(-1, 1, layer_sizes[i+1])
        
        for y1 in y1_positions:
            for y2 in y2_positions:
                ax5.plot([x1+0.2, x2-0.2], [y1, y2], 'k-', alpha=0.3, linewidth=0.5)
    
    ax5.set_xlim(-1, 5)
    ax5.set_ylim(-2, 2)
    ax5.set_title('MLP Architecture (2-4-1)')
    ax5.set_aspect('equal')
    ax5.axis('off')
    
    # 6. 훈련 곡선
    ax6 = plt.subplot(2, 3, 6)
    
    # 가상의 훈련 곡선
    epochs = np.arange(1, 101)
    sigmoid_loss = 0.7 * np.exp(-epochs/30) + 0.1
    tanh_loss = 0.6 * np.exp(-epochs/25) + 0.08
    relu_loss = 0.8 * np.exp(-epochs/20) + 0.05
    
    ax6.plot(epochs, sigmoid_loss, label='Sigmoid', linewidth=2)
    ax6.plot(epochs, tanh_loss, label='Tanh', linewidth=2)
    ax6.plot(epochs, relu_loss, label='ReLU', linewidth=2)
    
    ax6.set_xlabel('Epochs')
    ax6.set_ylabel('Loss')
    ax6.set_title('Training Curves by Activation Function')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('perceptron_neural_networks.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """메인 실행 함수"""
    print("1주차: 퍼셉트론과 신경망 기초")
    print("=" * 40)
    
    # 1. 생물학적 뉴런 시뮬레이션
    demonstrate_biological_neuron()
    
    # 2. 퍼셉트론 시연
    perceptron_results = demonstrate_perceptron()
    
    # 3. 다층 퍼셉트론 시연
    mlp_model, mlp_history = demonstrate_mlp()
    
    # 4. 활성화 함수 비교
    activation_results = compare_activation_functions()
    
    # 5. 시각화 생성
    create_visualizations()
    
    # 요약 출력
    print("\n" + "="*50)
    print("1주차 학습 요약")
    print("="*50)
    
    print("\n1. 퍼셉트론 성능:")
    for gate, result in perceptron_results.items():
        print(f"   {gate}: {result['accuracy']:.2f}")
    
    print(f"\n2. MLP XOR 해결:")
    print(f"   정확도: {np.mean((mlp_model.predict(LogicGateSimulator.get_gate_data('XOR')[0]) > 0.5).astype(int) == LogicGateSimulator.get_gate_data('XOR')[1]):.4f}")
    print(f"   최종 손실: {mlp_history['loss'][-1]:.4f}")
    
    print(f"\n3. 활성화 함수 비교:")
    for activation, result in activation_results.items():
        print(f"   {activation}: 정확도 {result['accuracy']:.4f}, 손실 {result['final_loss']:.4f}")
    
    print(f"\n4. 주요 학습 내용:")
    print(f"   - 생물학적 뉴런과 인공 뉴런의 차이점")
    print(f"   - 퍼셉트론의 선형 분리 한계")
    print(f"   - 다층 퍼셉트론으로 비선형 문제 해결")
    print(f"   - 활성화 함수의 역할과 특성")
    
    print(f"\n시각화가 'perceptron_neural_networks.png'로 저장되었습니다.")

if __name__ == "__main__":
    main()