# Day 31 실습: 크로스 엔트로피와 손실함수 완전 구현

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.optimize import minimize
from sklearn.datasets import make_classification, make_blobs, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# ================================
# 1. 기본 크로스 엔트로피 손실함수들
# ================================

class CrossEntropyLosses:
    """다양한 크로스 엔트로피 손실함수 구현"""
    
    @staticmethod
    def binary_cross_entropy(y_true, y_pred, epsilon=1e-15):
        """이진 크로스 엔트로피 손실"""
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    
    @staticmethod
    def binary_cross_entropy_gradient(y_true, y_pred, epsilon=1e-15):
        """이진 크로스 엔트로피의 그래디언트"""
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return (y_pred - y_true) / (y_pred * (1 - y_pred) * len(y_true))
    
    @staticmethod
    def categorical_cross_entropy(y_true, y_pred, epsilon=1e-15):
        """범주형 크로스 엔트로피 손실"""
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))
    
    @staticmethod
    def sparse_categorical_cross_entropy(y_true, y_pred, epsilon=1e-15):
        """희소 범주형 크로스 엔트로피 손실"""
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        n_samples = len(y_true)
        log_probs = -np.log(y_pred[range(n_samples), y_true])
        return np.mean(log_probs)
    
    @staticmethod
    def weighted_binary_cross_entropy(y_true, y_pred, weight_positive=1.0, epsilon=1e-15):
        """가중 이진 크로스 엔트로피"""
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        loss = -(weight_positive * y_true * np.log(y_pred) + 
                (1 - y_true) * np.log(1 - y_pred))
        return np.mean(loss)
    
    @staticmethod
    def focal_loss(y_true, y_pred, alpha=1.0, gamma=2.0, epsilon=1e-15):
        """Focal Loss (Lin et al., 2017)"""
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        
        # p_t 계산
        pt = np.where(y_true == 1, y_pred, 1 - y_pred)
        
        # α_t 계산
        alpha_t = np.where(y_true == 1, alpha, 1 - alpha)
        
        # Focal Loss 계산
        focal_weight = alpha_t * (1 - pt) ** gamma
        ce_loss = -np.log(pt)
        
        return np.mean(focal_weight * ce_loss)
    
    @staticmethod
    def label_smoothing_cross_entropy(y_true, y_pred, epsilon_smooth=0.1, epsilon_clip=1e-15):
        """라벨 스무딩이 적용된 크로스 엔트로피"""
        y_pred = np.clip(y_pred, epsilon_clip, 1 - epsilon_clip)
        n_classes = y_true.shape[1]
        
        # 라벨 스무딩 적용
        y_smooth = (1 - epsilon_smooth) * y_true + epsilon_smooth / n_classes
        
        return -np.mean(np.sum(y_smooth * np.log(y_pred), axis=1))

# ================================
# 2. 활성화 함수와 안정적 구현
# ================================

class ActivationFunctions:
    """수치적으로 안정한 활성화 함수들"""
    
    @staticmethod
    def sigmoid(x):
        """안정한 시그모이드 함수"""
        return np.where(x >= 0, 
                       1 / (1 + np.exp(-x)),
                       np.exp(x) / (1 + np.exp(x)))
    
    @staticmethod
    def stable_softmax(x, axis=-1):
        """안정한 소프트맥스 함수"""
        x_max = np.max(x, axis=axis, keepdims=True)
        x_shifted = x - x_max
        exp_x = np.exp(x_shifted)
        return exp_x / np.sum(exp_x, axis=axis, keepdims=True)
    
    @staticmethod
    def log_softmax(x, axis=-1):
        """로그 소프트맥스 (수치적으로 안정)"""
        x_max = np.max(x, axis=axis, keepdims=True)
        x_shifted = x - x_max
        log_sum_exp = np.log(np.sum(np.exp(x_shifted), axis=axis, keepdims=True))
        return x_shifted - log_sum_exp
    
    @staticmethod
    def gumbel_softmax(x, temperature=1.0, axis=-1):
        """Gumbel 소프트맥스 (확률적 미분 가능한 argmax)"""
        gumbel_noise = -np.log(-np.log(np.random.uniform(0, 1, x.shape) + 1e-20) + 1e-20)
        y = (x + gumbel_noise) / temperature
        return ActivationFunctions.stable_softmax(y, axis=axis)

# ================================
# 3. 정보 이론적 정규화 기법들
# ================================

class InformationRegularizers:
    """정보 이론 기반 정규화 기법들"""
    
    @staticmethod
    def entropy_regularization(probs, strength=0.01):
        """엔트로피 정규화"""
        entropy = -np.sum(probs * np.log(probs + 1e-15), axis=-1)
        return -strength * np.mean(entropy)
    
    @staticmethod
    def kl_divergence_regularization(q_probs, p_probs=None, strength=0.01):
        """KL 발산 정규화"""
        if p_probs is None:
            # 균등분포와의 KL 발산
            n_classes = q_probs.shape[-1]
            p_probs = np.ones_like(q_probs) / n_classes
        
        kl = np.sum(q_probs * np.log((q_probs + 1e-15) / (p_probs + 1e-15)), axis=-1)
        return strength * np.mean(kl)
    
    @staticmethod
    def mutual_information_regularization(predictions, inputs, strength=0.01):
        """상호 정보량 정규화 (근사)"""
        # 이산화를 통한 MI 근사
        pred_discrete = np.argmax(predictions, axis=-1)
        input_discrete = np.digitize(inputs.flatten(), bins=10)
        
        # 상호 정보량 계산 (간단한 근사)
        joint_counts = np.histogram2d(pred_discrete, input_discrete, bins=10)[0]
        joint_probs = joint_counts / np.sum(joint_counts)
        
        marginal_pred = np.sum(joint_probs, axis=1)
        marginal_input = np.sum(joint_probs, axis=0)
        
        mi = 0
        for i in range(len(marginal_pred)):
            for j in range(len(marginal_input)):
                if joint_probs[i, j] > 0:
                    mi += joint_probs[i, j] * np.log2(
                        joint_probs[i, j] / (marginal_pred[i] * marginal_input[j] + 1e-15))
        
        return strength * mi

# ================================
# 4. 고급 손실함수들
# ================================

class AdvancedLosses:
    """고급 손실함수들의 구현"""
    
    @staticmethod
    def dice_loss(y_true, y_pred, smooth=1e-6):
        """Dice Loss (세맨틱 분할용)"""
        intersection = np.sum(y_true * y_pred, axis=(1, 2))
        union = np.sum(y_true, axis=(1, 2)) + np.sum(y_pred, axis=(1, 2))
        dice = (2 * intersection + smooth) / (union + smooth)
        return 1 - np.mean(dice)
    
    @staticmethod
    def contrastive_loss(y_true, distance, margin=1.0):
        """대조 손실 (Contrastive Loss)"""
        positive_loss = y_true * distance**2
        negative_loss = (1 - y_true) * np.maximum(0, margin - distance)**2
        return np.mean(0.5 * (positive_loss + negative_loss))
    
    @staticmethod
    def triplet_loss(anchor, positive, negative, margin=1.0):
        """삼중 손실 (Triplet Loss)"""
        pos_distance = np.sum((anchor - positive)**2, axis=1)
        neg_distance = np.sum((anchor - negative)**2, axis=1)
        loss = np.maximum(0, pos_distance - neg_distance + margin)
        return np.mean(loss)
    
    @staticmethod
    def center_loss(features, labels, centers, alpha=0.5):
        """Center Loss (얼굴 인식용)"""
        batch_size = features.shape[0]
        loss = 0
        
        for i in range(batch_size):
            label = labels[i]
            feature = features[i]
            center = centers[label]
            
            # 거리 계산
            distance = np.sum((feature - center)**2)
            loss += distance
            
            # 센터 업데이트
            centers[label] = centers[label] - alpha * (centers[label] - feature)
        
        return loss / batch_size, centers

# ================================
# 5. 정보 병목 이론 구현
# ================================

class InformationBottleneck:
    """정보 병목 이론 구현"""
    
    def __init__(self, beta=1.0):
        self.beta = beta
        self.history = {'mi_xt': [], 'mi_ty': [], 'loss': []}
    
    def information_bottleneck_loss(self, x, t, y):
        """정보 병목 손실"""
        # I(X;T) 근사 (변분 하한)
        mi_xt = self._estimate_mutual_information(x, t)
        
        # I(T;Y) 근사
        mi_ty = self._estimate_mutual_information(t, y)
        
        # 정보 병목 손실
        ib_loss = -mi_ty + self.beta * mi_xt
        
        # 기록
        self.history['mi_xt'].append(mi_xt)
        self.history['mi_ty'].append(mi_ty)
        self.history['loss'].append(ib_loss)
        
        return ib_loss
    
    def _estimate_mutual_information(self, x, y):
        """상호 정보량 추정 (MINE 기반 간단 근사)"""
        # 실제로는 더 정교한 MINE이나 다른 방법 사용
        # 여기서는 간단한 근사만 구현
        
        # 이산화
        if x.ndim > 1:
            x_discrete = np.digitize(np.mean(x, axis=1), bins=10)
        else:
            x_discrete = np.digitize(x, bins=10)
            
        if y.ndim > 1:
            y_discrete = np.digitize(np.mean(y, axis=1), bins=10)
        else:
            y_discrete = np.digitize(y, bins=10)
        
        # 상호 정보량 계산
        joint_counts = np.histogram2d(x_discrete, y_discrete, bins=10)[0]
        joint_probs = joint_counts / np.sum(joint_counts)
        
        marginal_x = np.sum(joint_probs, axis=1)
        marginal_y = np.sum(joint_probs, axis=0)
        
        mi = 0
        for i in range(len(marginal_x)):
            for j in range(len(marginal_y)):
                if joint_probs[i, j] > 0:
                    mi += joint_probs[i, j] * np.log2(
                        joint_probs[i, j] / (marginal_x[i] * marginal_y[j] + 1e-15))
        
        return mi
    
    def plot_information_plane(self):
        """정보 평면에서 학습 궤적 시각화"""
        plt.figure(figsize=(10, 8))
        
        # 학습 궤적
        plt.plot(self.history['mi_xt'], self.history['mi_ty'], 'b-o', 
                linewidth=2, markersize=4, alpha=0.7)
        
        # 시작점과 끝점 표시
        if len(self.history['mi_xt']) > 0:
            plt.plot(self.history['mi_xt'][0], self.history['mi_ty'][0], 
                    'go', markersize=10, label='시작점')
            plt.plot(self.history['mi_xt'][-1], self.history['mi_ty'][-1], 
                    'ro', markersize=10, label='끝점')
        
        plt.xlabel('I(X;T) [bits]')
        plt.ylabel('I(T;Y) [bits]')
        plt.title('정보 평면에서의 학습 궤적')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.show()

# ================================
# 6. 간단한 신경망 구현
# ================================

class SimpleNeuralNetwork:
    """간단한 신경망 with 다양한 손실함수"""
    
    def __init__(self, input_size, hidden_size, output_size, loss_function='cross_entropy'):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.loss_function = loss_function
        
        # 가중치 초기화
        self.W1 = np.random.randn(input_size, hidden_size) * 0.1
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.1
        self.b2 = np.zeros((1, output_size))
        
        # 손실 함수 선택
        self.loss_functions = {
            'cross_entropy': CrossEntropyLosses.categorical_cross_entropy,
            'focal': CrossEntropyLosses.focal_loss,
            'label_smoothing': CrossEntropyLosses.label_smoothing_cross_entropy
        }
        
        # 학습 기록
        self.history = {'loss': [], 'accuracy': []}
    
    def forward(self, X):
        """순전파"""
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = np.tanh(self.z1)  # 은닉층 활성화
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        
        if self.output_size == 1:
            self.a2 = ActivationFunctions.sigmoid(self.z2)
        else:
            self.a2 = ActivationFunctions.stable_softmax(self.z2)
        
        return self.a2
    
    def backward(self, X, y, y_pred, learning_rate=0.01):
        """역전파"""
        m = X.shape[0]
        
        # 출력층 그래디언트
        if self.output_size == 1:
            dz2 = y_pred - y
        else:
            dz2 = y_pred - y
        
        dW2 = (1/m) * np.dot(self.a1.T, dz2)
        db2 = (1/m) * np.sum(dz2, axis=0, keepdims=True)
        
        # 은닉층 그래디언트
        da1 = np.dot(dz2, self.W2.T)
        dz1 = da1 * (1 - self.a1**2)  # tanh 미분
        
        dW1 = (1/m) * np.dot(X.T, dz1)
        db1 = (1/m) * np.sum(dz1, axis=0, keepdims=True)
        
        # 가중치 업데이트
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1
    
    def train(self, X, y, epochs=1000, learning_rate=0.01, verbose=True):
        """신경망 훈련"""
        for epoch in range(epochs):
            # 순전파
            y_pred = self.forward(X)
            
            # 손실 계산
            if self.loss_function in self.loss_functions:
                loss = self.loss_functions[self.loss_function](y, y_pred)
            else:
                loss = CrossEntropyLosses.categorical_cross_entropy(y, y_pred)
            
            # 정확도 계산
            if self.output_size == 1:
                predictions = (y_pred > 0.5).astype(int)
                accuracy = np.mean(predictions == y)
            else:
                predictions = np.argmax(y_pred, axis=1)
                y_labels = np.argmax(y, axis=1)
                accuracy = np.mean(predictions == y_labels)
            
            # 역전파
            self.backward(X, y, y_pred, learning_rate)
            
            # 기록
            self.history['loss'].append(loss)
            self.history['accuracy'].append(accuracy)
            
            if verbose and epoch % 100 == 0:
                print(f"Epoch {epoch}: Loss = {loss:.4f}, Accuracy = {accuracy:.4f}")
    
    def predict(self, X):
        """예측"""
        return self.forward(X)

# ================================
# 7. 정보 이론적 분석 도구들
# ================================

class InformationAnalyzer:
    """정보 이론적 분석 도구들"""
    
    @staticmethod
    def calculate_model_uncertainty(predictions):
        """모델 불확실성 계산"""
        # 예측 엔트로피
        pred_entropy = -np.sum(predictions * np.log(predictions + 1e-15), axis=1)
        
        # 평균 불확실성
        mean_uncertainty = np.mean(pred_entropy)
        
        # 불확실성 분포
        uncertainty_stats = {
            'mean': mean_uncertainty,
            'std': np.std(pred_entropy),
            'min': np.min(pred_entropy),
            'max': np.max(pred_entropy),
            'median': np.median(pred_entropy)
        }
        
        return uncertainty_stats, pred_entropy
    
    @staticmethod
    def analyze_prediction_confidence(predictions, true_labels):
        """예측 신뢰도 분석"""
        max_probs = np.max(predictions, axis=1)
        pred_labels = np.argmax(predictions, axis=1)
        
        # 정확한 예측과 틀린 예측의 신뢰도 분석
        correct_mask = pred_labels == true_labels
        
        correct_confidence = max_probs[correct_mask]
        incorrect_confidence = max_probs[~correct_mask]
        
        analysis = {
            'correct_predictions': {
                'count': len(correct_confidence),
                'mean_confidence': np.mean(correct_confidence),
                'std_confidence': np.std(correct_confidence)
            },
            'incorrect_predictions': {
                'count': len(incorrect_confidence),
                'mean_confidence': np.mean(incorrect_confidence),
                'std_confidence': np.std(incorrect_confidence)
            }
        }
        
        return analysis
    
    @staticmethod
    def calibration_analysis(predictions, true_labels, n_bins=10):
        """모델 보정 분석"""
        max_probs = np.max(predictions, axis=1)
        pred_labels = np.argmax(predictions, axis=1)
        
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_centers = (bin_boundaries[:-1] + bin_boundaries[1:]) / 2
        
        bin_accuracies = []
        bin_confidences = []
        bin_counts = []
        
        for i in range(n_bins):
            mask = (max_probs > bin_boundaries[i]) & (max_probs <= bin_boundaries[i + 1])
            if np.sum(mask) > 0:
                bin_accuracy = np.mean(pred_labels[mask] == true_labels[mask])
                bin_confidence = np.mean(max_probs[mask])
                bin_count = np.sum(mask)
            else:
                bin_accuracy = 0
                bin_confidence = bin_centers[i]
                bin_count = 0
            
            bin_accuracies.append(bin_accuracy)
            bin_confidences.append(bin_confidence)
            bin_counts.append(bin_count)
        
        # ECE (Expected Calibration Error)
        ece = np.sum([bin_counts[i] / len(predictions) * 
                     abs(bin_accuracies[i] - bin_confidences[i]) 
                     for i in range(n_bins)])
        
        return {
            'ece': ece,
            'bin_accuracies': bin_accuracies,
            'bin_confidences': bin_confidences,
            'bin_counts': bin_counts,
            'bin_centers': bin_centers
        }

# ================================
# 8. 시각화 도구들
# ================================

class LossVisualization:
    """손실함수와 정보 이론 시각화"""
    
    def __init__(self):
        self.fig_size = (12, 8)
    
    def plot_loss_functions_comparison(self):
        """다양한 손실함수 비교"""
        y_pred = np.linspace(0.001, 0.999, 1000)
        
        # 이진 분류 손실함수들 (y_true = 1인 경우)
        bce = -np.log(y_pred)
        focal_gamma1 = -(1 - y_pred)**1 * np.log(y_pred)
        focal_gamma2 = -(1 - y_pred)**2 * np.log(y_pred)
        focal_gamma5 = -(1 - y_pred)**5 * np.log(y_pred)
        
        plt.figure(figsize=self.fig_size)
        plt.plot(y_pred, bce, label='Binary Cross-Entropy', linewidth=2)
        plt.plot(y_pred, focal_gamma1, label='Focal Loss (γ=1)', linewidth=2)
        plt.plot(y_pred, focal_gamma2, label='Focal Loss (γ=2)', linewidth=2)
        plt.plot(y_pred, focal_gamma5, label='Focal Loss (γ=5)', linewidth=2)
        
        plt.xlabel('예측 확률')
        plt.ylabel('손실값')
        plt.title('손실함수 비교 (양성 클래스 기준)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xlim(0, 1)
        plt.ylim(0, 10)
        plt.show()
    
    def plot_entropy_regularization_effect(self, predictions_list, labels):
        """엔트로피 정규화 효과 시각화"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        for i, (predictions, label) in enumerate(zip(predictions_list, labels)):
            row, col = i // 2, i % 2
            
            # 예측 분포 히스토그램
            max_probs = np.max(predictions, axis=1)
            axes[row, col].hist(max_probs, bins=20, alpha=0.7, density=True)
            axes[row, col].set_title(f'{label}\n평균 최대 확률: {np.mean(max_probs):.3f}')
            axes[row, col].set_xlabel('최대 예측 확률')
            axes[row, col].set_ylabel('밀도')
            axes[row, col].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_calibration_curve(self, predictions, true_labels, n_bins=10):
        """모델 보정 곡선 시각화"""
        calibration = InformationAnalyzer.calibration_analysis(
            predictions, true_labels, n_bins)
        
        plt.figure(figsize=self.fig_size)
        
        # 완벽한 보정 곡선
        plt.plot([0, 1], [0, 1], 'k--', label='완벽한 보정', linewidth=2)
        
        # 실제 보정 곡선
        plt.plot(calibration['bin_confidences'], calibration['bin_accuracies'], 
                'ro-', label=f'모델 보정 (ECE={calibration["ece"]:.3f})', linewidth=2)
        
        # 각 구간의 샘플 수 표시
        for i, (conf, acc, count) in enumerate(zip(
            calibration['bin_confidences'], 
            calibration['bin_accuracies'],
            calibration['bin_counts'])):
            plt.annotate(f'{count}', (conf, acc), xytext=(5, 5), 
                        textcoords='offset points', fontsize=8)
        
        plt.xlabel('평균 예측 신뢰도')
        plt.ylabel('정확도')
        plt.title('모델 보정 곡선')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xlim(0, 1)
        plt.ylim(0, 1)
        plt.show()
    
    def plot_uncertainty_distribution(self, predictions, true_labels):
        """불확실성 분포 시각화"""
        uncertainty_stats, uncertainties = InformationAnalyzer.calculate_model_uncertainty(predictions)
        pred_labels = np.argmax(predictions, axis=1)
        
        # 정확한 예측과 틀린 예측 분리
        correct_mask = pred_labels == true_labels
        correct_uncertainties = uncertainties[correct_mask]
        incorrect_uncertainties = uncertainties[~correct_mask]
        
        plt.figure(figsize=self.fig_size)
        
        plt.hist(correct_uncertainties, bins=30, alpha=0.7, 
                label=f'정확한 예측 (n={len(correct_uncertainties)})', density=True)
        plt.hist(incorrect_uncertainties, bins=30, alpha=0.7, 
                label=f'틀린 예측 (n={len(incorrect_uncertainties)})', density=True)
        
        plt.axvline(np.mean(correct_uncertainties), color='blue', linestyle='--', 
                   label=f'정확한 예측 평균: {np.mean(correct_uncertainties):.3f}')
        plt.axvline(np.mean(incorrect_uncertainties), color='orange', linestyle='--', 
                   label=f'틀린 예측 평균: {np.mean(incorrect_uncertainties):.3f}')
        
        plt.xlabel('예측 불확실성 (엔트로피)')
        plt.ylabel('밀도')
        plt.title('예측 불확실성 분포')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()

# ================================
# 9. 종합 실습 예제들
# ================================

def comprehensive_examples():
    """종합적인 실습 예제들"""
    
    print("=" * 60)
    print("Day 31: 크로스 엔트로피와 손실함수 종합 실습")
    print("=" * 60)
    
    # 1. 다양한 손실함수 비교
    print("\n1. 다양한 손실함수 비교")
    print("-" * 40)
    
    # 불균형 데이터 생성
    np.random.seed(42)
    X, y = make_classification(n_samples=1000, n_features=20, 
                              n_informative=10, n_redundant=5,
                              n_classes=2, weights=[0.9, 0.1],
                              random_state=42)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 데이터 정규화
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # 이진 분류용 레이블 준비
    y_train_binary = y_train.reshape(-1, 1)
    y_test_binary = y_test.reshape(-1, 1)
    
    print(f"훈련 데이터: {X_train.shape}, 클래스 분포: {np.bincount(y_train)}")
    
    # 다양한 손실함수로 모델 훈련
    models = {}
    loss_functions = ['cross_entropy', 'focal', 'label_smoothing']
    
    for loss_name in loss_functions:
        print(f"\n{loss_name} 모델 훈련 중...")
        model = SimpleNeuralNetwork(input_size=20, hidden_size=10, 
                                   output_size=1, loss_function=loss_name)
        model.train(X_train, y_train_binary, epochs=500, learning_rate=0.01, verbose=False)
        models[loss_name] = model
        
        # 테스트 성능
        y_pred = model.predict(X_test)
        y_pred_binary = (y_pred > 0.5).astype(int)
        accuracy = np.mean(y_pred_binary == y_test_binary)
        print(f"테스트 정확도: {accuracy:.4f}")
    
    # 2. 정보 이론적 분석
    print("\n2. 정보 이론적 분석")
    print("-" * 40)
    
    # 다중 클래스 분류 데이터 생성
    X_multi, y_multi = make_classification(n_samples=800, n_features=10, 
                                          n_informative=5, n_classes=3,
                                          random_state=42)
    
    X_train_multi, X_test_multi, y_train_multi, y_test_multi = train_test_split(
        X_multi, y_multi, test_size=0.2, random_state=42)
    
    # 정규화
    X_train_multi = scaler.fit_transform(X_train_multi)
    X_test_multi = scaler.transform(X_test_multi)
    
    # 원-핫 인코딩
    y_train_onehot = np.eye(3)[y_train_multi]
    y_test_onehot = np.eye(3)[y_test_multi]
    
    # 모델 훈련
    multi_model = SimpleNeuralNetwork(input_size=10, hidden_size=15, 
                                     output_size=3, loss_function='cross_entropy')
    multi_model.train(X_train_multi, y_train_onehot, epochs=1000, 
                     learning_rate=0.01, verbose=False)
    
    # 예측 및 분석
    predictions = multi_model.predict(X_test_multi)
    
    # 불확실성 분석
    uncertainty_stats, uncertainties = InformationAnalyzer.calculate_model_uncertainty(predictions)
    print(f"평균 예측 불확실성: {uncertainty_stats['mean']:.4f} bits")
    print(f"불확실성 표준편차: {uncertainty_stats['std']:.4f} bits")
    
    # 신뢰도 분석
    confidence_analysis = InformationAnalyzer.analyze_prediction_confidence(
        predictions, y_test_multi)
    print(f"정확한 예측의 평균 신뢰도: {confidence_analysis['correct_predictions']['mean_confidence']:.4f}")
    print(f"틀린 예측의 평균 신뢰도: {confidence_analysis['incorrect_predictions']['mean_confidence']:.4f}")
    
    # 보정 분석
    calibration = InformationAnalyzer.calibration_analysis(predictions, y_test_multi)
    print(f"ECE (Expected Calibration Error): {calibration['ece']:.4f}")
    
    # 3. 정보 병목 이론 실습
    print("\n3. 정보 병목 이론 실습")
    print("-" * 40)
    
    # 간단한 정보 병목 예제
    ib = InformationBottleneck(beta=0.1)
    
    # 가상의 데이터로 정보 병목 분석
    for epoch in range(50):
        # 가상의 X, T, Y 데이터
        x_data = np.random.randn(100, 5)
        t_data = np.random.randn(100, 3)  # 압축된 표현
        y_data = np.random.randint(0, 2, 100)
        
        loss = ib.information_bottleneck_loss(x_data, t_data, y_data)
        
        if epoch % 10 == 0:
            print(f"Epoch {epoch}: IB Loss = {loss:.4f}")
    
    # 4. 고급 손실함수 실습
    print("\n4. 고급 손실함수 실습")
    print("-" * 40)
    
    # Focal Loss 효과 비교
    print("Focal Loss vs 일반 Cross-Entropy 비교:")
    
    # 불균형 심한 데이터
    y_imbalanced = np.array([0] * 95 + [1] * 5)
    y_pred_confident = np.array([0.9] * 95 + [0.1] * 5)  # 과신하는 모델
    
    bce_loss = CrossEntropyLosses.binary_cross_entropy(y_imbalanced, y_pred_confident)
    focal_loss = CrossEntropyLosses.focal_loss(y_imbalanced, y_pred_confident, gamma=2.0)
    
    print(f"Binary Cross-Entropy: {bce_loss:.4f}")
    print(f"Focal Loss (γ=2): {focal_loss:.4f}")
    
    # 라벨 스무딩 효과
    y_hard = np.eye(3)[np.array([0, 1, 2, 0, 1])]
    y_pred_overconfident = np.array([[0.99, 0.005, 0.005],
                                    [0.005, 0.99, 0.005],
                                    [0.005, 0.005, 0.99],
                                    [0.99, 0.005, 0.005],
                                    [0.005, 0.99, 0.005]])
    
    ce_hard = CrossEntropyLosses.categorical_cross_entropy(y_hard, y_pred_overconfident)
    ce_smooth = CrossEntropyLosses.label_smoothing_cross_entropy(
        y_hard, y_pred_overconfident, epsilon_smooth=0.1)
    
    print(f"\n하드 레이블 Cross-Entropy: {ce_hard:.4f}")
    print(f"라벨 스무딩 Cross-Entropy: {ce_smooth:.4f}")
    
    # 5. 시각화
    print("\n5. 시각화 생성 중...")
    print("-" * 40)
    
    viz = LossVisualization()
    
    # 손실함수 비교
    viz.plot_loss_functions_comparison()
    
    # 불확실성 분포
    viz.plot_uncertainty_distribution(predictions, y_test_multi)
    
    # 보정 곡선
    viz.plot_calibration_curve(predictions, y_test_multi)
    
    # 정보 병목 궤적
    ib.plot_information_plane()
    
    print("\n종합 실습 완료!")
    print("=" * 60)

# ================================
# 10. 고급 응용 예제
# ================================

def advanced_applications():
    """고급 응용 사례들"""
    
    print("\n고급 응용: 실제 문제 해결")
    print("=" * 40)
    
    # 1. 텍스트 분류에서의 정보 이론적 접근
    print("1. 정보 이론적 특성 중요도 분석")
    
    # 고차원 희소 데이터 시뮬레이션 (텍스트 유사)
    np.random.seed(42)
    n_samples, n_features = 500, 100
    
    # 중요한 특성과 노이즈 특성 구분
    important_features = 10
    X_important = np.random.randn(n_samples, important_features)
    X_noise = np.random.randn(n_samples, n_features - important_features) * 0.1
    
    X = np.column_stack([X_important, X_noise])
    
    # 타겟 생성 (중요한 특성에만 의존)
    y = (np.sum(X_important, axis=1) > 0).astype(int)
    
    # 정보 이론적 특성 선택
    feature_importance = []
    for i in range(n_features):
        # 특성을 이산화
        feature_discrete = pd.cut(X[:, i], bins=5, labels=False)
        
        # 상호 정보량 계산
        mi = InformationAnalyzer._estimate_mutual_information_simple(feature_discrete, y)
        feature_importance.append(mi)
    
    feature_importance = np.array(feature_importance)
    top_features = np.argsort(feature_importance)[-10:]
    
    print(f"상위 10개 중요 특성: {top_features}")
    print(f"실제 중요 특성: {list(range(important_features))}")
    print(f"정확히 찾은 비율: {len(set(top_features) & set(range(important_features)))/important_features:.2f}")
    
    # 2. 모델 앙상블에서의 불확실성 정량화
    print("\n2. 앙상블 불확실성 정량화")
    
    # 여러 모델의 예측 생성 (앙상블 시뮬레이션)
    n_models = 5
    n_samples = 200
    n_classes = 3
    
    ensemble_predictions = []
    for i in range(n_models):
        # 각 모델마다 약간 다른 예측
        base_pred = np.random.dirichlet(np.ones(n_classes), n_samples)
        noise = np.random.normal(0, 0.1, base_pred.shape)
        pred = base_pred + noise
        pred = np.abs(pred)  # 음수 제거
        pred = pred / np.sum(pred, axis=1, keepdims=True)  # 정규화
        ensemble_predictions.append(pred)
    
    # 앙상블 평균
    mean_prediction = np.mean(ensemble_predictions, axis=0)
    
    # 예측 불확실성 (엔트로피)
    predictive_uncertainty = -np.sum(mean_prediction * np.log(mean_prediction + 1e-15), axis=1)
    
    # 모델 불확실성 (예측 간 분산)
    pred_variance = np.var(ensemble_predictions, axis=0)
    model_uncertainty = np.mean(pred_variance, axis=1)
    
    print(f"평균 예측 불확실성: {np.mean(predictive_uncertainty):.4f}")
    print(f"평균 모델 불확실성: {np.mean(model_uncertainty):.4f}")
    
    # 불확실성 시각화
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.scatter(predictive_uncertainty, model_uncertainty, alpha=0.6)
    plt.xlabel('예측 불확실성 (Epistemic)')
    plt.ylabel('모델 불확실성 (Aleatoric)')
    plt.title('불확실성 종류별 분포')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.hist(predictive_uncertainty, alpha=0.7, bins=20, label='예측 불확실성')
    plt.hist(model_uncertainty, alpha=0.7, bins=20, label='모델 불확실성')
    plt.xlabel('불확실성 값')
    plt.ylabel('빈도')
    plt.title('불확실성 분포')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 3. 온라인 학습에서의 적응적 손실함수
    print("\n3. 적응적 손실함수 실험")
    
    # 시간에 따라 변하는 데이터 분포 시뮬레이션
    n_timesteps = 100
    learning_rates = []
    focal_gammas = []
    
    for t in range(n_timesteps):
        # 시간에 따라 클래스 불균형 변화
        imbalance_ratio = 0.1 + 0.8 * (t / n_timesteps)
        
        # 현재 시점의 데이터
        n_positive = int(100 * imbalance_ratio)
        n_negative = 100 - n_positive
        
        y_current = np.array([1] * n_positive + [0] * n_negative)
        
        # 클래스 불균형에 따른 Focal Loss 감마 조정
        gamma_adaptive = 2.0 + 3.0 * (1 - imbalance_ratio)  # 불균형할수록 큰 감마
        focal_gammas.append(gamma_adaptive)
        
        # 학습률도 적응적으로 조정
        lr_adaptive = 0.01 * (1 + imbalance_ratio)
        learning_rates.append(lr_adaptive)
    
    # 적응적 매개변수 시각화
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(focal_gammas, label='Focal Loss γ')
    plt.xlabel('시간 단계')
    plt.ylabel('감마 값')
    plt.title('적응적 Focal Loss 매개변수')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(learning_rates, label='학습률', color='orange')
    plt.xlabel('시간 단계')
    plt.ylabel('학습률')
    plt.title('적응적 학습률')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    plt.show()
    
    print("고급 응용 실습 완료!")

# 상호 정보량 간단 추정 함수 추가
class InformationAnalyzer:
    @staticmethod
    def _estimate_mutual_information_simple(x, y):
        """간단한 상호 정보량 추정"""
        from collections import Counter
        
        # 결합 분포와 주변 분포 계산
        joint_counts = Counter(zip(x, y))
        x_counts = Counter(x)
        y_counts = Counter(y)
        
        n_total = len(x)
        mi = 0
        
        for (xi, yi), joint_count in joint_counts.items():
            p_xy = joint_count / n_total
            p_x = x_counts[xi] / n_total
            p_y = y_counts[yi] / n_total
            
            if p_xy > 0 and p_x > 0 and p_y > 0:
                mi += p_xy * np.log2(p_xy / (p_x * p_y))
        
        return mi

# ================================
# 메인 실행
# ================================

if __name__ == "__main__":
    print("Day 31: 크로스 엔트로피와 손실함수 실습을 시작합니다!")
    print("이 실습에서는 다양한 손실함수와 정보 이론적 정규화를 실제로 구현하고 비교해봅니다.")
    
    # 종합 실습 실행
    comprehensive_examples()
    
    # 고급 응용 실행
    advanced_applications()
    
    print("\n🎉 Day 31 실습이 완료되었습니다!")
    print("크로스 엔트로피와 손실함수의 정보 이론적 기초를 완전히 마스터했습니다.")
    print("\n다음은 Day 32: 정보 기하학입니다.")