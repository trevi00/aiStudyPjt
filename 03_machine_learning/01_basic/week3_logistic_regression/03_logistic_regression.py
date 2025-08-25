"""
머신러닝 기초 - 3주차: 로지스틱 회귀 (Logistic Regression)
=========================================================

로지스틱 회귀는 분류 문제를 해결하기 위한 선형 모델입니다.
확률론적 접근을 통해 클래스에 속할 확률을 예측합니다.

주요 학습 내용:
1. 이진 분류와 시그모이드 함수
2. 우도함수와 크로스 엔트로피
3. 다중 클래스 분류 전략
4. 정규화와 특성 선택
5. ROC 곡선과 AUC 분석

필요한 라이브러리:
pip install scikit-learn pandas numpy matplotlib seaborn
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer, load_iris, make_classification
from sklearn.model_selection import train_test_split, cross_val_score, validation_curve
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, roc_auc_score
)
from sklearn.multiclass import OneVsRestClassifier, OneVsOneClassifier
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("머신러닝 기초 - 3주차: 로지스틱 회귀")
print("=" * 60)

# 1. 이진 분류와 시그모이드 함수
print("\n1. 이진 분류와 시그모이드 함수")
print("=" * 50)

def demonstrate_sigmoid_function():
    """시그모이드 함수 시연"""
    
    print("로지스틱 회귀의 핵심:")
    print("  선형회귀: y = wx + b")
    print("  로지스틱회귀: p = σ(wx + b) = 1 / (1 + e^-(wx+b))")
    print("  여기서 σ는 시그모이드 함수")
    print()
    
    print("시그모이드 함수의 특징:")
    print("  - 출력 범위: (0, 1)")
    print("  - S자 모양의 곡선")
    print("  - 미분 가능한 연속함수")
    print("  - σ'(z) = σ(z)(1 - σ(z))")
    print()
    
    def sigmoid(z):
        """시그모이드 함수"""
        # 수치적 안정성을 위한 클리핑
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def sigmoid_derivative(z):
        """시그모이드 함수의 도함수"""
        s = sigmoid(z)
        return s * (1 - s)
    
    # 시그모이드 함수 시각화
    z = np.linspace(-10, 10, 1000)
    sigmoid_values = sigmoid(z)
    sigmoid_derivative_values = sigmoid_derivative(z)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # 시그모이드 함수
    axes[0].plot(z, sigmoid_values, 'b-', linewidth=2, label='σ(z)')
    axes[0].axhline(y=0.5, color='r', linestyle='--', alpha=0.7, label='결정 경계')
    axes[0].axvline(x=0, color='r', linestyle='--', alpha=0.7)
    axes[0].set_xlabel('z')
    axes[0].set_ylabel('σ(z)')
    axes[0].set_title('시그모이드 함수')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[0].set_ylim(-0.1, 1.1)
    
    # 시그모이드 도함수
    axes[1].plot(z, sigmoid_derivative_values, 'g-', linewidth=2, label="σ'(z)")
    axes[1].axvline(x=0, color='r', linestyle='--', alpha=0.7)
    axes[1].set_xlabel('z')
    axes[1].set_ylabel("σ'(z)")
    axes[1].set_title('시그모이드 함수의 도함수')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    
    # 다른 활성화 함수들과 비교
    tanh_values = np.tanh(z)
    relu_values = np.maximum(0, z)
    
    axes[2].plot(z, sigmoid_values, 'b-', linewidth=2, label='Sigmoid')
    axes[2].plot(z, tanh_values, 'r-', linewidth=2, label='Tanh')
    axes[2].plot(z, relu_values, 'g-', linewidth=2, label='ReLU')
    axes[2].set_xlabel('z')
    axes[2].set_ylabel('출력값')
    axes[2].set_title('활성화 함수 비교')
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()
    axes[2].set_ylim(-1.1, 3)
    
    plt.tight_layout()
    plt.show()
    
    # 시그모이드 함수의 특성 분석
    print("시그모이드 함수 분석:")
    print(f"  z=0일 때: σ(0) = {sigmoid(0):.3f}")
    print(f"  z=2일 때: σ(2) = {sigmoid(2):.3f}")
    print(f"  z=-2일 때: σ(-2) = {sigmoid(-2):.3f}")
    print(f"  z=5일 때: σ(5) = {sigmoid(5):.3f}")
    print(f"  z=-5일 때: σ(-5) = {sigmoid(-5):.3f}")
    print()
    
    print("결정 경계:")
    print("  p ≥ 0.5 → 클래스 1")
    print("  p < 0.5 → 클래스 0")
    print("  z ≥ 0 → 클래스 1")
    print("  z < 0 → 클래스 0")
    
    return sigmoid

sigmoid_func = demonstrate_sigmoid_function()

# 2. 간단한 이진 분류 예제
print("\n2. 간단한 이진 분류 예제")
print("=" * 50)

def demonstrate_binary_classification():
    """이진 분류 시연"""
    
    # 간단한 2D 분류 데이터 생성
    np.random.seed(42)
    X, y = make_classification(n_samples=200, n_features=2, n_redundant=0,
                             n_informative=2, n_clusters_per_class=1,
                             random_state=42)
    
    print("이진 분류 데이터:")
    print(f"  샘플 수: {len(X)}")
    print(f"  특성 수: {X.shape[1]}")
    print(f"  클래스 분포: {np.bincount(y)}")
    print()
    
    # 데이터 분할
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # 특성 스케일링
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 로지스틱 회귀 모델
    model = LogisticRegression(random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # 예측
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)
    
    # 성능 평가
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print("모델 성능:")
    print(f"  정확도: {accuracy:.3f}")
    print(f"  정밀도: {precision:.3f}")
    print(f"  재현율: {recall:.3f}")
    print(f"  F1-점수: {f1:.3f}")
    print()
    
    print("모델 파라미터:")
    print(f"  가중치: {model.coef_[0]}")
    print(f"  절편: {model.intercept_[0]:.3f}")
    print()
    
    # 결정경계 시각화
    def plot_decision_boundary(X, y, model, scaler, title):
        """결정경계 플롯"""
        plt.figure(figsize=(10, 8))
        
        # 격자 생성
        h = 0.02
        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                            np.arange(y_min, y_max, h))
        
        # 격자점에서 예측
        grid_points = np.c_[xx.ravel(), yy.ravel()]
        grid_points_scaled = scaler.transform(grid_points)
        Z = model.predict_proba(grid_points_scaled)[:, 1]
        Z = Z.reshape(xx.shape)
        
        # 등고선 플롯 (확률)
        contour = plt.contourf(xx, yy, Z, levels=20, alpha=0.3, cmap='RdYlBu')
        plt.colorbar(contour, label='클래스 1 확률')
        
        # 결정경계 (확률 = 0.5)
        plt.contour(xx, yy, Z, levels=[0.5], colors='black', linewidths=2, linestyles='--')
        
        # 데이터 포인트
        scatter = plt.scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', edgecolors='black')
        plt.xlabel('특성 1')
        plt.ylabel('특성 2')
        plt.title(title)
        
        # 범례
        handles, labels = scatter.legend_elements()
        plt.legend(handles, ['클래스 0', '클래스 1'])
        
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    plot_decision_boundary(X_test, y_test, model, scaler, 
                          '로지스틱 회귀 결정경계 (테스트 데이터)')
    
    # 확률 예측 분석
    print("확률 예측 분석 (처음 10개 테스트 샘플):")
    print("실제 | 예측 | 클래스0 확률 | 클래스1 확률")
    print("-" * 45)
    for i in range(min(10, len(y_test))):
        actual = y_test[i]
        predicted = y_pred[i]
        prob_0 = y_pred_proba[i, 0]
        prob_1 = y_pred_proba[i, 1]
        print(f"  {actual}  |  {predicted}  |    {prob_0:.3f}     |    {prob_1:.3f}")
    
    return model, X_test_scaled, y_test, y_pred_proba

binary_model, X_test_binary, y_test_binary, proba_binary = demonstrate_binary_classification()

# 3. 우도함수와 크로스 엔트로피
print("\n3. 우도함수와 크로스 엔트로피")
print("=" * 50)

def demonstrate_likelihood_and_cross_entropy():
    """우도함수와 크로스 엔트로피 설명"""
    
    print("로지스틱 회귀의 손실함수:")
    print("  선형회귀: MSE = (1/2m) Σ(h(x) - y)²")
    print("  로지스틱회귀: Cross-Entropy = -(1/m) Σ[y*log(h(x)) + (1-y)*log(1-h(x))]")
    print()
    
    print("우도함수 (Likelihood):")
    print("  P(y|x) = h(x)^y * (1-h(x))^(1-y)")
    print("  전체 우도: L = Π P(yᵢ|xᵢ)")
    print("  로그 우도: log L = Σ[yᵢ*log(h(xᵢ)) + (1-yᵢ)*log(1-h(xᵢ))]")
    print("  목표: 로그 우도 최대화 = 크로스 엔트로피 최소화")
    print()
    
    def cross_entropy_loss(y_true, y_pred):
        """크로스 엔트로피 손실 함수"""
        # 수치적 안정성을 위한 클리핑
        y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    
    # 손실함수 시각화
    y_true_examples = [0, 1]
    probabilities = np.linspace(0.001, 0.999, 1000)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # 실제 클래스가 0일 때의 손실
    loss_class_0 = [-np.log(1 - p) for p in probabilities]
    axes[0].plot(probabilities, loss_class_0, 'b-', linewidth=2)
    axes[0].set_xlabel('예측 확률 (클래스 1)')
    axes[0].set_ylabel('손실')
    axes[0].set_title('실제 클래스 = 0일 때 손실')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim(0, 5)
    
    # 실제 클래스가 1일 때의 손실
    loss_class_1 = [-np.log(p) for p in probabilities]
    axes[1].plot(probabilities, loss_class_1, 'r-', linewidth=2)
    axes[1].set_xlabel('예측 확률 (클래스 1)')
    axes[1].set_ylabel('손실')
    axes[1].set_title('실제 클래스 = 1일 때 손실')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim(0, 5)
    
    # 크로스 엔트로피 vs MSE 비교
    y_true = 1
    mse_loss = [(p - y_true)**2 for p in probabilities]
    ce_loss = [-np.log(p) for p in probabilities]
    
    axes[2].plot(probabilities, mse_loss, 'g-', linewidth=2, label='MSE')
    axes[2].plot(probabilities, ce_loss, 'r-', linewidth=2, label='Cross-Entropy')
    axes[2].set_xlabel('예측 확률 (클래스 1)')
    axes[2].set_ylabel('손실')
    axes[2].set_title('손실함수 비교 (실제=1)')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    axes[2].set_ylim(0, 3)
    
    plt.tight_layout()
    plt.show()
    
    # 실제 예측에서의 크로스 엔트로피 계산
    ce_loss_value = cross_entropy_loss(y_test_binary, proba_binary[:, 1])
    print(f"테스트 데이터의 크로스 엔트로피 손실: {ce_loss_value:.4f}")
    
    # 다양한 예측 확률에서의 손실 계산
    print("\\n예측 확률별 손실 (실제 클래스 = 1):")
    test_probs = [0.1, 0.3, 0.5, 0.7, 0.9, 0.99]
    for prob in test_probs:
        loss = -np.log(prob)
        print(f"  p = {prob:.2f} → 손실 = {loss:.3f}")
    
    print("\\n예측 확률별 손실 (실제 클래스 = 0):")
    for prob in test_probs:
        loss = -np.log(1 - prob)
        print(f"  p = {prob:.2f} → 손실 = {loss:.3f}")

demonstrate_likelihood_and_cross_entropy()

# 4. 로지스틱 회귀 직접 구현
print("\n4. 로지스틱 회귀 직접 구현")
print("=" * 50)

class LogisticRegressionFromScratch:
    """로지스틱 회귀 직접 구현"""
    
    def __init__(self, learning_rate=0.01, max_iterations=1000, tolerance=1e-6):
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.costs = []
        self.weights_history = []
    
    def sigmoid(self, z):
        """시그모이드 함수"""
        z = np.clip(z, -500, 500)  # 오버플로우 방지
        return 1 / (1 + np.exp(-z))
    
    def cost_function(self, X, y, w, b):
        """크로스 엔트로피 비용함수"""
        m = len(y)
        z = X @ w + b
        h = self.sigmoid(z)
        
        # 수치적 안정성을 위한 클리핑
        h = np.clip(h, 1e-15, 1 - 1e-15)
        
        cost = -(1/m) * np.sum(y * np.log(h) + (1 - y) * np.log(1 - h))
        return cost
    
    def compute_gradients(self, X, y, w, b):
        """기울기 계산"""
        m = len(y)
        z = X @ w + b
        h = self.sigmoid(z)
        
        dw = (1/m) * X.T @ (h - y)
        db = (1/m) * np.sum(h - y)
        
        return dw, db
    
    def fit(self, X, y):
        """경사하강법으로 모델 훈련"""
        # 가중치 초기화
        n_features = X.shape[1]
        self.w = np.random.normal(0, 0.01, n_features)
        self.b = 0
        
        prev_cost = float('inf')
        
        for i in range(self.max_iterations):
            # 비용 계산
            cost = self.cost_function(X, y, self.w, self.b)
            self.costs.append(cost)
            self.weights_history.append((self.w.copy(), self.b))
            
            # 기울기 계산
            dw, db = self.compute_gradients(X, y, self.w, self.b)
            
            # 가중치 업데이트
            self.w -= self.learning_rate * dw
            self.b -= self.learning_rate * db
            
            # 수렴 검사
            if abs(prev_cost - cost) < self.tolerance:
                print(f"  수렴: {i+1}번째 반복에서 수렴")
                break
            
            prev_cost = cost
            
            if i % 100 == 0:
                print(f"  반복 {i}: 비용 = {cost:.6f}")
        
        return self
    
    def predict_proba(self, X):
        """확률 예측"""
        z = X @ self.w + self.b
        return self.sigmoid(z)
    
    def predict(self, X):
        """클래스 예측"""
        probabilities = self.predict_proba(X)
        return (probabilities >= 0.5).astype(int)

def demonstrate_custom_logistic_regression():
    """직접 구현한 로지스틱 회귀 시연"""
    
    print("로지스틱 회귀 직접 구현:")
    
    # 간단한 데이터 생성
    np.random.seed(42)
    X, y = make_classification(n_samples=300, n_features=2, n_redundant=0,
                             n_informative=2, n_clusters_per_class=1, 
                             random_state=42)
    
    # 데이터 분할 및 스케일링
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 직접 구현한 모델
    print("\\n직접 구현한 로지스틱 회귀:")
    custom_model = LogisticRegressionFromScratch(learning_rate=0.1, max_iterations=1000)
    custom_model.fit(X_train_scaled, y_train)
    
    custom_pred = custom_model.predict(X_test_scaled)
    custom_accuracy = accuracy_score(y_test, custom_pred)
    
    # Scikit-learn 모델
    sklearn_model = LogisticRegression(random_state=42, max_iter=1000)
    sklearn_model.fit(X_train_scaled, y_train)
    sklearn_pred = sklearn_model.predict(X_test_scaled)
    sklearn_accuracy = accuracy_score(y_test, sklearn_pred)
    
    print(f"\\n성능 비교:")
    print(f"  직접 구현: 정확도 = {custom_accuracy:.3f}")
    print(f"  Scikit-learn: 정확도 = {sklearn_accuracy:.3f}")
    
    # 파라미터 비교
    print(f"\\n파라미터 비교:")
    print(f"  직접 구현: w = {custom_model.w}, b = {custom_model.b:.3f}")
    print(f"  Scikit-learn: w = {sklearn_model.coef_[0]}, b = {sklearn_model.intercept_[0]:.3f}")
    
    # 시각화
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # 비용함수 변화
    axes[0].plot(custom_model.costs)
    axes[0].set_xlabel('반복 횟수')
    axes[0].set_ylabel('크로스 엔트로피 손실')
    axes[0].set_title('훈련 과정에서의 손실 변화')
    axes[0].grid(True, alpha=0.3)
    
    # 가중치 변화 궤적
    weights = np.array([w[0] for w, b in custom_model.weights_history])
    biases = np.array([b for w, b in custom_model.weights_history])
    
    axes[1].plot(weights[:, 0], weights[:, 1], 'o-', markersize=1, alpha=0.7)
    axes[1].scatter(weights[0, 0], weights[0, 1], color='green', s=100, marker='s', label='시작')
    axes[1].scatter(weights[-1, 0], weights[-1, 1], color='red', s=100, marker='*', label='끝')
    axes[1].set_xlabel('w₁')
    axes[1].set_ylabel('w₂')
    axes[1].set_title('가중치 변화 궤적')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # 예측 확률 비교
    custom_proba = custom_model.predict_proba(X_test_scaled)
    sklearn_proba = sklearn_model.predict_proba(X_test_scaled)[:, 1]
    
    axes[2].scatter(custom_proba, sklearn_proba, alpha=0.6)
    axes[2].plot([0, 1], [0, 1], 'r--', linewidth=2)
    axes[2].set_xlabel('직접 구현 확률')
    axes[2].set_ylabel('Scikit-learn 확률')
    axes[2].set_title('예측 확률 비교')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return custom_model

custom_logistic_model = demonstrate_custom_logistic_regression()

# 5. ROC 곡선과 AUC 분석
print("\n5. ROC 곡선과 AUC 분석")
print("=" * 50)

def demonstrate_roc_and_auc():
    """ROC 곡선과 AUC 분석"""
    
    print("ROC 곡선과 AUC:")
    print("  ROC (Receiver Operating Characteristic) 곡선:")
    print("    - X축: False Positive Rate (FPR) = FP / (FP + TN)")
    print("    - Y축: True Positive Rate (TPR) = TP / (TP + FN) = Recall")
    print("    - 다양한 임계값에서의 TPR vs FPR 플롯")
    print()
    print("  AUC (Area Under the Curve):")
    print("    - ROC 곡선 아래의 면적")
    print("    - 범위: 0~1 (1에 가까울수록 좋음)")
    print("    - 0.5: 무작위 분류기 수준")
    print("    - 1.0: 완벽한 분류기")
    print()
    
    # 실제 데이터로 ROC 분석
    breast_cancer = load_breast_cancer()
    X, y = breast_cancer.data, breast_cancer.target
    
    # 데이터 분할
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, 
                                                        random_state=42, stratify=y)
    
    # 특성 스케일링
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 여러 모델로 비교
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Logistic Regression (C=0.1)': LogisticRegression(C=0.1, random_state=42, max_iter=1000),
        'Logistic Regression (C=10)': LogisticRegression(C=10, random_state=42, max_iter=1000)
    }
    
    plt.figure(figsize=(15, 10))
    
    # ROC 곡선 플롯
    plt.subplot(2, 2, 1)
    
    for name, model in models.items():
        # 모델 훈련
        model.fit(X_train_scaled, y_train)
        
        # 예측 확률
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        # ROC 곡선 계산
        fpr, tpr, thresholds = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        
        # ROC 곡선 플롯
        plt.plot(fpr, tpr, linewidth=2, label=f'{name} (AUC = {roc_auc:.3f})')
    
    # 대각선 (무작위 분류기)
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='무작위 분류기 (AUC = 0.5)')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC 곡선 비교')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Precision-Recall 곡선
    plt.subplot(2, 2, 2)
    
    for name, model in models.items():
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_proba)
        avg_precision = np.mean(precision)
        
        plt.plot(recall, precision, linewidth=2, 
                label=f'{name} (AP = {avg_precision:.3f})')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall 곡선')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 임계값에 따른 성능 변화
    plt.subplot(2, 2, 3)
    
    # 기본 로지스틱 회귀 모델 사용
    base_model = models['Logistic Regression']
    y_proba = base_model.predict_proba(X_test_scaled)[:, 1]
    
    thresholds = np.linspace(0, 1, 100)
    accuracies = []
    precisions = []
    recalls = []
    f1_scores = []
    
    for threshold in thresholds:
        y_pred_threshold = (y_proba >= threshold).astype(int)
        
        if len(np.unique(y_pred_threshold)) > 1:  # 두 클래스 모두 예측된 경우만
            accuracies.append(accuracy_score(y_test, y_pred_threshold))
            precisions.append(precision_score(y_test, y_pred_threshold, zero_division=0))
            recalls.append(recall_score(y_test, y_pred_threshold, zero_division=0))
            f1_scores.append(f1_score(y_test, y_pred_threshold, zero_division=0))
        else:
            accuracies.append(0)
            precisions.append(0)
            recalls.append(0)
            f1_scores.append(0)
    
    plt.plot(thresholds, accuracies, label='Accuracy', linewidth=2)
    plt.plot(thresholds, precisions, label='Precision', linewidth=2)
    plt.plot(thresholds, recalls, label='Recall', linewidth=2)
    plt.plot(thresholds, f1_scores, label='F1-Score', linewidth=2)
    plt.axvline(x=0.5, color='red', linestyle='--', alpha=0.7, label='기본 임계값')
    
    plt.xlabel('임계값')
    plt.ylabel('성능 지표')
    plt.title('임계값에 따른 성능 변화')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 혼동행렬
    plt.subplot(2, 2, 4)
    
    y_pred_default = base_model.predict(X_test_scaled)
    cm = confusion_matrix(y_test, y_pred_default)
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['악성', '양성'], yticklabels=['악성', '양성'])
    plt.title('혼동행렬')
    plt.xlabel('예측')
    plt.ylabel('실제')
    
    plt.tight_layout()
    plt.show()
    
    # 성능 지표 자세한 분석
    print("\\n상세 성능 분석:")
    for name, model in models.items():
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc_score = roc_auc_score(y_test, y_proba)
        
        print(f"\\n{name}:")
        print(f"  정확도: {accuracy:.3f}")
        print(f"  정밀도: {precision:.3f}")
        print(f"  재현율: {recall:.3f}")
        print(f"  F1-점수: {f1:.3f}")
        print(f"  AUC: {auc_score:.3f}")
    
    # 분류 리포트
    print("\\n분류 리포트 (기본 로지스틱 회귀):")
    print(classification_report(y_test, base_model.predict(X_test_scaled),
                              target_names=['악성', '양성']))
    
    return models

roc_models = demonstrate_roc_and_auc()

# 6. 다중 클래스 분류
print("\n6. 다중 클래스 분류")
print("=" * 50)

def demonstrate_multiclass_classification():
    """다중 클래스 분류 시연"""
    
    print("다중 클래스 분류 전략:")
    print("  1. One-vs-Rest (OvR):")
    print("     - 각 클래스를 다른 모든 클래스와 구분하는 이진 분류기")
    print("     - K개 클래스 → K개의 이진 분류기")
    print("     - 가장 높은 확률을 가진 클래스를 선택")
    print()
    print("  2. One-vs-One (OvO):")
    print("     - 모든 클래스 쌍에 대해 이진 분류기 생성")
    print("     - K개 클래스 → K(K-1)/2 개의 이진 분류기")
    print("     - 투표를 통해 최종 클래스 결정")
    print()
    print("  3. Multinomial:")
    print("     - 소프트맥스 함수를 사용한 직접적인 다중 클래스 분류")
    print("     - 로지스틱 회귀의 자연스러운 확장")
    print()
    
    # Iris 데이터셋 사용
    iris = load_iris()
    X, y = iris.data, iris.target
    
    # 데이터 분할
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, 
                                                        random_state=42, stratify=y)
    
    # 특성 스케일링
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 다양한 다중 클래스 전략
    strategies = {
        'One-vs-Rest': OneVsRestClassifier(LogisticRegression(random_state=42, max_iter=1000)),
        'One-vs-One': OneVsOneClassifier(LogisticRegression(random_state=42, max_iter=1000)),
        'Multinomial': LogisticRegression(multi_class='multinomial', random_state=42, max_iter=1000)
    }
    
    results = {}
    
    print("다중 클래스 분류 결과:")
    
    for name, model in strategies.items():
        # 모델 훈련
        model.fit(X_train_scaled, y_train)
        
        # 예측
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)
        
        # 성능 계산
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'y_pred': y_pred,
            'y_proba': y_proba
        }
        
        print(f"\\n{name}:")
        print(f"  정확도: {accuracy:.3f}")
        print(f"  정밀도: {precision:.3f}")
        print(f"  재현율: {recall:.3f}")
        print(f"  F1-점수: {f1:.3f}")
    
    # 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('다중 클래스 분류 비교', fontsize=16)
    
    # 성능 비교
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    strategy_names = list(results.keys())
    
    for i, metric in enumerate(metrics):
        ax = axes[0, i] if i < 3 else axes[1, i-3]
        values = [results[name][metric] for name in strategy_names]
        
        bars = ax.bar(strategy_names, values, alpha=0.7)
        ax.set_ylabel(metric.capitalize())
        ax.set_title(f'{metric.capitalize()} 비교')
        ax.set_ylim(0, 1.1)
        
        # 값 표시
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{value:.3f}', ha='center', va='bottom')
        
        ax.grid(True, alpha=0.3)
        plt.setp(ax.get_xticklabels(), rotation=45)
    
    # 혼동행렬들 (Multinomial만)
    ax = axes[1, 2]
    cm = confusion_matrix(y_test, results['Multinomial']['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=iris.target_names, yticklabels=iris.target_names, ax=ax)
    ax.set_title('혼동행렬 (Multinomial)')
    ax.set_xlabel('예측')
    ax.set_ylabel('실제')
    
    # 빈 subplot 제거
    axes[0, 3].remove()
    
    plt.tight_layout()
    plt.show()
    
    # 소프트맥스 확률 분석
    print("\\n소프트맥스 확률 분석 (처음 10개 테스트 샘플, Multinomial):")
    print("실제 | 예측 | setosa | versicolor | virginica")
    print("-" * 50)
    
    multinomial_proba = results['Multinomial']['y_proba']
    multinomial_pred = results['Multinomial']['y_pred']
    
    for i in range(min(10, len(y_test))):
        actual = iris.target_names[y_test[i]]
        predicted = iris.target_names[multinomial_pred[i]]
        proba = multinomial_proba[i]
        
        print(f"{actual:10s} | {predicted:10s} | {proba[0]:.3f} | {proba[1]:.3f} | {proba[2]:.3f}")
    
    # One-vs-Rest 분류기들의 계수 분석
    print("\\nOne-vs-Rest 분류기 계수 분석:")
    ovr_model = results['One-vs-Rest']['model']
    
    for i, estimator in enumerate(ovr_model.estimators_):
        print(f"\\n{iris.target_names[i]} vs Rest:")
        for j, feature in enumerate(iris.feature_names):
            print(f"  {feature}: {estimator.coef_[0][j]:.3f}")
    
    return results

multiclass_results = demonstrate_multiclass_classification()

# 7. 정규화와 특성 선택
print("\n7. 정규화와 특성 선택")
print("=" * 50)

def demonstrate_regularization_in_logistic():
    """로지스틱 회귀에서의 정규화"""
    
    print("로지스틱 회귀 정규화:")
    print("  L1 정규화 (Lasso): J = -log L + λ∑|wᵢ|")
    print("  L2 정규화 (Ridge): J = -log L + λ∑wᵢ²")
    print("  Elastic Net: J = -log L + λ₁∑|wᵢ| + λ₂∑wᵢ²")
    print()
    print("  C 파라미터: sklearn에서는 C = 1/λ (역수 관계)")
    print("  C가 클수록 → 정규화 약함 → 복잡한 모델")
    print("  C가 작을수록 → 정규화 강함 → 단순한 모델")
    print()
    
    # 고차원 데이터 생성
    np.random.seed(42)
    X, y = make_classification(n_samples=500, n_features=20, n_informative=10,
                             n_redundant=5, n_clusters_per_class=1, random_state=42)
    
    # 데이터 분할
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, 
                                                        random_state=42, stratify=y)
    
    # 스케일링
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 다양한 C 값 실험
    C_values = np.logspace(-4, 2, 20)  # 0.0001 ~ 100
    
    penalties = ['l1', 'l2', 'elasticnet']
    results = {}
    
    for penalty in penalties:
        train_scores = []
        test_scores = []
        coef_paths = []
        
        for C in C_values:
            if penalty == 'elasticnet':
                # Elastic Net은 liblinear solver를 지원하지 않으므로 saga 사용
                model = LogisticRegression(penalty=penalty, C=C, solver='saga',
                                         l1_ratio=0.5, random_state=42, max_iter=2000)
            elif penalty == 'l1':
                model = LogisticRegression(penalty=penalty, C=C, solver='liblinear',
                                         random_state=42, max_iter=1000)
            else:  # l2
                model = LogisticRegression(penalty=penalty, C=C, solver='liblinear',
                                         random_state=42, max_iter=1000)
            
            try:
                model.fit(X_train_scaled, y_train)
                
                train_score = model.score(X_train_scaled, y_train)
                test_score = model.score(X_test_scaled, y_test)
                
                train_scores.append(train_score)
                test_scores.append(test_score)
                coef_paths.append(model.coef_[0].copy())
            except:
                # 수렴하지 않은 경우 0으로 처리
                train_scores.append(0)
                test_scores.append(0)
                coef_paths.append(np.zeros(X.shape[1]))
        
        results[penalty] = {
            'train_scores': train_scores,
            'test_scores': test_scores,
            'coef_paths': np.array(coef_paths)
        }
    
    # 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('로지스틱 회귀 정규화 효과', fontsize=16)
    
    colors = ['red', 'blue', 'green']
    
    # 첫 번째 행: 검증 곡선
    for i, (penalty, color) in enumerate(zip(penalties, colors)):
        ax = axes[0, i]
        result = results[penalty]
        
        ax.semilogx(C_values, result['train_scores'], 'o-', color=color,
                   alpha=0.7, label='훈련 점수')
        ax.semilogx(C_values, result['test_scores'], 's-', color=color,
                   alpha=0.7, label='테스트 점수')
        
        # 최적 C 찾기
        best_C_idx = np.argmax(result['test_scores'])
        best_C = C_values[best_C_idx]
        best_score = result['test_scores'][best_C_idx]
        
        ax.axvline(x=best_C, color='black', linestyle='--', alpha=0.5)
        ax.scatter([best_C], [best_score], color='red', s=100, marker='*', zorder=5)
        
        ax.set_xlabel('C (정규화 강도의 역수)')
        ax.set_ylabel('정확도')
        ax.set_title(f'{penalty.upper()} 정규화\\n최적 C = {best_C:.4f}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # 두 번째 행: 계수 경로
    for i, (penalty, color) in enumerate(zip(penalties, colors)):
        ax = axes[1, i]
        result = results[penalty]
        
        # 각 특성별 계수 변화 플롯
        for j in range(min(10, X.shape[1])):  # 처음 10개 특성만
            ax.semilogx(C_values, result['coef_paths'][:, j], alpha=0.7, linewidth=1)
        
        ax.set_xlabel('C (정규화 강도의 역수)')
        ax.set_ylabel('회귀 계수')
        ax.set_title(f'{penalty.upper()} 계수 경로')
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 최적 모델들로 특성 중요도 비교
    print("\\n최적 정규화 모델 비교:")
    
    best_models = {}
    for penalty in penalties:
        result = results[penalty]
        best_C_idx = np.argmax(result['test_scores'])
        best_C = C_values[best_C_idx]
        
        # 최적 C로 모델 재훈련
        if penalty == 'elasticnet':
            model = LogisticRegression(penalty=penalty, C=best_C, solver='saga',
                                     l1_ratio=0.5, random_state=42, max_iter=2000)
        elif penalty == 'l1':
            model = LogisticRegression(penalty=penalty, C=best_C, solver='liblinear',
                                     random_state=42, max_iter=1000)
        else:
            model = LogisticRegression(penalty=penalty, C=best_C, solver='liblinear',
                                     random_state=42, max_iter=1000)
        
        model.fit(X_train_scaled, y_train)
        best_models[penalty] = model
        
        # 성능 평가
        train_acc = model.score(X_train_scaled, y_train)
        test_acc = model.score(X_test_scaled, y_test)
        
        # 0이 아닌 계수의 개수
        non_zero_coef = np.sum(np.abs(model.coef_[0]) > 1e-5)
        
        print(f"\\n{penalty.upper()} (C = {best_C:.4f}):")
        print(f"  훈련 정확도: {train_acc:.3f}")
        print(f"  테스트 정확도: {test_acc:.3f}")
        print(f"  선택된 특성 수: {non_zero_coef}/{X.shape[1]}")
    
    # 특성 중요도 시각화
    plt.figure(figsize=(15, 8))
    
    feature_names = [f'특성_{i+1}' for i in range(X.shape[1])]
    x = np.arange(X.shape[1])
    width = 0.25
    
    for i, (penalty, model) in enumerate(best_models.items()):
        coef = model.coef_[0]
        plt.bar(x + i*width, coef, width, label=penalty.upper(), alpha=0.7)
    
    plt.xlabel('특성')
    plt.ylabel('회귀 계수')
    plt.title('정규화 방법별 특성 중요도 비교')
    plt.xticks(x + width, [f'F{i+1}' for i in range(X.shape[1])], rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    return best_models

regularization_models = demonstrate_regularization_in_logistic()

# 8. 실습 프로젝트: 타이타닉 생존 예측
print("\n8. 실습 프로젝트: 타이타닉 생존 예측")
print("=" * 50)

class TitanicSurvivalProject:
    """타이타닉 생존 예측 프로젝트"""
    
    def __init__(self):
        # 타이타닉 유사 데이터 생성
        np.random.seed(42)
        n_samples = 891
        
        # 특성 생성
        pclass = np.random.choice([1, 2, 3], size=n_samples, p=[0.24, 0.21, 0.55])
        sex = np.random.choice([0, 1], size=n_samples, p=[0.65, 0.35])  # 0: male, 1: female
        age = np.random.normal(29, 14, n_samples)
        age = np.clip(age, 1, 80)
        sibsp = np.random.poisson(0.5, n_samples)
        parch = np.random.poisson(0.38, n_samples)
        fare = np.random.exponential(30, n_samples)
        
        # 생존 확률 계산 (실제 타이타닉 패턴 반영)
        survival_prob = (
            0.1 +  # 기본 생존율
            0.4 * sex +  # 여성이 생존율 높음
            0.2 * (pclass == 1) + 0.1 * (pclass == 2) +  # 1등석 생존율 높음
            -0.01 * age +  # 나이 어릴수록 생존율 높음
            -0.05 * sibsp +  # 형제자매 많을수록 생존율 낮음
            -0.05 * parch +  # 부모자녀 많을수록 생존율 낮음
            0.002 * np.log(fare + 1)  # 요금 높을수록 생존율 높음
        )
        
        survival_prob = np.clip(survival_prob, 0, 1)
        survived = np.random.binomial(1, survival_prob)
        
        self.data = pd.DataFrame({
            'Pclass': pclass,
            'Sex': sex,
            'Age': age,
            'SibSp': sibsp,
            'Parch': parch,
            'Fare': fare,
            'Survived': survived
        })
        
        self.feature_names = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']
        self.feature_descriptions = {
            'Pclass': '객실 등급 (1: 1등석, 2: 2등석, 3: 3등석)',
            'Sex': '성별 (0: 남성, 1: 여성)',
            'Age': '나이',
            'SibSp': '형제자매/배우자 수',
            'Parch': '부모/자녀 수',
            'Fare': '요금'
        }
    
    def exploratory_analysis(self):
        """탐색적 데이터 분석"""
        print("1. 탐색적 데이터 분석")
        print("-" * 30)
        
        print("데이터 기본 정보:")
        print(f"  총 승객 수: {len(self.data)}")
        print(f"  생존자 수: {self.data['Survived'].sum()}")
        print(f"  생존율: {self.data['Survived'].mean()*100:.1f}%")
        
        print("\\n특성별 생존율:")
        # 성별에 따른 생존율
        gender_survival = self.data.groupby('Sex')['Survived'].agg(['count', 'sum', 'mean'])
        print("성별:")
        print(f"  남성: {gender_survival.loc[0, 'mean']*100:.1f}% ({gender_survival.loc[0, 'sum']}/{gender_survival.loc[0, 'count']})")
        print(f"  여성: {gender_survival.loc[1, 'mean']*100:.1f}% ({gender_survival.loc[1, 'sum']}/{gender_survival.loc[1, 'count']})")
        
        # 객실 등급에 따른 생존율
        class_survival = self.data.groupby('Pclass')['Survived'].agg(['count', 'sum', 'mean'])
        print("\\n객실 등급:")
        for pclass in [1, 2, 3]:
            rate = class_survival.loc[pclass, 'mean']*100
            count = class_survival.loc[pclass, 'sum']
            total = class_survival.loc[pclass, 'count']
            print(f"  {pclass}등석: {rate:.1f}% ({count}/{total})")
        
        # 시각화
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('타이타닉 생존 분석 - 탐색적 데이터 분석', fontsize=16)
        
        # 생존율
        survival_counts = self.data['Survived'].value_counts()
        axes[0,0].pie(survival_counts.values, labels=['사망', '생존'], autopct='%1.1f%%',
                     colors=['lightcoral', 'lightblue'])
        axes[0,0].set_title('전체 생존율')
        
        # 성별에 따른 생존율
        pd.crosstab(self.data['Sex'], self.data['Survived']).plot(kind='bar', ax=axes[0,1])
        axes[0,1].set_title('성별 생존율')
        axes[0,1].set_xlabel('성별 (0: 남성, 1: 여성)')
        axes[0,1].set_ylabel('인원 수')
        axes[0,1].legend(['사망', '생존'])
        axes[0,1].tick_params(axis='x', rotation=0)
        
        # 객실 등급에 따른 생존율
        pd.crosstab(self.data['Pclass'], self.data['Survived']).plot(kind='bar', ax=axes[0,2])
        axes[0,2].set_title('객실 등급별 생존율')
        axes[0,2].set_xlabel('객실 등급')
        axes[0,2].set_ylabel('인원 수')
        axes[0,2].legend(['사망', '생존'])
        axes[0,2].tick_params(axis='x', rotation=0)
        
        # 나이 분포
        survived_ages = self.data[self.data['Survived']==1]['Age']
        died_ages = self.data[self.data['Survived']==0]['Age']
        
        axes[1,0].hist([died_ages, survived_ages], bins=20, alpha=0.7, 
                      label=['사망', '생존'], color=['lightcoral', 'lightblue'])
        axes[1,0].set_xlabel('나이')
        axes[1,0].set_ylabel('인원 수')
        axes[1,0].set_title('나이별 생존 분포')
        axes[1,0].legend()
        
        # 요금과 생존의 관계
        axes[1,1].boxplot([died_ages, survived_ages], labels=['사망', '생존'])
        axes[1,1].set_title('생존 여부별 나이 분포')
        axes[1,1].set_ylabel('나이')
        
        # 상관관계 히트맵
        correlation = self.data[self.feature_names + ['Survived']].corr()
        sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0, ax=axes[1,2])
        axes[1,2].set_title('특성 간 상관관계')
        
        plt.tight_layout()
        plt.show()
        
        # 기술 통계
        print("\\n기술 통계:")
        print(self.data.describe())
        
        return self.data
    
    def prepare_data(self):
        """데이터 전처리"""
        print("\\n2. 데이터 전처리")
        print("-" * 30)
        
        # 특성과 타겟 분리
        X = self.data[self.feature_names].values
        y = self.data['Survived'].values
        
        # 데이터 분할
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # 특성 스케일링
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        print(f"훈련 세트: {X_train.shape}")
        print(f"테스트 세트: {X_test.shape}")
        print(f"훈련 세트 생존율: {y_train.mean()*100:.1f}%")
        print(f"테스트 세트 생존율: {y_test.mean()*100:.1f}%")
        
        return X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler
    
    def train_models(self, X_train_scaled, y_train):
        """여러 모델 훈련"""
        print("\\n3. 모델 훈련")
        print("-" * 30)
        
        models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'L1 Regularized': LogisticRegression(penalty='l1', solver='liblinear', 
                                                random_state=42, max_iter=1000),
            'L2 Regularized': LogisticRegression(penalty='l2', C=0.1, random_state=42, max_iter=1000),
            'Balanced': LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000)
        }
        
        trained_models = {}
        
        for name, model in models.items():
            print(f"{name} 훈련 중...")
            model.fit(X_train_scaled, y_train)
            trained_models[name] = model
            
            # 교차검증 점수
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy')
            print(f"  교차검증 정확도: {cv_scores.mean():.3f} (±{cv_scores.std()*2:.3f})")
        
        return trained_models
    
    def evaluate_models(self, models, X_test_scaled, y_test):
        """모델 평가"""
        print("\\n4. 모델 평가")
        print("-" * 30)
        
        results = {}
        
        for name, model in models.items():
            # 예측
            y_pred = model.predict(X_test_scaled)
            y_proba = model.predict_proba(X_test_scaled)[:, 1]
            
            # 성능 계산
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            auc_score = roc_auc_score(y_test, y_proba)
            
            results[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'auc': auc_score,
                'y_pred': y_pred,
                'y_proba': y_proba
            }
            
            print(f"\\n{name}:")
            print(f"  정확도: {accuracy:.3f}")
            print(f"  정밀도: {precision:.3f}")
            print(f"  재현율: {recall:.3f}")
            print(f"  F1-점수: {f1:.3f}")
            print(f"  AUC: {auc_score:.3f}")
        
        return results
    
    def analyze_feature_importance(self, models):
        """특성 중요도 분석"""
        print("\\n5. 특성 중요도 분석")
        print("-" * 30)
        
        base_model = models['Logistic Regression']
        
        print("특성별 회귀 계수:")
        for i, feature in enumerate(self.feature_names):
            coef = base_model.coef_[0][i]
            desc = self.feature_descriptions[feature]
            print(f"  {feature}: {coef:.3f} ({desc})")
        
        # 계수 시각화
        plt.figure(figsize=(12, 8))
        
        # 모델별 계수 비교
        model_names = list(models.keys())
        x = np.arange(len(self.feature_names))
        width = 0.2
        
        for i, (name, model) in enumerate(models.items()):
            coef = model.coef_[0]
            plt.bar(x + i*width, coef, width, label=name, alpha=0.7)
        
        plt.xlabel('특성')
        plt.ylabel('회귀 계수')
        plt.title('모델별 특성 중요도 비교')
        plt.xticks(x + width*1.5, self.feature_names, rotation=45)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def visualize_results(self, results, y_test):
        """결과 시각화"""
        print("\\n6. 결과 시각화")
        print("-" * 30)
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('타이타닉 생존 예측 모델 비교', fontsize=16)
        
        model_names = list(results.keys())
        
        # 성능 지표 비교
        metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
        metric_names = ['정확도', '정밀도', '재현율', 'F1-점수', 'AUC']
        
        for i, (metric, metric_name) in enumerate(zip(metrics, metric_names)):
            if i >= 5:  # 5개만 플롯
                break
                
            row, col = i // 3, i % 3
            ax = axes[row, col]
            
            values = [results[name][metric] for name in model_names]
            bars = ax.bar(model_names, values, alpha=0.7)
            ax.set_ylabel(metric_name)
            ax.set_title(f'{metric_name} 비교')
            ax.set_ylim(0, 1.1)
            
            # 값 표시
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                       f'{value:.3f}', ha='center', va='bottom')
            
            plt.setp(ax.get_xticklabels(), rotation=45)
            ax.grid(True, alpha=0.3)
        
        # ROC 곡선
        ax = axes[1, 2]
        for name in model_names:
            y_proba = results[name]['y_proba']
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            auc_score = results[name]['auc']
            ax.plot(fpr, tpr, linewidth=2, label=f'{name} (AUC={auc_score:.3f})')
        
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.7)
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC 곡선')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # 최고 성능 모델의 혼동행렬
        best_model = max(results.keys(), key=lambda x: results[x]['f1'])
        best_pred = results[best_model]['y_pred']
        
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(y_test, best_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['사망', '생존'], yticklabels=['사망', '생존'])
        plt.title(f'{best_model} - 혼동행렬')
        plt.xlabel('예측')
        plt.ylabel('실제')
        plt.show()
        
        print(f"최고 성능 모델: {best_model}")
        print(f"F1-점수: {results[best_model]['f1']:.3f}")
    
    def run_project(self):
        """프로젝트 실행"""
        print("타이타닉 생존 예측 프로젝트")
        print("=" * 50)
        
        # 1. 탐색적 분석
        data = self.exploratory_analysis()
        
        # 2. 데이터 전처리
        X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler = self.prepare_data()
        
        # 3. 모델 훈련
        models = self.train_models(X_train_scaled, y_train)
        
        # 4. 모델 평가
        results = self.evaluate_models(models, X_test_scaled, y_test)
        
        # 5. 특성 중요도 분석
        self.analyze_feature_importance(models)
        
        # 6. 결과 시각화
        self.visualize_results(results, y_test)
        
        return models, results

# 프로젝트 실행
titanic_project = TitanicSurvivalProject()
titanic_models, titanic_results = titanic_project.run_project()

# 9. 학습 요약 및 다음 단계
print("\n9. 학습 요약 및 다음 단계")
print("=" * 50)

summary_topics = [
    "이진 분류와 시그모이드 함수의 이해",
    "우도함수와 크로스 엔트로피 손실함수",
    "로지스틱 회귀 직접 구현 (경사하강법)",
    "ROC 곡선과 AUC를 통한 분류 성능 평가",
    "다중 클래스 분류 전략 (OvR, OvO, Multinomial)",
    "정규화를 통한 과적합 방지와 특성 선택",
    "타이타닉 생존 예측 실습 프로젝트"
]

print("3주차 학습 내용 요약:")
for i, topic in enumerate(summary_topics, 1):
    print(f"{i}. {topic}")

print("\\n핵심 수식 정리:")
equations = {
    "시그모이드 함수": "σ(z) = 1 / (1 + e^(-z))",
    "로지스틱 회귀": "P(y=1|x) = σ(w^T x + b)",
    "크로스 엔트로피": "J = -(1/m) Σ[y*log(h) + (1-y)*log(1-h)]",
    "소프트맥스": "P(y=k|x) = e^(w_k^T x) / Σe^(w_j^T x)",
    "L1 정규화": "J = Cross-Entropy + λ Σ|w_i|",
    "L2 정규화": "J = Cross-Entropy + λ Σw_i^2"
}

for name, equation in equations.items():
    print(f"  {name}: {equation}")

print("\\n분류 성능 평가 지표:")
metrics_explanation = {
    "정확도": "전체 중 맞게 예측한 비율 = (TP+TN)/(TP+TN+FP+FN)",
    "정밀도": "양성 예측 중 실제 양성 비율 = TP/(TP+FP)",
    "재현율": "실제 양성 중 맞게 예측한 비율 = TP/(TP+FN)",
    "F1-점수": "정밀도와 재현율의 조화평균 = 2×(P×R)/(P+R)",
    "AUC": "ROC 곡선 아래 면적 (0.5~1.0, 높을수록 좋음)"
}

for metric, explanation in metrics_explanation.items():
    print(f"  {metric}: {explanation}")

print("\\n다중 클래스 분류 전략:")
strategies = {
    "One-vs-Rest": "각 클래스를 나머지와 구분하는 K개의 이진 분류기",
    "One-vs-One": "모든 클래스 쌍을 구분하는 K(K-1)/2개의 이진 분류기",
    "Multinomial": "소프트맥스 함수를 사용한 직접적인 다중 클래스 분류"
}

for strategy, description in strategies.items():
    print(f"  {strategy}: {description}")

print("\\n정규화의 효과:")
regularization_effects = {
    "L1 (Lasso)": "희소성 유도, 자동 특성 선택, 해석력 향상",
    "L2 (Ridge)": "가중치 축소, 수치적 안정성, 과적합 방지",
    "Elastic Net": "L1과 L2의 장점 결합, 균형잡힌 정규화"
}

for reg_type, effect in regularization_effects.items():
    print(f"  {reg_type}: {effect}")

print("\\n다음 주차 준비사항:")
next_week_prep = [
    "정보 이론 기초 (엔트로피, 정보 획득)",
    "트리 구조와 재귀적 사고",
    "그래프 이론 기초",
    "탐욕 알고리즘의 개념"
]

for i, prep in enumerate(next_week_prep, 1):
    print(f"{i}. {prep}")

print("\\n추천 실습 과제:")
homework = [
    "다른 분류 데이터셋으로 로지스틱 회귀 실습",
    "임계값 조정을 통한 정밀도-재현율 트레이드오프 분석",
    "다항식 특성을 추가한 로지스틱 회귀 실험",
    "불균형 데이터셋에서의 클래스 가중치 효과 분석"
]

for i, task in enumerate(homework, 1):
    print(f"{i}. {task}")

print("\\n4주차 예고: 의사결정트리")
print("  - 정보 획득과 지니 불순도")
print("  - 트리 구축 알고리즘 (ID3, C4.5, CART)")
print("  - 가지치기와 과적합 방지")
print("  - 범주형/연속형 변수 처리 방법")

<function_calls>
<invoke name="TodoWrite">
<parameter name="todos">[{"content": "3\uc8fc\ucc28: \ub85c\uc9c0\uc2a4\ud2f1 \ud68c\uadc0 \ud559\uc2b5", "status": "completed"}, {"content": "4\uc8fc\ucc28: \uc758\uc0ac\uacb0\uc815\ud2b8\ub9ac \ud559\uc2b5", "status": "pending"}, {"content": "5\uc8fc\ucc28: \uc131\ub2a5 \ud3c9\uac00 \uc9c0\ud45c \ud559\uc2b5", "status": "pending"}, {"content": "6\uc8fc\ucc28: k-\ucd5c\uadfc\uc811 \uc774\uc6c3 \ud559\uc2b5", "status": "pending"}]