"""
머신러닝 기초 - 2주차: 선형 회귀 (Linear Regression)
=====================================================

선형 회귀는 연속적인 값을 예측하는 가장 기본적이고 중요한 머신러닝 알고리즘입니다.
입력 변수와 출력 변수 간의 선형 관계를 모델링합니다.

주요 학습 내용:
1. 단순 선형 회귀와 다중 선형 회귀
2. 최소제곱법과 정규방정식
3. 경사하강법 구현과 시각화
4. 잔차 분석과 모델 가정 검증
5. 정규화 기법 (Ridge, Lasso)

필요한 라이브러리:
pip install scikit-learn pandas numpy matplotlib seaborn
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_diabetes, make_regression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("머신러닝 기초 - 2주차: 선형 회귀")
print("=" * 60)

# 1. 단순 선형 회귀 (Simple Linear Regression)
print("\n1. 단순 선형 회귀 (Simple Linear Regression)")
print("=" * 50)

def demonstrate_simple_linear_regression():
    """단순 선형 회귀 시연"""
    
    print("단순 선형 회귀 개념:")
    print("  y = wx + b")
    print("  여기서 w는 기울기(가중치), b는 절편(편향)")
    print("  목표: 실제값과 예측값의 차이(오차)를 최소화")
    print()
    
    # 인공 데이터 생성
    np.random.seed(42)
    n_samples = 100
    X = np.random.uniform(-3, 3, n_samples).reshape(-1, 1)
    true_w, true_b = 2.5, 1.3
    noise = np.random.normal(0, 0.5, n_samples)
    y = true_w * X.ravel() + true_b + noise
    
    print(f"인공 데이터 생성:")
    print(f"  실제 가중치: {true_w}")
    print(f"  실제 절편: {true_b}")
    print(f"  샘플 수: {n_samples}")
    print(f"  노이즈 표준편차: 0.5")
    print()
    
    # 선형 회귀 모델 훈련
    model = LinearRegression()
    model.fit(X, y)
    
    # 예측
    y_pred = model.predict(X)
    
    # 성능 계산
    mse = mean_squared_error(y, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y, y_pred)
    r2 = r2_score(y, y_pred)
    
    print("모델 학습 결과:")
    print(f"  학습된 가중치: {model.coef_[0]:.3f}")
    print(f"  학습된 절편: {model.intercept_:.3f}")
    print(f"  MSE: {mse:.3f}")
    print(f"  RMSE: {rmse:.3f}")
    print(f"  MAE: {mae:.3f}")
    print(f"  R² Score: {r2:.3f}")
    print()
    
    # 시각화
    plt.figure(figsize=(12, 8))
    
    # 첫 번째 서브플롯: 회귀선과 데이터
    plt.subplot(2, 2, 1)
    plt.scatter(X, y, alpha=0.6, label='실제 데이터')
    plt.plot(X, y_pred, 'r-', linewidth=2, label=f'예측선 (y = {model.coef_[0]:.2f}x + {model.intercept_:.2f})')
    plt.plot(X, true_w * X.ravel() + true_b, 'g--', linewidth=2, alpha=0.7, label=f'실제 관계 (y = {true_w}x + {true_b})')
    plt.xlabel('X')
    plt.ylabel('y')
    plt.title('단순 선형 회귀')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 두 번째 서브플롯: 잔차 플롯
    plt.subplot(2, 2, 2)
    residuals = y - y_pred
    plt.scatter(y_pred, residuals, alpha=0.6)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('예측값')
    plt.ylabel('잔차')
    plt.title('잔차 플롯')
    plt.grid(True, alpha=0.3)
    
    # 세 번째 서브플롯: 잔차 히스토그램
    plt.subplot(2, 2, 3)
    plt.hist(residuals, bins=20, alpha=0.7, edgecolor='black')
    plt.xlabel('잔차')
    plt.ylabel('빈도')
    plt.title('잔차 분포')
    plt.grid(True, alpha=0.3)
    
    # 네 번째 서브플롯: 실제 vs 예측값
    plt.subplot(2, 2, 4)
    plt.scatter(y, y_pred, alpha=0.6)
    min_val, max_val = min(y.min(), y_pred.min()), max(y.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
    plt.xlabel('실제값')
    plt.ylabel('예측값')
    plt.title('실제값 vs 예측값')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return X, y, model

X_simple, y_simple, simple_model = demonstrate_simple_linear_regression()

# 2. 다중 선형 회귀 (Multiple Linear Regression)
print("\n2. 다중 선형 회귀 (Multiple Linear Regression)")
print("=" * 50)

def demonstrate_multiple_linear_regression():
    """다중 선형 회귀 시연"""
    
    print("다중 선형 회귀 개념:")
    print("  y = w₁x₁ + w₂x₂ + ... + wₙxₙ + b")
    print("  여러 개의 입력 변수를 사용하여 출력을 예측")
    print("  각 변수의 영향력을 가중치로 표현")
    print()
    
    # 실제 데이터 사용: Boston Housing (deprecated이므로 California Housing 사용)
    # 인공 데이터 생성으로 대체
    np.random.seed(42)
    X, y = make_regression(n_samples=200, n_features=5, n_informative=3, 
                          noise=10, random_state=42)
    
    feature_names = ['크기', '방개수', '욕실개수', '층수', '연식']
    
    # 데이터프레임 생성
    df = pd.DataFrame(X, columns=feature_names)
    df['가격'] = y
    
    print("다중 선형 회귀 데이터:")
    print(f"  샘플 수: {len(df)}")
    print(f"  특성 수: {len(feature_names)}")
    print("  특성 설명:")
    for i, name in enumerate(feature_names):
        print(f"    {name}: 표준화된 값")
    print()
    
    # 기술 통계
    print("기술 통계:")
    print(df.describe())
    print()
    
    # 상관관계 분석
    correlation = df.corr()
    print("특성 간 상관관계:")
    print(correlation['가격'].sort_values(ascending=False))
    print()
    
    # 상관관계 히트맵
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0, 
                square=True, linewidths=0.1)
    plt.title('특성 간 상관관계 히트맵')
    plt.tight_layout()
    plt.show()
    
    # 데이터 분할
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # 다중 선형 회귀 모델 훈련
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # 예측
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # 성능 평가
    train_mse = mean_squared_error(y_train, y_train_pred)
    test_mse = mean_squared_error(y_test, y_test_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    print("다중 선형 회귀 성능:")
    print(f"  훈련 MSE: {train_mse:.2f}")
    print(f"  테스트 MSE: {test_mse:.2f}")
    print(f"  훈련 R²: {train_r2:.3f}")
    print(f"  테스트 R²: {test_r2:.3f}")
    print()
    
    # 특성 중요도 (회귀 계수)
    print("특성 중요도 (회귀 계수):")
    coefficients = pd.DataFrame({
        '특성': feature_names,
        '계수': model.coef_,
        '절댓값': np.abs(model.coef_)
    }).sort_values('절댓값', ascending=False)
    
    for _, row in coefficients.iterrows():
        print(f"  {row['특성']}: {row['계수']:.3f}")
    print(f"  절편: {model.intercept_:.3f}")
    print()
    
    # 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('다중 선형 회귀 분석', fontsize=16)
    
    # 특성 중요도
    axes[0,0].barh(coefficients['특성'], coefficients['계수'])
    axes[0,0].set_title('특성별 회귀 계수')
    axes[0,0].set_xlabel('회귀 계수')
    axes[0,0].axvline(x=0, color='r', linestyle='--', alpha=0.5)
    
    # 실제 vs 예측 (훈련 세트)
    axes[0,1].scatter(y_train, y_train_pred, alpha=0.6)
    min_val = min(y_train.min(), y_train_pred.min())
    max_val = max(y_train.max(), y_train_pred.max())
    axes[0,1].plot([min_val, max_val], [min_val, max_val], 'r--')
    axes[0,1].set_xlabel('실제값')
    axes[0,1].set_ylabel('예측값')
    axes[0,1].set_title(f'훈련 세트 (R² = {train_r2:.3f})')
    axes[0,1].grid(True, alpha=0.3)
    
    # 실제 vs 예측 (테스트 세트)
    axes[0,2].scatter(y_test, y_test_pred, alpha=0.6)
    min_val = min(y_test.min(), y_test_pred.min())
    max_val = max(y_test.max(), y_test_pred.max())
    axes[0,2].plot([min_val, max_val], [min_val, max_val], 'r--')
    axes[0,2].set_xlabel('실제값')
    axes[0,2].set_ylabel('예측값')
    axes[0,2].set_title(f'테스트 세트 (R² = {test_r2:.3f})')
    axes[0,2].grid(True, alpha=0.3)
    
    # 잔차 플롯 (훈련 세트)
    train_residuals = y_train - y_train_pred
    axes[1,0].scatter(y_train_pred, train_residuals, alpha=0.6)
    axes[1,0].axhline(y=0, color='r', linestyle='--')
    axes[1,0].set_xlabel('예측값')
    axes[1,0].set_ylabel('잔차')
    axes[1,0].set_title('훈련 세트 잔차')
    axes[1,0].grid(True, alpha=0.3)
    
    # 잔차 플롯 (테스트 세트)
    test_residuals = y_test - y_test_pred
    axes[1,1].scatter(y_test_pred, test_residuals, alpha=0.6)
    axes[1,1].axhline(y=0, color='r', linestyle='--')
    axes[1,1].set_xlabel('예측값')
    axes[1,1].set_ylabel('잔차')
    axes[1,1].set_title('테스트 세트 잔차')
    axes[1,1].grid(True, alpha=0.3)
    
    # 잔차 히스토그램
    axes[1,2].hist(test_residuals, bins=20, alpha=0.7, edgecolor='black')
    axes[1,2].set_xlabel('잔차')
    axes[1,2].set_ylabel('빈도')
    axes[1,2].set_title('잔차 분포 (테스트)')
    axes[1,2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return X_train, X_test, y_train, y_test, model, feature_names

X_train_multi, X_test_multi, y_train_multi, y_test_multi, multi_model, feature_names = demonstrate_multiple_linear_regression()

# 3. 최소제곱법과 정규방정식
print("\n3. 최소제곱법과 정규방정식")
print("=" * 50)

def demonstrate_normal_equation():
    """정규방정식을 통한 선형회귀 해법 시연"""
    
    print("최소제곱법 (Least Squares Method):")
    print("  목표: Σ(yᵢ - ŷᵢ)² 최소화")
    print("  여기서 ŷᵢ = w₀ + w₁x₁ᵢ + ... + wₙxₙᵢ")
    print()
    print("정규방정식 (Normal Equation):")
    print("  w = (XᵀX)⁻¹Xᵀy")
    print("  여기서 X는 설계 행렬, y는 타겟 벡터")
    print("  해석적 해법으로 한 번에 최적 가중치를 구함")
    print()
    
    # 간단한 예제 데이터
    np.random.seed(42)
    X_raw = np.random.uniform(0, 10, 20).reshape(-1, 1)
    y_raw = 3 * X_raw.ravel() + 2 + np.random.normal(0, 1, 20)
    
    # 절편을 위한 1의 열 추가
    X_with_intercept = np.c_[np.ones(X_raw.shape[0]), X_raw]
    
    print("정규방정식 직접 구현:")
    
    # 정규방정식으로 가중치 계산
    XtX = X_with_intercept.T @ X_with_intercept
    XtX_inv = np.linalg.inv(XtX)
    Xty = X_with_intercept.T @ y_raw
    
    weights_normal = XtX_inv @ Xty
    
    print(f"  정규방정식 결과:")
    print(f"    절편: {weights_normal[0]:.3f}")
    print(f"    기울기: {weights_normal[1]:.3f}")
    
    # Scikit-learn 결과와 비교
    model_sklearn = LinearRegression().fit(X_raw, y_raw)
    
    print(f"  Scikit-learn 결과:")
    print(f"    절편: {model_sklearn.intercept_:.3f}")
    print(f"    기울기: {model_sklearn.coef_[0]:.3f}")
    
    print(f"  차이:")
    print(f"    절편 차이: {abs(weights_normal[0] - model_sklearn.intercept_):.6f}")
    print(f"    기울기 차이: {abs(weights_normal[1] - model_sklearn.coef_[0]):.6f}")
    print()
    
    # 예측 비교
    y_pred_normal = X_with_intercept @ weights_normal
    y_pred_sklearn = model_sklearn.predict(X_raw)
    
    # 시각화
    plt.figure(figsize=(12, 5))
    
    # 첫 번째 서브플롯: 회귀선 비교
    plt.subplot(1, 2, 1)
    X_sorted_idx = np.argsort(X_raw.ravel())
    X_sorted = X_raw[X_sorted_idx]
    
    plt.scatter(X_raw, y_raw, alpha=0.7, label='데이터')
    plt.plot(X_sorted, y_pred_normal[X_sorted_idx], 'r-', 
             label=f'정규방정식 (y = {weights_normal[1]:.2f}x + {weights_normal[0]:.2f})')
    plt.plot(X_sorted, y_pred_sklearn[X_sorted_idx], 'g--', 
             label=f'Scikit-learn (y = {model_sklearn.coef_[0]:.2f}x + {model_sklearn.intercept_:.2f})')
    plt.xlabel('X')
    plt.ylabel('y')
    plt.title('정규방정식 vs Scikit-learn')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 두 번째 서브플롯: 예측값 차이
    plt.subplot(1, 2, 2)
    diff = y_pred_normal - y_pred_sklearn
    plt.scatter(range(len(diff)), diff, alpha=0.7)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('샘플 인덱스')
    plt.ylabel('예측값 차이')
    plt.title(f'예측값 차이 (평균: {np.mean(np.abs(diff)):.2e})')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 행렬 조건수 확인
    condition_number = np.linalg.cond(XtX)
    print(f"설계 행렬의 조건수: {condition_number:.2f}")
    if condition_number > 100:
        print("  경고: 조건수가 큰 편입니다. 다중공선성 문제가 있을 수 있습니다.")
    else:
        print("  조건수가 양호합니다.")
    
    return weights_normal, model_sklearn

weights_normal, sklearn_model = demonstrate_normal_equation()

# 4. 경사하강법 (Gradient Descent)
print("\n4. 경사하강법 (Gradient Descent)")
print("=" * 50)

def implement_gradient_descent():
    """경사하강법 직접 구현"""
    
    print("경사하강법 개념:")
    print("  반복적으로 가중치를 업데이트하여 비용함수를 최소화")
    print("  w := w - α × ∇J(w)")
    print("  여기서 α는 학습률, ∇J(w)는 비용함수의 기울기")
    print()
    
    # 간단한 데이터 생성
    np.random.seed(42)
    X = np.random.uniform(-2, 2, 50).reshape(-1, 1)
    true_w, true_b = 1.5, 0.8
    y = true_w * X.ravel() + true_b + np.random.normal(0, 0.3, 50)
    
    # 데이터 표준화
    X_normalized = (X - X.mean()) / X.std()
    y_normalized = (y - y.mean()) / y.std()
    
    class GradientDescentRegressor:
        def __init__(self, learning_rate=0.01, max_iterations=1000, tolerance=1e-6):
            self.learning_rate = learning_rate
            self.max_iterations = max_iterations
            self.tolerance = tolerance
            self.costs = []
            self.weights_history = []
        
        def cost_function(self, X, y, w, b):
            """비용함수 (MSE) 계산"""
            m = len(y)
            y_pred = X @ w + b
            cost = (1/(2*m)) * np.sum((y_pred - y)**2)
            return cost
        
        def compute_gradients(self, X, y, w, b):
            """기울기 계산"""
            m = len(y)
            y_pred = X @ w + b
            
            dw = (1/m) * X.T @ (y_pred - y)
            db = (1/m) * np.sum(y_pred - y)
            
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
        
        def predict(self, X):
            return X @ self.w + self.b
    
    # 다양한 학습률로 실험
    learning_rates = [0.001, 0.01, 0.1, 1.0]
    
    plt.figure(figsize=(16, 12))
    
    for i, lr in enumerate(learning_rates):
        print(f"\\n학습률 = {lr}:")
        
        model = GradientDescentRegressor(learning_rate=lr, max_iterations=500)
        model.fit(X_normalized, y_normalized)
        
        # 첫 번째 행: 비용함수 변화
        plt.subplot(3, 4, i+1)
        plt.plot(model.costs)
        plt.xlabel('반복 횟수')
        plt.ylabel('비용')
        plt.title(f'학습률 = {lr}\\n최종 비용: {model.costs[-1]:.4f}')
        plt.grid(True, alpha=0.3)
        
        # 두 번째 행: 회귀선
        plt.subplot(3, 4, i+5)
        plt.scatter(X_normalized, y_normalized, alpha=0.6)
        X_plot = np.linspace(X_normalized.min(), X_normalized.max(), 100).reshape(-1, 1)
        y_plot_pred = model.predict(X_plot)
        plt.plot(X_plot, y_plot_pred, 'r-', linewidth=2)
        plt.xlabel('X (표준화)')
        plt.ylabel('y (표준화)')
        plt.title(f'최종 모델\\nw = {model.w[0]:.3f}, b = {model.b:.3f}')
        plt.grid(True, alpha=0.3)
        
        print(f"  최종 가중치: w = {model.w[0]:.3f}, b = {model.b:.3f}")
        print(f"  최종 비용: {model.costs[-1]:.6f}")
    
    # 세 번째 행: 가중치 변화 궤적 (처음 두 학습률만)
    for i, lr in enumerate(learning_rates[:2]):
        model = GradientDescentRegressor(learning_rate=lr, max_iterations=200)
        model.fit(X_normalized, y_normalized)
        
        plt.subplot(3, 4, i+9)
        weights = np.array([w[0] for w, b in model.weights_history])
        biases = np.array([b for w, b in model.weights_history])
        
        plt.plot(weights, biases, 'o-', markersize=2)
        plt.scatter(weights[0], biases[0], color='green', s=100, marker='s', label='시작')
        plt.scatter(weights[-1], biases[-1], color='red', s=100, marker='*', label='끝')
        plt.xlabel('가중치 (w)')
        plt.ylabel('절편 (b)')
        plt.title(f'가중치 변화 궤적 (lr={lr})')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    # Scikit-learn과 비교
    sklearn_model = LinearRegression().fit(X_normalized, y_normalized)
    plt.subplot(3, 4, 11)
    
    # 최적 학습률 모델
    best_model = GradientDescentRegressor(learning_rate=0.01, max_iterations=1000)
    best_model.fit(X_normalized, y_normalized)
    
    comparison_data = {
        '경사하강법': [best_model.w[0], best_model.b],
        'Scikit-learn': [sklearn_model.coef_[0], sklearn_model.intercept_]
    }
    
    methods = list(comparison_data.keys())
    weights = [comparison_data[method][0] for method in methods]
    biases = [comparison_data[method][1] for method in methods]
    
    x_pos = np.arange(len(methods))
    width = 0.35
    
    plt.bar(x_pos - width/2, weights, width, label='가중치', alpha=0.7)
    plt.bar(x_pos + width/2, biases, width, label='절편', alpha=0.7)
    plt.xlabel('방법')
    plt.ylabel('값')
    plt.title('경사하강법 vs Scikit-learn')
    plt.xticks(x_pos, methods)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print(f"\\n최종 비교:")
    for method in methods:
        print(f"  {method}: w = {comparison_data[method][0]:.3f}, b = {comparison_data[method][1]:.3f}")

implement_gradient_descent()

# 5. 잔차 분석과 모델 가정 검증
print("\n5. 잔차 분석과 모델 가정 검증")
print("=" * 50)

def analyze_residuals():
    """잔차 분석을 통한 모델 가정 검증"""
    
    print("선형 회귀의 기본 가정:")
    print("  1. 선형성: 독립변수와 종속변수 간의 선형 관계")
    print("  2. 독립성: 잔차들이 서로 독립")
    print("  3. 등분산성: 잔차의 분산이 일정")
    print("  4. 정규성: 잔차가 정규분포를 따름")
    print("  5. 다중공선성 없음: 독립변수들이 서로 독립")
    print()
    
    # 실제 데이터로 분석 (이전에 생성한 다중회귀 데이터 사용)
    model = LinearRegression().fit(X_train_multi, y_train_multi)
    y_pred = model.predict(X_test_multi)
    residuals = y_test_multi - y_pred
    
    # 잔차 분석을 위한 다양한 플롯
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('잔차 분석 및 모델 가정 검증', fontsize=16)
    
    # 1. 잔차 vs 예측값 (등분산성 검증)
    axes[0,0].scatter(y_pred, residuals, alpha=0.6)
    axes[0,0].axhline(y=0, color='r', linestyle='--')
    axes[0,0].set_xlabel('예측값')
    axes[0,0].set_ylabel('잔차')
    axes[0,0].set_title('잔차 vs 예측값\\n(등분산성 검증)')
    axes[0,0].grid(True, alpha=0.3)
    
    # Lowess 곡선 추가 (트렌드 확인)
    try:
        from scipy import stats
        from sklearn.preprocessing import PolynomialFeatures
        from sklearn.pipeline import make_pipeline
        
        # 2차 다항식으로 트렌드 확인
        poly_model = make_pipeline(PolynomialFeatures(2), LinearRegression())
        sorted_idx = np.argsort(y_pred)
        y_pred_sorted = y_pred[sorted_idx].reshape(-1, 1)
        residuals_sorted = residuals[sorted_idx]
        
        poly_model.fit(y_pred_sorted, residuals_sorted)
        trend_pred = poly_model.predict(y_pred_sorted)
        axes[0,0].plot(y_pred_sorted, trend_pred, 'g-', linewidth=2, alpha=0.7)
    except:
        pass
    
    # 2. 잔차 히스토그램 (정규성 검증)
    axes[0,1].hist(residuals, bins=20, alpha=0.7, edgecolor='black', density=True)
    
    # 정규분포 곡선 오버레이
    mu, sigma = residuals.mean(), residuals.std()
    x_normal = np.linspace(residuals.min(), residuals.max(), 100)
    y_normal = stats.norm.pdf(x_normal, mu, sigma)
    axes[0,1].plot(x_normal, y_normal, 'r-', linewidth=2, label=f'정규분포\\n(μ={mu:.2f}, σ={sigma:.2f})')
    axes[0,1].set_xlabel('잔차')
    axes[0,1].set_ylabel('밀도')
    axes[0,1].set_title('잔차 분포\\n(정규성 검증)')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)
    
    # 3. Q-Q 플롯 (정규성 검증)
    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=axes[0,2])
    axes[0,2].set_title('Q-Q 플롯\\n(정규성 검증)')
    axes[0,2].grid(True, alpha=0.3)
    
    # 4. 잔차의 시계열 플롯 (독립성 검증)
    axes[1,0].plot(residuals, 'o-', alpha=0.7, markersize=3)
    axes[1,0].axhline(y=0, color='r', linestyle='--')
    axes[1,0].set_xlabel('관측 순서')
    axes[1,0].set_ylabel('잔차')
    axes[1,0].set_title('잔차 시계열\\n(독립성 검증)')
    axes[1,0].grid(True, alpha=0.3)
    
    # 5. 표준화된 잔차 vs 예측값
    standardized_residuals = residuals / np.std(residuals)
    axes[1,1].scatter(y_pred, standardized_residuals, alpha=0.6)
    axes[1,1].axhline(y=0, color='r', linestyle='--')
    axes[1,1].axhline(y=2, color='orange', linestyle='--', alpha=0.7, label='±2σ')
    axes[1,1].axhline(y=-2, color='orange', linestyle='--', alpha=0.7)
    axes[1,1].axhline(y=3, color='red', linestyle='--', alpha=0.7, label='±3σ')
    axes[1,1].axhline(y=-3, color='red', linestyle='--', alpha=0.7)
    axes[1,1].set_xlabel('예측값')
    axes[1,1].set_ylabel('표준화된 잔차')
    axes[1,1].set_title('표준화된 잔차\\n(이상값 탐지)')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    
    # 6. 특성별 잔차 플롯 (첫 번째 특성에 대해)
    axes[1,2].scatter(X_test_multi[:, 0], residuals, alpha=0.6)
    axes[1,2].axhline(y=0, color='r', linestyle='--')
    axes[1,2].set_xlabel('첫 번째 특성값')
    axes[1,2].set_ylabel('잔차')
    axes[1,2].set_title('특성 vs 잔차\\n(선형성 검증)')
    axes[1,2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 통계적 검정
    print("잔차 분석 결과:")
    
    # 1. 정규성 검정 (Shapiro-Wilk)
    shapiro_stat, shapiro_p = stats.shapiro(residuals)
    print(f"\\n1. 정규성 검정 (Shapiro-Wilk):")
    print(f"   통계량: {shapiro_stat:.4f}")
    print(f"   p-값: {shapiro_p:.4f}")
    print(f"   결론: {'정규분포를 따름' if shapiro_p > 0.05 else '정규분포를 따르지 않음'} (α=0.05)")
    
    # 2. 이상값 탐지
    outliers_2sigma = np.sum(np.abs(standardized_residuals) > 2)
    outliers_3sigma = np.sum(np.abs(standardized_residuals) > 3)
    total_samples = len(standardized_residuals)
    
    print(f"\\n2. 이상값 분석:")
    print(f"   2σ를 벗어나는 점: {outliers_2sigma}개 ({outliers_2sigma/total_samples*100:.1f}%)")
    print(f"   3σ를 벗어나는 점: {outliers_3sigma}개 ({outliers_3sigma/total_samples*100:.1f}%)")
    print(f"   기댓값: 2σ 밖 ~5%, 3σ 밖 ~0.3%")
    
    # 3. 잔차의 기본 통계
    print(f"\\n3. 잔차 기본 통계:")
    print(f"   평균: {residuals.mean():.4f} (0에 가까워야 함)")
    print(f"   표준편차: {residuals.std():.4f}")
    print(f"   최솟값: {residuals.min():.4f}")
    print(f"   최댓값: {residuals.max():.4f}")
    
    # 4. 다중공선성 검사 (VIF)
    from sklearn.linear_model import LinearRegression as LR
    
    def calculate_vif(X, feature_names):
        """VIF(Variance Inflation Factor) 계산"""
        vif_scores = []
        
        for i in range(X.shape[1]):
            # i번째 특성을 종속변수로, 나머지를 독립변수로
            X_i = np.delete(X, i, axis=1)
            y_i = X[:, i]
            
            model_i = LR().fit(X_i, y_i)
            r2_i = model_i.score(X_i, y_i)
            
            vif = 1 / (1 - r2_i) if r2_i < 0.999 else float('inf')
            vif_scores.append(vif)
        
        return vif_scores
    
    vif_scores = calculate_vif(X_train_multi, feature_names)
    print(f"\\n4. 다중공선성 검사 (VIF):")
    for name, vif in zip(feature_names, vif_scores):
        status = "낮음" if vif < 5 else "보통" if vif < 10 else "높음"
        print(f"   {name}: {vif:.2f} ({status})")
    print("   해석: VIF < 5 (낮음), 5-10 (보통), >10 (높음 - 다중공선성 의심)")
    
    return residuals, standardized_residuals

residuals, std_residuals = analyze_residuals()

# 6. 정규화 기법 (Ridge, Lasso, Elastic Net)
print("\n6. 정규화 기법 (Regularization)")
print("=" * 50)

def demonstrate_regularization():
    """정규화 기법 비교"""
    
    print("정규화의 목적:")
    print("  - 과적합 방지")
    print("  - 모델의 일반화 성능 향상")
    print("  - 특성 선택 효과")
    print()
    
    print("정규화 기법 종류:")
    print("  1. Ridge 회귀 (L2 정규화): ||w||₂²")
    print("     - 가중치를 0에 가깝게 만들지만 완전히 0으로 만들지는 않음")
    print("     - 모든 특성을 유지하면서 영향력을 줄임")
    print()
    print("  2. Lasso 회귀 (L1 정규화): ||w||₁")
    print("     - 가중치를 정확히 0으로 만들 수 있음")
    print("     - 자동 특성 선택 효과")
    print()
    print("  3. Elastic Net: α₁||w||₁ + α₂||w||₂²")
    print("     - Ridge와 Lasso의 조합")
    print("     - 두 방법의 장점을 결합")
    print()
    
    # 고차원 데이터 생성 (특성 수 > 샘플 수)
    np.random.seed(42)
    n_samples = 100
    n_features = 20
    n_informative = 5
    
    X, y = make_regression(
        n_samples=n_samples, 
        n_features=n_features,
        n_informative=n_informative,
        noise=0.1,
        random_state=42
    )
    
    # 데이터 분할
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    # 정규화를 위한 스케일링
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"데이터 정보:")
    print(f"  훈련 샘플: {X_train.shape[0]}, 테스트 샘플: {X_test.shape[0]}")
    print(f"  특성 수: {n_features}")
    print(f"  정보가 있는 특성: {n_informative}")
    print()
    
    # 여러 알파 값으로 실험
    alphas = np.logspace(-4, 2, 50)  # 0.0001 ~ 100
    
    models = {
        'Ridge': Ridge(),
        'Lasso': Lasso(max_iter=2000),
        'Elastic Net': ElasticNet(max_iter=2000)
    }
    
    results = {}
    
    # 각 모델별로 알파에 따른 성능 측정
    for model_name, model in models.items():
        train_scores = []
        test_scores = []
        coef_paths = []
        
        for alpha in alphas:
            if model_name == 'Elastic Net':
                model.set_params(alpha=alpha, l1_ratio=0.5)  # L1과 L2를 동일하게
            else:
                model.set_params(alpha=alpha)
            
            model.fit(X_train_scaled, y_train)
            
            train_score = model.score(X_train_scaled, y_train)
            test_score = model.score(X_test_scaled, y_test)
            
            train_scores.append(train_score)
            test_scores.append(test_score)
            coef_paths.append(model.coef_.copy())
        
        results[model_name] = {
            'train_scores': train_scores,
            'test_scores': test_scores,
            'coef_paths': np.array(coef_paths)
        }
    
    # 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('정규화 기법 비교', fontsize=16)
    
    colors = ['red', 'blue', 'green']
    
    # 첫 번째 행: 성능 곡선
    for i, (model_name, color) in enumerate(zip(models.keys(), colors)):
        ax = axes[0, i]
        result = results[model_name]
        
        ax.semilogx(alphas, result['train_scores'], 'o-', color=color, 
                   alpha=0.7, label='훈련 점수')
        ax.semilogx(alphas, result['test_scores'], 's-', color=color, 
                   alpha=0.7, label='테스트 점수')
        
        # 최적 알파 찾기
        best_alpha_idx = np.argmax(result['test_scores'])
        best_alpha = alphas[best_alpha_idx]
        best_score = result['test_scores'][best_alpha_idx]
        
        ax.axvline(x=best_alpha, color='black', linestyle='--', alpha=0.5)
        ax.scatter([best_alpha], [best_score], color='red', s=100, marker='*', zorder=5)
        
        ax.set_xlabel('알파 (정규화 강도)')
        ax.set_ylabel('R² 점수')
        ax.set_title(f'{model_name}\\n최적 α = {best_alpha:.4f}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # 두 번째 행: 계수 경로 (Regularization Path)
    for i, (model_name, color) in enumerate(zip(models.keys(), colors)):
        ax = axes[1, i]
        result = results[model_name]
        
        # 각 특성별 계수 변화 플롯
        for j in range(min(10, n_features)):  # 처음 10개 특성만
            ax.semilogx(alphas, result['coef_paths'][:, j], alpha=0.7, linewidth=1)
        
        ax.set_xlabel('알파 (정규화 강도)')
        ax.set_ylabel('회귀 계수')
        ax.set_title(f'{model_name} 계수 경로')
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 최적 모델로 상세 비교
    print("최적 하이퍼파라미터 모델 비교:")
    
    final_models = {}
    for model_name in models.keys():
        result = results[model_name]
        best_alpha_idx = np.argmax(result['test_scores'])
        best_alpha = alphas[best_alpha_idx]
        
        # 최적 알파로 모델 재훈련
        if model_name == 'Ridge':
            model = Ridge(alpha=best_alpha)
        elif model_name == 'Lasso':
            model = Lasso(alpha=best_alpha, max_iter=2000)
        else:  # Elastic Net
            model = ElasticNet(alpha=best_alpha, l1_ratio=0.5, max_iter=2000)
        
        model.fit(X_train_scaled, y_train)
        final_models[model_name] = model
        
        # 성능 평가
        train_pred = model.predict(X_train_scaled)
        test_pred = model.predict(X_test_scaled)
        
        train_r2 = r2_score(y_train, train_pred)
        test_r2 = r2_score(y_test, test_pred)
        train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
        test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
        
        # 0이 아닌 계수의 개수
        non_zero_coef = np.sum(np.abs(model.coef_) > 1e-5)
        
        print(f"\\n{model_name} (α = {best_alpha:.4f}):")
        print(f"  훈련 R²: {train_r2:.3f}")
        print(f"  테스트 R²: {test_r2:.3f}")
        print(f"  훈련 RMSE: {train_rmse:.3f}")
        print(f"  테스트 RMSE: {test_rmse:.3f}")
        print(f"  선택된 특성 수: {non_zero_coef}/{n_features}")
    
    # 일반 선형회귀와 비교
    linear_model = LinearRegression()
    linear_model.fit(X_train_scaled, y_train)
    
    linear_train_pred = linear_model.predict(X_train_scaled)
    linear_test_pred = linear_model.predict(X_test_scaled)
    linear_train_r2 = r2_score(y_train, linear_train_pred)
    linear_test_r2 = r2_score(y_test, linear_test_pred)
    
    print(f"\\n일반 선형회귀 (정규화 없음):")
    print(f"  훈련 R²: {linear_train_r2:.3f}")
    print(f"  테스트 R²: {linear_test_r2:.3f}")
    
    # 특성 중요도 비교
    plt.figure(figsize=(15, 8))
    
    feature_names = [f'특성_{i+1}' for i in range(n_features)]
    model_names = list(final_models.keys()) + ['Linear']
    all_coefs = [final_models[name].coef_ for name in final_models.keys()]
    all_coefs.append(linear_model.coef_)
    
    x = np.arange(n_features)
    width = 0.2
    
    for i, (name, coef) in enumerate(zip(model_names, all_coefs)):
        plt.bar(x + i*width, coef, width, label=name, alpha=0.7)
    
    plt.xlabel('특성')
    plt.ylabel('회귀 계수')
    plt.title('정규화 방법별 특성 중요도 비교')
    plt.xticks(x + width*1.5, [f'F{i+1}' for i in range(n_features)], rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    return final_models

regularized_models = demonstrate_regularization()

# 7. 실습 프로젝트: Boston 주택 가격 예측
print("\n7. 실습 프로젝트: 회귀 분석")
print("=" * 50)

class HousePricePredictionProject:
    """주택 가격 예측 프로젝트"""
    
    def __init__(self):
        # 인공 주택 데이터 생성 (Boston Housing 데이터 대신)
        np.random.seed(42)
        
        n_samples = 506
        # 실제 보스턴 주택 데이터와 비슷한 특성들
        
        # 범죄율 (낮을수록 좋음)
        crime = np.random.exponential(2, n_samples)
        
        # 상업지역 비율
        commercial = np.random.uniform(0, 25, n_samples)
        
        # 방 개수
        rooms = np.random.normal(6.3, 0.7, n_samples)
        rooms = np.clip(rooms, 3, 9)
        
        # 오래된 주택 비율
        age = np.random.uniform(10, 100, n_samples)
        
        # 고용중심지까지 거리
        distance = np.random.exponential(3, n_samples) + 1
        
        # 세금
        tax = np.random.uniform(200, 700, n_samples)
        
        # 학생-교사 비율
        pupil_teacher = np.random.uniform(12, 22, n_samples)
        
        # 흑인 비율 (1000(Bk - 0.63)^2 where Bk is proportion)
        black_prop = np.random.beta(8, 2, n_samples) 
        black = 1000 * (black_prop - 0.63) ** 2
        
        # 저소득층 비율
        low_status = np.random.uniform(2, 35, n_samples)
        
        # 타겟 생성 (실제 보스턴 가격과 유사한 관계)
        price = (
            25 +  # 기본값
            -0.5 * crime +  # 범죄율이 높으면 가격 하락
            0.02 * commercial +  # 상업지역 약간 긍정적
            8 * rooms +  # 방 개수가 많으면 가격 상승
            -0.05 * age +  # 오래될수록 가격 하락
            -1 * distance +  # 거리 멀수록 가격 하락
            -0.01 * tax +  # 세금 높으면 가격 하락
            -1 * pupil_teacher +  # 학생-교사 비율 높으면 가격 하락
            0.001 * black +  # 미미한 영향
            -0.5 * low_status +  # 저소득층 많으면 가격 하락
            np.random.normal(0, 3, n_samples)  # 노이즈
        )
        
        self.X = np.column_stack([
            crime, commercial, rooms, age, distance, 
            tax, pupil_teacher, black, low_status
        ])
        
        self.y = price
        
        self.feature_names = [
            'CRIM', 'INDUS', 'RM', 'AGE', 'DIS',
            'TAX', 'PTRATIO', 'B', 'LSTAT'
        ]
        
        self.feature_descriptions = [
            '범죄율',
            '상업지역 비율',
            '평균 방 개수',
            '오래된 주택 비율',
            '고용중심지 거리',
            '재산세율',
            '학생-교사 비율',
            '흑인 비율 지수',
            '저소득층 비율'
        ]
    
    def exploratory_analysis(self):
        """탐색적 데이터 분석"""
        print("1. 탐색적 데이터 분석")
        print("-" * 30)
        
        # 데이터 기본 정보
        print(f"데이터 크기: {self.X.shape}")
        print(f"타겟 범위: ${self.y.min():.1f}K ~ ${self.y.max():.1f}K")
        print(f"타겟 평균: ${self.y.mean():.1f}K")
        
        # 데이터프레임 생성
        df = pd.DataFrame(self.X, columns=self.feature_names)
        df['PRICE'] = self.y
        
        # 기술통계
        print("\\n기술통계:")
        print(df.describe())
        
        # 상관관계 분석
        correlation = df.corr()['PRICE'].sort_values(ascending=False)
        print("\\n가격과의 상관관계:")
        for feature, corr in correlation.items():
            if feature != 'PRICE':
                desc = dict(zip(self.feature_names, self.feature_descriptions)).get(feature, feature)
                print(f"  {desc} ({feature}): {corr:.3f}")
        
        # 시각화
        fig, axes = plt.subplots(3, 3, figsize=(18, 15))
        fig.suptitle('주택 가격 예측 - 탐색적 데이터 분석', fontsize=16)
        
        # 타겟 분포
        axes[0,0].hist(self.y, bins=30, alpha=0.7, edgecolor='black')
        axes[0,0].set_xlabel('가격 (천 달러)')
        axes[0,0].set_ylabel('빈도')
        axes[0,0].set_title('가격 분포')
        axes[0,0].grid(True, alpha=0.3)
        
        # 상관관계 히트맵
        mask = np.triu(np.ones_like(correlation, dtype=bool))
        sns.heatmap(correlation, mask=mask, annot=True, cmap='coolwarm', 
                   center=0, ax=axes[0,1])
        axes[0,1].set_title('상관관계 히트맵')
        
        # 주요 특성들과 가격의 관계
        important_features = ['RM', 'LSTAT', 'CRIM', 'PTRATIO']
        
        for i, feature in enumerate(important_features):
            row, col = (i+2)//3, (i+2)%3
            if row < 3:
                idx = self.feature_names.index(feature)
                axes[row, col].scatter(self.X[:, idx], self.y, alpha=0.6)
                axes[row, col].set_xlabel(f'{self.feature_descriptions[idx]} ({feature})')
                axes[row, col].set_ylabel('가격 (천 달러)')
                axes[row, col].set_title(f'가격 vs {self.feature_descriptions[idx]}')
                axes[row, col].grid(True, alpha=0.3)
        
        # 빈 subplot 제거
        for i in range(len(important_features)+2, 9):
            row, col = i//3, i%3
            fig.delaxes(axes[row, col])
        
        plt.tight_layout()
        plt.show()
        
        return df
    
    def prepare_data(self):
        """데이터 전처리"""
        print("\\n2. 데이터 전처리")
        print("-" * 30)
        
        # 데이터 분할
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42
        )
        
        # 스케일링
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        print(f"훈련 세트: {X_train.shape}")
        print(f"테스트 세트: {X_test.shape}")
        print("특성 스케일링 완료")
        
        return X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler
    
    def train_models(self, X_train, y_train, X_train_scaled):
        """여러 모델 훈련"""
        print("\\n3. 모델 훈련")
        print("-" * 30)
        
        models = {
            '선형회귀': LinearRegression(),
            'Ridge': Ridge(alpha=1.0),
            'Lasso': Lasso(alpha=0.1),
            'Elastic Net': ElasticNet(alpha=0.1, l1_ratio=0.5),
            '다항회귀 (2차)': Pipeline([
                ('poly', PolynomialFeatures(degree=2, include_bias=False)),
                ('linear', LinearRegression())
            ])
        }
        
        trained_models = {}
        
        for name, model in models.items():
            print(f"{name} 훈련 중...")
            
            if name == '다항회귀 (2차)':
                model.fit(X_train_scaled, y_train)  # 스케일링된 데이터 사용
            else:
                model.fit(X_train_scaled, y_train)
            
            trained_models[name] = model
            
            # 교차검증 점수
            cv_scores = cross_val_score(model, X_train_scaled, y_train, 
                                      cv=5, scoring='r2')
            print(f"  교차검증 R²: {cv_scores.mean():.3f} (±{cv_scores.std()*2:.3f})")
        
        return trained_models
    
    def evaluate_models(self, models, X_train, X_test, y_train, y_test, 
                       X_train_scaled, X_test_scaled):
        """모델 평가"""
        print("\\n4. 모델 평가")
        print("-" * 30)
        
        results = {}
        
        for name, model in models.items():
            # 예측
            train_pred = model.predict(X_train_scaled)
            test_pred = model.predict(X_test_scaled)
            
            # 성능 계산
            train_r2 = r2_score(y_train, train_pred)
            test_r2 = r2_score(y_test, test_pred)
            train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
            test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
            test_mae = mean_absolute_error(y_test, test_pred)
            
            results[name] = {
                'train_r2': train_r2,
                'test_r2': test_r2,
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'test_mae': test_mae,
                'test_pred': test_pred
            }
            
            print(f"\\n{name}:")
            print(f"  훈련 R²: {train_r2:.3f}")
            print(f"  테스트 R²: {test_r2:.3f}")
            print(f"  테스트 RMSE: ${test_rmse:.1f}K")
            print(f"  테스트 MAE: ${test_mae:.1f}K")
        
        return results
    
    def visualize_results(self, results, y_test):
        """결과 시각화"""
        print("\\n5. 결과 시각화")
        print("-" * 30)
        
        n_models = len(results)
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('주택 가격 예측 모델 비교', fontsize=16)
        
        # 성능 비교 차트
        model_names = list(results.keys())
        train_r2s = [results[name]['train_r2'] for name in model_names]
        test_r2s = [results[name]['test_r2'] for name in model_names]
        test_rmses = [results[name]['test_rmse'] for name in model_names]
        
        # R² 점수 비교
        x = np.arange(len(model_names))
        width = 0.35
        
        axes[0,0].bar(x - width/2, train_r2s, width, label='훈련', alpha=0.7)
        axes[0,0].bar(x + width/2, test_r2s, width, label='테스트', alpha=0.7)
        axes[0,0].set_xlabel('모델')
        axes[0,0].set_ylabel('R² 점수')
        axes[0,0].set_title('R² 점수 비교')
        axes[0,0].set_xticks(x)
        axes[0,0].set_xticklabels(model_names, rotation=45)
        axes[0,0].legend()
        axes[0,0].grid(True, alpha=0.3)
        
        # RMSE 비교
        axes[0,1].bar(model_names, test_rmses, alpha=0.7)
        axes[0,1].set_xlabel('모델')
        axes[0,1].set_ylabel('RMSE (천 달러)')
        axes[0,1].set_title('테스트 RMSE 비교')
        axes[0,1].tick_params(axis='x', rotation=45)
        axes[0,1].grid(True, alpha=0.3)
        
        # 최고 성능 모델의 예측 vs 실제
        best_model = max(results.keys(), key=lambda x: results[x]['test_r2'])
        best_pred = results[best_model]['test_pred']
        
        axes[0,2].scatter(y_test, best_pred, alpha=0.6)
        min_val = min(y_test.min(), best_pred.min())
        max_val = max(y_test.max(), best_pred.max())
        axes[0,2].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
        axes[0,2].set_xlabel('실제 가격 (천 달러)')
        axes[0,2].set_ylabel('예측 가격 (천 달러)')
        axes[0,2].set_title(f'{best_model} - 예측 vs 실제')
        axes[0,2].grid(True, alpha=0.3)
        
        # 잔차 분석
        residuals = y_test - best_pred
        
        axes[1,0].scatter(best_pred, residuals, alpha=0.6)
        axes[1,0].axhline(y=0, color='r', linestyle='--')
        axes[1,0].set_xlabel('예측값')
        axes[1,0].set_ylabel('잔차')
        axes[1,0].set_title(f'{best_model} - 잔차 분석')
        axes[1,0].grid(True, alpha=0.3)
        
        axes[1,1].hist(residuals, bins=20, alpha=0.7, edgecolor='black')
        axes[1,1].set_xlabel('잔차')
        axes[1,1].set_ylabel('빈도')
        axes[1,1].set_title('잔차 분포')
        axes[1,1].grid(True, alpha=0.3)
        
        # Q-Q 플롯
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[1,2])
        axes[1,2].set_title('잔차 Q-Q 플롯')
        axes[1,2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        print(f"최고 성능 모델: {best_model}")
        print(f"테스트 R²: {results[best_model]['test_r2']:.3f}")
        print(f"테스트 RMSE: ${results[best_model]['test_rmse']:.1f}K")
    
    def run_project(self):
        """프로젝트 실행"""
        print("주택 가격 예측 프로젝트")
        print("=" * 50)
        
        # 1. 탐색적 분석
        df = self.exploratory_analysis()
        
        # 2. 데이터 전처리
        X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler = self.prepare_data()
        
        # 3. 모델 훈련
        models = self.train_models(X_train, y_train, X_train_scaled)
        
        # 4. 모델 평가
        results = self.evaluate_models(models, X_train, X_test, y_train, y_test,
                                     X_train_scaled, X_test_scaled)
        
        # 5. 결과 시각화
        self.visualize_results(results, y_test)
        
        return models, results, scaler

# 프로젝트 실행
project = HousePricePredictionProject()
house_models, house_results, house_scaler = project.run_project()

# 8. 학습 요약 및 다음 단계
print("\n8. 학습 요약 및 다음 단계")
print("=" * 50)

summary_topics = [
    "단순 선형 회귀와 다중 선형 회귀의 이해",
    "최소제곱법과 정규방정식을 통한 해석적 해법",
    "경사하강법의 구현과 학습률의 영향",
    "잔차 분석을 통한 모델 가정 검증",
    "정규화 기법 (Ridge, Lasso, Elastic Net)의 이해와 적용",
    "실제 데이터를 활용한 회귀 분석 프로젝트"
]

print("2주차 학습 내용 요약:")
for i, topic in enumerate(summary_topics, 1):
    print(f"{i}. {topic}")

print("\\n핵심 수식 정리:")
equations = {
    "선형회귀": "y = w₁x₁ + w₂x₂ + ... + wₙxₙ + b",
    "비용함수": "J(w) = (1/2m) Σ(hᵩ(xᵢ) - yᵢ)²",
    "정규방정식": "w = (XᵀX)⁻¹Xᵀy",
    "경사하강법": "w := w - α(∂J/∂w)",
    "Ridge 정규화": "J(w) = MSE + α||w||₂²",
    "Lasso 정규화": "J(w) = MSE + α||w||₁"
}

for name, equation in equations.items():
    print(f"  {name}: {equation}")

print("\\n모델 평가 지표:")
metrics = {
    "MSE": "평균 제곱 오차 - (1/n)Σ(yᵢ - ŷᵢ)²",
    "RMSE": "평균 제곱근 오차 - √MSE",
    "MAE": "평균 절대 오차 - (1/n)Σ|yᵢ - ŷᵢ|",
    "R²": "결정계수 - 1 - (SSres/SStot)"
}

for metric, description in metrics.items():
    print(f"  {metric}: {description}")

print("\\n정규화 기법 특징:")
regularization_features = {
    "Ridge (L2)": "가중치 축소, 모든 특성 유지, 안정적",
    "Lasso (L1)": "특성 선택, 희소 모델, 해석 용이",
    "Elastic Net": "Ridge + Lasso, 균형잡힌 정규화"
}

for method, feature in regularization_features.items():
    print(f"  {method}: {feature}")

print("\\n다음 주차 준비사항:")
next_week_prep = [
    "확률과 통계 기초 복습",
    "로그와 지수함수 이해",
    "최적화 기법에 대한 이해",
    "분류 문제와 회귀 문제의 차이점 정리"
]

for i, prep in enumerate(next_week_prep, 1):
    print(f"{i}. {prep}")

print("\\n추천 실습 과제:")
homework = [
    "다른 회귀 데이터셋으로 모델 구축 실습",
    "경사하강법의 다양한 변형 구현 (SGD, Mini-batch)",
    "교차검증을 활용한 최적 정규화 파라미터 탐색",
    "다항 회귀와 정규화의 관계 분석"
]

for i, task in enumerate(homework, 1):
    print(f"{i}. {task}")

print("\\n3주차 예고: 로지스틱 회귀")
print("  - 분류 문제와 확률적 접근")
print("  - 시그모이드 함수와 로지스틱 함수")
print("  - 우도함수와 크로스 엔트로피")
print("  - 다중 클래스 분류 (One-vs-Rest, One-vs-One)")

<function_calls>
<invoke name="TodoWrite">
<parameter name="todos">[{"content": "2\uc8fc\ucc28: \uc120\ud615 \ud68c\uadc0 \ud559\uc2b5", "status": "completed"}, {"content": "3\uc8fc\ucc28: \ub85c\uc9c0\uc2a4\ud2f1 \ud68c\uadc0 \ud559\uc2b5", "status": "pending"}, {"content": "4\uc8fc\ucc28: \uc758\uc0ac\uacb0\uc815\ud2b8\ub9ac \ud559\uc2b5", "status": "pending"}, {"content": "5\uc8fc\ucc28: \uc131\ub2a5 \ud3c9\uac00 \uc9c0\ud45c \ud559\uc2b5", "status": "pending"}, {"content": "6\uc8fc\ucc28: k-\ucd5c\uadfc\uc811 \uc774\uc6c3 \ud559\uc2b5", "status": "pending"}]