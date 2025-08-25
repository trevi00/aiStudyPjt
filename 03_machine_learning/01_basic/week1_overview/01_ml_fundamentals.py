"""
머신러닝 기초 - 1주차: 머신러닝 개요
=====================================

머신러닝은 데이터로부터 패턴을 학습하여 새로운 데이터에 대해 예측하거나 
분류를 수행하는 인공지능의 한 분야입니다.

주요 학습 내용:
1. 머신러닝의 정의와 분류
2. 지도학습, 비지도학습, 강화학습
3. 데이터 분할 (훈련/검증/테스트)
4. 과적합과 과소적합
5. 편향-분산 트레이드오프

필요한 라이브러리:
pip install scikit-learn pandas numpy matplotlib seaborn
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris, load_diabetes, make_classification
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정 (Windows)
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("머신러닝 기초 - 1주차: 머신러닝 개요")
print("=" * 60)

# 1. 머신러닝의 정의와 분류
print("\n1. 머신러닝의 정의와 분류")
print("=" * 40)

ml_types = {
    "지도학습 (Supervised Learning)": {
        "정의": "입력(X)과 정답(y)이 주어진 데이터로 학습",
        "예시": ["이미지 분류", "집값 예측", "스팸 메일 탐지"],
        "주요 알고리즘": ["선형회귀", "로지스틱회귀", "결정트리", "SVM", "신경망"]
    },
    "비지도학습 (Unsupervised Learning)": {
        "정의": "정답 없이 입력 데이터의 패턴을 찾아 학습",
        "예시": ["고객 세분화", "이상 탐지", "차원 축소"],
        "주요 알고리즘": ["K-means", "계층적 클러스터링", "PCA", "t-SNE"]
    },
    "강화학습 (Reinforcement Learning)": {
        "정의": "환경과 상호작용하며 보상을 통해 학습",
        "예시": ["게임 AI", "자율주행", "로봇 제어"],
        "주요 알고리즘": ["Q-Learning", "Policy Gradient", "Actor-Critic"]
    }
}

for ml_type, info in ml_types.items():
    print(f"\n{ml_type}:")
    print(f"  정의: {info['정의']}")
    print(f"  예시: {', '.join(info['예시'])}")
    print(f"  주요 알고리즘: {', '.join(info['주요 알고리즘'])}")

# 머신러닝 프로세스
print(f"\n머신러닝 프로세스:")
ml_process = [
    "1. 문제 정의",
    "2. 데이터 수집",
    "3. 데이터 전처리",
    "4. 탐색적 데이터 분석",
    "5. 특성 엔지니어링",
    "6. 모델 선택 및 학습",
    "7. 모델 평가",
    "8. 하이퍼파라미터 튜닝",
    "9. 최종 모델 선택",
    "10. 배포 및 모니터링"
]

for step in ml_process:
    print(f"  {step}")

# 2. 실습용 데이터셋 소개
print("\n2. 실습용 데이터셋 소개")
print("=" * 40)

# Iris 데이터셋 (분류)
iris = load_iris()
iris_df = pd.DataFrame(iris.data, columns=iris.feature_names)
iris_df['target'] = iris.target
iris_df['species'] = iris_df['target'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

print("Iris 데이터셋 (분류 문제):")
print(f"  샘플 수: {len(iris_df)}")
print(f"  특성 수: {len(iris.feature_names)}")
print(f"  클래스 수: {len(iris.target_names)}")
print(f"  특성명: {iris.feature_names}")
print(f"  클래스명: {iris.target_names}")
print("\n상위 5개 샘플:")
print(iris_df.head())

# 데이터 시각화
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Iris 데이터셋 탐색적 분석', fontsize=16)

# 특성 분포
axes[0,0].hist([iris_df[iris_df['species']=='setosa']['sepal length (cm)'],
               iris_df[iris_df['species']=='versicolor']['sepal length (cm)'],
               iris_df[iris_df['species']=='virginica']['sepal length (cm)']], 
               label=['setosa', 'versicolor', 'virginica'], alpha=0.7)
axes[0,0].set_title('꽃받침 길이 분포')
axes[0,0].set_xlabel('꽃받침 길이 (cm)')
axes[0,0].set_ylabel('빈도')
axes[0,0].legend()

# 산점도
for i, species in enumerate(['setosa', 'versicolor', 'virginica']):
    data = iris_df[iris_df['species'] == species]
    axes[0,1].scatter(data['sepal length (cm)'], data['sepal width (cm)'], 
                     label=species, alpha=0.7)
axes[0,1].set_title('꽃받침 길이 vs 폭')
axes[0,1].set_xlabel('꽃받침 길이 (cm)')
axes[0,1].set_ylabel('꽃받침 폭 (cm)')
axes[0,1].legend()

# 박스플롯
iris_df.boxplot(column='petal length (cm)', by='species', ax=axes[1,0])
axes[1,0].set_title('종별 꽃잎 길이 분포')
axes[1,0].set_xlabel('종')
axes[1,0].set_ylabel('꽃잎 길이 (cm)')

# 상관관계 히트맵
correlation = iris_df[iris.feature_names].corr()
sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0, ax=axes[1,1])
axes[1,1].set_title('특성 간 상관관계')

plt.tight_layout()
plt.show()

# Diabetes 데이터셋 (회귀)
diabetes = load_diabetes()
diabetes_df = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
diabetes_df['target'] = diabetes.target

print(f"\nDiabetes 데이터셋 (회귀 문제):")
print(f"  샘플 수: {len(diabetes_df)}")
print(f"  특성 수: {len(diabetes.feature_names)}")
print(f"  특성명: {diabetes.feature_names}")
print(f"  타겟 범위: {diabetes.target.min():.1f} ~ {diabetes.target.max():.1f}")

# 3. 데이터 분할 (훈련/검증/테스트)
print("\n3. 데이터 분할 (훈련/검증/테스트)")
print("=" * 40)

def demonstrate_data_split():
    """데이터 분할 방법 시연"""
    print("데이터 분할의 목적:")
    print("  - 훈련 데이터: 모델 학습용")
    print("  - 검증 데이터: 모델 선택 및 하이퍼파라미터 튜닝용")
    print("  - 테스트 데이터: 최종 성능 평가용")
    print()
    
    # 일반적인 분할 비율
    print("일반적인 분할 비율:")
    print("  - 훈련:검증:테스트 = 60:20:20 또는 70:15:15")
    print("  - 데이터가 많은 경우: 80:10:10")
    print("  - 데이터가 적은 경우: 교차검증 사용")
    print()
    
    # Iris 데이터로 분할 예시
    X, y = iris.data, iris.target
    
    # 1단계: 훈련+검증 vs 테스트 (80:20)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 2단계: 훈련 vs 검증 (60:20, 전체의 75:25)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
    )
    
    print(f"데이터 분할 결과:")
    print(f"  전체 데이터: {len(X)} 샘플")
    print(f"  훈련 데이터: {len(X_train)} 샘플 ({len(X_train)/len(X)*100:.1f}%)")
    print(f"  검증 데이터: {len(X_val)} 샘플 ({len(X_val)/len(X)*100:.1f}%)")
    print(f"  테스트 데이터: {len(X_test)} 샘플 ({len(X_test)/len(X)*100:.1f}%)")
    
    # 클래스 분포 확인
    print(f"\n클래스 분포 확인:")
    print(f"  전체: {np.bincount(y)}")
    print(f"  훈련: {np.bincount(y_train)}")
    print(f"  검증: {np.bincount(y_val)}")
    print(f"  테스트: {np.bincount(y_test)}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test

X_train, X_val, X_test, y_train, y_val, y_test = demonstrate_data_split()

# 4. 과적합과 과소적합
print("\n4. 과적합과 과소적합")
print("=" * 40)

def demonstrate_overfitting_underfitting():
    """과적합과 과소적합 시연"""
    
    # 인공 데이터 생성
    np.random.seed(42)
    X = np.linspace(0, 1, 100).reshape(-1, 1)
    y = 1.5 * X.ravel() + 0.3 * np.sin(15 * X.ravel()) + 0.1 * np.random.randn(100)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # 다양한 복잡도의 모델
    from sklearn.preprocessing import PolynomialFeatures
    
    degrees = [1, 4, 15]  # 과소적합, 적절, 과적합
    titles = ['과소적합 (차수=1)', '적절한 적합 (차수=4)', '과적합 (차수=15)']
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for i, (degree, title) in enumerate(zip(degrees, titles)):
        # 다항식 특성 변환
        poly_features = PolynomialFeatures(degree=degree, include_bias=False)
        X_train_poly = poly_features.fit_transform(X_train)
        X_test_poly = poly_features.transform(X_test)
        
        # 선형 회귀 모델
        model = LinearRegression()
        model.fit(X_train_poly, y_train)
        
        # 예측
        train_pred = model.predict(X_train_poly)
        test_pred = model.predict(X_test_poly)
        
        # 성능 계산
        train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
        test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
        
        # 시각화를 위한 부드러운 곡선 생성
        X_plot = np.linspace(0, 1, 300).reshape(-1, 1)
        X_plot_poly = poly_features.transform(X_plot)
        y_plot_pred = model.predict(X_plot_poly)
        
        # 플롯
        axes[i].scatter(X_train, y_train, alpha=0.6, label='훈련 데이터')
        axes[i].scatter(X_test, y_test, alpha=0.6, label='테스트 데이터', color='red')
        axes[i].plot(X_plot, y_plot_pred, color='green', label='예측 곡선')
        axes[i].set_title(f'{title}')
        axes[i].set_xlabel('X')
        axes[i].set_ylabel('y')
        axes[i].legend()
        axes[i].text(0.05, 0.95, f'Train RMSE: {train_rmse:.3f}\\nTest RMSE: {test_rmse:.3f}',
                    transform=axes[i].transAxes, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.show()
    
    print("과적합과 과소적합 설명:")
    print("  과소적합 (Underfitting):")
    print("    - 모델이 너무 단순하여 데이터의 패턴을 제대로 학습하지 못함")
    print("    - 훈련 오차와 테스트 오차가 모두 큼")
    print("    - 높은 편향, 낮은 분산")
    print()
    print("  과적합 (Overfitting):")
    print("    - 모델이 너무 복잡하여 훈련 데이터에 과도하게 맞춤")
    print("    - 훈련 오차는 작지만 테스트 오차가 큼")
    print("    - 낮은 편향, 높은 분산")
    print()
    print("  적절한 적합:")
    print("    - 모델 복잡도가 적절하여 일반화 성능이 좋음")
    print("    - 훈련 오차와 테스트 오차가 적절히 균형")

demonstrate_overfitting_underfitting()

# 5. 편향-분산 트레이드오프
print("\n5. 편향-분산 트레이드오프")
print("=" * 40)

def demonstrate_bias_variance_tradeoff():
    """편향-분산 트레이드오프 시연"""
    
    print("편향-분산 분해:")
    print("  총 오차 = 편향² + 분산 + 잡음")
    print()
    print("편향 (Bias):")
    print("  - 모델의 예상 예측값과 실제값 간의 차이")
    print("  - 모델의 단순화 가정으로 인한 오차")
    print("  - 과소적합의 주요 원인")
    print()
    print("분산 (Variance):")
    print("  - 훈련 데이터 변화에 대한 예측값의 변동성")
    print("  - 모델의 복잡성으로 인한 불안정성")
    print("  - 과적합의 주요 원인")
    print()
    print("잡음 (Noise):")
    print("  - 데이터 자체의 불가피한 무작위 오차")
    print("  - 모델링으로 줄일 수 없는 오차")
    print()
    
    # 시뮬레이션을 통한 편향-분산 분해
    np.random.seed(42)
    
    # 진짜 함수 정의
    def true_function(x):
        return 1.5 * x + 0.3 * np.sin(15 * x)
    
    # 여러 데이터셋에서 모델 성능 측정
    n_experiments = 100
    n_samples = 50
    test_x = np.linspace(0, 1, 100)
    
    models = [
        ('단순 모델 (차수=1)', 1),
        ('복잡 모델 (차수=10)', 10)
    ]
    
    results = {}
    
    for model_name, degree in models:
        predictions = []
        
        for _ in range(n_experiments):
            # 새로운 훈련 데이터 생성
            train_x = np.random.uniform(0, 1, n_samples)
            train_y = true_function(train_x) + 0.1 * np.random.randn(n_samples)
            
            # 모델 훈련
            poly_features = PolynomialFeatures(degree=degree, include_bias=False)
            X_train_poly = poly_features.fit_transform(train_x.reshape(-1, 1))
            X_test_poly = poly_features.transform(test_x.reshape(-1, 1))
            
            model = LinearRegression()
            model.fit(X_train_poly, train_y)
            pred = model.predict(X_test_poly)
            predictions.append(pred)
        
        predictions = np.array(predictions)
        
        # 편향-분산 계산
        true_values = true_function(test_x)
        mean_prediction = np.mean(predictions, axis=0)
        
        bias_squared = np.mean((mean_prediction - true_values) ** 2)
        variance = np.mean(np.var(predictions, axis=0))
        
        results[model_name] = {
            'bias_squared': bias_squared,
            'variance': variance,
            'predictions': predictions,
            'mean_prediction': mean_prediction
        }
        
        print(f"{model_name}:")
        print(f"  편향² = {bias_squared:.4f}")
        print(f"  분산 = {variance:.4f}")
        print(f"  총합 = {bias_squared + variance:.4f}")
        print()
    
    # 시각화
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    for i, (model_name, degree) in enumerate(models):
        result = results[model_name]
        
        # 여러 예측선 그리기 (투명하게)
        for pred in result['predictions'][:20]:  # 처음 20개만
            axes[i].plot(test_x, pred, 'b-', alpha=0.1)
        
        # 평균 예측선과 실제 함수
        axes[i].plot(test_x, result['mean_prediction'], 'r-', linewidth=2, 
                    label='평균 예측')
        axes[i].plot(test_x, true_function(test_x), 'g-', linewidth=2, 
                    label='실제 함수')
        
        axes[i].set_title(f'{model_name}\\n편향²={result["bias_squared"]:.3f}, '
                         f'분산={result["variance"]:.3f}')
        axes[i].set_xlabel('x')
        axes[i].set_ylabel('y')
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

demonstrate_bias_variance_tradeoff()

# 6. 교차검증 기초
print("\n6. 교차검증 기초")
print("=" * 40)

def demonstrate_cross_validation():
    """교차검증 방법 시연"""
    
    from sklearn.model_selection import KFold, StratifiedKFold
    
    print("교차검증의 목적:")
    print("  - 제한된 데이터로 모델의 일반화 성능을 신뢰성 있게 추정")
    print("  - 과적합을 방지하고 모델 선택에 도움")
    print("  - 데이터의 모든 부분을 훈련과 검증에 활용")
    print()
    
    # K-Fold 교차검증 시각화
    def visualize_kfold(n_splits=5):
        X_dummy = np.arange(20).reshape(-1, 1)
        kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for i, (train_idx, val_idx) in enumerate(kfold.split(X_dummy)):
            # 훈련 세트
            ax.broken_barh([(j, 1) for j in train_idx], (i, 0.8), 
                          facecolors='skyblue', alpha=0.7, label='Train' if i == 0 else '')
            # 검증 세트
            ax.broken_barh([(j, 1) for j in val_idx], (i, 0.8), 
                          facecolors='orange', alpha=0.7, label='Validation' if i == 0 else '')
        
        ax.set_ylim(0, n_splits)
        ax.set_xlim(0, len(X_dummy))
        ax.set_xlabel('Data Index')
        ax.set_ylabel('CV Fold')
        ax.set_title(f'{n_splits}-Fold Cross Validation')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # y축 레이블
        ax.set_yticks(range(n_splits))
        ax.set_yticklabels([f'Fold {i+1}' for i in range(n_splits)])
        
        plt.tight_layout()
        plt.show()
    
    visualize_kfold()
    
    # 실제 교차검증 수행
    X, y = iris.data, iris.target
    
    models = [
        ('로지스틱 회귀', LogisticRegression(max_iter=1000)),
        ('결정트리', DecisionTreeClassifier(random_state=42)),
        ('k-NN', KNeighborsClassifier())
    ]
    
    print("\\n5-Fold 교차검증 결과:")
    cv_results = {}
    
    for model_name, model in models:
        # 교차검증 수행
        scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
        
        cv_results[model_name] = scores
        
        print(f"{model_name}:")
        print(f"  각 폴드 점수: {[f'{s:.3f}' for s in scores]}")
        print(f"  평균 정확도: {scores.mean():.3f} (±{scores.std()*2:.3f})")
        print()
    
    # 결과 시각화
    fig, ax = plt.subplots(figsize=(10, 6))
    
    model_names = list(cv_results.keys())
    box_data = [cv_results[name] for name in model_names]
    
    bp = ax.boxplot(box_data, labels=model_names, patch_artist=True)
    
    # 박스플롯 색상 설정
    colors = ['skyblue', 'lightgreen', 'lightcoral']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_title('5-Fold 교차검증 성능 비교')
    ax.set_ylabel('정확도')
    ax.grid(True, alpha=0.3)
    
    # 평균값 표시
    for i, (name, scores) in enumerate(cv_results.items()):
        ax.text(i+1, scores.mean() + 0.01, f'{scores.mean():.3f}', 
                ha='center', va='bottom', fontweight='bold')
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

demonstrate_cross_validation()

# 7. 첫 번째 머신러닝 프로젝트: Iris 분류
print("\n7. 첫 번째 머신러닝 프로젝트: Iris 분류")
print("=" * 40)

class IrisClassificationProject:
    """Iris 분류 프로젝트 클래스"""
    
    def __init__(self):
        self.iris = load_iris()
        self.df = pd.DataFrame(self.iris.data, columns=self.iris.feature_names)
        self.df['target'] = self.iris.target
        self.df['species'] = self.df['target'].map({
            0: 'setosa', 1: 'versicolor', 2: 'virginica'
        })
    
    def exploratory_data_analysis(self):
        """탐색적 데이터 분석"""
        print("1단계: 탐색적 데이터 분석")
        print("-" * 30)
        
        print("데이터 기본 정보:")
        print(f"  샘플 수: {len(self.df)}")
        print(f"  특성 수: {len(self.iris.feature_names)}")
        print(f"  클래스 수: {len(self.iris.target_names)}")
        
        print("\\n클래스 분포:")
        class_counts = self.df['species'].value_counts()
        for species, count in class_counts.items():
            print(f"  {species}: {count}개 ({count/len(self.df)*100:.1f}%)")
        
        print("\\n기술통계:")
        print(self.df[self.iris.feature_names].describe())
        
        # 상관관계 분석
        correlation = self.df[self.iris.feature_names].corr()
        print("\\n특성 간 상관관계:")
        print(correlation)
        
        return correlation
    
    def data_preprocessing(self):
        """데이터 전처리"""
        print("\\n2단계: 데이터 전처리")
        print("-" * 30)
        
        # 데이터 분할
        X = self.iris.data
        y = self.iris.target
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"훈련 세트: {len(X_train)}개 샘플")
        print(f"테스트 세트: {len(X_test)}개 샘플")
        
        print("\\n클래스 분포 (훈련 세트):")
        train_counts = np.bincount(y_train)
        for i, count in enumerate(train_counts):
            print(f"  {self.iris.target_names[i]}: {count}개")
        
        return X_train, X_test, y_train, y_test
    
    def train_models(self, X_train, y_train):
        """여러 모델 훈련"""
        print("\\n3단계: 모델 훈련")
        print("-" * 30)
        
        models = {
            '로지스틱 회귀': LogisticRegression(max_iter=1000),
            '결정트리': DecisionTreeClassifier(random_state=42),
            'k-NN (k=3)': KNeighborsClassifier(n_neighbors=3),
            'k-NN (k=5)': KNeighborsClassifier(n_neighbors=5)
        }
        
        trained_models = {}
        
        for name, model in models.items():
            print(f"\\n{name} 훈련 중...")
            model.fit(X_train, y_train)
            trained_models[name] = model
            print(f"  {name} 훈련 완료")
        
        return trained_models
    
    def evaluate_models(self, models, X_train, X_test, y_train, y_test):
        """모델 평가"""
        print("\\n4단계: 모델 평가")
        print("-" * 30)
        
        results = {}
        
        for name, model in models.items():
            # 훈련 세트 예측
            train_pred = model.predict(X_train)
            train_accuracy = accuracy_score(y_train, train_pred)
            
            # 테스트 세트 예측
            test_pred = model.predict(X_test)
            test_accuracy = accuracy_score(y_test, test_pred)
            
            # 교차검증
            cv_scores = cross_val_score(model, X_train, y_train, cv=5)
            
            results[name] = {
                'train_accuracy': train_accuracy,
                'test_accuracy': test_accuracy,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'test_pred': test_pred
            }
            
            print(f"\\n{name}:")
            print(f"  훈련 정확도: {train_accuracy:.3f}")
            print(f"  테스트 정확도: {test_accuracy:.3f}")
            print(f"  교차검증 평균: {cv_scores.mean():.3f} (±{cv_scores.std()*2:.3f})")
        
        return results
    
    def visualize_results(self, results):
        """결과 시각화"""
        print("\\n5단계: 결과 시각화")
        print("-" * 30)
        
        # 성능 비교 차트
        model_names = list(results.keys())
        train_scores = [results[name]['train_accuracy'] for name in model_names]
        test_scores = [results[name]['test_accuracy'] for name in model_names]
        cv_means = [results[name]['cv_mean'] for name in model_names]
        cv_stds = [results[name]['cv_std'] for name in model_names]
        
        x = np.arange(len(model_names))
        width = 0.25
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        bars1 = ax.bar(x - width, train_scores, width, label='훈련 정확도', alpha=0.7)
        bars2 = ax.bar(x, test_scores, width, label='테스트 정확도', alpha=0.7)
        bars3 = ax.bar(x + width, cv_means, width, yerr=cv_stds, 
                      label='교차검증 평균', alpha=0.7, capsize=5)
        
        ax.set_xlabel('모델')
        ax.set_ylabel('정확도')
        ax.set_title('Iris 분류 모델 성능 비교')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0.8, 1.05)
        
        # 값 표시
        for bars in [bars1, bars2, bars3]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.show()
    
    def run_project(self):
        """전체 프로젝트 실행"""
        print("Iris 분류 프로젝트 시작")
        print("=" * 50)
        
        # 1. EDA
        correlation = self.exploratory_data_analysis()
        
        # 2. 데이터 전처리
        X_train, X_test, y_train, y_test = self.data_preprocessing()
        
        # 3. 모델 훈련
        models = self.train_models(X_train, y_train)
        
        # 4. 모델 평가
        results = self.evaluate_models(models, X_train, X_test, y_train, y_test)
        
        # 5. 결과 시각화
        self.visualize_results(results)
        
        # 6. 최고 성능 모델 선택
        best_model = max(results.keys(), 
                        key=lambda x: results[x]['test_accuracy'])
        
        print(f"\\n최고 성능 모델: {best_model}")
        print(f"테스트 정확도: {results[best_model]['test_accuracy']:.3f}")
        
        return models, results

# 프로젝트 실행
project = IrisClassificationProject()
models, results = project.run_project()

# 8. 학습 요약 및 다음 단계
print("\\n8. 학습 요약 및 다음 단계")
print("=" * 40)

summary_topics = [
    "머신러닝의 정의와 분류 (지도/비지도/강화학습)",
    "데이터 분할의 중요성과 방법",
    "과적합과 과소적합의 개념과 탐지",
    "편향-분산 트레이드오프의 이해",
    "교차검증을 통한 모델 평가",
    "실제 데이터를 활용한 분류 프로젝트 경험"
]

print("1주차 학습 내용 요약:")
for i, topic in enumerate(summary_topics, 1):
    print(f"{i}. {topic}")

print("\\n핵심 개념 정리:")
concepts = {
    "지도학습": "입력과 정답이 주어진 데이터로 학습하여 예측 모델을 만드는 방법",
    "과적합": "모델이 훈련 데이터에 과도하게 맞춰져 새로운 데이터에 대한 성능이 떨어지는 현상",
    "교차검증": "데이터를 여러 부분으로 나누어 각각을 검증용으로 사용하는 모델 평가 방법",
    "편향": "모델의 예상 예측값과 실제값 간의 차이",
    "분산": "훈련 데이터 변화에 대한 예측값의 변동성"
}

for concept, definition in concepts.items():
    print(f"  {concept}: {definition}")

print("\\n다음 주차 준비사항:")
next_week_prep = [
    "선형대수학 기초 복습 (벡터, 행렬)",
    "미분의 기본 개념 이해",
    "Python NumPy 라이브러리 숙지",
    "최적화 문제에 대한 기본적 이해"
]

for i, prep in enumerate(next_week_prep, 1):
    print(f"{i}. {prep}")

print("\\n추천 실습 과제:")
homework = [
    "다른 scikit-learn 데이터셋으로 분류 문제 해결",
    "회귀 문제로 Boston 주택가격 예측 시도",
    "교차검증의 다른 방법들 (LeaveOneOut, TimeSeriesSplit) 실습",
    "Pandas를 활용한 실제 데이터 탐색적 분석"
]

for i, task in enumerate(homework, 1):
    print(f"{i}. {task}")

print("\\n2주차 예고: 선형 회귀")
print("  - 단순 선형 회귀와 다중 선형 회귀")
print("  - 최소제곱법과 정규방정식")
print("  - 경사하강법 구현과 시각화")
print("  - 정규화 기법 (Ridge, Lasso)")