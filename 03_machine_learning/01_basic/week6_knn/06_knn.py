"""
머신러닝 기초 - 6주차: k-최근접 이웃 (k-Nearest Neighbors, k-NN)
================================================================

k-NN은 가장 간단하면서도 직관적인 머신러닝 알고리즘 중 하나입니다.
새로운 데이터의 클래스나 값을 가장 가까운 k개 이웃의 정보로 결정합니다.

주요 학습 내용:
1. 거리 기반 학습과 lazy learning
2. 다양한 거리 함수 (유클리드, 맨하탄, 민코프스키)
3. k 값 선택과 가중치 방법
4. 차원의 저주와 해결 방법
5. k-NN의 장단점과 최적화 기법

필요한 라이브러리:
pip install scikit-learn pandas numpy matplotlib seaborn
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris, load_digits, make_classification, make_blobs
from sklearn.model_selection import train_test_split, cross_val_score, validation_curve
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.decomposition import PCA
from scipy.spatial.distance import cdist
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("머신러닝 기초 - 6주차: k-최근접 이웃 (k-NN)")
print("=" * 60)

# 1. k-NN 기본 개념
print("\n1. k-NN 기본 개념")
print("=" * 50)

def demonstrate_knn_concept():
    """k-NN 기본 개념 시연"""
    
    print("k-NN의 핵심 아이디어:")
    print("  - '유유상종': 비슷한 것들끼리 모여 있다")
    print("  - 새로운 데이터를 분류할 때 가장 가까운 k개 이웃을 찾음")
    print("  - 이웃들의 라벨을 기반으로 예측 수행")
    print()
    
    print("k-NN의 특징:")
    characteristics = [
        "Instance-based learning: 인스턴스 자체를 기억",
        "Lazy learning: 훈련 시점에 모델을 만들지 않음",
        "Non-parametric: 데이터 분포에 대한 가정이 없음",
        "Memory-based: 모든 훈련 데이터를 저장",
        "Distance-based: 거리 함수에 의존"
    ]
    
    for i, char in enumerate(characteristics, 1):
        print(f"  {i}. {char}")
    print()
    
    # 간단한 2D 예제 생성
    np.random.seed(42)
    
    # 세 개의 클러스터 생성
    centers = [[2, 2], [6, 6], [2, 6]]
    X, y = make_blobs(n_samples=150, centers=centers, n_features=2, 
                      random_state=42, cluster_std=1.0)
    
    # 새로운 테스트 포인트
    test_point = np.array([[4, 4]])
    
    print(f"예제 데이터:")
    print(f"  훈련 샘플: {len(X)}개")
    print(f"  클래스: {len(np.unique(y))}개")
    print(f"  테스트 포인트: {test_point[0]}")
    print()
    
    # k-NN 분류 과정 시각화
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('k-NN 분류 과정', fontsize=16)
    
    colors = ['red', 'blue', 'green']
    
    # 1. 원본 데이터
    ax = axes[0, 0]
    for i, color in enumerate(colors):
        mask = y == i
        ax.scatter(X[mask, 0], X[mask, 1], c=color, alpha=0.6, 
                  label=f'클래스 {i}', s=50)
    
    ax.scatter(test_point[0, 0], test_point[0, 1], c='black', marker='x', 
              s=200, linewidth=3, label='테스트 포인트')
    ax.set_title('원본 데이터')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. k=1일 때
    ax = axes[0, 1]
    for i, color in enumerate(colors):
        mask = y == i
        ax.scatter(X[mask, 0], X[mask, 1], c=color, alpha=0.6, s=50)
    
    # 가장 가까운 1개 이웃 찾기
    distances = np.sqrt(np.sum((X - test_point)**2, axis=1))
    nearest_1 = np.argmin(distances)
    
    ax.scatter(X[nearest_1, 0], X[nearest_1, 1], 
              facecolors='none', edgecolors='black', s=200, linewidth=3)
    ax.scatter(test_point[0, 0], test_point[0, 1], c='black', marker='x', 
              s=200, linewidth=3)
    
    # 거리선 그리기
    ax.plot([X[nearest_1, 0], test_point[0, 0]], 
           [X[nearest_1, 1], test_point[0, 1]], 
           'k--', alpha=0.7)
    
    predicted_class_1 = y[nearest_1]
    ax.set_title(f'k=1, 예측: 클래스 {predicted_class_1}')
    ax.grid(True, alpha=0.3)
    
    # 3. k=5일 때
    ax = axes[1, 0]
    for i, color in enumerate(colors):
        mask = y == i
        ax.scatter(X[mask, 0], X[mask, 1], c=color, alpha=0.6, s=50)
    
    # 가장 가까운 5개 이웃 찾기
    nearest_5_indices = np.argpartition(distances, 5)[:5]
    
    for idx in nearest_5_indices:
        ax.scatter(X[idx, 0], X[idx, 1], 
                  facecolors='none', edgecolors='black', s=200, linewidth=2)
        ax.plot([X[idx, 0], test_point[0, 0]], 
               [X[idx, 1], test_point[0, 1]], 
               'k--', alpha=0.5)
    
    ax.scatter(test_point[0, 0], test_point[0, 1], c='black', marker='x', 
              s=200, linewidth=3)
    
    # 투표 결과
    nearest_5_labels = y[nearest_5_indices]
    unique, counts = np.unique(nearest_5_labels, return_counts=True)
    predicted_class_5 = unique[np.argmax(counts)]
    
    vote_text = ", ".join([f"클래스 {label}" for label in nearest_5_labels])
    ax.set_title(f'k=5, 이웃: [{vote_text}]\\n예측: 클래스 {predicted_class_5}')
    ax.grid(True, alpha=0.3)
    
    # 4. k=11일 때
    ax = axes[1, 1]
    for i, color in enumerate(colors):
        mask = y == i
        ax.scatter(X[mask, 0], X[mask, 1], c=color, alpha=0.6, s=50)
    
    # 가장 가까운 11개 이웃 찾기
    nearest_11_indices = np.argpartition(distances, 11)[:11]
    
    for idx in nearest_11_indices:
        ax.scatter(X[idx, 0], X[idx, 1], 
                  facecolors='none', edgecolors='black', s=100, linewidth=1)
    
    ax.scatter(test_point[0, 0], test_point[0, 1], c='black', marker='x', 
              s=200, linewidth=3)
    
    # 투표 결과
    nearest_11_labels = y[nearest_11_indices]
    unique, counts = np.unique(nearest_11_labels, return_counts=True)
    predicted_class_11 = unique[np.argmax(counts)]
    
    class_counts = {i: np.sum(nearest_11_labels == i) for i in range(3)}
    count_text = ", ".join([f"클래스 {i}: {count}개" for i, count in class_counts.items()])
    ax.set_title(f'k=11\\n{count_text}\\n예측: 클래스 {predicted_class_11}')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print(f"k값에 따른 예측 결과:")
    print(f"  k=1: 클래스 {predicted_class_1}")
    print(f"  k=5: 클래스 {predicted_class_5}")
    print(f"  k=11: 클래스 {predicted_class_11}")
    
    return X, y, test_point

X_demo, y_demo, test_point_demo = demonstrate_knn_concept()

# 2. 거리 함수들
print("\n2. 거리 함수들")
print("=" * 50)

def demonstrate_distance_functions():
    """다양한 거리 함수 시연"""
    
    print("주요 거리 함수:")
    distance_functions = {
        "유클리드 거리": "√(Σ(xi - yi)²) - 일반적인 직선 거리",
        "맨하탄 거리": "Σ|xi - yi| - 격자 형태의 거리",
        "민코프스키 거리": "(Σ|xi - yi|^p)^(1/p) - 일반화된 거리",
        "체비셰프 거리": "max|xi - yi| - 최대 차이",
        "코사인 거리": "1 - (x·y)/(|x||y|) - 방향의 차이"
    }
    
    for name, description in distance_functions.items():
        print(f"  {name}: {description}")
    print()
    
    # 거리 함수 비교 예제
    point_a = np.array([1, 2])
    point_b = np.array([4, 6])
    
    print(f"두 점 간 거리 계산:")
    print(f"  점 A: {point_a}")
    print(f"  점 B: {point_b}")
    print()
    
    # 각 거리 함수로 계산
    euclidean = np.sqrt(np.sum((point_a - point_b)**2))
    manhattan = np.sum(np.abs(point_a - point_b))
    minkowski_3 = np.sum(np.abs(point_a - point_b)**3)**(1/3)
    chebyshev = np.max(np.abs(point_a - point_b))
    
    # 코사인 거리
    dot_product = np.dot(point_a, point_b)
    norm_a = np.linalg.norm(point_a)
    norm_b = np.linalg.norm(point_b)
    cosine = 1 - (dot_product / (norm_a * norm_b))
    
    distance_results = {
        "유클리드": euclidean,
        "맨하탄": manhattan,
        "민코프스키(p=3)": minkowski_3,
        "체비셰프": chebyshev,
        "코사인": cosine
    }
    
    for name, dist in distance_results.items():
        print(f"  {name} 거리: {dist:.3f}")
    print()
    
    # 거리 함수별 동심원 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('다양한 거리 함수의 등거리선', fontsize=16)
    
    center = np.array([0, 0])
    distance_threshold = 3
    
    # 그리드 생성
    x = np.linspace(-5, 5, 100)
    y = np.linspace(-5, 5, 100)
    X_grid, Y_grid = np.meshgrid(x, y)
    
    distance_funcs = [
        ("유클리드", lambda x, y: np.sqrt(x**2 + y**2)),
        ("맨하탄", lambda x, y: np.abs(x) + np.abs(y)),
        ("민코프스키 (p=3)", lambda x, y: (np.abs(x)**3 + np.abs(y)**3)**(1/3)),
        ("체비셰프", lambda x, y: np.maximum(np.abs(x), np.abs(y))),
        ("민코프스키 (p=0.5)", lambda x, y: (np.abs(x)**0.5 + np.abs(y)**0.5)**2)
    ]
    
    for i, (name, func) in enumerate(distance_funcs):
        row, col = i // 3, i % 3
        ax = axes[row, col]
        
        # 거리 계산
        distances = func(X_grid, Y_grid)
        
        # 등거리선 그리기
        contour = ax.contour(X_grid, Y_grid, distances, levels=[1, 2, 3, 4], colors='blue', alpha=0.7)
        ax.contourf(X_grid, Y_grid, distances, levels=20, cmap='viridis', alpha=0.3)
        
        ax.scatter([0], [0], color='red', s=100, marker='o', label='중심점')
        ax.set_title(f'{name} 거리')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
        ax.legend()
    
    # 빈 subplot 제거
    axes[1, 2].remove()
    
    plt.tight_layout()
    plt.show()
    
    # 실제 데이터에서 거리 함수 비교
    iris = load_iris()
    X_iris = iris.data[:10]  # 처음 10개 샘플만
    y_iris = iris.target[:10]
    
    print("Iris 데이터에서 거리 함수 비교 (처음 10개 샘플):")
    
    # 다양한 거리 메트릭으로 거리 행렬 계산
    metrics = ['euclidean', 'manhattan', 'chebyshev']
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for i, metric in enumerate(metrics):
        # 거리 행렬 계산
        dist_matrix = cdist(X_iris, X_iris, metric=metric)
        
        # 히트맵 생성
        im = axes[i].imshow(dist_matrix, cmap='viridis')
        axes[i].set_title(f'{metric.capitalize()} 거리 행렬')
        axes[i].set_xlabel('샘플 인덱스')
        axes[i].set_ylabel('샘플 인덱스')
        
        # 거리값 표시 (너무 많으면 생략)
        for j in range(min(dist_matrix.shape[0], 5)):
            for k in range(min(dist_matrix.shape[1], 5)):
                axes[i].text(k, j, f'{dist_matrix[j, k]:.1f}', 
                           ha='center', va='center', fontsize=8)
        
        plt.colorbar(im, ax=axes[i])
    
    plt.tight_layout()
    plt.show()
    
    return distance_results

distance_comparison = demonstrate_distance_functions()

# 3. k 값 선택의 영향
print("\n3. k 값 선택의 영향")
print("=" * 50)

def demonstrate_k_selection():
    """k 값 선택의 영향 분석"""
    
    print("k 값 선택의 중요성:")
    print("  - k가 너무 작으면: 노이즈에 민감, 과적합 경향")
    print("  - k가 너무 크면: 결정 경계가 과도하게 평활화, 과소적합")
    print("  - 일반적 규칙: k = √n (n은 훈련 샘플 수)")
    print("  - 홀수 선택 권장: 동점 방지")
    print()
    
    # Iris 데이터로 k값 영향 분석
    iris = load_iris()
    X, y = iris.data, iris.target
    
    # 처음 두 특성만 사용 (시각화를 위해)
    X_2d = X[:, [0, 2]]  # sepal length, petal length
    
    # 데이터 분할
    X_train, X_test, y_train, y_test = train_test_split(X_2d, y, test_size=0.3, 
                                                        random_state=42, stratify=y)
    
    # 다양한 k 값으로 실험
    k_values = range(1, 31)
    train_accuracies = []
    test_accuracies = []
    
    for k in k_values:
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train, y_train)
        
        train_acc = knn.score(X_train, y_train)
        test_acc = knn.score(X_test, y_test)
        
        train_accuracies.append(train_acc)
        test_accuracies.append(test_acc)
    
    # 최적 k 찾기
    best_k = k_values[np.argmax(test_accuracies)]
    best_accuracy = max(test_accuracies)
    
    print(f"k값별 성능 분석 결과:")
    print(f"  최적 k: {best_k}")
    print(f"  최고 테스트 정확도: {best_accuracy:.3f}")
    print()
    
    # 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('k값 선택의 영향', fontsize=16)
    
    # k값에 따른 성능 변화
    ax = axes[0, 0]
    ax.plot(k_values, train_accuracies, 'o-', label='훈련 정확도', alpha=0.7)
    ax.plot(k_values, test_accuracies, 's-', label='테스트 정확도', alpha=0.7)
    ax.axvline(x=best_k, color='red', linestyle='--', alpha=0.7, 
              label=f'최적 k={best_k}')
    ax.set_xlabel('k 값')
    ax.set_ylabel('정확도')
    ax.set_title('k값에 따른 성능 변화')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 교차검증으로 더 신뢰할 만한 k값 선택
    ax = axes[0, 1]
    cv_scores_mean = []
    cv_scores_std = []
    
    for k in k_values:
        knn = KNeighborsClassifier(n_neighbors=k)
        cv_scores = cross_val_score(knn, X_train, y_train, cv=5)
        cv_scores_mean.append(cv_scores.mean())
        cv_scores_std.append(cv_scores.std())
    
    cv_scores_mean = np.array(cv_scores_mean)
    cv_scores_std = np.array(cv_scores_std)
    
    ax.plot(k_values, cv_scores_mean, 'o-', label='교차검증 평균', alpha=0.7)
    ax.fill_between(k_values, cv_scores_mean - cv_scores_std, 
                   cv_scores_mean + cv_scores_std, alpha=0.2)
    
    best_cv_k = k_values[np.argmax(cv_scores_mean)]
    ax.axvline(x=best_cv_k, color='red', linestyle='--', alpha=0.7, 
              label=f'최적 k={best_cv_k}')
    
    ax.set_xlabel('k 값')
    ax.set_ylabel('교차검증 정확도')
    ax.set_title('교차검증 기반 k값 선택')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    print(f"교차검증 기반 최적 k: {best_cv_k}")
    print(f"교차검증 최고 정확도: {cv_scores_mean[best_cv_k-1]:.3f} (±{cv_scores_std[best_cv_k-1]:.3f})")
    
    # 결정 경계 비교 (k=1, 5, 15)
    k_demo_values = [1, 5, 15]
    
    for i, k in enumerate(k_demo_values):
        ax = axes[1, i]
        
        # 결정 경계를 위한 격자 생성
        h = 0.02
        x_min, x_max = X_2d[:, 0].min() - 1, X_2d[:, 0].max() + 1
        y_min, y_max = X_2d[:, 1].min() - 1, X_2d[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                            np.arange(y_min, y_max, h))
        
        # k-NN 모델 훈련
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_2d, y)
        
        # 격자점에서 예측
        Z = knn.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)
        
        # 결정 경계 그리기
        ax.contourf(xx, yy, Z, alpha=0.3, cmap='viridis')
        
        # 데이터 포인트 그리기
        colors = ['red', 'blue', 'green']
        for j, color in enumerate(colors):
            mask = y == j
            ax.scatter(X_2d[mask, 0], X_2d[mask, 1], c=color, 
                      label=f'클래스 {j}', alpha=0.7)
        
        ax.set_title(f'k={k} 결정 경계')
        ax.set_xlabel('Sepal Length')
        ax.set_ylabel('Petal Length')
        if i == 0:
            ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return best_k, best_cv_k, k_values, test_accuracies

optimal_k, cv_optimal_k, k_range, accuracies = demonstrate_k_selection()

# 4. 가중치 방법
print("\n4. 가중치 방법")
print("=" * 50)

def demonstrate_weighted_knn():
    """가중치 k-NN 시연"""
    
    print("k-NN 가중치 방법:")
    print("  1. 균등 가중치 (uniform): 모든 이웃의 영향이 동일")
    print("  2. 거리 가중치 (distance): 가까운 이웃일수록 더 큰 영향")
    print("     - 가중치 = 1 / 거리")
    print("     - 가중치 = 1 / 거리²")
    print("  3. 사용자 정의 가중치: 도메인 지식 활용")
    print()
    
    # 간단한 예제 데이터 생성
    np.random.seed(42)
    X_weight, y_weight = make_classification(n_samples=200, n_features=2, n_redundant=0,
                                           n_informative=2, n_clusters_per_class=1, 
                                           random_state=42)
    
    X_train_w, X_test_w, y_train_w, y_test_w = train_test_split(
        X_weight, y_weight, test_size=0.3, random_state=42
    )
    
    # 균등 vs 거리 가중치 비교
    weights_methods = ['uniform', 'distance']
    
    results_weights = {}
    
    for weight in weights_methods:
        knn = KNeighborsClassifier(n_neighbors=5, weights=weight)
        knn.fit(X_train_w, y_train_w)
        
        train_acc = knn.score(X_train_w, y_train_w)
        test_acc = knn.score(X_test_w, y_test_w)
        
        results_weights[weight] = {
            'model': knn,
            'train_acc': train_acc,
            'test_acc': test_acc
        }
        
        print(f"{weight} 가중치:")
        print(f"  훈련 정확도: {train_acc:.3f}")
        print(f"  테스트 정확도: {test_acc:.3f}")
    
    # 커스텀 가중치 함수
    def custom_weights(distances):
        """사용자 정의 가중치 함수"""
        # 거리가 0에 가까우면 매우 큰 가중치, 멀면 작은 가중치
        epsilon = 1e-8  # 0 나누기 방지
        return 1 / (distances + epsilon)**2
    
    # 사용자 정의 가중치로 직접 구현
    class CustomWeightedKNN:
        def __init__(self, k=5, weight_func=None):
            self.k = k
            self.weight_func = weight_func or (lambda d: np.ones_like(d))
        
        def fit(self, X, y):
            self.X_train = X
            self.y_train = y
            return self
        
        def predict(self, X):
            predictions = []
            
            for x in X:
                # 모든 훈련 데이터와의 거리 계산
                distances = np.sqrt(np.sum((self.X_train - x)**2, axis=1))
                
                # k개 최근접 이웃 찾기
                k_indices = np.argpartition(distances, self.k)[:self.k]
                k_distances = distances[k_indices]
                k_labels = self.y_train[k_indices]
                
                # 가중치 계산
                weights = self.weight_func(k_distances)
                
                # 가중 투표
                unique_labels = np.unique(k_labels)
                weighted_votes = {}
                
                for label in unique_labels:
                    mask = k_labels == label
                    weighted_votes[label] = np.sum(weights[mask])
                
                # 최대 가중치 클래스 선택
                predicted_label = max(weighted_votes.keys(), 
                                    key=lambda x: weighted_votes[x])
                predictions.append(predicted_label)
            
            return np.array(predictions)
    
    # 커스텀 모델 테스트
    custom_knn = CustomWeightedKNN(k=5, weight_func=custom_weights)
    custom_knn.fit(X_train_w, y_train_w)
    custom_pred = custom_knn.predict(X_test_w)
    custom_acc = accuracy_score(y_test_w, custom_pred)
    
    print(f"\\n사용자 정의 가중치 (1/거리²):")
    print(f"  테스트 정확도: {custom_acc:.3f}")
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('가중치 방법 비교', fontsize=16)
    
    # 성능 비교
    ax = axes[0, 0]
    methods = list(results_weights.keys()) + ['custom']
    train_scores = [results_weights[m]['train_acc'] for m in results_weights.keys()] + [None]
    test_scores = [results_weights[m]['test_acc'] for m in results_weights.keys()] + [custom_acc]
    
    x = np.arange(len(methods))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, [s if s is not None else 0 for s in train_scores], 
                  width, label='훈련', alpha=0.7)
    bars2 = ax.bar(x + width/2, test_scores, width, label='테스트', alpha=0.7)
    
    ax.set_xlabel('가중치 방법')
    ax.set_ylabel('정확도')
    ax.set_title('가중치 방법별 성능')
    ax.set_xticks(x)
    ax.set_xticklabels(['균등', '거리', '커스텀'])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 결정경계 비교
    for i, weight in enumerate(weights_methods):
        ax = axes[i//2 + int(i==1), 1]
        
        model = results_weights[weight]['model']
        
        # 격자 생성
        h = 0.02
        x_min, x_max = X_weight[:, 0].min() - 1, X_weight[:, 0].max() + 1
        y_min, y_max = X_weight[:, 1].min() - 1, X_weight[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                            np.arange(y_min, y_max, h))
        
        # 예측
        Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)
        
        # 결정경계 그리기
        ax.contourf(xx, yy, Z, alpha=0.3, cmap='viridis')
        
        # 데이터 포인트
        colors = ['red', 'blue']
        for j, color in enumerate(colors):
            mask = y_weight == j
            ax.scatter(X_weight[mask, 0], X_weight[mask, 1], 
                      c=color, label=f'클래스 {j}', alpha=0.7)
        
        ax.set_title(f'{weight} 가중치 결정경계')
        ax.set_xlabel('특성 1')
        ax.set_ylabel('특성 2')
        if i == 0:
            ax.legend()
        ax.grid(True, alpha=0.3)
    
    # 가중치 함수 시각화
    ax = axes[1, 0]
    distances = np.linspace(0.1, 5, 100)
    
    uniform_weights = np.ones_like(distances)
    distance_weights = 1 / distances
    custom_weight_values = custom_weights(distances)
    
    ax.plot(distances, uniform_weights, label='균등 가중치', linewidth=2)
    ax.plot(distances, distance_weights, label='거리 가중치 (1/d)', linewidth=2)
    ax.plot(distances, custom_weight_values, label='커스텀 가중치 (1/d²)', linewidth=2)
    
    ax.set_xlabel('거리')
    ax.set_ylabel('가중치')
    ax.set_title('거리에 따른 가중치 함수')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return results_weights, custom_acc

weight_results, custom_accuracy = demonstrate_weighted_knn()

# 5. 차원의 저주
print("\n5. 차원의 저주 (Curse of Dimensionality)")
print("=" * 50)

def demonstrate_curse_of_dimensionality():
    """차원의 저주 현상 시연"""
    
    print("차원의 저주란?")
    print("  - 차원이 증가함에 따라 데이터 간의 거리가 비슷해지는 현상")
    print("  - 고차원에서는 '가까운' 이웃과 '먼' 이웃의 구별이 어려워짐")
    print("  - k-NN의 성능이 급격히 저하됨")
    print()
    
    print("차원의 저주가 일어나는 이유:")
    print("  1. 고차원 공간의 부피 증가")
    print("  2. 데이터 밀도의 급격한 감소")
    print("  3. 거리의 집중 현상 (distance concentration)")
    print()
    
    # 차원별 거리 분포 실험
    np.random.seed(42)
    dimensions = [1, 2, 5, 10, 20, 50, 100]
    n_samples = 1000
    n_queries = 100
    
    distance_stats = []
    
    for dim in dimensions:
        # 랜덤 데이터 생성
        X = np.random.normal(0, 1, (n_samples, dim))
        queries = np.random.normal(0, 1, (n_queries, dim))
        
        # 각 쿼리 포인트에 대해 모든 점과의 거리 계산
        all_distances = []
        
        for query in queries:
            distances = np.sqrt(np.sum((X - query)**2, axis=1))
            all_distances.extend(distances)
        
        all_distances = np.array(all_distances)
        
        # 통계 계산
        mean_dist = np.mean(all_distances)
        std_dist = np.std(all_distances)
        min_dist = np.min(all_distances)
        max_dist = np.max(all_distances)
        
        # 상대적 표준편차 (variation coefficient)
        relative_std = std_dist / mean_dist if mean_dist > 0 else 0
        
        distance_stats.append({
            'dimension': dim,
            'mean': mean_dist,
            'std': std_dist,
            'min': min_dist,
            'max': max_dist,
            'relative_std': relative_std,
            'distances': all_distances
        })
        
        print(f"차원 {dim:3d}: 평균 거리 {mean_dist:.3f}, 상대 표준편차 {relative_std:.3f}")
    
    # 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('차원의 저주 분석', fontsize=16)
    
    # 차원별 평균 거리 변화
    ax = axes[0, 0]
    dims = [stat['dimension'] for stat in distance_stats]
    means = [stat['mean'] for stat in distance_stats]
    stds = [stat['std'] for stat in distance_stats]
    
    ax.plot(dims, means, 'o-', linewidth=2, markersize=6)
    ax.fill_between(dims, np.array(means) - np.array(stds), 
                   np.array(means) + np.array(stds), alpha=0.2)
    ax.set_xlabel('차원 수')
    ax.set_ylabel('평균 거리')
    ax.set_title('차원별 평균 거리 변화')
    ax.grid(True, alpha=0.3)
    
    # 상대적 표준편차 변화
    ax = axes[0, 1]
    relative_stds = [stat['relative_std'] for stat in distance_stats]
    ax.plot(dims, relative_stds, 's-', color='red', linewidth=2, markersize=6)
    ax.set_xlabel('차원 수')
    ax.set_ylabel('상대 표준편차')
    ax.set_title('거리 분산의 상대적 감소')
    ax.grid(True, alpha=0.3)
    
    # 거리 분포 히스토그램 (몇 개 차원)
    ax = axes[0, 2]
    selected_dims = [2, 10, 50]
    colors = ['blue', 'red', 'green']
    
    for i, dim in enumerate(selected_dims):
        stat = next(s for s in distance_stats if s['dimension'] == dim)
        ax.hist(stat['distances'], bins=50, alpha=0.6, color=colors[i], 
               label=f'{dim}차원', density=True)
    
    ax.set_xlabel('거리')
    ax.set_ylabel('밀도')
    ax.set_title('차원별 거리 분포')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # k-NN 성능 vs 차원
    ax = axes[1, 0]
    
    # 분류 문제에서 차원별 성능 테스트
    knn_performance = []
    
    for dim in [2, 5, 10, 20, 50]:  # 계산 시간 고려하여 일부만
        # 분류 데이터 생성
        X_cls, y_cls = make_classification(n_samples=500, n_features=dim, 
                                          n_informative=min(dim, 10),
                                          n_redundant=0, random_state=42)
        
        X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(
            X_cls, y_cls, test_size=0.3, random_state=42
        )
        
        # 스케일링
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_cls)
        X_test_scaled = scaler.transform(X_test_cls)
        
        # k-NN 성능
        knn = KNeighborsClassifier(n_neighbors=5)
        knn.fit(X_train_scaled, y_train_cls)
        accuracy = knn.score(X_test_scaled, y_test_cls)
        
        knn_performance.append(accuracy)
        print(f"  {dim}차원에서 k-NN 정확도: {accuracy:.3f}")
    
    test_dims = [2, 5, 10, 20, 50]
    ax.plot(test_dims, knn_performance, 'o-', linewidth=2, markersize=8, color='purple')
    ax.set_xlabel('차원 수')
    ax.set_ylabel('k-NN 정확도')
    ax.set_title('차원 증가에 따른 k-NN 성능')
    ax.grid(True, alpha=0.3)
    
    # 최근접 이웃과 최원점 이웃의 거리 비율
    ax = axes[1, 1]
    ratios = []
    
    for stat in distance_stats:
        if stat['dimension'] <= 50:  # 계산 시간 고려
            # 각 차원에서 거리 비율 계산
            distances = stat['distances']
            min_dist = np.min(distances)
            max_dist = np.max(distances)
            ratio = max_dist / min_dist if min_dist > 0 else float('inf')
            ratios.append(ratio)
        else:
            ratios.append(None)
    
    valid_dims = [d for d, r in zip(dims, ratios) if r is not None and r != float('inf')]
    valid_ratios = [r for r in ratios if r is not None and r != float('inf')]
    
    ax.plot(valid_dims, valid_ratios, '^-', color='orange', linewidth=2, markersize=6)
    ax.set_xlabel('차원 수')
    ax.set_ylabel('최대거리 / 최소거리')
    ax.set_title('최근접-최원접 이웃 거리 비율')
    ax.grid(True, alpha=0.3)
    
    # 해결 방법들 성능 비교
    ax = axes[1, 2]
    
    # 고차원 데이터 생성
    X_high, y_high = make_classification(n_samples=500, n_features=50,
                                        n_informative=10, n_redundant=5,
                                        random_state=42)
    
    X_train_high, X_test_high, y_train_high, y_test_high = train_test_split(
        X_high, y_high, test_size=0.3, random_state=42
    )
    
    solutions = {}
    
    # 1. 원본 데이터
    knn_orig = KNeighborsClassifier(n_neighbors=5)
    knn_orig.fit(X_train_high, y_train_high)
    solutions['원본'] = knn_orig.score(X_test_high, y_test_high)
    
    # 2. 표준화
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_high)
    X_test_scaled = scaler.transform(X_test_high)
    
    knn_scaled = KNeighborsClassifier(n_neighbors=5)
    knn_scaled.fit(X_train_scaled, y_train_high)
    solutions['표준화'] = knn_scaled.score(X_test_scaled, y_test_high)
    
    # 3. PCA 차원축소
    pca = PCA(n_components=10)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)
    
    knn_pca = KNeighborsClassifier(n_neighbors=5)
    knn_pca.fit(X_train_pca, y_train_high)
    solutions['PCA'] = knn_pca.score(X_test_pca, y_test_high)
    
    # 4. 특성 선택 (분산 기준)
    from sklearn.feature_selection import VarianceThreshold
    var_threshold = VarianceThreshold(threshold=0.1)
    X_train_var = var_threshold.fit_transform(X_train_scaled)
    X_test_var = var_threshold.transform(X_test_scaled)
    
    knn_var = KNeighborsClassifier(n_neighbors=5)
    knn_var.fit(X_train_var, y_train_high)
    solutions['특성선택'] = knn_var.score(X_test_var, y_test_high)
    
    # 결과 시각화
    methods = list(solutions.keys())
    scores = list(solutions.values())
    
    bars = ax.bar(methods, scores, alpha=0.7, color=['red', 'blue', 'green', 'orange'])
    ax.set_ylabel('정확도')
    ax.set_title('차원의 저주 해결 방법들')
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3)
    
    # 값 표시
    for bar, score in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
               f'{score:.3f}', ha='center', va='bottom')
    
    print(f"\\n차원의 저주 해결 방법 성능:")
    for method, score in solutions.items():
        print(f"  {method}: {score:.3f}")
    
    plt.tight_layout()
    plt.show()
    
    return distance_stats, solutions

curse_analysis, dimension_solutions = demonstrate_curse_of_dimensionality()

# 6. k-NN 최적화 기법
print("\n6. k-NN 최적화 기법")
print("=" * 50)

def demonstrate_knn_optimization():
    """k-NN 최적화 기법들"""
    
    print("k-NN의 계산 복잡도 문제:")
    print("  - 훈련: O(1) - lazy learning")
    print("  - 예측: O(n×d×k) - 모든 점과 거리 계산")
    print("  - 메모리: O(n×d) - 모든 훈련 데이터 저장")
    print()
    
    print("최적화 기법들:")
    optimization_techniques = {
        "KD-Tree": "k-차원 이진 트리로 공간 분할",
        "Ball Tree": "하이퍼스피어로 공간 분할",
        "LSH": "Locality Sensitive Hashing",
        "Approximate NN": "근사 최근접 이웃 탐색",
        "Distance Caching": "거리 계산 결과 캐싱",
        "Dimensionality Reduction": "차원 축소"
    }
    
    for technique, description in optimization_techniques.items():
        print(f"  {technique}: {description}")
    print()
    
    # 알고리즘별 성능 비교
    digits = load_digits()
    X_digits, y_digits = digits.data, digits.target
    
    # 데이터 크기 줄이기 (시연을 위해)
    X_sample = X_digits[:1000]
    y_sample = y_digits[:1000]
    
    X_train_opt, X_test_opt, y_train_opt, y_test_opt = train_test_split(
        X_sample, y_sample, test_size=0.3, random_state=42
    )
    
    # 다양한 알고리즘으로 k-NN 테스트
    algorithms = ['auto', 'ball_tree', 'kd_tree', 'brute']
    algorithm_results = {}
    
    import time
    
    for algorithm in algorithms:
        print(f"{algorithm} 알고리즘 테스트:")
        
        start_time = time.time()
        
        knn = KNeighborsClassifier(n_neighbors=5, algorithm=algorithm)
        knn.fit(X_train_opt, y_train_opt)
        
        fit_time = time.time() - start_time
        
        start_time = time.time()
        accuracy = knn.score(X_test_opt, y_test_opt)
        predict_time = time.time() - start_time
        
        algorithm_results[algorithm] = {
            'accuracy': accuracy,
            'fit_time': fit_time,
            'predict_time': predict_time
        }
        
        print(f"  정확도: {accuracy:.3f}")
        print(f"  훈련 시간: {fit_time:.4f}초")
        print(f"  예측 시간: {predict_time:.4f}초")
        print()
    
    # 결과 시각화
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('k-NN 최적화 기법 비교', fontsize=16)
    
    # 정확도 비교
    ax = axes[0, 0]
    algorithms_list = list(algorithm_results.keys())
    accuracies = [algorithm_results[alg]['accuracy'] for alg in algorithms_list]
    
    bars = ax.bar(algorithms_list, accuracies, alpha=0.7)
    ax.set_ylabel('정확도')
    ax.set_title('알고리즘별 정확도')
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3)
    
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
               f'{acc:.3f}', ha='center', va='bottom')
    
    # 예측 시간 비교
    ax = axes[0, 1]
    predict_times = [algorithm_results[alg]['predict_time'] for alg in algorithms_list]
    
    bars = ax.bar(algorithms_list, predict_times, alpha=0.7, color='orange')
    ax.set_ylabel('예측 시간 (초)')
    ax.set_title('알고리즘별 예측 시간')
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3)
    
    for bar, time_val in zip(bars, predict_times):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(predict_times)*0.02,
               f'{time_val:.4f}', ha='center', va='bottom')
    
    # 데이터 크기별 성능 (brute force vs tree algorithms)
    ax = axes[1, 0]
    
    sample_sizes = [100, 200, 500, 1000]
    brute_times = []
    tree_times = []
    
    for size in sample_sizes:
        X_size = X_sample[:size]
        y_size = y_sample[:size]
        
        X_train_size, X_test_size, y_train_size, y_test_size = train_test_split(
            X_size, y_size, test_size=0.3, random_state=42
        )
        
        # Brute force
        start_time = time.time()
        knn_brute = KNeighborsClassifier(n_neighbors=5, algorithm='brute')
        knn_brute.fit(X_train_size, y_train_size)
        knn_brute.predict(X_test_size)
        brute_time = time.time() - start_time
        brute_times.append(brute_time)
        
        # Ball tree
        start_time = time.time()
        knn_tree = KNeighborsClassifier(n_neighbors=5, algorithm='ball_tree')
        knn_tree.fit(X_train_size, y_train_size)
        knn_tree.predict(X_test_size)
        tree_time = time.time() - start_time
        tree_times.append(tree_time)
    
    ax.plot(sample_sizes, brute_times, 'o-', label='Brute Force', linewidth=2)
    ax.plot(sample_sizes, tree_times, 's-', label='Ball Tree', linewidth=2)
    ax.set_xlabel('데이터 크기')
    ax.set_ylabel('전체 시간 (초)')
    ax.set_title('데이터 크기별 성능')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # k값별 시간 복잡도
    ax = axes[1, 1]
    
    k_values_opt = [1, 3, 5, 10, 20, 50]
    k_times = []
    
    for k in k_values_opt:
        start_time = time.time()
        knn_k = KNeighborsClassifier(n_neighbors=k, algorithm='auto')
        knn_k.fit(X_train_opt, y_train_opt)
        knn_k.predict(X_test_opt)
        k_time = time.time() - start_time
        k_times.append(k_time)
    
    ax.plot(k_values_opt, k_times, 'd-', color='purple', linewidth=2, markersize=8)
    ax.set_xlabel('k 값')
    ax.set_ylabel('시간 (초)')
    ax.set_title('k값에 따른 계산 시간')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 메모리 사용량 분석
    print("메모리 최적화 전략:")
    print("  1. 데이터 압축: 부동소수점 정밀도 줄이기")
    print("  2. 특성 선택: 중요한 특성만 사용")
    print("  3. 샘플링: 대표적인 샘플만 유지")
    print("  4. 인덱싱: 효율적인 자료구조 사용")
    
    return algorithm_results

optimization_results = demonstrate_knn_optimization()

# 7. 실습 프로젝트: 손글씨 숫자 인식
print("\n7. 실습 프로젝트: 손글씨 숫자 인식")
print("=" * 50)

class HandwrittenDigitRecognition:
    """손글씨 숫자 인식 프로젝트"""
    
    def __init__(self):
        # digits 데이터셋 로드
        self.digits = load_digits()
        self.X = self.digits.data
        self.y = self.digits.target
        
        print("손글씨 숫자 인식 데이터:")
        print(f"  총 샘플 수: {len(self.X)}")
        print(f"  특성 수: {self.X.shape[1]} (8x8 픽셀)")
        print(f"  클래스 수: {len(np.unique(self.y))} (0-9 숫자)")
    
    def exploratory_analysis(self):
        """탐색적 데이터 분석"""
        print("\\n1. 탐색적 데이터 분석")
        print("-" * 30)
        
        # 클래스 분포
        class_counts = np.bincount(self.y)
        print("\\n클래스별 샘플 수:")
        for i, count in enumerate(class_counts):
            print(f"  숫자 {i}: {count}개")
        
        # 시각화
        fig, axes = plt.subplots(3, 4, figsize=(16, 12))
        fig.suptitle('손글씨 숫자 인식 - 탐색적 분석', fontsize=16)
        
        # 각 숫자별 샘플 이미지 (첫 번째 예시)
        for i in range(10):
            row, col = i // 4, i % 4
            if row < 3:
                ax = axes[row, col]
                
                # 해당 숫자의 첫 번째 샘플 찾기
                first_idx = np.where(self.y == i)[0][0]
                image = self.X[first_idx].reshape(8, 8)
                
                ax.imshow(image, cmap='gray')
                ax.set_title(f'숫자 {i}')
                ax.axis('off')
        
        # 클래스 분포 막대 그래프
        if len(axes) > 2 and len(axes[2]) > 2:
            ax = axes[2, 2]
            ax.bar(range(10), class_counts, alpha=0.7)
            ax.set_xlabel('숫자')
            ax.set_ylabel('샘플 수')
            ax.set_title('클래스 분포')
            ax.grid(True, alpha=0.3)
        
        # 빈 subplot 제거
        if len(axes) > 2 and len(axes[2]) > 3:
            axes[2, 3].remove()
        
        plt.tight_layout()
        plt.show()
        
        # 픽셀 강도 분석
        print("\\n픽셀 강도 분석:")
        pixel_means = np.mean(self.X, axis=0)
        pixel_stds = np.std(self.X, axis=0)
        
        print(f"  평균 픽셀 강도: {np.mean(pixel_means):.2f}")
        print(f"  픽셀 강도 표준편차: {np.mean(pixel_stds):.2f}")
        
        # 평균 이미지 시각화
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 3, 1)
        plt.imshow(pixel_means.reshape(8, 8), cmap='gray')
        plt.title('전체 평균 이미지')
        plt.axis('off')
        
        plt.subplot(1, 3, 2)
        plt.imshow(pixel_stds.reshape(8, 8), cmap='viridis')
        plt.title('픽셀별 표준편차')
        plt.axis('off')
        
        # 몇 개 숫자의 평균 이미지
        plt.subplot(1, 3, 3)
        digit_5_indices = np.where(self.y == 5)[0]
        digit_5_mean = np.mean(self.X[digit_5_indices], axis=0)
        plt.imshow(digit_5_mean.reshape(8, 8), cmap='gray')
        plt.title('숫자 5의 평균 이미지')
        plt.axis('off')
        
        plt.tight_layout()
        plt.show()
        
        return pixel_means, pixel_stds
    
    def data_preprocessing(self):
        """데이터 전처리"""
        print("\\n2. 데이터 전처리")
        print("-" * 30)
        
        # 데이터 분할
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42, stratify=self.y
        )
        
        print(f"훈련 세트: {X_train.shape}")
        print(f"테스트 세트: {X_test.shape}")
        
        # 스케일링 방법 비교
        scalers = {
            '원본': None,
            'StandardScaler': StandardScaler(),
            'MinMaxScaler': MinMaxScaler()
        }
        
        scaled_data = {}
        
        for name, scaler in scalers.items():
            if scaler is None:
                X_train_scaled = X_train
                X_test_scaled = X_test
            else:
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)
            
            scaled_data[name] = (X_train_scaled, X_test_scaled)
            
            # 스케일링 효과 확인
            print(f"\\n{name}:")
            print(f"  훈련 데이터 범위: [{X_train_scaled.min():.3f}, {X_train_scaled.max():.3f}]")
            print(f"  평균: {X_train_scaled.mean():.3f}, 표준편차: {X_train_scaled.std():.3f}")
        
        return X_train, X_test, y_train, y_test, scaled_data
    
    def model_comparison(self, X_train, X_test, y_train, y_test, scaled_data):
        """다양한 k-NN 모델 비교"""
        print("\\n3. k-NN 모델 비교")
        print("-" * 30)
        
        # 테스트할 모델들
        models = {
            'k=1': KNeighborsClassifier(n_neighbors=1),
            'k=3': KNeighborsClassifier(n_neighbors=3),
            'k=5': KNeighborsClassifier(n_neighbors=5),
            'k=7': KNeighborsClassifier(n_neighbors=7),
            'k=5,가중치': KNeighborsClassifier(n_neighbors=5, weights='distance'),
            'k=5,맨하탄': KNeighborsClassifier(n_neighbors=5, metric='manhattan'),
        }
        
        results = {}
        
        # StandardScaler 사용
        X_train_scaled, X_test_scaled = scaled_data['StandardScaler']
        
        print("모델별 성능 (StandardScaler 사용):")
        
        for name, model in models.items():
            # 교차검증
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
            
            # 테스트 성능
            model.fit(X_train_scaled, y_train)
            test_accuracy = model.score(X_test_scaled, y_test)
            
            results[name] = {
                'model': model,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'test_accuracy': test_accuracy
            }
            
            print(f"  {name}:")
            print(f"    교차검증: {cv_scores.mean():.3f} (±{cv_scores.std():.3f})")
            print(f"    테스트 정확도: {test_accuracy:.3f}")
        
        # 스케일링 방법 비교
        print("\\n스케일링 방법별 성능 (k=5):")
        scaling_results = {}
        
        for scale_name, (X_train_sc, X_test_sc) in scaled_data.items():
            knn = KNeighborsClassifier(n_neighbors=5)
            knn.fit(X_train_sc, y_train)
            accuracy = knn.score(X_test_sc, y_test)
            
            scaling_results[scale_name] = accuracy
            print(f"  {scale_name}: {accuracy:.3f}")
        
        return results, scaling_results
    
    def optimal_k_analysis(self, X_train_scaled, y_train):
        """최적 k값 분석"""
        print("\\n4. 최적 k값 분석")
        print("-" * 30)
        
        k_range = range(1, 21)
        cv_scores_mean = []
        cv_scores_std = []
        
        for k in k_range:
            knn = KNeighborsClassifier(n_neighbors=k)
            cv_scores = cross_val_score(knn, X_train_scaled, y_train, cv=5)
            cv_scores_mean.append(cv_scores.mean())
            cv_scores_std.append(cv_scores.std())
        
        # 최적 k 찾기
        best_k = k_range[np.argmax(cv_scores_mean)]
        best_score = max(cv_scores_mean)
        
        print(f"최적 k값: {best_k}")
        print(f"최고 교차검증 점수: {best_score:.3f}")
        
        # 시각화
        plt.figure(figsize=(12, 8))
        
        plt.subplot(2, 2, 1)
        plt.plot(k_range, cv_scores_mean, 'o-', linewidth=2, markersize=6)
        plt.fill_between(k_range, 
                        np.array(cv_scores_mean) - np.array(cv_scores_std),
                        np.array(cv_scores_mean) + np.array(cv_scores_std),
                        alpha=0.2)
        plt.axvline(x=best_k, color='red', linestyle='--', alpha=0.7,
                   label=f'최적 k={best_k}')
        plt.xlabel('k 값')
        plt.ylabel('교차검증 정확도')
        plt.title('k값에 따른 성능 변화')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        return best_k, cv_scores_mean
    
    def confusion_matrix_analysis(self, best_model, X_test_scaled, y_test):
        """혼동행렬 분석"""
        print("\\n5. 혼동행렬 분석")
        print("-" * 30)
        
        # 예측
        y_pred = best_model.predict(X_test_scaled)
        
        # 혼동행렬
        cm = confusion_matrix(y_test, y_pred)
        
        # 분류 리포트
        report = classification_report(y_test, y_pred)
        print("분류 리포트:")
        print(report)
        
        # 혼동행렬 시각화
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=range(10), yticklabels=range(10))
        plt.title('혼동행렬')
        plt.xlabel('예측')
        plt.ylabel('실제')
        plt.show()
        
        # 가장 많이 혼동되는 숫자 쌍 찾기
        confusion_pairs = []
        for i in range(10):
            for j in range(10):
                if i != j and cm[i, j] > 0:
                    confusion_pairs.append((i, j, cm[i, j]))
        
        # 혼동 횟수 순으로 정렬
        confusion_pairs.sort(key=lambda x: x[2], reverse=True)
        
        print("\\n가장 많이 혼동되는 숫자 쌍 (상위 5개):")
        for i, (actual, predicted, count) in enumerate(confusion_pairs[:5]):
            print(f"  {i+1}. {actual} → {predicted}: {count}회")
        
        return cm, confusion_pairs
    
    def error_analysis(self, best_model, X_test_scaled, y_test):
        """오분류 분석"""
        print("\\n6. 오분류 분석")
        print("-" * 30)
        
        # 예측
        y_pred = best_model.predict(X_test_scaled)
        
        # 오분류된 샘플 찾기
        misclassified = np.where(y_test != y_pred)[0]
        
        print(f"총 오분류 샘플: {len(misclassified)}개")
        
        # 몇 개 오분류 사례 시각화
        if len(misclassified) > 0:
            fig, axes = plt.subplots(2, 5, figsize=(15, 6))
            fig.suptitle('오분류 사례들', fontsize=16)
            
            for i, idx in enumerate(misclassified[:10]):
                row, col = i // 5, i % 5
                ax = axes[row, col]
                
                # 원본 테스트 세트에서 인덱스 찾기
                actual_idx = np.where(self.X == X_test_scaled[idx])[0]
                if len(actual_idx) == 0:
                    # 스케일링된 데이터를 역변환하여 시각화
                    # 여기서는 단순화를 위해 테스트 세트의 인덱스 사용
                    test_indices = np.arange(len(self.X))[-len(X_test_scaled):]
                    original_idx = test_indices[idx]
                else:
                    original_idx = actual_idx[0]
                
                if original_idx < len(self.X):
                    image = self.X[original_idx].reshape(8, 8)
                    ax.imshow(image, cmap='gray')
                    ax.set_title(f'실제: {y_test[idx]}, 예측: {y_pred[idx]}')
                    ax.axis('off')
                else:
                    ax.remove()
            
            plt.tight_layout()
            plt.show()
        
        return misclassified
    
    def run_project(self):
        """전체 프로젝트 실행"""
        print("손글씨 숫자 인식 k-NN 프로젝트")
        print("=" * 50)
        
        # 1. 탐색적 분석
        pixel_stats = self.exploratory_analysis()
        
        # 2. 데이터 전처리
        X_train, X_test, y_train, y_test, scaled_data = self.data_preprocessing()
        
        # 3. 모델 비교
        model_results, scaling_results = self.model_comparison(
            X_train, X_test, y_train, y_test, scaled_data
        )
        
        # 4. 최적 k값 분석
        X_train_scaled, X_test_scaled = scaled_data['StandardScaler']
        best_k, k_scores = self.optimal_k_analysis(X_train_scaled, y_train)
        
        # 5. 최종 모델 훈련
        final_model = KNeighborsClassifier(n_neighbors=best_k)
        final_model.fit(X_train_scaled, y_train)
        
        final_accuracy = final_model.score(X_test_scaled, y_test)
        print(f"\\n최종 모델 성능: {final_accuracy:.3f}")
        
        # 6. 혼동행렬 분석
        cm, confusion_pairs = self.confusion_matrix_analysis(
            final_model, X_test_scaled, y_test
        )
        
        # 7. 오분류 분석
        misclassified = self.error_analysis(final_model, X_test_scaled, y_test)
        
        return final_model, final_accuracy, cm

# 프로젝트 실행
digit_project = HandwrittenDigitRecognition()
final_model, final_acc, confusion_matrix_result = digit_project.run_project()

# 8. k-NN의 장단점과 활용 분야
print("\n8. k-NN의 장단점과 활용 분야")
print("=" * 50)

def analyze_knn_pros_cons():
    """k-NN의 장단점 분석"""
    
    print("k-NN의 장점:")
    advantages = [
        "이해하기 쉽고 직관적",
        "구현이 간단",
        "훈련 시간이 매우 빠름 (lazy learning)",
        "새로운 데이터 추가가 쉬움",
        "비선형 결정경계 생성 가능",
        "분류와 회귀 모두 지원",
        "파라미터 수가 적음 (주로 k만)"
    ]
    
    for i, advantage in enumerate(advantages, 1):
        print(f"  {i}. {advantage}")
    
    print("\\nk-NN의 단점:")
    disadvantages = [
        "예측 시간이 오래 걸림",
        "메모리 사용량이 큼",
        "차원의 저주에 민감",
        "노이즈에 민감",
        "불균형 데이터에 취약",
        "특성 스케일링에 의존적",
        "최적 k 선택이 어려움"
    ]
    
    for i, disadvantage in enumerate(disadvantages, 1):
        print(f"  {i}. {disadvantage}")
    
    print("\\nk-NN의 주요 활용 분야:")
    applications = {
        "추천 시스템": "유사한 사용자/아이템 찾기",
        "이미지 분류": "유사한 이미지 패턴 인식",
        "텍스트 분류": "유사한 문서 분류",
        "이상 탐지": "정상 패턴과 다른 데이터 탐지",
        "협업 필터링": "유사한 선호도를 가진 사용자 그룹핑",
        "패턴 인식": "필기체 인식, 음성 인식",
        "생물정보학": "DNA 서열 분석, 단백질 구조 예측"
    }
    
    for application, description in applications.items():
        print(f"  {application}: {description}")
    
    print("\\nk-NN 개선 방향:")
    improvements = [
        "효율적인 인덱싱 구조 (KD-tree, Ball tree)",
        "근사 최근접 이웃 탐색",
        "차원 축소와 특성 선택",
        "앙상블 방법과 결합",
        "적응적 k 값 선택",
        "로컬 가중치 학습",
        "거리 함수 학습"
    ]
    
    for i, improvement in enumerate(improvements, 1):
        print(f"  {i}. {improvement}")

analyze_knn_pros_cons()

# 9. 학습 요약 및 다음 단계
print("\n9. 학습 요약 및 다음 단계")
print("=" * 50)

summary_topics = [
    "k-NN의 기본 원리와 lazy learning 개념",
    "다양한 거리 함수와 그 특성",
    "k 값 선택의 영향과 최적화 방법",
    "가중치 방법 (균등, 거리, 사용자 정의)",
    "차원의 저주 현상과 해결 방법",
    "k-NN 최적화 기법 (KD-tree, Ball tree 등)",
    "손글씨 숫자 인식 실습 프로젝트",
    "k-NN의 장단점과 실제 활용 분야"
]

print("6주차 학습 내용 요약:")
for i, topic in enumerate(summary_topics, 1):
    print(f"{i}. {topic}")

print("\\n핵심 개념 정리:")
key_concepts = {
    "Instance-based Learning": "인스턴스를 저장하고 유사도로 예측",
    "Lazy Learning": "훈련 시점에 모델을 만들지 않고 예측 시점에 계산",
    "Distance Function": "데이터 포인트 간 유사도를 측정하는 함수",
    "Curse of Dimensionality": "고차원에서 거리의 의미가 희석되는 현상",
    "k Selection": "편향-분산 트레이드오프를 고려한 k값 선택"
}

for concept, definition in key_concepts.items():
    print(f"  {concept}: {definition}")

print("\\n거리 함수 선택 가이드:")
distance_guide = {
    "유클리드": "일반적인 경우, 연속형 데이터",
    "맨하탄": "노이즈가 많은 데이터, 고차원",
    "민코프스키": "데이터 특성에 따른 p값 조정",
    "코사인": "텍스트 데이터, 방향이 중요한 경우",
    "해밍": "범주형 데이터, 이진 데이터"
}

for distance, usage in distance_guide.items():
    print(f"  {distance}: {usage}")

print("\\nk값 선택 전략:")
k_strategies = [
    "홀수 선택 (동점 방지)",
    "√n 규칙 (n은 훈련 샘플 수)",
    "교차검증으로 최적값 탐색",
    "작은 k: 복잡한 결정경계, 노이즈 민감",
    "큰 k: 평활한 결정경계, 과소적합 위험"
]

for i, strategy in enumerate(k_strategies, 1):
    print(f"  {i}. {strategy}")

print("\\n성능 최적화 방법:")
optimization_methods = [
    "특성 스케일링 (StandardScaler, MinMaxScaler)",
    "차원 축소 (PCA, 특성 선택)",
    "효율적인 알고리즘 (Ball Tree, KD Tree)",
    "근사 알고리즘 (LSH, 인덱싱)",
    "메모리 최적화 (데이터 압축, 샘플링)"
]

for i, method in enumerate(optimization_methods, 1):
    print(f"  {i}. {method}")

print("\\n다음 단계 학습 방향:")
next_directions = [
    "앙상블 방법 (Random Forest, Boosting)",
    "SVM과 커널 방법",
    "클러스터링 알고리즘",
    "차원 축소 기법 심화",
    "신경망과 딥러닝 기초"
]

for i, direction in enumerate(next_directions, 1):
    print(f"  {i}. {direction}")

print("\\n추천 실습 과제:")
homework_tasks = [
    "다른 데이터셋으로 k-NN 성능 비교",
    "사용자 정의 거리 함수 구현",
    "차원의 저주 해결 방법 실험",
    "추천 시스템 간단 구현"
]

for i, task in enumerate(homework_tasks, 1):
    print(f"  {i}. {task}")

<function_calls>
<invoke name="TodoWrite">
<parameter name="todos">[{"content": "6\uc8fc\ucc28: k-\ucd5c\uadfc\uc811 \uc774\uc6c3 \ud559\uc2b5", "status": "completed"}]