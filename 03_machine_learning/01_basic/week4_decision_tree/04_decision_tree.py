"""
머신러닝 기초 - 4주차: 의사결정트리 (Decision Tree)
===================================================

의사결정트리는 if-else 규칙을 트리 구조로 표현하여 분류와 회귀를 수행하는 
직관적이고 해석하기 쉬운 머신러닝 알고리즘입니다.

주요 학습 내용:
1. 정보 획득과 지니 불순도
2. 트리 구축 알고리즘 (ID3, C4.5, CART)
3. 가지치기와 과적합 방지
4. 범주형/연속형 변수 처리
5. 특성 중요도와 트리 해석

필요한 라이브러리:
pip install scikit-learn pandas numpy matplotlib seaborn graphviz
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris, load_wine, make_classification
from sklearn.model_selection import train_test_split, cross_val_score, validation_curve
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("머신러닝 기초 - 4주차: 의사결정트리")
print("=" * 60)

# 1. 정보 획득과 엔트로피
print("\n1. 정보 획득과 엔트로피")
print("=" * 50)

def demonstrate_entropy_and_information_gain():
    """엔트로피와 정보 획득 시연"""
    
    print("정보 이론의 기본 개념:")
    print("  엔트로피 (Entropy): 불확실성의 척도")
    print("  H(S) = -Σ p_i × log₂(p_i)")
    print("  여기서 p_i는 클래스 i의 확률")
    print()
    print("  정보 획득 (Information Gain):")
    print("  IG(S, A) = H(S) - Σ (|S_v|/|S|) × H(S_v)")
    print("  여기서 S_v는 속성 A의 값 v를 가진 부분집합")
    print()
    
    def entropy(y):
        """엔트로피 계산"""
        if len(y) == 0:
            return 0
        
        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)
        
        # log2(0) 방지
        probabilities = probabilities[probabilities > 0]
        
        return -np.sum(probabilities * np.log2(probabilities))
    
    def information_gain(y, X_column):
        """정보 획득 계산"""
        parent_entropy = entropy(y)
        
        # 특성값별로 분할
        unique_values = np.unique(X_column)
        weighted_entropy = 0
        
        for value in unique_values:
            subset_indices = X_column == value
            subset_y = y[subset_indices]
            weight = len(subset_y) / len(y)
            weighted_entropy += weight * entropy(subset_y)
        
        return parent_entropy - weighted_entropy
    
    # 예제 데이터셋 생성
    data_example = {
        '날씨': ['맑음', '맑음', '흐림', '비', '비', '비', '흐림', '맑음', '맑음', '비', '맑음', '흐림', '흐림', '비'],
        '온도': ['뜨거움', '뜨거움', '뜨거움', '보통', '시원함', '시원함', '시원함', '보통', '시원함', '보통', '보통', '보통', '뜨거움', '보통'],
        '습도': ['높음', '높음', '높음', '높음', '보통', '보통', '보통', '높음', '보통', '보통', '보통', '높음', '보통', '높음'],
        '바람': ['약함', '강함', '약함', '약함', '약함', '강함', '강함', '약함', '약함', '약함', '강함', '강함', '약함', '강함'],
        '테니스': ['아니오', '아니오', '예', '예', '예', '아니오', '예', '아니오', '예', '예', '예', '예', '예', '아니오']
    }
    
    df_example = pd.DataFrame(data_example)
    
    print("예제 데이터셋 (테니스 치기 결정):")
    print(df_example.head(10))
    print()
    
    # 타겟 인코딩
    le_target = LabelEncoder()
    y_encoded = le_target.fit_transform(df_example['테니스'])
    
    # 초기 엔트로피 계산
    initial_entropy = entropy(y_encoded)
    print(f"초기 엔트로피: {initial_entropy:.3f}")
    
    # 각 특성별 정보 획득 계산
    features = ['날씨', '온도', '습도', '바람']
    information_gains = {}
    
    for feature in features:
        # 특성 인코딩
        le_feature = LabelEncoder()
        X_encoded = le_feature.fit_transform(df_example[feature])
        
        # 정보 획득 계산
        ig = information_gain(y_encoded, X_encoded)
        information_gains[feature] = ig
        
        print(f"{feature}의 정보 획득: {ig:.3f}")
        
        # 각 값별 엔트로피 계산
        print(f"  {feature} 값별 엔트로피:")
        unique_values = df_example[feature].unique()
        for value in unique_values:
            subset_indices = df_example[feature] == value
            subset_y = y_encoded[subset_indices]
            subset_entropy = entropy(subset_y)
            subset_size = len(subset_y)
            print(f"    {value}: {subset_entropy:.3f} (샘플 {subset_size}개)")
        print()
    
    # 정보 획득 시각화
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    features_sorted = sorted(information_gains.items(), key=lambda x: x[1], reverse=True)
    features_names = [item[0] for item in features_sorted]
    ig_values = [item[1] for item in features_sorted]
    
    bars = plt.bar(features_names, ig_values, alpha=0.7, color='skyblue')
    plt.ylabel('정보 획득')
    plt.title('특성별 정보 획득')
    plt.xticks(rotation=45)
    
    # 값 표시
    for bar, value in zip(bars, ig_values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{value:.3f}', ha='center', va='bottom')
    
    plt.grid(True, alpha=0.3)
    
    # 엔트로피 변화 시각화
    plt.subplot(2, 2, 2)
    
    # 가장 좋은 특성으로 분할 후 엔트로피 계산
    best_feature = max(information_gains.keys(), key=lambda x: information_gains[x])
    print(f"최고 정보 획득 특성: {best_feature} ({information_gains[best_feature]:.3f})")
    
    # 분할 전후 엔트로피 비교
    entropies = [initial_entropy]
    labels = ['분할 전']
    
    le_best = LabelEncoder()
    X_best_encoded = le_best.fit_transform(df_example[best_feature])
    
    for value in np.unique(X_best_encoded):
        subset_indices = X_best_encoded == value
        subset_y = y_encoded[subset_indices]
        subset_entropy = entropy(subset_y)
        entropies.append(subset_entropy)
        
        original_value = le_best.inverse_transform([value])[0]
        labels.append(f'{best_feature}={original_value}')
    
    bars = plt.bar(labels, entropies, alpha=0.7, color='lightgreen')
    plt.ylabel('엔트로피')
    plt.title(f'엔트로피 변화 ({best_feature} 기준 분할)')
    plt.xticks(rotation=45)
    
    for bar, value in zip(bars, entropies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.3f}', ha='center', va='bottom')
    
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return information_gains, best_feature

info_gains, best_split_feature = demonstrate_entropy_and_information_gain()

# 2. 지니 불순도
print("\n2. 지니 불순도 (Gini Impurity)")
print("=" * 50)

def demonstrate_gini_impurity():
    """지니 불순도 시연"""
    
    print("지니 불순도:")
    print("  Gini(S) = 1 - Σ p_i²")
    print("  여기서 p_i는 클래스 i의 확률")
    print()
    print("  특징:")
    print("    - 범위: 0 ~ 0.5 (이진 분류), 0 ~ (1-1/K) (K-클래스)")
    print("    - 0에 가까울수록 순수함")
    print("    - 엔트로피보다 계산이 빠름")
    print("    - CART 알고리즘에서 주로 사용")
    print()
    
    def gini_impurity(y):
        """지니 불순도 계산"""
        if len(y) == 0:
            return 0
        
        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)
        
        return 1 - np.sum(probabilities ** 2)
    
    def gini_gain(y, X_column):
        """지니 기반 정보 획득 계산"""
        parent_gini = gini_impurity(y)
        
        unique_values = np.unique(X_column)
        weighted_gini = 0
        
        for value in unique_values:
            subset_indices = X_column == value
            subset_y = y[subset_indices]
            weight = len(subset_y) / len(y)
            weighted_gini += weight * gini_impurity(subset_y)
        
        return parent_gini - weighted_gini
    
    # 엔트로피 vs 지니 불순도 비교
    print("엔트로피 vs 지니 불순도 비교 (이진 분류):")
    
    # 다양한 클래스 분포에서 불순도 계산
    p1_values = np.linspace(0, 1, 101)  # 클래스 1의 확률
    entropy_values = []
    gini_values = []
    
    for p1 in p1_values:
        p0 = 1 - p1
        
        # 엔트로피 계산
        if p1 == 0 or p1 == 1:
            entropy_val = 0
        else:
            entropy_val = -p0 * np.log2(p0) - p1 * np.log2(p1)
        
        # 지니 불순도 계산
        gini_val = 1 - (p0**2 + p1**2)
        
        entropy_values.append(entropy_val)
        gini_values.append(gini_val)
    
    plt.figure(figsize=(15, 10))
    
    # 불순도 함수 비교
    plt.subplot(2, 3, 1)
    plt.plot(p1_values, entropy_values, 'b-', linewidth=2, label='엔트로피')
    plt.plot(p1_values, gini_values, 'r-', linewidth=2, label='지니 불순도')
    plt.xlabel('클래스 1의 확률')
    plt.ylabel('불순도')
    plt.title('불순도 함수 비교')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 차이 분석
    plt.subplot(2, 3, 2)
    difference = np.array(entropy_values) - np.array(gini_values)
    plt.plot(p1_values, difference, 'g-', linewidth=2)
    plt.xlabel('클래스 1의 확률')
    plt.ylabel('엔트로피 - 지니')
    plt.title('엔트로피와 지니 불순도의 차이')
    plt.grid(True, alpha=0.3)
    
    # 실제 데이터에서 비교
    iris = load_iris()
    X, y = iris.data, iris.target
    
    # 각 특성별로 엔트로피와 지니 기반 정보 획득 비교
    feature_comparison = {}
    
    for i, feature_name in enumerate(iris.feature_names):
        X_feature = X[:, i]
        
        # 연속형 변수를 범주형으로 변환 (10개 구간)
        X_binned = pd.cut(X_feature, bins=10, labels=False)
        
        # 엔트로피 기반 정보 획득
        entropy_ig = information_gain(y, X_binned)
        
        # 지니 기반 정보 획득
        gini_ig = gini_gain(y, X_binned)
        
        feature_comparison[feature_name] = {
            'entropy_ig': entropy_ig,
            'gini_ig': gini_ig
        }
        
        print(f"{feature_name}:")
        print(f"  엔트로피 기반 IG: {entropy_ig:.4f}")
        print(f"  지니 기반 IG: {gini_ig:.4f}")
        print(f"  차이: {abs(entropy_ig - gini_ig):.4f}")
    
    # 정보 획득 비교 차트
    plt.subplot(2, 3, 3)
    features = list(feature_comparison.keys())
    entropy_igs = [feature_comparison[f]['entropy_ig'] for f in features]
    gini_igs = [feature_comparison[f]['gini_ig'] for f in features]
    
    x = np.arange(len(features))
    width = 0.35
    
    plt.bar(x - width/2, entropy_igs, width, label='엔트로피 기반', alpha=0.7)
    plt.bar(x + width/2, gini_igs, width, label='지니 기반', alpha=0.7)
    plt.xlabel('특성')
    plt.ylabel('정보 획득')
    plt.title('특성별 정보 획득 비교')
    plt.xticks(x, [f.split()[0] for f in features], rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 불순도 감소 시각화 (트리의 첫 번째 분할)
    plt.subplot(2, 3, 4)
    
    # 가장 좋은 분할 찾기
    best_feature_idx = np.argmax(entropy_igs)
    best_feature_name = features[best_feature_idx]
    best_X_feature = X[:, best_feature_idx]
    
    # 최적 임계값 찾기
    thresholds = np.unique(best_X_feature)
    best_ig = -1
    best_threshold = None
    
    for threshold in thresholds[:-1]:  # 마지막 값 제외
        left_indices = best_X_feature <= threshold
        right_indices = best_X_feature > threshold
        
        if np.sum(left_indices) == 0 or np.sum(right_indices) == 0:
            continue
        
        left_entropy = entropy(y[left_indices])
        right_entropy = entropy(y[right_indices])
        
        weighted_entropy = (np.sum(left_indices) * left_entropy + 
                           np.sum(right_indices) * right_entropy) / len(y)
        
        ig = entropy(y) - weighted_entropy
        
        if ig > best_ig:
            best_ig = ig
            best_threshold = threshold
    
    # 최적 분할 시각화
    left_indices = best_X_feature <= best_threshold
    right_indices = best_X_feature > best_threshold
    
    left_counts = np.bincount(y[left_indices], minlength=3)
    right_counts = np.bincount(y[right_indices], minlength=3)
    
    class_names = iris.target_names
    x_pos = np.arange(len(class_names))
    
    plt.bar(x_pos - 0.2, left_counts, 0.4, label=f'≤ {best_threshold:.2f}', alpha=0.7)
    plt.bar(x_pos + 0.2, right_counts, 0.4, label=f'> {best_threshold:.2f}', alpha=0.7)
    plt.xlabel('클래스')
    plt.ylabel('샘플 수')
    plt.title(f'최적 분할: {best_feature_name}\\n정보 획득: {best_ig:.3f}')
    plt.xticks(x_pos, class_names)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return entropy, gini_impurity, information_gain

entropy_func, gini_func, info_gain_func = demonstrate_entropy_and_information_gain()

# 3. 의사결정트리 구축 알고리즘
print("\n3. 의사결정트리 구축 알고리즘")
print("=" * 50)

def demonstrate_tree_algorithms():
    """트리 구축 알고리즘 비교"""
    
    print("주요 트리 구축 알고리즘:")
    print("  1. ID3 (Iterative Dichotomiser 3):")
    print("     - 정보 획득을 기준으로 분할")
    print("     - 범주형 변수만 처리")
    print("     - 가지치기 없음")
    print()
    print("  2. C4.5:")
    print("     - 정보 획득 비율(Gain Ratio) 사용")
    print("     - 연속형 변수 처리 가능")
    print("     - 사후 가지치기 수행")
    print("     - 결측값 처리 가능")
    print()
    print("  3. CART (Classification and Regression Trees):")
    print("     - 지니 불순도 또는 MSE 사용")
    print("     - 이진 분할만 수행")
    print("     - 분류와 회귀 모두 지원")
    print("     - Scikit-learn에서 사용")
    print()
    
    # 간단한 트리 구축 과정 시뮬레이션
    class SimpleDecisionTree:
        """간단한 의사결정트리 구현"""
        
        def __init__(self, max_depth=3, min_samples_split=2):
            self.max_depth = max_depth
            self.min_samples_split = min_samples_split
            self.tree = None
        
        def gini_impurity(self, y):
            """지니 불순도 계산"""
            if len(y) == 0:
                return 0
            _, counts = np.unique(y, return_counts=True)
            probabilities = counts / len(y)
            return 1 - np.sum(probabilities ** 2)
        
        def find_best_split(self, X, y):
            """최적 분할 찾기"""
            best_gain = -1
            best_feature = None
            best_threshold = None
            
            n_features = X.shape[1]
            
            for feature_idx in range(n_features):
                feature_values = X[:, feature_idx]
                unique_values = np.unique(feature_values)
                
                for threshold in unique_values:
                    left_indices = feature_values <= threshold
                    right_indices = feature_values > threshold
                    
                    if np.sum(left_indices) == 0 or np.sum(right_indices) == 0:
                        continue
                    
                    # 가중 지니 불순도 계산
                    left_gini = self.gini_impurity(y[left_indices])
                    right_gini = self.gini_impurity(y[right_indices])
                    
                    left_weight = np.sum(left_indices) / len(y)
                    right_weight = np.sum(right_indices) / len(y)
                    
                    weighted_gini = left_weight * left_gini + right_weight * right_gini
                    
                    # 정보 획득 계산
                    gain = self.gini_impurity(y) - weighted_gini
                    
                    if gain > best_gain:
                        best_gain = gain
                        best_feature = feature_idx
                        best_threshold = threshold
            
            return best_feature, best_threshold, best_gain
        
        def build_tree(self, X, y, depth=0):
            """재귀적으로 트리 구축"""
            # 종료 조건
            if (depth >= self.max_depth or 
                len(y) < self.min_samples_split or 
                len(np.unique(y)) == 1):
                
                # 리프 노드: 가장 많은 클래스 반환
                unique_classes, counts = np.unique(y, return_counts=True)
                return {'class': unique_classes[np.argmax(counts)], 
                       'samples': len(y),
                       'gini': self.gini_impurity(y)}
            
            # 최적 분할 찾기
            best_feature, best_threshold, best_gain = self.find_best_split(X, y)
            
            if best_gain <= 0:
                unique_classes, counts = np.unique(y, return_counts=True)
                return {'class': unique_classes[np.argmax(counts)], 
                       'samples': len(y),
                       'gini': self.gini_impurity(y)}
            
            # 분할
            left_indices = X[:, best_feature] <= best_threshold
            right_indices = X[:, best_feature] > best_threshold
            
            return {
                'feature': best_feature,
                'threshold': best_threshold,
                'gain': best_gain,
                'samples': len(y),
                'gini': self.gini_impurity(y),
                'left': self.build_tree(X[left_indices], y[left_indices], depth + 1),
                'right': self.build_tree(X[right_indices], y[right_indices], depth + 1)
            }
        
        def fit(self, X, y):
            """트리 훈련"""
            self.tree = self.build_tree(X, y)
            return self
        
        def predict_sample(self, x, node):
            """단일 샘플 예측"""
            if 'class' in node:  # 리프 노드
                return node['class']
            
            if x[node['feature']] <= node['threshold']:
                return self.predict_sample(x, node['left'])
            else:
                return self.predict_sample(x, node['right'])
        
        def predict(self, X):
            """예측"""
            return [self.predict_sample(x, self.tree) for x in X]
        
        def print_tree(self, node=None, depth=0, prefix="Root"):
            """트리 구조 출력"""
            if node is None:
                node = self.tree
            
            indent = "  " * depth
            
            if 'class' in node:  # 리프 노드
                print(f"{indent}{prefix}: 클래스 {node['class']} "
                      f"(샘플: {node['samples']}, 지니: {node['gini']:.3f})")
            else:
                print(f"{indent}{prefix}: 특성 {node['feature']} <= {node['threshold']:.3f} "
                      f"(샘플: {node['samples']}, 지니: {node['gini']:.3f}, 획득: {node['gain']:.3f})")
                self.print_tree(node['left'], depth + 1, "├─ True")
                self.print_tree(node['right'], depth + 1, "└─ False")
    
    # 간단한 데이터로 트리 구축 테스트
    iris = load_iris()
    X_simple = iris.data[:, [0, 2]]  # 꽃받침 길이, 꽃잎 길이만 사용
    y_simple = iris.target
    
    X_train, X_test, y_train, y_test = train_test_split(X_simple, y_simple, 
                                                        test_size=0.3, random_state=42)
    
    # 직접 구현한 트리
    print("직접 구현한 의사결정트리:")
    simple_tree = SimpleDecisionTree(max_depth=3)
    simple_tree.fit(X_train, y_train)
    
    print("\\n트리 구조:")
    simple_tree.print_tree()
    
    # 예측 및 성능 평가
    simple_pred = simple_tree.predict(X_test)
    simple_accuracy = accuracy_score(y_test, simple_pred)
    
    # Scikit-learn 트리와 비교
    sklearn_tree = DecisionTreeClassifier(max_depth=3, random_state=42)
    sklearn_tree.fit(X_train, y_train)
    sklearn_pred = sklearn_tree.predict(X_test)
    sklearn_accuracy = accuracy_score(y_test, sklearn_pred)
    
    print(f"\\n성능 비교:")
    print(f"  직접 구현: {simple_accuracy:.3f}")
    print(f"  Scikit-learn: {sklearn_accuracy:.3f}")
    
    return simple_tree, sklearn_tree

custom_tree, sklearn_tree = demonstrate_tree_algorithms()

# 4. 트리 시각화와 해석
print("\n4. 트리 시각화와 해석")
print("=" * 50)

def visualize_decision_trees():
    """의사결정트리 시각화"""
    
    # 와인 데이터셋 사용 (특성이 많아 트리 해석에 좋음)
    wine = load_wine()
    X, y = wine.data, wine.target
    
    # 처음 4개 특성만 사용 (시각화를 위해)
    X_subset = X[:, :4]
    feature_names_subset = wine.feature_names[:4]
    
    # 데이터 분할
    X_train, X_test, y_train, y_test = train_test_split(X_subset, y, 
                                                        test_size=0.3, random_state=42)
    
    # 다양한 깊이의 트리 생성
    depths = [2, 4, 6, None]  # None은 제한 없음
    
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    axes = axes.ravel()
    
    models = {}
    
    for i, depth in enumerate(depths):
        print(f"\\n깊이 {depth if depth else '제한없음'}인 트리:")
        
        # 모델 생성
        model = DecisionTreeClassifier(max_depth=depth, random_state=42, min_samples_split=5)
        model.fit(X_train, y_train)
        models[f'depth_{depth}'] = model
        
        # 성능 평가
        train_accuracy = model.score(X_train, y_train)
        test_accuracy = model.score(X_test, y_test)
        
        print(f"  훈련 정확도: {train_accuracy:.3f}")
        print(f"  테스트 정확도: {test_accuracy:.3f}")
        print(f"  노드 수: {model.tree_.node_count}")
        print(f"  리프 수: {model.get_n_leaves()}")
        
        # 트리 시각화
        plot_tree(model, 
                 feature_names=[name.split()[0] for name in feature_names_subset],
                 class_names=wine.target_names,
                 filled=True, 
                 rounded=True, 
                 fontsize=8,
                 ax=axes[i])
        
        axes[i].set_title(f'깊이 {depth if depth else "제한없음"} '
                         f'(테스트 정확도: {test_accuracy:.3f})')
    
    plt.tight_layout()
    plt.show()
    
    # 텍스트 형태의 트리 규칙
    print("\\n트리 규칙 (깊이 3):")
    depth_3_model = DecisionTreeClassifier(max_depth=3, random_state=42)
    depth_3_model.fit(X_train, y_train)
    
    tree_rules = export_text(depth_3_model, 
                           feature_names=[name.split()[0] for name in feature_names_subset])
    print(tree_rules)
    
    # 특성 중요도
    feature_importance = depth_3_model.feature_importances_
    
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(feature_importance)), feature_importance, alpha=0.7)
    plt.xlabel('특성')
    plt.ylabel('중요도')
    plt.title('특성 중요도 (깊이 3 트리)')
    plt.xticks(range(len(feature_importance)), 
              [name.split()[0] for name in feature_names_subset], rotation=45)
    
    for i, importance in enumerate(feature_importance):
        plt.text(i, importance + 0.01, f'{importance:.3f}', ha='center', va='bottom')
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    print("\\n특성 중요도 분석:")
    importance_df = pd.DataFrame({
        '특성': feature_names_subset,
        '중요도': feature_importance
    }).sort_values('중요도', ascending=False)
    
    for _, row in importance_df.iterrows():
        print(f"  {row['특성'].split()[0]}: {row['중요도']:.3f}")
    
    return models

tree_models = visualize_decision_trees()

# 5. 가지치기와 과적합 방지
print("\n5. 가지치기와 과적합 방지")
print("=" * 50)

def demonstrate_pruning():
    """가지치기 효과 시연"""
    
    print("가지치기의 목적:")
    print("  - 과적합 방지")
    print("  - 모델 단순화")
    print("  - 일반화 성능 향상")
    print("  - 해석력 증가")
    print()
    
    print("가지치기 방법:")
    print("  1. 사전 가지치기 (Pre-pruning):")
    print("     - max_depth: 최대 깊이 제한")
    print("     - min_samples_split: 분할을 위한 최소 샘플 수")
    print("     - min_samples_leaf: 리프 노드의 최소 샘플 수")
    print("     - max_features: 분할 시 고려할 최대 특성 수")
    print()
    print("  2. 사후 가지치기 (Post-pruning):")
    print("     - 완전한 트리를 만든 후 불필요한 가지 제거")
    print("     - 비용 복잡도 가지치기 (Cost Complexity Pruning)")
    print()
    
    # 복잡한 데이터 생성
    np.random.seed(42)
    X, y = make_classification(n_samples=1000, n_features=10, n_informative=5,
                             n_redundant=2, n_clusters_per_class=2, random_state=42)
    
    # 데이터 분할
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # 다양한 하이퍼파라미터로 실험
    hyperparameters = {
        'max_depth': [None, 3, 5, 10, 15],
        'min_samples_split': [2, 5, 10, 20],
        'min_samples_leaf': [1, 2, 5, 10]
    }
    
    # 각 하이퍼파라미터별 성능 곡선
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for i, (param_name, param_values) in enumerate(hyperparameters.items()):
        train_scores = []
        test_scores = []
        complexities = []  # 트리 복잡도 (리프 수)
        
        for param_value in param_values:
            kwargs = {param_name: param_value}
            model = DecisionTreeClassifier(random_state=42, **kwargs)
            model.fit(X_train, y_train)
            
            train_score = model.score(X_train, y_train)
            test_score = model.score(X_test, y_test)
            complexity = model.get_n_leaves()
            
            train_scores.append(train_score)
            test_scores.append(test_score)
            complexities.append(complexity)
        
        # 성능 곡선 플롯
        ax = axes[i]
        ax2 = ax.twinx()
        
        line1 = ax.plot(param_values, train_scores, 'o-', color='blue', 
                       alpha=0.7, label='훈련 정확도')
        line2 = ax.plot(param_values, test_scores, 's-', color='red', 
                       alpha=0.7, label='테스트 정확도')
        line3 = ax2.plot(param_values, complexities, '^-', color='green', 
                        alpha=0.7, label='리프 수')
        
        ax.set_xlabel(param_name)
        ax.set_ylabel('정확도', color='black')
        ax2.set_ylabel('리프 수', color='green')
        ax.set_title(f'{param_name}에 따른 성능 변화')
        
        # 범례 합치기
        lines = line1 + line2 + line3
        labels = [l.get_label() for l in lines]
        ax.legend(lines, labels, loc='center right')
        
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 비용 복잡도 가지치기 (Cost Complexity Pruning)
    print("\\n비용 복잡도 가지치기:")
    
    # 완전한 트리 생성
    full_tree = DecisionTreeClassifier(random_state=42)
    full_tree.fit(X_train, y_train)
    
    # 가지치기 경로 계산
    path = full_tree.cost_complexity_pruning_path(X_train, y_train)
    ccp_alphas = path.ccp_alphas
    impurities = path.impurities
    
    print(f"  가지치기 알파 값: {len(ccp_alphas)}개")
    print(f"  알파 범위: {ccp_alphas.min():.6f} ~ {ccp_alphas.max():.6f}")
    
    # 각 알파값에 대해 트리 훈련
    train_scores = []
    test_scores = []
    n_leaves = []
    
    for alpha in ccp_alphas:
        model = DecisionTreeClassifier(ccp_alpha=alpha, random_state=42)
        model.fit(X_train, y_train)
        
        train_scores.append(model.score(X_train, y_train))
        test_scores.append(model.score(X_test, y_test))
        n_leaves.append(model.get_n_leaves())
    
    # 가지치기 효과 시각화
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # 성능 vs 알파
    axes[0].plot(ccp_alphas, train_scores, 'o-', label='훈련 정확도', alpha=0.7)
    axes[0].plot(ccp_alphas, test_scores, 's-', label='테스트 정확도', alpha=0.7)
    axes[0].set_xlabel('ccp_alpha')
    axes[0].set_ylabel('정확도')
    axes[0].set_title('비용 복잡도 가지치기')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 최적 알파 표시
    best_alpha_idx = np.argmax(test_scores)
    best_alpha = ccp_alphas[best_alpha_idx]
    best_score = test_scores[best_alpha_idx]
    axes[0].axvline(x=best_alpha, color='red', linestyle='--', alpha=0.7)
    axes[0].scatter([best_alpha], [best_score], color='red', s=100, marker='*', zorder=5)
    
    # 트리 복잡도 vs 성능
    axes[1].plot(n_leaves, train_scores, 'o-', label='훈련 정확도', alpha=0.7)
    axes[1].plot(n_leaves, test_scores, 's-', label='테스트 정확도', alpha=0.7)
    axes[1].set_xlabel('리프 노드 수')
    axes[1].set_ylabel('정확도')
    axes[1].set_title('트리 복잡도 vs 성능')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print(f"\\n최적 가지치기 결과:")
    print(f"  최적 ccp_alpha: {best_alpha:.6f}")
    print(f"  최적 리프 수: {n_leaves[best_alpha_idx]}")
    print(f"  최고 테스트 정확도: {best_score:.3f}")
    
    return best_alpha

best_ccp_alpha = demonstrate_pruning()

# 6. 범주형 변수와 연속형 변수 처리
print("\n6. 범주형 변수와 연속형 변수 처리")
print("=" * 50)

def demonstrate_variable_types():
    """다양한 변수 타입 처리"""
    
    print("의사결정트리에서 변수 처리:")
    print("  1. 범주형 변수:")
    print("     - 각 고유값에 대해 분할 고려")
    print("     - 순서가 없는 경우: 각 값별로 이진 분할")
    print("     - 순서가 있는 경우: 임계값 기반 분할")
    print()
    print("  2. 연속형 변수:")
    print("     - 정렬된 값들 사이의 중점을 임계값으로 고려")
    print("     - 각 임계값에 대해 정보 획득 계산")
    print("     - 최적 임계값 선택")
    print()
    
    # 혼합 데이터 타입 예제 생성
    np.random.seed(42)
    n_samples = 500
    
    # 범주형 변수
    education = np.random.choice(['고등학교', '대학', '대학원'], size=n_samples, p=[0.4, 0.4, 0.2])
    occupation = np.random.choice(['기술직', '관리직', '서비스직', '전문직'], size=n_samples)
    
    # 순서형 변수
    experience = np.random.choice(['신입', '주니어', '시니어', '전문가'], size=n_samples, p=[0.3, 0.3, 0.3, 0.1])
    
    # 연속형 변수
    age = np.random.normal(35, 10, n_samples)
    age = np.clip(age, 22, 65)
    
    salary_base = np.random.normal(50000, 15000, n_samples)
    salary = salary_base + (age - 22) * 500  # 나이에 따른 급여 증가
    
    # 목적 변수 (고급여 여부)
    high_salary = (salary > np.median(salary)).astype(int)
    
    # 데이터프레임 생성
    mixed_df = pd.DataFrame({
        '교육수준': education,
        '직업': occupation,
        '경력': experience,
        '나이': age,
        '급여': salary,
        '고급여여부': high_salary
    })
    
    print("혼합 데이터 타입 예제:")
    print(mixed_df.head(10))
    print()
    print("변수 타입:")
    print("  범주형: 교육수준, 직업")
    print("  순서형: 경력")
    print("  연속형: 나이, 급여")
    print()
    
    # 범주형 변수 인코딩
    le_education = LabelEncoder()
    le_occupation = LabelEncoder()
    le_experience = LabelEncoder()
    
    education_encoded = le_education.fit_transform(mixed_df['교육수준'])
    occupation_encoded = le_occupation.fit_transform(mixed_df['직업'])
    experience_encoded = le_experience.fit_transform(mixed_df['경력'])
    
    # 특성 행렬 구성
    X_mixed = np.column_stack([
        education_encoded,
        occupation_encoded, 
        experience_encoded,
        mixed_df['나이'].values,
        mixed_df['급여'].values
    ])
    
    y_mixed = mixed_df['고급여여부'].values
    
    feature_names_mixed = ['교육수준', '직업', '경력', '나이', '급여']
    
    # 데이터 분할
    X_train, X_test, y_train, y_test = train_test_split(X_mixed, y_mixed, 
                                                        test_size=0.3, random_state=42)
    
    # 의사결정트리 훈련
    tree_mixed = DecisionTreeClassifier(max_depth=5, min_samples_split=20, 
                                       min_samples_leaf=10, random_state=42)
    tree_mixed.fit(X_train, y_train)
    
    # 성능 평가
    train_accuracy = tree_mixed.score(X_train, y_train)
    test_accuracy = tree_mixed.score(X_test, y_test)
    
    print(f"혼합 변수 트리 성능:")
    print(f"  훈련 정확도: {train_accuracy:.3f}")
    print(f"  테스트 정확도: {test_accuracy:.3f}")
    print(f"  트리 깊이: {tree_mixed.get_depth()}")
    print(f"  리프 수: {tree_mixed.get_n_leaves()}")
    
    # 특성 중요도
    importance_mixed = tree_mixed.feature_importances_
    
    plt.figure(figsize=(15, 10))
    
    # 특성 중요도
    plt.subplot(2, 3, 1)
    bars = plt.bar(feature_names_mixed, importance_mixed, alpha=0.7)
    plt.ylabel('중요도')
    plt.title('특성 중요도')
    plt.xticks(rotation=45)
    
    for bar, importance in zip(bars, importance_mixed):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{importance:.3f}', ha='center', va='bottom')
    
    plt.grid(True, alpha=0.3)
    
    # 트리 시각화 (부분)
    plt.subplot(2, 3, 2)
    plot_tree(tree_mixed, max_depth=3,
             feature_names=feature_names_mixed,
             class_names=['일반급여', '고급여'],
             filled=True, rounded=True, fontsize=8)
    plt.title('의사결정트리 (깊이 3까지)')
    
    # 혼동행렬
    plt.subplot(2, 3, 3)
    y_pred = tree_mixed.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
               xticklabels=['일반급여', '고급여'], 
               yticklabels=['일반급여', '고급여'])
    plt.title('혼동행렬')
    plt.xlabel('예측')
    plt.ylabel('실제')
    
    # 연속형 변수의 분할점 분석
    plt.subplot(2, 3, 4)
    
    # 나이에 따른 분할 시각화
    age_feature_idx = 3  # 나이 인덱스
    age_values = X_train[:, age_feature_idx]
    
    # 나이별 고급여 비율 계산
    age_bins = np.linspace(age_values.min(), age_values.max(), 20)
    age_digitized = np.digitize(age_values, age_bins)
    
    bin_ratios = []
    bin_centers = []
    
    for i in range(1, len(age_bins)):
        mask = age_digitized == i
        if np.sum(mask) > 5:  # 충분한 샘플이 있는 경우만
            ratio = np.mean(y_train[mask])
            center = (age_bins[i-1] + age_bins[i]) / 2
            bin_ratios.append(ratio)
            bin_centers.append(center)
    
    plt.plot(bin_centers, bin_ratios, 'o-', alpha=0.7)
    plt.xlabel('나이')
    plt.ylabel('고급여 비율')
    plt.title('나이에 따른 고급여 비율')
    plt.grid(True, alpha=0.3)
    
    # 급여 분포 (타겟별)
    plt.subplot(2, 3, 5)
    salary_low = mixed_df[mixed_df['고급여여부']==0]['급여']
    salary_high = mixed_df[mixed_df['고급여여부']==1]['급여']
    
    plt.hist([salary_low, salary_high], bins=30, alpha=0.7, 
            label=['일반급여', '고급여'], color=['lightcoral', 'lightblue'])
    plt.xlabel('급여')
    plt.ylabel('빈도')
    plt.title('급여 분포')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 범주형 변수별 고급여 비율
    plt.subplot(2, 3, 6)
    education_salary = mixed_df.groupby('교육수준')['고급여여부'].mean()
    
    bars = plt.bar(education_salary.index, education_salary.values, alpha=0.7)
    plt.ylabel('고급여 비율')
    plt.title('교육수준별 고급여 비율')
    plt.xticks(rotation=45)
    
    for bar, value in zip(bars, education_salary.values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.3f}', ha='center', va='bottom')
    
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return tree_mixed, mixed_df

mixed_tree, mixed_data = demonstrate_variable_types()

# 7. 실습 프로젝트: 신용카드 승인 예측
print("\n7. 실습 프로젝트: 신용카드 승인 예측")
print("=" * 50)

class CreditApprovalProject:
    """신용카드 승인 예측 프로젝트"""
    
    def __init__(self):
        # 신용카드 승인 유사 데이터 생성
        np.random.seed(42)
        n_samples = 1000
        
        # 범주형 특성
        gender = np.random.choice(['M', 'F'], size=n_samples, p=[0.55, 0.45])
        education = np.random.choice(['고등학교', '대학', '대학원'], size=n_samples, p=[0.3, 0.5, 0.2])
        marital_status = np.random.choice(['미혼', '기혼', '이혼'], size=n_samples, p=[0.4, 0.5, 0.1])
        employment = np.random.choice(['정규직', '계약직', '자영업', '무직'], size=n_samples, p=[0.6, 0.2, 0.15, 0.05])
        
        # 연속형 특성
        age = np.random.normal(40, 12, n_samples)
        age = np.clip(age, 18, 70)
        
        income = np.random.lognormal(10, 0.5, n_samples)  # 소득 (로그정규분포)
        income = np.clip(income, 20000, 200000)
        
        debt = np.random.exponential(10000, n_samples)  # 부채
        debt = np.clip(debt, 0, 100000)
        
        credit_history = np.random.normal(650, 100, n_samples)  # 신용점수
        credit_history = np.clip(credit_history, 300, 850)
        
        # 승인 확률 계산 (현실적인 관계 반영)
        approval_prob = (
            0.1 +  # 기본 확률
            0.1 * (gender == 'F') +  # 성별 효과 (작음)
            0.2 * (education == '대학원') + 0.1 * (education == '대학') +  # 교육수준
            0.15 * (marital_status == '기혼') +  # 결혼 상태
            0.3 * (employment == '정규직') + 0.1 * (employment == '계약직') +  # 고용상태
            0.01 * (age - 18) +  # 나이 (경험)
            0.000003 * income +  # 소득
            -0.000005 * debt +  # 부채 (음의 영향)
            0.0005 * (credit_history - 300)  # 신용점수
        )
        
        approval_prob = np.clip(approval_prob, 0, 1)
        approved = np.random.binomial(1, approval_prob)
        
        self.data = pd.DataFrame({
            '성별': gender,
            '교육수준': education,
            '결혼상태': marital_status,
            '고용상태': employment,
            '나이': age,
            '연소득': income,
            '부채': debt,
            '신용점수': credit_history,
            '승인여부': approved
        })
        
        self.categorical_features = ['성별', '교육수준', '결혼상태', '고용상태']
        self.numerical_features = ['나이', '연소득', '부채', '신용점수']
    
    def exploratory_analysis(self):
        """탐색적 데이터 분석"""
        print("1. 탐색적 데이터 분석")
        print("-" * 30)
        
        print("데이터 기본 정보:")
        print(f"  총 신청자: {len(self.data)}")
        print(f"  승인자: {self.data['승인여부'].sum()}")
        print(f"  승인율: {self.data['승인여부'].mean()*100:.1f}%")
        
        print("\\n범주형 변수별 승인율:")
        for feature in self.categorical_features:
            approval_by_category = self.data.groupby(feature)['승인여부'].agg(['count', 'sum', 'mean'])
            print(f"\\n{feature}:")
            for category in approval_by_category.index:
                count = approval_by_category.loc[category, 'count']
                approved = approval_by_category.loc[category, 'sum']
                rate = approval_by_category.loc[category, 'mean']
                print(f"  {category}: {rate*100:.1f}% ({approved}/{count})")
        
        print("\\n연속형 변수 기술통계:")
        print(self.data[self.numerical_features].describe())
        
        # 시각화
        fig, axes = plt.subplots(3, 3, figsize=(18, 15))
        fig.suptitle('신용카드 승인 예측 - 탐색적 데이터 분석', fontsize=16)
        
        # 승인율
        approval_counts = self.data['승인여부'].value_counts()
        axes[0,0].pie(approval_counts.values, labels=['거부', '승인'], autopct='%1.1f%%',
                     colors=['lightcoral', 'lightblue'])
        axes[0,0].set_title('전체 승인율')
        
        # 범주형 변수별 승인율
        for i, feature in enumerate(self.categorical_features[:3]):
            row, col = (i+1)//3, (i+1)%3
            approval_by_cat = self.data.groupby(feature)['승인여부'].mean()
            
            bars = axes[row, col].bar(approval_by_cat.index, approval_by_cat.values, alpha=0.7)
            axes[row, col].set_ylabel('승인율')
            axes[row, col].set_title(f'{feature}별 승인율')
            axes[row, col].tick_params(axis='x', rotation=45)
            
            for bar, value in zip(bars, approval_by_cat.values):
                axes[row, col].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                                   f'{value:.3f}', ha='center', va='bottom')
            
            axes[row, col].grid(True, alpha=0.3)
        
        # 연속형 변수 분포
        for i, feature in enumerate(self.numerical_features[:4]):
            row, col = (i+4)//3, (i+4)%3
            if row < 3:
                approved_data = self.data[self.data['승인여부']==1][feature]
                rejected_data = self.data[self.data['승인여부']==0][feature]
                
                axes[row, col].hist([rejected_data, approved_data], bins=20, alpha=0.7,
                                   label=['거부', '승인'], color=['lightcoral', 'lightblue'])
                axes[row, col].set_xlabel(feature)
                axes[row, col].set_ylabel('빈도')
                axes[row, col].set_title(f'{feature} 분포')
                axes[row, col].legend()
                axes[row, col].grid(True, alpha=0.3)
        
        # 상관관계 히트맵
        # 범주형 변수를 숫자로 변환
        data_encoded = self.data.copy()
        for feature in self.categorical_features:
            le = LabelEncoder()
            data_encoded[feature] = le.fit_transform(data_encoded[feature])
        
        correlation = data_encoded.corr()
        
        axes[2, 2].clear()
        sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0, ax=axes[2, 2])
        axes[2, 2].set_title('특성 간 상관관계')
        
        plt.tight_layout()
        plt.show()
        
        return data_encoded
    
    def prepare_data(self):
        """데이터 전처리"""
        print("\\n2. 데이터 전처리")
        print("-" * 30)
        
        # 범주형 변수 인코딩
        data_processed = self.data.copy()
        
        label_encoders = {}
        for feature in self.categorical_features:
            le = LabelEncoder()
            data_processed[feature] = le.fit_transform(data_processed[feature])
            label_encoders[feature] = le
        
        # 특성과 타겟 분리
        X = data_processed.drop('승인여부', axis=1).values
        y = data_processed['승인여부'].values
        
        feature_names = list(data_processed.columns[:-1])
        
        # 데이터 분할
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
                                                            random_state=42, stratify=y)
        
        print(f"훈련 세트: {X_train.shape}")
        print(f"테스트 세트: {X_test.shape}")
        print(f"특성 수: {len(feature_names)}")
        
        return X_train, X_test, y_train, y_test, feature_names, label_encoders
    
    def train_models(self, X_train, y_train, feature_names):
        """여러 트리 모델 훈련"""
        print("\\n3. 모델 훈련")
        print("-" * 30)
        
        models = {
            '기본 트리': DecisionTreeClassifier(random_state=42),
            '가지치기 트리': DecisionTreeClassifier(max_depth=5, min_samples_split=20,
                                              min_samples_leaf=10, random_state=42),
            '엔트로피 트리': DecisionTreeClassifier(criterion='entropy', max_depth=6,
                                               random_state=42),
            '지니 트리': DecisionTreeClassifier(criterion='gini', max_depth=6,
                                            random_state=42),
            '최적 가지치기': DecisionTreeClassifier(ccp_alpha=0.01, random_state=42)
        }
        
        trained_models = {}
        
        for name, model in models.items():
            print(f"{name} 훈련 중...")
            model.fit(X_train, y_train)
            trained_models[name] = model
            
            # 교차검증 점수
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
            print(f"  교차검증 정확도: {cv_scores.mean():.3f} (±{cv_scores.std()*2:.3f})")
            print(f"  트리 깊이: {model.get_depth()}")
            print(f"  리프 수: {model.get_n_leaves()}")
        
        return trained_models
    
    def evaluate_models(self, models, X_test, y_test, feature_names):
        """모델 평가"""
        print("\\n4. 모델 평가")
        print("-" * 30)
        
        results = {}
        
        for name, model in models.items():
            # 예측
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]
            
            # 성능 계산
            accuracy = accuracy_score(y_test, y_pred)
            
            # 분류 리포트
            report = classification_report(y_test, y_pred, output_dict=True)
            
            results[name] = {
                'accuracy': accuracy,
                'precision': report['1']['precision'],
                'recall': report['1']['recall'],
                'f1': report['1']['f1-score'],
                'y_pred': y_pred,
                'y_proba': y_proba,
                'feature_importance': model.feature_importances_
            }
            
            print(f"\\n{name}:")
            print(f"  정확도: {accuracy:.3f}")
            print(f"  정밀도: {report['1']['precision']:.3f}")
            print(f"  재현율: {report['1']['recall']:.3f}")
            print(f"  F1-점수: {report['1']['f1-score']:.3f}")
        
        return results
    
    def analyze_tree_interpretation(self, models, feature_names):
        """트리 해석 분석"""
        print("\\n5. 트리 해석 분석")
        print("-" * 30)
        
        # 가장 단순한 트리로 해석
        simple_model = models['가지치기 트리']
        
        print("트리 규칙 (가지치기 트리):")
        tree_rules = export_text(simple_model, feature_names=feature_names)
        print(tree_rules[:1000] + "..." if len(tree_rules) > 1000 else tree_rules)
        
        # 특성 중요도 비교
        plt.figure(figsize=(15, 10))
        
        # 모델별 특성 중요도
        plt.subplot(2, 2, 1)
        model_names = list(models.keys())
        importances = np.array([models[name].feature_importances_ for name in model_names])
        
        x = np.arange(len(feature_names))
        width = 0.15
        
        for i, name in enumerate(model_names):
            plt.bar(x + i*width, importances[i], width, label=name, alpha=0.7)
        
        plt.xlabel('특성')
        plt.ylabel('중요도')
        plt.title('모델별 특성 중요도')
        plt.xticks(x + width*2, feature_names, rotation=45)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 가지치기 트리 시각화
        plt.subplot(2, 2, 2)
        plot_tree(simple_model, max_depth=3,
                 feature_names=feature_names,
                 class_names=['거부', '승인'],
                 filled=True, rounded=True, fontsize=10)
        plt.title('가지치기 트리 (깊이 3까지)')
        
        # 트리 깊이별 성능
        plt.subplot(2, 2, 3)
        depths = range(1, 11)
        train_scores = []
        test_scores = []
        
        for depth in depths:
            model = DecisionTreeClassifier(max_depth=depth, random_state=42)
            model.fit(X_train, y_train)
            train_scores.append(model.score(X_train, y_train))
            test_scores.append(model.score(X_test, y_test))
        
        plt.plot(depths, train_scores, 'o-', label='훈련', alpha=0.7)
        plt.plot(depths, test_scores, 's-', label='테스트', alpha=0.7)
        plt.xlabel('최대 깊이')
        plt.ylabel('정확도')
        plt.title('트리 깊이별 성능')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 리프 크기별 성능
        plt.subplot(2, 2, 4)
        min_samples_leafs = [1, 2, 5, 10, 20, 50]
        train_scores = []
        test_scores = []
        
        for min_leaf in min_samples_leafs:
            model = DecisionTreeClassifier(min_samples_leaf=min_leaf, random_state=42)
            model.fit(X_train, y_train)
            train_scores.append(model.score(X_train, y_train))
            test_scores.append(model.score(X_test, y_test))
        
        plt.plot(min_samples_leafs, train_scores, 'o-', label='훈련', alpha=0.7)
        plt.plot(min_samples_leafs, test_scores, 's-', label='테스트', alpha=0.7)
        plt.xlabel('리프 최소 샘플 수')
        plt.ylabel('정확도')
        plt.title('리프 크기별 성능')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # 가장 중요한 특성들의 분할점 분석
        print("\\n주요 특성의 분할점 분석:")
        feature_imp = simple_model.feature_importances_
        important_features = np.argsort(feature_imp)[-3:]  # 상위 3개
        
        for idx in important_features:
            feature_name = feature_names[idx]
            importance = feature_imp[idx]
            print(f"\\n{feature_name} (중요도: {importance:.3f}):")
            
            if feature_name in self.numerical_features:
                # 연속형 변수의 경우 분할점들 찾기
                tree = simple_model.tree_
                feature_splits = []
                
                def find_splits(node_id):
                    if tree.feature[node_id] == idx:
                        feature_splits.append(tree.threshold[node_id])
                    
                    if tree.children_left[node_id] != -1:
                        find_splits(tree.children_left[node_id])
                    if tree.children_right[node_id] != -1:
                        find_splits(tree.children_right[node_id])
                
                find_splits(0)
                feature_splits = sorted(set(feature_splits))
                
                if feature_splits:
                    print(f"  주요 분할점: {feature_splits}")
                    
                    # 분할점 전후 승인율 계산
                    feature_values = self.data[feature_name]
                    for split in feature_splits:
                        left_approval = self.data[feature_values <= split]['승인여부'].mean()
                        right_approval = self.data[feature_values > split]['승인여부'].mean()
                        print(f"    {split:.1f} 이하: {left_approval:.3f}, 초과: {right_approval:.3f}")
    
    def run_project(self):
        """프로젝트 실행"""
        print("신용카드 승인 예측 프로젝트")
        print("=" * 50)
        
        # 1. 탐색적 분석
        data_encoded = self.exploratory_analysis()
        
        # 2. 데이터 전처리
        global X_train, X_test, y_train, y_test  # 다른 함수에서 사용하기 위해
        X_train, X_test, y_train, y_test, feature_names, encoders = self.prepare_data()
        
        # 3. 모델 훈련
        models = self.train_models(X_train, y_train, feature_names)
        
        # 4. 모델 평가
        results = self.evaluate_models(models, X_test, y_test, feature_names)
        
        # 5. 트리 해석
        self.analyze_tree_interpretation(models, feature_names)
        
        return models, results

# 프로젝트 실행
credit_project = CreditApprovalProject()
credit_models, credit_results = credit_project.run_project()

# 8. 의사결정트리의 장단점
print("\n8. 의사결정트리의 장단점")
print("=" * 50)

def analyze_tree_advantages_disadvantages():
    """의사결정트리의 장단점 분석"""
    
    print("의사결정트리의 장점:")
    advantages = [
        "직관적이고 해석하기 쉬움",
        "비선형 관계 모델링 가능",
        "범주형과 연속형 변수 모두 처리 가능",
        "특성 스케일링이 불필요",
        "결측값 처리 가능",
        "특성 선택이 자동으로 이루어짐",
        "계산이 빠름"
    ]
    
    for i, advantage in enumerate(advantages, 1):
        print(f"  {i}. {advantage}")
    
    print("\\n의사결정트리의 단점:")
    disadvantages = [
        "과적합 경향이 강함",
        "불안정함 (데이터 작은 변화에 민감)",
        "편향된 분할 (특성값이 많은 변수 선호)",
        "선형 관계 모델링에 비효율적",
        "확률 정보 제공이 제한적"
    ]
    
    for i, disadvantage in enumerate(disadvantages, 1):
        print(f"  {i}. {disadvantage}")
    
    print("\\n트리의 불안정성 실험:")
    
    # 데이터 부트스트랩으로 여러 트리 생성
    iris = load_iris()
    X, y = iris.data, iris.target
    
    n_trees = 10
    tree_predictions = []
    tree_structures = []
    
    for i in range(n_trees):
        # 부트스트랩 샘플링
        bootstrap_indices = np.random.choice(len(X), size=len(X), replace=True)
        X_bootstrap = X[bootstrap_indices]
        y_bootstrap = y[bootstrap_indices]
        
        # 트리 훈련
        tree = DecisionTreeClassifier(max_depth=4, random_state=i)
        tree.fit(X_bootstrap, y_bootstrap)
        
        # 전체 데이터에 대한 예측
        pred = tree.predict(X)
        tree_predictions.append(pred)
        
        # 트리 구조 정보
        tree_structures.append({
            'depth': tree.get_depth(),
            'n_leaves': tree.get_n_leaves(),
            'feature_importance': tree.feature_importances_
        })
    
    # 예측 일치율 계산
    predictions_array = np.array(tree_predictions)
    agreement_rates = []
    
    for i in range(len(X)):
        sample_predictions = predictions_array[:, i]
        # 가장 많이 예측된 클래스의 비율
        unique, counts = np.unique(sample_predictions, return_counts=True)
        max_agreement = np.max(counts) / n_trees
        agreement_rates.append(max_agreement)
    
    mean_agreement = np.mean(agreement_rates)
    print(f"  평균 예측 일치율: {mean_agreement:.3f}")
    print(f"  예측 일치율 범위: {np.min(agreement_rates):.3f} ~ {np.max(agreement_rates):.3f}")
    
    # 트리 구조 변동성
    depths = [structure['depth'] for structure in tree_structures]
    n_leaves_list = [structure['n_leaves'] for structure in tree_structures]
    
    print(f"\\n트리 구조 변동성:")
    print(f"  깊이 범위: {np.min(depths)} ~ {np.max(depths)}")
    print(f"  리프 수 범위: {np.min(n_leaves_list)} ~ {np.max(n_leaves_list)}")
    
    # 특성 중요도 변동성
    importance_matrix = np.array([structure['feature_importance'] for structure in tree_structures])
    importance_std = np.std(importance_matrix, axis=0)
    
    print(f"\\n특성 중요도 변동성:")
    for i, (feature_name, std) in enumerate(zip(iris.feature_names, importance_std)):
        mean_importance = np.mean(importance_matrix[:, i])
        print(f"  {feature_name.split()[0]}: {mean_importance:.3f} (±{std:.3f})")
    
    # 시각화
    plt.figure(figsize=(15, 8))
    
    # 예측 일치율 히스토그램
    plt.subplot(2, 3, 1)
    plt.hist(agreement_rates, bins=20, alpha=0.7, edgecolor='black')
    plt.xlabel('예측 일치율')
    plt.ylabel('샘플 수')
    plt.title(f'예측 일치율 분포\\n(평균: {mean_agreement:.3f})')
    plt.grid(True, alpha=0.3)
    
    # 트리 깊이 분포
    plt.subplot(2, 3, 2)
    plt.hist(depths, bins=range(min(depths), max(depths)+2), alpha=0.7, edgecolor='black')
    plt.xlabel('트리 깊이')
    plt.ylabel('빈도')
    plt.title('트리 깊이 분포')
    plt.grid(True, alpha=0.3)
    
    # 리프 수 분포
    plt.subplot(2, 3, 3)
    plt.hist(n_leaves_list, bins=10, alpha=0.7, edgecolor='black')
    plt.xlabel('리프 수')
    plt.ylabel('빈도')
    plt.title('리프 수 분포')
    plt.grid(True, alpha=0.3)
    
    # 특성 중요도 변동성
    plt.subplot(2, 3, 4)
    mean_importances = np.mean(importance_matrix, axis=0)
    plt.bar(range(len(iris.feature_names)), mean_importances, 
           yerr=importance_std, alpha=0.7, capsize=5)
    plt.xlabel('특성')
    plt.ylabel('평균 중요도')
    plt.title('특성 중요도 변동성')
    plt.xticks(range(len(iris.feature_names)), 
              [name.split()[0] for name in iris.feature_names], rotation=45)
    plt.grid(True, alpha=0.3)
    
    # 가장 불안정한 샘플들
    plt.subplot(2, 3, 5)
    unstable_indices = np.argsort(agreement_rates)[:20]  # 가장 불안정한 20개
    unstable_rates = np.array(agreement_rates)[unstable_indices]
    
    plt.bar(range(len(unstable_rates)), unstable_rates, alpha=0.7)
    plt.xlabel('샘플 인덱스')
    plt.ylabel('예측 일치율')
    plt.title('가장 불안정한 20개 샘플')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

analyze_tree_advantages_disadvantages()

# 9. 학습 요약 및 다음 단계
print("\n9. 학습 요약 및 다음 단계")
print("=" * 50)

summary_topics = [
    "정보 획득과 엔트로피를 통한 최적 분할 기준",
    "지니 불순도와 엔트로피의 비교",
    "ID3, C4.5, CART 알고리즘의 차이점",
    "가지치기를 통한 과적합 방지 기법",
    "범주형/연속형 변수의 처리 방법",
    "트리 시각화와 규칙 해석",
    "신용카드 승인 예측 실습 프로젝트",
    "의사결정트리의 장단점과 불안정성 분석"
]

print("4주차 학습 내용 요약:")
for i, topic in enumerate(summary_topics, 1):
    print(f"{i}. {topic}")

print("\\n핵심 개념 정리:")
concepts = {
    "엔트로피": "H(S) = -Σ p_i × log₂(p_i) (불확실성의 척도)",
    "지니 불순도": "Gini(S) = 1 - Σ p_i² (불순도의 척도)",
    "정보 획득": "IG = H(부모) - Σ (가중치 × H(자식))",
    "가지치기": "과적합 방지를 위한 트리 단순화",
    "특성 중요도": "각 특성이 불순도 감소에 기여하는 정도"
}

for concept, definition in concepts.items():
    print(f"  {concept}: {definition}")

print("\\n트리 하이퍼파라미터:")
hyperparameters = {
    "max_depth": "트리의 최대 깊이 제한",
    "min_samples_split": "노드 분할을 위한 최소 샘플 수",
    "min_samples_leaf": "리프 노드의 최소 샘플 수",
    "max_features": "분할 시 고려할 최대 특성 수",
    "ccp_alpha": "비용 복잡도 가지치기 파라미터"
}

for param, description in hyperparameters.items():
    print(f"  {param}: {description}")

print("\\n의사결정트리 vs 다른 알고리즘:")
comparisons = {
    "vs 선형모델": "비선형 관계 모델링 가능, 해석력 우수, 하지만 불안정",
    "vs k-NN": "명시적 규칙 제공, 빠른 예측, 하지만 경계가 축에 평행",
    "vs 앙상블": "단순하고 해석 가능, 하지만 성능이 상대적으로 낮음"
}

for comparison, description in comparisons.items():
    print(f"  {comparison}: {description}")

print("\\n다음 주차 준비사항:")
next_week_prep = [
    "평가 지표들의 수학적 정의 복습",
    "통계적 검정의 기본 개념",
    "불균형 데이터의 특성 이해",
    "혼동행렬과 분류 성능의 관계 정리"
]

for i, prep in enumerate(next_week_prep, 1):
    print(f"{i}. {prep}")

print("\\n추천 실습 과제:")
homework = [
    "다른 분류 데이터셋으로 의사결정트리 구축",
    "트리 깊이와 성능의 관계 상세 분석",
    "범주형 변수가 많은 데이터에서의 트리 성능 실험",
    "회귀 트리(DecisionTreeRegressor) 실습"
]

for i, task in enumerate(homework, 1):
    print(f"{i}. {task}")

print("\\n5주차 예고: 성능 평가 지표")
print("  - 분류 평가 지표 (정확도, 정밀도, 재현율, F1-점수)")
print("  - 회귀 평가 지표 (MSE, MAE, R²)")
print("  - 혼동행렬과 분류 리포트")
print("  - 교차검증과 통계적 유의성 검정")