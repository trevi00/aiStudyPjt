"""
머신러닝 응용 과정 - Week 9: 메타 학습
==============================

학습 내용:
- Few-shot 학습
- 모델에 구애받지 않는 메타 학습 (MAML)
- 메트릭 학습
- 최적화 기반 메타 학습

실습 과제:
- 빠른 적응을 위한 모델 설계
- 교차 도메인 일반화
- 메타 특성 추출
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, mean_squared_error, f1_score
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = ['DejaVu Sans', 'Malgun Gothic', 'AppleGothic']
plt.rcParams['axes.unicode_minus'] = False

print("="*60)
print("Week 9: 메타 학습 (Meta Learning)")
print("="*60)

# 1. Few-shot 학습 기초
print("\n1. Few-shot 학습 기초")
print("-" * 50)

class FewShotDataGenerator:
    """Few-shot 학습 데이터 생성기"""
    
    def __init__(self, n_ways=5, k_shots=5, n_queries=15):
        """
        n_ways: 클래스 수
        k_shots: 클래스당 지원 샘플 수
        n_queries: 클래스당 쿼리 샘플 수
        """
        self.n_ways = n_ways
        self.k_shots = k_shots
        self.n_queries = n_queries
    
    def generate_task(self, n_features=10, task_complexity='easy'):
        """단일 few-shot 태스크 생성"""
        np.random.seed()
        
        # 클래스 중심점 생성
        if task_complexity == 'easy':
            # 클래스 간 거리가 큼
            class_centers = np.random.uniform(-3, 3, (self.n_ways, n_features))
            class_centers *= 2  # 거리 증가
            noise_scale = 0.5
        elif task_complexity == 'medium':
            class_centers = np.random.uniform(-2, 2, (self.n_ways, n_features))
            noise_scale = 0.8
        else:  # hard
            # 클래스 간 거리가 작음
            class_centers = np.random.uniform(-1, 1, (self.n_ways, n_features))
            noise_scale = 1.0
        
        support_set = []
        support_labels = []
        query_set = []
        query_labels = []
        
        for class_idx in range(self.n_ways):
            center = class_centers[class_idx]
            
            # Support set
            support_samples = np.random.multivariate_normal(
                center, np.eye(n_features) * noise_scale, self.k_shots
            )
            support_set.extend(support_samples)
            support_labels.extend([class_idx] * self.k_shots)
            
            # Query set
            query_samples = np.random.multivariate_normal(
                center, np.eye(n_features) * noise_scale, self.n_queries
            )
            query_set.extend(query_samples)
            query_labels.extend([class_idx] * self.n_queries)
        
        # 데이터 섞기
        support_data = list(zip(support_set, support_labels))
        query_data = list(zip(query_set, query_labels))
        np.random.shuffle(support_data)
        np.random.shuffle(query_data)
        
        support_X, support_y = zip(*support_data)
        query_X, query_y = zip(*query_data)
        
        return (np.array(support_X), np.array(support_y), 
                np.array(query_X), np.array(query_y))
    
    def generate_meta_dataset(self, n_tasks=100, n_features=10, task_complexity='mixed'):
        """메타 데이터셋 생성"""
        tasks = []
        
        for _ in range(n_tasks):
            if task_complexity == 'mixed':
                complexity = np.random.choice(['easy', 'medium', 'hard'])
            else:
                complexity = task_complexity
            
            task = self.generate_task(n_features, complexity)
            tasks.append(task)
        
        return tasks
    
    def visualize_few_shot_task(self, support_X, support_y, query_X, query_y):
        """Few-shot 태스크 시각화"""
        # 2D로 차원 축소
        all_X = np.vstack([support_X, query_X])
        pca = PCA(n_components=2, random_state=42)
        all_X_2d = pca.fit_transform(all_X)
        
        support_X_2d = all_X_2d[:len(support_X)]
        query_X_2d = all_X_2d[len(support_X):]
        
        plt.figure(figsize=(10, 8))
        
        colors = plt.cm.Set3(np.linspace(0, 1, self.n_ways))
        
        for class_idx in range(self.n_ways):
            # Support samples
            support_mask = support_y == class_idx
            plt.scatter(support_X_2d[support_mask, 0], support_X_2d[support_mask, 1],
                       c=[colors[class_idx]], s=200, marker='s', 
                       edgecolors='black', linewidth=2,
                       label=f'Class {class_idx} Support', alpha=0.8)
            
            # Query samples
            query_mask = query_y == class_idx
            plt.scatter(query_X_2d[query_mask, 0], query_X_2d[query_mask, 1],
                       c=[colors[class_idx]], s=100, marker='o', 
                       alpha=0.6)
        
        plt.title(f'{self.n_ways}-way {self.k_shots}-shot 학습 태스크')
        plt.xlabel('PCA Component 1')
        plt.ylabel('PCA Component 2')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

# Few-shot 데이터 생성 및 시각화
print("1.1 Few-shot 학습 데이터 생성")

few_shot_gen = FewShotDataGenerator(n_ways=5, k_shots=3, n_queries=10)

# 단일 태스크 생성
support_X, support_y, query_X, query_y = few_shot_gen.generate_task(n_features=8, task_complexity='medium')

print(f"Support set: {support_X.shape}")
print(f"Query set: {query_X.shape}")
print(f"클래스 수: {len(np.unique(support_y))}")

# 시각화
few_shot_gen.visualize_few_shot_task(support_X, support_y, query_X, query_y)

# 2. 기본 메타 학습 알고리즘
print("\n\n2. 기본 메타 학습 알고리즘")
print("-" * 50)

class BasicMetaLearner:
    """기본 메타 학습 클래스"""
    
    def __init__(self):
        self.meta_model = None
        self.adaptation_history = []
    
    def nearest_neighbor_baseline(self, support_X, support_y, query_X):
        """최근접 이웃 베이스라인"""
        predictions = []
        
        for query_point in query_X:
            distances = np.linalg.norm(support_X - query_point, axis=1)
            nearest_idx = np.argmin(distances)
            predictions.append(support_y[nearest_idx])
        
        return np.array(predictions)
    
    def prototype_network(self, support_X, support_y, query_X, embedding_dim=32):
        """프로토타입 네트워크 (간단한 버전)"""
        n_classes = len(np.unique(support_y))
        
        # 간단한 특성 임베딩 (선형 변환)
        W = np.random.randn(support_X.shape[1], embedding_dim) * 0.1
        
        # Support set 임베딩
        support_embeddings = support_X @ W
        
        # 클래스별 프로토타입 계산
        prototypes = {}
        for class_idx in range(n_classes):
            class_mask = support_y == class_idx
            class_embeddings = support_embeddings[class_mask]
            prototypes[class_idx] = np.mean(class_embeddings, axis=0)
        
        # Query set 임베딩
        query_embeddings = query_X @ W
        
        # 거리 기반 분류
        predictions = []
        for query_embedding in query_embeddings:
            distances = []
            for class_idx, prototype in prototypes.items():
                distance = np.linalg.norm(query_embedding - prototype)
                distances.append((distance, class_idx))
            
            distances.sort()
            predictions.append(distances[0][1])
        
        return np.array(predictions), prototypes, W
    
    def relation_network(self, support_X, support_y, query_X):
        """관계 네트워크 (간단한 버전)"""
        n_classes = len(np.unique(support_y))
        
        # 특성 추출기 (간단한 선형 변환)
        feature_dim = 16
        W_feature = np.random.randn(support_X.shape[1], feature_dim) * 0.1
        
        support_features = support_X @ W_feature
        query_features = query_X @ W_feature
        
        # 클래스별 평균 특성
        class_features = {}
        for class_idx in range(n_classes):
            class_mask = support_y == class_idx
            class_features[class_idx] = np.mean(support_features[class_mask], axis=0)
        
        # 관계 점수 계산
        predictions = []
        relation_scores = []
        
        for query_feature in query_features:
            scores = []
            for class_idx, class_feature in class_features.items():
                # 간단한 관계 함수 (내적 + 시그모이드)
                concat_feature = np.concatenate([query_feature, class_feature])
                relation_score = 1 / (1 + np.exp(-np.sum(concat_feature)))
                scores.append((relation_score, class_idx))
            
            scores.sort(reverse=True)
            predictions.append(scores[0][1])
            relation_scores.append([score for score, _ in scores])
        
        return np.array(predictions), relation_scores
    
    def evaluate_meta_learner(self, meta_dataset, method='prototype'):
        """메타 학습자 평가"""
        accuracies = []
        
        for task in meta_dataset:
            support_X, support_y, query_X, query_y = task
            
            if method == 'nearest_neighbor':
                predictions = self.nearest_neighbor_baseline(support_X, support_y, query_X)
            elif method == 'prototype':
                predictions, _, _ = self.prototype_network(support_X, support_y, query_X)
            elif method == 'relation':
                predictions, _ = self.relation_network(support_X, support_y, query_X)
            
            accuracy = accuracy_score(query_y, predictions)
            accuracies.append(accuracy)
        
        return accuracies

# 기본 메타 학습 알고리즘 테스트
print("2.1 메타 데이터셋 생성")

# 메타 데이터셋 생성
meta_dataset = few_shot_gen.generate_meta_dataset(n_tasks=50, n_features=12, task_complexity='mixed')
print(f"생성된 태스크 수: {len(meta_dataset)}")

# 메타 학습자 평가
print("\n2.2 기본 메타 학습 알고리즘 평가")

meta_learner = BasicMetaLearner()

methods = ['nearest_neighbor', 'prototype', 'relation']
results = {}

for method in methods:
    print(f"\n{method.upper()} 평가 중...")
    accuracies = meta_learner.evaluate_meta_learner(meta_dataset, method)
    
    mean_acc = np.mean(accuracies)
    std_acc = np.std(accuracies)
    
    results[method] = {
        'accuracies': accuracies,
        'mean': mean_acc,
        'std': std_acc
    }
    
    print(f"평균 정확도: {mean_acc:.3f} ± {std_acc:.3f}")

# 결과 시각화
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# 방법별 정확도 분포
method_names = list(results.keys())
method_accuracies = [results[method]['accuracies'] for method in method_names]

axes[0].boxplot(method_accuracies, labels=method_names)
axes[0].set_title('메타 학습 방법별 정확도 분포')
axes[0].set_ylabel('정확도')
axes[0].grid(True, alpha=0.3)

# 평균 성능 비교
means = [results[method]['mean'] for method in method_names]
stds = [results[method]['std'] for method in method_names]

axes[1].bar(method_names, means, yerr=stds, capsize=5, alpha=0.7)
axes[1].set_title('평균 성능 비교')
axes[1].set_ylabel('평균 정확도')
axes[1].set_ylim(0, 1.0)

# 수치 표시
for i, (mean, std) in enumerate(zip(means, stds)):
    axes[1].text(i, mean + std + 0.02, f'{mean:.3f}', ha='center', va='bottom')

plt.tight_layout()
plt.show()

# 3. MAML (Model-Agnostic Meta-Learning)
print("\n\n3. MAML (Model-Agnostic Meta-Learning)")
print("-" * 50)

class SimpleMAML:
    """간단한 MAML 구현"""
    
    def __init__(self, input_dim, hidden_dim=64, output_dim=1, inner_lr=0.01, meta_lr=0.001):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.inner_lr = inner_lr
        self.meta_lr = meta_lr
        
        # 신경망 파라미터 초기화
        self.params = self.initialize_parameters()
        
    def initialize_parameters(self):
        """파라미터 초기화"""
        params = {}
        
        # 첫 번째 층
        params['W1'] = np.random.randn(self.input_dim, self.hidden_dim) * 0.1
        params['b1'] = np.zeros((1, self.hidden_dim))
        
        # 두 번째 층
        params['W2'] = np.random.randn(self.hidden_dim, self.hidden_dim) * 0.1
        params['b2'] = np.zeros((1, self.hidden_dim))
        
        # 출력 층
        params['W3'] = np.random.randn(self.hidden_dim, self.output_dim) * 0.1
        params['b3'] = np.zeros((1, self.output_dim))
        
        return params
    
    def forward(self, X, params):
        """순전파"""
        # 첫 번째 층
        z1 = X @ params['W1'] + params['b1']
        a1 = np.maximum(0, z1)  # ReLU
        
        # 두 번째 층
        z2 = a1 @ params['W2'] + params['b2']
        a2 = np.maximum(0, z2)  # ReLU
        
        # 출력 층
        z3 = a2 @ params['W3'] + params['b3']
        output = 1 / (1 + np.exp(-z3))  # Sigmoid
        
        return output, (z1, a1, z2, a2, z3)
    
    def compute_loss_and_gradients(self, X, y, params):
        """손실과 그래디언트 계산"""
        m = X.shape[0]
        
        # 순전파
        output, cache = self.forward(X, params)
        z1, a1, z2, a2, z3 = cache
        
        # 손실 계산 (이진 교차 엔트로피)
        y = y.reshape(-1, 1)
        loss = -np.mean(y * np.log(output + 1e-8) + (1 - y) * np.log(1 - output + 1e-8))
        
        # 역전파
        dz3 = (output - y) / m
        dW3 = a2.T @ dz3
        db3 = np.sum(dz3, axis=0, keepdims=True)
        
        da2 = dz3 @ params['W3'].T
        dz2 = da2 * (z2 > 0)
        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)
        
        da1 = dz2 @ params['W2'].T
        dz1 = da1 * (z1 > 0)
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)
        
        gradients = {
            'W1': dW1, 'b1': db1,
            'W2': dW2, 'b2': db2,
            'W3': dW3, 'b3': db3
        }
        
        return loss, gradients
    
    def inner_update(self, X_support, y_support, params, n_inner_steps=5):
        """내부 루프 업데이트 (태스크 적응)"""
        adapted_params = {k: v.copy() for k, v in params.items()}
        
        for step in range(n_inner_steps):
            loss, gradients = self.compute_loss_and_gradients(X_support, y_support, adapted_params)
            
            # 그래디언트 하강
            for key in adapted_params.keys():
                adapted_params[key] -= self.inner_lr * gradients[key]
        
        return adapted_params
    
    def meta_update(self, meta_batch, n_inner_steps=5):
        """메타 업데이트 (외부 루프)"""
        meta_gradients = {k: np.zeros_like(v) for k, v in self.params.items()}
        
        for task in meta_batch:
            X_support, y_support, X_query, y_query = task
            
            # 내부 루프 적응
            adapted_params = self.inner_update(X_support, y_support, self.params, n_inner_steps)
            
            # 쿼리 셋에서 손실과 그래디언트 계산
            query_loss, query_gradients = self.compute_loss_and_gradients(X_query, y_query, adapted_params)
            
            # 메타 그래디언트 누적
            for key in meta_gradients.keys():
                meta_gradients[key] += query_gradients[key]
        
        # 메타 파라미터 업데이트
        batch_size = len(meta_batch)
        for key in self.params.keys():
            self.params[key] -= self.meta_lr * (meta_gradients[key] / batch_size)
    
    def train_maml(self, meta_dataset, n_epochs=100, batch_size=4):
        """MAML 학습"""
        n_tasks = len(meta_dataset)
        losses = []
        
        for epoch in range(n_epochs):
            # 메타 배치 샘플링
            batch_indices = np.random.choice(n_tasks, batch_size, replace=False)
            meta_batch = [meta_dataset[i] for i in batch_indices]
            
            # 메타 업데이트
            self.meta_update(meta_batch)
            
            # 주기적으로 손실 계산
            if epoch % 20 == 0:
                total_loss = 0
                for task in meta_batch:
                    X_support, y_support, X_query, y_query = task
                    adapted_params = self.inner_update(X_support, y_support, self.params)
                    loss, _ = self.compute_loss_and_gradients(X_query, y_query, adapted_params)
                    total_loss += loss
                
                avg_loss = total_loss / len(meta_batch)
                losses.append(avg_loss)
                print(f"Epoch {epoch}: Loss = {avg_loss:.4f}")
        
        return losses
    
    def evaluate_adaptation(self, test_tasks):
        """적응 성능 평가"""
        accuracies = []
        
        for task in test_tasks:
            X_support, y_support, X_query, y_query = task
            
            # 태스크 적응
            adapted_params = self.inner_update(X_support, y_support, self.params)
            
            # 예측
            predictions, _ = self.forward(X_query, adapted_params)
            pred_labels = (predictions > 0.5).astype(int).flatten()
            
            accuracy = accuracy_score(y_query, pred_labels)
            accuracies.append(accuracy)
        
        return accuracies

# MAML 실습을 위한 이진 분류 데이터 생성
print("3.1 MAML용 이진 분류 데이터 생성")

def generate_binary_classification_tasks(n_tasks=100, n_features=10):
    """MAML용 이진 분류 태스크 생성"""
    tasks = []
    
    for _ in range(n_tasks):
        # 두 클래스의 중심점
        center1 = np.random.uniform(-2, 2, n_features)
        center2 = center1 + np.random.uniform(1, 3, n_features) * np.random.choice([-1, 1], n_features)
        
        # Support set
        n_support = 10
        support_class1 = np.random.multivariate_normal(center1, np.eye(n_features) * 0.5, n_support)
        support_class2 = np.random.multivariate_normal(center2, np.eye(n_features) * 0.5, n_support)
        
        X_support = np.vstack([support_class1, support_class2])
        y_support = np.hstack([np.zeros(n_support), np.ones(n_support)])
        
        # Query set
        n_query = 20
        query_class1 = np.random.multivariate_normal(center1, np.eye(n_features) * 0.5, n_query)
        query_class2 = np.random.multivariate_normal(center2, np.eye(n_features) * 0.5, n_query)
        
        X_query = np.vstack([query_class1, query_class2])
        y_query = np.hstack([np.zeros(n_query), np.ones(n_query)])
        
        # 데이터 섞기
        support_indices = np.random.permutation(len(X_support))
        query_indices = np.random.permutation(len(X_query))
        
        X_support = X_support[support_indices]
        y_support = y_support[support_indices]
        X_query = X_query[query_indices]
        y_query = y_query[query_indices]
        
        tasks.append((X_support, y_support, X_query, y_query))
    
    return tasks

# MAML 데이터 생성
maml_tasks = generate_binary_classification_tasks(n_tasks=200, n_features=8)
print(f"생성된 MAML 태스크: {len(maml_tasks)}개")

# 데이터 분할
n_train_tasks = 150
train_tasks = maml_tasks[:n_train_tasks]
test_tasks = maml_tasks[n_train_tasks:]

print(f"학습 태스크: {len(train_tasks)}개")
print(f"테스트 태스크: {len(test_tasks)}개")

# MAML 모델 학습
print("\n3.2 MAML 모델 학습")

maml_model = SimpleMAML(input_dim=8, hidden_dim=32, output_dim=1, 
                       inner_lr=0.01, meta_lr=0.001)

# 학습
losses = maml_model.train_maml(train_tasks, n_epochs=200, batch_size=8)

# 학습 곡선 시각화
plt.figure(figsize=(10, 6))
plt.plot(range(0, len(losses)*20, 20), losses, 'b-', linewidth=2)
plt.title('MAML 학습 곡선')
plt.xlabel('Epoch')
plt.ylabel('Meta Loss')
plt.grid(True, alpha=0.3)
plt.show()

# MAML 평가
print("\n3.3 MAML 성능 평가")
maml_accuracies = maml_model.evaluate_adaptation(test_tasks)

print(f"MAML 평균 정확도: {np.mean(maml_accuracies):.3f} ± {np.std(maml_accuracies):.3f}")

# 4. 메트릭 학습 (Metric Learning)
print("\n\n4. 메트릭 학습 (Metric Learning)")
print("-" * 50)

class MetricLearning:
    """메트릭 학습 클래스"""
    
    def __init__(self, input_dim, embedding_dim=32):
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.embedding_network = self._build_embedding_network()
    
    def _build_embedding_network(self):
        """임베딩 네트워크 구축"""
        model = keras.Sequential([
            layers.Dense(64, activation='relu', input_shape=(self.input_dim,)),
            layers.Dropout(0.3),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(self.embedding_dim, activation='linear'),
            layers.Lambda(lambda x: tf.nn.l2_normalize(x, axis=1))  # L2 정규화
        ])
        
        return model
    
    def triplet_loss(self, anchor, positive, negative, margin=1.0):
        """트리플릿 손실 함수"""
        anchor_emb = self.embedding_network(anchor)
        positive_emb = self.embedding_network(positive)
        negative_emb = self.embedding_network(negative)
        
        pos_dist = tf.reduce_sum(tf.square(anchor_emb - positive_emb), axis=1)
        neg_dist = tf.reduce_sum(tf.square(anchor_emb - negative_emb), axis=1)
        
        loss = tf.maximum(0.0, pos_dist - neg_dist + margin)
        return tf.reduce_mean(loss)
    
    def generate_triplets(self, X, y, n_triplets=1000):
        """트리플릿 생성"""
        triplets = []
        classes = np.unique(y)
        
        for _ in range(n_triplets):
            # Anchor 클래스 선택
            anchor_class = np.random.choice(classes)
            anchor_indices = np.where(y == anchor_class)[0]
            anchor_idx = np.random.choice(anchor_indices)
            
            # Positive 선택 (같은 클래스)
            positive_indices = anchor_indices[anchor_indices != anchor_idx]
            if len(positive_indices) == 0:
                continue
            positive_idx = np.random.choice(positive_indices)
            
            # Negative 선택 (다른 클래스)
            negative_classes = classes[classes != anchor_class]
            negative_class = np.random.choice(negative_classes)
            negative_indices = np.where(y == negative_class)[0]
            negative_idx = np.random.choice(negative_indices)
            
            triplets.append((anchor_idx, positive_idx, negative_idx))
        
        return triplets
    
    def train_metric_learning(self, X, y, n_epochs=50, batch_size=32):
        """메트릭 학습 훈련"""
        # 트리플릿 생성
        triplets = self.generate_triplets(X, y, n_triplets=2000)
        
        # 옵티마이저
        optimizer = keras.optimizers.Adam(learning_rate=0.001)
        
        losses = []
        
        for epoch in range(n_epochs):
            epoch_losses = []
            
            # 배치 단위로 학습
            np.random.shuffle(triplets)
            
            for i in range(0, len(triplets), batch_size):
                batch_triplets = triplets[i:i+batch_size]
                
                # 배치 데이터 준비
                anchors = np.array([X[t[0]] for t in batch_triplets])
                positives = np.array([X[t[1]] for t in batch_triplets])
                negatives = np.array([X[t[2]] for t in batch_triplets])
                
                # 그래디언트 계산 및 업데이트
                with tf.GradientTape() as tape:
                    loss = self.triplet_loss(anchors, positives, negatives)
                
                gradients = tape.gradient(loss, self.embedding_network.trainable_variables)
                optimizer.apply_gradients(zip(gradients, self.embedding_network.trainable_variables))
                
                epoch_losses.append(loss.numpy())
            
            avg_loss = np.mean(epoch_losses)
            losses.append(avg_loss)
            
            if epoch % 10 == 0:
                print(f"Epoch {epoch}: Loss = {avg_loss:.4f}")
        
        return losses
    
    def few_shot_classify(self, support_X, support_y, query_X, k=1):
        """메트릭 학습 기반 few-shot 분류"""
        # 임베딩 생성
        support_embeddings = self.embedding_network.predict(support_X, verbose=0)
        query_embeddings = self.embedding_network.predict(query_X, verbose=0)
        
        # 클래스별 프로토타입 계산
        classes = np.unique(support_y)
        prototypes = {}
        
        for cls in classes:
            class_mask = support_y == cls
            class_embeddings = support_embeddings[class_mask]
            prototypes[cls] = np.mean(class_embeddings, axis=0)
        
        # k-NN 분류
        predictions = []
        
        for query_emb in query_embeddings:
            distances = []
            for cls, prototype in prototypes.items():
                distance = np.linalg.norm(query_emb - prototype)
                distances.append((distance, cls))
            
            distances.sort()
            predictions.append(distances[0][1])
        
        return np.array(predictions)

# 메트릭 학습 실습
print("4.1 메트릭 학습을 위한 데이터 준비")

# 메트릭 학습용 데이터 생성 (더 많은 클래스)
def generate_metric_learning_data(n_classes=20, n_samples_per_class=50, n_features=16):
    """메트릭 학습용 다중 클래스 데이터 생성"""
    X_all = []
    y_all = []
    
    for class_idx in range(n_classes):
        # 각 클래스의 중심점
        center = np.random.uniform(-3, 3, n_features)
        
        # 클래스 내 데이터 생성
        class_data = np.random.multivariate_normal(
            center, np.eye(n_features) * 0.5, n_samples_per_class
        )
        
        X_all.append(class_data)
        y_all.extend([class_idx] * n_samples_per_class)
    
    X_all = np.vstack(X_all)
    y_all = np.array(y_all)
    
    return X_all, y_all

# 메트릭 학습 데이터 생성
metric_X, metric_y = generate_metric_learning_data(n_classes=15, n_samples_per_class=40, n_features=12)
print(f"메트릭 학습 데이터: {metric_X.shape}")
print(f"클래스 수: {len(np.unique(metric_y))}")

# 메트릭 학습 모델 훈련
print("\n4.2 메트릭 학습 모델 훈련")

metric_learner = MetricLearning(input_dim=12, embedding_dim=16)

# 훈련
metric_losses = metric_learner.train_metric_learning(metric_X, metric_y, n_epochs=30, batch_size=16)

# 학습 곡선
plt.figure(figsize=(10, 6))
plt.plot(metric_losses, 'g-', linewidth=2)
plt.title('메트릭 학습 곡선')
plt.xlabel('Epoch')
plt.ylabel('Triplet Loss')
plt.grid(True, alpha=0.3)
plt.show()

# 임베딩 시각화
print("\n4.3 학습된 임베딩 시각화")

embeddings = metric_learner.embedding_network.predict(metric_X, verbose=0)

# 2D 시각화를 위한 차원 축소
if embeddings.shape[1] > 2:
    pca = PCA(n_components=2, random_state=42)
    embeddings_2d = pca.fit_transform(embeddings)
else:
    embeddings_2d = embeddings

plt.figure(figsize=(12, 8))
scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                     c=metric_y, cmap='tab20', alpha=0.7, s=50)
plt.colorbar(scatter)
plt.title('학습된 임베딩 공간')
plt.xlabel('Embedding Dim 1')
plt.ylabel('Embedding Dim 2')
plt.show()

# 5. 교차 도메인 일반화
print("\n\n5. 교차 도메인 일반화")
print("-" * 50)

class DomainGeneralization:
    """도메인 일반화 클래스"""
    
    def __init__(self):
        self.domain_models = {}
        self.meta_features = {}
    
    def generate_multi_domain_data(self, n_domains=4, n_samples_per_domain=200):
        """다중 도메인 데이터 생성"""
        domains = {}
        
        for domain_id in range(n_domains):
            # 도메인별 특성 변환
            if domain_id == 0:
                # 도메인 0: 원본
                mean_shift = [0, 0]
                scale_factor = 1.0
                noise_level = 0.1
            elif domain_id == 1:
                # 도메인 1: 평균 이동
                mean_shift = [2, -1]
                scale_factor = 1.0
                noise_level = 0.1
            elif domain_id == 2:
                # 도메인 2: 스케일 변화
                mean_shift = [0, 0]
                scale_factor = 2.0
                noise_level = 0.15
            else:
                # 도메인 3: 노이즈 증가
                mean_shift = [1, 1]
                scale_factor = 1.5
                noise_level = 0.3
            
            # 기본 패턴 생성
            X, y = make_classification(
                n_samples=n_samples_per_domain,
                n_features=8,
                n_informative=6,
                n_redundant=2,
                n_classes=3,
                random_state=42 + domain_id
            )
            
            # 도메인 변환 적용
            X = X * scale_factor
            X[:, 0] += mean_shift[0]
            X[:, 1] += mean_shift[1]
            X += np.random.normal(0, noise_level, X.shape)
            
            domains[f'domain_{domain_id}'] = {
                'X': X,
                'y': y,
                'domain_id': domain_id
            }
        
        return domains
    
    def extract_domain_meta_features(self, X, y):
        """도메인 메타 특성 추출"""
        meta_features = {}
        
        # 통계적 특성
        meta_features['mean_feature'] = np.mean(X, axis=0)
        meta_features['std_feature'] = np.std(X, axis=0)
        meta_features['skew_feature'] = np.mean((X - np.mean(X, axis=0))**3, axis=0) / (np.std(X, axis=0)**3 + 1e-8)
        
        # 클래스 분포
        class_counts = np.bincount(y)
        class_probs = class_counts / len(y)
        meta_features['class_distribution'] = class_probs
        
        # 클래스 간 거리
        class_centers = []
        for cls in np.unique(y):
            class_mask = y == cls
            class_center = np.mean(X[class_mask], axis=0)
            class_centers.append(class_center)
        
        if len(class_centers) > 1:
            inter_class_distances = []
            for i in range(len(class_centers)):
                for j in range(i+1, len(class_centers)):
                    dist = np.linalg.norm(class_centers[i] - class_centers[j])
                    inter_class_distances.append(dist)
            meta_features['avg_inter_class_distance'] = np.mean(inter_class_distances)
        else:
            meta_features['avg_inter_class_distance'] = 0
        
        return meta_features
    
    def train_domain_specific_models(self, domains):
        """도메인별 모델 학습"""
        domain_performances = {}
        
        for domain_name, domain_data in domains.items():
            X, y = domain_data['X'], domain_data['y']
            
            # 데이터 분할
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.3, random_state=42, stratify=y
            )
            
            # 모델 학습
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            
            # 성능 평가
            train_acc = model.score(X_train, y_train)
            test_acc = model.score(X_test, y_test)
            
            self.domain_models[domain_name] = model
            domain_performances[domain_name] = {
                'train_acc': train_acc,
                'test_acc': test_acc
            }
            
            # 메타 특성 추출
            self.meta_features[domain_name] = self.extract_domain_meta_features(X_train, y_train)
        
        return domain_performances
    
    def cross_domain_evaluation(self, domains):
        """교차 도메인 평가"""
        results = []
        domain_names = list(domains.keys())
        
        for source_domain in domain_names:
            source_model = self.domain_models[source_domain]
            
            for target_domain in domain_names:
                target_X = domains[target_domain]['X']
                target_y = domains[target_domain]['y']
                
                # 예측
                predictions = source_model.predict(target_X)
                accuracy = accuracy_score(target_y, predictions)
                
                results.append({
                    'source': source_domain,
                    'target': target_domain,
                    'accuracy': accuracy
                })
        
        return pd.DataFrame(results)
    
    def visualize_domain_shift(self, domains):
        """도메인 이동 시각화"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.ravel()
        
        domain_names = list(domains.keys())
        colors = ['red', 'blue', 'green', 'orange']
        
        for idx, domain_name in enumerate(domain_names):
            if idx >= len(axes):
                break
                
            ax = axes[idx]
            X = domains[domain_name]['X']
            y = domains[domain_name]['y']
            
            # 2D 투영
            pca = PCA(n_components=2, random_state=42)
            X_2d = pca.fit_transform(X)
            
            for class_idx in np.unique(y):
                class_mask = y == class_idx
                ax.scatter(X_2d[class_mask, 0], X_2d[class_mask, 1], 
                          alpha=0.6, s=30, label=f'Class {class_idx}')
            
            ax.set_title(f'{domain_name.upper()}')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

# 교차 도메인 일반화 실습
print("5.1 다중 도메인 데이터 생성")

domain_gen = DomainGeneralization()
domains = domain_gen.generate_multi_domain_data(n_domains=4, n_samples_per_domain=300)

print("생성된 도메인:")
for domain_name, domain_data in domains.items():
    print(f"{domain_name}: {domain_data['X'].shape}, 클래스 {len(np.unique(domain_data['y']))}개")

# 도메인 시각화
domain_gen.visualize_domain_shift(domains)

# 도메인별 모델 학습
print("\n5.2 도메인별 모델 학습")
domain_performances = domain_gen.train_domain_specific_models(domains)

for domain, perf in domain_performances.items():
    print(f"{domain}: Train={perf['train_acc']:.3f}, Test={perf['test_acc']:.3f}")

# 교차 도메인 평가
print("\n5.3 교차 도메인 평가")
cross_domain_results = domain_gen.cross_domain_evaluation(domains)

# 교차 도메인 성능 히트맵
pivot_results = cross_domain_results.pivot(index='source', columns='target', values='accuracy')

plt.figure(figsize=(10, 8))
sns.heatmap(pivot_results, annot=True, cmap='viridis', fmt='.3f')
plt.title('교차 도메인 성능 매트릭스')
plt.xlabel('타겟 도메인')
plt.ylabel('소스 도메인')
plt.show()

# 도메인 간 성능 분석
print("\n도메인 간 성능 분석:")
print("대각선 (도메인 내): 모델이 같은 도메인에서 평가")
print("비대각선 (도메인 간): 모델이 다른 도메인에서 평가")

within_domain = cross_domain_results[cross_domain_results['source'] == cross_domain_results['target']]
across_domain = cross_domain_results[cross_domain_results['source'] != cross_domain_results['target']]

print(f"도메인 내 평균 성능: {within_domain['accuracy'].mean():.3f}")
print(f"도메인 간 평균 성능: {across_domain['accuracy'].mean():.3f}")
print(f"일반화 갭: {within_domain['accuracy'].mean() - across_domain['accuracy'].mean():.3f}")

print("\n" + "="*60)
print("Week 9: 메타 학습 완료!")
print("="*60)

print("\n주요 학습 내용:")
print("1. Few-shot 학습의 기본 개념과 데이터 구조")
print("2. 기본 메타 학습 알고리즘 (프로토타입, 관계 네트워크)")
print("3. MAML (Model-Agnostic Meta-Learning) 구현")
print("4. 메트릭 학습과 임베딩 공간 최적화")
print("5. 교차 도메인 일반화와 도메인 적응")

print("\n실무 활용 팁:")
print("• 소량 데이터 문제에서 few-shot 학습 활용")
print("• 새로운 태스크에 빠른 적응이 필요한 상황에서 MAML 적용")
print("• 유사도 기반 분류에서 메트릭 학습 사용")
print("• 다양한 환경에서 일관된 성능을 위한 도메인 일반화 기법 적용")