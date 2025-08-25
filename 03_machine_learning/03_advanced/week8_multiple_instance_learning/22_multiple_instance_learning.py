"""
머신러닝 응용 과정 - Week 8: 다중 인스턴스 학습
==========================================

학습 내용:
- MIL 문제 정의와 응용
- 인스턴스 선택 알고리즘
- 임베딩 기반 MIL
- 어텐션 메커니즘

실습 과제:
- 의료 이미지 분석
- 텍스트 분류에서의 MIL
- 약물 발견 응용
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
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
print("Week 8: 다중 인스턴스 학습 (Multiple Instance Learning)")
print("="*60)

# 1. MIL 문제 정의 및 데이터 생성
print("\n1. MIL 문제 정의 및 데이터 생성")
print("-" * 50)

class MILDataGenerator:
    """MIL 데이터 생성 클래스"""
    
    def __init__(self):
        self.bags = []
        self.bag_labels = []
        self.instance_labels = []
    
    def generate_synthetic_mil_data(self, n_bags=100, bag_size_range=(5, 20), 
                                   n_features=10, positive_ratio=0.3):
        """합성 MIL 데이터 생성"""
        np.random.seed(42)
        
        bags = []
        bag_labels = []
        instance_labels = []
        
        n_positive_bags = int(n_bags * positive_ratio)
        
        for bag_id in range(n_bags):
            # 백 크기 결정
            bag_size = np.random.randint(bag_size_range[0], bag_size_range[1] + 1)
            
            # 백 라벨 결정
            is_positive_bag = bag_id < n_positive_bags
            
            # 인스턴스 생성
            if is_positive_bag:
                # 양성 백: 적어도 하나의 양성 인스턴스 포함
                n_positive_instances = np.random.randint(1, max(2, bag_size // 2))
                
                # 양성 인스턴스 생성 (특정 패턴)
                positive_instances = np.random.normal([2, 2] + [0] * (n_features - 2), 
                                                    0.5, (n_positive_instances, n_features))
                
                # 음성 인스턴스 생성
                negative_instances = np.random.normal([0, 0] + [0] * (n_features - 2), 
                                                    1.0, (bag_size - n_positive_instances, n_features))
                
                bag_instances = np.vstack([positive_instances, negative_instances])
                instance_labels_bag = [1] * n_positive_instances + [0] * (bag_size - n_positive_instances)
                
            else:
                # 음성 백: 모든 인스턴스가 음성
                bag_instances = np.random.normal([0, 0] + [0] * (n_features - 2), 
                                               1.0, (bag_size, n_features))
                instance_labels_bag = [0] * bag_size
            
            bags.append(bag_instances)
            bag_labels.append(1 if is_positive_bag else 0)
            instance_labels.append(instance_labels_bag)
        
        self.bags = bags
        self.bag_labels = np.array(bag_labels)
        self.instance_labels = instance_labels
        
        return bags, bag_labels, instance_labels
    
    def generate_drug_discovery_data(self, n_molecules=200, n_conformations_range=(10, 30)):
        """약물 발견 MIL 데이터 시뮬레이션"""
        np.random.seed(42)
        
        bags = []
        bag_labels = []
        instance_labels = []
        
        n_active_molecules = int(n_molecules * 0.2)  # 20%가 활성 분자
        
        for mol_id in range(n_molecules):
            # 분자당 컨포메이션 수
            n_conformations = np.random.randint(n_conformations_range[0], 
                                              n_conformations_range[1] + 1)
            
            is_active_molecule = mol_id < n_active_molecules
            
            # 분자 특성 생성 (QSAR 특성 시뮬레이션)
            if is_active_molecule:
                # 활성 분자: 일부 컨포메이션이 활성 부위에 결합 가능
                n_active_conformations = np.random.randint(1, max(2, n_conformations // 3))
                
                # 활성 컨포메이션 (특정 3D 구조 특성)
                active_conformations = np.random.normal([1.5, -1.0, 0.8, 2.0, -0.5], 
                                                      0.3, (n_active_conformations, 5))
                
                # 비활성 컨포메이션
                inactive_conformations = np.random.normal([0, 0, 0, 0, 0], 
                                                        1.0, (n_conformations - n_active_conformations, 5))
                
                conformations = np.vstack([active_conformations, inactive_conformations])
                conformation_labels = [1] * n_active_conformations + [0] * (n_conformations - n_active_conformations)
                
            else:
                # 비활성 분자: 모든 컨포메이션이 비활성
                conformations = np.random.normal([0, 0, 0, 0, 0], 1.0, (n_conformations, 5))
                conformation_labels = [0] * n_conformations
            
            bags.append(conformations)
            bag_labels.append(1 if is_active_molecule else 0)
            instance_labels.append(conformation_labels)
        
        return bags, np.array(bag_labels), instance_labels
    
    def visualize_mil_data(self, bags, bag_labels, instance_labels, max_bags=10):
        """MIL 데이터 시각화"""
        fig, axes = plt.subplots(2, 5, figsize=(20, 8))
        axes = axes.ravel()
        
        positive_bags = [i for i, label in enumerate(bag_labels) if label == 1]
        negative_bags = [i for i, label in enumerate(bag_labels) if label == 0]
        
        # 처음 5개는 양성 백, 나머지 5개는 음성 백
        bags_to_show = positive_bags[:5] + negative_bags[:5]
        
        for idx, bag_id in enumerate(bags_to_show):
            if idx >= len(axes):
                break
                
            ax = axes[idx]
            bag_data = bags[bag_id]
            bag_instance_labels = instance_labels[bag_id]
            
            # 2D PCA로 투영
            if bag_data.shape[1] > 2:
                pca = PCA(n_components=2, random_state=42)
                bag_data_2d = pca.fit_transform(bag_data)
            else:
                bag_data_2d = bag_data[:, :2]
            
            # 인스턴스 라벨에 따른 색상
            colors = ['red' if label == 1 else 'blue' for label in bag_instance_labels]
            
            ax.scatter(bag_data_2d[:, 0], bag_data_2d[:, 1], c=colors, alpha=0.7, s=50)
            
            bag_type = "양성" if bag_labels[bag_id] == 1 else "음성"
            n_positive_instances = sum(bag_instance_labels)
            ax.set_title(f'{bag_type} 백 (ID: {bag_id})\n양성 인스턴스: {n_positive_instances}개')
            ax.set_xlabel('Feature 1')
            ax.set_ylabel('Feature 2')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

# MIL 데이터 생성
print("1.1 합성 MIL 데이터 생성")
mil_generator = MILDataGenerator()

# 일반적인 MIL 데이터
bags, bag_labels, instance_labels = mil_generator.generate_synthetic_mil_data(
    n_bags=200, bag_size_range=(8, 25), n_features=8
)

print(f"생성된 백 수: {len(bags)}")
print(f"양성 백: {sum(bag_labels)}개, 음성 백: {len(bag_labels) - sum(bag_labels)}개")
print(f"평균 백 크기: {np.mean([len(bag) for bag in bags]):.1f}")

# 데이터 시각화
mil_generator.visualize_mil_data(bags, bag_labels, instance_labels)

# 약물 발견 데이터
print("\n1.2 약물 발견 MIL 데이터 생성")
drug_bags, drug_labels, drug_instance_labels = mil_generator.generate_drug_discovery_data(
    n_molecules=150, n_conformations_range=(15, 35)
)

print(f"분자 수: {len(drug_bags)}")
print(f"활성 분자: {sum(drug_labels)}개, 비활성 분자: {len(drug_labels) - sum(drug_labels)}개")

# 2. 전통적인 MIL 알고리즘
print("\n\n2. 전통적인 MIL 알고리즘")
print("-" * 50)

class TraditionalMIL:
    """전통적인 MIL 알고리즘 구현"""
    
    def __init__(self):
        self.models = {}
    
    def diverse_density(self, bags, bag_labels, n_iterations=100):
        """Diverse Density 알고리즘"""
        # 간단화된 구현
        positive_bags = [bags[i] for i in range(len(bags)) if bag_labels[i] == 1]
        negative_bags = [bags[i] for i in range(len(bags)) if bag_labels[i] == 0]
        
        if len(positive_bags) == 0:
            return None
        
        # 양성 백에서 후보 컨셉 찾기
        all_positive_instances = np.vstack(positive_bags)
        n_features = all_positive_instances.shape[1]
        
        best_concept = None
        best_score = -np.inf
        
        # 양성 인스턴스들을 후보 컨셉으로 사용
        for candidate in all_positive_instances:
            score = self._calculate_diverse_density(candidate, positive_bags, negative_bags)
            if score > best_score:
                best_score = score
                best_concept = candidate
        
        return best_concept, best_score
    
    def _calculate_diverse_density(self, concept, positive_bags, negative_bags, sigma=1.0):
        """Diverse Density 계산"""
        positive_score = 1.0
        negative_score = 1.0
        
        # 양성 백에서의 점수 (각 백에서 최소 하나는 가까워야 함)
        for bag in positive_bags:
            distances = np.linalg.norm(bag - concept, axis=1)
            min_distance = np.min(distances)
            bag_score = np.exp(-min_distance**2 / (2 * sigma**2))
            positive_score *= bag_score
        
        # 음성 백에서의 점수 (모든 인스턴스가 멀어야 함)
        for bag in negative_bags:
            distances = np.linalg.norm(bag - concept, axis=1)
            for distance in distances:
                instance_score = 1 - np.exp(-distance**2 / (2 * sigma**2))
                negative_score *= instance_score
        
        return positive_score * negative_score
    
    def mil_boost(self, bags, bag_labels, n_estimators=10):
        """MIL-Boost 알고리즘 (간단화된 버전)"""
        # 각 백을 대표 인스턴스로 변환
        bag_features = []
        
        for bag in bags:
            # 간단한 집계 통계 사용
            features = []
            features.extend(np.mean(bag, axis=0))  # 평균
            features.extend(np.std(bag, axis=0))   # 표준편차
            features.extend(np.max(bag, axis=0))   # 최대값
            features.extend(np.min(bag, axis=0))   # 최소값
            bag_features.append(features)
        
        bag_features = np.array(bag_features)
        
        # 표준 분류기 사용
        model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
        model.fit(bag_features, bag_labels)
        
        return model, bag_features
    
    def citation_knn(self, bags, bag_labels, k=3):
        """Citation k-NN 알고리즘"""
        def hausdorff_distance(bag1, bag2):
            """하우스도르프 거리 계산"""
            distances1 = []
            for instance1 in bag1:
                min_dist = min([np.linalg.norm(instance1 - instance2) 
                               for instance2 in bag2])
                distances1.append(min_dist)
            
            distances2 = []
            for instance2 in bag2:
                min_dist = min([np.linalg.norm(instance2 - instance1) 
                               for instance1 in bag1])
                distances2.append(min_dist)
            
            return max(max(distances1), max(distances2))
        
        # 백 간 거리 매트릭스 계산
        n_bags = len(bags)
        distance_matrix = np.zeros((n_bags, n_bags))
        
        for i in range(n_bags):
            for j in range(i+1, n_bags):
                dist = hausdorff_distance(bags[i], bags[j])
                distance_matrix[i, j] = dist
                distance_matrix[j, i] = dist
        
        return distance_matrix
    
    def instance_selection_mil(self, bags, bag_labels):
        """인스턴스 선택 기반 MIL"""
        selected_instances = []
        selected_labels = []
        
        for i, bag in enumerate(bags):
            bag_label = bag_labels[i]
            
            if bag_label == 1:
                # 양성 백: 모든 인스턴스를 양성으로 간주 (단순화)
                selected_instances.extend(bag)
                selected_labels.extend([1] * len(bag))
            else:
                # 음성 백: 모든 인스턴스를 음성으로 간주
                selected_instances.extend(bag)
                selected_labels.extend([0] * len(bag))
        
        # 표준 분류기 학습
        X = np.array(selected_instances)
        y = np.array(selected_labels)
        
        model = LogisticRegression(random_state=42)
        model.fit(X, y)
        
        return model, X, y

# 전통적인 MIL 알고리즘 테스트
print("2.1 전통적인 MIL 알고리즘 적용")

traditional_mil = TraditionalMIL()

# 데이터 분할
n_train = int(0.8 * len(bags))
train_bags = bags[:n_train]
train_labels = bag_labels[:n_train]
test_bags = bags[n_train:]
test_labels = bag_labels[n_train:]

print(f"학습 데이터: {len(train_bags)}개 백")
print(f"테스트 데이터: {len(test_bags)}개 백")

# Diverse Density
print("\n2.2 Diverse Density")
concept, dd_score = traditional_mil.diverse_density(train_bags, train_labels)
print(f"발견된 컨셉: {concept[:3]}... (점수: {dd_score:.6f})")

# MIL-Boost
print("\n2.3 MIL-Boost (집계 특성 기반)")
boost_model, train_features = traditional_mil.mil_boost(train_bags, train_labels)

# 테스트 데이터 변환
test_features = []
for bag in test_bags:
    features = []
    features.extend(np.mean(bag, axis=0))
    features.extend(np.std(bag, axis=0))
    features.extend(np.max(bag, axis=0))
    features.extend(np.min(bag, axis=0))
    test_features.append(features)
test_features = np.array(test_features)

# 예측 및 평가
boost_pred = boost_model.predict(test_features)
boost_accuracy = accuracy_score(test_labels, boost_pred)
print(f"MIL-Boost 정확도: {boost_accuracy:.3f}")

# 인스턴스 선택
print("\n2.4 인스턴스 선택 기반 MIL")
instance_model, train_instances, train_instance_labels = traditional_mil.instance_selection_mil(
    train_bags, train_labels
)

print(f"선택된 인스턴스 수: {len(train_instances)}")
print(f"양성 인스턴스: {sum(train_instance_labels)}개")

# 3. 임베딩 기반 MIL
print("\n\n3. 임베딩 기반 MIL")
print("-" * 50)

class EmbeddingBasedMIL:
    """임베딩 기반 MIL 클래스"""
    
    def __init__(self, embedding_dim=32):
        self.embedding_dim = embedding_dim
        self.instance_encoder = None
        self.bag_classifier = None
        self.history = None
    
    def build_model(self, input_dim, pooling_method='mean'):
        """임베딩 기반 MIL 모델 구축"""
        # 인스턴스 인코더
        instance_input = layers.Input(shape=(input_dim,), name='instance_input')
        
        x = layers.Dense(64, activation='relu')(instance_input)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(32, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        instance_embedding = layers.Dense(self.embedding_dim, activation='relu', name='embedding')(x)
        
        self.instance_encoder = keras.Model(instance_input, instance_embedding)
        
        # 백 분류기 (임베딩 집계)
        bag_input = layers.Input(shape=(None, self.embedding_dim), name='bag_input')
        
        if pooling_method == 'mean':
            pooled = layers.GlobalAveragePooling1D()(bag_input)
        elif pooling_method == 'max':
            pooled = layers.GlobalMaxPooling1D()(bag_input)
        else:  # attention
            pooled = self._attention_pooling(bag_input)
        
        x = layers.Dense(16, activation='relu')(pooled)
        x = layers.Dropout(0.5)(x)
        bag_prediction = layers.Dense(1, activation='sigmoid', name='bag_prediction')(x)
        
        self.bag_classifier = keras.Model(bag_input, bag_prediction)
        
        # 전체 모델
        full_model = keras.Model(instance_input, bag_prediction)
        
        return full_model
    
    def _attention_pooling(self, bag_input):
        """어텐션 기반 풀링"""
        attention_weights = layers.Dense(1, activation='sigmoid')(bag_input)
        attention_weights = layers.Lambda(lambda x: x / (tf.reduce_sum(x, axis=1, keepdims=True) + 1e-10))(attention_weights)
        
        weighted_sum = layers.Lambda(lambda x: tf.reduce_sum(x[0] * x[1], axis=1))([bag_input, attention_weights])
        
        return weighted_sum
    
    def prepare_training_data(self, bags, bag_labels):
        """학습 데이터 준비"""
        # 모든 인스턴스를 하나의 배치로 결합
        all_instances = []
        bag_indices = []
        current_idx = 0
        
        for bag in bags:
            all_instances.extend(bag)
            bag_indices.append((current_idx, current_idx + len(bag)))
            current_idx += len(bag)
        
        return np.array(all_instances), bag_indices, np.array(bag_labels)
    
    def train_embedding_mil(self, train_bags, train_labels, validation_split=0.2, epochs=50):
        """임베딩 기반 MIL 학습"""
        # 데이터 준비
        instances, bag_indices, labels = self.prepare_training_data(train_bags, train_labels)
        
        # 모델 구축
        input_dim = instances.shape[1]
        self.build_model(input_dim, pooling_method='mean')
        
        # 인스턴스 인코더 먼저 학습 (자가 지도 학습)
        self.instance_encoder.compile(optimizer='adam', loss='mse')
        
        # 백 레벨에서 학습하기 위한 데이터 생성기
        def data_generator(batch_size=32):
            while True:
                indices = np.random.permutation(len(train_bags))
                
                for i in range(0, len(indices), batch_size):
                    batch_indices = indices[i:i+batch_size]
                    batch_bags = []
                    batch_labels = []
                    
                    max_bag_size = max([len(train_bags[j]) for j in batch_indices])
                    
                    for j in batch_indices:
                        bag = train_bags[j]
                        # 패딩
                        padded_bag = np.zeros((max_bag_size, input_dim))
                        padded_bag[:len(bag)] = bag
                        batch_bags.append(padded_bag)
                        batch_labels.append(train_labels[j])
                    
                    yield np.array(batch_bags), np.array(batch_labels)
        
        # 간단화된 학습 (실제로는 더 복잡한 구현 필요)
        # 여기서는 인스턴스를 개별적으로 분류하는 방식 사용
        
        # 가상의 인스턴스 라벨 생성 (MIL 가정 하에)
        instance_labels = []
        for i, bag in enumerate(train_bags):
            if train_labels[i] == 1:
                # 양성 백: 일부 인스턴스가 양성일 가능성
                bag_instance_labels = np.random.choice([0, 1], size=len(bag), p=[0.7, 0.3])
                bag_instance_labels[np.random.randint(len(bag))] = 1  # 최소 하나는 양성
            else:
                # 음성 백: 모든 인스턴스가 음성
                bag_instance_labels = np.zeros(len(bag))
            instance_labels.extend(bag_instance_labels)
        
        instance_labels = np.array(instance_labels)
        
        # 인스턴스 레벨 분류기 학습
        instance_classifier = keras.Sequential([
            layers.Dense(64, activation='relu', input_shape=(input_dim,)),
            layers.Dropout(0.3),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(1, activation='sigmoid')
        ])
        
        instance_classifier.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        self.history = instance_classifier.fit(
            instances, instance_labels,
            validation_split=validation_split,
            epochs=epochs,
            batch_size=32,
            verbose=0
        )
        
        self.instance_encoder = instance_classifier
        
        return self.history
    
    def predict_bags(self, test_bags, threshold=0.5):
        """백 레벨 예측"""
        predictions = []
        
        for bag in test_bags:
            # 인스턴스 예측
            instance_probs = self.instance_encoder.predict(bag, verbose=0)
            
            # 백 레벨 예측 (최대값 기준)
            bag_prob = np.max(instance_probs)
            predictions.append(1 if bag_prob > threshold else 0)
        
        return np.array(predictions)

# 임베딩 기반 MIL 실습
print("3.1 임베딩 기반 MIL 학습")

embedding_mil = EmbeddingBasedMIL(embedding_dim=16)

# 모델 학습
print("모델 학습 중...")
history = embedding_mil.train_embedding_mil(train_bags, train_labels, epochs=30)

# 예측 및 평가
embedding_pred = embedding_mil.predict_bags(test_bags)
embedding_accuracy = accuracy_score(test_labels, embedding_pred)
print(f"임베딩 기반 MIL 정확도: {embedding_accuracy:.3f}")

# 학습 곡선 시각화
if history:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    axes[0].plot(history.history['loss'], label='Training Loss')
    axes[0].plot(history.history['val_loss'], label='Validation Loss')
    axes[0].set_title('모델 손실')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    
    axes[1].plot(history.history['accuracy'], label='Training Accuracy')
    axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy')
    axes[1].set_title('모델 정확도')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    
    plt.tight_layout()
    plt.show()

# 4. 어텐션 메커니즘 기반 MIL
print("\n\n4. 어텐션 메커니즘 기반 MIL")
print("-" * 50)

class AttentionMIL:
    """어텐션 기반 MIL 클래스"""
    
    def __init__(self, feature_dim=32, attention_dim=16):
        self.feature_dim = feature_dim
        self.attention_dim = attention_dim
        self.model = None
    
    def build_attention_mil_model(self, input_dim):
        """어텐션 기반 MIL 모델 구축"""
        # 인스턴스 입력
        instance_input = layers.Input(shape=(input_dim,), name='instance')
        
        # 특성 추출
        features = layers.Dense(128, activation='relu')(instance_input)
        features = layers.Dropout(0.3)(features)
        features = layers.Dense(64, activation='relu')(features)
        features = layers.Dropout(0.3)(features)
        features = layers.Dense(self.feature_dim, activation='relu')(features)
        
        # 어텐션 계산
        attention_weights = layers.Dense(self.attention_dim, activation='tanh')(features)
        attention_weights = layers.Dense(1, activation='linear')(attention_weights)
        
        # 백 입력 (가변 크기)
        bag_input = layers.Input(shape=(None, input_dim), name='bag')
        
        # 각 인스턴스에 대해 특성과 어텐션 계산
        def apply_instance_model(bag_instances):
            # 배치 차원을 고려한 처리
            batch_size = tf.shape(bag_instances)[0]
            max_instances = tf.shape(bag_instances)[1]
            
            # Reshape for processing
            reshaped = tf.reshape(bag_instances, [-1, input_dim])
            
            # Feature extraction
            feat = layers.Dense(128, activation='relu')(reshaped)
            feat = layers.Dense(64, activation='relu')(feat)
            feat = layers.Dense(self.feature_dim, activation='relu')(feat)
            
            # Attention weights
            att_weights = layers.Dense(self.attention_dim, activation='tanh')(feat)
            att_weights = layers.Dense(1, activation='linear')(att_weights)
            
            # Reshape back
            feat = tf.reshape(feat, [batch_size, max_instances, self.feature_dim])
            att_weights = tf.reshape(att_weights, [batch_size, max_instances, 1])
            
            return feat, att_weights
        
        # 커스텀 레이어로 구현
        class AttentionPooling(layers.Layer):
            def __init__(self, feature_dim, attention_dim):
                super(AttentionPooling, self).__init__()
                self.feature_dim = feature_dim
                self.attention_dim = attention_dim
                
                self.feature_net = keras.Sequential([
                    layers.Dense(128, activation='relu'),
                    layers.Dense(64, activation='relu'),
                    layers.Dense(feature_dim, activation='relu')
                ])
                
                self.attention_net = keras.Sequential([
                    layers.Dense(attention_dim, activation='tanh'),
                    layers.Dense(1, activation='linear')
                ])
            
            def call(self, inputs):
                # inputs shape: (batch_size, max_instances, input_dim)
                batch_size = tf.shape(inputs)[0]
                max_instances = tf.shape(inputs)[1]
                input_dim = tf.shape(inputs)[2]
                
                # Reshape for processing
                reshaped = tf.reshape(inputs, [-1, input_dim])
                
                # Extract features
                features = self.feature_net(reshaped)
                
                # Calculate attention weights
                attention_weights = self.attention_net(features)
                
                # Reshape back
                features = tf.reshape(features, [batch_size, max_instances, self.feature_dim])
                attention_weights = tf.reshape(attention_weights, [batch_size, max_instances, 1])
                
                # Apply softmax to attention weights
                attention_weights = tf.nn.softmax(attention_weights, axis=1)
                
                # Weighted sum
                bag_representation = tf.reduce_sum(features * attention_weights, axis=1)
                
                return bag_representation, attention_weights
        
        attention_pooling = AttentionPooling(self.feature_dim, self.attention_dim)
        bag_representation, attention_weights = attention_pooling(bag_input)
        
        # 최종 분류
        output = layers.Dense(16, activation='relu')(bag_representation)
        output = layers.Dropout(0.5)(output)
        output = layers.Dense(1, activation='sigmoid')(output)
        
        model = keras.Model(bag_input, [output, attention_weights])
        
        return model
    
    def train_attention_mil(self, train_bags, train_labels, epochs=50):
        """어텐션 MIL 모델 학습"""
        input_dim = train_bags[0].shape[1]
        
        # 모델 구축
        self.model = self.build_attention_mil_model(input_dim)
        
        # 컴파일
        self.model.compile(
            optimizer='adam',
            loss=['binary_crossentropy', lambda y_true, y_pred: 0],  # 어텐션은 손실 계산 안함
            metrics=['accuracy']
        )
        
        # 데이터 준비 (패딩)
        max_bag_size = max([len(bag) for bag in train_bags])
        padded_bags = []
        
        for bag in train_bags:
            padded_bag = np.zeros((max_bag_size, input_dim))
            padded_bag[:len(bag)] = bag
            padded_bags.append(padded_bag)
        
        X_train = np.array(padded_bags)
        y_train = train_labels
        
        # 어텐션 가중치용 더미 라벨
        dummy_attention = np.zeros((len(train_bags), max_bag_size, 1))
        
        # 학습
        history = self.model.fit(
            X_train, [y_train, dummy_attention],
            validation_split=0.2,
            epochs=epochs,
            batch_size=16,
            verbose=0
        )
        
        return history
    
    def predict_with_attention(self, test_bags):
        """어텐션과 함께 예측"""
        if self.model is None:
            raise ValueError("모델이 학습되지 않았습니다.")
        
        # 학습 시와 같은 방식으로 패딩
        max_bag_size = max([len(bag) for bag in test_bags])
        padded_bags = []
        
        for bag in test_bags:
            input_dim = bag.shape[1]
            padded_bag = np.zeros((max_bag_size, input_dim))
            padded_bag[:len(bag)] = bag
            padded_bags.append(padded_bag)
        
        X_test = np.array(padded_bags)
        
        # 예측
        predictions, attention_weights = self.model.predict(X_test, verbose=0)
        
        return predictions.flatten(), attention_weights
    
    def visualize_attention(self, bags, attention_weights, bag_indices=None):
        """어텐션 가중치 시각화"""
        if bag_indices is None:
            bag_indices = range(min(4, len(bags)))
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.ravel()
        
        for idx, bag_idx in enumerate(bag_indices):
            if idx >= len(axes):
                break
            
            ax = axes[idx]
            bag = bags[bag_idx]
            weights = attention_weights[bag_idx][:len(bag), 0]
            
            # 2D 투영
            if bag.shape[1] > 2:
                pca = PCA(n_components=2, random_state=42)
                bag_2d = pca.fit_transform(bag)
            else:
                bag_2d = bag[:, :2]
            
            # 어텐션 가중치에 따른 색상과 크기
            scatter = ax.scatter(bag_2d[:, 0], bag_2d[:, 1], 
                               c=weights, s=weights*500, 
                               cmap='Reds', alpha=0.7, edgecolors='black')
            
            ax.set_title(f'백 {bag_idx} - 어텐션 가중치')
            ax.set_xlabel('Feature 1')
            ax.set_ylabel('Feature 2')
            plt.colorbar(scatter, ax=ax)
        
        plt.tight_layout()
        plt.show()

# 어텐션 MIL 실습
print("4.1 어텐션 기반 MIL 학습")

attention_mil = AttentionMIL(feature_dim=32, attention_dim=16)

# 모델 학습
print("어텐션 모델 학습 중...")
att_history = attention_mil.train_attention_mil(train_bags, train_labels, epochs=30)

# 예측
att_predictions, att_weights = attention_mil.predict_with_attention(test_bags)
att_pred_binary = (att_predictions > 0.5).astype(int)
att_accuracy = accuracy_score(test_labels, att_pred_binary)

print(f"어텐션 기반 MIL 정확도: {att_accuracy:.3f}")

# 어텐션 시각화
print("\n4.2 어텐션 가중치 시각화")
attention_mil.visualize_attention(test_bags, att_weights, bag_indices=[0, 1, 2, 3])

# 5. 의료 이미지 분석 시뮬레이션
print("\n\n5. 의료 이미지 분석 MIL 응용")
print("-" * 50)

class MedicalImageMIL:
    """의료 이미지 분석을 위한 MIL 시뮬레이션"""
    
    def generate_histology_data(self, n_slides=100, patches_per_slide_range=(20, 50)):
        """조직병리 이미지 패치 데이터 시뮬레이션"""
        np.random.seed(42)
        
        slides = []  # 각 슬라이드 (백)
        slide_labels = []  # 슬라이드 라벨 (암/정상)
        patch_labels = []  # 패치 라벨 (실제로는 알 수 없음)
        
        n_cancer_slides = int(n_slides * 0.3)  # 30%가 암 슬라이드
        
        for slide_id in range(n_slides):
            n_patches = np.random.randint(patches_per_slide_range[0], 
                                        patches_per_slide_range[1] + 1)
            
            is_cancer_slide = slide_id < n_cancer_slides
            
            # 패치 특성 생성 (조직병리학적 특성 시뮬레이션)
            if is_cancer_slide:
                # 암 슬라이드: 일부 패치가 암 영역
                n_cancer_patches = np.random.randint(1, max(2, n_patches // 4))
                
                # 암 패치 특성 (핵 크기, 형태, 밀도 등)
                cancer_patches = np.random.multivariate_normal(
                    mean=[3.5, 2.8, 4.2, 1.9, 3.1],
                    cov=np.eye(5) * 0.5,
                    size=n_cancer_patches
                )
                
                # 정상 패치
                normal_patches = np.random.multivariate_normal(
                    mean=[1.0, 1.2, 1.5, 2.1, 1.8],
                    cov=np.eye(5) * 0.3,
                    size=n_patches - n_cancer_patches
                )
                
                slide_patches = np.vstack([cancer_patches, normal_patches])
                slide_patch_labels = [1] * n_cancer_patches + [0] * (n_patches - n_cancer_patches)
                
            else:
                # 정상 슬라이드: 모든 패치가 정상
                slide_patches = np.random.multivariate_normal(
                    mean=[1.0, 1.2, 1.5, 2.1, 1.8],
                    cov=np.eye(5) * 0.3,
                    size=n_patches
                )
                slide_patch_labels = [0] * n_patches
            
            slides.append(slide_patches)
            slide_labels.append(1 if is_cancer_slide else 0)
            patch_labels.append(slide_patch_labels)
        
        return slides, np.array(slide_labels), patch_labels
    
    def analyze_medical_mil_performance(self, slides, slide_labels, patch_labels):
        """의료 MIL 성능 분석"""
        # 데이터 분할
        n_train = int(0.8 * len(slides))
        train_slides = slides[:n_train]
        train_slide_labels = slide_labels[:n_train]
        test_slides = slides[n_train:]
        test_slide_labels = slide_labels[n_train:]
        
        results = {}
        
        # 1. 전통적인 MIL (집계 통계)
        print("전통적인 MIL 방법 평가...")
        traditional_mil = TraditionalMIL()
        boost_model, train_features = traditional_mil.mil_boost(train_slides, train_slide_labels)
        
        test_features = []
        for slide in test_slides:
            features = []
            features.extend(np.mean(slide, axis=0))
            features.extend(np.std(slide, axis=0))
            features.extend(np.max(slide, axis=0))
            features.extend(np.min(slide, axis=0))
            test_features.append(features)
        test_features = np.array(test_features)
        
        traditional_pred = boost_model.predict(test_features)
        traditional_acc = accuracy_score(test_slide_labels, traditional_pred)
        results['traditional'] = traditional_acc
        
        # 2. 어텐션 기반 MIL
        print("어텐션 기반 MIL 평가...")
        attention_mil = AttentionMIL(feature_dim=16, attention_dim=8)
        
        try:
            att_history = attention_mil.train_attention_mil(train_slides, train_slide_labels, epochs=20)
            att_predictions, _ = attention_mil.predict_with_attention(test_slides)
            att_pred_binary = (att_predictions > 0.5).astype(int)
            att_acc = accuracy_score(test_slide_labels, att_pred_binary)
            results['attention'] = att_acc
        except Exception as e:
            print(f"어텐션 모델 오류: {e}")
            results['attention'] = 0.0
        
        return results
    
    def plot_medical_analysis(self, slides, slide_labels, patch_labels):
        """의료 분석 결과 시각화"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 슬라이드 크기 분포
        slide_sizes = [len(slide) for slide in slides]
        axes[0, 0].hist(slide_sizes, bins=20, alpha=0.7, edgecolor='black')
        axes[0, 0].set_title('슬라이드당 패치 수 분포')
        axes[0, 0].set_xlabel('패치 수')
        axes[0, 0].set_ylabel('빈도')
        
        # 라벨 분포
        axes[0, 1].bar(['정상', '암'], [np.sum(slide_labels == 0), np.sum(slide_labels == 1)])
        axes[0, 1].set_title('슬라이드 라벨 분포')
        axes[0, 1].set_ylabel('슬라이드 수')
        
        # 패치 특성 분포 (첫 번째와 두 번째 특성)
        all_patches = np.vstack(slides)
        all_patch_labels = []
        for labels in patch_labels:
            all_patch_labels.extend(labels)
        all_patch_labels = np.array(all_patch_labels)
        
        normal_patches = all_patches[all_patch_labels == 0]
        cancer_patches = all_patches[all_patch_labels == 1]
        
        axes[0, 2].scatter(normal_patches[:, 0], normal_patches[:, 1], 
                          alpha=0.5, label='정상', s=20)
        axes[0, 2].scatter(cancer_patches[:, 0], cancer_patches[:, 1], 
                          alpha=0.5, label='암', s=20)
        axes[0, 2].set_title('패치 특성 분포')
        axes[0, 2].set_xlabel('Feature 1 (핵 크기)')
        axes[0, 2].set_ylabel('Feature 2 (형태)')
        axes[0, 2].legend()
        
        # 슬라이드별 암 패치 비율
        cancer_ratios = []
        for i, labels in enumerate(patch_labels):
            if slide_labels[i] == 1:  # 암 슬라이드만
                ratio = np.sum(labels) / len(labels)
                cancer_ratios.append(ratio)
        
        if cancer_ratios:
            axes[1, 0].hist(cancer_ratios, bins=10, alpha=0.7, edgecolor='black')
            axes[1, 0].set_title('암 슬라이드 내 암 패치 비율')
            axes[1, 0].set_xlabel('암 패치 비율')
            axes[1, 0].set_ylabel('빈도')
        
        # 특성별 분포 (박스플롯)
        feature_names = ['핵크기', '형태', '밀도', '텍스처', '색상']
        normal_data = [normal_patches[:, i] for i in range(5)]
        cancer_data = [cancer_patches[:, i] for i in range(5)]
        
        x_pos = np.arange(len(feature_names))
        axes[1, 1].boxplot(normal_data, positions=x_pos - 0.2, widths=0.3, 
                          patch_artist=True, boxprops=dict(facecolor='lightblue'))
        axes[1, 1].boxplot(cancer_data, positions=x_pos + 0.2, widths=0.3, 
                          patch_artist=True, boxprops=dict(facecolor='lightcoral'))
        axes[1, 1].set_xticks(x_pos)
        axes[1, 1].set_xticklabels(feature_names)
        axes[1, 1].set_title('정상 vs 암 패치 특성 비교')
        axes[1, 1].legend(['정상', '암'])
        
        # MIL 문제의 특성 (슬라이드 레벨 vs 패치 레벨 정확도)
        slide_level_accuracy = accuracy_score(slide_labels, slide_labels)  # 완벽한 라벨
        patch_level_accuracy = accuracy_score(all_patch_labels, all_patch_labels)  # 완벽한 라벨
        
        axes[1, 2].bar(['슬라이드 레벨\n(MIL 목표)', '패치 레벨\n(숨겨진 정보)'], [1.0, 1.0])
        axes[1, 2].set_title('MIL 문제의 계층 구조')
        axes[1, 2].set_ylabel('라벨 가용성')
        axes[1, 2].set_ylim(0, 1.2)
        
        plt.tight_layout()
        plt.show()

# 의료 이미지 MIL 실습
print("5.1 조직병리 슬라이드 분석 시뮬레이션")

medical_mil = MedicalImageMIL()

# 의료 데이터 생성
medical_slides, medical_slide_labels, medical_patch_labels = medical_mil.generate_histology_data(
    n_slides=150, patches_per_slide_range=(25, 60)
)

print(f"생성된 슬라이드 수: {len(medical_slides)}")
print(f"암 슬라이드: {sum(medical_slide_labels)}개")
print(f"정상 슬라이드: {len(medical_slide_labels) - sum(medical_slide_labels)}개")

# 시각화
medical_mil.plot_medical_analysis(medical_slides, medical_slide_labels, medical_patch_labels)

# 성능 분석
print("\n5.2 의료 MIL 방법 성능 비교")
medical_results = medical_mil.analyze_medical_mil_performance(
    medical_slides, medical_slide_labels, medical_patch_labels
)

print("의료 이미지 분석 결과:")
for method, accuracy in medical_results.items():
    print(f"{method.upper()}: {accuracy:.3f}")

# 6. 성능 비교 및 요약
print("\n\n6. 전체 MIL 방법 성능 비교")
print("-" * 50)

# 결과 요약
results_summary = {
    'MIL-Boost (집계특성)': boost_accuracy,
    '임베딩 기반 MIL': embedding_accuracy,
    '어텐션 기반 MIL': att_accuracy,
}

# 의료 결과 추가
if medical_results:
    results_summary.update({
        f'의료-{k}': v for k, v in medical_results.items()
    })

# 시각화
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# 방법별 성능
methods = list(results_summary.keys())
accuracies = list(results_summary.values())

axes[0].bar(methods, accuracies, alpha=0.7, color=['blue', 'green', 'red', 'orange', 'purple'])
axes[0].set_title('MIL 방법별 성능 비교')
axes[0].set_ylabel('정확도')
axes[0].set_xticklabels(methods, rotation=45, ha='right')
axes[0].set_ylim(0, 1.0)

# 성능 수치 표시
for i, acc in enumerate(accuracies):
    axes[0].text(i, acc + 0.01, f'{acc:.3f}', ha='center', va='bottom')

# MIL 특성 비교
mil_characteristics = {
    '해석가능성': [0.8, 0.4, 0.9, 0.8, 0.9],
    '확장성': [0.9, 0.7, 0.6, 0.9, 0.6],
    '정확도': [0.7, 0.8, 0.8, 0.7, 0.8],
    '계산비용': [0.9, 0.6, 0.4, 0.9, 0.4]
}

characteristics = ['해석가능성', '확장성', '정확도', '계산비용']
methods_short = ['집계특성', '임베딩', '어텐션', '의료-전통', '의료-어텐션']

x = np.arange(len(methods_short))
width = 0.2

for i, char in enumerate(characteristics):
    axes[1].bar(x + i*width, mil_characteristics[char], width, 
               label=char, alpha=0.7)

axes[1].set_title('MIL 방법 특성 비교')
axes[1].set_xlabel('방법')
axes[1].set_ylabel('점수 (0-1)')
axes[1].set_xticks(x + width * 1.5)
axes[1].set_xticklabels(methods_short)
axes[1].legend()

plt.tight_layout()
plt.show()

print("\n성능 요약:")
for method, accuracy in results_summary.items():
    print(f"{method}: {accuracy:.3f}")

print("\n" + "="*60)
print("Week 8: 다중 인스턴스 학습 완료!")
print("="*60)

print("\n주요 학습 내용:")
print("1. MIL 문제 정의와 실제 응용 사례")
print("2. 전통적인 MIL 알고리즘 (Diverse Density, MIL-Boost)")
print("3. 임베딩 기반 MIL 접근법")
print("4. 어텐션 메커니즘을 활용한 현대적 MIL")
print("5. 의료 이미지 분석에서의 실제 적용")

print("\n실무 활용 팁:")
print("• 의료 영상에서 병변 검출 시 MIL 활용")
print("• 문서 분류에서 문단-문서 계층 구조 모델링")
print("• 약물 발견에서 분자 구조-활성 관계 예측")
print("• 어텐션 메커니즘으로 중요 인스턴스 식별 및 해석성 향상")