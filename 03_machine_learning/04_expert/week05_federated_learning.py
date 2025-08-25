"""
5주차: 연합 학습 (Federated Learning)

학습 내용:
- 연합 학습 프레임워크 (Federated Learning Framework)
- 개인정보 보호 기법 (Privacy-Preserving Techniques)
- 통신 효율적인 알고리즘 (Communication-Efficient Algorithms)
- 비동질적 데이터 처리 (Handling Non-IID Data)

실습 과제:
- 분산된 의료 데이터 학습
- 모바일 연합 학습 시뮬레이션
- 차등 프라이버시 적용
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import copy
import warnings
warnings.filterwarnings('ignore')

# 선택적 의존성 처리
try:
    import tensorflow as tf
    from tensorflow import keras
    TF_AVAILABLE = True
    print("✅ TensorFlow 사용 가능")
except ImportError:
    TF_AVAILABLE = False
    print("⚠️ TensorFlow 없음 - 기본 구현으로 대체")

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    TORCH_AVAILABLE = True
    print("✅ PyTorch 사용 가능")
except ImportError:
    TORCH_AVAILABLE = False
    print("⚠️ PyTorch 없음 - 기본 구현으로 대체")


class FederatedLearningFramework:
    """
    연합 학습 프레임워크 구현
    중앙 서버와 여러 클라이언트 간의 협력 학습
    """
    
    def __init__(self, n_clients=10, client_fraction=0.3):
        self.n_clients = n_clients
        self.client_fraction = client_fraction  # 라운드당 참여 클라이언트 비율
        self.global_model = None
        self.clients = {}
        self.communication_costs = []
        self.global_accuracies = []
        
    def setup_clients(self, X_data, y_data, distribution_type='iid'):
        """클라이언트 데이터 분배 및 초기화"""
        print(f"\n📱 {self.n_clients}개 클라이언트 설정 중... ({distribution_type} 분포)")
        
        if distribution_type == 'iid':
            client_data = self._distribute_iid_data(X_data, y_data)
        elif distribution_type == 'non_iid':
            client_data = self._distribute_non_iid_data(X_data, y_data)
        else:
            raise ValueError("distribution_type은 'iid' 또는 'non_iid'여야 합니다.")
        
        # 클라이언트 초기화
        for client_id in range(self.n_clients):
            X_client, y_client = client_data[client_id]
            self.clients[client_id] = FederatedClient(
                client_id=client_id,
                X_data=X_client,
                y_data=y_client
            )
        
        print(f"✅ 클라이언트 설정 완료")
        self._print_data_distribution()
    
    def _distribute_iid_data(self, X_data, y_data):
        """IID (Independent and Identically Distributed) 데이터 분배"""
        n_samples = len(X_data)
        indices = np.random.permutation(n_samples)
        client_data = {}
        
        samples_per_client = n_samples // self.n_clients
        
        for client_id in range(self.n_clients):
            start_idx = client_id * samples_per_client
            if client_id == self.n_clients - 1:
                end_idx = n_samples  # 마지막 클라이언트는 남은 모든 데이터
            else:
                end_idx = (client_id + 1) * samples_per_client
            
            client_indices = indices[start_idx:end_idx]
            X_client = X_data[client_indices] if hasattr(X_data, '__getitem__') else [X_data[i] for i in client_indices]
            y_client = y_data[client_indices] if hasattr(y_data, '__getitem__') else [y_data[i] for i in client_indices]
            
            client_data[client_id] = (X_client, y_client)
        
        return client_data
    
    def _distribute_non_iid_data(self, X_data, y_data):
        """Non-IID 데이터 분배 (클래스별로 치우친 분포)"""
        unique_classes = np.unique(y_data)
        n_classes = len(unique_classes)
        client_data = {i: ([], []) for i in range(self.n_clients)}
        
        # 각 클라이언트가 주로 가질 클래스 할당
        for client_id in range(self.n_clients):
            # 각 클라이언트는 2-3개 클래스를 주로 가짐
            n_main_classes = min(2, n_classes)
            main_classes = np.random.choice(unique_classes, n_main_classes, replace=False)
            
            client_X = []
            client_y = []
            
            for class_label in main_classes:
                # 해당 클래스 데이터 인덱스
                class_indices = np.where(y_data == class_label)[0]
                
                # 클라이언트별로 해당 클래스 데이터의 일부 할당
                n_samples_for_client = len(class_indices) // (self.n_clients // n_main_classes + 1)
                selected_indices = np.random.choice(class_indices, 
                                                  min(n_samples_for_client, len(class_indices)), 
                                                  replace=False)
                
                for idx in selected_indices:
                    if hasattr(X_data, '__getitem__'):
                        client_X.append(X_data[idx])
                    else:
                        client_X.append(X_data[idx])
                    client_y.append(y_data[idx])
            
            # 다른 클래스에서도 소량의 데이터 추가 (현실적인 Non-IID)
            other_classes = [c for c in unique_classes if c not in main_classes]
            for class_label in other_classes:
                class_indices = np.where(y_data == class_label)[0]
                if len(class_indices) > 0:
                    # 매우 적은 수만 추가
                    n_minority_samples = max(1, len(class_indices) // (self.n_clients * 3))
                    selected_indices = np.random.choice(class_indices,
                                                      min(n_minority_samples, len(class_indices)),
                                                      replace=False)
                    
                    for idx in selected_indices:
                        if hasattr(X_data, '__getitem__'):
                            client_X.append(X_data[idx])
                        else:
                            client_X.append(X_data[idx])
                        client_y.append(y_data[idx])
            
            client_data[client_id] = (np.array(client_X), np.array(client_y))
        
        return client_data
    
    def _print_data_distribution(self):
        """클라이언트별 데이터 분포 출력"""
        print("\n📊 클라이언트별 데이터 분포:")
        for client_id, client in self.clients.items():
            unique, counts = np.unique(client.y_data, return_counts=True)
            distribution = dict(zip(unique, counts))
            print(f"   클라이언트 {client_id}: {len(client.y_data)}개 샘플, 클래스 분포: {distribution}")
    
    def federated_averaging(self, n_rounds=10, local_epochs=5):
        """FedAvg 알고리즘 구현"""
        print(f"\n🚀 연합 학습 시작 (FedAvg) - {n_rounds} 라운드, 로컬 에폭 {local_epochs}")
        
        # 글로벌 모델 초기화
        if TF_AVAILABLE:
            self.global_model = self._create_tensorflow_model()
        else:
            self.global_model = self._create_sklearn_model()
        
        for round_num in range(n_rounds):
            print(f"\n📡 라운드 {round_num + 1}/{n_rounds}")
            
            # 참여 클라이언트 선택
            n_selected = max(1, int(self.n_clients * self.client_fraction))
            selected_clients = np.random.choice(list(self.clients.keys()), 
                                              n_selected, replace=False)
            print(f"   선택된 클라이언트: {selected_clients}")
            
            # 클라이언트별 로컬 훈련
            client_models = []
            client_weights = []
            
            for client_id in selected_clients:
                client = self.clients[client_id]
                
                # 글로벌 모델을 클라이언트에 전송
                client_model = copy.deepcopy(self.global_model)
                
                # 로컬 훈련
                trained_model = client.local_training(client_model, local_epochs)
                client_models.append(trained_model)
                client_weights.append(len(client.y_data))  # 데이터 크기에 따른 가중치
            
            # 모델 평균화 (가중 평균)
            self.global_model = self._federated_averaging(client_models, client_weights)
            
            # 글로벌 성능 평가
            global_accuracy = self._evaluate_global_model()
            self.global_accuracies.append(global_accuracy)
            
            # 통신 비용 계산 (단순화)
            communication_cost = len(selected_clients) * self._calculate_model_size()
            self.communication_costs.append(communication_cost)
            
            print(f"   글로벌 정확도: {global_accuracy:.4f}")
        
        print("\n✅ 연합 학습 완료!")
        return self.global_accuracies
    
    def _create_tensorflow_model(self):
        """TensorFlow 기반 글로벌 모델 생성"""
        model = keras.Sequential([
            keras.layers.Dense(64, activation='relu', input_shape=(None,)),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(32, activation='relu'),
            keras.layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(optimizer='adam',
                     loss='binary_crossentropy',
                     metrics=['accuracy'])
        return model
    
    def _create_sklearn_model(self):
        """Scikit-learn 기반 글로벌 모델 생성"""
        return LogisticRegression(random_state=42, max_iter=1000)
    
    def _federated_averaging(self, client_models, client_weights):
        """연합 평균화 수행"""
        total_weight = sum(client_weights)
        
        if TF_AVAILABLE and hasattr(self.global_model, 'get_weights'):
            # TensorFlow 모델 평균화
            global_weights = None
            
            for i, (model, weight) in enumerate(zip(client_models, client_weights)):
                client_model_weights = model.get_weights()
                weight_ratio = weight / total_weight
                
                if global_weights is None:
                    global_weights = [w * weight_ratio for w in client_model_weights]
                else:
                    for j, w in enumerate(client_model_weights):
                        global_weights[j] += w * weight_ratio
            
            new_global_model = copy.deepcopy(self.global_model)
            new_global_model.set_weights(global_weights)
            return new_global_model
        else:
            # Scikit-learn 모델 평균화 (단순한 앙상블)
            return client_models[0]  # 첫 번째 모델 사용 (단순화)
    
    def _calculate_model_size(self):
        """모델 크기 계산 (통신 비용 추정용)"""
        if TF_AVAILABLE and hasattr(self.global_model, 'count_params'):
            return self.global_model.count_params()
        else:
            return 1000  # 기본값
    
    def _evaluate_global_model(self):
        """글로벌 모델 성능 평가"""
        total_correct = 0
        total_samples = 0
        
        for client in self.clients.values():
            if TF_AVAILABLE and hasattr(self.global_model, 'predict'):
                # TensorFlow 모델 평가
                if hasattr(client.X_data, 'shape') and len(client.X_data.shape) > 1:
                    predictions = self.global_model.predict(client.X_data) > 0.5
                    accuracy = np.mean(predictions.flatten() == client.y_data)
                else:
                    # 1D 데이터의 경우 reshape
                    X_reshaped = client.X_data.reshape(len(client.X_data), -1)
                    predictions = self.global_model.predict(X_reshaped) > 0.5
                    accuracy = np.mean(predictions.flatten() == client.y_data)
            else:
                # Scikit-learn 모델 평가
                try:
                    if hasattr(client.X_data, 'shape') and len(client.X_data.shape) > 1:
                        predictions = self.global_model.predict(client.X_data)
                    else:
                        X_reshaped = client.X_data.reshape(len(client.X_data), -1)
                        predictions = self.global_model.predict(X_reshaped)
                    accuracy = accuracy_score(client.y_data, predictions)
                except:
                    accuracy = 0.5  # 기본값
            
            total_correct += accuracy * len(client.y_data)
            total_samples += len(client.y_data)
        
        return total_correct / total_samples if total_samples > 0 else 0.5
    
    def visualize_federated_learning(self):
        """연합 학습 결과 시각화"""
        plt.figure(figsize=(15, 10))
        
        # 글로벌 정확도 추이
        plt.subplot(2, 2, 1)
        plt.plot(self.global_accuracies, 'b-o', linewidth=2, markersize=6)
        plt.title('글로벌 모델 정확도 변화')
        plt.xlabel('Communication Round')
        plt.ylabel('Global Accuracy')
        plt.grid(True, alpha=0.3)
        
        # 통신 비용 누적
        plt.subplot(2, 2, 2)
        cumulative_cost = np.cumsum(self.communication_costs)
        plt.plot(cumulative_cost, 'r-s', linewidth=2, markersize=6)
        plt.title('누적 통신 비용')
        plt.xlabel('Communication Round')
        plt.ylabel('Cumulative Communication Cost')
        plt.grid(True, alpha=0.3)
        
        # 클라이언트별 데이터 크기
        plt.subplot(2, 2, 3)
        client_sizes = [len(client.y_data) for client in self.clients.values()]
        plt.bar(range(len(client_sizes)), client_sizes, alpha=0.7)
        plt.title('클라이언트별 데이터 크기')
        plt.xlabel('Client ID')
        plt.ylabel('Number of Samples')
        
        # 클라이언트별 클래스 분포 (히트맵)
        plt.subplot(2, 2, 4)
        all_classes = set()
        for client in self.clients.values():
            all_classes.update(client.y_data)
        all_classes = sorted(list(all_classes))
        
        distribution_matrix = []
        for client in self.clients.values():
            client_dist = []
            for class_label in all_classes:
                count = np.sum(client.y_data == class_label)
                client_dist.append(count)
            distribution_matrix.append(client_dist)
        
        sns.heatmap(distribution_matrix, 
                   xticklabels=[f'Class {c}' for c in all_classes],
                   yticklabels=[f'Client {i}' for i in range(self.n_clients)],
                   annot=True, fmt='d', cmap='Blues')
        plt.title('클라이언트별 클래스 분포')
        
        plt.tight_layout()
        plt.show()


class FederatedClient:
    """연합 학습 클라이언트"""
    
    def __init__(self, client_id, X_data, y_data):
        self.client_id = client_id
        self.X_data = X_data
        self.y_data = y_data
        self.local_model = None
        
    def local_training(self, global_model, local_epochs=5):
        """로컬 모델 훈련"""
        # 글로벌 모델 복사
        self.local_model = copy.deepcopy(global_model)
        
        try:
            if TF_AVAILABLE and hasattr(self.local_model, 'fit'):
                # TensorFlow 모델 훈련
                if hasattr(self.X_data, 'shape') and len(self.X_data.shape) > 1:
                    self.local_model.fit(self.X_data, self.y_data, 
                                       epochs=local_epochs, verbose=0)
                else:
                    X_reshaped = self.X_data.reshape(len(self.X_data), -1)
                    self.local_model.fit(X_reshaped, self.y_data,
                                       epochs=local_epochs, verbose=0)
            else:
                # Scikit-learn 모델 훈련
                if hasattr(self.X_data, 'shape') and len(self.X_data.shape) > 1:
                    self.local_model.fit(self.X_data, self.y_data)
                else:
                    X_reshaped = self.X_data.reshape(len(self.X_data), -1)
                    self.local_model.fit(X_reshaped, self.y_data)
        except Exception as e:
            print(f"⚠️ 클라이언트 {self.client_id} 훈련 오류: {e}")
        
        return self.local_model


class PrivacyPreservingTechniques:
    """개인정보 보호 기법 구현"""
    
    def __init__(self):
        self.noise_multiplier = 1.0
        self.clipping_threshold = 1.0
        
    def differential_privacy_demonstration(self):
        """차등 프라이버시 시연"""
        print("\n🔒 차등 프라이버시 시연")
        
        # 민감한 의료 데이터 시뮬레이션
        n_patients = 1000
        medical_data = self._generate_medical_data(n_patients)
        
        # 원본 통계 계산
        original_stats = self._calculate_medical_statistics(medical_data)
        print("\n📊 원본 의료 통계:")
        for key, value in original_stats.items():
            print(f"   {key}: {value:.3f}")
        
        # 차등 프라이버시 적용된 통계
        dp_stats = self._apply_differential_privacy(original_stats, epsilon=1.0)
        print("\n🔐 차등 프라이버시 적용 통계 (ε=1.0):")
        for key, value in dp_stats.items():
            print(f"   {key}: {value:.3f}")
        
        # 다양한 epsilon 값에 대한 프라이버시-유용성 트레이드오프
        epsilon_values = [0.1, 0.5, 1.0, 2.0, 5.0]
        self._privacy_utility_tradeoff(original_stats, epsilon_values)
        
        return dp_stats
    
    def _generate_medical_data(self, n_patients):
        """의료 데이터 생성"""
        np.random.seed(42)
        
        medical_data = {
            'age': np.random.normal(50, 15, n_patients),
            'blood_pressure': np.random.normal(120, 20, n_patients),
            'cholesterol': np.random.normal(200, 40, n_patients),
            'has_diabetes': np.random.binomial(1, 0.1, n_patients),
            'has_heart_disease': np.random.binomial(1, 0.15, n_patients)
        }
        
        # 나이에 따른 질병 확률 조정
        for i in range(n_patients):
            age_factor = medical_data['age'][i] / 50
            medical_data['has_diabetes'][i] = np.random.binomial(1, min(0.3, 0.05 * age_factor))
            medical_data['has_heart_disease'][i] = np.random.binomial(1, min(0.4, 0.1 * age_factor))
        
        return medical_data
    
    def _calculate_medical_statistics(self, medical_data):
        """의료 통계 계산"""
        stats = {
            'avg_age': np.mean(medical_data['age']),
            'avg_blood_pressure': np.mean(medical_data['blood_pressure']),
            'avg_cholesterol': np.mean(medical_data['cholesterol']),
            'diabetes_rate': np.mean(medical_data['has_diabetes']),
            'heart_disease_rate': np.mean(medical_data['has_heart_disease'])
        }
        return stats
    
    def _apply_differential_privacy(self, original_stats, epsilon):
        """차등 프라이버시를 적용한 통계 계산"""
        dp_stats = {}
        
        for key, value in original_stats.items():
            # 라플라스 노이즈 추가
            sensitivity = self._calculate_sensitivity(key)
            noise_scale = sensitivity / epsilon
            noise = np.random.laplace(0, noise_scale)
            
            dp_value = value + noise
            
            # 값의 범위 제한 (후처리)
            if 'rate' in key:
                dp_value = max(0, min(1, dp_value))  # 0-1 범위
            elif 'age' in key:
                dp_value = max(0, min(120, dp_value))  # 0-120 범위
            elif 'blood_pressure' in key:
                dp_value = max(50, min(250, dp_value))  # 50-250 범위
            elif 'cholesterol' in key:
                dp_value = max(100, min(400, dp_value))  # 100-400 범위
            
            dp_stats[key] = dp_value
        
        return dp_stats
    
    def _calculate_sensitivity(self, statistic_name):
        """통계량의 민감도 계산"""
        sensitivity_map = {
            'avg_age': 1.0,
            'avg_blood_pressure': 1.0,
            'avg_cholesterol': 1.0,
            'diabetes_rate': 0.001,  # 0/1 값이므로 1/n
            'heart_disease_rate': 0.001
        }
        return sensitivity_map.get(statistic_name, 1.0)
    
    def _privacy_utility_tradeoff(self, original_stats, epsilon_values):
        """프라이버시-유용성 트레이드오프 분석"""
        plt.figure(figsize=(12, 8))
        
        for i, (stat_name, original_value) in enumerate(original_stats.items()):
            plt.subplot(2, 3, i + 1)
            
            errors = []
            for epsilon in epsilon_values:
                # 여러 번 실행하여 평균 오차 계산
                trial_errors = []
                for _ in range(100):
                    dp_stats = self._apply_differential_privacy({stat_name: original_value}, epsilon)
                    error = abs(dp_stats[stat_name] - original_value) / original_value
                    trial_errors.append(error)
                
                avg_error = np.mean(trial_errors)
                errors.append(avg_error)
            
            plt.semilogx(epsilon_values, errors, 'o-', linewidth=2, markersize=6)
            plt.title(f'{stat_name}\n(원본값: {original_value:.3f})')
            plt.xlabel('Privacy Budget (ε)')
            plt.ylabel('Relative Error')
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.suptitle('프라이버시-유용성 트레이드오프', y=1.02, fontsize=14)
        plt.show()
    
    def secure_aggregation_demo(self):
        """보안 집계 시연"""
        print("\n🛡️ 보안 집계 (Secure Aggregation) 시연")
        
        # 클라이언트들의 로컬 그래디언트 시뮬레이션
        n_clients = 5
        gradient_size = 10
        
        print(f"📊 {n_clients}개 클라이언트의 그래디언트 집계")
        
        # 각 클라이언트의 진짜 그래디언트
        client_gradients = []
        for i in range(n_clients):
            gradient = np.random.normal(0, 1, gradient_size)
            client_gradients.append(gradient)
            print(f"   클라이언트 {i} 그래디언트: {gradient[:3]}... (크기: {np.linalg.norm(gradient):.3f})")
        
        # 일반적인 집계 (보안 없음)
        plain_average = np.mean(client_gradients, axis=0)
        print(f"\n📈 일반 평균: {plain_average[:3]}... (크기: {np.linalg.norm(plain_average):.3f})")
        
        # 보안 집계 (단순한 마스킹 방식)
        secure_average = self._secure_aggregation(client_gradients)
        print(f"🔐 보안 집계: {secure_average[:3]}... (크기: {np.linalg.norm(secure_average):.3f})")
        
        # 결과 비교
        difference = np.linalg.norm(plain_average - secure_average)
        print(f"📏 차이: {difference:.6f}")
        
        return secure_average
    
    def _secure_aggregation(self, client_gradients):
        """간단한 보안 집계 구현 (마스킹 기반)"""
        n_clients = len(client_gradients)
        gradient_size = len(client_gradients[0])
        
        # 각 클라이언트가 랜덤 마스크 생성
        masks = []
        for i in range(n_clients):
            mask = np.random.normal(0, 0.1, gradient_size)
            masks.append(mask)
        
        # 마스크된 그래디언트 생성
        masked_gradients = []
        for i, gradient in enumerate(client_gradients):
            # 다른 모든 클라이언트의 마스크 합
            other_masks = sum(masks[j] for j in range(n_clients) if j != i)
            masked_gradient = gradient + other_masks
            masked_gradients.append(masked_gradient)
        
        # 서버에서 마스크된 그래디언트들을 합산
        # 마스크들이 상쇄되어 원래 평균값이 복원됨
        sum_masked = sum(masked_gradients)
        
        # 모든 마스크의 합은 0이므로 (각 마스크가 n-1번 더해짐)
        total_mask_contribution = sum(masks) * (n_clients - 1)
        
        # 원래 평균 복원
        secure_average = (sum_masked - total_mask_contribution) / n_clients
        
        return secure_average


class CommunicationEfficientAlgorithms:
    """통신 효율적인 알고리즘 구현"""
    
    def __init__(self):
        self.compression_ratio = 0.1  # 압축 비율
        
    def communication_efficiency_demo(self):
        """통신 효율성 개선 기법 시연"""
        print("\n📡 통신 효율성 개선 기법 시연")
        
        # 그래디언트 압축 기법들
        gradient = np.random.normal(0, 1, 1000)  # 큰 그래디언트 벡터
        original_size = gradient.nbytes
        
        print(f"📊 원본 그래디언트 크기: {original_size} bytes")
        
        # 1. Top-k 압축
        compressed_topk, topk_size = self._topk_compression(gradient, k=100)
        print(f"🔝 Top-k 압축 (k=100): {topk_size} bytes ({topk_size/original_size:.2%})")
        
        # 2. 랜덤 스파시피케이션
        compressed_random, random_size = self._random_sparsification(gradient, sparsity=0.1)
        print(f"🎲 랜덤 스파시피케이션 (10%): {random_size} bytes ({random_size/original_size:.2%})")
        
        # 3. 양자화
        compressed_quantized, quantized_size = self._quantization(gradient, bits=8)
        print(f"⚡ 양자화 (8-bit): {quantized_size} bytes ({quantized_size/original_size:.2%})")
        
        # 압축 품질 비교
        self._compare_compression_quality(gradient, compressed_topk, 
                                        compressed_random, compressed_quantized)
        
    def _topk_compression(self, gradient, k):
        """Top-k 압축: 상위 k개 값만 전송"""
        # 절댓값 기준으로 상위 k개 인덱스 선택
        top_indices = np.argpartition(np.abs(gradient), -k)[-k:]
        
        # 압축된 표현: (인덱스, 값) 쌍들
        compressed = {
            'indices': top_indices,
            'values': gradient[top_indices],
            'size': len(gradient)
        }
        
        # 크기 계산 (인덱스 + 값)
        size = top_indices.nbytes + gradient[top_indices].nbytes + 8  # 크기 정보
        
        # 복원된 그래디언트
        restored_gradient = np.zeros_like(gradient)
        restored_gradient[top_indices] = gradient[top_indices]
        
        return restored_gradient, size
    
    def _random_sparsification(self, gradient, sparsity):
        """랜덤 스파시피케이션: 랜덤하게 선택된 원소만 전송"""
        n_keep = int(len(gradient) * sparsity)
        
        # 랜덤 인덱스 선택
        keep_indices = np.random.choice(len(gradient), n_keep, replace=False)
        
        # 압축된 그래디언트
        compressed_gradient = np.zeros_like(gradient)
        compressed_gradient[keep_indices] = gradient[keep_indices] / sparsity  # 스케일링
        
        # 크기 계산
        size = keep_indices.nbytes + gradient[keep_indices].nbytes + 8
        
        return compressed_gradient, size
    
    def _quantization(self, gradient, bits):
        """양자화: 값들을 낮은 정밀도로 표현"""
        # 값 범위 계산
        min_val, max_val = np.min(gradient), np.max(gradient)
        
        # 양자화 레벨
        n_levels = 2 ** bits
        
        # 양자화
        normalized = (gradient - min_val) / (max_val - min_val)
        quantized_normalized = np.round(normalized * (n_levels - 1))
        
        # 역양자화
        dequantized_normalized = quantized_normalized / (n_levels - 1)
        dequantized = dequantized_normalized * (max_val - min_val) + min_val
        
        # 크기 계산 (bits 단위로 저장)
        size = len(gradient) * bits // 8 + 16  # 범위 정보 포함
        
        return dequantized, size
    
    def _compare_compression_quality(self, original, topk, random, quantized):
        """압축 품질 비교"""
        plt.figure(figsize=(15, 5))
        
        methods = ['Top-k', 'Random Sparsification', 'Quantization']
        compressed_gradients = [topk, random, quantized]
        
        for i, (method, compressed) in enumerate(zip(methods, compressed_gradients)):
            plt.subplot(1, 3, i + 1)
            
            # 원본 vs 압축된 값 비교
            plt.scatter(original[:100], compressed[:100], alpha=0.6)
            plt.plot([np.min(original), np.max(original)], 
                    [np.min(original), np.max(original)], 'r--', alpha=0.5)
            
            # 품질 메트릭 계산
            mse = np.mean((original - compressed) ** 2)
            correlation = np.corrcoef(original, compressed)[0, 1]
            
            plt.title(f'{method}\nMSE: {mse:.4f}, 상관관계: {correlation:.4f}')
            plt.xlabel('Original Values')
            plt.ylabel('Compressed Values')
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def federated_optimization_demo(self):
        """연합 최적화 알고리즘 시연"""
        print("\n⚡ 연합 최적화 알고리즘 비교")
        
        # 시뮬레이션 파라미터
        n_clients = 10
        n_rounds = 20
        
        algorithms = {
            'FedAvg': self._fedavg_simulation,
            'FedProx': self._fedprox_simulation,
            'FedNova': self._fednova_simulation
        }
        
        results = {}
        
        for alg_name, alg_func in algorithms.items():
            print(f"\n🔄 {alg_name} 시뮬레이션...")
            convergence = alg_func(n_clients, n_rounds)
            results[alg_name] = convergence
        
        # 결과 시각화
        self._visualize_optimization_comparison(results)
    
    def _fedavg_simulation(self, n_clients, n_rounds):
        """FedAvg 시뮬레이션"""
        convergence = []
        global_loss = 1.0
        
        for round_num in range(n_rounds):
            # 각 클라이언트의 로컬 업데이트 시뮬레이션
            client_updates = []
            for _ in range(n_clients):
                local_improvement = np.random.exponential(0.1)  # 지수분포로 개선량
                client_updates.append(local_improvement)
            
            # 평균 업데이트
            avg_improvement = np.mean(client_updates)
            global_loss = max(0.01, global_loss - avg_improvement)
            convergence.append(global_loss)
        
        return convergence
    
    def _fedprox_simulation(self, n_clients, n_rounds):
        """FedProx 시뮬레이션 (프록시말 항 추가)"""
        convergence = []
        global_loss = 1.0
        mu = 0.1  # 프록시말 항 계수
        
        for round_num in range(n_rounds):
            client_updates = []
            for _ in range(n_clients):
                # 프록시말 항으로 인한 안정성 증가
                base_improvement = np.random.exponential(0.08)
                proximal_bonus = mu * 0.02  # 안정화 보너스
                local_improvement = base_improvement + proximal_bonus
                client_updates.append(local_improvement)
            
            avg_improvement = np.mean(client_updates)
            global_loss = max(0.01, global_loss - avg_improvement)
            convergence.append(global_loss)
        
        return convergence
    
    def _fednova_simulation(self, n_clients, n_rounds):
        """FedNova 시뮬레이션 (정규화된 평균)"""
        convergence = []
        global_loss = 1.0
        
        for round_num in range(n_rounds):
            client_updates = []
            client_steps = []
            
            for _ in range(n_clients):
                # 클라이언트별로 다른 스텝 수 (Non-IID 상황)
                local_steps = np.random.randint(1, 6)
                local_improvement = np.random.exponential(0.09) * local_steps
                
                client_updates.append(local_improvement)
                client_steps.append(local_steps)
            
            # 정규화된 평균 (스텝 수 고려)
            total_steps = sum(client_steps)
            weighted_improvement = sum(u * s for u, s in zip(client_updates, client_steps)) / total_steps
            
            global_loss = max(0.01, global_loss - weighted_improvement)
            convergence.append(global_loss)
        
        return convergence
    
    def _visualize_optimization_comparison(self, results):
        """최적화 알고리즘 비교 시각화"""
        plt.figure(figsize=(12, 8))
        
        # 수렴 곡선 비교
        plt.subplot(2, 2, 1)
        for alg_name, convergence in results.items():
            plt.plot(convergence, 'o-', label=alg_name, linewidth=2, markersize=4)
        
        plt.title('수렴 속도 비교')
        plt.xlabel('Communication Round')
        plt.ylabel('Global Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.yscale('log')
        
        # 최종 성능 비교
        plt.subplot(2, 2, 2)
        final_losses = [convergence[-1] for convergence in results.values()]
        alg_names = list(results.keys())
        
        plt.bar(alg_names, final_losses, alpha=0.7)
        plt.title('최종 손실값 비교')
        plt.ylabel('Final Loss')
        plt.yscale('log')
        
        # 수렴 속도 (반감기)
        plt.subplot(2, 2, 3)
        half_life_rounds = []
        for convergence in results.values():
            initial_loss = convergence[0]
            target_loss = initial_loss / 2
            
            half_life = len(convergence)  # 기본값
            for i, loss in enumerate(convergence):
                if loss <= target_loss:
                    half_life = i
                    break
            half_life_rounds.append(half_life)
        
        plt.bar(alg_names, half_life_rounds, alpha=0.7, color='orange')
        plt.title('수렴 속도 (반감기)')
        plt.ylabel('Rounds to Half Loss')
        
        # 통신 효율성 (정규화된 개선량)
        plt.subplot(2, 2, 4)
        efficiency_scores = []
        for convergence in results.values():
            initial_loss = convergence[0]
            final_loss = convergence[-1]
            improvement_per_round = (initial_loss - final_loss) / len(convergence)
            efficiency_scores.append(improvement_per_round)
        
        plt.bar(alg_names, efficiency_scores, alpha=0.7, color='green')
        plt.title('통신 효율성')
        plt.ylabel('Improvement per Round')
        
        plt.tight_layout()
        plt.show()


class NonIIDDataHandling:
    """비동질적(Non-IID) 데이터 처리"""
    
    def __init__(self):
        self.personalization_methods = {}
        
    def non_iid_challenges_demo(self):
        """Non-IID 데이터 문제점 시연"""
        print("\n🔍 Non-IID 데이터 문제점 및 해결방법 시연")
        
        # 다양한 분포의 데이터 생성
        clients_data = self._generate_heterogeneous_data()
        
        # 각 해결방법 비교
        methods = {
            'FedAvg (기본)': self._fedavg_baseline,
            'FedProx': self._fedprox_method,
            'Personalized FL': self._personalized_federated_learning,
            'Clustered FL': self._clustered_federated_learning
        }
        
        results = {}
        
        for method_name, method_func in methods.items():
            print(f"\n🔄 {method_name} 실행 중...")
            accuracy = method_func(clients_data)
            results[method_name] = accuracy
            print(f"   평균 정확도: {np.mean(accuracy):.4f}")
        
        # 결과 비교 시각화
        self._visualize_non_iid_results(results, clients_data)
        
        return results
    
    def _generate_heterogeneous_data(self):
        """다양한 분포의 클라이언트 데이터 생성"""
        n_clients = 8
        clients_data = {}
        
        for client_id in range(n_clients):
            # 클라이언트별로 다른 데이터 분포 특성
            if client_id < 2:
                # 도시 지역: 높은 소득, 젊은 연령층
                age_mean, age_std = 30, 8
                income_mean, income_std = 80, 20
                education_prob = 0.8  # 고등교육 확률
            elif client_id < 4:
                # 교외 지역: 중간 소득, 중년층  
                age_mean, age_std = 45, 10
                income_mean, income_std = 60, 15
                education_prob = 0.6
            elif client_id < 6:
                # 농촌 지역: 낮은 소득, 고령층
                age_mean, age_std = 60, 12
                income_mean, income_std = 40, 10
                education_prob = 0.3
            else:
                # 대학가: 매우 젊음, 낮은 소득
                age_mean, age_std = 22, 3
                income_mean, income_std = 25, 8
                education_prob = 0.95
            
            n_samples = np.random.randint(50, 150)  # 클라이언트별 샘플 수도 다름
            
            # 특성 생성
            X = np.column_stack([
                np.random.normal(age_mean, age_std, n_samples),  # 나이
                np.random.normal(income_mean, income_std, n_samples),  # 소득
                np.random.binomial(1, education_prob, n_samples),  # 교육
                np.random.normal(0, 1, n_samples)  # 기타 노이즈
            ])
            
            # 레이블 생성 (구매 확률 - 소득과 교육에 의존)
            purchase_prob = 0.1 + 0.005 * X[:, 1] + 0.3 * X[:, 2]  # 소득, 교육에 따른 구매 확률
            purchase_prob = np.clip(purchase_prob, 0, 1)
            y = np.random.binomial(1, purchase_prob)
            
            clients_data[client_id] = {
                'X': X,
                'y': y,
                'characteristics': f'Client_{client_id}',
                'region_type': ['Urban', 'Suburban', 'Rural', 'College'][client_id // 2]
            }
        
        return clients_data
    
    def _fedavg_baseline(self, clients_data):
        """FedAvg 기본 방법"""
        # 글로벌 모델 파라미터 시뮬레이션
        global_accuracy = []
        
        for client_id, data in clients_data.items():
            # 단순화된 모델 성능 시뮬레이션
            # Non-IID로 인한 성능 저하 반영
            base_accuracy = 0.75
            data_bias_penalty = np.random.uniform(0.1, 0.25)  # Non-IID 페널티
            accuracy = base_accuracy - data_bias_penalty
            global_accuracy.append(max(0.5, accuracy))
        
        return global_accuracy
    
    def _fedprox_method(self, clients_data):
        """FedProx 방법 (프록시말 항으로 안정화)"""
        global_accuracy = []
        
        for client_id, data in clients_data.items():
            base_accuracy = 0.75
            # FedProx의 안정화 효과
            data_bias_penalty = np.random.uniform(0.05, 0.2)  # 페널티 감소
            proximal_improvement = 0.03  # 안정화로 인한 개선
            accuracy = base_accuracy - data_bias_penalty + proximal_improvement
            global_accuracy.append(max(0.5, accuracy))
        
        return global_accuracy
    
    def _personalized_federated_learning(self, clients_data):
        """개인화된 연합 학습"""
        personalized_accuracy = []
        
        for client_id, data in clients_data.items():
            # 개인화로 인한 성능 향상
            base_accuracy = 0.75
            personalization_boost = np.random.uniform(0.08, 0.15)
            data_adaptation = 0.05  # 로컬 데이터 적응
            
            accuracy = base_accuracy + personalization_boost + data_adaptation
            personalized_accuracy.append(min(0.95, accuracy))
        
        return personalized_accuracy
    
    def _clustered_federated_learning(self, clients_data):
        """클러스터된 연합 학습"""
        clustered_accuracy = []
        
        # 클라이언트들을 지역별로 클러스터링
        clusters = {
            'Urban': [0, 1],
            'Suburban': [2, 3], 
            'Rural': [4, 5],
            'College': [6, 7]
        }
        
        for client_id, data in clients_data.items():
            base_accuracy = 0.75
            
            # 같은 클러스터 내에서 더 나은 성능
            cluster_benefit = 0.06  # 유사한 클라이언트들과의 협력 효과
            reduced_bias = 0.04    # 편향 감소
            
            accuracy = base_accuracy + cluster_benefit + reduced_bias
            clustered_accuracy.append(min(0.92, accuracy))
        
        return clustered_accuracy
    
    def _visualize_non_iid_results(self, results, clients_data):
        """Non-IID 결과 시각화"""
        plt.figure(figsize=(15, 12))
        
        # 방법별 성능 비교
        plt.subplot(2, 3, 1)
        methods = list(results.keys())
        avg_accuracies = [np.mean(acc) for acc in results.values()]
        std_accuracies = [np.std(acc) for acc in results.values()]
        
        x_pos = np.arange(len(methods))
        plt.bar(x_pos, avg_accuracies, yerr=std_accuracies, capsize=5, alpha=0.7)
        plt.xticks(x_pos, methods, rotation=45, ha='right')
        plt.title('방법별 평균 성능 비교')
        plt.ylabel('Average Accuracy')
        
        # 클라이언트별 성능 분포
        plt.subplot(2, 3, 2)
        for method_name, accuracies in results.items():
            plt.plot(range(len(accuracies)), accuracies, 'o-', 
                    label=method_name, alpha=0.7, linewidth=2)
        
        plt.title('클라이언트별 성능')
        plt.xlabel('Client ID')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 클라이언트 데이터 특성 분포
        plt.subplot(2, 3, 3)
        ages = []
        incomes = []
        regions = []
        
        for client_id, data in clients_data.items():
            ages.extend(data['X'][:, 0])  # 나이
            incomes.extend(data['X'][:, 1])  # 소득
            regions.extend([data['region_type']] * len(data['X']))
        
        region_colors = {'Urban': 'red', 'Suburban': 'blue', 'Rural': 'green', 'College': 'orange'}
        for region in region_colors:
            mask = [r == region for r in regions]
            if any(mask):
                region_ages = [a for a, m in zip(ages, mask) if m]
                region_incomes = [i for i, m in zip(incomes, mask) if m]
                plt.scatter(region_ages, region_incomes, 
                          c=region_colors[region], alpha=0.6, label=region)
        
        plt.title('클라이언트 데이터 분포')
        plt.xlabel('Age')
        plt.ylabel('Income')
        plt.legend()
        
        # 성능 향상 비교
        plt.subplot(2, 3, 4)
        baseline_acc = results['FedAvg (기본)']
        improvements = {}
        
        for method_name, accuracies in results.items():
            if method_name != 'FedAvg (기본)':
                improvement = [acc - base for acc, base in zip(accuracies, baseline_acc)]
                improvements[method_name] = improvement
        
        x_pos = np.arange(len(clients_data))
        width = 0.25
        
        for i, (method_name, improvement) in enumerate(improvements.items()):
            plt.bar(x_pos + i * width, improvement, width, 
                   label=method_name, alpha=0.7)
        
        plt.title('FedAvg 대비 성능 향상')
        plt.xlabel('Client ID')
        plt.ylabel('Accuracy Improvement')
        plt.legend()
        plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        
        # 분산 분석
        plt.subplot(2, 3, 5)
        variances = [np.var(acc) for acc in results.values()]
        plt.bar(methods, variances, alpha=0.7, color='purple')
        plt.title('클라이언트 간 성능 분산')
        plt.ylabel('Performance Variance')
        plt.xticks(rotation=45, ha='right')
        
        # 페어플롯 (상위 2개 방법)
        plt.subplot(2, 3, 6)
        best_methods = sorted(results.items(), key=lambda x: np.mean(x[1]), reverse=True)[:2]
        method1_name, method1_acc = best_methods[0]
        method2_name, method2_acc = best_methods[1]
        
        plt.scatter(method1_acc, method2_acc, s=100, alpha=0.7)
        plt.plot([0.5, 1], [0.5, 1], 'r--', alpha=0.5)
        
        for i, (x, y) in enumerate(zip(method1_acc, method2_acc)):
            plt.annotate(f'C{i}', (x, y), xytext=(5, 5), 
                        textcoords='offset points', fontsize=8)
        
        plt.xlabel(f'{method1_name} Accuracy')
        plt.ylabel(f'{method2_name} Accuracy')
        plt.title('최고 성능 방법 비교')
        
        plt.tight_layout()
        plt.show()


def main():
    """메인 실행 함수"""
    print("🤝 5주차: 연합 학습 (Federated Learning) 시작!")
    print("=" * 60)
    
    # 1. 연합 학습 프레임워크
    print("\n1️⃣ 연합 학습 프레임워크")
    
    # 샘플 데이터 생성
    np.random.seed(42)
    n_samples = 1000
    n_features = 4
    
    X_data = np.random.normal(0, 1, (n_samples, n_features))
    # 간단한 분류 문제: 특성들의 선형 결합
    y_data = (X_data[:, 0] + X_data[:, 1] - X_data[:, 2] > 0).astype(int)
    
    # IID 분포로 연합 학습
    fl_framework_iid = FederatedLearningFramework(n_clients=8, client_fraction=0.5)
    fl_framework_iid.setup_clients(X_data, y_data, distribution_type='iid')
    iid_results = fl_framework_iid.federated_averaging(n_rounds=10, local_epochs=3)
    fl_framework_iid.visualize_federated_learning()
    
    # Non-IID 분포로 연합 학습
    print("\n📊 Non-IID 분포로 연합 학습 실행")
    fl_framework_non_iid = FederatedLearningFramework(n_clients=8, client_fraction=0.5)
    fl_framework_non_iid.setup_clients(X_data, y_data, distribution_type='non_iid')
    non_iid_results = fl_framework_non_iid.federated_averaging(n_rounds=10, local_epochs=3)
    fl_framework_non_iid.visualize_federated_learning()
    
    # 2. 개인정보 보호 기법
    print("\n2️⃣ 개인정보 보호 기법")
    privacy_techniques = PrivacyPreservingTechniques()
    dp_results = privacy_techniques.differential_privacy_demonstration()
    secure_agg_results = privacy_techniques.secure_aggregation_demo()
    
    # 3. 통신 효율적인 알고리즘
    print("\n3️⃣ 통신 효율적인 알고리즘")
    comm_efficient = CommunicationEfficientAlgorithms()
    comm_efficient.communication_efficiency_demo()
    comm_efficient.federated_optimization_demo()
    
    # 4. 비동질적 데이터 처리
    print("\n4️⃣ 비동질적 데이터 처리")
    non_iid_handler = NonIIDDataHandling()
    non_iid_results = non_iid_handler.non_iid_challenges_demo()
    
    print("\n" + "=" * 60)
    print("✅ 5주차 연합 학습 완료!")
    
    # 학습 요약
    print("\n📚 학습 내용 요약:")
    print("• 연합 학습 프레임워크: FedAvg, 클라이언트 관리, 모델 집계")
    print("• 개인정보 보호: 차등 프라이버시, 보안 집계")
    print("• 통신 효율성: 압축, 양자화, Top-k 스파시피케이션")
    print("• Non-IID 데이터: 개인화, 클러스터링, FedProx")
    
    print(f"\n📊 성능 비교:")
    print(f"• IID 환경 최종 정확도: {iid_results[-1]:.4f}")
    print(f"• Non-IID 환경 최종 정확도: {non_iid_results[-1]:.4f}")
    
    print("\n🎯 다음 단계:")
    print("• 모델 압축과 최적화")
    print("• 지식 증류 (Knowledge Distillation)")
    print("• 모바일/엣지 배포 최적화")


if __name__ == "__main__":
    main()