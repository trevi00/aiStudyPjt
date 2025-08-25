"""
Week 7: Federated Learning & Privacy-Preserving AI
연합학습과 프라이버시 보호 AI 구현

주요 구현사항:
1. 연합학습 (Federated Learning) - FedAvg, FedProx
2. 차분 프라이버시 (Differential Privacy)
3. 동형암호 (Homomorphic Encryption) 시뮬레이션
4. 프라이버시 보호 데이터 공유
5. 개인화 연합학습 (Personalized FL)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Subset
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple, Optional
import copy
import random
from collections import defaultdict
import math


class FederatedClient:
    """연합학습 클라이언트"""
    
    def __init__(self, client_id: int, model: nn.Module, data_loader: DataLoader, 
                 lr: float = 0.01, device: str = 'cpu'):
        self.client_id = client_id
        self.model = copy.deepcopy(model)
        self.data_loader = data_loader
        self.lr = lr
        self.device = device
        self.model.to(device)
        self.optimizer = optim.SGD(self.model.parameters(), lr=lr)
        
        # 개인화를 위한 로컬 모델
        self.personal_model = copy.deepcopy(model)
        self.personal_model.to(device)
        
    def local_train(self, epochs: int = 1, fedprox_mu: float = 0.0, 
                   global_model: Optional[nn.Module] = None) -> Dict:
        """로컬 학습 수행 (FedAvg 또는 FedProx)"""
        self.model.train()
        total_loss = 0.0
        num_samples = 0
        
        for epoch in range(epochs):
            for batch_idx, (data, target) in enumerate(self.data_loader):
                data, target = data.to(self.device), target.to(self.device)
                
                self.optimizer.zero_grad()
                output = self.model(data)
                
                # 기본 손실
                loss = F.cross_entropy(output, target)
                
                # FedProx 정규화 항
                if fedprox_mu > 0 and global_model is not None:
                    proximal_term = 0.0
                    for local_param, global_param in zip(self.model.parameters(), 
                                                       global_model.parameters()):
                        proximal_term += torch.norm(local_param - global_param) ** 2
                    loss += (fedprox_mu / 2) * proximal_term
                
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item() * data.size(0)
                num_samples += data.size(0)
        
        return {
            'loss': total_loss / num_samples,
            'num_samples': num_samples,
            'model_state': copy.deepcopy(self.model.state_dict())
        }
    
    def personalized_train(self, epochs: int = 5) -> Dict:
        """개인화 학습"""
        self.personal_model.train()
        optimizer = optim.SGD(self.personal_model.parameters(), lr=self.lr)
        
        total_loss = 0.0
        num_samples = 0
        
        for epoch in range(epochs):
            for data, target in self.data_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                optimizer.zero_grad()
                output = self.personal_model(data)
                loss = F.cross_entropy(output, target)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item() * data.size(0)
                num_samples += data.size(0)
        
        return {
            'personal_loss': total_loss / num_samples,
            'num_samples': num_samples
        }
    
    def evaluate(self, test_loader: DataLoader, use_personal: bool = False) -> Dict:
        """모델 평가"""
        model = self.personal_model if use_personal else self.model
        model.eval()
        
        test_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = model(data)
                test_loss += F.cross_entropy(output, target, reduction='sum').item()
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)
        
        return {
            'accuracy': correct / total,
            'loss': test_loss / total
        }


class DifferentialPrivacy:
    """차분 프라이버시 구현"""
    
    @staticmethod
    def add_noise_to_gradients(model: nn.Module, noise_scale: float, 
                             clip_bound: float = 1.0):
        """그래디언트에 노이즈 추가"""
        # 그래디언트 클리핑
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_bound)
        
        # 가우시안 노이즈 추가
        for param in model.parameters():
            if param.grad is not None:
                noise = torch.normal(0, noise_scale, size=param.grad.shape)
                noise = noise.to(param.grad.device)
                param.grad += noise
    
    @staticmethod
    def add_noise_to_parameters(model: nn.Module, noise_scale: float):
        """모델 파라미터에 노이즈 추가"""
        with torch.no_grad():
            for param in model.parameters():
                noise = torch.normal(0, noise_scale, size=param.shape)
                noise = noise.to(param.device)
                param += noise
    
    @staticmethod
    def calculate_privacy_budget(noise_scale: float, sensitivity: float, 
                               delta: float = 1e-5) -> float:
        """프라이버시 예산(ε) 계산"""
        if noise_scale <= 0:
            return float('inf')
        
        # (ε, δ)-differential privacy에서 ε 계산
        # 가우시안 메커니즘 사용
        epsilon = sensitivity / noise_scale
        return epsilon


class HomomorphicEncryption:
    """동형암호 시뮬레이션 (단순화된 버전)"""
    
    def __init__(self, key_size: int = 1024):
        self.key_size = key_size
        self.public_key = self._generate_key()
        self.private_key = self._generate_key()
    
    def _generate_key(self) -> torch.Tensor:
        """키 생성 (시뮬레이션)"""
        return torch.randn(self.key_size)
    
    def encrypt(self, plaintext: torch.Tensor) -> torch.Tensor:
        """암호화 (시뮬레이션)"""
        # 실제 동형암호는 매우 복잡하므로 여기서는 간단한 시뮬레이션
        noise = torch.randn_like(plaintext) * 0.1
        encrypted = plaintext + noise
        return encrypted
    
    def decrypt(self, ciphertext: torch.Tensor) -> torch.Tensor:
        """복호화 (시뮬레이션)"""
        # 시뮬레이션된 복호화
        return ciphertext
    
    def homomorphic_add(self, cipher1: torch.Tensor, 
                       cipher2: torch.Tensor) -> torch.Tensor:
        """동형 덧셈"""
        return cipher1 + cipher2
    
    def homomorphic_multiply(self, cipher: torch.Tensor, 
                           scalar: float) -> torch.Tensor:
        """동형 스칼라 곱셈"""
        return cipher * scalar


class SecureAggregation:
    """보안 집계 프로토콜"""
    
    def __init__(self, num_clients: int):
        self.num_clients = num_clients
        self.he = HomomorphicEncryption()
    
    def encrypt_model_updates(self, model_updates: List[Dict]) -> List[Dict]:
        """모델 업데이트 암호화"""
        encrypted_updates = []
        
        for update in model_updates:
            encrypted_update = {}
            for key, value in update.items():
                if isinstance(value, torch.Tensor):
                    encrypted_update[key] = self.he.encrypt(value)
                else:
                    encrypted_update[key] = value
            encrypted_updates.append(encrypted_update)
        
        return encrypted_updates
    
    def secure_aggregate(self, encrypted_updates: List[Dict], 
                        weights: Optional[List[float]] = None) -> Dict:
        """보안 집계"""
        if weights is None:
            weights = [1.0 / len(encrypted_updates)] * len(encrypted_updates)
        
        aggregated = {}
        
        # 첫 번째 업데이트의 키들을 기준으로 집계
        first_update = encrypted_updates[0]
        
        for key in first_update.keys():
            if isinstance(first_update[key], torch.Tensor):
                # 가중 평균 계산
                weighted_sum = None
                for i, update in enumerate(encrypted_updates):
                    weighted_update = self.he.homomorphic_multiply(
                        update[key], weights[i]
                    )
                    
                    if weighted_sum is None:
                        weighted_sum = weighted_update
                    else:
                        weighted_sum = self.he.homomorphic_add(
                            weighted_sum, weighted_update
                        )
                
                aggregated[key] = self.he.decrypt(weighted_sum)
            else:
                # 텐서가 아닌 값들은 평균
                aggregated[key] = sum(update[key] for update in encrypted_updates) / len(encrypted_updates)
        
        return aggregated


class FederatedLearningServer:
    """연합학습 서버"""
    
    def __init__(self, global_model: nn.Module, device: str = 'cpu'):
        self.global_model = global_model
        self.device = device
        self.global_model.to(device)
        self.round_history = []
        self.secure_aggregator = None
    
    def setup_secure_aggregation(self, num_clients: int):
        """보안 집계 설정"""
        self.secure_aggregator = SecureAggregation(num_clients)
    
    def federated_averaging(self, client_updates: List[Dict], 
                          use_secure_aggregation: bool = False) -> Dict:
        """연합 평균 (FedAvg)"""
        if use_secure_aggregation and self.secure_aggregator:
            # 보안 집계 사용
            encrypted_updates = self.secure_aggregator.encrypt_model_updates(
                [update['model_state'] for update in client_updates]
            )
            
            weights = [update['num_samples'] for update in client_updates]
            total_samples = sum(weights)
            weights = [w / total_samples for w in weights]
            
            averaged_state = self.secure_aggregator.secure_aggregate(
                encrypted_updates, weights
            )
        else:
            # 일반 집계
            averaged_state = {}
            total_samples = sum(update['num_samples'] for update in client_updates)
            
            # 가중 평균 계산
            for key in client_updates[0]['model_state'].keys():
                averaged_param = torch.zeros_like(
                    client_updates[0]['model_state'][key]
                )
                
                for update in client_updates:
                    weight = update['num_samples'] / total_samples
                    averaged_param += weight * update['model_state'][key]
                
                averaged_state[key] = averaged_param
        
        return averaged_state
    
    def update_global_model(self, averaged_state: Dict):
        """글로벌 모델 업데이트"""
        self.global_model.load_state_dict(averaged_state)
    
    def broadcast_model(self, clients: List[FederatedClient]):
        """글로벌 모델을 클라이언트들에게 전송"""
        global_state = self.global_model.state_dict()
        
        for client in clients:
            client.model.load_state_dict(copy.deepcopy(global_state))
            # 개인화 모델의 일부도 업데이트 (옵션)
            client.personal_model.load_state_dict(copy.deepcopy(global_state))


class PrivacyPreservingFL:
    """프라이버시 보호 연합학습 통합 클래스"""
    
    def __init__(self, global_model: nn.Module, device: str = 'cpu'):
        self.server = FederatedLearningServer(global_model, device)
        self.dp = DifferentialPrivacy()
        self.device = device
    
    def train_round(self, clients: List[FederatedClient], 
                   selected_clients: List[int],
                   local_epochs: int = 1,
                   use_fedprox: bool = False,
                   fedprox_mu: float = 0.1,
                   use_dp: bool = False,
                   noise_scale: float = 0.1,
                   clip_bound: float = 1.0,
                   use_secure_agg: bool = False) -> Dict:
        """한 라운드의 연합학습 수행"""
        
        # 선택된 클라이언트들에게 글로벌 모델 전송
        selected_client_objects = [clients[i] for i in selected_clients]
        self.server.broadcast_model(selected_client_objects)
        
        # 로컬 학습 수행
        client_updates = []
        
        for client in selected_client_objects:
            # FedProx를 위한 글로벌 모델 참조
            global_model_ref = copy.deepcopy(self.server.global_model) if use_fedprox else None
            
            # 로컬 학습
            update = client.local_train(
                epochs=local_epochs,
                fedprox_mu=fedprox_mu if use_fedprox else 0.0,
                global_model=global_model_ref
            )
            
            # 차분 프라이버시 적용
            if use_dp:
                self.dp.add_noise_to_parameters(client.model, noise_scale)
                update['model_state'] = client.model.state_dict()
            
            client_updates.append(update)
        
        # 보안 집계 설정
        if use_secure_agg:
            self.server.setup_secure_aggregation(len(selected_clients))
        
        # 연합 평균 및 글로벌 모델 업데이트
        averaged_state = self.server.federated_averaging(
            client_updates, use_secure_aggregation=use_secure_agg
        )
        self.server.update_global_model(averaged_state)
        
        # 라운드 통계
        avg_loss = sum(update['loss'] for update in client_updates) / len(client_updates)
        total_samples = sum(update['num_samples'] for update in client_updates)
        
        round_stats = {
            'avg_loss': avg_loss,
            'total_samples': total_samples,
            'num_clients': len(selected_clients),
            'privacy_budget': self.dp.calculate_privacy_budget(noise_scale, clip_bound) if use_dp else None
        }
        
        self.server.round_history.append(round_stats)
        
        return round_stats


def create_non_iid_data(dataset_size: int = 1000, num_clients: int = 10, 
                       num_classes: int = 10, alpha: float = 0.1) -> List[TensorDataset]:
    """비동질적(Non-IID) 데이터 생성"""
    # 간단한 합성 데이터 생성
    X = torch.randn(dataset_size, 784)  # MNIST 유사
    
    # Dirichlet 분포를 사용한 비동질적 라벨 분배
    label_distribution = np.random.dirichlet([alpha] * num_classes, num_clients)
    
    client_datasets = []
    start_idx = 0
    
    for i in range(num_clients):
        client_size = dataset_size // num_clients
        end_idx = start_idx + client_size
        
        # 클라이언트별 라벨 분배
        client_labels = []
        for _ in range(client_size):
            label = np.random.choice(num_classes, p=label_distribution[i])
            client_labels.append(label)
        
        y = torch.tensor(client_labels, dtype=torch.long)
        client_X = X[start_idx:end_idx]
        
        client_dataset = TensorDataset(client_X, y)
        client_datasets.append(client_dataset)
        
        start_idx = end_idx
    
    return client_datasets


class SimpleNN(nn.Module):
    """간단한 신경망"""
    
    def __init__(self, input_dim: int = 784, hidden_dim: int = 128, 
                 num_classes: int = 10):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, num_classes)
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x


def run_federated_learning_experiment():
    """연합학습 실험 실행"""
    print("=== 연합학습 및 프라이버시 보호 AI 실험 ===\n")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"사용 장치: {device}")
    
    # 실험 설정
    num_clients = 20
    num_rounds = 50
    clients_per_round = 10
    local_epochs = 5
    
    # 비동질적 데이터 생성
    print("비동질적 데이터 생성 중...")
    client_datasets = create_non_iid_data(
        dataset_size=2000,
        num_clients=num_clients,
        alpha=0.1  # 낮을수록 더 비동질적
    )
    
    # 테스트 데이터
    test_X = torch.randn(500, 784)
    test_y = torch.randint(0, 10, (500,))
    test_dataset = TensorDataset(test_X, test_y)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # 클라이언트 생성
    clients = []
    for i in range(num_clients):
        model = SimpleNN()
        data_loader = DataLoader(client_datasets[i], batch_size=32, shuffle=True)
        client = FederatedClient(i, model, data_loader, lr=0.01, device=device)
        clients.append(client)
    
    # 실험 시나리오들
    scenarios = [
        {'name': 'FedAvg', 'use_fedprox': False, 'use_dp': False, 'use_secure_agg': False},
        {'name': 'FedProx', 'use_fedprox': True, 'use_dp': False, 'use_secure_agg': False, 'fedprox_mu': 0.1},
        {'name': 'FedAvg + DP', 'use_fedprox': False, 'use_dp': True, 'use_secure_agg': False, 'noise_scale': 0.1},
        {'name': 'FedAvg + SecAgg', 'use_fedprox': False, 'use_dp': False, 'use_secure_agg': True},
        {'name': 'Full Privacy', 'use_fedprox': True, 'use_dp': True, 'use_secure_agg': True, 'fedprox_mu': 0.1, 'noise_scale': 0.05}
    ]
    
    results = {}
    
    for scenario in scenarios:
        print(f"\n--- {scenario['name']} 실험 시작 ---")
        
        # 새로운 글로벌 모델로 시작
        global_model = SimpleNN()
        fl_system = PrivacyPreservingFL(global_model, device)
        
        # 클라이언트 모델 초기화
        for client in clients:
            client.model = SimpleNN()
            client.personal_model = SimpleNN()
            client.model.to(device)
            client.personal_model.to(device)
            client.optimizer = optim.SGD(client.model.parameters(), lr=0.01)
        
        scenario_results = {'losses': [], 'accuracies': [], 'privacy_budgets': []}
        
        # 연합학습 라운드 수행
        for round_num in range(num_rounds):
            # 클라이언트 랜덤 선택
            selected_clients = random.sample(range(num_clients), clients_per_round)
            
            # 훈련 라운드 실행
            round_stats = fl_system.train_round(
                clients=clients,
                selected_clients=selected_clients,
                local_epochs=local_epochs,
                **{k: v for k, v in scenario.items() if k != 'name'}
            )
            
            # 글로벌 모델 성능 평가
            fl_system.server.global_model.eval()
            test_loss = 0.0
            correct = 0
            total = 0
            
            with torch.no_grad():
                for data, target in test_loader:
                    data, target = data.to(device), target.to(device)
                    output = fl_system.server.global_model(data)
                    test_loss += F.cross_entropy(output, target, reduction='sum').item()
                    pred = output.argmax(dim=1)
                    correct += pred.eq(target).sum().item()
                    total += target.size(0)
            
            accuracy = correct / total
            test_loss = test_loss / total
            
            scenario_results['losses'].append(test_loss)
            scenario_results['accuracies'].append(accuracy)
            scenario_results['privacy_budgets'].append(round_stats.get('privacy_budget'))
            
            if (round_num + 1) % 10 == 0:
                print(f"  라운드 {round_num + 1}: 손실={test_loss:.4f}, 정확도={accuracy:.4f}")
                if round_stats.get('privacy_budget'):
                    print(f"    프라이버시 예산: ε={round_stats['privacy_budget']:.2f}")
        
        results[scenario['name']] = scenario_results
    
    # 개인화 학습 실험
    print("\n--- 개인화 연합학습 실험 ---")
    personalized_results = []
    
    for i, client in enumerate(clients[:5]):  # 처음 5개 클라이언트만
        # 글로벌 모델 성능
        global_perf = client.evaluate(test_loader, use_personal=False)
        
        # 개인화 학습 수행
        client.personalized_train(epochs=10)
        
        # 개인화 모델 성능
        personal_perf = client.evaluate(test_loader, use_personal=True)
        
        improvement = personal_perf['accuracy'] - global_perf['accuracy']
        
        personalized_results.append({
            'client_id': i,
            'global_accuracy': global_perf['accuracy'],
            'personal_accuracy': personal_perf['accuracy'],
            'improvement': improvement
        })
        
        print(f"클라이언트 {i}: 글로벌 {global_perf['accuracy']:.3f} -> 개인화 {personal_perf['accuracy']:.3f} (개선: {improvement:+.3f})")
    
    # 결과 시각화
    plt.figure(figsize=(15, 10))
    
    # 정확도 비교
    plt.subplot(2, 2, 1)
    for scenario_name, scenario_results in results.items():
        plt.plot(scenario_results['accuracies'], label=scenario_name, linewidth=2)
    plt.title('연합학습 정확도 비교')
    plt.xlabel('라운드')
    plt.ylabel('정확도')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 손실 비교
    plt.subplot(2, 2, 2)
    for scenario_name, scenario_results in results.items():
        plt.plot(scenario_results['losses'], label=scenario_name, linewidth=2)
    plt.title('연합학습 손실 비교')
    plt.xlabel('라운드')
    plt.ylabel('손실')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 프라이버시 예산 (DP 사용 시나리오만)
    plt.subplot(2, 2, 3)
    for scenario_name, scenario_results in results.items():
        if any(budget is not None for budget in scenario_results['privacy_budgets']):
            valid_budgets = [b for b in scenario_results['privacy_budgets'] if b is not None]
            if valid_budgets:
                plt.plot(valid_budgets, label=scenario_name, linewidth=2)
    plt.title('프라이버시 예산 (ε) 변화')
    plt.xlabel('라운드')
    plt.ylabel('ε')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 개인화 성능 개선
    plt.subplot(2, 2, 4)
    client_ids = [r['client_id'] for r in personalized_results]
    improvements = [r['improvement'] for r in personalized_results]
    plt.bar(client_ids, improvements, alpha=0.7)
    plt.title('개인화 학습 성능 개선')
    plt.xlabel('클라이언트 ID')
    plt.ylabel('정확도 개선')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('federated_learning_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 최종 성능 요약
    print("\n=== 최종 성능 요약 ===")
    for scenario_name, scenario_results in results.items():
        final_accuracy = scenario_results['accuracies'][-1]
        final_loss = scenario_results['losses'][-1]
        print(f"{scenario_name}: 정확도={final_accuracy:.4f}, 손실={final_loss:.4f}")
    
    avg_improvement = np.mean([r['improvement'] for r in personalized_results])
    print(f"평균 개인화 개선: {avg_improvement:+.4f}")
    
    return results, personalized_results


class AdvancedPrivacyTechniques:
    """고급 프라이버시 기법들"""
    
    @staticmethod
    def local_differential_privacy(data: torch.Tensor, epsilon: float) -> torch.Tensor:
        """로컬 차분 프라이버시"""
        # Randomized Response 메커니즘 시뮬레이션
        noise_scale = 2.0 / epsilon
        noise = torch.normal(0, noise_scale, size=data.shape)
        return data + noise.to(data.device)
    
    @staticmethod
    def k_anonymity_check(data: torch.Tensor, k: int = 5) -> bool:
        """k-익명성 확인 (시뮬레이션)"""
        # 실제로는 준식별자 기반으로 그룹핑해야 하지만,
        # 여기서는 데이터 분포의 유사성으로 시뮬레이션
        unique_patterns = torch.unique(data.round(decimals=1), dim=0)
        return len(unique_patterns) * k <= len(data)
    
    @staticmethod
    def l_diversity_synthesis(sensitive_data: torch.Tensor, l: int = 3) -> torch.Tensor:
        """l-다양성 합성 데이터 생성"""
        # 민감한 속성의 다양성 보장
        synthetic_data = torch.zeros_like(sensitive_data)
        
        for i in range(len(sensitive_data)):
            # l개의 다른 값들 중 랜덤 선택
            diverse_values = torch.rand(l) * sensitive_data.max()
            synthetic_data[i] = diverse_values[torch.randint(0, l, (1,))]
        
        return synthetic_data


def demonstrate_privacy_techniques():
    """프라이버시 기법 시연"""
    print("\n=== 고급 프라이버시 기법 시연 ===")
    
    # 테스트 데이터 생성
    sensitive_data = torch.randn(100, 10)
    
    # 로컬 차분 프라이버시
    ldp_data = AdvancedPrivacyTechniques.local_differential_privacy(
        sensitive_data, epsilon=1.0
    )
    
    # k-익명성 확인
    is_k_anonymous = AdvancedPrivacyTechniques.k_anonymity_check(
        sensitive_data, k=5
    )
    
    # l-다양성 합성 데이터
    synthetic_data = AdvancedPrivacyTechniques.l_diversity_synthesis(
        sensitive_data[:, 0], l=3
    )
    
    # 결과 출력
    print(f"원본 데이터 통계: 평균={sensitive_data.mean():.3f}, 표준편차={sensitive_data.std():.3f}")
    print(f"LDP 적용 데이터 통계: 평균={ldp_data.mean():.3f}, 표준편차={ldp_data.std():.3f}")
    print(f"k-익명성 만족: {'예' if is_k_anonymous else '아니오'}")
    print(f"합성 데이터 다양성: {len(torch.unique(synthetic_data))}개 고유값")
    
    # 유틸리티 손실 계산
    utility_loss = torch.mean((sensitive_data - ldp_data) ** 2)
    print(f"프라이버시로 인한 유틸리티 손실: {utility_loss:.4f}")


if __name__ == "__main__":
    # 시드 설정
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
    # 메인 실험 실행
    results, personalized_results = run_federated_learning_experiment()
    
    # 추가 프라이버시 기법 시연
    demonstrate_privacy_techniques()
    
    print("\n=== Week 7 완료: 연합학습과 프라이버시 보호 AI ===")
    print("구현 완료:")
    print("✓ 연합학습 (FedAvg, FedProx)")
    print("✓ 차분 프라이버시")
    print("✓ 동형암호 시뮬레이션")
    print("✓ 보안 집계")
    print("✓ 개인화 연합학습")
    print("✓ 고급 프라이버시 기법")
    print("\n핵심: 프라이버시 보호 + 분산 학습 + 개인화")