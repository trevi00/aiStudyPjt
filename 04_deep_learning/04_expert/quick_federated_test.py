"""
Quick Test: Week 7 Federated Learning & Privacy
연합학습과 프라이버시 핵심 개념 검증

빠른 테스트를 위한 핵심 구현:
1. 기본 연합학습 (FedAvg)
2. 차분 프라이버시
3. 개인화 학습
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
import copy
import random


class QuickFederatedClient:
    """간단한 연합학습 클라이언트"""
    
    def __init__(self, client_id, model, data_loader, lr=0.01):
        self.client_id = client_id
        self.model = copy.deepcopy(model)
        self.data_loader = data_loader
        self.optimizer = optim.SGD(self.model.parameters(), lr=lr)
    
    def local_train(self, epochs=1):
        """로컬 학습"""
        self.model.train()
        total_loss = 0.0
        num_samples = 0
        
        for epoch in range(epochs):
            for data, target in self.data_loader:
                self.optimizer.zero_grad()
                output = self.model(data)
                loss = F.cross_entropy(output, target)
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item() * data.size(0)
                num_samples += data.size(0)
        
        return {
            'loss': total_loss / num_samples,
            'num_samples': num_samples,
            'model_state': copy.deepcopy(self.model.state_dict())
        }
    
    def evaluate(self, test_loader):
        """모델 평가"""
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in test_loader:
                output = self.model(data)
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)
        
        return correct / total


class QuickDifferentialPrivacy:
    """간단한 차분 프라이버시"""
    
    @staticmethod
    def add_noise_to_model(model, noise_scale=0.1):
        """모델 파라미터에 가우시안 노이즈 추가"""
        with torch.no_grad():
            for param in model.parameters():
                noise = torch.normal(0, noise_scale, size=param.shape)
                param += noise


class QuickFederatedServer:
    """간단한 연합학습 서버"""
    
    def __init__(self, global_model):
        self.global_model = global_model
    
    def aggregate(self, client_updates):
        """FedAvg 집계"""
        averaged_state = {}
        total_samples = sum(update['num_samples'] for update in client_updates)
        
        for key in client_updates[0]['model_state'].keys():
            averaged_param = torch.zeros_like(client_updates[0]['model_state'][key])
            
            for update in client_updates:
                weight = update['num_samples'] / total_samples
                averaged_param += weight * update['model_state'][key]
            
            averaged_state[key] = averaged_param
        
        self.global_model.load_state_dict(averaged_state)
    
    def broadcast(self, clients):
        """글로벌 모델을 클라이언트들에게 전송"""
        global_state = self.global_model.state_dict()
        for client in clients:
            client.model.load_state_dict(copy.deepcopy(global_state))


class SimpleNet(nn.Module):
    """간단한 신경망"""
    
    def __init__(self, input_dim=4, hidden_dim=32, num_classes=3):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def create_synthetic_data(num_clients=5, samples_per_client=100):
    """합성 데이터 생성 (비동질적)"""
    client_datasets = []
    
    for i in range(num_clients):
        # 클라이언트별로 다른 분포의 데이터
        mean_shift = i * 0.5
        X = torch.randn(samples_per_client, 4) + mean_shift
        
        # 클라이언트별로 편향된 라벨 분포
        if i < 2:
            y = torch.randint(0, 2, (samples_per_client,))  # 클래스 0, 1 편향
        elif i < 4:
            y = torch.randint(1, 3, (samples_per_client,))  # 클래스 1, 2 편향
        else:
            y = torch.randint(0, 3, (samples_per_client,))  # 모든 클래스
        
        dataset = TensorDataset(X, y)
        client_datasets.append(dataset)
    
    return client_datasets


def run_quick_federated_test():
    """빠른 연합학습 테스트"""
    print("=== 빠른 연합학습 테스트 ===")
    
    # 데이터 준비
    client_datasets = create_synthetic_data(num_clients=5, samples_per_client=50)
    
    # 테스트 데이터
    test_X = torch.randn(100, 4)
    test_y = torch.randint(0, 3, (100,))
    test_loader = DataLoader(TensorDataset(test_X, test_y), batch_size=32)
    
    # 모델 및 클라이언트 생성
    clients = []
    for i, dataset in enumerate(client_datasets):
        model = SimpleNet()
        data_loader = DataLoader(dataset, batch_size=16, shuffle=True)
        client = QuickFederatedClient(i, model, data_loader)
        clients.append(client)
    
    # 서버 생성
    global_model = SimpleNet()
    server = QuickFederatedServer(global_model)
    
    # 실험 시나리오
    scenarios = [
        {'name': 'FedAvg', 'use_dp': False, 'noise_scale': 0.0},
        {'name': 'FedAvg + DP', 'use_dp': True, 'noise_scale': 0.05}
    ]
    
    results = {}
    
    for scenario in scenarios:
        print(f"\n--- {scenario['name']} ---")
        
        # 모델 초기화
        for client in clients:
            client.model = SimpleNet()
            client.optimizer = optim.SGD(client.model.parameters(), lr=0.01)
        server.global_model = SimpleNet()
        
        accuracies = []
        
        # 연합학습 라운드
        for round_num in range(10):
            # 클라이언트 선택 (여기서는 모든 클라이언트)
            selected_clients = clients
            
            # 글로벌 모델 전송
            server.broadcast(selected_clients)
            
            # 로컬 학습
            client_updates = []
            for client in selected_clients:
                update = client.local_train(epochs=2)
                
                # 차분 프라이버시 적용
                if scenario['use_dp']:
                    QuickDifferentialPrivacy.add_noise_to_model(
                        client.model, scenario['noise_scale']
                    )
                    update['model_state'] = client.model.state_dict()
                
                client_updates.append(update)
            
            # 집계 및 업데이트
            server.aggregate(client_updates)
            
            # 성능 평가
            test_client = QuickFederatedClient(999, server.global_model, None)
            accuracy = test_client.evaluate(test_loader)
            accuracies.append(accuracy)
            
            if (round_num + 1) % 3 == 0:
                print(f"  라운드 {round_num + 1}: 정확도 = {accuracy:.3f}")
        
        results[scenario['name']] = accuracies
    
    # 개인화 학습 테스트
    print("\n--- 개인화 학습 ---")
    client = clients[0]  # 첫 번째 클라이언트
    
    # 글로벌 모델 성능
    global_acc = client.evaluate(test_loader)
    
    # 개인화 학습 (추가 로컬 학습)
    for _ in range(5):
        client.local_train(epochs=1)
    
    personal_acc = client.evaluate(test_loader)
    improvement = personal_acc - global_acc
    
    print(f"글로벌 모델: {global_acc:.3f}")
    print(f"개인화 모델: {personal_acc:.3f}")
    print(f"개선: {improvement:+.3f}")
    
    # 결과 시각화
    plt.figure(figsize=(10, 5))
    
    # 정확도 비교
    plt.subplot(1, 2, 1)
    for name, accs in results.items():
        plt.plot(range(1, len(accs) + 1), accs, label=name, marker='o')
    plt.title('연합학습 정확도 비교')
    plt.xlabel('라운드')
    plt.ylabel('정확도')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 개인화 효과
    plt.subplot(1, 2, 2)
    categories = ['글로벌 모델', '개인화 모델']
    values = [global_acc, personal_acc]
    colors = ['skyblue', 'lightcoral']
    bars = plt.bar(categories, values, color=colors, alpha=0.7)
    plt.title('개인화 학습 효과')
    plt.ylabel('정확도')
    plt.ylim(0, max(values) * 1.2)
    
    # 막대 위에 값 표시
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('quick_federated_test.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 최종 결과 요약
    print("\n=== 결과 요약 ===")
    for name, accs in results.items():
        print(f"{name}: 최종 정확도 = {accs[-1]:.3f}")
    
    privacy_cost = results['FedAvg'][-1] - results['FedAvg + DP'][-1]
    print(f"프라이버시 비용: {privacy_cost:.3f}")
    print(f"개인화 개선: {improvement:+.3f}")


def demonstrate_privacy_concepts():
    """프라이버시 개념 시연"""
    print("\n=== 프라이버시 개념 시연 ===")
    
    # 원본 데이터
    original_data = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    print(f"원본 데이터: {original_data}")
    
    # 차분 프라이버시 노이즈 추가
    epsilon_values = [0.1, 1.0, 10.0]
    
    for epsilon in epsilon_values:
        noise_scale = 1.0 / epsilon  # 단순화된 계산
        noisy_data = original_data + torch.normal(0, noise_scale, (5,))
        
        utility_loss = torch.mean((original_data - noisy_data) ** 2)
        print(f"ε={epsilon}: 노이즈 데이터={noisy_data.round(decimals=2)}, "
              f"유틸리티 손실={utility_loss:.3f}")
    
    print("\n핵심 개념:")
    print("- ε 값이 작을수록 더 강한 프라이버시 보호")
    print("- 프라이버시와 유틸리티는 트레이드오프 관계")
    print("- 연합학습은 데이터를 중앙화하지 않고 학습 가능")


if __name__ == "__main__":
    # 시드 설정
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
    # 빠른 테스트 실행
    run_quick_federated_test()
    
    # 프라이버시 개념 시연
    demonstrate_privacy_concepts()
    
    print("\n=== Quick Test 완료 ===")
    print("✓ 연합학습 (FedAvg)")
    print("✓ 차분 프라이버시")
    print("✓ 개인화 학습")
    print("\n핵심: 분산학습 + 프라이버시 + 개인화")