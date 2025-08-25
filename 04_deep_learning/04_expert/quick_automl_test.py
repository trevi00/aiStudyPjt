"""
Quick Test: Week 8 Neural Architecture Search & AutoML
신경망 아키텍처 탐색 및 AutoML 핵심 개념 검증

빠른 테스트를 위한 핵심 구현:
1. 간단한 아키텍처 탐색
2. 베이지안 최적화 하이퍼파라미터 튜닝
3. 자동 특성 생성
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
import random
import copy


class SimpleSearchSpace:
    """간단한 아키텍처 탐색 공간"""
    
    OPERATIONS = ['conv3x3', 'conv5x5', 'maxpool', 'avgpool', 'skip']
    CHANNELS = [32, 64, 128]
    
    def sample_architecture(self):
        """랜덤 아키텍처 샘플링"""
        return {
            'operations': [random.choice(self.OPERATIONS) for _ in range(3)],
            'channels': [random.choice(self.CHANNELS) for _ in range(3)],
            'activation': random.choice(['relu', 'leaky_relu', 'gelu'])
        }


class QuickDynamicNet(nn.Module):
    """동적 생성 신경망 (간단 버전)"""
    
    def __init__(self, architecture, input_channels=1, num_classes=10):
        super(QuickDynamicNet, self).__init__()
        self.architecture = architecture
        
        layers = []
        current_channels = input_channels
        
        for i, (op, channels) in enumerate(zip(architecture['operations'], 
                                             architecture['channels'])):
            # 연산에 따른 레이어 생성
            if op == 'conv3x3':
                layers.append(nn.Conv2d(current_channels, channels, 3, padding=1))
            elif op == 'conv5x5':
                layers.append(nn.Conv2d(current_channels, channels, 5, padding=2))
            elif op == 'maxpool':
                layers.append(nn.MaxPool2d(2))
                layers.append(nn.Conv2d(current_channels, channels, 1))
            elif op == 'avgpool':
                layers.append(nn.AvgPool2d(2))
                layers.append(nn.Conv2d(current_channels, channels, 1))
            elif op == 'skip':
                if current_channels == channels:
                    layers.append(nn.Identity())
                else:
                    layers.append(nn.Conv2d(current_channels, channels, 1))
            
            # 정규화 및 활성화
            layers.append(nn.BatchNorm2d(channels))
            
            if architecture['activation'] == 'relu':
                layers.append(nn.ReLU(inplace=True))
            elif architecture['activation'] == 'leaky_relu':
                layers.append(nn.LeakyReLU(0.1, inplace=True))
            elif architecture['activation'] == 'gelu':
                layers.append(nn.GELU())
            
            current_channels = channels
        
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(current_channels, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


class QuickEvolutionaryNAS:
    """간단한 진화적 아키텍처 탐색"""
    
    def __init__(self, search_space, population_size=8):
        self.search_space = search_space
        self.population_size = population_size
        self.population = []
    
    def initialize_population(self):
        """초기 개체군 생성"""
        self.population = []
        for _ in range(self.population_size):
            individual = self.search_space.sample_architecture()
            self.population.append(individual)
        return self.population
    
    def mutate(self, individual):
        """돌연변이"""
        mutated = copy.deepcopy(individual)
        
        # 연산 변이
        if random.random() < 0.3:
            idx = random.randint(0, len(mutated['operations']) - 1)
            mutated['operations'][idx] = random.choice(self.search_space.OPERATIONS)
        
        # 채널 변이
        if random.random() < 0.3:
            idx = random.randint(0, len(mutated['channels']) - 1)
            mutated['channels'][idx] = random.choice(self.search_space.CHANNELS)
        
        # 활성화 함수 변이
        if random.random() < 0.2:
            mutated['activation'] = random.choice(['relu', 'leaky_relu', 'gelu'])
        
        return mutated
    
    def crossover(self, parent1, parent2):
        """교차"""
        child = copy.deepcopy(parent1)
        
        # 연산 교차
        crossover_point = random.randint(1, len(parent1['operations']) - 1)
        child['operations'][crossover_point:] = parent2['operations'][crossover_point:]
        child['channels'][crossover_point:] = parent2['channels'][crossover_point:]
        
        # 활성화 함수 교차
        if random.random() < 0.5:
            child['activation'] = parent2['activation']
        
        return child
    
    def evolve_generation(self, fitness_scores):
        """한 세대 진화"""
        # 상위 절반 선택
        sorted_indices = sorted(range(len(fitness_scores)), 
                              key=lambda i: fitness_scores[i], reverse=True)
        
        elite_size = self.population_size // 2
        elite_indices = sorted_indices[:elite_size]
        
        new_population = []
        
        # 엘리트 보존
        for idx in elite_indices:
            new_population.append(copy.deepcopy(self.population[idx]))
        
        # 교차 및 돌연변이
        while len(new_population) < self.population_size:
            parent1_idx = random.choice(elite_indices)
            parent2_idx = random.choice(elite_indices)
            
            child = self.crossover(self.population[parent1_idx], 
                                 self.population[parent2_idx])
            child = self.mutate(child)
            new_population.append(child)
        
        self.population = new_population
        return self.population


class QuickBayesianOptimization:
    """간단한 베이지안 최적화"""
    
    def __init__(self, parameter_space):
        self.parameter_space = parameter_space
        self.observations = []
    
    def suggest_parameters(self):
        """하이퍼파라미터 제안"""
        if len(self.observations) < 3:
            # 초기 랜덤 샘플링
            return self._random_sample()
        
        # 간단한 휴리스틱 기반 제안
        # 최고 성능 파라미터들 중에서 변형
        best_obs = max(self.observations, key=lambda x: x['score'])
        best_params = best_obs['parameters']
        
        # 작은 변형 적용
        new_params = {}
        for param_name, param_config in self.parameter_space.items():
            param_type = param_config['type']
            param_range = param_config['range']
            best_value = best_params[param_name]
            
            if param_type == 'continuous':
                # 가우시안 노이즈 추가
                noise = random.gauss(0, (param_range[1] - param_range[0]) * 0.1)
                new_value = np.clip(best_value + noise, param_range[0], param_range[1])
            elif param_type == 'discrete':
                # 랜덤하게 선택하거나 기존 값 유지
                if random.random() < 0.3:
                    new_value = random.choice(param_range)
                else:
                    new_value = best_value
            else:
                new_value = best_value
            
            new_params[param_name] = new_value
        
        return new_params
    
    def _random_sample(self):
        """랜덤 샘플링"""
        sample = {}
        
        for param_name, param_config in self.parameter_space.items():
            param_type = param_config['type']
            param_range = param_config['range']
            
            if param_type == 'continuous':
                value = random.uniform(param_range[0], param_range[1])
            elif param_type == 'discrete':
                value = random.choice(param_range)
            else:
                value = param_range[0]
            
            sample[param_name] = value
        
        return sample
    
    def observe(self, parameters, score):
        """관찰 결과 기록"""
        self.observations.append({
            'parameters': parameters,
            'score': score
        })


class QuickAutoFeatures:
    """간단한 자동 특성 생성"""
    
    def __init__(self, max_features=20):
        self.max_features = max_features
    
    def generate_features(self, X):
        """자동 특성 생성"""
        enhanced = [X]
        
        # 기본 변환들
        for i in range(min(3, X.shape[1])):
            col = X[:, i:i+1]
            
            # 제곱
            enhanced.append(col ** 2)
            
            # 제곱근 (절댓값)
            enhanced.append(torch.sqrt(torch.abs(col)))
            
            # 로그 (절댓값 + 작은 값)
            enhanced.append(torch.log(torch.abs(col) + 1e-8))
            
            if len(enhanced) >= self.max_features:
                break
        
        # 특성 조합
        for i in range(min(2, X.shape[1])):
            for j in range(i+1, min(3, X.shape[1])):
                if len(enhanced) >= self.max_features:
                    break
                
                col_i = X[:, i:i+1]
                col_j = X[:, j:j+1]
                
                # 곱셈
                enhanced.append(col_i * col_j)
                
                # 차이
                enhanced.append(torch.abs(col_i - col_j))
        
        result = torch.cat(enhanced, dim=1)
        
        # 최대 특성 수 제한
        if result.shape[1] > self.max_features:
            result = result[:, :self.max_features]
        
        return result


def evaluate_quick_architecture(architecture, train_loader, val_loader, epochs=3):
    """빠른 아키텍처 평가"""
    try:
        model = QuickDynamicNet(architecture, input_channels=1, num_classes=3)
        optimizer = optim.Adam(model.parameters(), lr=0.01)
        criterion = nn.CrossEntropyLoss()
        
        # 빠른 학습
        model.train()
        for epoch in range(epochs):
            for batch_idx, (data, target) in enumerate(train_loader):
                if batch_idx >= 5:  # 빠른 학습을 위해 제한
                    break
                
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
        
        # 검증
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(val_loader):
                if batch_idx >= 3:
                    break
                
                output = model(data)
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)
        
        return correct / total if total > 0 else 0.0
        
    except Exception as e:
        print(f"평가 실패: {e}")
        return 0.0


def run_quick_automl_test():
    """빠른 AutoML 테스트"""
    print("=== 빠른 AutoML 테스트 ===")
    
    # 데이터 생성
    train_X = torch.randn(300, 1, 16, 16)
    train_y = torch.randint(0, 3, (300,))
    val_X = torch.randn(60, 1, 16, 16)
    val_y = torch.randint(0, 3, (60,))
    
    train_dataset = TensorDataset(train_X, train_y)
    val_dataset = TensorDataset(val_X, val_y)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    
    # 1. 진화적 아키텍처 탐색
    print("\n--- 1. 진화적 아키텍처 탐색 ---")
    
    search_space = SimpleSearchSpace()
    enas = QuickEvolutionaryNAS(search_space, population_size=6)
    population = enas.initialize_population()
    
    generation_best = []
    
    for generation in range(3):
        print(f"세대 {generation + 1}...")
        
        # 개체 평가
        fitness_scores = []
        for i, individual in enumerate(population):
            score = evaluate_quick_architecture(individual, train_loader, val_loader)
            fitness_scores.append(score)
            print(f"  개체 {i}: {score:.3f}")
        
        best_score = max(fitness_scores)
        generation_best.append(best_score)
        print(f"세대 최고: {best_score:.3f}")
        
        # 진화
        if generation < 2:
            population = enas.evolve_generation(fitness_scores)
    
    # 2. 베이지안 최적화 테스트
    print("\n--- 2. 베이지안 최적화 ---")
    
    param_space = {
        'learning_rate': {'type': 'continuous', 'range': [0.001, 0.1]},
        'hidden_dim': {'type': 'discrete', 'range': [32, 64, 128]},
        'dropout': {'type': 'continuous', 'range': [0.0, 0.5]}
    }
    
    bayesian_opt = QuickBayesianOptimization(param_space)
    bo_scores = []
    
    for iteration in range(5):
        params = bayesian_opt.suggest_parameters()
        
        # 간단한 MLP로 테스트
        test_model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16*16, params['hidden_dim']),
            nn.ReLU(),
            nn.Dropout(params['dropout']),
            nn.Linear(params['hidden_dim'], 3)
        )
        
        optimizer = optim.Adam(test_model.parameters(), lr=params['learning_rate'])
        criterion = nn.CrossEntropyLoss()
        
        # 빠른 학습
        test_model.train()
        for epoch in range(3):
            for batch_idx, (data, target) in enumerate(train_loader):
                if batch_idx >= 4:
                    break
                
                optimizer.zero_grad()
                output = test_model(data.view(data.size(0), -1))
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
        
        # 평가
        test_model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(val_loader):
                if batch_idx >= 2:
                    break
                
                output = test_model(data.view(data.size(0), -1))
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)
        
        accuracy = correct / total if total > 0 else 0.0
        bo_scores.append(accuracy)
        
        bayesian_opt.observe(params, accuracy)
        print(f"반복 {iteration + 1}: LR={params['learning_rate']:.4f}, "
              f"Hidden={params['hidden_dim']}, Dropout={params['dropout']:.3f}, "
              f"정확도={accuracy:.3f}")
    
    # 3. 자동 특성 생성 테스트
    print("\n--- 3. 자동 특성 생성 ---")
    
    # 표형 데이터 생성
    tabular_X = torch.randn(200, 5)
    tabular_y = torch.randint(0, 2, (200,))
    
    auto_features = QuickAutoFeatures(max_features=15)
    enhanced_X = auto_features.generate_features(tabular_X)
    
    print(f"원본 특성 수: {tabular_X.shape[1]}")
    print(f"생성된 특성 수: {enhanced_X.shape[1]}")
    
    # 성능 비교
    def test_tabular_model(X, y):
        dataset = TensorDataset(X, y)
        loader = DataLoader(dataset, batch_size=32, shuffle=True)
        
        model = nn.Sequential(
            nn.Linear(X.shape[1], 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 2)
        )
        
        optimizer = optim.Adam(model.parameters(), lr=0.01)
        criterion = nn.CrossEntropyLoss()
        
        model.train()
        for epoch in range(10):
            for data, target in loader:
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
        
        model.eval()
        with torch.no_grad():
            output = model(X)
            pred = output.argmax(dim=1)
            accuracy = pred.eq(y).sum().item() / len(y)
        
        return accuracy
    
    original_acc = test_tabular_model(tabular_X, tabular_y)
    enhanced_acc = test_tabular_model(enhanced_X, tabular_y)
    
    print(f"원본 특성 정확도: {original_acc:.3f}")
    print(f"생성 특성 정확도: {enhanced_acc:.3f}")
    print(f"개선: {enhanced_acc - original_acc:+.3f}")
    
    # 결과 시각화
    plt.figure(figsize=(12, 8))
    
    # 1. 진화적 NAS
    plt.subplot(2, 2, 1)
    plt.plot(range(1, len(generation_best) + 1), generation_best, 'b-o', linewidth=2)
    plt.title('진화적 아키텍처 탐색')
    plt.xlabel('세대')
    plt.ylabel('최고 정확도')
    plt.grid(True, alpha=0.3)
    
    # 2. 베이지안 최적화
    plt.subplot(2, 2, 2)
    plt.plot(range(1, len(bo_scores) + 1), bo_scores, 'r-s', linewidth=2)
    plt.title('베이지안 최적화')
    plt.xlabel('반복')
    plt.ylabel('정확도')
    plt.grid(True, alpha=0.3)
    
    # 3. 특성 생성 효과
    plt.subplot(2, 2, 3)
    categories = ['원본', '생성']
    scores = [original_acc, enhanced_acc]
    colors = ['lightblue', 'lightcoral']
    bars = plt.bar(categories, scores, color=colors, alpha=0.7)
    plt.title('자동 특성 생성 효과')
    plt.ylabel('정확도')
    plt.ylim(0, max(scores) * 1.2)
    
    for bar, score in zip(bars, scores):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{score:.3f}', ha='center', va='bottom')
    
    # 4. 성능 비교
    plt.subplot(2, 2, 4)
    methods = ['진화적 NAS', '베이지안 최적화']
    best_scores = [max(generation_best), max(bo_scores)]
    colors = ['skyblue', 'lightgreen']
    bars = plt.bar(methods, best_scores, color=colors, alpha=0.7)
    plt.title('방법별 최고 성능')
    plt.ylabel('정확도')
    plt.ylim(0, max(best_scores) * 1.2)
    
    for bar, score in zip(bars, best_scores):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{score:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('quick_automl_test.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 결과 요약
    print("\n=== 결과 요약 ===")
    print(f"진화적 NAS 최고 성능: {max(generation_best):.3f}")
    print(f"베이지안 최적화 최고 성능: {max(bo_scores):.3f}")
    print(f"특성 생성 개선: {enhanced_acc - original_acc:+.3f}")
    
    return {
        'enas_best': max(generation_best),
        'bo_best': max(bo_scores),
        'feature_improvement': enhanced_acc - original_acc
    }


def demonstrate_automl_concepts():
    """AutoML 핵심 개념 설명"""
    print("\n=== AutoML 핵심 개념 ===")
    
    print("1. Neural Architecture Search (NAS):")
    print("   - 최적의 신경망 구조를 자동으로 찾는 기술")
    print("   - 진화적 알고리즘, 강화학습, 차별화 가능한 탐색 등")
    
    print("\n2. 하이퍼파라미터 최적화:")
    print("   - 학습률, 배치크기, 정규화 등을 자동 튜닝")
    print("   - 베이지안 최적화, 그리드 서치, 랜덤 서치 등")
    
    print("\n3. 자동 특성 엔지니어링:")
    print("   - 원본 데이터에서 유용한 특성을 자동 생성")
    print("   - 수학적 변환, 특성 조합, 선택 등")
    
    print("\n4. AutoML의 장점:")
    print("   - 전문 지식 없이도 고성능 모델 구축")
    print("   - 시행착오 시간 단축")
    print("   - 일관성 있는 실험 관리")
    
    print("\n5. 주요 도전과제:")
    print("   - 계산 비용이 높음")
    print("   - 탐색 공간 설계의 어려움")
    print("   - 도메인 특화 지식 반영의 한계")


if __name__ == "__main__":
    # 시드 설정
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
    # 빠른 테스트 실행
    results = run_quick_automl_test()
    
    # 핵심 개념 설명
    demonstrate_automl_concepts()
    
    print(f"\n=== Quick Test 완료 ===")
    print("✓ 진화적 아키텍처 탐색")
    print("✓ 베이지안 최적화")
    print("✓ 자동 특성 생성")
    print(f"\n핵심: 자동화 + 최적화 + 탐색")