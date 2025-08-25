"""
Week 8: Neural Architecture Search & AutoML
신경망 아키텍처 탐색 및 자동화 머신러닝 구현

주요 구현사항:
1. 진화적 신경망 아키텍처 탐색 (ENAS)
2. 차별화 가능한 아키텍처 탐색 (DARTS)
3. 하이퍼파라미터 자동 튜닝 (Bayesian Optimization)
4. 자동 특성 엔지니어링
5. 멀티태스크 학습 자동화
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple, Optional, Union
import random
import copy
import math
from collections import defaultdict, deque
import time
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from scipy.optimize import minimize
import itertools


class SearchSpace:
    """신경망 아키텍처 탐색 공간 정의"""
    
    OPERATIONS = [
        'conv_1x1',
        'conv_3x3',
        'conv_5x5',
        'dw_conv_3x3',
        'sep_conv_3x3',
        'max_pool_3x3',
        'avg_pool_3x3',
        'skip_connect',
        'none'
    ]
    
    ACTIVATION_FUNCTIONS = [
        'relu',
        'leaky_relu', 
        'elu',
        'swish',
        'gelu'
    ]
    
    NORMALIZATION_LAYERS = [
        'batch_norm',
        'layer_norm',
        'instance_norm',
        'group_norm',
        'none'
    ]
    
    def __init__(self, num_layers: int = 8, num_channels: List[int] = None):
        self.num_layers = num_layers
        self.num_channels = num_channels or [32, 64, 128, 256]
        
    def sample_architecture(self) -> Dict:
        """랜덤 아키텍처 샘플링"""
        architecture = {
            'layers': [],
            'connections': [],
            'activation': random.choice(self.ACTIVATION_FUNCTIONS),
            'normalization': random.choice(self.NORMALIZATION_LAYERS)
        }
        
        for i in range(self.num_layers):
            layer = {
                'operation': random.choice(self.OPERATIONS),
                'channels': random.choice(self.num_channels),
                'kernel_size': random.choice([1, 3, 5]),
                'stride': random.choice([1, 2]) if i % 2 == 0 else 1
            }
            architecture['layers'].append(layer)
            
            # 연결 패턴 (이전 레이어들과의 연결)
            if i > 0:
                connections = random.sample(range(i), min(i, 3))
                architecture['connections'].append(connections)
            else:
                architecture['connections'].append([])
        
        return architecture


class DynamicConvNet(nn.Module):
    """동적으로 생성되는 합성곱 신경망"""
    
    def __init__(self, architecture: Dict, input_channels: int = 3, num_classes: int = 10):
        super(DynamicConvNet, self).__init__()
        self.architecture = architecture
        self.input_channels = input_channels
        self.num_classes = num_classes
        
        # 레이어 구성
        self.layers = nn.ModuleList()
        self.activations = nn.ModuleDict()
        self.normalizations = nn.ModuleDict()
        
        current_channels = input_channels
        
        for i, layer_config in enumerate(architecture['layers']):
            layer = self._create_layer(layer_config, current_channels)
            self.layers.append(layer)
            
            # 활성화 함수
            self.activations[f'act_{i}'] = self._create_activation(architecture['activation'])
            
            # 정규화 레이어
            norm_layer = self._create_normalization(
                architecture['normalization'], 
                layer_config['channels']
            )
            if norm_layer is not None:
                self.normalizations[f'norm_{i}'] = norm_layer
            
            current_channels = layer_config['channels']
        
        # 분류기
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(current_channels, num_classes)
        
    def _create_layer(self, config: Dict, input_channels: int) -> nn.Module:
        """레이어 생성"""
        op_type = config['operation']
        out_channels = config['channels']
        kernel_size = config['kernel_size']
        stride = config['stride']
        
        if op_type == 'conv_1x1':
            return nn.Conv2d(input_channels, out_channels, 1, stride, 0)
        elif op_type == 'conv_3x3':
            return nn.Conv2d(input_channels, out_channels, 3, stride, 1)
        elif op_type == 'conv_5x5':
            return nn.Conv2d(input_channels, out_channels, 5, stride, 2)
        elif op_type == 'dw_conv_3x3':
            return nn.Conv2d(input_channels, input_channels, 3, stride, 1, groups=input_channels)
        elif op_type == 'sep_conv_3x3':
            return nn.Sequential(
                nn.Conv2d(input_channels, input_channels, 3, stride, 1, groups=input_channels),
                nn.Conv2d(input_channels, out_channels, 1, 1, 0)
            )
        elif op_type == 'max_pool_3x3':
            pool = nn.MaxPool2d(3, stride, 1)
            conv = nn.Conv2d(input_channels, out_channels, 1, 1, 0)
            return nn.Sequential(pool, conv)
        elif op_type == 'avg_pool_3x3':
            pool = nn.AvgPool2d(3, stride, 1)
            conv = nn.Conv2d(input_channels, out_channels, 1, 1, 0)
            return nn.Sequential(pool, conv)
        elif op_type == 'skip_connect':
            if input_channels == out_channels and stride == 1:
                return nn.Identity()
            else:
                return nn.Conv2d(input_channels, out_channels, 1, stride, 0)
        else:  # 'none'
            return nn.Conv2d(input_channels, out_channels, 1, stride, 0)
    
    def _create_activation(self, activation_type: str) -> nn.Module:
        """활성화 함수 생성"""
        if activation_type == 'relu':
            return nn.ReLU(inplace=True)
        elif activation_type == 'leaky_relu':
            return nn.LeakyReLU(0.1, inplace=True)
        elif activation_type == 'elu':
            return nn.ELU(inplace=True)
        elif activation_type == 'swish':
            return nn.SiLU(inplace=True)
        elif activation_type == 'gelu':
            return nn.GELU()
        else:
            return nn.ReLU(inplace=True)
    
    def _create_normalization(self, norm_type: str, num_features: int) -> Optional[nn.Module]:
        """정규화 레이어 생성"""
        if norm_type == 'batch_norm':
            return nn.BatchNorm2d(num_features)
        elif norm_type == 'layer_norm':
            return nn.GroupNorm(1, num_features)
        elif norm_type == 'instance_norm':
            return nn.InstanceNorm2d(num_features)
        elif norm_type == 'group_norm':
            return nn.GroupNorm(min(32, num_features), num_features)
        else:
            return None
    
    def forward(self, x):
        """순전파"""
        layer_outputs = [x]
        
        for i, layer in enumerate(self.layers):
            # 이전 레이어들의 출력을 연결
            connections = self.architecture['connections'][i] if i < len(self.architecture['connections']) else []
            
            if connections:
                # 연결된 레이어들의 출력을 합성
                inputs = []
                for conn_idx in connections:
                    if conn_idx < len(layer_outputs):
                        conn_output = layer_outputs[conn_idx]
                        # 크기 맞추기 (간단한 방법)
                        if conn_output.shape[-2:] != x.shape[-2:]:
                            conn_output = F.adaptive_avg_pool2d(conn_output, x.shape[-2:])
                        inputs.append(conn_output)
                
                if inputs:
                    # 채널 차원에서 연결
                    if len(inputs) > 1:
                        try:
                            x = torch.cat([x] + inputs, dim=1)
                        except:
                            # 크기가 맞지 않으면 현재 입력만 사용
                            pass
            
            x = layer(x)
            
            # 정규화
            if f'norm_{i}' in self.normalizations:
                x = self.normalizations[f'norm_{i}'](x)
            
            # 활성화
            x = self.activations[f'act_{i}'](x)
            
            layer_outputs.append(x)
        
        # 글로벌 풀링 및 분류
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        
        return x


class EvolutionaryNAS:
    """진화적 신경망 아키텍처 탐색"""
    
    def __init__(self, search_space: SearchSpace, population_size: int = 20, 
                 mutation_rate: float = 0.1, crossover_rate: float = 0.7):
        self.search_space = search_space
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.population = []
        self.fitness_history = []
        
    def initialize_population(self) -> List[Dict]:
        """초기 개체군 생성"""
        population = []
        for _ in range(self.population_size):
            individual = self.search_space.sample_architecture()
            population.append(individual)
        
        self.population = population
        return population
    
    def mutate(self, individual: Dict) -> Dict:
        """돌연변이"""
        mutated = copy.deepcopy(individual)
        
        if random.random() < self.mutation_rate:
            # 레이어 변이
            layer_idx = random.randint(0, len(mutated['layers']) - 1)
            layer = mutated['layers'][layer_idx]
            
            mutation_type = random.choice(['operation', 'channels', 'kernel_size'])
            
            if mutation_type == 'operation':
                layer['operation'] = random.choice(self.search_space.OPERATIONS)
            elif mutation_type == 'channels':
                layer['channels'] = random.choice(self.search_space.num_channels)
            elif mutation_type == 'kernel_size':
                layer['kernel_size'] = random.choice([1, 3, 5])
        
        if random.random() < self.mutation_rate:
            # 활성화 함수 변이
            mutated['activation'] = random.choice(self.search_space.ACTIVATION_FUNCTIONS)
        
        if random.random() < self.mutation_rate:
            # 정규화 변이
            mutated['normalization'] = random.choice(self.search_space.NORMALIZATION_LAYERS)
        
        return mutated
    
    def crossover(self, parent1: Dict, parent2: Dict) -> Tuple[Dict, Dict]:
        """교차"""
        if random.random() > self.crossover_rate:
            return copy.deepcopy(parent1), copy.deepcopy(parent2)
        
        child1 = copy.deepcopy(parent1)
        child2 = copy.deepcopy(parent2)
        
        # 레이어 교차
        crossover_point = random.randint(1, len(parent1['layers']) - 1)
        
        child1['layers'][crossover_point:] = copy.deepcopy(parent2['layers'][crossover_point:])
        child2['layers'][crossover_point:] = copy.deepcopy(parent1['layers'][crossover_point:])
        
        # 연결 패턴 교차
        child1['connections'][crossover_point:] = copy.deepcopy(parent2['connections'][crossover_point:])
        child2['connections'][crossover_point:] = copy.deepcopy(parent1['connections'][crossover_point:])
        
        # 기타 속성 교차
        if random.random() < 0.5:
            child1['activation'] = parent2['activation']
            child2['activation'] = parent1['activation']
        
        if random.random() < 0.5:
            child1['normalization'] = parent2['normalization']
            child2['normalization'] = parent1['normalization']
        
        return child1, child2
    
    def select_parents(self, fitness_scores: List[float]) -> List[int]:
        """부모 선택 (토너먼트 선택)"""
        parents = []
        
        for _ in range(self.population_size):
            tournament_size = 3
            tournament_indices = random.sample(range(len(fitness_scores)), 
                                             min(tournament_size, len(fitness_scores)))
            
            best_idx = max(tournament_indices, key=lambda i: fitness_scores[i])
            parents.append(best_idx)
        
        return parents
    
    def evolve_generation(self, fitness_scores: List[float]) -> List[Dict]:
        """한 세대 진화"""
        # 부모 선택
        parent_indices = self.select_parents(fitness_scores)
        
        # 새로운 개체군 생성
        new_population = []
        
        # 엘리트 보존 (상위 10%)
        elite_size = max(1, self.population_size // 10)
        elite_indices = sorted(range(len(fitness_scores)), 
                             key=lambda i: fitness_scores[i], reverse=True)[:elite_size]
        
        for idx in elite_indices:
            new_population.append(copy.deepcopy(self.population[idx]))
        
        # 교차 및 돌연변이
        while len(new_population) < self.population_size:
            parent1_idx = random.choice(parent_indices)
            parent2_idx = random.choice(parent_indices)
            
            parent1 = self.population[parent1_idx]
            parent2 = self.population[parent2_idx]
            
            child1, child2 = self.crossover(parent1, parent2)
            child1 = self.mutate(child1)
            child2 = self.mutate(child2)
            
            new_population.extend([child1, child2])
        
        # 개체군 크기 조정
        self.population = new_population[:self.population_size]
        
        return self.population


class DifferentiableNAS:
    """차별화 가능한 아키텍처 탐색 (DARTS 스타일)"""
    
    def __init__(self, search_space: SearchSpace, num_nodes: int = 4):
        self.search_space = search_space
        self.num_nodes = num_nodes
        
        # 아키텍처 파라미터 (각 연산에 대한 가중치)
        self.alpha_normal = nn.Parameter(
            torch.randn(num_nodes, len(search_space.OPERATIONS))
        )
        self.alpha_reduce = nn.Parameter(
            torch.randn(num_nodes, len(search_space.OPERATIONS))
        )
        
    def architecture_parameters(self):
        """아키텍처 파라미터 반환"""
        return [self.alpha_normal, self.alpha_reduce]
    
    def get_architecture_weights(self) -> Dict:
        """현재 아키텍처 가중치 반환"""
        return {
            'normal': F.softmax(self.alpha_normal, dim=-1),
            'reduce': F.softmax(self.alpha_reduce, dim=-1)
        }
    
    def sample_architecture_from_weights(self) -> Dict:
        """가중치 기반 아키텍처 샘플링"""
        weights = self.get_architecture_weights()
        
        architecture = {
            'layers': [],
            'connections': [],
            'activation': 'relu',
            'normalization': 'batch_norm'
        }
        
        # 각 노드별로 최고 가중치를 갖는 연산 선택
        for node in range(self.num_nodes):
            normal_op_idx = torch.argmax(weights['normal'][node]).item()
            reduce_op_idx = torch.argmax(weights['reduce'][node]).item()
            
            normal_op = self.search_space.OPERATIONS[normal_op_idx]
            reduce_op = self.search_space.OPERATIONS[reduce_op_idx]
            
            # 일반 레이어
            layer_normal = {
                'operation': normal_op,
                'channels': 64,
                'kernel_size': 3,
                'stride': 1
            }
            
            # 축소 레이어 (다운샘플링)
            layer_reduce = {
                'operation': reduce_op,
                'channels': 128,
                'kernel_size': 3,
                'stride': 2
            }
            
            architecture['layers'].extend([layer_normal, layer_reduce])
            architecture['connections'].extend([[], []])
        
        return architecture


class BayesianOptimization:
    """베이지안 최적화를 통한 하이퍼파라미터 튜닝"""
    
    def __init__(self, parameter_space: Dict, acquisition_function: str = 'ei'):
        self.parameter_space = parameter_space
        self.acquisition_function = acquisition_function
        self.observations = []
        self.gp_model = None
        
    def suggest_parameters(self) -> Dict:
        """다음 시도할 하이퍼파라미터 제안"""
        if len(self.observations) < 2:
            # 초기 랜덤 샘플링
            return self._random_sample()
        
        # 가우시안 프로세스 업데이트
        self._update_gp_model()
        
        # 획득 함수 최적화
        best_params = self._optimize_acquisition()
        
        return best_params
    
    def _random_sample(self) -> Dict:
        """랜덤 샘플링"""
        sample = {}
        
        for param_name, param_config in self.parameter_space.items():
            param_type = param_config['type']
            param_range = param_config['range']
            
            if param_type == 'continuous':
                value = random.uniform(param_range[0], param_range[1])
            elif param_type == 'discrete':
                value = random.choice(param_range)
            elif param_type == 'integer':
                value = random.randint(param_range[0], param_range[1])
            else:
                value = param_range[0]  # 기본값
            
            sample[param_name] = value
        
        return sample
    
    def _update_gp_model(self):
        """가우시안 프로세스 모델 업데이트"""
        if not self.observations:
            return
        
        # 관찰된 데이터 준비
        X = []
        y = []
        
        for obs in self.observations:
            params = obs['parameters']
            score = obs['score']
            
            # 파라미터를 벡터로 변환
            x_vec = []
            for param_name in sorted(self.parameter_space.keys()):
                value = params[param_name]
                if isinstance(value, str):
                    # 문자열을 숫자로 매핑
                    choices = self.parameter_space[param_name]['range']
                    value = choices.index(value) if value in choices else 0
                x_vec.append(float(value))
            
            X.append(x_vec)
            y.append(score)
        
        X = np.array(X)
        y = np.array(y)
        
        # 가우시안 프로세스 학습
        kernel = Matern(length_scale=1.0, nu=2.5)
        self.gp_model = GaussianProcessRegressor(kernel=kernel, alpha=1e-6)
        self.gp_model.fit(X, y)
    
    def _optimize_acquisition(self) -> Dict:
        """획득 함수 최적화"""
        best_score = float('-inf')
        best_params = None
        
        # 랜덤 샘플링으로 최적화 (실제로는 더 정교한 방법 사용)
        for _ in range(100):
            params = self._random_sample()
            
            # 파라미터를 벡터로 변환
            x_vec = []
            for param_name in sorted(self.parameter_space.keys()):
                value = params[param_name]
                if isinstance(value, str):
                    choices = self.parameter_space[param_name]['range']
                    value = choices.index(value) if value in choices else 0
                x_vec.append(float(value))
            
            X_test = np.array([x_vec])
            
            # 획득 함수 계산
            if self.gp_model is not None:
                mean, std = self.gp_model.predict(X_test, return_std=True)
                
                if self.acquisition_function == 'ei':
                    # Expected Improvement
                    best_observed = max(obs['score'] for obs in self.observations)
                    z = (mean - best_observed) / (std + 1e-9)
                    from scipy.stats import norm
                    ei = (mean - best_observed) * norm.cdf(z) + std * norm.pdf(z)
                    score = ei[0]
                else:
                    # Upper Confidence Bound
                    score = mean[0] + 2.0 * std[0]
            else:
                score = random.random()
            
            if score > best_score:
                best_score = score
                best_params = params
        
        return best_params or self._random_sample()
    
    def observe(self, parameters: Dict, score: float):
        """관찰 결과 기록"""
        self.observations.append({
            'parameters': parameters,
            'score': score
        })


class AutoFeatureEngineering:
    """자동 특성 엔지니어링"""
    
    TRANSFORMATIONS = [
        'log',
        'sqrt',
        'square',
        'exp',
        'sin',
        'cos',
        'polynomial_2',
        'polynomial_3',
        'binning',
        'normalize',
        'standardize'
    ]
    
    def __init__(self, max_features: int = 50):
        self.max_features = max_features
        self.selected_transformations = []
        self.feature_importance = {}
        
    def generate_features(self, X: torch.Tensor) -> torch.Tensor:
        """자동으로 특성 생성"""
        original_features = X.shape[1]
        enhanced_features = [X]
        
        # 각 변환 적용
        for i in range(original_features):
            feature_col = X[:, i:i+1]
            
            for transform_name in random.sample(self.TRANSFORMATIONS, 
                                              min(3, len(self.TRANSFORMATIONS))):
                try:
                    transformed = self._apply_transformation(feature_col, transform_name)
                    if transformed is not None:
                        enhanced_features.append(transformed)
                        
                        if len(enhanced_features) >= self.max_features:
                            break
                except:
                    continue
            
            if len(enhanced_features) >= self.max_features:
                break
        
        # 특성 결합
        result = torch.cat(enhanced_features, dim=1)
        
        # 최대 특성 수 제한
        if result.shape[1] > self.max_features:
            result = result[:, :self.max_features]
        
        return result
    
    def _apply_transformation(self, feature: torch.Tensor, 
                            transform_name: str) -> Optional[torch.Tensor]:
        """변환 적용"""
        try:
            if transform_name == 'log':
                return torch.log(torch.abs(feature) + 1e-8)
            elif transform_name == 'sqrt':
                return torch.sqrt(torch.abs(feature))
            elif transform_name == 'square':
                return feature ** 2
            elif transform_name == 'exp':
                return torch.exp(torch.clamp(feature, -10, 10))
            elif transform_name == 'sin':
                return torch.sin(feature)
            elif transform_name == 'cos':
                return torch.cos(feature)
            elif transform_name == 'polynomial_2':
                return feature ** 2
            elif transform_name == 'polynomial_3':
                return feature ** 3
            elif transform_name == 'binning':
                # 간단한 비닝
                return torch.floor(feature * 10) / 10
            elif transform_name == 'normalize':
                return (feature - feature.min()) / (feature.max() - feature.min() + 1e-8)
            elif transform_name == 'standardize':
                return (feature - feature.mean()) / (feature.std() + 1e-8)
            else:
                return None
        except:
            return None


class MultiTaskLearning:
    """자동 멀티태스크 학습"""
    
    def __init__(self, num_tasks: int, shared_layers: int = 3):
        self.num_tasks = num_tasks
        self.shared_layers = shared_layers
        
    def create_multitask_model(self, input_dim: int, hidden_dim: int = 128) -> nn.Module:
        """멀티태스크 모델 생성"""
        return MultiTaskNetwork(input_dim, hidden_dim, self.num_tasks, self.shared_layers)


class MultiTaskNetwork(nn.Module):
    """멀티태스크 신경망"""
    
    def __init__(self, input_dim: int, hidden_dim: int, num_tasks: int, shared_layers: int):
        super(MultiTaskNetwork, self).__init__()
        self.num_tasks = num_tasks
        
        # 공유 레이어들
        shared_modules = []
        current_dim = input_dim
        
        for i in range(shared_layers):
            shared_modules.append(nn.Linear(current_dim, hidden_dim))
            shared_modules.append(nn.ReLU())
            shared_modules.append(nn.Dropout(0.2))
            current_dim = hidden_dim
        
        self.shared_layers = nn.Sequential(*shared_modules)
        
        # 태스크별 전용 레이어들
        self.task_specific_layers = nn.ModuleList()
        for _ in range(num_tasks):
            task_layers = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim // 2, 1)  # 회귀 태스크 가정
            )
            self.task_specific_layers.append(task_layers)
    
    def forward(self, x):
        # 공유 특성 추출
        shared_features = self.shared_layers(x)
        
        # 각 태스크별 예측
        outputs = []
        for i in range(self.num_tasks):
            task_output = self.task_specific_layers[i](shared_features)
            outputs.append(task_output)
        
        return outputs


def evaluate_architecture(architecture: Dict, train_loader: DataLoader, 
                         val_loader: DataLoader, device: str = 'cpu',
                         epochs: int = 5) -> float:
    """아키텍처 성능 평가"""
    try:
        # 모델 생성
        model = DynamicConvNet(architecture, input_channels=1, num_classes=10)
        model.to(device)
        
        # 간단한 학습
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()
        
        model.train()
        for epoch in range(epochs):
            for batch_idx, (data, target) in enumerate(train_loader):
                if batch_idx >= 10:  # 빠른 평가를 위해 제한
                    break
                
                data, target = data.to(device), target.to(device)
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
        
        # 검증 성능
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(val_loader):
                if batch_idx >= 5:  # 빠른 평가
                    break
                
                data, target = data.to(device), target.to(device)
                output = model(data)
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)
        
        accuracy = correct / total if total > 0 else 0.0
        return accuracy
        
    except Exception as e:
        print(f"Architecture evaluation failed: {e}")
        return 0.0


def run_automl_experiments():
    """AutoML 실험 실행"""
    print("=== Neural Architecture Search & AutoML 실험 ===\n")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"사용 장치: {device}")
    
    # 데이터 생성 (MNIST 스타일)
    train_X = torch.randn(1000, 1, 28, 28)
    train_y = torch.randint(0, 10, (1000,))
    val_X = torch.randn(200, 1, 28, 28)
    val_y = torch.randint(0, 10, (200,))
    
    train_dataset = TensorDataset(train_X, train_y)
    val_dataset = TensorDataset(val_X, val_y)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # 1. 진화적 NAS 실험
    print("=== 1. 진화적 NAS 실험 ===")
    
    search_space = SearchSpace(num_layers=4, num_channels=[32, 64])
    enas = EvolutionaryNAS(search_space, population_size=10)
    population = enas.initialize_population()
    
    best_architectures = []
    generation_best_scores = []
    
    for generation in range(5):
        print(f"세대 {generation + 1} 평가 중...")
        
        # 각 개체 평가
        fitness_scores = []
        for i, individual in enumerate(population):
            score = evaluate_architecture(individual, train_loader, val_loader, device, epochs=3)
            fitness_scores.append(score)
            
            if i == 0 or score > max(fitness_scores[:-1]):
                print(f"  개체 {i}: 정확도 = {score:.3f}")
        
        generation_best = max(fitness_scores)
        generation_best_scores.append(generation_best)
        best_idx = fitness_scores.index(generation_best)
        best_architectures.append(copy.deepcopy(population[best_idx]))
        
        print(f"세대 {generation + 1} 최고 성능: {generation_best:.3f}")
        
        # 다음 세대 진화
        if generation < 4:
            population = enas.evolve_generation(fitness_scores)
    
    # 2. 베이지안 최적화 실험
    print(f"\n=== 2. 베이지안 최적화 하이퍼파라미터 튜닝 ===")
    
    param_space = {
        'learning_rate': {'type': 'continuous', 'range': [0.0001, 0.01]},
        'batch_size': {'type': 'discrete', 'range': [16, 32, 64, 128]},
        'optimizer': {'type': 'discrete', 'range': ['adam', 'sgd', 'rmsprop']},
        'hidden_dim': {'type': 'integer', 'range': [64, 256]}
    }
    
    bayesian_opt = BayesianOptimization(param_space)
    bo_results = []
    
    for iteration in range(8):
        # 하이퍼파라미터 제안
        suggested_params = bayesian_opt.suggest_parameters()
        
        # 간단한 모델로 성능 테스트
        test_model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28*28, suggested_params['hidden_dim']),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(suggested_params['hidden_dim'], 10)
        ).to(device)
        
        # 옵티마이저 설정
        if suggested_params['optimizer'] == 'adam':
            optimizer = optim.Adam(test_model.parameters(), lr=suggested_params['learning_rate'])
        elif suggested_params['optimizer'] == 'sgd':
            optimizer = optim.SGD(test_model.parameters(), lr=suggested_params['learning_rate'])
        else:
            optimizer = optim.RMSprop(test_model.parameters(), lr=suggested_params['learning_rate'])
        
        criterion = nn.CrossEntropyLoss()
        
        # 빠른 학습
        test_model.train()
        for epoch in range(3):
            for batch_idx, (data, target) in enumerate(train_loader):
                if batch_idx >= 8:
                    break
                data, target = data.to(device), target.to(device)
                optimizer.zero_grad()
                output = test_model(data.view(data.size(0), -1))
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
        
        # 성능 평가
        test_model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(val_loader):
                if batch_idx >= 3:
                    break
                data, target = data.to(device), target.to(device)
                output = test_model(data.view(data.size(0), -1))
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)
        
        accuracy = correct / total if total > 0 else 0.0
        
        # 베이지안 옵티마이저에 결과 기록
        bayesian_opt.observe(suggested_params, accuracy)
        bo_results.append({'params': suggested_params, 'score': accuracy})
        
        print(f"반복 {iteration + 1}: {suggested_params}, 정확도 = {accuracy:.3f}")
    
    # 3. 자동 특성 엔지니어링 실험
    print(f"\n=== 3. 자동 특성 엔지니어링 실험 ===")
    
    # 간단한 표형 데이터 생성
    tabular_X = torch.randn(500, 10)
    tabular_y = torch.randint(0, 2, (500,))
    
    auto_fe = AutoFeatureEngineering(max_features=30)
    enhanced_X = auto_fe.generate_features(tabular_X)
    
    print(f"원본 특성 수: {tabular_X.shape[1]}")
    print(f"생성된 특성 수: {enhanced_X.shape[1]}")
    
    # 원본 vs 생성 특성 성능 비교
    def test_features(X, y):
        """특성 성능 테스트"""
        dataset = TensorDataset(X, y)
        loader = DataLoader(dataset, batch_size=32, shuffle=True)
        
        model = nn.Sequential(
            nn.Linear(X.shape[1], 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2)
        )
        
        optimizer = optim.Adam(model.parameters(), lr=0.001)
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
    
    original_acc = test_features(tabular_X, tabular_y)
    enhanced_acc = test_features(enhanced_X, tabular_y)
    
    print(f"원본 특성 정확도: {original_acc:.3f}")
    print(f"생성 특성 정확도: {enhanced_acc:.3f}")
    print(f"개선: {enhanced_acc - original_acc:+.3f}")
    
    # 4. 멀티태스크 학습 실험
    print(f"\n=== 4. 멀티태스크 학습 실험 ===")
    
    # 멀티태스크 데이터 생성
    mt_X = torch.randn(400, 20)
    mt_y1 = torch.randn(400, 1)  # 회귀 태스크 1
    mt_y2 = torch.randn(400, 1)  # 회귀 태스크 2
    mt_y3 = torch.randn(400, 1)  # 회귀 태스크 3
    
    mt_learning = MultiTaskLearning(num_tasks=3, shared_layers=2)
    mt_model = mt_learning.create_multitask_model(input_dim=20, hidden_dim=64)
    
    # 멀티태스크 학습
    optimizer = optim.Adam(mt_model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    mt_model.train()
    task_losses = []
    
    for epoch in range(20):
        optimizer.zero_grad()
        outputs = mt_model(mt_X)
        
        # 각 태스크 손실 계산
        loss1 = criterion(outputs[0], mt_y1)
        loss2 = criterion(outputs[1], mt_y2)
        loss3 = criterion(outputs[2], mt_y3)
        
        # 총 손실
        total_loss = loss1 + loss2 + loss3
        total_loss.backward()
        optimizer.step()
        
        if epoch % 5 == 0:
            print(f"  에포크 {epoch}: 태스크1={loss1.item():.3f}, "
                  f"태스크2={loss2.item():.3f}, 태스크3={loss3.item():.3f}")
    
    # 결과 시각화
    plt.figure(figsize=(15, 10))
    
    # 1. 진화적 NAS 성능
    plt.subplot(2, 2, 1)
    plt.plot(range(1, len(generation_best_scores) + 1), generation_best_scores, 
             'b-o', linewidth=2, markersize=6)
    plt.title('진화적 NAS 성능 진화')
    plt.xlabel('세대')
    plt.ylabel('최고 정확도')
    plt.grid(True, alpha=0.3)
    
    # 2. 베이지안 최적화 성능
    plt.subplot(2, 2, 2)
    bo_scores = [result['score'] for result in bo_results]
    plt.plot(range(1, len(bo_scores) + 1), bo_scores, 'r-s', linewidth=2, markersize=6)
    plt.title('베이지안 최적화 하이퍼파라미터 튜닝')
    plt.xlabel('반복')
    plt.ylabel('정확도')
    plt.grid(True, alpha=0.3)
    
    # 3. 특성 엔지니어링 효과
    plt.subplot(2, 2, 3)
    categories = ['원본 특성', '생성 특성']
    accuracies = [original_acc, enhanced_acc]
    colors = ['lightblue', 'lightcoral']
    bars = plt.bar(categories, accuracies, color=colors, alpha=0.7)
    plt.title('자동 특성 엔지니어링 효과')
    plt.ylabel('정확도')
    plt.ylim(0, max(accuracies) * 1.2)
    
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{acc:.3f}', ha='center', va='bottom')
    
    # 4. 최고 아키텍처 복잡도
    plt.subplot(2, 2, 4)
    complexity_scores = []
    for arch in best_architectures:
        # 아키텍처 복잡도 계산 (레이어 수 + 파라미터 추정)
        complexity = len(arch['layers'])
        for layer in arch['layers']:
            complexity += layer['channels'] / 32  # 정규화
        complexity_scores.append(complexity)
    
    plt.plot(range(1, len(complexity_scores) + 1), complexity_scores, 
             'g-^', linewidth=2, markersize=6)
    plt.title('진화된 아키텍처 복잡도')
    plt.xlabel('세대')
    plt.ylabel('복잡도 점수')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('automl_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 최종 결과 요약
    print("\n=== 최종 결과 요약 ===")
    print(f"진화적 NAS 최고 성능: {max(generation_best_scores):.4f}")
    print(f"베이지안 최적화 최고 성능: {max(bo_scores):.4f}")
    print(f"특성 엔지니어링 개선: {enhanced_acc - original_acc:+.4f}")
    print(f"최고 성능 아키텍처 복잡도: {complexity_scores[-1]:.2f}")
    
    # 최고 하이퍼파라미터
    best_bo_result = max(bo_results, key=lambda x: x['score'])
    print(f"최적 하이퍼파라미터: {best_bo_result['params']}")
    
    return {
        'enas_scores': generation_best_scores,
        'bo_scores': bo_scores,
        'feature_improvement': enhanced_acc - original_acc,
        'best_architecture': best_architectures[-1],
        'best_hyperparams': best_bo_result['params']
    }


if __name__ == "__main__":
    # 시드 설정
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
    # 메인 실험 실행
    results = run_automl_experiments()
    
    print("\n=== Week 8 완료: Neural Architecture Search & AutoML ===")
    print("구현 완료:")
    print("✓ 진화적 신경망 아키텍처 탐색 (ENAS)")
    print("✓ 차별화 가능한 아키텍처 탐색 (DARTS 스타일)")
    print("✓ 베이지안 최적화 하이퍼파라미터 튜닝")
    print("✓ 자동 특성 엔지니어링")
    print("✓ 멀티태스크 학습 자동화")
    print("\n핵심: 자동화 + 최적화 + 아키텍처 탐색")