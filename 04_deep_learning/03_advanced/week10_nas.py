"""
10주차: 신경망 아키텍처 탐색 (NAS)
- AutoML과 NAS
- 미분 가능한 NAS
- 효율적인 탐색 전략
- 하드웨어 인식 NAS
"""

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
import random
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("10주차: 신경망 아키텍처 탐색 (NAS)")
print("=" * 60)

class NASTheory:
    """NAS 이론 설명"""
    
    def explain_nas_concept(self):
        """NAS 기본 개념"""
        print("\n[Neural Architecture Search (NAS)]")
        print("1. 자동으로 최적의 신경망 구조 탐색")
        print("2. 사람이 설계하는 대신 알고리즘이 설계")
        print("3. 탐색 공간 + 탐색 전략 + 성능 평가")
        print("4. AutoML의 핵심 구성 요소")
        
        print("\n[NAS 구성 요소]")
        print("- Search Space: 가능한 아키텍처 공간")
        print("- Search Strategy: 탐색 방법 (강화학습, 진화, 미분)")  
        print("- Performance Estimation: 성능 평가 방법")
        print("- Constraints: 계산량, 메모리, 지연시간 등")
        
    def explain_search_methods(self):
        """탐색 방법들"""
        print("\n[주요 탐색 방법]")
        print("1. 강화학습 기반 (NASNet, ENAS)")
        print("   - 컨트롤러가 아키텍처 생성")
        print("   - 성능을 보상으로 학습")
        
        print("\n2. 진화 알고리즘 (AmoebaNet)")
        print("   - 돌연변이와 선택을 통한 진화")
        print("   - 병렬화 용이")
        
        print("\n3. 미분 가능한 NAS (DARTS)")
        print("   - 연속 완화를 통한 그래디언트 기반 최적화")
        print("   - 효율적이고 빠른 탐색")
        
        print("\n4. 예측자 기반 (PNAS)")
        print("   - 성능 예측 모델 활용")
        print("   - 실제 훈련 없이 성능 추정")

class SearchSpace:
    """NAS 탐색 공간 정의"""
    
    def __init__(self):
        # 가능한 연산들
        self.operations = [
            'conv3x3',
            'conv5x5', 
            'depthwise_conv3x3',
            'depthwise_conv5x5',
            'maxpool3x3',
            'avgpool3x3',
            'skip_connect',
            'none'
        ]
        
        # 가능한 채널 수
        self.channels = [16, 32, 64, 128]
        
        # 가능한 레이어 수
        self.num_layers_range = (2, 6)
    
    def get_operation(self, op_name, input_shape, filters):
        """연산을 TensorFlow 레이어로 변환"""
        if op_name == 'conv3x3':
            return layers.Conv2D(filters, 3, padding='same', activation='relu')
        elif op_name == 'conv5x5':
            return layers.Conv2D(filters, 5, padding='same', activation='relu')
        elif op_name == 'depthwise_conv3x3':
            return layers.DepthwiseConv2D(3, padding='same', activation='relu')
        elif op_name == 'depthwise_conv5x5':
            return layers.DepthwiseConv2D(5, padding='same', activation='relu')
        elif op_name == 'maxpool3x3':
            return layers.MaxPooling2D(3, strides=1, padding='same')
        elif op_name == 'avgpool3x3':
            return layers.AveragePooling2D(3, strides=1, padding='same')
        elif op_name == 'skip_connect':
            return layers.Lambda(lambda x: x)  # Identity
        elif op_name == 'none':
            return layers.Lambda(lambda x: tf.zeros_like(x))
        else:
            raise ValueError(f"Unknown operation: {op_name}")
    
    def sample_architecture(self):
        """랜덤 아키텍처 샘플링"""
        num_layers = random.randint(*self.num_layers_range)
        architecture = []
        
        for i in range(num_layers):
            layer_config = {
                'operation': random.choice(self.operations),
                'filters': random.choice(self.channels),
                'layer_id': i
            }
            architecture.append(layer_config)
        
        return architecture

class ArchitectureGenerator:
    """아키텍처 생성기"""
    
    def __init__(self, search_space):
        self.search_space = search_space
    
    def build_model(self, architecture, input_shape=(32, 32, 3), num_classes=10):
        """아키텍처로부터 모델 구축"""
        inputs = layers.Input(shape=input_shape)
        x = inputs
        
        # 초기 컨볼루션
        x = layers.Conv2D(32, 3, padding='same', activation='relu')(x)
        
        current_filters = 32
        
        # 아키텍처에 따른 레이어 구성
        for i, layer_config in enumerate(architecture):
            op_name = layer_config['operation']
            filters = layer_config.get('filters', current_filters)
            
            # Skip connection을 위한 처리
            if op_name == 'skip_connect':
                # 채널 수가 다르면 1x1 conv로 맞춤
                if x.shape[-1] != current_filters:
                    skip = layers.Conv2D(current_filters, 1)(x)
                else:
                    skip = x
                x = skip
            elif op_name == 'none':
                # 아무것도 하지 않음 (Zero operation)
                continue
            else:
                # 다른 연산들 적용
                op_layer = self.search_space.get_operation(op_name, x.shape, filters)
                x = op_layer(x)
                
                # 채널 수 조정
                if op_name.startswith('conv') and not op_name.startswith('depthwise'):
                    current_filters = filters
            
            # 주기적으로 다운샘플링
            if i > 0 and i % 2 == 0:
                x = layers.MaxPooling2D(2)(x)
        
        # 분류 헤드
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        outputs = layers.Dense(num_classes, activation='softmax')(x)
        
        model = models.Model(inputs, outputs)
        return model

class SimpleNASController:
    """간단한 NAS 컨트롤러 (강화학습 기반)"""
    
    def __init__(self, search_space):
        self.search_space = search_space
        self.architecture_history = []
        self.performance_history = []
        
        # 각 선택지에 대한 확률 (초기에는 균등)
        self.op_probabilities = defaultdict(lambda: 1.0)
        self.channel_probabilities = defaultdict(lambda: 1.0)
        
    def sample_architecture_rl(self):
        """강화학습 기반 아키텍처 샘플링"""
        # 확률에 기반한 샘플링
        num_layers = random.randint(*self.search_space.num_layers_range)
        architecture = []
        
        for i in range(num_layers):
            # 연산 선택 (확률 기반)
            ops = self.search_space.operations
            op_probs = [self.op_probabilities[op] for op in ops]
            op_probs = np.array(op_probs) / np.sum(op_probs)
            operation = np.random.choice(ops, p=op_probs)
            
            # 채널 수 선택
            channels = self.search_space.channels
            ch_probs = [self.channel_probabilities[ch] for ch in channels]
            ch_probs = np.array(ch_probs) / np.sum(ch_probs)
            filters = np.random.choice(channels, p=ch_probs)
            
            layer_config = {
                'operation': operation,
                'filters': filters,
                'layer_id': i
            }
            architecture.append(layer_config)
        
        return architecture
    
    def update_probabilities(self, architecture, performance):
        """성능에 기반한 확률 업데이트"""
        # 간단한 정책: 좋은 성능의 아키텍처에서 사용된 연산의 확률 증가
        reward = performance - 0.3  # 베이스라인
        learning_rate = 0.1
        
        for layer in architecture:
            operation = layer['operation']
            filters = layer['filters']
            
            # 확률 업데이트 (강화학습의 REINFORCE와 유사)
            self.op_probabilities[operation] *= (1 + learning_rate * reward)
            self.channel_probabilities[filters] *= (1 + learning_rate * reward)
        
        # 확률이 너무 작아지지 않도록 제한
        for key in self.op_probabilities:
            self.op_probabilities[key] = max(0.1, self.op_probabilities[key])
        for key in self.channel_probabilities:
            self.channel_probabilities[key] = max(0.1, self.channel_probabilities[key])

class PerformanceEstimator:
    """성능 평가기"""
    
    def __init__(self, dataset):
        self.X_train, self.y_train = dataset
        self.X_val, self.y_val = dataset  # 간단히 같은 데이터 사용
        
    def evaluate_architecture(self, model, quick=True):
        """아키텍처 성능 평가"""
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        if quick:
            # 빠른 평가 (적은 에포크)
            history = model.fit(
                self.X_train, self.y_train,
                epochs=3,
                batch_size=64,
                validation_data=(self.X_val, self.y_val),
                verbose=0
            )
            performance = max(history.history['val_accuracy'])
        else:
            # 완전한 평가 (많은 에포크)
            history = model.fit(
                self.X_train, self.y_train,
                epochs=10,
                batch_size=32,
                validation_data=(self.X_val, self.y_val),
                verbose=0
            )
            performance = max(history.history['val_accuracy'])
        
        return performance
    
    def estimate_performance(self, architecture):
        """아키텍처만으로 성능 추정 (간단한 휴리스틱)"""
        # 실제로는 예측 모델을 사용하지만, 여기서는 간단한 규칙 사용
        score = 0.5  # 베이스 점수
        
        conv_count = sum(1 for layer in architecture if 'conv' in layer['operation'])
        skip_count = sum(1 for layer in architecture if layer['operation'] == 'skip_connect')
        none_count = sum(1 for layer in architecture if layer['operation'] == 'none')
        
        # 간단한 휴리스틱
        score += conv_count * 0.05  # 컨볼루션이 많으면 좋음
        score += skip_count * 0.03  # Skip connection이 적당히 있으면 좋음
        score -= none_count * 0.1   # None 연산은 안 좋음
        
        # 채널 수 고려
        avg_channels = np.mean([layer['filters'] for layer in architecture])
        score += (avg_channels - 32) / 1000  # 적당한 채널 수
        
        return min(1.0, max(0.0, score))

def demonstrate_nas():
    """NAS 데모"""
    print("\n" + "=" * 50)
    print("신경망 아키텍처 탐색 (NAS) 실습 데모")
    print("=" * 50)
    
    try:
        # 이론 설명
        theory = NASTheory()
        theory.explain_nas_concept()
        theory.explain_search_methods()
        
        # 1. 간단한 데이터셋 준비
        print("\n[1] 데이터 준비...")
        
        # CIFAR-10 일부 사용
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
        
        # 작은 서브셋 사용 (빠른 실험을 위해)
        x_train = x_train[:1000].astype('float32') / 255.0
        y_train = y_train[:1000].flatten()
        x_test = x_test[:200].astype('float32') / 255.0
        y_test = y_test[:200].flatten()
        
        print(f"   훈련 데이터: {x_train.shape}")
        print(f"   테스트 데이터: {x_test.shape}")
        
        # 2. 탐색 공간 정의
        print("\n[2] NAS 구성 요소 초기화...")
        
        search_space = SearchSpace()
        arch_generator = ArchitectureGenerator(search_space)
        nas_controller = SimpleNASController(search_space)
        evaluator = PerformanceEstimator((x_train, y_train))
        
        print(f"   가능한 연산: {search_space.operations}")
        print(f"   가능한 채널 수: {search_space.channels}")
        print(f"   레이어 수 범위: {search_space.num_layers_range}")
        
        # 3. 랜덤 탐색
        print("\n[3] 랜덤 아키텍처 탐색...")
        
        random_results = []
        
        for i in range(5):  # 5개 아키텍처 테스트
            # 랜덤 아키텍처 생성
            architecture = search_space.sample_architecture()
            
            try:
                # 모델 구축 및 평가
                model = arch_generator.build_model(architecture)
                performance = evaluator.evaluate_architecture(model, quick=True)
                
                random_results.append((architecture, performance, model.count_params()))
                print(f"   아키텍처 {i+1}: 성능 {performance:.3f}, 파라미터 {model.count_params():,}")
                
                # 아키텍처 요약
                ops = [layer['operation'] for layer in architecture]
                print(f"     연산: {ops}")
                
            except Exception as e:
                print(f"   아키텍처 {i+1}: 구축 실패 ({e})")
                continue
        
        # 4. 강화학습 기반 탐색 (간단한 버전)
        print("\n[4] 강화학습 기반 NAS...")
        
        rl_results = []
        
        for iteration in range(8):  # 8번 반복
            # 컨트롤러로 아키텍처 샘플링
            architecture = nas_controller.sample_architecture_rl()
            
            try:
                # 모델 구축
                model = arch_generator.build_model(architecture)
                
                # 성능 평가 (빠른 추정 사용)
                if iteration < 5:  # 처음 5개는 실제 훈련
                    performance = evaluator.evaluate_architecture(model, quick=True)
                else:  # 나머지는 추정
                    performance = evaluator.estimate_performance(architecture)
                
                # 컨트롤러 업데이트
                nas_controller.update_probabilities(architecture, performance)
                nas_controller.architecture_history.append(architecture)
                nas_controller.performance_history.append(performance)
                
                rl_results.append((architecture, performance, model.count_params()))
                print(f"   반복 {iteration+1}: 성능 {performance:.3f}, 파라미터 {model.count_params():,}")
                
            except Exception as e:
                print(f"   반복 {iteration+1}: 실패 ({e})")
                continue
        
        # 5. 결과 분석
        print("\n[5] 탐색 결과 분석...")
        
        if random_results and rl_results:
            # 최고 성능 아키텍처
            best_random = max(random_results, key=lambda x: x[1])
            best_rl = max(rl_results, key=lambda x: x[1])
            
            print("   [랜덤 탐색 최고]")
            print(f"   - 성능: {best_random[1]:.3f}")
            print(f"   - 파라미터: {best_random[2]:,}")
            
            print("   [강화학습 탐색 최고]") 
            print(f"   - 성능: {best_rl[1]:.3f}")
            print(f"   - 파라미터: {best_rl[2]:,}")
            
            # 개선 정도
            if best_rl[1] > best_random[1]:
                improvement = (best_rl[1] - best_random[1]) / best_random[1] * 100
                print(f"   - RL이 랜덤보다 {improvement:.1f}% 개선")
        
        # 6. 아키텍처 다양성 분석
        print("\n[6] 탐색된 아키텍처 다양성...")
        
        if rl_results:
            # 연산 사용 빈도 분석
            op_counts = defaultdict(int)
            for arch, _, _ in rl_results:
                for layer in arch:
                    op_counts[layer['operation']] += 1
            
            print("   연산 사용 빈도:")
            for op, count in sorted(op_counts.items(), key=lambda x: x[1], reverse=True):
                print(f"     {op}: {count}회")
            
            # 채널 수 분석
            channel_usage = defaultdict(int)
            for arch, _, _ in rl_results:
                for layer in arch:
                    channel_usage[layer['filters']] += 1
            
            print("   채널 수 사용 빈도:")
            for ch, count in sorted(channel_usage.items(), key=lambda x: x[1], reverse=True):
                print(f"     {ch}: {count}회")
        
        # 7. 효율성 분석
        print("\n[7] 효율성 vs 성능 분석...")
        
        all_results = random_results + rl_results
        if all_results:
            # 파레토 프론트 분석 (성능 vs 파라미터 수)
            performances = [r[1] for r in all_results]
            param_counts = [r[2] for r in all_results]
            
            # 효율성 점수 (성능/파라미터 비율)
            efficiency_scores = [p / (params / 1000) for p, params in zip(performances, param_counts)]
            best_efficiency_idx = np.argmax(efficiency_scores)
            
            print(f"   가장 효율적인 아키텍처:")
            best_arch = all_results[best_efficiency_idx]
            print(f"   - 성능: {best_arch[1]:.3f}")
            print(f"   - 파라미터: {best_arch[2]:,}")
            print(f"   - 효율성 점수: {efficiency_scores[best_efficiency_idx]:.3f}")
        
        # 8. 결과 시각화
        print("\n[8] 결과 시각화...")
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        if all_results:
            # 성능 분포
            random_perf = [r[1] for r in random_results] if random_results else []
            rl_perf = [r[1] for r in rl_results] if rl_results else []
            
            if random_perf and rl_perf:
                axes[0, 0].hist(random_perf, alpha=0.7, label='Random', bins=5)
                axes[0, 0].hist(rl_perf, alpha=0.7, label='RL-based', bins=5)
                axes[0, 0].set_title('Performance Distribution')
                axes[0, 0].set_xlabel('Validation Accuracy')
                axes[0, 0].set_ylabel('Frequency')
                axes[0, 0].legend()
                axes[0, 0].grid(True, alpha=0.3)
            
            # 성능 vs 파라미터 수
            performances = [r[1] for r in all_results]
            param_counts = [r[2] / 1000 for r in all_results]  # K 단위
            
            axes[0, 1].scatter(param_counts, performances, alpha=0.7)
            axes[0, 1].set_title('Performance vs Parameters')
            axes[0, 1].set_xlabel('Parameters (K)')
            axes[0, 1].set_ylabel('Validation Accuracy')
            axes[0, 1].grid(True, alpha=0.3)
            
            # 연산 사용 빈도 (RL 결과만)
            if rl_results:
                op_names = list(op_counts.keys())[:5]  # 상위 5개만
                op_freqs = [op_counts[op] for op in op_names]
                
                axes[1, 0].bar(range(len(op_names)), op_freqs)
                axes[1, 0].set_title('Operation Frequency (RL)')
                axes[1, 0].set_xlabel('Operations')
                axes[1, 0].set_ylabel('Usage Count')
                axes[1, 0].set_xticks(range(len(op_names)))
                axes[1, 0].set_xticklabels(op_names, rotation=45, ha='right')
            
            # 학습 곡선 (RL 기반)
            if nas_controller.performance_history:
                axes[1, 1].plot(nas_controller.performance_history, 'o-')
                axes[1, 1].set_title('NAS Learning Curve')
                axes[1, 1].set_xlabel('Iteration')
                axes[1, 1].set_ylabel('Performance')
                axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('nas_results.png')
        print("   nas_results.png 저장 완료")
        
        # 9. NAS의 장점과 한계
        print("\n[9] NAS의 장점과 한계...")
        
        print("   [장점]")
        print("   - 인간 전문가 없이 최적 아키텍처 발견")
        print("   - 특정 작업/하드웨어에 맞춤화 가능")
        print("   - 예상치 못한 혁신적 구조 발견")
        
        print("   [한계]")
        print("   - 계산 비용 매우 높음")
        print("   - 탐색 공간 설계가 중요")
        print("   - 성능 평가의 정확성 필요")
        
        print("   [실용화 방향]")
        print("   - Once-for-all Networks: 한 번 훈련으로 여러 아키텍처")
        print("   - Progressive Search: 점진적 복잡도 증가")
        print("   - Hardware-aware NAS: 실제 배포 환경 고려")
        
        # 성과 요약
        if all_results:
            avg_performance = np.mean(performances)
            max_performance = np.max(performances)
            min_params = np.min(param_counts) * 1000
            max_params = np.max(param_counts) * 1000
            
            print("\n" + "=" * 50)
            print("[완료] NAS 실습 성공!")
            print("=" * 50)
            print("탐색 결과:")
            print(f"- 탐색한 아키텍처 수: {len(all_results)}")
            print(f"- 평균 성능: {avg_performance:.3f}")
            print(f"- 최고 성능: {max_performance:.3f}")
            print(f"- 파라미터 범위: {min_params:,.0f} ~ {max_params:,.0f}")
            print("생성된 파일:")
            print("- nas_results.png")
        
    except Exception as e:
        print(f"오류 발생: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    demonstrate_nas()