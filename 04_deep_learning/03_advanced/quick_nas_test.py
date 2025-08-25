"""
NAS 빠른 테스트: 간단한 아키텍처 탐색
"""

import numpy as np
import matplotlib.pyplot as plt
import random
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

print("=" * 50)
print("NAS 기초 - 간단한 아키텍처 탐색 빠른 테스트")
print("=" * 50)

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    
    print(f"TensorFlow {tf.__version__} 사용")
    
    # 1. 간단한 탐색 공간 정의
    print("\n[1] 탐색 공간 정의...")
    
    class SimpleSearchSpace:
        def __init__(self):
            # 가능한 연산들 (단순화)
            self.operations = [
                'conv3x3',
                'conv5x5',
                'maxpool',
                'avgpool',
                'skip'
            ]
            
            # 가능한 필터 수
            self.filters = [16, 32, 64]
            
            # 레이어 수 범위
            self.max_layers = 4
        
        def sample_architecture(self):
            """랜덤 아키텍처 생성"""
            num_layers = random.randint(2, self.max_layers)
            architecture = []
            
            for i in range(num_layers):
                layer = {
                    'operation': random.choice(self.operations),
                    'filters': random.choice(self.filters),
                    'index': i
                }
                architecture.append(layer)
            
            return architecture
    
    search_space = SimpleSearchSpace()
    print(f"   가능한 연산: {search_space.operations}")
    print(f"   가능한 필터 수: {search_space.filters}")
    print(f"   최대 레이어 수: {search_space.max_layers}")
    
    # 2. 아키텍처 빌더
    print("\n[2] 아키텍처 빌더...")
    
    class ArchitectureBuilder:
        def build_model(self, architecture, input_shape=(32, 32, 3), num_classes=10):
            """아키텍처를 실제 모델로 변환"""
            inputs = layers.Input(shape=input_shape)
            x = inputs
            
            # 첫 번째 레이어 (기본)
            x = layers.Conv2D(16, 3, padding='same', activation='relu')(x)
            
            # 아키텍처에 따른 레이어들
            for i, layer_config in enumerate(architecture):
                op = layer_config['operation']
                filters = layer_config['filters']
                
                if op == 'conv3x3':
                    x = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
                elif op == 'conv5x5':
                    x = layers.Conv2D(filters, 5, padding='same', activation='relu')(x)
                elif op == 'maxpool':
                    x = layers.MaxPooling2D(2)(x)
                    # 풀링 후 채널 수 조정
                    if x.shape[-1] != filters:
                        x = layers.Conv2D(filters, 1, activation='relu')(x)
                elif op == 'avgpool':
                    x = layers.AveragePooling2D(2)(x)
                    if x.shape[-1] != filters:
                        x = layers.Conv2D(filters, 1, activation='relu')(x)
                elif op == 'skip':
                    # Skip connection (identity)
                    if x.shape[-1] != filters:
                        skip = layers.Conv2D(filters, 1)(x)
                    else:
                        skip = x
                    x = layers.Add()([x, skip])
            
            # 분류 헤드
            x = layers.GlobalAveragePooling2D()(x)
            x = layers.Dense(64, activation='relu')(x)
            outputs = layers.Dense(num_classes, activation='softmax')(x)
            
            model = models.Model(inputs, outputs)
            return model
    
    builder = ArchitectureBuilder()
    
    # 3. 성능 평가기 (간단한 버전)
    print("\n[3] 성능 평가기...")
    
    class QuickEvaluator:
        def __init__(self, data):
            self.x_train, self.y_train, self.x_test, self.y_test = data
        
        def evaluate(self, model, epochs=3):
            """빠른 성능 평가"""
            model.compile(
                optimizer='adam',
                loss='sparse_categorical_crossentropy', 
                metrics=['accuracy']
            )
            
            # 짧은 훈련
            history = model.fit(
                self.x_train, self.y_train,
                epochs=epochs,
                batch_size=64,
                validation_data=(self.x_test, self.y_test),
                verbose=0
            )
            
            # 최고 검증 정확도 반환
            return max(history.history['val_accuracy'])
        
        def quick_estimate(self, architecture):
            """아키텍처만으로 성능 추정 (휴리스틱)"""
            score = 0.5  # 기본 점수
            
            # 간단한 규칙들
            conv_count = sum(1 for layer in architecture if 'conv' in layer['operation'])
            pool_count = sum(1 for layer in architecture if 'pool' in layer['operation'])
            skip_count = sum(1 for layer in architecture if layer['operation'] == 'skip')
            
            # 점수 계산
            score += conv_count * 0.08  # 컨볼루션 많으면 좋음
            score += skip_count * 0.05  # Skip connection 적당히
            score -= pool_count * 0.02  # 풀링 너무 많으면 안 좋음
            
            # 필터 수 고려
            avg_filters = np.mean([layer['filters'] for layer in architecture])
            score += (avg_filters - 32) / 1000  # 적당한 필터 수
            
            # 노이즈 추가 (현실적인 추정 오차)
            score += np.random.normal(0, 0.05)
            
            return max(0.1, min(0.9, score))
    
    # 4. 데이터 준비
    print("\n[4] 데이터 준비...")
    
    # CIFAR-10 작은 서브셋
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    
    # 매우 작은 서브셋 사용 (빠른 실험)
    x_train = x_train[:300].astype('float32') / 255.0
    y_train = y_train[:300].flatten()
    x_test = x_test[:100].astype('float32') / 255.0
    y_test = y_test[:100].flatten()
    
    print(f"   훈련 데이터: {x_train.shape}")
    print(f"   테스트 데이터: {x_test.shape}")
    
    evaluator = QuickEvaluator((x_train, y_train, x_test, y_test))
    
    # 5. 랜덤 탐색
    print("\n[5] 랜덤 탐색...")
    
    random_results = []
    
    for i in range(6):  # 6개 아키텍처 시도
        # 아키텍처 생성
        architecture = search_space.sample_architecture()
        
        try:
            # 모델 구축
            model = builder.build_model(architecture)
            
            # 성능 평가 (처음 3개는 실제 훈련, 나머지는 추정)
            if i < 3:
                performance = evaluator.evaluate(model, epochs=2)
                eval_type = "실제"
            else:
                performance = evaluator.quick_estimate(architecture)
                eval_type = "추정"
            
            param_count = model.count_params()
            random_results.append((architecture, performance, param_count))
            
            print(f"   아키텍처 {i+1}: {eval_type} 성능 {performance:.3f}, 파라미터 {param_count:,}")
            
            # 아키텍처 요약
            ops = [layer['operation'] for layer in architecture]
            filters = [layer['filters'] for layer in architecture]
            print(f"     구조: {list(zip(ops, filters))}")
            
        except Exception as e:
            print(f"   아키텍처 {i+1}: 구축 실패 - {str(e)[:50]}")
            continue
    
    # 6. 진화 알고리즘 기반 탐색
    print("\n[6] 간단한 진화 알고리즘...")
    
    class SimpleEvolution:
        def __init__(self, search_space, population_size=4):
            self.search_space = search_space
            self.population_size = population_size
            self.population = []
            self.fitness_history = []
        
        def initialize_population(self):
            """초기 개체군 생성"""
            for _ in range(self.population_size):
                individual = self.search_space.sample_architecture()
                self.population.append(individual)
        
        def mutate(self, architecture):
            """돌연변이"""
            mutated = [layer.copy() for layer in architecture]
            
            # 랜덤하게 하나의 레이어 변경
            if mutated:
                idx = random.randint(0, len(mutated) - 1)
                
                # 50% 확률로 연산 변경, 50% 확률로 필터 수 변경
                if random.random() < 0.5:
                    mutated[idx]['operation'] = random.choice(self.search_space.operations)
                else:
                    mutated[idx]['filters'] = random.choice(self.search_space.filters)
            
            return mutated
        
        def crossover(self, parent1, parent2):
            """교차"""
            # 두 부모의 레이어를 랜덤하게 선택
            min_len = min(len(parent1), len(parent2))
            child = []
            
            for i in range(min_len):
                if random.random() < 0.5:
                    child.append(parent1[i].copy())
                else:
                    child.append(parent2[i].copy())
            
            return child
        
        def evolve_generation(self, fitness_scores):
            """한 세대 진화"""
            # 상위 50% 선택
            sorted_population = sorted(
                zip(self.population, fitness_scores),
                key=lambda x: x[1],
                reverse=True
            )
            
            # 엘리트 보존
            new_population = [ind for ind, _ in sorted_population[:self.population_size//2]]
            
            # 나머지는 교차와 돌연변이로 생성
            while len(new_population) < self.population_size:
                # 부모 선택 (상위 개체들 중에서)
                parent1 = random.choice(new_population)
                parent2 = random.choice(new_population)
                
                # 교차
                child = self.crossover(parent1, parent2)
                
                # 돌연변이 (50% 확률)
                if random.random() < 0.5:
                    child = self.mutate(child)
                
                new_population.append(child)
            
            self.population = new_population
    
    # 진화 알고리즘 실행
    evolution = SimpleEvolution(search_space)
    evolution.initialize_population()
    
    print("   진화 알고리즘 시작...")
    
    for generation in range(3):  # 3세대만
        print(f"   세대 {generation + 1}:")
        
        # 현재 세대 평가
        fitness_scores = []
        for i, individual in enumerate(evolution.population):
            try:
                model = builder.build_model(individual)
                
                # 빠른 추정 사용 (시간 단축)
                fitness = evaluator.quick_estimate(individual)
                fitness_scores.append(fitness)
                
                print(f"     개체 {i+1}: 적합도 {fitness:.3f}")
                
            except:
                fitness_scores.append(0.1)  # 구축 실패시 낮은 점수
        
        # 세대 통계
        avg_fitness = np.mean(fitness_scores)
        max_fitness = np.max(fitness_scores)
        evolution.fitness_history.append((avg_fitness, max_fitness))
        
        print(f"     세대 평균: {avg_fitness:.3f}, 최고: {max_fitness:.3f}")
        
        # 다음 세대로 진화 (마지막 세대가 아닐 때)
        if generation < 2:
            evolution.evolve_generation(fitness_scores)
    
    # 7. 결과 비교
    print("\n[7] 탐색 방법 비교...")
    
    if random_results:
        best_random = max(random_results, key=lambda x: x[1])
        avg_random = np.mean([r[1] for r in random_results])
        
        print(f"   [랜덤 탐색]")
        print(f"   - 최고 성능: {best_random[1]:.3f}")
        print(f"   - 평균 성능: {avg_random:.3f}")
        print(f"   - 탐색 수: {len(random_results)}")
    
    if evolution.fitness_history:
        final_gen_max = evolution.fitness_history[-1][1]
        final_gen_avg = evolution.fitness_history[-1][0]
        
        print(f"   [진화 알고리즘]")
        print(f"   - 최종 최고: {final_gen_max:.3f}")
        print(f"   - 최종 평균: {final_gen_avg:.3f}")
        print(f"   - 세대 수: 3")
    
    # 8. 탐색 패턴 분석
    print("\n[8] 탐색된 아키텍처 패턴 분석...")
    
    if random_results:
        # 연산 사용 빈도
        op_counts = defaultdict(int)
        filter_counts = defaultdict(int)
        
        for arch, _, _ in random_results:
            for layer in arch:
                op_counts[layer['operation']] += 1
                filter_counts[layer['filters']] += 1
        
        print("   연산 사용 빈도:")
        for op, count in sorted(op_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"     {op}: {count}회")
        
        print("   필터 수 사용 빈도:")
        for f, count in sorted(filter_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"     {f}: {count}회")
    
    # 9. 결과 시각화
    print("\n[9] 결과 시각화...")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # 성능 분포
    if random_results:
        performances = [r[1] for r in random_results]
        param_counts = [r[2] / 1000 for r in random_results]  # K 단위
        
        axes[0, 0].bar(range(len(performances)), performances)
        axes[0, 0].set_title('Random Search Results')
        axes[0, 0].set_xlabel('Architecture Index')
        axes[0, 0].set_ylabel('Performance')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 성능 vs 파라미터 수
        axes[0, 1].scatter(param_counts, performances, alpha=0.7)
        axes[0, 1].set_title('Performance vs Parameters')
        axes[0, 1].set_xlabel('Parameters (K)')
        axes[0, 1].set_ylabel('Performance')
        axes[0, 1].grid(True, alpha=0.3)
    
    # 진화 알고리즘 진행 과정
    if evolution.fitness_history:
        generations = range(1, len(evolution.fitness_history) + 1)
        avg_scores = [h[0] for h in evolution.fitness_history]
        max_scores = [h[1] for h in evolution.fitness_history]
        
        axes[1, 0].plot(generations, avg_scores, 'o-', label='Average')
        axes[1, 0].plot(generations, max_scores, 's-', label='Best')
        axes[1, 0].set_title('Evolution Progress')
        axes[1, 0].set_xlabel('Generation')
        axes[1, 0].set_ylabel('Fitness')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    # 연산 사용 빈도
    if random_results and op_counts:
        ops = list(op_counts.keys())
        counts = list(op_counts.values())
        
        axes[1, 1].bar(ops, counts)
        axes[1, 1].set_title('Operation Usage')
        axes[1, 1].set_xlabel('Operation')
        axes[1, 1].set_ylabel('Usage Count')
        axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('quick_nas_test.png')
    print("   quick_nas_test.png 저장 완료")
    
    # 10. NAS 핵심 개념 정리
    print("\n[10] NAS 핵심 개념 정리...")
    
    print("   [탐색 공간 (Search Space)]")
    print("   - 가능한 연산들의 집합")
    print("   - 아키텍처의 가능한 구조")
    print("   - 제약 조건 (레이어 수, 파라미터 등)")
    
    print("\n   [탐색 전략 (Search Strategy)]")
    print("   - 랜덤 탐색: 가장 단순, 기준점 역할")
    print("   - 진화 알고리즘: 생물학적 진화 모방")
    print("   - 강화학습: 컨트롤러가 점진적 학습")
    print("   - 베이지안 최적화: 불확실성 고려")
    
    print("\n   [성능 추정 (Performance Estimation)]")
    print("   - 완전 훈련: 정확하지만 비용 높음")
    print("   - 조기 종료: 적은 에포크로 추정")
    print("   - 대리 모델: 아키텍처 특성으로 예측")
    print("   - 가중치 공유: 슈퍼네트워크 활용")
    
    print("\n   [실용적 고려사항]")
    print("   - 계산 비용: GPU 시간, 전력 소모")
    print("   - 하드웨어 제약: 메모리, 지연시간")
    print("   - 전이 가능성: 다른 태스크 적용")
    
    # 성과 요약
    total_searched = len(random_results) + (3 * evolution.population_size)
    
    if random_results and evolution.fitness_history:
        best_overall = max(
            max(random_results, key=lambda x: x[1])[1],
            evolution.fitness_history[-1][1]
        )
        
        print("\n" + "=" * 50)
        print("[완료] NAS 기초 테스트 성공!")
        print("=" * 50)
        print("생성된 파일: quick_nas_test.png")
        print(f"탐색한 아키텍처 수: {total_searched}")
        print(f"최고 성능: {best_overall:.3f}")
        print("핵심 구현: 탐색공간 + 랜덤탐색 + 진화알고리즘")
        
except Exception as e:
    print(f"오류 발생: {e}")
    import traceback
    traceback.print_exc()