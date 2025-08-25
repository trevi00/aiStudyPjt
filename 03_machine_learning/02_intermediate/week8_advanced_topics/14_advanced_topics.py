"""
머신러닝 중급 과정 - Week 8: 고급 주제 (Advanced Topics)

학습 목표:
1. 반지도 학습 (Semi-supervised Learning) 기법
2. 능동 학습 (Active Learning) 전략
3. 전이 학습 (Transfer Learning) 기초
4. 다중 태스크 학습 (Multi-task Learning)

작성자: AI 튜터
작성일: 2025년
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification, make_moons, load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.semi_supervised import LabelPropagation, LabelSpreading, SelfTrainingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = ['Malgun Gothic', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class AdvancedTopicsTutorial:
    """고급 주제 학습을 위한 종합 클래스"""
    
    def __init__(self):
        """초기화"""
        self.models = {}
        self.results = {}
        
    def demonstrate_advanced_learning_paradigms(self):
        """고급 학습 패러다임 소개"""
        print("=" * 60)
        print("🚀 고급 머신러닝 학습 패러다임")
        print("=" * 60)
        
        print("\n📚 기존 학습 방식의 한계:")
        print("  • 지도 학습: 대량의 레이블된 데이터 필요")
        print("  • 비지도 학습: 명확한 목표 없음")
        print("  • 새로운 도메인마다 처음부터 학습")
        
        print("\n🆕 고급 학습 패러다임:")
        
        print("\n  🏷️ 반지도 학습 (Semi-supervised Learning):")
        print("    • 적은 레이블 + 많은 무레이블 데이터")
        print("    • 가정: 유사한 데이터는 같은 레이블")
        print("    • 활용: 레이블링 비용이 높은 영역")
        
        print("\n  🎯 능동 학습 (Active Learning):")
        print("    • 모델이 스스로 유용한 데이터 선택")
        print("    • 가정: 불확실한 샘플이 더 유용")
        print("    • 활용: 효율적 데이터 수집")
        
        print("\n  🔄 전이 학습 (Transfer Learning):")
        print("    • 기존 지식을 새로운 도메인에 적용")
        print("    • 가정: 도메인 간 공통 특성 존재")
        print("    • 활용: 데이터가 부족한 새 태스크")
        
        print("\n  🤹 다중 태스크 학습 (Multi-task Learning):")
        print("    • 여러 관련 태스크를 동시에 학습")
        print("    • 가정: 태스크 간 공유 표현 존재")
        print("    • 활용: 관련 문제들의 성능 향상")
        
        # 패러다임별 적용 시나리오 시각화
        self._visualize_learning_paradigms()
        
    def _visualize_learning_paradigms(self):
        """학습 패러다임 시각화"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 데이터 준비
        np.random.seed(42)
        X, y = make_moons(n_samples=200, noise=0.1, random_state=42)
        
        # 1. 반지도 학습 시나리오
        ax = axes[0, 0]
        labeled_idx = np.random.choice(len(X), 20, replace=False)
        unlabeled_idx = np.setdiff1d(range(len(X)), labeled_idx)
        
        ax.scatter(X[labeled_idx, 0], X[labeled_idx, 1], c=y[labeled_idx], 
                  cmap='viridis', s=100, edgecolor='black', linewidth=2, 
                  label='레이블 데이터')
        ax.scatter(X[unlabeled_idx, 0], X[unlabeled_idx, 1], 
                  c='gray', s=50, alpha=0.5, label='무레이블 데이터')
        ax.set_title('반지도 학습 시나리오')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 2. 능동 학습 시나리오
        ax = axes[0, 1]
        # 결정 경계 근처의 불확실한 점들을 시뮬레이션
        uncertain_idx = np.where((X[:, 1] > -0.2) & (X[:, 1] < 0.2))[0]
        certain_idx = np.setdiff1d(range(len(X)), uncertain_idx)
        
        ax.scatter(X[certain_idx, 0], X[certain_idx, 1], c=y[certain_idx], 
                  cmap='viridis', s=50, alpha=0.7, label='확실한 데이터')
        ax.scatter(X[uncertain_idx, 0], X[uncertain_idx, 1], c=y[uncertain_idx], 
                  cmap='viridis', s=100, edgecolor='red', linewidth=2, 
                  label='불확실한 데이터 (선택)')
        ax.set_title('능동 학습 시나리오')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 3. 전이 학습 시나리오
        ax = axes[1, 0]
        # 소스 도메인 (원래 데이터)
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', s=50, alpha=0.7, label='소스 도메인')
        
        # 타겟 도메인 (이동된 데이터)
        X_target = X + np.array([2, 1])
        y_target = 1 - y  # 레이블이 뒤바뀐 상황
        ax.scatter(X_target[:10, 0], X_target[:10, 1], c=y_target[:10], 
                  cmap='plasma', s=100, edgecolor='black', linewidth=2, 
                  marker='s', label='타겟 도메인 (소량)')
        ax.set_title('전이 학습 시나리오')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 4. 다중 태스크 학습 시나리오
        ax = axes[1, 1]
        # 태스크 1: 원래 분류
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', s=50, alpha=0.7, 
                  marker='o', label='태스크 1 (형태)')
        
        # 태스크 2: 색상 분류 (다른 기준)
        y_color = (X[:, 0] > X[:, 0].mean()).astype(int)
        ax.scatter(X[:, 0], X[:, 1], c=y_color, cmap='plasma', s=30, alpha=0.5, 
                  marker='s', label='태스크 2 (위치)')
        ax.set_title('다중 태스크 학습 시나리오')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.suptitle('고급 머신러닝 학습 패러다임', fontsize=16)
        plt.tight_layout()
        plt.show()
        
    def semi_supervised_learning_demo(self):
        """반지도 학습 시연"""
        print("\n" + "=" * 60)
        print("🏷️ 반지도 학습 (Semi-supervised Learning)")
        print("=" * 60)
        
        print("📚 반지도 학습의 핵심 아이디어:")
        print("  • 클러스터 가정: 같은 클러스터의 데이터는 같은 레이블")
        print("  • 매니폴드 가정: 고차원 데이터는 저차원 매니폴드에 위치")
        print("  • 평활성 가정: 가까운 점들은 같은 레이블을 가질 확률 높음")
        
        # 반지도 학습 데이터 생성
        X, y = make_classification(n_samples=1000, n_features=10, n_informative=5,
                                 n_clusters_per_class=2, random_state=42)
        
        # 소량의 레이블된 데이터와 대량의 무레이블 데이터
        labeled_ratio = 0.1  # 10%만 레이블
        n_labeled = int(len(X) * labeled_ratio)
        
        # 층화 추출로 레이블된 데이터 선택
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, 
                                                          random_state=42, stratify=y)
        
        # 훈련 데이터에서 일부만 레이블 유지
        labeled_idx = []
        for class_label in np.unique(y_train):
            class_idx = np.where(y_train == class_label)[0]
            selected = np.random.choice(class_idx, size=len(class_idx)//10, replace=False)
            labeled_idx.extend(selected)
        
        labeled_idx = np.array(labeled_idx)
        unlabeled_idx = np.setdiff1d(range(len(y_train)), labeled_idx)
        
        X_labeled = X_train[labeled_idx]
        y_labeled = y_train[labeled_idx]
        X_unlabeled = X_train[unlabeled_idx]
        
        print(f"\n📊 데이터 구성:")
        print(f"  전체 훈련 데이터: {len(X_train)}개")
        print(f"  레이블된 데이터: {len(X_labeled)}개 ({len(X_labeled)/len(X_train)*100:.1f}%)")
        print(f"  무레이블 데이터: {len(X_unlabeled)}개 ({len(X_unlabeled)/len(X_train)*100:.1f}%)")
        print(f"  테스트 데이터: {len(X_test)}개")
        
        # 다양한 반지도 학습 방법 비교
        self._compare_semi_supervised_methods(X_labeled, y_labeled, X_unlabeled, 
                                            X_train, y_train, X_test, y_test)
        
        # 레이블 전파 과정 시각화
        self._visualize_label_propagation(X_train, y_train, labeled_idx)
        
    def _compare_semi_supervised_methods(self, X_labeled, y_labeled, X_unlabeled,
                                       X_train, y_train, X_test, y_test):
        """반지도 학습 방법들 비교"""
        print(f"\n🔍 반지도 학습 방법 비교:")
        
        # 스케일링
        scaler = StandardScaler()
        X_labeled_scaled = scaler.fit_transform(X_labeled)
        X_unlabeled_scaled = scaler.transform(X_unlabeled)
        X_train_scaled = scaler.transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 베이스라인: 레이블된 데이터만 사용
        baseline = LogisticRegression(random_state=42)
        baseline.fit(X_labeled_scaled, y_labeled)
        baseline_accuracy = baseline.score(X_test_scaled, y_test)
        
        # 상한선: 모든 레이블 사용
        upperbound = LogisticRegression(random_state=42)
        upperbound.fit(X_train_scaled, y_train)
        upperbound_accuracy = upperbound.score(X_test_scaled, y_test)
        
        # 반지도 학습 방법들
        # 무레이블 데이터를 포함한 전체 데이터 준비
        X_semi = np.vstack([X_labeled_scaled, X_unlabeled_scaled])
        y_semi = np.concatenate([y_labeled, [-1] * len(X_unlabeled)])  # -1은 무레이블
        
        semi_methods = {
            'Label Propagation': LabelPropagation(kernel='knn', n_neighbors=7),
            'Label Spreading': LabelSpreading(kernel='knn', n_neighbors=7, alpha=0.2),
            'Self Training': SelfTrainingClassifier(
                LogisticRegression(random_state=42), 
                threshold=0.75, 
                max_iter=10
            )
        }
        
        results = [
            {'방법': '베이스라인 (레이블만)', '사용 데이터': f"{len(X_labeled)}", 
             '정확도': f"{baseline_accuracy:.4f}"},
            {'방법': '상한선 (모든 레이블)', '사용 데이터': f"{len(X_train)}", 
             '정확도': f"{upperbound_accuracy:.4f}"}
        ]
        
        for name, method in semi_methods.items():
            if name == 'Self Training':
                # Self Training은 다른 방식으로 데이터 전달
                method.fit(X_semi, y_semi)
            else:
                method.fit(X_semi, y_semi)
            
            accuracy = method.score(X_test_scaled, y_test)
            results.append({
                '방법': name, 
                '사용 데이터': f"{len(X_labeled)}+{len(X_unlabeled)}", 
                '정확도': f"{accuracy:.4f}"
            })
        
        # 결과 출력
        results_df = pd.DataFrame(results)
        print(results_df.to_string(index=False))
        
        # 개선 효과 분석
        print(f"\n📈 반지도 학습 효과:")
        for result in results[2:]:  # 반지도 방법들만
            method_acc = float(result['정확도'])
            improvement = ((method_acc - baseline_accuracy) / baseline_accuracy) * 100
            gap_reduction = ((method_acc - baseline_accuracy) / 
                           (upperbound_accuracy - baseline_accuracy)) * 100
            
            print(f"  {result['방법']}:")
            print(f"    베이스라인 대비 개선: {improvement:+.1f}%")
            print(f"    성능 격차 감소: {gap_reduction:.1f}%")
            
    def _visualize_label_propagation(self, X_train, y_train, labeled_idx):
        """레이블 전파 과정 시각화"""
        print(f"\n🌊 레이블 전파 과정 시각화 (2D로 축소):")
        
        # 차원 축소로 시각화
        pca = PCA(n_components=2)
        X_2d = pca.fit_transform(X_train)
        
        # 무레이블 인덱스
        unlabeled_idx = np.setdiff1d(range(len(y_train)), labeled_idx)
        
        # 레이블 전파 전후 비교
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # 1. 초기 상태 (레이블된 데이터만)
        ax = axes[0]
        ax.scatter(X_2d[unlabeled_idx, 0], X_2d[unlabeled_idx, 1], 
                  c='gray', s=30, alpha=0.5, label='무레이블')
        ax.scatter(X_2d[labeled_idx, 0], X_2d[labeled_idx, 1], 
                  c=y_train[labeled_idx], s=100, cmap='viridis', 
                  edgecolor='black', linewidth=2, label='레이블')
        ax.set_title('초기 상태')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 2. 레이블 전파 적용
        y_semi = np.full(len(y_train), -1)
        y_semi[labeled_idx] = y_train[labeled_idx]
        
        label_prop = LabelPropagation(kernel='knn', n_neighbors=7)
        y_pred_semi = label_prop.fit_predict(X_train, y_semi)
        
        ax = axes[1]
        # 원래 무레이블이었던 점들을 예측된 레이블로 색칠
        ax.scatter(X_2d[unlabeled_idx, 0], X_2d[unlabeled_idx, 1], 
                  c=y_pred_semi[unlabeled_idx], s=50, cmap='viridis', alpha=0.7,
                  label='전파된 레이블')
        ax.scatter(X_2d[labeled_idx, 0], X_2d[labeled_idx, 1], 
                  c=y_train[labeled_idx], s=100, cmap='viridis', 
                  edgecolor='black', linewidth=2, label='원본 레이블')
        ax.set_title('레이블 전파 후')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 3. 실제 레이블과 비교
        ax = axes[2]
        ax.scatter(X_2d[:, 0], X_2d[:, 1], c=y_train, s=50, cmap='viridis', alpha=0.8)
        ax.set_title('실제 레이블')
        ax.grid(True, alpha=0.3)
        
        plt.suptitle('레이블 전파 과정', fontsize=16)
        plt.tight_layout()
        plt.show()
        
        # 전파 정확도 계산
        propagation_accuracy = accuracy_score(y_train[unlabeled_idx], y_pred_semi[unlabeled_idx])
        print(f"  무레이블 데이터 레이블 전파 정확도: {propagation_accuracy:.4f}")
        
    def active_learning_demo(self):
        """능동 학습 시연"""
        print("\n" + "=" * 60)
        print("🎯 능동 학습 (Active Learning)")
        print("=" * 60)
        
        print("📚 능동 학습의 핵심 아이디어:")
        print("  • 모델이 가장 유용한 샘플을 능동적으로 선택")
        print("  • 불확실성이 높은 샘플을 우선 레이블링")
        print("  • 제한된 예산으로 최대 성능 달성")
        
        print("\n🎯 능동 학습 전략들:")
        print("  1. 불확실성 샘플링 (Uncertainty Sampling)")
        print("  2. 쿼리 by 위원회 (Query by Committee)")
        print("  3. 예상 모델 변화 (Expected Model Change)")
        print("  4. 예상 오류 감소 (Expected Error Reduction)")
        
        # 데이터 준비
        X, y = make_classification(n_samples=1000, n_features=10, n_informative=5,
                                 n_clusters_per_class=2, random_state=42)
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, 
                                                          random_state=42, stratify=y)
        
        # 능동 학습 시뮬레이션
        self._simulate_active_learning(X_train, y_train, X_test, y_test)
        
        # 다양한 쿼리 전략 비교
        self._compare_query_strategies(X_train, y_train, X_test, y_test)
        
    def _simulate_active_learning(self, X_train, y_train, X_test, y_test):
        """능동 학습 과정 시뮬레이션"""
        print(f"\n🔄 능동 학습 시뮬레이션:")
        
        # 스케일링
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 초기 소량의 레이블된 데이터
        n_initial = 20
        n_queries = 30  # 쿼리할 샘플 수
        
        # 각 클래스에서 균등하게 초기 샘플 선택
        initial_idx = []
        for class_label in np.unique(y_train):
            class_idx = np.where(y_train == class_label)[0]
            selected = np.random.choice(class_idx, size=n_initial//2, replace=False)
            initial_idx.extend(selected)
        
        labeled_idx = np.array(initial_idx)
        unlabeled_idx = np.setdiff1d(range(len(y_train)), labeled_idx)
        
        # 능동 학습 전략들
        strategies = {
            '랜덤 샘플링': 'random',
            '불확실성 샘플링': 'uncertainty',
            '엔트로피 기반': 'entropy'
        }
        
        results = {name: {'accuracy': [], 'n_samples': []} for name in strategies.keys()}
        
        for strategy_name, strategy in strategies.items():
            print(f"  {strategy_name} 실행 중...")
            
            # 현재 전략을 위한 인덱스 복사
            current_labeled = labeled_idx.copy()
            current_unlabeled = unlabeled_idx.copy()
            
            for query_round in range(n_queries):
                # 현재 레이블된 데이터로 모델 훈련
                model = LogisticRegression(random_state=42)
                model.fit(X_train_scaled[current_labeled], y_train[current_labeled])
                
                # 성능 측정
                accuracy = model.score(X_test_scaled, y_test)
                results[strategy_name]['accuracy'].append(accuracy)
                results[strategy_name]['n_samples'].append(len(current_labeled))
                
                # 다음 쿼리할 샘플 선택
                if len(current_unlabeled) == 0:
                    break
                    
                if strategy == 'random':
                    # 랜덤 선택
                    next_sample = np.random.choice(current_unlabeled, 1)[0]
                    
                elif strategy == 'uncertainty':
                    # 불확실성이 높은 샘플 선택 (확률이 0.5에 가까운 것)
                    proba = model.predict_proba(X_train_scaled[current_unlabeled])
                    uncertainty = 1 - np.max(proba, axis=1)
                    most_uncertain_idx = np.argmax(uncertainty)
                    next_sample = current_unlabeled[most_uncertain_idx]
                    
                elif strategy == 'entropy':
                    # 엔트로피가 높은 샘플 선택
                    proba = model.predict_proba(X_train_scaled[current_unlabeled])
                    entropy = -np.sum(proba * np.log(proba + 1e-8), axis=1)
                    highest_entropy_idx = np.argmax(entropy)
                    next_sample = current_unlabeled[highest_entropy_idx]
                
                # 선택된 샘플을 레이블된 집합에 추가
                current_labeled = np.append(current_labeled, next_sample)
                current_unlabeled = np.delete(current_unlabeled, 
                                            np.where(current_unlabeled == next_sample)[0])
        
        # 학습 곡선 시각화
        plt.figure(figsize=(12, 6))
        
        for strategy_name, result in results.items():
            plt.plot(result['n_samples'], result['accuracy'], 
                    'o-', label=strategy_name, linewidth=2, markersize=6)
        
        plt.xlabel('레이블된 샘플 수')
        plt.ylabel('테스트 정확도')
        plt.title('능동 학습 전략별 성능 비교')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
        
        # 최종 성능 비교
        print(f"\n📊 최종 성능 ({n_initial + n_queries}개 샘플 사용):")
        for strategy_name, result in results.items():
            final_accuracy = result['accuracy'][-1]
            print(f"  {strategy_name}: {final_accuracy:.4f}")
            
    def _compare_query_strategies(self, X_train, y_train, X_test, y_test):
        """다양한 쿼리 전략 비교"""
        print(f"\n🎲 쿼리 전략 상세 비교:")
        
        # 2D 시각화를 위한 차원 축소
        pca = PCA(n_components=2)
        X_train_2d = pca.fit_transform(X_train)
        
        # 초기 레이블된 데이터
        n_initial = 10
        labeled_idx = np.random.choice(len(X_train), n_initial, replace=False)
        unlabeled_idx = np.setdiff1d(range(len(X_train)), labeled_idx)
        
        # 모델 훈련
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        
        model = LogisticRegression(random_state=42)
        model.fit(X_train_scaled[labeled_idx], y_train[labeled_idx])
        
        # 무레이블 데이터에 대한 예측
        proba = model.predict_proba(X_train_scaled[unlabeled_idx])
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 전체 데이터 분포
        ax = axes[0, 0]
        ax.scatter(X_train_2d[unlabeled_idx, 0], X_train_2d[unlabeled_idx, 1], 
                  c='lightgray', s=30, alpha=0.5, label='무레이블')
        ax.scatter(X_train_2d[labeled_idx, 0], X_train_2d[labeled_idx, 1], 
                  c=y_train[labeled_idx], s=100, cmap='viridis', 
                  edgecolor='black', linewidth=2, label='레이블됨')
        ax.set_title('현재 상태')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 2. 불확실성 기반 (확률이 0.5에 가까운 것)
        ax = axes[0, 1]
        uncertainty = 1 - np.max(proba, axis=1)
        
        scatter = ax.scatter(X_train_2d[unlabeled_idx, 0], X_train_2d[unlabeled_idx, 1], 
                           c=uncertainty, s=50, cmap='Reds', alpha=0.7)
        ax.scatter(X_train_2d[labeled_idx, 0], X_train_2d[labeled_idx, 1], 
                  c=y_train[labeled_idx], s=100, cmap='viridis', 
                  edgecolor='black', linewidth=2)
        
        # 가장 불확실한 점 표시
        most_uncertain = unlabeled_idx[np.argmax(uncertainty)]
        ax.scatter(X_train_2d[most_uncertain, 0], X_train_2d[most_uncertain, 1], 
                  s=200, facecolors='none', edgecolors='red', linewidth=3,
                  marker='s', label='다음 쿼리')
        
        plt.colorbar(scatter, ax=ax)
        ax.set_title('불확실성 기반 선택')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 3. 엔트로피 기반
        ax = axes[1, 0]
        entropy = -np.sum(proba * np.log(proba + 1e-8), axis=1)
        
        scatter = ax.scatter(X_train_2d[unlabeled_idx, 0], X_train_2d[unlabeled_idx, 1], 
                           c=entropy, s=50, cmap='Oranges', alpha=0.7)
        ax.scatter(X_train_2d[labeled_idx, 0], X_train_2d[labeled_idx, 1], 
                  c=y_train[labeled_idx], s=100, cmap='viridis', 
                  edgecolor='black', linewidth=2)
        
        # 가장 높은 엔트로피 점 표시
        highest_entropy = unlabeled_idx[np.argmax(entropy)]
        ax.scatter(X_train_2d[highest_entropy, 0], X_train_2d[highest_entropy, 1], 
                  s=200, facecolors='none', edgecolors='orange', linewidth=3,
                  marker='s', label='다음 쿼리')
        
        plt.colorbar(scatter, ax=ax)
        ax.set_title('엔트로피 기반 선택')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 4. 예측 신뢰도 시각화
        ax = axes[1, 1]
        confidence = np.max(proba, axis=1)
        
        scatter = ax.scatter(X_train_2d[unlabeled_idx, 0], X_train_2d[unlabeled_idx, 1], 
                           c=confidence, s=50, cmap='Blues', alpha=0.7)
        ax.scatter(X_train_2d[labeled_idx, 0], X_train_2d[labeled_idx, 1], 
                  c=y_train[labeled_idx], s=100, cmap='viridis', 
                  edgecolor='black', linewidth=2)
        
        plt.colorbar(scatter, ax=ax)
        ax.set_title('예측 신뢰도')
        ax.grid(True, alpha=0.3)
        
        plt.suptitle('다양한 능동 학습 쿼리 전략', fontsize=16)
        plt.tight_layout()
        plt.show()
        
    def transfer_learning_basics(self):
        """전이 학습 기초"""
        print("\n" + "=" * 60)
        print("🔄 전이 학습 (Transfer Learning) 기초")
        print("=" * 60)
        
        print("📚 전이 학습의 핵심 개념:")
        print("  • 소스 도메인의 지식을 타겟 도메인에 적용")
        print("  • 관련 태스크 간 공유 표현 학습")
        print("  • 데이터가 부족한 새로운 도메인에서 효과적")
        
        print("\n🎯 전이 학습 시나리오:")
        print("  1. 도메인 적응 (Domain Adaptation)")
        print("  2. 태스크 전이 (Task Transfer)")
        print("  3. 특성 표현 전이 (Feature Representation Transfer)")
        print("  4. 인스턴스 전이 (Instance Transfer)")
        
        # 전이 학습 시뮬레이션
        self._simulate_transfer_learning()
        
        # 특성 기반 전이 학습
        self._feature_based_transfer_learning()
        
    def _simulate_transfer_learning(self):
        """전이 학습 시뮬레이션"""
        print(f"\n🔬 전이 학습 시뮬레이션:")
        
        # 소스 도메인 데이터 (충분한 양)
        np.random.seed(42)
        X_source, y_source = make_classification(
            n_samples=1000, n_features=10, n_informative=5,
            n_clusters_per_class=2, random_state=42
        )
        
        # 타겟 도메인 데이터 (부족한 양, 약간 다른 분포)
        X_target_base, y_target_base = make_classification(
            n_samples=200, n_features=10, n_informative=5,
            n_clusters_per_class=2, random_state=123  # 다른 시드
        )
        
        # 타겟 도메인을 약간 이동시켜서 도메인 차이 시뮬레이션
        noise = np.random.normal(0, 0.5, X_target_base.shape)
        X_target = X_target_base + noise
        y_target = y_target_base
        
        # 타겟 도메인을 훈련/테스트로 분할 (소량의 훈련 데이터)
        X_target_train, X_target_test, y_target_train, y_target_test = train_test_split(
            X_target, y_target, test_size=0.7, random_state=42  # 30%만 훈련용
        )
        
        print(f"  소스 도메인 데이터: {len(X_source)}개")
        print(f"  타겟 도메인 훈련 데이터: {len(X_target_train)}개")
        print(f"  타겟 도메인 테스트 데이터: {len(X_target_test)}개")
        
        # 다양한 전이 학습 전략 비교
        strategies = {}
        
        # 1. 타겟 도메인만 사용 (베이스라인)
        model_target_only = LogisticRegression(random_state=42)
        model_target_only.fit(X_target_train, y_target_train)
        acc_target_only = model_target_only.score(X_target_test, y_target_test)
        strategies['타겟만'] = acc_target_only
        
        # 2. 소스 도메인에서 훈련 후 타겟에 적용 (제로샷)
        model_source_only = LogisticRegression(random_state=42)
        model_source_only.fit(X_source, y_source)
        acc_source_only = model_source_only.score(X_target_test, y_target_test)
        strategies['소스만'] = acc_source_only
        
        # 3. 소스에서 사전 훈련 후 타겟에서 파인튜닝
        model_pretrained = LogisticRegression(random_state=42)
        model_pretrained.fit(X_source, y_source)  # 사전 훈련
        
        # 사전 훈련된 가중치를 초기값으로 사용 (간단히 시뮬레이션)
        model_finetuned = LogisticRegression(random_state=42, warm_start=True)
        model_finetuned.fit(X_target_train, y_target_train)
        acc_finetuned = model_finetuned.score(X_target_test, y_target_test)
        strategies['파인튜닝'] = acc_finetuned
        
        # 4. 도메인 결합 (소스 + 타겟 함께 훈련)
        X_combined = np.vstack([X_source, X_target_train])
        y_combined = np.concatenate([y_source, y_target_train])
        
        model_combined = LogisticRegression(random_state=42)
        model_combined.fit(X_combined, y_combined)
        acc_combined = model_combined.score(X_target_test, y_target_test)
        strategies['결합 훈련'] = acc_combined
        
        # 결과 비교
        print(f"\n📊 전이 학습 전략 비교:")
        for strategy, accuracy in strategies.items():
            print(f"  {strategy:10}: {accuracy:.4f}")
        
        # 시각화
        strategies_list = list(strategies.keys())
        accuracies = list(strategies.values())
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(strategies_list, accuracies, alpha=0.8)
        
        # 최고 성능 막대 강조
        best_idx = np.argmax(accuracies)
        bars[best_idx].set_color('red')
        bars[best_idx].set_alpha(1.0)
        
        plt.ylabel('테스트 정확도')
        plt.title('전이 학습 전략별 성능 비교')
        plt.ylim(0, 1)
        
        # 막대 위에 정확도 값 표시
        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{acc:.3f}', ha='center', va='bottom')
        
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        # 개선 효과 분석
        baseline_acc = strategies['타겟만']
        best_acc = max(accuracies)
        improvement = ((best_acc - baseline_acc) / baseline_acc) * 100
        
        print(f"\n📈 전이 학습 효과:")
        print(f"  베이스라인 대비 최대 개선: {improvement:+.1f}%")
        print(f"  최고 성능 전략: {strategies_list[best_idx]}")
        
    def _feature_based_transfer_learning(self):
        """특성 기반 전이 학습"""
        print(f"\n🎨 특성 기반 전이 학습:")
        
        # 손글씨 숫자 데이터로 시연
        digits = load_digits()
        X_digits, y_digits = digits.data, digits.target
        
        # 이진 분류 문제로 변환 (0-4 vs 5-9)
        y_binary = (y_digits >= 5).astype(int)
        
        # 소스 태스크: 원본 픽셀로 분류
        # 타겟 태스크: PCA 특성으로 분류
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_digits, y_binary, test_size=0.3, random_state=42, stratify=y_binary
        )
        
        print(f"  데이터 크기: {X_train.shape}")
        print(f"  이진 분류: 0-4 vs 5-9")
        
        # 1. 원본 픽셀로 훈련된 모델 (소스 도메인)
        source_model = RandomForestClassifier(n_estimators=100, random_state=42)
        source_model.fit(X_train, y_train)
        source_accuracy = source_model.score(X_test, y_test)
        
        # 2. 특성 중요도 기반 전이
        # 소스 모델에서 중요한 특성들 추출
        feature_importance = source_model.feature_importances_
        top_features_idx = np.argsort(feature_importance)[-20:]  # 상위 20개
        
        X_train_selected = X_train[:, top_features_idx]
        X_test_selected = X_test[:, top_features_idx]
        
        target_model = LogisticRegression(random_state=42)
        target_model.fit(X_train_selected, y_train)
        transfer_accuracy = target_model.score(X_test_selected, y_test)
        
        # 3. PCA 기반 특성 전이
        pca = PCA(n_components=20)
        X_train_pca = pca.fit_transform(X_train)
        X_test_pca = pca.transform(X_test)
        
        pca_model = LogisticRegression(random_state=42)
        pca_model.fit(X_train_pca, y_train)
        pca_accuracy = pca_model.score(X_test_pca, y_test)
        
        # 결과 비교
        print(f"\n  특성 전이 결과:")
        print(f"    원본 특성 (64차원): {source_accuracy:.4f}")
        print(f"    중요 특성 (20차원): {transfer_accuracy:.4f}")
        print(f"    PCA 특성 (20차원): {pca_accuracy:.4f}")
        
        # 중요한 픽셀 위치 시각화
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 3, 1)
        # 원본 이미지 예시
        plt.imshow(X_test[0].reshape(8, 8), cmap='gray')
        plt.title('원본 이미지')
        plt.axis('off')
        
        plt.subplot(1, 3, 2)
        # 특성 중요도 히트맵
        importance_map = np.zeros(64)
        importance_map[top_features_idx] = feature_importance[top_features_idx]
        plt.imshow(importance_map.reshape(8, 8), cmap='hot')
        plt.title('중요한 특성 (빨간색)')
        plt.colorbar()
        plt.axis('off')
        
        plt.subplot(1, 3, 3)
        # PCA 첫 번째 주성분
        first_component = pca.components_[0].reshape(8, 8)
        plt.imshow(first_component, cmap='RdBu')
        plt.title('첫 번째 주성분')
        plt.colorbar()
        plt.axis('off')
        
        plt.suptitle('특성 전이 시각화', fontsize=16)
        plt.tight_layout()
        plt.show()
        
    def multi_task_learning_demo(self):
        """다중 태스크 학습 시연"""
        print("\n" + "=" * 60)
        print("🤹 다중 태스크 학습 (Multi-task Learning)")
        print("=" * 60)
        
        print("📚 다중 태스크 학습의 핵심 아이디어:")
        print("  • 관련된 여러 태스크를 동시에 학습")
        print("  • 공유된 표현을 통한 지식 전달")
        print("  • 각 태스크의 개별 성능 향상")
        print("  • 정규화 효과로 과적합 방지")
        
        print("\n🎯 다중 태스크 학습의 장점:")
        print("  • 데이터 효율성 증대")
        print("  • 일반화 성능 향상")
        print("  • 관련 정보 활용")
        print("  • 계산 자원 절약")
        
        # 다중 태스크 시뮬레이션
        self._simulate_multi_task_learning()
        
        # 태스크 간 관계 분석
        self._analyze_task_relationships()
        
    def _simulate_multi_task_learning(self):
        """다중 태스크 학습 시뮬레이션"""
        print(f"\n🔬 다중 태스크 학습 시뮬레이션:")
        
        # 공통 특성을 가진 데이터 생성
        np.random.seed(42)
        n_samples = 1000
        n_features = 10
        
        # 공유 특성
        X_shared = np.random.randn(n_samples, n_features)
        
        # 3개의 관련 태스크 생성
        tasks = {}
        
        # 태스크 1: 주요 패턴
        w1 = np.random.randn(n_features)
        y1 = (X_shared @ w1 + np.random.randn(n_samples) * 0.1 > 0).astype(int)
        tasks['태스크 1'] = y1
        
        # 태스크 2: 태스크 1과 유사하지만 일부 특성 가중치 다름
        w2 = w1.copy()
        w2[:3] *= -1  # 처음 3개 특성의 부호 반전
        y2 = (X_shared @ w2 + np.random.randn(n_samples) * 0.1 > 0).astype(int)
        tasks['태스크 2'] = y2
        
        # 태스크 3: 다른 특성 조합
        w3 = np.random.randn(n_features)
        w3[3:] = w1[3:]  # 일부 특성은 태스크 1과 공유
        y3 = (X_shared @ w3 + np.random.randn(n_samples) * 0.1 > 0).astype(int)
        tasks['태스크 3'] = y3
        
        print(f"  공통 특성: {n_features}차원")
        print(f"  태스크 수: {len(tasks)}개")
        print(f"  각 태스크: 이진 분류")
        
        # 훈련/테스트 분할
        X_train, X_test = train_test_split(X_shared, test_size=0.3, random_state=42)
        
        # 각 태스크별로 개별 학습 vs 다중 태스크 학습 비교
        results = {'개별 학습': {}, '다중 태스크': {}}
        
        # 1. 개별 태스크 학습
        for task_name, y in tasks.items():
            y_train, y_test = train_test_split(y, test_size=0.3, random_state=42)
            
            model = LogisticRegression(random_state=42)
            model.fit(X_train, y_train)
            accuracy = model.score(X_test, y_test)
            
            results['개별 학습'][task_name] = accuracy
        
        # 2. 다중 태스크 학습 시뮬레이션
        # 간단한 구현: 모든 태스크의 손실을 합산
        from sklearn.multioutput import MultiOutputClassifier
        
        # 모든 태스크의 레이블을 결합
        y_multi = np.column_stack([tasks['태스크 1'], tasks['태스크 2'], tasks['태스크 3']])
        y_multi_train, y_multi_test = train_test_split(y_multi, test_size=0.3, random_state=42)
        
        # 다중 출력 분류기
        multi_task_model = MultiOutputClassifier(LogisticRegression(random_state=42))
        multi_task_model.fit(X_train, y_multi_train)
        
        # 각 태스크별 성능 평가
        y_multi_pred = multi_task_model.predict(X_test)
        
        for i, task_name in enumerate(tasks.keys()):
            accuracy = accuracy_score(y_multi_test[:, i], y_multi_pred[:, i])
            results['다중 태스크'][task_name] = accuracy
        
        # 결과 비교
        print(f"\n📊 개별 vs 다중 태스크 학습 비교:")
        
        comparison_data = []
        for task_name in tasks.keys():
            single_acc = results['개별 학습'][task_name]
            multi_acc = results['다중 태스크'][task_name]
            improvement = ((multi_acc - single_acc) / single_acc) * 100
            
            comparison_data.append({
                '태스크': task_name,
                '개별 학습': f"{single_acc:.4f}",
                '다중 태스크': f"{multi_acc:.4f}",
                '개선율': f"{improvement:+.1f}%"
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        print(comparison_df.to_string(index=False))
        
        # 시각화
        task_names = list(tasks.keys())
        single_accs = [results['개별 학습'][name] for name in task_names]
        multi_accs = [results['다중 태스크'][name] for name in task_names]
        
        x = np.arange(len(task_names))
        width = 0.35
        
        plt.figure(figsize=(10, 6))
        plt.bar(x - width/2, single_accs, width, label='개별 학습', alpha=0.8)
        plt.bar(x + width/2, multi_accs, width, label='다중 태스크 학습', alpha=0.8)
        
        plt.xlabel('태스크')
        plt.ylabel('정확도')
        plt.title('개별 학습 vs 다중 태스크 학습')
        plt.xticks(x, task_names)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.ylim(0.5, 1.0)
        
        # 정확도 값 표시
        for i, (single, multi) in enumerate(zip(single_accs, multi_accs)):
            plt.text(i - width/2, single + 0.01, f'{single:.3f}', ha='center', va='bottom')
            plt.text(i + width/2, multi + 0.01, f'{multi:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
        
        # 전체 평균 개선
        avg_improvement = np.mean([float(row['개선율'].replace('%', '').replace('+', '')) 
                                 for row in comparison_data])
        print(f"\n📈 평균 성능 개선: {avg_improvement:+.1f}%")
        
    def _analyze_task_relationships(self):
        """태스크 간 관계 분석"""
        print(f"\n🔍 태스크 간 관계 분석:")
        
        # 태스크 간 유사성을 시각화
        print(f"  태스크 간 상관관계 분석을 통한 관련성 측정")
        
        # 실제 환경에서는 다음과 같은 방법들 사용:
        print(f"\n  📊 태스크 관련성 측정 방법:")
        print(f"    1. 데이터 분포 유사성")
        print(f"    2. 모델 가중치 상관관계")
        print(f"    3. 성능 개선 상호 효과")
        print(f"    4. 공유 특성 중요도")
        
        print(f"\n  🎯 효과적인 다중 태스크 학습 설계:")
        print(f"    • 관련성 높은 태스크 선택")
        print(f"    • 적절한 공유/개별 레이어 설계")
        print(f"    • 태스크별 가중치 조정")
        print(f"    • 점진적 태스크 추가")
        
    def practical_applications_and_future_directions(self):
        """실제 응용과 미래 방향"""
        print("\n" + "=" * 60)
        print("🌟 실제 응용과 미래 방향")
        print("=" * 60)
        
        print("🏢 실제 응용 사례:")
        
        print("\n  🏷️ 반지도 학습 응용:")
        print("    • 이미지 분류: ImageNet + 대량 무레이블 이미지")
        print("    • 자연어 처리: BERT, GPT 등 사전 훈련")
        print("    • 의료 영상: 소량 전문의 라벨 + 대량 스캔")
        print("    • 음성 인식: 전사된 데이터 + 대량 음성")
        
        print("\n  🎯 능동 학습 응용:")
        print("    • 의료 진단: 중요한 케이스 우선 라벨링")
        print("    • 품질 관리: 불량 의심 제품 우선 검사")
        print("    • 사용자 피드백: 불확실한 추천 우선 평가")
        print("    • 과학 실험: 유망한 조건 우선 실험")
        
        print("\n  🔄 전이 학습 응용:")
        print("    • 컴퓨터 비전: ImageNet → 특화 도메인")
        print("    • 자연어 처리: 범용 모델 → 도메인 특화")
        print("    • 로보틱스: 시뮬레이션 → 실제 환경")
        print("    • 추천 시스템: 인기 상품 → 신규 상품")
        
        print("\n  🤹 다중 태스크 학습 응용:")
        print("    • 자율 주행: 객체 감지 + 차선 인식 + 신호 판단")
        print("    • 음성 어시스턴트: 인식 + 이해 + 감정 분석")
        print("    • 금융 분석: 신용 평가 + 리스크 분석 + 사기 탐지")
        print("    • 헬스케어: 진단 + 예후 + 치료 추천")
        
        print("\n🔮 미래 연구 방향:")
        
        print("\n  🧠 메타 학습 (Meta-Learning):")
        print("    • 학습 방법을 학습하는 알고리즘")
        print("    • Few-shot Learning의 핵심 기술")
        print("    • 빠른 도메인 적응")
        
        print("\n  🌐 연합 학습 (Federated Learning):")
        print("    • 데이터를 공유하지 않고 모델 학습")
        print("    • 프라이버시 보존 머신러닝")
        print("    • 분산 환경에서의 협력 학습")
        
        print("\n  🎨 생성적 전이 학습:")
        print("    • GAN, VAE를 활용한 도메인 적응")
        print("    • 합성 데이터 생성으로 데이터 부족 해결")
        print("    • 스타일 전이와 도메인 변환")
        
        print("\n  🔍 설명 가능한 전이 학습:")
        print("    • 어떤 지식이 전이되는지 해석")
        print("    • 전이 학습의 실패 원인 분석")
        print("    • 신뢰할 수 있는 전이 학습")
        
        print("\n💡 실무 적용 가이드:")
        print("  1. 문제 상황에 맞는 패러다임 선택")
        print("  2. 데이터 특성과 제약 조건 고려")
        print("  3. 비용-효과 분석")
        print("  4. 점진적 적용과 성능 모니터링")
        print("  5. 도메인 전문가와의 협업")
        
        print("\n⚠️ 주의사항:")
        print("  • 부정적 전이 (Negative Transfer) 방지")
        print("  • 데이터 편향과 공정성 고려")
        print("  • 프라이버시와 보안 문제")
        print("  • 계산 복잡도와 자원 요구사항")
        print("  • 해석가능성과 신뢰성")

def main():
    """메인 실행 함수"""
    print("🎯 머신러닝 중급 과정 - Week 8: 고급 주제")
    print("=" * 80)
    
    advanced_tutorial = AdvancedTopicsTutorial()
    
    try:
        # 1. 고급 학습 패러다임 소개
        advanced_tutorial.demonstrate_advanced_learning_paradigms()
        
        # 2. 반지도 학습
        advanced_tutorial.semi_supervised_learning_demo()
        
        # 3. 능동 학습
        advanced_tutorial.active_learning_demo()
        
        # 4. 전이 학습 기초
        advanced_tutorial.transfer_learning_basics()
        
        # 5. 다중 태스크 학습
        advanced_tutorial.multi_task_learning_demo()
        
        # 6. 실제 응용과 미래 방향
        advanced_tutorial.practical_applications_and_future_directions()
        
    except Exception as e:
        print(f"❌ 오류가 발생했습니다: {str(e)}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("🎉 고급 주제 학습이 완료되었습니다!")
    print("🎓 머신러닝 중급 과정을 모두 마쳤습니다!")
    print("다음 단계: 고급 과정 또는 실전 프로젝트")
    print("=" * 80)

if __name__ == "__main__":
    main()