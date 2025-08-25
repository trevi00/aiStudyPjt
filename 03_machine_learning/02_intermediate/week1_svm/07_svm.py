"""
머신러닝 중급 과정 - Week 1: 서포트 벡터 머신 (Support Vector Machine)

학습 목표:
1. SVM의 기본 원리와 최대 마진 분류기 이해
2. 소프트 마진과 C 매개변수의 역할 파악
3. 커널 트릭을 통한 비선형 문제 해결
4. SVM 회귀(SVR) 및 실제 문제 적용

작성자: AI 튜터
작성일: 2025년
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import seaborn as sns
from sklearn import datasets
from sklearn.svm import SVC, SVR
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = ['Malgun Gothic', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class SVMTutorial:
    """서포트 벡터 머신 학습을 위한 종합 클래스"""
    
    def __init__(self):
        """초기화"""
        self.models = {}
        self.results = {}
        
    def demonstrate_svm_concept(self):
        """SVM의 기본 개념 시연"""
        print("=" * 60)
        print("🎯 서포트 벡터 머신(SVM)의 핵심 아이디어")
        print("=" * 60)
        
        print("\n📚 SVM의 핵심 원리:")
        print("  1. 최대 마진(Maximum Margin): 클래스 간 가장 넓은 경계 찾기")
        print("  2. 서포트 벡터(Support Vectors): 결정 경계에 가장 가까운 데이터 포인트")
        print("  3. 커널 트릭(Kernel Trick): 고차원 공간으로 매핑하여 비선형 문제 해결")
        print("  4. 소프트 마진(Soft Margin): 노이즈가 있는 데이터에 대한 유연한 분류")
        
        # 간단한 2D 데이터 생성
        np.random.seed(42)
        X = np.random.randn(100, 2)
        y = (X[:, 0] + X[:, 1] > 0).astype(int)
        
        # 일부 노이즈 추가
        noise_idx = np.random.choice(100, 10, replace=False)
        y[noise_idx] = 1 - y[noise_idx]
        
        # 하드 마진 vs 소프트 마진 비교
        plt.figure(figsize=(15, 5))
        
        # 데이터 시각화
        plt.subplot(1, 3, 1)
        colors = ['red', 'blue']
        for i, color in enumerate(colors):
            mask = y == i
            plt.scatter(X[mask, 0], X[mask, 1], c=color, label=f'클래스 {i}', alpha=0.7)
        plt.title('원본 데이터 (노이즈 포함)')
        plt.xlabel('특성 1')
        plt.ylabel('특성 2')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 하드 마진 SVM (C가 매우 큰 경우)
        plt.subplot(1, 3, 2)
        svm_hard = SVC(C=1000, kernel='linear', random_state=42)
        svm_hard.fit(X, y)
        self._plot_decision_boundary(X, y, svm_hard, title='하드 마진 (C=1000)')
        
        # 소프트 마진 SVM (적절한 C)
        plt.subplot(1, 3, 3)
        svm_soft = SVC(C=1, kernel='linear', random_state=42)
        svm_soft.fit(X, y)
        self._plot_decision_boundary(X, y, svm_soft, title='소프트 마진 (C=1)')
        
        plt.tight_layout()
        plt.show()
        
        print(f"\n📊 서포트 벡터 개수:")
        print(f"  - 하드 마진: {len(svm_hard.support_)}개")
        print(f"  - 소프트 마진: {len(svm_soft.support_)}개")
        
    def _plot_decision_boundary(self, X, y, model, title):
        """결정 경계 시각화 도우미 함수"""
        h = 0.01
        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                            np.arange(y_min, y_max, h))
        
        Z = model.decision_function(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)
        
        colors = ['red', 'blue']
        for i, color in enumerate(colors):
            mask = y == i
            plt.scatter(X[mask, 0], X[mask, 1], c=color, label=f'클래스 {i}', alpha=0.7)
        
        # 결정 경계와 마진 그리기
        plt.contour(xx, yy, Z, levels=[-1, 0, 1], linestyles=['--', '-', '--'],
                   colors=['black', 'black', 'black'], alpha=0.8)
        
        # 서포트 벡터 강조
        support_vectors = X[model.support_]
        plt.scatter(support_vectors[:, 0], support_vectors[:, 1], 
                   s=100, facecolors='none', edgecolors='green', linewidth=2,
                   label='서포트 벡터')
        
        plt.title(title)
        plt.xlabel('특성 1')
        plt.ylabel('특성 2')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
    def explore_kernel_functions(self):
        """다양한 커널 함수 탐색"""
        print("\n" + "=" * 60)
        print("🔧 커널 함수의 이해와 비교")
        print("=" * 60)
        
        # 비선형 데이터 생성
        np.random.seed(42)
        X, y = datasets.make_circles(n_samples=200, factor=0.3, noise=0.1, random_state=42)
        
        # 다양한 커널 함수 정의
        kernels = {
            'linear': SVC(kernel='linear', C=1),
            'polynomial': SVC(kernel='poly', degree=3, C=1),
            'rbf': SVC(kernel='rbf', gamma='scale', C=1),
            'sigmoid': SVC(kernel='sigmoid', gamma='scale', C=1)
        }
        
        plt.figure(figsize=(20, 5))
        
        for i, (kernel_name, model) in enumerate(kernels.items(), 1):
            plt.subplot(1, 4, i)
            
            # 모델 훈련
            model.fit(X, y)
            
            # 결정 경계 시각화
            h = 0.01
            x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
            y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
            xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                                np.arange(y_min, y_max, h))
            
            Z = model.decision_function(np.c_[xx.ravel(), yy.ravel()])
            Z = Z.reshape(xx.shape)
            
            # 배경 색칠
            plt.contourf(xx, yy, Z, levels=20, alpha=0.3, cmap=plt.cm.RdYlBu)
            plt.contour(xx, yy, Z, levels=[0], colors='black', linestyles='-', linewidths=2)
            
            # 데이터 포인트
            colors = ['red', 'blue']
            for j, color in enumerate(colors):
                mask = y == j
                plt.scatter(X[mask, 0], X[mask, 1], c=color, label=f'클래스 {j}', alpha=0.8)
            
            # 서포트 벡터 표시
            support_vectors = X[model.support_]
            plt.scatter(support_vectors[:, 0], support_vectors[:, 1], 
                       s=80, facecolors='none', edgecolors='green', linewidth=2)
            
            accuracy = model.score(X, y)
            plt.title(f'{kernel_name.upper()} 커널\n정확도: {accuracy:.3f}')
            plt.xlabel('특성 1')
            plt.ylabel('특성 2')
            
            if i == 1:
                plt.legend()
        
        plt.tight_layout()
        plt.show()
        
        print("\n📊 커널 함수별 성능:")
        for kernel_name, model in kernels.items():
            accuracy = model.score(X, y)
            n_support = len(model.support_)
            print(f"  - {kernel_name:10}: 정확도 {accuracy:.3f}, 서포트벡터 {n_support}개")
            
        print("\n💡 커널 함수 특징:")
        print("  • Linear: 선형 분리 가능한 문제에 적합, 해석이 용이")
        print("  • Polynomial: 특성 간 상호작용을 모델링, 차수 조절 필요")
        print("  • RBF(가우시안): 가장 일반적, 비선형 경계 생성 우수")
        print("  • Sigmoid: 신경망과 유사, 특정 문제에서 효과적")
        
    def parameter_tuning_demo(self):
        """매개변수 튜닝 시연"""
        print("\n" + "=" * 60)
        print("⚙️ SVM 매개변수 튜닝")
        print("=" * 60)
        
        # 유명한 데이터셋 로드
        iris = datasets.load_iris()
        X, y = iris.data, iris.target
        
        # 이진 분류를 위해 두 클래스만 선택
        mask = y != 2
        X, y = X[mask], y[mask]
        
        # 훈련/테스트 분할
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        # 특성 스케일링
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # C 매개변수 효과 분석
        C_values = [0.01, 0.1, 1, 10, 100]
        results = {'C': [], 'train_acc': [], 'test_acc': [], 'n_support': []}
        
        plt.figure(figsize=(15, 5))
        
        # C 값에 따른 성능 변화
        plt.subplot(1, 2, 1)
        for C in C_values:
            model = SVC(kernel='rbf', C=C, random_state=42)
            model.fit(X_train_scaled, y_train)
            
            train_acc = model.score(X_train_scaled, y_train)
            test_acc = model.score(X_test_scaled, y_test)
            n_support = len(model.support_)
            
            results['C'].append(C)
            results['train_acc'].append(train_acc)
            results['test_acc'].append(test_acc)
            results['n_support'].append(n_support)
        
        plt.semilogx(results['C'], results['train_acc'], 'o-', label='훈련 정확도', linewidth=2)
        plt.semilogx(results['C'], results['test_acc'], 's-', label='테스트 정확도', linewidth=2)
        plt.xlabel('C (규제 매개변수)')
        plt.ylabel('정확도')
        plt.title('C 값에 따른 성능 변화')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 서포트 벡터 개수 변화
        plt.subplot(1, 2, 2)
        plt.semilogx(results['C'], results['n_support'], 'ro-', linewidth=2, markersize=8)
        plt.xlabel('C (규제 매개변수)')
        plt.ylabel('서포트 벡터 개수')
        plt.title('C 값에 따른 서포트 벡터 개수')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # 격자 탐색으로 최적 매개변수 찾기
        print("\n🔍 격자 탐색으로 최적 매개변수 탐색:")
        
        param_grid = {
            'C': [0.1, 1, 10, 100],
            'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],
            'kernel': ['rbf', 'poly', 'sigmoid']
        }
        
        grid_search = GridSearchCV(
            SVC(random_state=42), 
            param_grid, 
            cv=5, 
            scoring='accuracy',
            n_jobs=-1
        )
        
        grid_search.fit(X_train_scaled, y_train)
        
        print(f"  최적 매개변수: {grid_search.best_params_}")
        print(f"  최적 교차검증 점수: {grid_search.best_score_:.4f}")
        
        # 최적 모델로 최종 평가
        best_model = grid_search.best_estimator_
        test_accuracy = best_model.score(X_test_scaled, y_test)
        print(f"  테스트 정확도: {test_accuracy:.4f}")
        
        self.models['best_svm'] = best_model
        
    def svm_regression_demo(self):
        """SVM 회귀(SVR) 시연"""
        print("\n" + "=" * 60)
        print("📈 SVM 회귀(Support Vector Regression)")
        print("=" * 60)
        
        # 비선형 회귀 데이터 생성
        np.random.seed(42)
        X = np.linspace(0, 4, 100).reshape(-1, 1)
        y = np.sin(2 * X).ravel() + np.random.normal(0, 0.1, X.shape[0])
        
        # 훈련/테스트 분할
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )
        
        # 다양한 SVR 모델 비교
        models = {
            'Linear SVR': SVR(kernel='linear', C=1.0),
            'RBF SVR (γ=0.1)': SVR(kernel='rbf', gamma=0.1, C=1.0),
            'RBF SVR (γ=1.0)': SVR(kernel='rbf', gamma=1.0, C=1.0),
            'Polynomial SVR': SVR(kernel='poly', degree=3, C=1.0)
        }
        
        plt.figure(figsize=(20, 5))
        
        for i, (name, model) in enumerate(models.items(), 1):
            plt.subplot(1, 4, i)
            
            # 모델 훈련
            model.fit(X_train, y_train)
            
            # 예측
            y_pred_train = model.predict(X_train)
            y_pred_test = model.predict(X_test)
            
            # 성능 계산
            train_r2 = r2_score(y_train, y_pred_train)
            test_r2 = r2_score(y_test, y_pred_test)
            
            # 시각화를 위한 조밀한 그리드
            X_plot = np.linspace(0, 4, 200).reshape(-1, 1)
            y_pred_plot = model.predict(X_plot)
            
            # 그래프 그리기
            plt.scatter(X_train, y_train, alpha=0.6, label='훈련 데이터')
            plt.scatter(X_test, y_test, alpha=0.6, color='red', label='테스트 데이터')
            plt.plot(X_plot, y_pred_plot, color='green', linewidth=2, label='SVR 예측')
            
            # 서포트 벡터 표시
            support_vectors_X = X_train[model.support_]
            support_vectors_y = y_train[model.support_]
            plt.scatter(support_vectors_X, support_vectors_y, 
                       s=100, facecolors='none', edgecolors='black', 
                       linewidth=2, label='서포트 벡터')
            
            plt.title(f'{name}\nR² = {test_r2:.3f}')
            plt.xlabel('X')
            plt.ylabel('y')
            if i == 1:
                plt.legend()
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        print("\n📊 SVR 모델 성능 비교:")
        for name, model in models.items():
            model.fit(X_train, y_train)
            train_r2 = r2_score(y_train, model.predict(X_train))
            test_r2 = r2_score(y_test, model.predict(X_test))
            n_support = len(model.support_)
            print(f"  {name:15}: 테스트 R² = {test_r2:.4f}, 서포트벡터 {n_support:2d}개")
            
    def real_world_example(self):
        """실제 문제 적용 예시 - 와인 품질 분류"""
        print("\n" + "=" * 60)
        print("🍷 실제 문제 적용: 와인 품질 분류")
        print("=" * 60)
        
        # 와인 데이터셋 생성 (실제 특성들을 모방)
        np.random.seed(42)
        n_samples = 1000
        
        # 특성들: 알코올도, 산도, 잔당, 황 화합물, 밀도 등
        features = {
            'alcohol': np.random.normal(10.5, 1.2, n_samples),
            'acidity': np.random.normal(3.3, 0.6, n_samples),
            'sugar': np.random.normal(2.5, 1.8, n_samples),
            'sulfur': np.random.normal(46, 32, n_samples),
            'density': np.random.normal(0.996, 0.003, n_samples)
        }
        
        # 품질 점수 생성 (복잡한 비선형 관계)
        quality_score = (
            0.3 * features['alcohol'] +
            -0.2 * features['acidity'] +
            0.1 * features['sugar'] +
            -0.05 * features['sulfur'] +
            -50 * features['density'] +
            0.02 * features['alcohol'] * features['acidity'] +
            np.random.normal(0, 0.5, n_samples)
        )
        
        # 품질을 3단계로 분류 (낮음, 중간, 높음)
        quality_labels = pd.cut(quality_score, bins=3, labels=['낮음', '중간', '높음'])
        
        # 데이터프레임 생성
        wine_data = pd.DataFrame(features)
        wine_data['quality'] = quality_labels
        
        print("📊 와인 데이터셋 정보:")
        print(f"  - 샘플 수: {len(wine_data)}")
        print(f"  - 특성 수: {len(features)}")
        print(f"  - 품질 분포:")
        print(wine_data['quality'].value_counts().to_string())
        
        # 특성과 타겟 분리
        X = wine_data.drop('quality', axis=1).values
        le = LabelEncoder()
        y = le.fit_transform(wine_data['quality'])
        
        # 훈련/테스트 분할
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # 특성 스케일링
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 다양한 SVM 모델 비교
        svm_models = {
            'Linear SVM': SVC(kernel='linear', C=1.0, random_state=42),
            'RBF SVM': SVC(kernel='rbf', C=1.0, random_state=42),
            'Poly SVM': SVC(kernel='poly', degree=3, C=1.0, random_state=42)
        }
        
        # 모델 성능 비교
        results = []
        for name, model in svm_models.items():
            # 교차검증
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
            
            # 모델 훈련 및 예측
            model.fit(X_train_scaled, y_train)
            train_acc = model.score(X_train_scaled, y_train)
            test_acc = model.score(X_test_scaled, y_test)
            
            results.append({
                '모델': name,
                '교차검증 평균': f"{cv_scores.mean():.4f}",
                '교차검증 표준편차': f"{cv_scores.std():.4f}",
                '훈련 정확도': f"{train_acc:.4f}",
                '테스트 정확도': f"{test_acc:.4f}",
                '서포트벡터 수': len(model.support_)
            })
        
        # 결과 표시
        results_df = pd.DataFrame(results)
        print("\n🎯 모델 성능 비교:")
        print(results_df.to_string(index=False))
        
        # 최적 모델로 상세 분석
        best_model = svm_models['RBF SVM']
        y_pred = best_model.predict(X_test_scaled)
        
        print(f"\n📋 RBF SVM 상세 분석:")
        print("\n분류 리포트:")
        target_names = le.classes_
        print(classification_report(y_test, y_pred, target_names=target_names))
        
        # 혼동 행렬 시각화
        plt.figure(figsize=(10, 4))
        
        plt.subplot(1, 2, 1)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=target_names, yticklabels=target_names)
        plt.title('혼동 행렬')
        plt.xlabel('예측 레이블')
        plt.ylabel('실제 레이블')
        
        # 특성 중요도 (선형 SVM의 계수를 통해)
        plt.subplot(1, 2, 2)
        linear_model = svm_models['Linear SVM']
        feature_names = list(features.keys())
        coef_mean = np.abs(linear_model.coef_).mean(axis=0)
        
        plt.barh(feature_names, coef_mean)
        plt.xlabel('절댓값 계수 (중요도)')
        plt.title('특성 중요도 (Linear SVM)')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
    def advanced_svm_concepts(self):
        """고급 SVM 개념들"""
        print("\n" + "=" * 60)
        print("🎓 고급 SVM 개념들")
        print("=" * 60)
        
        print("1. 다중 클래스 분류 전략:")
        print("   • One-vs-One (OvO): n*(n-1)/2 개의 이진 분류기")
        print("   • One-vs-Rest (OvR): n 개의 이진 분류기")
        print("   • Scikit-learn 기본값: OvO (정확도 높음, 속도 느림)")
        
        print("\n2. 확률 추정:")
        print("   • SVM은 본래 확률을 제공하지 않음")
        print("   • Platt scaling으로 확률 근사 (probability=True)")
        print("   • 계산 비용 증가, 교차검증 필요")
        
        print("\n3. 대용량 데이터 처리:")
        print("   • SGDClassifier with hinge loss (선형 SVM 근사)")
        print("   • 온라인 학습 가능")
        print("   • 메모리 효율적")
        
        print("\n4. SVM의 장단점:")
        print("   장점:")
        print("     - 고차원 데이터에서 효과적")
        print("     - 메모리 효율적 (서포트 벡터만 저장)")
        print("     - 커널 트릭으로 비선형 문제 해결")
        print("     - 과적합에 상대적으로 강함")
        print("   단점:")
        print("     - 큰 데이터셋에서 느림")
        print("     - 노이즈에 민감")
        print("     - 확률 추정 직접 제공 안 함")
        print("     - 매개변수 튜닝 필요")
        
        # SGD를 이용한 대용량 데이터 처리 시연
        print("\n🚀 SGD를 이용한 선형 SVM 근사:")
        from sklearn.linear_model import SGDClassifier
        
        # 큰 데이터셋 생성
        X_large, y_large = datasets.make_classification(
            n_samples=10000, n_features=20, n_classes=2, random_state=42
        )
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_large, y_large, test_size=0.2, random_state=42
        )
        
        # 스케일링
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        import time
        
        # SVM vs SGD 비교
        models_comparison = {
            'LinearSVC': SVC(kernel='linear', C=1.0),
            'SGD (Hinge Loss)': SGDClassifier(loss='hinge', random_state=42)
        }
        
        for name, model in models_comparison.items():
            start_time = time.time()
            model.fit(X_train_scaled, y_train)
            train_time = time.time() - start_time
            
            accuracy = model.score(X_test_scaled, y_test)
            
            print(f"  {name:15}: 정확도 {accuracy:.4f}, 훈련시간 {train_time:.4f}초")
            
    def practical_tips(self):
        """실전 활용 팁"""
        print("\n" + "=" * 60)
        print("💡 SVM 실전 활용 팁")
        print("=" * 60)
        
        print("1. 데이터 전처리:")
        print("   • 반드시 특성 스케일링 필요 (StandardScaler)")
        print("   • 이상치 제거 고려")
        print("   • 범주형 변수는 원-핫 인코딩")
        
        print("\n2. 커널 선택 가이드:")
        print("   • 선형 분리 가능 → Linear kernel")
        print("   • 비선형, 적은 특성 → RBF kernel")
        print("   • 텍스트/희소 데이터 → Linear kernel")
        print("   • 이미지 데이터 → RBF 또는 Polynomial")
        
        print("\n3. 매개변수 튜닝:")
        print("   • C: 작을수록 단순한 모델 (과소적합 위험)")
        print("   • gamma: 클수록 복잡한 경계 (과적합 위험)")
        print("   • 격자탐색 + 교차검증 활용")
        print("   • 로그 스케일로 탐색 (0.001, 0.01, 0.1, 1, 10, 100)")
        
        print("\n4. 성능 최적화:")
        print("   • 큰 데이터: SGDClassifier 고려")
        print("   • 다중클래스: decision_function_shape='ovr' 시도")
        print("   • 메모리 부족: partial_fit 지원 알고리즘 사용")
        
        print("\n5. 문제 해결:")
        print("   • 느린 훈련: 데이터 샘플링, 특성 선택")
        print("   • 낮은 성능: 특성 공학, 다른 알고리즘 시도")
        print("   • 과적합: C 감소, 더 많은 데이터")
        print("   • 과소적합: C 증가, 더 복잡한 커널")

def main():
    """메인 실행 함수"""
    print("🎯 머신러닝 중급 과정 - Week 1: 서포트 벡터 머신(SVM)")
    print("=" * 80)
    
    svm_tutorial = SVMTutorial()
    
    try:
        # 1. SVM 기본 개념 설명
        svm_tutorial.demonstrate_svm_concept()
        
        # 2. 커널 함수 탐색
        svm_tutorial.explore_kernel_functions()
        
        # 3. 매개변수 튜닝
        svm_tutorial.parameter_tuning_demo()
        
        # 4. SVM 회귀
        svm_tutorial.svm_regression_demo()
        
        # 5. 실제 문제 적용
        svm_tutorial.real_world_example()
        
        # 6. 고급 개념
        svm_tutorial.advanced_svm_concepts()
        
        # 7. 실전 팁
        svm_tutorial.practical_tips()
        
    except Exception as e:
        print(f"❌ 오류가 발생했습니다: {str(e)}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("🎉 SVM 학습이 완료되었습니다!")
    print("다음 주제: Week 2 - 나이브 베이즈 (Naive Bayes)")
    print("=" * 80)

if __name__ == "__main__":
    main()