"""
Day 25: SVM의 수학적 배경 (SVM Mathematical Background) 구현

Support Vector Machine의 완전한 수학적 이론부터 실제 구현까지
마진 최대화, 쌍대 최적화, 커널 트릭, SMO 알고리즘을 모두 다룹니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize, Bounds, LinearConstraint
from sklearn.datasets import make_classification, make_circles, make_moons
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from itertools import combinations
import warnings
warnings.filterwarnings('ignore')

class SVMFromScratch:
    """처음부터 구현한 SVM (이론 이해용)"""
    
    def __init__(self, C=1.0, kernel='linear', gamma=1.0, degree=3, coef0=1.0, tol=1e-6):
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.tol = tol
        
        # 훈련 후 설정되는 속성들
        self.alpha = None
        self.b = None
        self.X_train = None
        self.y_train = None
        self.support_vectors = None
        self.support_vector_labels = None
        self.support_vector_alpha = None
        
    def _kernel_function(self, X1, X2):
        """커널 함수 계산"""
        if self.kernel == 'linear':
            return np.dot(X1, X2.T)
        elif self.kernel == 'poly':
            return (self.gamma * np.dot(X1, X2.T) + self.coef0) ** self.degree
        elif self.kernel == 'rbf':
            # ||x - x'||² = ||x||² + ||x'||² - 2x·x'
            X1_norm = np.sum(X1**2, axis=1, keepdims=True)
            X2_norm = np.sum(X2**2, axis=1)
            distances = X1_norm + X2_norm - 2 * np.dot(X1, X2.T)
            return np.exp(-self.gamma * distances)
        elif self.kernel == 'sigmoid':
            return np.tanh(self.gamma * np.dot(X1, X2.T) + self.coef0)
        else:
            raise ValueError(f"Unknown kernel: {self.kernel}")
    
    def fit(self, X, y):
        """SVM 훈련 (이차계획법으로 해결)"""
        n_samples, n_features = X.shape
        
        # 레이블을 -1, +1로 변환
        y = np.where(y <= 0, -1, 1)
        
        self.X_train = X
        self.y_train = y
        
        # 커널 행렬 계산
        K = self._kernel_function(X, X)
        
        print(f"SVM 훈련 시작: {n_samples}개 샘플, {n_features}개 특성")
        print(f"하이퍼파라미터: C={self.C}, kernel={self.kernel}")
        
        # 쌍대 문제 설정
        # min (1/2) α^T Q α - 1^T α
        # s.t. y^T α = 0, 0 ≤ α ≤ C
        
        # Q 행렬: Q_ij = y_i y_j K(x_i, x_j)
        Q = np.outer(y, y) * K
        
        # scipy.optimize를 이용한 이차계획법
        def objective(alpha):
            return 0.5 * np.dot(alpha, np.dot(Q, alpha)) - np.sum(alpha)
        
        def objective_grad(alpha):
            return np.dot(Q, alpha) - 1
        
        # 제약조건
        # 등식 제약: y^T α = 0
        eq_constraint = LinearConstraint(y.reshape(1, -1), 0, 0)
        
        # 경계 제약: 0 ≤ α ≤ C
        bounds = Bounds(0, self.C)
        
        # 초기값
        alpha0 = np.zeros(n_samples)
        
        # 최적화 실행
        result = minimize(objective, alpha0, 
                         method='trust-constr',
                         jac=objective_grad,
                         constraints=[eq_constraint],
                         bounds=bounds,
                         options={'verbose': 0})
        
        if not result.success:
            print(f"최적화 실패: {result.message}")
            return self
        
        self.alpha = result.x
        
        # 서포트 벡터 찾기
        sv_indices = np.where(self.alpha > self.tol)[0]
        self.support_vectors = X[sv_indices]
        self.support_vector_labels = y[sv_indices]
        self.support_vector_alpha = self.alpha[sv_indices]
        
        print(f"서포트 벡터 수: {len(sv_indices)} / {n_samples} ({len(sv_indices)/n_samples*100:.1f}%)")
        
        # 편향 b 계산
        # 마진 서포트 벡터들 이용 (0 < α < C)
        margin_sv = np.where((self.alpha > self.tol) & (self.alpha < self.C - self.tol))[0]
        
        if len(margin_sv) > 0:
            b_values = []
            for i in margin_sv:
                b_i = y[i] - np.sum(self.alpha * y * K[i, :])
                b_values.append(b_i)
            self.b = np.mean(b_values)
        else:
            # 마진 서포트 벡터가 없는 경우 (모든 α가 C)
            self.b = 0
            print("마진 서포트 벡터 없음. b=0으로 설정")
        
        print(f"편향: b = {self.b:.6f}")
        print(f"목적함수 값: {result.fun:.6f}")
        
        return self
    
    def decision_function(self, X):
        """결정 함수 f(x) = Σ α_i y_i K(x_i, x) + b"""
        if self.alpha is None:
            raise ValueError("모델이 훈련되지 않았습니다.")
        
        # 서포트 벡터들과의 커널 계산
        K = self._kernel_function(X, self.X_train)
        
        # f(x) 계산 (모든 훈련 샘플 사용)
        decision = np.dot(K, self.alpha * self.y_train) + self.b
        
        return decision
    
    def predict(self, X):
        """예측"""
        return np.where(self.decision_function(X) >= 0, 1, -1)
    
    def score(self, X, y):
        """정확도 계산"""
        y = np.where(y <= 0, -1, 1)
        predictions = self.predict(X)
        return np.mean(predictions == y)

class SimpleSMO:
    """단순한 SMO (Sequential Minimal Optimization) 구현"""
    
    def __init__(self, C=1.0, kernel='rbf', gamma=1.0, tol=1e-6, max_passes=10):
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.tol = tol
        self.max_passes = max_passes
        
        # 훈련 데이터
        self.X = None
        self.y = None
        self.alpha = None
        self.b = None
        self.E = None  # 오차 캐시
        
    def _kernel(self, x1, x2):
        """커널 함수"""
        if self.kernel == 'linear':
            return np.dot(x1, x2)
        elif self.kernel == 'rbf':
            return np.exp(-self.gamma * np.linalg.norm(x1 - x2)**2)
        
    def _compute_error(self, k):
        """점 k에서의 예측 오차 E_k = f(x_k) - y_k"""
        fk = np.sum(self.alpha * self.y * np.array([self._kernel(self.X[i], self.X[k]) 
                                                   for i in range(len(self.X))])) + self.b
        return fk - self.y[k]
    
    def _take_step(self, i1, i2):
        """두 라그랑주 승수를 최적화"""
        if i1 == i2:
            return False
        
        alpha1, alpha2 = self.alpha[i1], self.alpha[i2]
        y1, y2 = self.y[i1], self.y[i2]
        E1, E2 = self.E[i1], self.E[i2]
        
        s = y1 * y2
        
        # 경계 계산
        if y1 != y2:
            L = max(0, alpha2 - alpha1)
            H = min(self.C, self.C + alpha2 - alpha1)
        else:
            L = max(0, alpha1 + alpha2 - self.C)
            H = min(self.C, alpha1 + alpha2)
        
        if L == H:
            return False
        
        # η (eta) 계산
        k11 = self._kernel(self.X[i1], self.X[i1])
        k12 = self._kernel(self.X[i1], self.X[i2])
        k22 = self._kernel(self.X[i2], self.X[i2])
        eta = k11 + k22 - 2 * k12
        
        if eta > 0:
            # 2차 도함수가 양수인 경우
            a2 = alpha2 + y2 * (E1 - E2) / eta
            if a2 < L:
                a2 = L
            elif a2 > H:
                a2 = H
        else:
            # η <= 0인 경우 (드문 경우)
            return False
        
        if abs(a2 - alpha2) < self.tol * (a2 + alpha2 + self.tol):
            return False
        
        # a1 계산
        a1 = alpha1 + s * (alpha2 - a2)
        
        # 편향 업데이트
        b1 = E1 + y1 * (a1 - alpha1) * k11 + y2 * (a2 - alpha2) * k12 + self.b
        b2 = E2 + y1 * (a1 - alpha1) * k12 + y2 * (a2 - alpha2) * k22 + self.b
        
        if 0 < a1 < self.C:
            self.b = b1
        elif 0 < a2 < self.C:
            self.b = b2
        else:
            self.b = (b1 + b2) / 2
        
        # α 업데이트
        self.alpha[i1], self.alpha[i2] = a1, a2
        
        # 오차 캐시 업데이트
        for i in range(len(self.X)):
            if 0 < self.alpha[i] < self.C:
                self.E[i] = self._compute_error(i)
            else:
                self.E[i] = 0
        
        return True
    
    def _examine_example(self, i2):
        """예제 i2 검사"""
        y2 = self.y[i2]
        alpha2 = self.alpha[i2]
        E2 = self.E[i2]
        r2 = E2 * y2
        
        # KKT 조건 위반 확인
        if (r2 < -self.tol and alpha2 < self.C) or (r2 > self.tol and alpha2 > 0):
            # 두 번째 변수 선택을 위한 휴리스틱
            non_bound = [i for i in range(len(self.alpha)) if 0 < self.alpha[i] < self.C]
            
            if len(non_bound) > 1:
                # |E1 - E2|가 최대인 것 선택
                if E2 > 0:
                    i1 = min(non_bound, key=lambda i: self.E[i])
                else:
                    i1 = max(non_bound, key=lambda i: self.E[i])
                if self._take_step(i1, i2):
                    return True
            
            # 랜덤하게 시도
            import random
            for i1 in random.sample(non_bound, len(non_bound)):
                if self._take_step(i1, i2):
                    return True
            
            # 모든 예제에 대해 시도
            for i1 in random.sample(range(len(self.alpha)), len(self.alpha)):
                if self._take_step(i1, i2):
                    return True
        
        return False
    
    def fit(self, X, y):
        """SMO 알고리즘으로 SVM 훈련"""
        n_samples = len(X)
        
        # 초기화
        self.X = X
        self.y = np.where(y <= 0, -1, 1)
        self.alpha = np.zeros(n_samples)
        self.b = 0
        self.E = np.zeros(n_samples)
        
        print(f"SMO 알고리즘 시작: {n_samples}개 샘플")
        
        passes = 0
        while passes < self.max_passes:
            num_changed_alphas = 0
            
            for i in range(n_samples):
                if self._examine_example(i):
                    num_changed_alphas += 1
            
            if num_changed_alphas == 0:
                passes += 1
            else:
                passes = 0
            
            print(f"Pass {passes}: {num_changed_alphas} alphas changed")
        
        # 서포트 벡터 수 출력
        n_sv = np.sum(self.alpha > self.tol)
        print(f"SMO 완료: {n_sv}개 서포트 벡터")
        
        return self
    
    def predict(self, X):
        """예측"""
        predictions = []
        for x in X:
            result = np.sum(self.alpha * self.y * np.array([self._kernel(self.X[i], x) 
                                                          for i in range(len(self.X))])) + self.b
            predictions.append(1 if result >= 0 else -1)
        return np.array(predictions)

class KernelAnalysis:
    """커널 함수 분석 및 시각화"""
    
    def __init__(self):
        pass
    
    def compare_kernels(self, X, y):
        """여러 커널 함수 비교"""
        kernels = {
            'linear': {'kernel': 'linear'},
            'poly_2': {'kernel': 'poly', 'degree': 2, 'gamma': 1.0},
            'poly_3': {'kernel': 'poly', 'degree': 3, 'gamma': 1.0},
            'rbf_0.1': {'kernel': 'rbf', 'gamma': 0.1},
            'rbf_1.0': {'kernel': 'rbf', 'gamma': 1.0},
            'rbf_10': {'kernel': 'rbf', 'gamma': 10.0}
        }
        
        results = {}
        
        print("커널 함수 비교 분석")
        print("=" * 50)
        
        for name, params in kernels.items():
            print(f"\\n{name} 커널 테스트...")
            
            # SVM 훈련
            svm = SVMFromScratch(C=1.0, **params)
            svm.fit(X, y)
            
            # 성능 평가
            train_acc = svm.score(X, y)
            n_sv = len(svm.support_vectors)
            
            results[name] = {
                'svm': svm,
                'train_accuracy': train_acc,
                'n_support_vectors': n_sv,
                'support_vector_ratio': n_sv / len(X)
            }
            
            print(f"훈련 정확도: {train_acc:.3f}")
            print(f"서포트 벡터: {n_sv}개 ({n_sv/len(X)*100:.1f}%)")
        
        return results
    
    def visualize_kernel_effects(self, results, X, y):
        """커널 효과 시각화"""
        n_kernels = len(results)
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.ravel()
        
        for i, (name, result) in enumerate(results.items()):
            ax = axes[i]
            svm = result['svm']
            
            # 결정 경계 그리기
            h = 0.02
            x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
            y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
            xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                                np.arange(y_min, y_max, h))
            
            Z = svm.decision_function(np.c_[xx.ravel(), yy.ravel()])
            Z = Z.reshape(xx.shape)
            
            # 등고선 그리기
            ax.contourf(xx, yy, Z, levels=50, alpha=0.3, cmap='RdYlBu')
            ax.contour(xx, yy, Z, levels=[0], colors='black', linewidths=2, linestyles='--')
            
            # 데이터 점들
            scatter = ax.scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', edgecolors='black')
            
            # 서포트 벡터 강조
            if len(svm.support_vectors) > 0:
                ax.scatter(svm.support_vectors[:, 0], svm.support_vectors[:, 1], 
                          s=100, facecolors='none', edgecolors='red', linewidths=2)
            
            ax.set_title(f'{name}\\nAcc: {result[\"train_accuracy\"]:.3f}, SV: {result[\"n_support_vectors\"]}')
            ax.set_xlabel('Feature 1')
            ax.set_ylabel('Feature 2')
        
        plt.tight_layout()
        return fig
    
    def kernel_matrix_analysis(self, X, kernel_params_list):
        """커널 행렬 분석"""
        fig, axes = plt.subplots(1, len(kernel_params_list), figsize=(5*len(kernel_params_list), 4))
        
        if len(kernel_params_list) == 1:
            axes = [axes]
        
        for i, (name, params) in enumerate(kernel_params_list):
            # 임시 SVM 객체로 커널 계산
            temp_svm = SVMFromScratch(**params)
            K = temp_svm._kernel_function(X, X)
            
            im = axes[i].imshow(K, cmap='viridis')
            axes[i].set_title(f'{name} Kernel Matrix')
            axes[i].set_xlabel('Sample Index')
            axes[i].set_ylabel('Sample Index')
            plt.colorbar(im, ax=axes[i])
        
        plt.tight_layout()
        return fig

class SVMComparison:
    """다양한 SVM 구현 비교"""
    
    def __init__(self):
        self.results = {}
    
    def compare_implementations(self, X, y):
        """여러 SVM 구현 비교"""
        
        implementations = {
            'Custom_QP': SVMFromScratch(C=1.0, kernel='rbf', gamma=1.0),
            'Sklearn_SVM': SVC(C=1.0, kernel='rbf', gamma=1.0)
        }
        
        print("SVM 구현 비교")
        print("=" * 40)
        
        for name, svm in implementations.items():
            print(f"\\n{name} 테스트...")
            
            import time
            start_time = time.time()
            svm.fit(X, y)
            fit_time = time.time() - start_time
            
            start_time = time.time()
            pred = svm.predict(X)
            pred_time = time.time() - start_time
            
            accuracy = np.mean(pred == np.where(y <= 0, -1, 1))
            
            if hasattr(svm, 'support_vectors'):
                if hasattr(svm.support_vectors, '__len__'):
                    n_sv = len(svm.support_vectors)
                else:
                    n_sv = svm.support_vectors.shape[0]
            else:
                n_sv = "N/A"
            
            self.results[name] = {
                'svm': svm,
                'fit_time': fit_time,
                'pred_time': pred_time,
                'accuracy': accuracy,
                'n_support_vectors': n_sv
            }
            
            print(f"훈련 시간: {fit_time:.4f}초")
            print(f"예측 시간: {pred_time:.4f}초")
            print(f"정확도: {accuracy:.3f}")
            print(f"서포트 벡터: {n_sv}개")
        
        return self.results

def example_1_linear_separable():
    """예제 1: 선형 분리 가능한 데이터"""
    print("=" * 80)
    print("예제 1: 선형 분리 가능한 데이터에서의 SVM")
    print("=" * 80)
    
    # 선형 분리 가능한 데이터 생성
    np.random.seed(42)
    X, y = make_classification(n_samples=100, n_features=2, n_redundant=0, 
                              n_informative=2, n_clusters_per_class=1,
                              random_state=42)
    
    # 데이터 스케일링
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    print(f"데이터 크기: {X.shape}")
    print(f"클래스 분포: {np.bincount(y)}")
    
    # 선형 커널 SVM 훈련
    svm = SVMFromScratch(C=1.0, kernel='linear')
    svm.fit(X, y)
    
    # 결과 분석
    print(f"\\n결과 분석:")
    print(f"서포트 벡터 수: {len(svm.support_vectors)}")
    print(f"마진: {1.0 / np.linalg.norm([1, 1]):.4f}")  # 근사값
    
    # 시각화
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 원본 데이터
    ax1.scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', edgecolors='black')
    ax1.set_title('원본 데이터')
    ax1.set_xlabel('Feature 1')
    ax1.set_ylabel('Feature 2')
    
    # SVM 결정 경계
    h = 0.02
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    Z = svm.decision_function(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    ax2.contourf(xx, yy, Z, levels=50, alpha=0.3, cmap='RdYlBu')
    ax2.contour(xx, yy, Z, levels=[-1, 0, 1], colors=['red', 'black', 'red'], 
               linewidths=[1, 2, 1], linestyles=['--', '-', '--'])
    ax2.scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', edgecolors='black')
    ax2.scatter(svm.support_vectors[:, 0], svm.support_vectors[:, 1], 
               s=100, facecolors='none', edgecolors='red', linewidths=2)
    ax2.set_title('SVM 결정 경계와 서포트 벡터')
    ax2.set_xlabel('Feature 1')
    ax2.set_ylabel('Feature 2')
    
    plt.tight_layout()
    plt.show()
    
    return svm, X, y

def example_2_nonlinear_data():
    """예제 2: 비선형 데이터"""
    print("\\n" + "=" * 80)
    print("예제 2: 비선형 데이터에서의 커널 SVM")
    print("=" * 80)
    
    # 비선형 데이터 생성
    np.random.seed(42)
    X, y = make_circles(n_samples=200, factor=0.5, noise=0.1, random_state=42)
    
    print(f"데이터 크기: {X.shape}")
    print(f"클래스 분포: {np.bincount(y)}")
    
    # 커널 분석
    analyzer = KernelAnalysis()
    results = analyzer.compare_kernels(X, y)
    
    # 시각화
    fig = analyzer.visualize_kernel_effects(results, X, y)
    plt.show()
    
    # 성능 비교 표
    print("\\n커널별 성능 비교:")
    print("-" * 60)
    print(f"{'커널':<15} {'정확도':<8} {'서포트 벡터':<12} {'비율':<8}")
    print("-" * 60)
    
    for name, result in results.items():
        acc = result['train_accuracy']
        n_sv = result['n_support_vectors']
        ratio = result['support_vector_ratio']
        print(f"{name:<15} {acc:<8.3f} {n_sv:<12} {ratio:<8.3f}")
    
    return results

def example_3_soft_margin():
    """예제 3: 소프트 마진 SVM"""
    print("\\n" + "=" * 80)
    print("예제 3: 소프트 마진 SVM (C 매개변수 영향)")
    print("=" * 80)
    
    # 노이즈가 있는 데이터 생성
    np.random.seed(42)
    X, y = make_classification(n_samples=200, n_features=2, n_redundant=0, 
                              n_informative=2, n_clusters_per_class=1,
                              flip_y=0.1, random_state=42)  # 10% 레이블 노이즈
    
    X = StandardScaler().fit_transform(X)
    
    # 다양한 C 값으로 SVM 훈련
    C_values = [0.1, 1.0, 10.0, 100.0]
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.ravel()
    
    results = {}
    
    for i, C in enumerate(C_values):
        print(f"\\nC = {C} 테스트...")
        
        svm = SVMFromScratch(C=C, kernel='rbf', gamma=1.0)
        svm.fit(X, y)
        
        accuracy = svm.score(X, y)
        n_sv = len(svm.support_vectors)
        
        results[C] = {
            'accuracy': accuracy,
            'n_support_vectors': n_sv,
            'support_vector_ratio': n_sv / len(X)
        }
        
        print(f"정확도: {accuracy:.3f}")
        print(f"서포트 벡터: {n_sv}개 ({n_sv/len(X)*100:.1f}%)")
        
        # 시각화
        ax = axes[i]
        
        h = 0.02
        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                             np.arange(y_min, y_max, h))
        
        Z = svm.decision_function(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)
        
        ax.contourf(xx, yy, Z, levels=50, alpha=0.3, cmap='RdYlBu')
        ax.contour(xx, yy, Z, levels=[0], colors='black', linewidths=2, linestyles='--')
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', edgecolors='black')
        ax.scatter(svm.support_vectors[:, 0], svm.support_vectors[:, 1], 
                  s=100, facecolors='none', edgecolors='red', linewidths=2)
        
        ax.set_title(f'C = {C}\\nAcc: {accuracy:.3f}, SV: {n_sv}')
        ax.set_xlabel('Feature 1')
        ax.set_ylabel('Feature 2')
    
    plt.tight_layout()
    plt.show()
    
    # C의 영향 분석
    print("\\nC 매개변수의 영향 분석:")
    print("-" * 50)
    print("C 값이 클수록:")
    print("- 더 많은 훈련 오류 방지 (하드 마진에 가까움)")
    print("- 더 복잡한 결정 경계")
    print("- 오버피팅 위험 증가")
    print("\\nC 값이 작을수록:")  
    print("- 더 부드러운 마진")
    print("- 더 단순한 결정 경계")
    print("- 언더피팅 위험 증가")
    
    return results

def example_4_smo_algorithm():
    """예제 4: SMO 알고리즘 데모"""
    print("\\n" + "=" * 80)
    print("예제 4: SMO (Sequential Minimal Optimization) 알고리즘")
    print("=" * 80)
    
    # 간단한 데이터 생성
    np.random.seed(42)
    X = np.random.randn(50, 2)
    y = np.where(X[:, 0] + X[:, 1] > 0, 1, -1)
    
    print(f"데이터 크기: {X.shape}")
    print(f"클래스 분포: {np.bincount(y == 1)}")
    
    # SMO 알고리즘으로 SVM 훈련
    print("\\nSMO 알고리즘으로 훈련...")
    smo = SimpleSMO(C=1.0, kernel='rbf', gamma=1.0, max_passes=20)
    smo.fit(X, y)
    
    # 예측 및 성능 평가
    predictions = smo.predict(X)
    accuracy = np.mean(predictions == y)
    
    print(f"\\nSMO 결과:")
    print(f"훈련 정확도: {accuracy:.3f}")
    print(f"라그랑주 승수 통계:")
    print(f"  - 평균: {np.mean(smo.alpha):.6f}")
    print(f"  - 최대: {np.max(smo.alpha):.6f}")
    print(f"  - 0이 아닌 개수: {np.sum(smo.alpha > 1e-6)}")
    print(f"편향: {smo.b:.6f}")
    
    # 시각화
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 라그랑주 승수 히스토그램
    ax1.hist(smo.alpha, bins=20, alpha=0.7, edgecolor='black')
    ax1.axvline(x=smo.C, color='red', linestyle='--', label=f'C = {smo.C}')
    ax1.set_xlabel('라그랑주 승수 α')
    ax1.set_ylabel('빈도')
    ax1.set_title('라그랑주 승수 분포')
    ax1.legend()
    
    # 결정 경계 (간단한 시각화)
    ax2.scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', edgecolors='black')
    
    # 서포트 벡터 표시
    sv_indices = smo.alpha > 1e-6
    if np.any(sv_indices):
        ax2.scatter(X[sv_indices, 0], X[sv_indices, 1], 
                   s=100, facecolors='none', edgecolors='red', linewidths=2)
    
    ax2.set_xlabel('Feature 1')
    ax2.set_ylabel('Feature 2')
    ax2.set_title('SMO 결과: 서포트 벡터')
    
    plt.tight_layout()
    plt.show()
    
    return smo

def example_5_hyperparameter_tuning():
    """예제 5: 하이퍼파라미터 튜닝"""
    print("\\n" + "=" * 80)
    print("예제 5: SVM 하이퍼파라미터 튜닝")
    print("=" * 80)
    
    # 복잡한 데이터 생성
    np.random.seed(42)
    X, y = make_moons(n_samples=200, noise=0.2, random_state=42)
    
    # 그리드 서치
    C_values = [0.1, 1.0, 10.0]
    gamma_values = [0.1, 1.0, 10.0]
    
    best_score = 0
    best_params = {}
    results_grid = []
    
    print("그리드 서치 진행...")
    print("-" * 40)
    
    for C in C_values:
        for gamma in gamma_values:
            print(f"C={C}, γ={gamma} 테스트...")
            
            # 간단한 train-test split (70-30)
            n_train = int(0.7 * len(X))
            indices = np.random.permutation(len(X))
            train_idx, test_idx = indices[:n_train], indices[n_train:]
            
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # SVM 훈련
            svm = SVMFromScratch(C=C, kernel='rbf', gamma=gamma)
            svm.fit(X_train, y_train)
            
            # 성능 평가
            train_score = svm.score(X_train, y_train)
            test_score = svm.score(X_test, y_test)
            n_sv = len(svm.support_vectors)
            
            results_grid.append({
                'C': C,
                'gamma': gamma,
                'train_score': train_score,
                'test_score': test_score,
                'n_support_vectors': n_sv
            })
            
            print(f"  훈련 정확도: {train_score:.3f}")
            print(f"  테스트 정확도: {test_score:.3f}")
            print(f"  서포트 벡터: {n_sv}개")
            
            if test_score > best_score:
                best_score = test_score
                best_params = {'C': C, 'gamma': gamma}
    
    print(f"\\n최고 성능:")
    print(f"최적 매개변수: C={best_params['C']}, γ={best_params['gamma']}")
    print(f"최고 테스트 정확도: {best_score:.3f}")
    
    # 결과 시각화
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 히트맵 형태로 결과 표시
    C_grid, gamma_grid = np.meshgrid(C_values, gamma_values)
    test_scores = np.array([r['test_score'] for r in results_grid]).reshape(len(gamma_values), len(C_values))
    n_svs = np.array([r['n_support_vectors'] for r in results_grid]).reshape(len(gamma_values), len(C_values))
    
    im1 = ax1.imshow(test_scores, cmap='viridis', aspect='auto')
    ax1.set_xticks(range(len(C_values)))
    ax1.set_yticks(range(len(gamma_values)))
    ax1.set_xticklabels(C_values)
    ax1.set_yticklabels(gamma_values)
    ax1.set_xlabel('C')
    ax1.set_ylabel('γ')
    ax1.set_title('테스트 정확도')
    
    # 수치 표시
    for i in range(len(gamma_values)):
        for j in range(len(C_values)):
            ax1.text(j, i, f'{test_scores[i, j]:.3f}', 
                    ha="center", va="center", color="white", fontweight="bold")
    
    plt.colorbar(im1, ax=ax1)
    
    im2 = ax2.imshow(n_svs, cmap='plasma', aspect='auto')
    ax2.set_xticks(range(len(C_values)))
    ax2.set_yticks(range(len(gamma_values)))
    ax2.set_xticklabels(C_values)
    ax2.set_yticklabels(gamma_values)
    ax2.set_xlabel('C')
    ax2.set_ylabel('γ')
    ax2.set_title('서포트 벡터 수')
    
    for i in range(len(gamma_values)):
        for j in range(len(C_values)):
            ax2.text(j, i, f'{n_svs[i, j]}', 
                    ha="center", va="center", color="white", fontweight="bold")
    
    plt.colorbar(im2, ax=ax2)
    plt.tight_layout()
    plt.show()
    
    return best_params, results_grid

def svm_theory_summary():
    """SVM 이론 요약"""
    print("\\n" + "=" * 80)
    print("SVM 수학적 배경 요약")
    print("=" * 80)
    
    summary = """
    📚 SVM의 핵심 수학적 개념:
    
    1. 마진 최대화:
       - 마진 = 1 / ||w||
       - 목적함수: min (1/2)||w||²
       
    2. 제약 조건:
       - 하드 마진: yᵢ(wᵀxᵢ + b) ≥ 1
       - 소프트 마진: yᵢ(wᵀxᵢ + b) ≥ 1 - ξᵢ
       
    3. 라그랑주 쌍대 문제:
       - min Σᵢⱼ αᵢαⱼyᵢyⱼK(xᵢ,xⱼ) - Σᵢ αᵢ
       - s.t. Σᵢ αᵢyᵢ = 0, 0 ≤ αᵢ ≤ C
       
    4. KKT 조건:
       - αᵢ = 0: 비서포트 벡터 (마진 밖)
       - 0 < αᵢ < C: 마진 서포트 벡터
       - αᵢ = C: 경계 서포트 벡터
       
    5. 커널 트릭:
       - K(xᵢ, xⱼ) = Φ(xᵢ)ᵀΦ(xⱼ)
       - 고차원 특성 공간에서의 선형 분리
       
    6. 결정 함수:
       - f(x) = Σᵢ αᵢyᵢK(xᵢ, x) + b
       - 예측: ŷ = sign(f(x))
    
    🔧 주요 하이퍼파라미터:
    - C: 정규화 매개변수 (마진 vs 오분류)
    - γ: RBF 커널의 폭 매개변수
    - kernel: linear, poly, rbf, sigmoid
    
    ⚡ 알고리즘:
    - 일반 QP 솔버: O(n³)
    - SMO: O(n²) ~ O(n³), 메모리 효율적
    """
    
    print(summary)

def main():
    """메인 실행 함수"""
    print("Day 25: SVM의 수학적 배경")
    print("Support Vector Machine의 완전한 이론부터 구현까지")
    
    # 예제들 실행
    example_1_linear_separable()
    example_2_nonlinear_data()
    example_3_soft_margin()
    example_4_smo_algorithm()
    example_5_hyperparameter_tuning()
    svm_theory_summary()
    
    print("\\n" + "=" * 60)
    print("Day 25 완료!")
    print("SVM의 수학적 배경을 완전히 마스터했습니다.")
    print("다음: Day 26 - 이차계획법")
    print("=" * 60)

if __name__ == "__main__":
    main()