"""
머신러닝 응용 과정 - Week 10: 설명 가능한 AI
======================================

학습 내용:
- LIME과 SHAP
- 반사실적 설명
- 모델에 구애받지 않는 해석
- 공정성과 편향 탐지

실습 과제:
- 모델 예측 해석 시스템
- 편향 탐지 및 완화
- 규제 요구사항 준수
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification, load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.inspection import permutation_importance
import warnings
warnings.filterwarnings('ignore')

# 설명 가능한 AI 라이브러리
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("SHAP 라이브러리가 설치되지 않았습니다. 일부 기능이 제한됩니다.")

try:
    import lime
    from lime import lime_tabular
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False
    print("LIME 라이브러리가 설치되지 않았습니다. 일부 기능이 제한됩니다.")

# 한글 폰트 설정
plt.rcParams['font.family'] = ['DejaVu Sans', 'Malgun Gothic', 'AppleGothic']
plt.rcParams['axes.unicode_minus'] = False

print("="*60)
print("Week 10: 설명 가능한 AI (Explainable AI)")
print("="*60)

# 1. 기본 해석 기법
print("\n1. 기본 해석 기법")
print("-" * 50)

class BasicInterpretability:
    """기본 해석 기법 클래스"""
    
    def __init__(self):
        self.feature_importance = {}
        self.models = {}
    
    def feature_importance_analysis(self, model, X, y, feature_names=None):
        """특성 중요도 분석"""
        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(X.shape[1])]
        
        importance_methods = {}
        
        # 1. 모델 내장 중요도 (가능한 경우)
        if hasattr(model, 'feature_importances_'):
            importance_methods['builtin'] = model.feature_importances_
        
        # 2. 순열 중요도
        perm_importance = permutation_importance(
            model, X, y, n_repeats=10, random_state=42, n_jobs=-1
        )
        importance_methods['permutation'] = perm_importance.importances_mean
        
        # 3. 계수 기반 중요도 (선형 모델인 경우)
        if hasattr(model, 'coef_'):
            if len(model.coef_.shape) == 1:
                importance_methods['coefficients'] = np.abs(model.coef_)
            else:
                importance_methods['coefficients'] = np.abs(model.coef_).mean(axis=0)
        
        self.feature_importance[model.__class__.__name__] = {
            'methods': importance_methods,
            'feature_names': feature_names
        }
        
        return importance_methods
    
    def plot_feature_importance(self, model_name, top_k=15):
        """특성 중요도 시각화"""
        if model_name not in self.feature_importance:
            print(f"모델 {model_name}의 중요도 정보가 없습니다.")
            return
        
        importance_data = self.feature_importance[model_name]
        methods = importance_data['methods']
        feature_names = importance_data['feature_names']
        
        n_methods = len(methods)
        fig, axes = plt.subplots(1, n_methods, figsize=(5*n_methods, 6))
        
        if n_methods == 1:
            axes = [axes]
        
        for idx, (method_name, importances) in enumerate(methods.items()):
            # 상위 k개 특성
            if len(importances) > top_k:
                top_indices = np.argsort(importances)[-top_k:][::-1]
                top_importances = importances[top_indices]
                top_feature_names = [feature_names[i] for i in top_indices]
            else:
                top_indices = np.argsort(importances)[::-1]
                top_importances = importances[top_indices]
                top_feature_names = [feature_names[i] for i in top_indices]
            
            # 막대 그래프
            y_pos = np.arange(len(top_importances))
            axes[idx].barh(y_pos, top_importances, alpha=0.7)
            axes[idx].set_yticks(y_pos)
            axes[idx].set_yticklabels(top_feature_names)
            axes[idx].set_xlabel('중요도')
            axes[idx].set_title(f'{method_name.upper()} 중요도')
            axes[idx].grid(True, alpha=0.3)
        
        plt.suptitle(f'{model_name} 특성 중요도 분석')
        plt.tight_layout()
        plt.show()
    
    def partial_dependence_analysis(self, model, X, feature_idx, feature_name=None):
        """부분 의존성 분석 (간단한 구현)"""
        if feature_name is None:
            feature_name = f'Feature_{feature_idx}'
        
        # 특성값 범위 생성
        feature_values = np.linspace(X[:, feature_idx].min(), X[:, feature_idx].max(), 50)
        
        # 부분 의존성 계산
        partial_predictions = []
        
        for value in feature_values:
            # 모든 샘플에서 해당 특성을 동일한 값으로 설정
            X_modified = X.copy()
            X_modified[:, feature_idx] = value
            
            # 예측
            if hasattr(model, 'predict_proba'):
                # 분류 모델
                predictions = model.predict_proba(X_modified)[:, 1]  # 양성 클래스 확률
            else:
                # 회귀 모델
                predictions = model.predict(X_modified)
            
            partial_predictions.append(np.mean(predictions))
        
        # 시각화
        plt.figure(figsize=(10, 6))
        plt.plot(feature_values, partial_predictions, 'b-', linewidth=2)
        plt.xlabel(feature_name)
        plt.ylabel('부분 의존성 (평균 예측)')
        plt.title(f'{feature_name}의 부분 의존성 플롯')
        plt.grid(True, alpha=0.3)
        plt.show()
        
        return feature_values, partial_predictions
    
    def interaction_analysis(self, model, X, feature_idx1, feature_idx2, 
                           feature_names=None, n_points=20):
        """특성 간 상호작용 분석"""
        if feature_names is None:
            feature_names = [f'Feature_{feature_idx1}', f'Feature_{feature_idx2}']
        
        # 특성값 격자 생성
        f1_values = np.linspace(X[:, feature_idx1].min(), X[:, feature_idx1].max(), n_points)
        f2_values = np.linspace(X[:, feature_idx2].min(), X[:, feature_idx2].max(), n_points)
        
        f1_grid, f2_grid = np.meshgrid(f1_values, f2_values)
        
        # 상호작용 효과 계산
        interaction_effect = np.zeros_like(f1_grid)
        
        for i in range(n_points):
            for j in range(n_points):
                # 모든 샘플에서 두 특성을 격자점 값으로 설정
                X_modified = X.copy()
                X_modified[:, feature_idx1] = f1_grid[i, j]
                X_modified[:, feature_idx2] = f2_grid[i, j]
                
                # 예측
                if hasattr(model, 'predict_proba'):
                    predictions = model.predict_proba(X_modified)[:, 1]
                else:
                    predictions = model.predict(X_modified)
                
                interaction_effect[i, j] = np.mean(predictions)
        
        # 시각화
        plt.figure(figsize=(10, 8))
        contour = plt.contourf(f1_grid, f2_grid, interaction_effect, levels=20, cmap='viridis')
        plt.colorbar(contour, label='예측값')
        plt.xlabel(feature_names[0])
        plt.ylabel(feature_names[1])
        plt.title(f'{feature_names[0]} × {feature_names[1]} 상호작용')
        plt.show()
        
        return f1_grid, f2_grid, interaction_effect

# 데이터 준비
print("1.1 데이터 준비")

# 유방암 데이터셋 사용
breast_cancer = load_breast_cancer()
X, y = breast_cancer.data, breast_cancer.target
feature_names = breast_cancer.feature_names

print(f"데이터 크기: {X.shape}")
print(f"특성 수: {len(feature_names)}")
print(f"클래스: {breast_cancer.target_names}")

# 데이터 분할
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 정규화
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 다양한 모델 학습
models = {
    'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42),
    'GradientBoosting': GradientBoostingClassifier(random_state=42),
    'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000)
}

print("\n1.2 모델 학습 및 성능 평가")
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    train_acc = model.score(X_train_scaled, y_train)
    test_acc = model.score(X_test_scaled, y_test)
    print(f"{name}: Train={train_acc:.3f}, Test={test_acc:.3f}")

# 기본 해석 기법 적용
print("\n1.3 기본 해석 기법 적용")
interpreter = BasicInterpretability()

# 각 모델의 특성 중요도 분석
for name, model in models.items():
    print(f"\n{name} 특성 중요도 분석...")
    importance_methods = interpreter.feature_importance_analysis(
        model, X_test_scaled, y_test, feature_names
    )
    interpreter.plot_feature_importance(name, top_k=10)

# 부분 의존성 분석 (Random Forest 모델로)
print("\n1.4 부분 의존성 분석")
rf_model = models['RandomForest']

# 가장 중요한 특성들에 대한 부분 의존성
important_features = [0, 1, 2, 3, 4]  # 처음 5개 특성
for feat_idx in important_features[:3]:  # 처음 3개만 시각화
    interpreter.partial_dependence_analysis(
        rf_model, X_test_scaled, feat_idx, feature_names[feat_idx]
    )

# 특성 간 상호작용 분석
print("\n1.5 특성 상호작용 분석")
interpreter.interaction_analysis(
    rf_model, X_test_scaled, 0, 1,
    [feature_names[0], feature_names[1]]
)

# 2. LIME 기반 설명
if LIME_AVAILABLE:
    print("\n\n2. LIME 기반 설명")
    print("-" * 50)
    
    class LIMEExplainer:
        """LIME 설명 클래스"""
        
        def __init__(self):
            self.explainers = {}
        
        def create_tabular_explainer(self, X_train, feature_names, class_names):
            """표 형태 데이터용 LIME 설명기 생성"""
            explainer = lime_tabular.LimeTabularExplainer(
                X_train,
                feature_names=feature_names,
                class_names=class_names,
                mode='classification'
            )
            return explainer
        
        def explain_instance(self, explainer, model, instance, num_features=10):
            """단일 인스턴스 설명"""
            explanation = explainer.explain_instance(
                instance,
                model.predict_proba,
                num_features=num_features
            )
            return explanation
        
        def plot_lime_explanation(self, explanation, title="LIME 설명"):
            """LIME 설명 시각화"""
            # 설명 데이터 추출
            explanation_data = explanation.as_list()
            
            features = [item[0] for item in explanation_data]
            importances = [item[1] for item in explanation_data]
            
            # 색상 설정 (양수는 초록, 음수는 빨강)
            colors = ['green' if imp > 0 else 'red' for imp in importances]
            
            plt.figure(figsize=(12, 8))
            y_pos = np.arange(len(features))
            
            plt.barh(y_pos, importances, color=colors, alpha=0.7)
            plt.yticks(y_pos, features)
            plt.xlabel('중요도')
            plt.title(title)
            plt.grid(True, alpha=0.3)
            
            # 0선 추가
            plt.axvline(x=0, color='black', linestyle='-', alpha=0.5)
            
            plt.tight_layout()
            plt.show()
        
        def explain_multiple_instances(self, explainer, model, instances, 
                                     instance_names=None, num_features=8):
            """다중 인스턴스 설명"""
            explanations = []
            
            for i, instance in enumerate(instances):
                explanation = self.explain_instance(explainer, model, instance, num_features)
                explanations.append(explanation)
                
                # 개별 설명 시각화
                name = f"Instance {i}" if instance_names is None else instance_names[i]
                self.plot_lime_explanation(explanation, f"LIME 설명 - {name}")
            
            return explanations
    
    # LIME 실습
    print("2.1 LIME 설명기 생성")
    
    lime_explainer = LIMEExplainer()
    
    # 표 형태 설명기 생성
    tabular_explainer = lime_explainer.create_tabular_explainer(
        X_train_scaled,
        feature_names,
        breast_cancer.target_names
    )
    
    # 몇 가지 테스트 인스턴스 선택
    test_instances = X_test_scaled[:5]
    test_labels = y_test[:5]
    
    print(f"선택된 테스트 인스턴스: {len(test_instances)}개")
    print("실제 라벨:", test_labels)
    
    # Random Forest 모델로 예측
    rf_predictions = models['RandomForest'].predict(test_instances)
    print("모델 예측:", rf_predictions)
    
    # LIME 설명 생성
    print("\n2.2 LIME 설명 생성")
    
    explanations = lime_explainer.explain_multiple_instances(
        tabular_explainer,
        models['RandomForest'],
        test_instances,
        [f"Instance {i} (실제: {test_labels[i]}, 예측: {rf_predictions[i]})" 
         for i in range(len(test_instances))],
        num_features=8
    )

# 3. SHAP 기반 설명
if SHAP_AVAILABLE:
    print("\n\n3. SHAP 기반 설명")
    print("-" * 50)
    
    class SHAPExplainer:
        """SHAP 설명 클래스"""
        
        def __init__(self):
            self.explainers = {}
            self.shap_values = {}
        
        def create_tree_explainer(self, model):
            """트리 기반 모델용 SHAP 설명기"""
            explainer = shap.TreeExplainer(model)
            return explainer
        
        def create_linear_explainer(self, model, X_background):
            """선형 모델용 SHAP 설명기"""
            explainer = shap.LinearExplainer(model, X_background)
            return explainer
        
        def create_kernel_explainer(self, model, X_background):
            """모델에 구애받지 않는 SHAP 설명기"""
            explainer = shap.KernelExplainer(model.predict_proba, X_background)
            return explainer
        
        def calculate_shap_values(self, explainer, X, model_type='tree'):
            """SHAP 값 계산"""
            if model_type == 'tree':
                shap_values = explainer.shap_values(X)
                # 이진 분류의 경우 양성 클래스만 사용
                if isinstance(shap_values, list):
                    shap_values = shap_values[1]
            else:
                shap_values = explainer.shap_values(X)
            
            return shap_values
        
        def plot_summary(self, shap_values, X, feature_names, plot_type='bar'):
            """SHAP 요약 플롯"""
            plt.figure(figsize=(12, 8))
            
            if plot_type == 'bar':
                shap.summary_plot(shap_values, X, feature_names=feature_names, 
                                plot_type='bar', show=False)
            else:
                shap.summary_plot(shap_values, X, feature_names=feature_names, 
                                show=False)
            
            plt.title('SHAP Summary Plot')
            plt.tight_layout()
            plt.show()
        
        def plot_waterfall(self, explainer, shap_values, X, instance_idx, 
                          feature_names, expected_value=None):
            """SHAP 워터폴 플롯"""
            if expected_value is None:
                if hasattr(explainer, 'expected_value'):
                    if isinstance(explainer.expected_value, (list, np.ndarray)):
                        expected_value = explainer.expected_value[1]  # 양성 클래스
                    else:
                        expected_value = explainer.expected_value
                else:
                    expected_value = 0
            
            plt.figure(figsize=(12, 8))
            
            # 수동으로 워터폴 플롯 구현
            instance_shap = shap_values[instance_idx]
            instance_features = X[instance_idx]
            
            # 절댓값 기준으로 정렬
            sorted_indices = np.argsort(np.abs(instance_shap))[::-1][:10]
            
            # 누적값 계산
            cumulative = expected_value
            x_pos = 0
            
            plt.barh(x_pos, expected_value, color='gray', alpha=0.7, 
                    label=f'기준값: {expected_value:.3f}')
            
            for i, idx in enumerate(sorted_indices):
                feat_name = feature_names[idx]
                shap_val = instance_shap[idx]
                feat_val = instance_features[idx]
                
                color = 'green' if shap_val > 0 else 'red'
                plt.barh(i+1, shap_val, left=cumulative, color=color, alpha=0.7)
                
                # 특성 이름과 값 표시
                plt.text(cumulative + shap_val/2, i+1, 
                        f'{feat_name[:20]}\n{feat_val:.3f}', 
                        ha='center', va='center', fontsize=8)
                
                cumulative += shap_val
            
            # 최종 예측값
            plt.barh(len(sorted_indices)+1, 0, left=cumulative, 
                    color='blue', alpha=0.7, 
                    label=f'예측값: {cumulative:.3f}')
            
            plt.xlabel('SHAP 값')
            plt.title(f'SHAP 워터폴 플롯 - Instance {instance_idx}')
            plt.yticks(range(len(sorted_indices)+2), 
                      ['기준값'] + [feature_names[idx][:20] for idx in sorted_indices] + ['예측값'])
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()
        
        def plot_dependence(self, shap_values, X, feature_idx, feature_names):
            """SHAP 의존성 플롯"""
            plt.figure(figsize=(10, 6))
            
            feature_values = X[:, feature_idx]
            feature_shap_values = shap_values[:, feature_idx]
            
            plt.scatter(feature_values, feature_shap_values, alpha=0.6, s=20)
            plt.xlabel(feature_names[feature_idx])
            plt.ylabel('SHAP 값')
            plt.title(f'{feature_names[feature_idx]}의 SHAP 의존성')
            plt.grid(True, alpha=0.3)
            
            # 추세선 추가
            z = np.polyfit(feature_values, feature_shap_values, 1)
            p = np.poly1d(z)
            plt.plot(feature_values, p(feature_values), "r--", alpha=0.8)
            
            plt.tight_layout()
            plt.show()
    
    # SHAP 실습
    print("3.1 SHAP 설명기 생성")
    
    shap_explainer = SHAPExplainer()
    
    # Random Forest용 트리 설명기
    rf_shap_explainer = shap_explainer.create_tree_explainer(models['RandomForest'])
    
    # SHAP 값 계산
    print("3.2 SHAP 값 계산")
    rf_shap_values = shap_explainer.calculate_shap_values(
        rf_shap_explainer, X_test_scaled[:100], 'tree'  # 처음 100개만
    )
    
    print(f"SHAP 값 형태: {rf_shap_values.shape}")
    
    # SHAP 요약 플롯
    print("3.3 SHAP 요약 플롯")
    shap_explainer.plot_summary(rf_shap_values, X_test_scaled[:100], feature_names, 'bar')
    
    # SHAP 워터폴 플롯 (개별 인스턴스)
    print("3.4 SHAP 워터폴 플롯")
    for i in range(3):  # 처음 3개 인스턴스
        shap_explainer.plot_waterfall(
            rf_shap_explainer, rf_shap_values, X_test_scaled[:100], 
            i, feature_names
        )
    
    # SHAP 의존성 플롯
    print("3.5 SHAP 의존성 플롯")
    important_features = [0, 1, 2]  # 가장 중요한 특성들
    for feat_idx in important_features:
        shap_explainer.plot_dependence(rf_shap_values, X_test_scaled[:100], 
                                     feat_idx, feature_names)

# 4. 반사실적 설명 (Counterfactual Explanations)
print("\n\n4. 반사실적 설명 (Counterfactual Explanations)")
print("-" * 50)

class CounterfactualExplainer:
    """반사실적 설명 클래스"""
    
    def __init__(self):
        self.counterfactuals = {}
    
    def generate_counterfactual(self, model, instance, target_class, 
                               feature_ranges, max_iterations=1000, 
                               learning_rate=0.01, lambda_reg=0.1):
        """반사실적 예제 생성 (그래디언트 기반)"""
        # 현재 예측
        current_pred = model.predict_proba([instance])[0]
        current_class = np.argmax(current_pred)
        
        if current_class == target_class:
            print(f"이미 타겟 클래스 {target_class}로 분류됩니다.")
            return instance, 0
        
        # 최적화할 인스턴스 (복사본)
        cf_instance = instance.copy()
        best_cf = cf_instance.copy()
        best_distance = float('inf')
        
        for iteration in range(max_iterations):
            # 현재 예측 확률
            pred_proba = model.predict_proba([cf_instance])[0]
            
            # 목표: 타겟 클래스 확률 최대화, 거리 최소화
            target_prob = pred_proba[target_class]
            
            # 간단한 그래디언트 근사 (수치적 미분)
            gradients = np.zeros_like(cf_instance)
            epsilon = 1e-5
            
            for i in range(len(cf_instance)):
                # 순방향 차분
                cf_temp = cf_instance.copy()
                cf_temp[i] += epsilon
                
                # 특성 범위 제약
                if feature_ranges and i < len(feature_ranges):
                    cf_temp[i] = np.clip(cf_temp[i], feature_ranges[i][0], feature_ranges[i][1])
                
                pred_plus = model.predict_proba([cf_temp])[0][target_class]
                
                # 역방향 차분
                cf_temp = cf_instance.copy()
                cf_temp[i] -= epsilon
                
                if feature_ranges and i < len(feature_ranges):
                    cf_temp[i] = np.clip(cf_temp[i], feature_ranges[i][0], feature_ranges[i][1])
                
                pred_minus = model.predict_proba([cf_temp])[0][target_class]
                
                # 그래디언트 계산
                gradients[i] = (pred_plus - pred_minus) / (2 * epsilon)
            
            # 정규화 항 (원본으로부터의 거리)
            distance_gradient = 2 * (cf_instance - instance)
            
            # 전체 그래디언트
            total_gradient = gradients - lambda_reg * distance_gradient
            
            # 업데이트
            cf_instance += learning_rate * total_gradient
            
            # 특성 범위 제약 적용
            if feature_ranges:
                for i in range(min(len(cf_instance), len(feature_ranges))):
                    if feature_ranges[i] is not None:
                        cf_instance[i] = np.clip(cf_instance[i], 
                                               feature_ranges[i][0], 
                                               feature_ranges[i][1])
            
            # 현재 거리 계산
            current_distance = np.linalg.norm(cf_instance - instance)
            
            # 타겟 클래스로 분류되는지 확인
            new_pred = model.predict([cf_instance])[0]
            if new_pred == target_class and current_distance < best_distance:
                best_cf = cf_instance.copy()
                best_distance = current_distance
            
            # 조기 종료 조건
            if target_prob > 0.8 and new_pred == target_class:
                break
        
        return best_cf, best_distance
    
    def explain_counterfactual(self, original, counterfactual, feature_names):
        """반사실적 설명 분석"""
        # 변화된 특성들
        changes = counterfactual - original
        changed_indices = np.where(np.abs(changes) > 1e-6)[0]
        
        print("반사실적 설명:")
        print("-" * 40)
        
        for idx in changed_indices:
            feat_name = feature_names[idx] if idx < len(feature_names) else f'Feature_{idx}'
            original_val = original[idx]
            new_val = counterfactual[idx]
            change = changes[idx]
            
            print(f"{feat_name}:")
            print(f"  원본: {original_val:.4f}")
            print(f"  반사실적: {new_val:.4f}")
            print(f"  변화량: {change:.4f}")
            print()
        
        return changed_indices, changes[changed_indices]
    
    def visualize_counterfactual(self, original, counterfactual, feature_names, 
                               model, top_k=10):
        """반사실적 예제 시각화"""
        changes = counterfactual - original
        
        # 가장 큰 변화를 보인 특성들
        change_magnitude = np.abs(changes)
        top_indices = np.argsort(change_magnitude)[-top_k:][::-1]
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 8))
        
        # 변화량 막대 그래프
        top_changes = changes[top_indices]
        top_features = [feature_names[i] if i < len(feature_names) 
                       else f'Feature_{i}' for i in top_indices]
        
        colors = ['red' if c < 0 else 'green' for c in top_changes]
        
        axes[0].barh(range(len(top_changes)), top_changes, color=colors, alpha=0.7)
        axes[0].set_yticks(range(len(top_changes)))
        axes[0].set_yticklabels(top_features)
        axes[0].set_xlabel('변화량')
        axes[0].set_title('반사실적 변화량')
        axes[0].axvline(x=0, color='black', linestyle='-', alpha=0.5)
        axes[0].grid(True, alpha=0.3)
        
        # 원본 vs 반사실적 값 비교
        original_values = original[top_indices]
        cf_values = counterfactual[top_indices]
        
        x = np.arange(len(top_features))
        width = 0.35
        
        axes[1].bar(x - width/2, original_values, width, label='원본', alpha=0.7)
        axes[1].bar(x + width/2, cf_values, width, label='반사실적', alpha=0.7)
        
        axes[1].set_xlabel('특성')
        axes[1].set_ylabel('값')
        axes[1].set_title('원본 vs 반사실적 비교')
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(top_features, rotation=45, ha='right')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # 예측 확률 비교
        original_prob = model.predict_proba([original])[0]
        cf_prob = model.predict_proba([counterfactual])[0]
        
        print(f"원본 예측 확률: {original_prob}")
        print(f"반사실적 예측 확률: {cf_prob}")

# 반사실적 설명 실습
print("4.1 반사실적 예제 생성")

cf_explainer = CounterfactualExplainer()

# 특성 범위 설정 (정규화된 데이터 기준)
feature_ranges = [(-3, 3) for _ in range(X_train_scaled.shape[1])]

# 테스트 인스턴스 선택 (음성으로 분류된 것)
test_instance = X_test_scaled[0]
actual_label = y_test[0]
predicted_label = models['RandomForest'].predict([test_instance])[0]

print(f"선택된 인스턴스 - 실제: {actual_label}, 예측: {predicted_label}")

# 반대 클래스로 변경하는 반사실적 예제 생성
target_class = 1 - predicted_label
print(f"타겟 클래스: {target_class}")

counterfactual, distance = cf_explainer.generate_counterfactual(
    models['RandomForest'], test_instance, target_class, 
    feature_ranges, max_iterations=500, learning_rate=0.01
)

print(f"반사실적 예제 생성 완료 (거리: {distance:.4f})")

# 반사실적 설명
changed_indices, changes = cf_explainer.explain_counterfactual(
    test_instance, counterfactual, feature_names
)

# 시각화
cf_explainer.visualize_counterfactual(
    test_instance, counterfactual, feature_names, 
    models['RandomForest'], top_k=8
)

# 5. 공정성과 편향 탐지
print("\n\n5. 공정성과 편향 탐지")
print("-" * 50)

class FairnessAnalyzer:
    """공정성 분석 클래스"""
    
    def __init__(self):
        self.fairness_metrics = {}
    
    def generate_biased_dataset(self, n_samples=2000, bias_strength=0.3):
        """편향된 데이터셋 생성"""
        np.random.seed(42)
        
        # 기본 특성 생성
        X_base = np.random.randn(n_samples, 8)
        
        # 보호 속성 (예: 성별, 연령대 등)
        protected_attr = np.random.binomial(1, 0.4, n_samples)  # 0: 그룹 A, 1: 그룹 B
        
        # 편향 주입: 보호 속성이 레이블에 부당한 영향
        # 실제로는 X_base의 첫 3개 특성만이 진짜 예측 변수
        y_legitimate = (X_base[:, 0] + X_base[:, 1] + X_base[:, 2] > 0).astype(int)
        
        # 편향된 레이블 생성
        bias_effect = np.random.binomial(1, bias_strength, n_samples)
        y_biased = y_legitimate.copy()
        
        # 그룹 B에 대한 편향 (더 낮은 양성 라벨 비율)
        group_b_mask = (protected_attr == 1) & (bias_effect == 1)
        y_biased[group_b_mask] = 0
        
        # 그룹 A에 대한 편향 (더 높은 양성 라벨 비율)
        group_a_mask = (protected_attr == 0) & (bias_effect == 1)
        y_biased[group_a_mask] = 1
        
        # 보호 속성을 특성에 포함 (모델이 이를 학습할 수 있도록)
        X_with_protected = np.column_stack([X_base, protected_attr])
        
        return X_with_protected, y_biased, protected_attr, y_legitimate
    
    def calculate_fairness_metrics(self, y_true, y_pred, protected_attr):
        """공정성 지표 계산"""
        metrics = {}
        
        # 그룹 분리
        group_a_mask = protected_attr == 0
        group_b_mask = protected_attr == 1
        
        # 기본 성능 지표
        metrics['overall_accuracy'] = accuracy_score(y_true, y_pred)
        metrics['group_a_accuracy'] = accuracy_score(y_true[group_a_mask], y_pred[group_a_mask])
        metrics['group_b_accuracy'] = accuracy_score(y_true[group_b_mask], y_pred[group_b_mask])
        
        # 양성 예측 비율 (Positive Prediction Rate)
        metrics['group_a_positive_rate'] = np.mean(y_pred[group_a_mask])
        metrics['group_b_positive_rate'] = np.mean(y_pred[group_b_mask])
        
        # 인구통계학적 패리티 (Demographic Parity)
        metrics['demographic_parity_diff'] = (
            metrics['group_a_positive_rate'] - metrics['group_b_positive_rate']
        )
        
        # True Positive Rate (민감도)
        group_a_tp = np.sum((y_true[group_a_mask] == 1) & (y_pred[group_a_mask] == 1))
        group_a_fn = np.sum((y_true[group_a_mask] == 1) & (y_pred[group_a_mask] == 0))
        group_b_tp = np.sum((y_true[group_b_mask] == 1) & (y_pred[group_b_mask] == 1))
        group_b_fn = np.sum((y_true[group_b_mask] == 1) & (y_pred[group_b_mask] == 0))
        
        metrics['group_a_tpr'] = group_a_tp / (group_a_tp + group_a_fn) if (group_a_tp + group_a_fn) > 0 else 0
        metrics['group_b_tpr'] = group_b_tp / (group_b_tp + group_b_fn) if (group_b_tp + group_b_fn) > 0 else 0
        
        # 등화된 기회 (Equalized Opportunity)
        metrics['equalized_opportunity_diff'] = metrics['group_a_tpr'] - metrics['group_b_tpr']
        
        # False Positive Rate
        group_a_fp = np.sum((y_true[group_a_mask] == 0) & (y_pred[group_a_mask] == 1))
        group_a_tn = np.sum((y_true[group_a_mask] == 0) & (y_pred[group_a_mask] == 0))
        group_b_fp = np.sum((y_true[group_b_mask] == 0) & (y_pred[group_b_mask] == 1))
        group_b_tn = np.sum((y_true[group_b_mask] == 0) & (y_pred[group_b_mask] == 0))
        
        metrics['group_a_fpr'] = group_a_fp / (group_a_fp + group_a_tn) if (group_a_fp + group_a_tn) > 0 else 0
        metrics['group_b_fpr'] = group_b_fp / (group_b_fp + group_b_tn) if (group_b_fp + group_b_tn) > 0 else 0
        
        # 등화된 확률 (Equalized Odds)
        metrics['equalized_odds_diff'] = abs(metrics['equalized_opportunity_diff']) + abs(metrics['group_a_fpr'] - metrics['group_b_fpr'])
        
        return metrics
    
    def plot_fairness_metrics(self, metrics_dict):
        """공정성 지표 시각화"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 정확도 비교
        accuracies = [metrics_dict['overall_accuracy'], 
                     metrics_dict['group_a_accuracy'], 
                     metrics_dict['group_b_accuracy']]
        acc_labels = ['전체', '그룹 A', '그룹 B']
        
        axes[0, 0].bar(acc_labels, accuracies, alpha=0.7, 
                      color=['blue', 'green', 'red'])
        axes[0, 0].set_title('그룹별 정확도')
        axes[0, 0].set_ylabel('정확도')
        axes[0, 0].set_ylim(0, 1)
        
        # 값 표시
        for i, v in enumerate(accuracies):
            axes[0, 0].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
        
        # 2. 양성 예측 비율
        pos_rates = [metrics_dict['group_a_positive_rate'], 
                    metrics_dict['group_b_positive_rate']]
        pos_labels = ['그룹 A', '그룹 B']
        
        axes[0, 1].bar(pos_labels, pos_rates, alpha=0.7, 
                      color=['green', 'red'])
        axes[0, 1].set_title('양성 예측 비율')
        axes[0, 1].set_ylabel('비율')
        axes[0, 1].set_ylim(0, 1)
        
        # 인구통계학적 패리티 차이 표시
        dp_diff = metrics_dict['demographic_parity_diff']
        axes[0, 1].text(0.5, 0.8, f'차이: {dp_diff:.3f}', 
                       transform=axes[0, 1].transAxes, 
                       ha='center', fontsize=12, 
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.5))
        
        # 3. True Positive Rate vs False Positive Rate
        tpr_values = [metrics_dict['group_a_tpr'], metrics_dict['group_b_tpr']]
        fpr_values = [metrics_dict['group_a_fpr'], metrics_dict['group_b_fpr']]
        
        x = np.arange(len(pos_labels))
        width = 0.35
        
        axes[1, 0].bar(x - width/2, tpr_values, width, label='TPR', alpha=0.7)
        axes[1, 0].bar(x + width/2, fpr_values, width, label='FPR', alpha=0.7)
        axes[1, 0].set_xlabel('그룹')
        axes[1, 0].set_ylabel('비율')
        axes[1, 0].set_title('TPR vs FPR 비교')
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(pos_labels)
        axes[1, 0].legend()
        
        # 4. 공정성 지표 요약
        fairness_metrics = {
            'Demographic Parity': abs(metrics_dict['demographic_parity_diff']),
            'Equalized Opportunity': abs(metrics_dict['equalized_opportunity_diff']),
            'Equalized Odds': metrics_dict['equalized_odds_diff']
        }
        
        metric_names = list(fairness_metrics.keys())
        metric_values = list(fairness_metrics.values())
        
        bars = axes[1, 1].bar(metric_names, metric_values, alpha=0.7)
        axes[1, 1].set_title('공정성 지표 (0에 가까울수록 공정)')
        axes[1, 1].set_ylabel('차이')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        # 색상 코딩 (높을수록 빨간색)
        max_val = max(metric_values)
        for i, (bar, val) in enumerate(zip(bars, metric_values)):
            if max_val > 0:
                intensity = val / max_val
                bar.set_color(plt.cm.Reds(0.3 + 0.7 * intensity))
        
        plt.tight_layout()
        plt.show()
    
    def bias_mitigation_postprocessing(self, y_pred_proba, protected_attr, 
                                     target_demographic_parity=0.05):
        """후처리 편향 완화"""
        # 그룹별 임계값 조정으로 인구통계학적 패리티 개선
        group_a_mask = protected_attr == 0
        group_b_mask = protected_attr == 1
        
        group_a_proba = y_pred_proba[group_a_mask]
        group_b_proba = y_pred_proba[group_b_mask]
        
        # 초기 임계값 (0.5)
        threshold_a = 0.5
        threshold_b = 0.5
        
        # 임계값 조정을 위한 그리드 서치
        best_thresholds = (0.5, 0.5)
        best_dp_diff = float('inf')
        
        for thresh_a in np.arange(0.1, 0.9, 0.05):
            for thresh_b in np.arange(0.1, 0.9, 0.05):
                pred_a = (group_a_proba >= thresh_a).astype(int)
                pred_b = (group_b_proba >= thresh_b).astype(int)
                
                pos_rate_a = np.mean(pred_a)
                pos_rate_b = np.mean(pred_b)
                
                dp_diff = abs(pos_rate_a - pos_rate_b)
                
                if dp_diff < best_dp_diff:
                    best_dp_diff = dp_diff
                    best_thresholds = (thresh_a, thresh_b)
                
                # 목표 달성 시 조기 종료
                if dp_diff <= target_demographic_parity:
                    break
            
            if best_dp_diff <= target_demographic_parity:
                break
        
        # 최적 임계값으로 예측
        y_pred_fair = np.zeros(len(y_pred_proba))
        y_pred_fair[group_a_mask] = (group_a_proba >= best_thresholds[0]).astype(int)
        y_pred_fair[group_b_mask] = (group_b_proba >= best_thresholds[1]).astype(int)
        
        return y_pred_fair, best_thresholds, best_dp_diff

# 공정성 분석 실습
print("5.1 편향된 데이터셋 생성")

fairness_analyzer = FairnessAnalyzer()

# 편향된 데이터 생성
X_biased, y_biased, protected_attr, y_legitimate = fairness_analyzer.generate_biased_dataset(
    n_samples=2000, bias_strength=0.4
)

print(f"생성된 데이터 크기: {X_biased.shape}")
print(f"보호 속성 분포: 그룹 A={np.sum(protected_attr == 0)}, 그룹 B={np.sum(protected_attr == 1)}")
print(f"전체 양성 라벨 비율: {np.mean(y_biased):.3f}")
print(f"그룹 A 양성 비율: {np.mean(y_biased[protected_attr == 0]):.3f}")
print(f"그룹 B 양성 비율: {np.mean(y_biased[protected_attr == 1]):.3f}")

# 모델 학습
X_bias_train, X_bias_test, y_bias_train, y_bias_test = train_test_split(
    X_biased, y_biased, test_size=0.3, random_state=42, stratify=y_biased
)

protected_train = X_bias_train[:, -1]  # 마지막 특성이 보호 속성
protected_test = X_bias_test[:, -1]

# 편향된 모델 학습
biased_model = RandomForestClassifier(n_estimators=100, random_state=42)
biased_model.fit(X_bias_train, y_bias_train)

# 예측
y_pred_biased = biased_model.predict(X_bias_test)
y_pred_proba_biased = biased_model.predict_proba(X_bias_test)[:, 1]

print(f"\n편향된 모델 정확도: {accuracy_score(y_bias_test, y_pred_biased):.3f}")

# 공정성 지표 계산
print("\n5.2 공정성 지표 분석")
fairness_metrics = fairness_analyzer.calculate_fairness_metrics(
    y_bias_test, y_pred_biased, protected_test
)

print("공정성 지표:")
for metric, value in fairness_metrics.items():
    print(f"  {metric}: {value:.3f}")

# 공정성 지표 시각화
fairness_analyzer.plot_fairness_metrics(fairness_metrics)

# 편향 완화
print("\n5.3 후처리 편향 완화")
y_pred_fair, fair_thresholds, final_dp_diff = fairness_analyzer.bias_mitigation_postprocessing(
    y_pred_proba_biased, protected_test, target_demographic_parity=0.02
)

print(f"완화 후 인구통계학적 패리티 차이: {final_dp_diff:.3f}")
print(f"사용된 임계값 - 그룹 A: {fair_thresholds[0]:.3f}, 그룹 B: {fair_thresholds[1]:.3f}")

# 완화 후 공정성 지표
fair_metrics = fairness_analyzer.calculate_fairness_metrics(
    y_bias_test, y_pred_fair, protected_test
)

print("\n완화 후 공정성 지표:")
for metric, value in fair_metrics.items():
    print(f"  {metric}: {value:.3f}")

# 완화 전후 비교
comparison_data = {
    'Metric': ['Accuracy', 'Demographic Parity', 'Equalized Opportunity'],
    'Before': [
        fairness_metrics['overall_accuracy'],
        abs(fairness_metrics['demographic_parity_diff']),
        abs(fairness_metrics['equalized_opportunity_diff'])
    ],
    'After': [
        fair_metrics['overall_accuracy'],
        abs(fair_metrics['demographic_parity_diff']),
        abs(fair_metrics['equalized_opportunity_diff'])
    ]
}

comparison_df = pd.DataFrame(comparison_data)

plt.figure(figsize=(12, 6))
x = np.arange(len(comparison_df))
width = 0.35

plt.bar(x - width/2, comparison_df['Before'], width, label='편향 완화 전', alpha=0.7)
plt.bar(x + width/2, comparison_df['After'], width, label='편향 완화 후', alpha=0.7)

plt.xlabel('지표')
plt.ylabel('값')
plt.title('편향 완화 전후 비교')
plt.xticks(x, comparison_df['Metric'])
plt.legend()
plt.grid(True, alpha=0.3)

# 수치 표시
for i in range(len(comparison_df)):
    plt.text(i - width/2, comparison_df['Before'][i] + 0.01, 
             f'{comparison_df["Before"][i]:.3f}', ha='center', va='bottom')
    plt.text(i + width/2, comparison_df['After'][i] + 0.01, 
             f'{comparison_df["After"][i]:.3f}', ha='center', va='bottom')

plt.tight_layout()
plt.show()

print("\n" + "="*60)
print("Week 10: 설명 가능한 AI 완료!")
print("="*60)

print("\n주요 학습 내용:")
print("1. 기본 해석 기법 (특성 중요도, 부분 의존성)")
print("2. LIME을 이용한 지역적 설명")
print("3. SHAP를 이용한 글로벌 설명")
print("4. 반사실적 설명을 통한 인과적 추론")
print("5. 공정성 지표와 편향 완화 기법")

print("\n실무 활용 팁:")
print("• 규제 환경에서 모델 결정 과정의 투명성 확보")
print("• 의료, 금융 등 고위험 도메인에서 설명 가능성 필수")
print("• 편향 탐지를 통한 윤리적 AI 개발")
print("• 다양한 설명 기법을 조합하여 종합적 해석 제공")

print("\n10주 고급 머신러닝 커리큘럼 완료!")
print("모든 주차별 실습이 성공적으로 완료되었습니다.")