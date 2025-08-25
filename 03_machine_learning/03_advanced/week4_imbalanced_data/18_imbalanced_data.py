"""
머신러닝 응용 과정 - Week 4: 불균형 데이터 처리
=============================================

학습 내용:
- 샘플링 기법 (SMOTE, ADASYN)
- 비용 민감 학습
- 임계값 조정 기법
- 평가 지표 재검토

실습 과제:
- 극도로 불균형한 데이터 처리
- 의료 진단 데이터 분석
- 샘플링 기법 비교 연구
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score, f1_score,
    precision_score, recall_score, balanced_accuracy_score, matthews_corrcoef
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# 불균형 처리 라이브러리
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler, TomekLinks, EditedNearestNeighbours
from imblearn.combine import SMOTETomek, SMOTEENN
from imblearn.ensemble import BalancedRandomForestClassifier, BalancedBaggingClassifier
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = ['DejaVu Sans', 'Malgun Gothic', 'AppleGothic']
plt.rcParams['axes.unicode_minus'] = False

print("="*60)
print("Week 4: 불균형 데이터 처리 기법")
print("="*60)

# 1. 고급 샘플링 기법
print("\n1. 고급 샘플링 기법")
print("-" * 50)

class AdvancedSampling:
    """고급 샘플링 기법 클래스"""
    
    def __init__(self):
        self.samplers = {
            'None': None,
            'RandomOverSampler': RandomOverSampler(random_state=42),
            'SMOTE': SMOTE(random_state=42),
            'BorderlineSMOTE': BorderlineSMOTE(random_state=42),
            'ADASYN': ADASYN(random_state=42),
            'RandomUnderSampler': RandomUnderSampler(random_state=42),
            'TomekLinks': TomekLinks(),
            'EditedNN': EditedNearestNeighbours(),
            'SMOTETomek': SMOTETomek(random_state=42),
            'SMOTEENN': SMOTEENN(random_state=42)
        }
        self.results = {}
    
    def compare_sampling_methods(self, X, y, classifier=None):
        """다양한 샘플링 방법 비교"""
        if classifier is None:
            classifier = RandomForestClassifier(random_state=42, n_estimators=100)
        
        results = []
        
        for name, sampler in self.samplers.items():
            print(f"\n처리 중: {name}")
            
            # 데이터 분할
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.3, random_state=42, stratify=y
            )
            
            # 샘플링 적용
            if sampler is not None:
                try:
                    X_resampled, y_resampled = sampler.fit_resample(X_train, y_train)
                except Exception as e:
                    print(f"Error with {name}: {e}")
                    continue
            else:
                X_resampled, y_resampled = X_train, y_train
            
            # 모델 학습
            clf = classifier.__class__(**classifier.get_params())
            clf.fit(X_resampled, y_resampled)
            
            # 예측
            y_pred = clf.predict(X_test)
            y_proba = clf.predict_proba(X_test)[:, 1] if hasattr(clf, 'predict_proba') else None
            
            # 성능 평가
            result = {
                'method': name,
                'original_samples': len(X_train),
                'resampled_samples': len(X_resampled),
                'class_distribution': Counter(y_resampled),
                'accuracy': clf.score(X_test, y_test),
                'precision': precision_score(y_test, y_pred, average='weighted'),
                'recall': recall_score(y_test, y_pred, average='weighted'),
                'f1': f1_score(y_test, y_pred, average='weighted'),
                'balanced_accuracy': balanced_accuracy_score(y_test, y_pred),
                'matthews_corrcoef': matthews_corrcoef(y_test, y_pred)
            }
            
            if y_proba is not None:
                result['roc_auc'] = roc_auc_score(y_test, y_proba)
                result['avg_precision'] = average_precision_score(y_test, y_proba)
            
            results.append(result)
        
        self.results = pd.DataFrame(results)
        return self.results
    
    def plot_sampling_comparison(self, X, y):
        """샘플링 전후 데이터 분포 시각화"""
        # PCA로 2D 투영
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2, random_state=42)
        X_pca = pca.fit_transform(X)
        
        fig, axes = plt.subplots(3, 4, figsize=(20, 15))
        axes = axes.ravel()
        
        for idx, (name, sampler) in enumerate(list(self.samplers.items())[:12]):
            if sampler is not None:
                try:
                    X_resampled, y_resampled = sampler.fit_resample(X, y)
                    X_resampled_pca = pca.transform(X_resampled)
                except:
                    X_resampled_pca = X_pca
                    y_resampled = y
            else:
                X_resampled_pca = X_pca
                y_resampled = y
            
            # 클래스별 색상 구분
            for class_val in np.unique(y_resampled):
                mask = y_resampled == class_val
                axes[idx].scatter(X_resampled_pca[mask, 0], X_resampled_pca[mask, 1],
                                alpha=0.6, label=f'Class {class_val}', s=20)
            
            class_counts = Counter(y_resampled)
            axes[idx].set_title(f'{name}\n{dict(class_counts)}')
            axes[idx].legend()
        
        plt.tight_layout()
        plt.show()
    
    def plot_performance_comparison(self):
        """성능 비교 시각화"""
        if self.results.empty:
            print("먼저 compare_sampling_methods를 실행해주세요.")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        metrics = ['balanced_accuracy', 'f1', 'roc_auc', 'avg_precision', 
                  'matthews_corrcoef', 'recall']
        
        for idx, metric in enumerate(metrics):
            ax = axes[idx // 3, idx % 3]
            
            if metric in self.results.columns:
                values = self.results[metric].values
                methods = self.results['method'].values
                
                colors = ['red' if 'Under' in m else 'blue' if 'Over' in m or 'SMOTE' in m 
                         else 'green' for m in methods]
                
                bars = ax.bar(range(len(methods)), values, color=colors, alpha=0.7)
                ax.set_xticks(range(len(methods)))
                ax.set_xticklabels(methods, rotation=45, ha='right')
                ax.set_title(metric.replace('_', ' ').title())
                ax.set_ylabel('Score')
                
                # 최고 성능 표시
                max_idx = np.argmax(values)
                ax.bar(max_idx, values[max_idx], color='gold', alpha=0.8)
        
        plt.tight_layout()
        plt.show()

# 불균형 데이터 생성
def create_imbalanced_dataset(n_samples=10000, imbalance_ratio=0.01, n_features=20):
    """극도로 불균형한 데이터셋 생성"""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=15,
        n_redundant=5,
        n_clusters_per_class=2,
        weights=[1-imbalance_ratio, imbalance_ratio],
        flip_y=0.05,
        random_state=42
    )
    return X, y

# 데이터 생성
print("1.1 극도로 불균형한 데이터셋 생성")
X_imb, y_imb = create_imbalanced_dataset(n_samples=10000, imbalance_ratio=0.02)

# 클래스 분포 확인
class_dist = Counter(y_imb)
print(f"클래스 분포: {class_dist}")
print(f"불균형 비율: {class_dist[1]/class_dist[0]:.4f}")

# 샘플링 방법 비교
sampling_analyzer = AdvancedSampling()

print("\n1.2 다양한 샘플링 기법 성능 비교")
sampling_results = sampling_analyzer.compare_sampling_methods(X_imb, y_imb)

# 결과 출력
print("\n샘플링 방법별 성능 요약:")
print(sampling_results[['method', 'balanced_accuracy', 'f1', 'roc_auc', 'matthews_corrcoef']].to_string())

# 시각화
sampling_analyzer.plot_sampling_comparison(X_imb, y_imb)
sampling_analyzer.plot_performance_comparison()

# 2. 비용 민감 학습 (Cost-Sensitive Learning)
print("\n\n2. 비용 민감 학습 (Cost-Sensitive Learning)")
print("-" * 50)

class CostSensitiveLearning:
    """비용 민감 학습 클래스"""
    
    def __init__(self):
        self.models = {}
        self.cost_matrices = {}
    
    def create_cost_matrix(self, false_positive_cost=1, false_negative_cost=10):
        """비용 행렬 생성"""
        # 비용 행렬: [[TN비용, FP비용], [FN비용, TP비용]]
        cost_matrix = np.array([
            [0, false_positive_cost],
            [false_negative_cost, 0]
        ])
        return cost_matrix
    
    def train_cost_sensitive_models(self, X_train, y_train, X_test, y_test):
        """비용 민감 모델 학습"""
        results = []
        
        # 클래스 가중치 계산
        class_counts = Counter(y_train)
        total_samples = len(y_train)
        
        # 다양한 가중치 전략
        weight_strategies = {
            'None': None,
            'Balanced': 'balanced',
            'Custom_1:5': {0: 1, 1: 5},
            'Custom_1:10': {0: 1, 1: 10},
            'Custom_1:20': {0: 1, 1: 20},
            'Custom_1:50': {0: 1, 1: 50},
            'Inverse_Freq': {
                0: total_samples / (2 * class_counts[0]),
                1: total_samples / (2 * class_counts[1])
            }
        }
        
        for strategy_name, class_weight in weight_strategies.items():
            print(f"학습 중: {strategy_name}")
            
            # 여러 모델에 대해 테스트
            models = {
                'LogisticRegression': LogisticRegression(
                    class_weight=class_weight, random_state=42, max_iter=1000
                ),
                'RandomForest': RandomForestClassifier(
                    class_weight=class_weight, random_state=42, n_estimators=100
                ),
                'GradientBoosting': GradientBoostingClassifier(
                    random_state=42, n_estimators=100
                )  # GradientBoosting은 sample_weight 사용
            }
            
            for model_name, model in models.items():
                # GradientBoosting 특별 처리
                if model_name == 'GradientBoosting' and class_weight is not None:
                    if isinstance(class_weight, dict):
                        sample_weights = np.array([class_weight.get(y, 1) for y in y_train])
                    elif class_weight == 'balanced':
                        sample_weights = np.array([
                            total_samples / (2 * class_counts[y]) for y in y_train
                        ])
                    else:
                        sample_weights = None
                    
                    if sample_weights is not None:
                        model.fit(X_train, y_train, sample_weight=sample_weights)
                    else:
                        model.fit(X_train, y_train)
                else:
                    model.fit(X_train, y_train)
                
                # 예측
                y_pred = model.predict(X_test)
                y_proba = model.predict_proba(X_test)[:, 1]
                
                # 성능 평가
                cm = confusion_matrix(y_test, y_pred)
                tn, fp, fn, tp = cm.ravel()
                
                # 비용 계산 (FN 비용을 더 높게)
                cost_matrix = self.create_cost_matrix(
                    false_positive_cost=1,
                    false_negative_cost=10
                )
                total_cost = fp * cost_matrix[0, 1] + fn * cost_matrix[1, 0]
                
                result = {
                    'strategy': strategy_name,
                    'model': model_name,
                    'accuracy': model.score(X_test, y_test),
                    'precision': precision_score(y_test, y_pred),
                    'recall': recall_score(y_test, y_pred),
                    'f1': f1_score(y_test, y_pred),
                    'roc_auc': roc_auc_score(y_test, y_proba),
                    'total_cost': total_cost,
                    'false_positives': fp,
                    'false_negatives': fn,
                    'true_positives': tp,
                    'true_negatives': tn
                }
                
                results.append(result)
        
        return pd.DataFrame(results)
    
    def plot_cost_analysis(self, results_df):
        """비용 분석 시각화"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        # 1. 전략별 총 비용
        pivot_cost = results_df.pivot(index='strategy', columns='model', values='total_cost')
        pivot_cost.plot(kind='bar', ax=axes[0, 0])
        axes[0, 0].set_title('전략별 총 비용')
        axes[0, 0].set_ylabel('총 비용')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. Recall vs Precision 트레이드오프
        for model in results_df['model'].unique():
            model_data = results_df[results_df['model'] == model]
            axes[0, 1].scatter(model_data['recall'], model_data['precision'], 
                             label=model, s=100, alpha=0.7)
            
            # 각 점에 전략 이름 표시
            for _, row in model_data.iterrows():
                if row['strategy'] in ['None', 'Balanced', 'Custom_1:20']:
                    axes[0, 1].annotate(row['strategy'][:10], 
                                      (row['recall'], row['precision']),
                                      fontsize=8, alpha=0.7)
        
        axes[0, 1].set_xlabel('Recall')
        axes[0, 1].set_ylabel('Precision')
        axes[0, 1].set_title('Recall vs Precision')
        axes[0, 1].legend()
        
        # 3. F1 Score 비교
        pivot_f1 = results_df.pivot(index='strategy', columns='model', values='f1')
        pivot_f1.plot(kind='bar', ax=axes[0, 2])
        axes[0, 2].set_title('F1 Score 비교')
        axes[0, 2].set_ylabel('F1 Score')
        axes[0, 2].tick_params(axis='x', rotation=45)
        
        # 4. False Negatives vs False Positives
        axes[1, 0].scatter(results_df['false_positives'], results_df['false_negatives'],
                          c=results_df['total_cost'], cmap='viridis', s=100, alpha=0.7)
        axes[1, 0].set_xlabel('False Positives')
        axes[1, 0].set_ylabel('False Negatives')
        axes[1, 0].set_title('FP vs FN (색상: 총 비용)')
        plt.colorbar(axes[1, 0].collections[0], ax=axes[1, 0])
        
        # 5. ROC-AUC 비교
        pivot_auc = results_df.pivot(index='strategy', columns='model', values='roc_auc')
        pivot_auc.plot(kind='bar', ax=axes[1, 1])
        axes[1, 1].set_title('ROC-AUC 비교')
        axes[1, 1].set_ylabel('ROC-AUC')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        # 6. 비용 효율성 (F1/Cost)
        results_df['cost_efficiency'] = results_df['f1'] / (results_df['total_cost'] + 1)
        pivot_eff = results_df.pivot(index='strategy', columns='model', values='cost_efficiency')
        pivot_eff.plot(kind='bar', ax=axes[1, 2])
        axes[1, 2].set_title('비용 효율성 (F1/Cost)')
        axes[1, 2].set_ylabel('효율성')
        axes[1, 2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()

# 비용 민감 학습 실습
print("2.1 비용 민감 모델 학습")

# 데이터 분할
X_train, X_test, y_train, y_test = train_test_split(
    X_imb, y_imb, test_size=0.3, random_state=42, stratify=y_imb
)

# 스케일링
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 비용 민감 학습
cost_analyzer = CostSensitiveLearning()
cost_results = cost_analyzer.train_cost_sensitive_models(
    X_train_scaled, y_train, X_test_scaled, y_test
)

print("\n비용 민감 학습 결과:")
print(cost_results[['strategy', 'model', 'recall', 'precision', 'f1', 'total_cost']].to_string())

# 시각화
cost_analyzer.plot_cost_analysis(cost_results)

# 3. 임계값 조정 기법
print("\n\n3. 임계값 조정 기법")
print("-" * 50)

class ThresholdOptimization:
    """임계값 최적화 클래스"""
    
    def __init__(self):
        self.optimal_thresholds = {}
    
    def find_optimal_threshold(self, y_true, y_scores, metric='f1'):
        """최적 임계값 찾기"""
        thresholds = np.linspace(0, 1, 100)
        scores = []
        
        for threshold in thresholds:
            y_pred = (y_scores >= threshold).astype(int)
            
            if metric == 'f1':
                score = f1_score(y_true, y_pred)
            elif metric == 'precision':
                score = precision_score(y_true, y_pred, zero_division=0)
            elif metric == 'recall':
                score = recall_score(y_true, y_pred)
            elif metric == 'balanced_accuracy':
                score = balanced_accuracy_score(y_true, y_pred)
            elif metric == 'matthews':
                score = matthews_corrcoef(y_true, y_pred)
            elif metric == 'custom_cost':
                cm = confusion_matrix(y_true, y_pred)
                if cm.size == 4:
                    tn, fp, fn, tp = cm.ravel()
                    # 비용: FP * 1 + FN * 10
                    score = -(fp * 1 + fn * 10)  # 음수로 변환 (최대화를 위해)
                else:
                    score = 0
            else:
                score = 0
            
            scores.append(score)
        
        optimal_idx = np.argmax(scores)
        optimal_threshold = thresholds[optimal_idx]
        optimal_score = scores[optimal_idx]
        
        return optimal_threshold, optimal_score, thresholds, scores
    
    def plot_threshold_analysis(self, y_true, y_scores):
        """임계값 분석 시각화"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        metrics = ['f1', 'precision', 'recall', 'balanced_accuracy', 'matthews', 'custom_cost']
        
        for idx, metric in enumerate(metrics):
            ax = axes[idx // 3, idx % 3]
            
            threshold, score, thresholds, scores = self.find_optimal_threshold(
                y_true, y_scores, metric=metric
            )
            
            ax.plot(thresholds, scores, 'b-', linewidth=2)
            ax.axvline(x=threshold, color='r', linestyle='--', 
                      label=f'최적: {threshold:.3f}')
            ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5, 
                      label='기본값: 0.5')
            
            metric_name = metric.replace('_', ' ').title()
            if metric == 'custom_cost':
                metric_name = 'Cost (FP + 10×FN)'
                ax.set_ylabel('Negative Cost')
            else:
                ax.set_ylabel('Score')
            
            ax.set_title(f'{metric_name}\n최적 점수: {score:.3f}')
            ax.set_xlabel('Threshold')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return {metric: self.find_optimal_threshold(y_true, y_scores, metric)[0] 
                for metric in metrics}
    
    def plot_pr_roc_curves(self, y_true, y_scores):
        """PR 커브와 ROC 커브 시각화"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # 1. ROC 커브
        fpr, tpr, roc_thresholds = roc_curve(y_true, y_scores)
        roc_auc = roc_auc_score(y_true, y_scores)
        
        axes[0].plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC = {roc_auc:.3f})')
        axes[0].plot([0, 1], [0, 1], 'r--', alpha=0.5)
        
        # 최적 임계값 표시 (Youden's J)
        j_scores = tpr - fpr
        optimal_idx = np.argmax(j_scores)
        optimal_threshold_roc = roc_thresholds[optimal_idx]
        
        axes[0].scatter(fpr[optimal_idx], tpr[optimal_idx], 
                       color='red', s=100, zorder=5,
                       label=f'최적 (θ={optimal_threshold_roc:.3f})')
        
        axes[0].set_xlabel('False Positive Rate')
        axes[0].set_ylabel('True Positive Rate')
        axes[0].set_title('ROC Curve')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 2. Precision-Recall 커브
        precision, recall, pr_thresholds = precision_recall_curve(y_true, y_scores)
        avg_precision = average_precision_score(y_true, y_scores)
        
        axes[1].plot(recall, precision, 'b-', linewidth=2, 
                    label=f'PR (AP = {avg_precision:.3f})')
        
        # F1 최대화 지점 찾기
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
        optimal_idx = np.argmax(f1_scores[:-1])  # 마지막 요소 제외
        optimal_threshold_pr = pr_thresholds[optimal_idx]
        
        axes[1].scatter(recall[optimal_idx], precision[optimal_idx], 
                       color='red', s=100, zorder=5,
                       label=f'최적 F1 (θ={optimal_threshold_pr:.3f})')
        
        axes[1].set_xlabel('Recall')
        axes[1].set_ylabel('Precision')
        axes[1].set_title('Precision-Recall Curve')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # 3. 임계값별 Precision, Recall, F1
        thresholds_plot = np.linspace(0.1, 0.9, 50)
        precisions = []
        recalls = []
        f1s = []
        
        for thresh in thresholds_plot:
            y_pred = (y_scores >= thresh).astype(int)
            precisions.append(precision_score(y_true, y_pred, zero_division=0))
            recalls.append(recall_score(y_true, y_pred))
            f1s.append(f1_score(y_true, y_pred))
        
        axes[2].plot(thresholds_plot, precisions, 'b-', label='Precision')
        axes[2].plot(thresholds_plot, recalls, 'g-', label='Recall')
        axes[2].plot(thresholds_plot, f1s, 'r-', linewidth=2, label='F1')
        
        axes[2].set_xlabel('Threshold')
        axes[2].set_ylabel('Score')
        axes[2].set_title('Metrics vs Threshold')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

# 임계값 최적화 실습
print("3.1 임계값 최적화 분석")

# 기본 모델 학습 (클래스 가중치 없이)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# 확률 예측
y_scores = model.predict_proba(X_test_scaled)[:, 1]

# 임계값 분석
threshold_optimizer = ThresholdOptimization()
optimal_thresholds = threshold_optimizer.plot_threshold_analysis(y_test, y_scores)

print("\n최적 임계값:")
for metric, threshold in optimal_thresholds.items():
    print(f"{metric}: {threshold:.3f}")

# PR 및 ROC 커브
threshold_optimizer.plot_pr_roc_curves(y_test, y_scores)

# 4. 앙상블 기반 불균형 처리
print("\n\n4. 앙상블 기반 불균형 처리")
print("-" * 50)

class ImbalancedEnsemble:
    """불균형 데이터를 위한 앙상블 클래스"""
    
    def __init__(self):
        self.models = {}
    
    def create_balanced_ensemble(self, n_estimators=10):
        """균형 잡힌 앙상블 생성"""
        from sklearn.base import clone
        
        class BalancedEnsemble:
            def __init__(self, base_estimator, n_estimators=10):
                self.base_estimator = base_estimator
                self.n_estimators = n_estimators
                self.estimators_ = []
                self.samplers_ = []
            
            def fit(self, X, y):
                self.estimators_ = []
                self.samplers_ = []
                
                for i in range(self.n_estimators):
                    # 각 추정기마다 다른 샘플링 방법 사용
                    if i % 3 == 0:
                        sampler = SMOTE(random_state=i)
                    elif i % 3 == 1:
                        sampler = ADASYN(random_state=i)
                    else:
                        sampler = BorderlineSMOTE(random_state=i)
                    
                    # 리샘플링
                    X_resampled, y_resampled = sampler.fit_resample(X, y)
                    
                    # 모델 학습
                    estimator = clone(self.base_estimator)
                    estimator.fit(X_resampled, y_resampled)
                    
                    self.estimators_.append(estimator)
                    self.samplers_.append(sampler)
                
                return self
            
            def predict_proba(self, X):
                # 모든 추정기의 예측 평균
                predictions = np.array([
                    est.predict_proba(X) for est in self.estimators_
                ])
                return np.mean(predictions, axis=0)
            
            def predict(self, X):
                proba = self.predict_proba(X)
                return np.argmax(proba, axis=1)
        
        return BalancedEnsemble
    
    def compare_ensemble_methods(self, X_train, y_train, X_test, y_test):
        """다양한 앙상블 방법 비교"""
        results = []
        
        # 앙상블 방법들
        ensembles = {
            'BalancedRandomForest': BalancedRandomForestClassifier(
                n_estimators=100, random_state=42
            ),
            'BalancedBagging': BalancedBaggingClassifier(
                n_estimators=100, random_state=42
            ),
            'CustomBalancedEnsemble': self.create_balanced_ensemble()(
                base_estimator=DecisionTreeClassifier(max_depth=5, random_state=42),
                n_estimators=20
            ),
            'StandardRandomForest': RandomForestClassifier(
                n_estimators=100, random_state=42, class_weight='balanced'
            )
        }
        
        for name, ensemble in ensembles.items():
            print(f"학습 중: {name}")
            
            # 학습
            ensemble.fit(X_train, y_train)
            
            # 예측
            y_pred = ensemble.predict(X_test)
            y_proba = ensemble.predict_proba(X_test)[:, 1]
            
            # 성능 평가
            result = {
                'method': name,
                'accuracy': np.mean(y_pred == y_test),
                'precision': precision_score(y_test, y_pred),
                'recall': recall_score(y_test, y_pred),
                'f1': f1_score(y_test, y_pred),
                'roc_auc': roc_auc_score(y_test, y_proba),
                'avg_precision': average_precision_score(y_test, y_proba),
                'balanced_accuracy': balanced_accuracy_score(y_test, y_pred)
            }
            
            results.append(result)
        
        return pd.DataFrame(results)

# 앙상블 실습
print("4.1 앙상블 방법 비교")

ensemble_analyzer = ImbalancedEnsemble()
ensemble_results = ensemble_analyzer.compare_ensemble_methods(
    X_train_scaled, y_train, X_test_scaled, y_test
)

print("\n앙상블 방법 성능:")
print(ensemble_results.to_string())

# 5. 의료 진단 데이터 시뮬레이션
print("\n\n5. 실제 사례: 의료 진단 데이터 분석")
print("-" * 50)

def create_medical_diagnosis_data(n_samples=10000, disease_rate=0.005):
    """의료 진단 데이터 시뮬레이션"""
    np.random.seed(42)
    
    n_diseased = int(n_samples * disease_rate)
    n_healthy = n_samples - n_diseased
    
    # 건강한 환자 데이터
    healthy_features = {
        'age': np.random.normal(45, 15, n_healthy),
        'blood_pressure': np.random.normal(120, 15, n_healthy),
        'cholesterol': np.random.normal(200, 30, n_healthy),
        'glucose': np.random.normal(90, 10, n_healthy),
        'bmi': np.random.normal(25, 4, n_healthy),
        'heart_rate': np.random.normal(70, 10, n_healthy),
        'exercise_hours': np.random.gamma(2, 2, n_healthy),
        'smoking_years': np.random.exponential(2, n_healthy) * np.random.binomial(1, 0.2, n_healthy)
    }
    
    # 질병 환자 데이터 (더 극단적인 값)
    disease_features = {
        'age': np.random.normal(55, 12, n_diseased),
        'blood_pressure': np.random.normal(145, 20, n_diseased),
        'cholesterol': np.random.normal(250, 40, n_diseased),
        'glucose': np.random.normal(110, 20, n_diseased),
        'bmi': np.random.normal(30, 5, n_diseased),
        'heart_rate': np.random.normal(85, 15, n_diseased),
        'exercise_hours': np.random.gamma(1, 1, n_diseased),
        'smoking_years': np.random.exponential(5, n_diseased) * np.random.binomial(1, 0.6, n_diseased)
    }
    
    # 데이터 결합
    feature_names = list(healthy_features.keys())
    X_healthy = np.column_stack([healthy_features[f] for f in feature_names])
    X_disease = np.column_stack([disease_features[f] for f in feature_names])
    
    X = np.vstack([X_healthy, X_disease])
    y = np.hstack([np.zeros(n_healthy), np.ones(n_diseased)])
    
    # 순서 섞기
    shuffle_idx = np.random.permutation(len(X))
    X = X[shuffle_idx]
    y = y[shuffle_idx]
    
    return X, y, feature_names

def medical_diagnosis_analysis(X, y, feature_names):
    """의료 진단 데이터 종합 분석"""
    # 데이터 분할
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # 스케일링
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 다양한 접근법 비교
    approaches = {
        'Baseline': {
            'sampler': None,
            'model': LogisticRegression(random_state=42),
            'threshold': 0.5
        },
        'SMOTE + RF': {
            'sampler': SMOTE(random_state=42),
            'model': RandomForestClassifier(n_estimators=100, random_state=42),
            'threshold': 0.5
        },
        'Cost-Sensitive': {
            'sampler': None,
            'model': RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42),
            'threshold': 0.5
        },
        'Threshold-Optimized': {
            'sampler': None,
            'model': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'threshold': None  # 최적화될 예정
        },
        'Ensemble': {
            'sampler': None,
            'model': BalancedRandomForestClassifier(n_estimators=100, random_state=42),
            'threshold': 0.5
        }
    }
    
    results = []
    
    for approach_name, config in approaches.items():
        print(f"\n처리 중: {approach_name}")
        
        # 샘플링
        if config['sampler'] is not None:
            X_train_processed, y_train_processed = config['sampler'].fit_resample(
                X_train_scaled, y_train
            )
        else:
            X_train_processed, y_train_processed = X_train_scaled, y_train
        
        # 모델 학습
        model = config['model']
        model.fit(X_train_processed, y_train_processed)
        
        # 예측 확률
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        # 임계값 최적화
        if config['threshold'] is None:
            # F1 최적화
            threshold_optimizer = ThresholdOptimization()
            optimal_threshold, _, _, _ = threshold_optimizer.find_optimal_threshold(
                y_test, y_proba, metric='f1'
            )
            threshold = optimal_threshold
        else:
            threshold = config['threshold']
        
        # 예측
        y_pred = (y_proba >= threshold).astype(int)
        
        # 성능 평가
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        result = {
            'approach': approach_name,
            'threshold': threshold,
            'accuracy': np.mean(y_pred == y_test),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'specificity': tn / (tn + fp),
            'f1': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_proba),
            'false_positives': fp,
            'false_negatives': fn,
            'true_positives': tp,
            'true_negatives': tn
        }
        
        results.append(result)
    
    results_df = pd.DataFrame(results)
    
    # 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. 성능 지표 비교
    metrics = ['recall', 'precision', 'f1', 'specificity']
    x = np.arange(len(results_df))
    width = 0.2
    
    for i, metric in enumerate(metrics):
        axes[0, 0].bar(x + i * width, results_df[metric], width, label=metric)
    
    axes[0, 0].set_xlabel('Approach')
    axes[0, 0].set_xticks(x + width * 1.5)
    axes[0, 0].set_xticklabels(results_df['approach'], rotation=45, ha='right')
    axes[0, 0].set_ylabel('Score')
    axes[0, 0].set_title('성능 지표 비교')
    axes[0, 0].legend()
    
    # 2. False Positives vs False Negatives
    axes[0, 1].scatter(results_df['false_positives'], results_df['false_negatives'], s=100)
    for i, approach in enumerate(results_df['approach']):
        axes[0, 1].annotate(approach, 
                          (results_df.iloc[i]['false_positives'], 
                           results_df.iloc[i]['false_negatives']))
    axes[0, 1].set_xlabel('False Positives (건강한 사람을 환자로)')
    axes[0, 1].set_ylabel('False Negatives (환자를 건강으로)')
    axes[0, 1].set_title('오분류 비교')
    
    # 3. ROC 커브
    for _, row in results_df.iterrows():
        approach_config = approaches[row['approach']]
        model = approach_config['model']
        
        if approach_config['sampler'] is not None:
            X_train_proc, y_train_proc = approach_config['sampler'].fit_resample(
                X_train_scaled, y_train
            )
        else:
            X_train_proc, y_train_proc = X_train_scaled, y_train
        
        model.fit(X_train_proc, y_train_proc)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        axes[0, 2].plot(fpr, tpr, label=f"{row['approach']} (AUC={row['roc_auc']:.3f})")
    
    axes[0, 2].plot([0, 1], [0, 1], 'k--', alpha=0.5)
    axes[0, 2].set_xlabel('False Positive Rate')
    axes[0, 2].set_ylabel('True Positive Rate')
    axes[0, 2].set_title('ROC 커브')
    axes[0, 2].legend()
    
    # 4. 임계값 영향
    axes[1, 0].bar(results_df['approach'], results_df['threshold'])
    axes[1, 0].set_xlabel('Approach')
    axes[1, 0].set_ylabel('Threshold')
    axes[1, 0].set_title('사용된 임계값')
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # 5. 혼동 행렬 히트맵 (최고 성능 모델)
    best_approach_idx = results_df['f1'].idxmax()
    best_approach = results_df.iloc[best_approach_idx]
    
    cm = np.array([[best_approach['true_negatives'], best_approach['false_positives']],
                   [best_approach['false_negatives'], best_approach['true_positives']]])
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 1])
    axes[1, 1].set_title(f'혼동 행렬 - {best_approach["approach"]}')
    axes[1, 1].set_xlabel('예측')
    axes[1, 1].set_ylabel('실제')
    
    # 6. 성능 요약
    axes[1, 2].axis('off')
    summary_text = f"최고 성능: {best_approach['approach']}\n\n"
    summary_text += f"Recall (민감도): {best_approach['recall']:.3f}\n"
    summary_text += f"Specificity (특이도): {best_approach['specificity']:.3f}\n"
    summary_text += f"Precision (정밀도): {best_approach['precision']:.3f}\n"
    summary_text += f"F1 Score: {best_approach['f1']:.3f}\n"
    summary_text += f"ROC-AUC: {best_approach['roc_auc']:.3f}\n\n"
    summary_text += f"False Negatives: {best_approach['false_negatives']:.0f}\n"
    summary_text += f"False Positives: {best_approach['false_positives']:.0f}"
    
    axes[1, 2].text(0.1, 0.5, summary_text, fontsize=12, verticalalignment='center')
    axes[1, 2].set_title('성능 요약')
    
    plt.tight_layout()
    plt.show()
    
    return results_df

# 의료 진단 데이터 생성 및 분석
print("5.1 의료 진단 데이터 생성")
X_medical, y_medical, medical_features = create_medical_diagnosis_data(
    n_samples=10000, disease_rate=0.01
)

print(f"전체 환자: {len(X_medical):,}명")
print(f"건강한 환자: {np.sum(y_medical == 0):,}명")
print(f"질병 환자: {np.sum(y_medical == 1):,}명")
print(f"질병 유병률: {np.mean(y_medical)*100:.2f}%")

print("\n5.2 종합 분석 수행")
medical_results = medical_diagnosis_analysis(X_medical, y_medical, medical_features)

print("\n접근법별 성능 요약:")
print(medical_results[['approach', 'recall', 'specificity', 'precision', 'f1', 'roc_auc']].to_string())

print("\n" + "="*60)
print("Week 4: 불균형 데이터 처리 완료!")
print("="*60)

print("\n주요 학습 내용:")
print("1. 다양한 샘플링 기법 (SMOTE, ADASYN, BorderlineSMOTE)")
print("2. 비용 민감 학습과 클래스 가중치 전략")
print("3. 임계값 최적화 기법")
print("4. 앙상블 기반 불균형 처리")
print("5. 의료 진단 문제에서의 실제 적용")

print("\n실무 활용 팁:")
print("• 문제의 비즈니스 맥락을 고려한 평가 지표 선택")
print("• False Negative와 False Positive의 비용 차이 고려")
print("• 여러 기법을 조합한 하이브리드 접근법 활용")
print("• 도메인 전문가와 협력하여 적절한 임계값 설정")