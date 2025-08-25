"""
머신러닝 기초 - 5주차: 성능 평가 지표 (Evaluation Metrics)
========================================================

머신러닝 모델의 성능을 정확하게 평가하는 것은 모델 선택과 개선에 핵심적입니다.
분류와 회귀 문제에 따라 다양한 평가 지표가 사용됩니다.

주요 학습 내용:
1. 분류 평가 지표 (정확도, 정밀도, 재현율, F1-점수)
2. 회귀 평가 지표 (MSE, MAE, R²)
3. 혼동행렬과 분류 리포트
4. 교차검증과 홀드아웃 검증
5. 불균형 데이터셋 평가
6. 통계적 유의성 검정

필요한 라이브러리:
pip install scikit-learn pandas numpy matplotlib seaborn scipy
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer, load_diabetes, make_classification, make_regression
from sklearn.model_selection import (
    train_test_split, cross_val_score, StratifiedKFold, KFold,
    validation_curve, learning_curve
)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score,
    mean_absolute_percentage_error
)
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("머신러닝 기초 - 5주차: 성능 평가 지표")
print("=" * 60)

# 1. 분류 평가 지표 기초
print("\n1. 분류 평가 지표 기초")
print("=" * 50)

def demonstrate_classification_metrics():
    """분류 평가 지표 시연"""
    
    print("분류 성능 평가의 기본:")
    print("  True Positive (TP): 실제 양성을 양성으로 예측")
    print("  True Negative (TN): 실제 음성을 음성으로 예측")
    print("  False Positive (FP): 실제 음성을 양성으로 예측 (Type I 오류)")
    print("  False Negative (FN): 실제 양성을 음성으로 예측 (Type II 오류)")
    print()
    
    print("주요 평가 지표:")
    metrics_definitions = {
        "정확도 (Accuracy)": "(TP + TN) / (TP + TN + FP + FN)",
        "정밀도 (Precision)": "TP / (TP + FP) - 양성 예측 중 실제 양성 비율",
        "재현율 (Recall/Sensitivity)": "TP / (TP + FN) - 실제 양성 중 예측한 양성 비율",
        "특이도 (Specificity)": "TN / (TN + FP) - 실제 음성 중 예측한 음성 비율",
        "F1-점수": "2 × (Precision × Recall) / (Precision + Recall)"
    }
    
    for metric, definition in metrics_definitions.items():
        print(f"  {metric}: {definition}")
    print()
    
    # 예제 데이터로 각 지표 계산
    def calculate_metrics_manually(y_true, y_pred):
        """수동으로 지표 계산"""
        tp = np.sum((y_true == 1) & (y_pred == 1))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn,
            'Accuracy': accuracy, 'Precision': precision, 
            'Recall': recall, 'Specificity': specificity, 'F1': f1
        }
    
    # 간단한 예제 시나리오들
    scenarios = {
        "완벽한 분류기": {
            'y_true': np.array([0, 0, 1, 1, 0, 1, 1, 0, 0, 1]),
            'y_pred': np.array([0, 0, 1, 1, 0, 1, 1, 0, 0, 1])
        },
        "높은 정밀도, 낮은 재현율": {
            'y_true': np.array([0, 0, 1, 1, 0, 1, 1, 0, 0, 1]),
            'y_pred': np.array([0, 0, 0, 1, 0, 0, 1, 0, 0, 0])  # 보수적 예측
        },
        "낮은 정밀도, 높은 재현율": {
            'y_true': np.array([0, 0, 1, 1, 0, 1, 1, 0, 0, 1]),
            'y_pred': np.array([1, 1, 1, 1, 1, 1, 1, 0, 0, 1])  # 공격적 예측
        },
        "균형 잡힌 분류기": {
            'y_true': np.array([0, 0, 1, 1, 0, 1, 1, 0, 0, 1]),
            'y_pred': np.array([0, 0, 1, 1, 0, 1, 0, 0, 1, 1])  # 적당한 예측
        }
    }
    
    print("다양한 시나리오별 성능 지표:")
    scenario_results = {}
    
    for scenario_name, data in scenarios.items():
        metrics = calculate_metrics_manually(data['y_true'], data['y_pred'])
        scenario_results[scenario_name] = metrics
        
        print(f"\\n{scenario_name}:")
        print(f"  실제: {data['y_true']}")
        print(f"  예측: {data['y_pred']}")
        print(f"  TP={metrics['TP']}, TN={metrics['TN']}, FP={metrics['FP']}, FN={metrics['FN']}")
        print(f"  정확도: {metrics['Accuracy']:.3f}")
        print(f"  정밀도: {metrics['Precision']:.3f}")
        print(f"  재현율: {metrics['Recall']:.3f}")
        print(f"  F1-점수: {metrics['F1']:.3f}")
    
    # 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('분류 평가 지표 비교', fontsize=16)
    
    # 지표별 비교
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1']
    scenario_names = list(scenario_results.keys())
    
    for i, metric in enumerate(metrics_names):
        ax = axes[i//2, i%2] if i < 4 else None
        if ax is not None:
            values = [scenario_results[scenario][metric] for scenario in scenario_names]
            bars = ax.bar(scenario_names, values, alpha=0.7)
            ax.set_ylabel(metric)
            ax.set_title(f'{metric} 비교')
            ax.set_ylim(0, 1.1)
            
            # 값 표시
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                       f'{value:.3f}', ha='center', va='bottom', fontsize=9)
            
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3)
    
    # 혼동행렬들
    for i, (scenario_name, data) in enumerate(scenarios.items()):
        if i < 2:  # 처음 두 시나리오만
            ax = axes[i, 2]
            cm = confusion_matrix(data['y_true'], data['y_pred'])
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=['음성', '양성'], yticklabels=['음성', '양성'], ax=ax)
            ax.set_title(f'혼동행렬: {scenario_name}')
            ax.set_xlabel('예측')
            ax.set_ylabel('실제')
    
    plt.tight_layout()
    plt.show()
    
    return scenario_results

scenario_metrics = demonstrate_classification_metrics()

# 2. 혼동행렬 심화 분석
print("\n2. 혼동행렬 심화 분석")
print("=" * 50)

def demonstrate_confusion_matrix():
    """혼동행렬 심화 분석"""
    
    print("혼동행렬의 활용:")
    print("  - 모델의 예측 패턴 파악")
    print("  - 클래스별 성능 분석")
    print("  - 오분류 패턴 식별")
    print("  - 비용 기반 평가")
    print()
    
    # 유방암 데이터 사용
    cancer = load_breast_cancer()
    X, y = cancer.data, cancer.target
    
    # 데이터 분할
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, 
                                                        random_state=42, stratify=y)
    
    # 여러 모델 훈련
    models = {
        '로지스틱 회귀': LogisticRegression(random_state=42, max_iter=1000),
        '결정트리': DecisionTreeClassifier(random_state=42, max_depth=5),
        '랜덤포레스트': RandomForestClassifier(n_estimators=100, random_state=42),
        'k-NN': KNeighborsClassifier(n_neighbors=5)
    }
    
    model_results = {}
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # 다양한 지표 계산
        cm = confusion_matrix(y_test, y_pred)
        
        model_results[name] = {
            'model': model,
            'y_pred': y_pred,
            'y_proba': y_proba,
            'confusion_matrix': cm,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'specificity': cm[0, 0] / (cm[0, 0] + cm[0, 1]) if (cm[0, 0] + cm[0, 1]) > 0 else 0
        }
    
    print("모델별 성능 비교:")
    performance_df = pd.DataFrame({
        name: {
            '정확도': results['accuracy'],
            '정밀도': results['precision'],
            '재현율': results['recall'],
            'F1-점수': results['f1'],
            '특이도': results['specificity']
        }
        for name, results in model_results.items()
    }).round(3)
    
    print(performance_df)
    print()
    
    # 혼동행렬 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('모델별 혼동행렬과 성능 분석', fontsize=16)
    
    # 혼동행렬들
    for i, (name, results) in enumerate(list(model_results.items())[:4]):
        row, col = i // 2, i % 2
        ax = axes[row, col]
        
        cm = results['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['악성', '양성'], yticklabels=['악성', '양성'], ax=ax)
        ax.set_title(f'{name}\\n정확도: {results["accuracy"]:.3f}')
        ax.set_xlabel('예측')
        ax.set_ylabel('실제')
    
    # 성능 지표 비교
    ax = axes[0, 2]
    performance_df.T.plot(kind='bar', ax=ax, alpha=0.7)
    ax.set_title('모델별 성능 지표')
    ax.set_ylabel('점수')
    ax.tick_params(axis='x', rotation=45)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    
    # 정밀도-재현율 트레이드오프
    ax = axes[1, 2]
    precisions = [results['precision'] for results in model_results.values()]
    recalls = [results['recall'] for results in model_results.values()]
    model_names = list(model_results.keys())
    
    scatter = ax.scatter(recalls, precisions, s=100, alpha=0.7)
    for i, name in enumerate(model_names):
        ax.annotate(name, (recalls[i], precisions[i]), 
                   xytext=(5, 5), textcoords='offset points', fontsize=9)
    
    ax.set_xlabel('재현율')
    ax.set_ylabel('정밀도')
    ax.set_title('정밀도-재현율 트레이드오프')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    
    plt.tight_layout()
    plt.show()
    
    # 오분류 분석
    print("오분류 분석 (로지스틱 회귀):")
    lr_results = model_results['로지스틱 회귀']
    cm = lr_results['confusion_matrix']
    
    print(f"  총 테스트 샘플: {len(y_test)}")
    print(f"  True Negatives (TN): {cm[0,0]} - 악성을 악성으로 정확히 예측")
    print(f"  False Positives (FP): {cm[0,1]} - 악성을 양성으로 잘못 예측")
    print(f"  False Negatives (FN): {cm[1,0]} - 양성을 악성으로 잘못 예측")
    print(f"  True Positives (TP): {cm[1,1]} - 양성을 양성으로 정확히 예측")
    
    # 오분류된 샘플들의 확률 분석
    y_pred_lr = lr_results['y_pred']
    y_proba_lr = lr_results['y_proba']
    
    # False Positive 분석
    fp_indices = np.where((y_test == 0) & (y_pred_lr == 1))[0]
    fn_indices = np.where((y_test == 1) & (y_pred_lr == 0))[0]
    
    if len(fp_indices) > 0:
        fp_probabilities = y_proba_lr[fp_indices]
        print(f"\\n  False Positive 확률 분포: {np.mean(fp_probabilities):.3f} ± {np.std(fp_probabilities):.3f}")
        print(f"  False Positive 확률 범위: {np.min(fp_probabilities):.3f} ~ {np.max(fp_probabilities):.3f}")
    
    if len(fn_indices) > 0:
        fn_probabilities = y_proba_lr[fn_indices]
        print(f"  False Negative 확률 분포: {np.mean(fn_probabilities):.3f} ± {np.std(fn_probabilities):.3f}")
        print(f"  False Negative 확률 범위: {np.min(fn_probabilities):.3f} ~ {np.max(fn_probabilities):.3f}")
    
    return model_results, y_test

model_results, y_test_cancer = demonstrate_confusion_matrix()

# 3. ROC 곡선과 AUC 심화
print("\n3. ROC 곡선과 AUC 심화")
print("=" * 50)

def demonstrate_roc_auc_advanced():
    """ROC 곡선과 AUC 심화 분석"""
    
    print("ROC 곡선 심화:")
    print("  - ROC: Receiver Operating Characteristic")
    print("  - X축: False Positive Rate = FP / (FP + TN)")
    print("  - Y축: True Positive Rate = TP / (TP + FN) = Recall")
    print("  - AUC: Area Under the Curve (0.5 ~ 1.0)")
    print()
    print("  AUC 해석:")
    print("    - 0.5: 무작위 분류기")
    print("    - 0.6-0.7: 나쁨")
    print("    - 0.7-0.8: 보통")
    print("    - 0.8-0.9: 좋음")
    print("    - 0.9-1.0: 매우 좋음")
    print()
    
    # 불균형 데이터 생성
    np.random.seed(42)
    X_imbalanced, y_imbalanced = make_classification(
        n_samples=2000, n_features=10, n_redundant=0,
        n_clusters_per_class=1, weights=[0.9, 0.1], random_state=42
    )
    
    X_train_imb, X_test_imb, y_train_imb, y_test_imb = train_test_split(
        X_imbalanced, y_imbalanced, test_size=0.3, random_state=42, stratify=y_imbalanced
    )
    
    print(f"불균형 데이터:")
    print(f"  훈련 세트 클래스 분포: {np.bincount(y_train_imb)}")
    print(f"  테스트 세트 클래스 분포: {np.bincount(y_test_imb)}")
    print()
    
    # 다양한 모델로 ROC 분석
    models_roc = {
        '로지스틱 회귀': LogisticRegression(random_state=42),
        '결정트리': DecisionTreeClassifier(random_state=42, max_depth=5),
        '랜덤포레스트': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM': SVC(probability=True, random_state=42)
    }
    
    plt.figure(figsize=(16, 12))
    
    # ROC 곡선
    plt.subplot(2, 3, 1)
    
    roc_results = {}
    
    for name, model in models_roc.items():
        model.fit(X_train_imb, y_train_imb)
        
        if hasattr(model, 'predict_proba'):
            y_proba = model.predict_proba(X_test_imb)[:, 1]
        else:
            y_proba = model.decision_function(X_test_imb)
        
        # ROC 곡선 계산
        fpr, tpr, thresholds = roc_curve(y_test_imb, y_proba)
        roc_auc = auc(fpr, tpr)
        
        roc_results[name] = {
            'fpr': fpr, 'tpr': tpr, 'thresholds': thresholds,
            'auc': roc_auc, 'y_proba': y_proba
        }
        
        plt.plot(fpr, tpr, linewidth=2, label=f'{name} (AUC = {roc_auc:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='무작위 분류기 (AUC = 0.5)')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC 곡선 (불균형 데이터)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Precision-Recall 곡선
    plt.subplot(2, 3, 2)
    
    for name, model in models_roc.items():
        y_proba = roc_results[name]['y_proba']
        precision, recall, _ = precision_recall_curve(y_test_imb, y_proba)
        avg_precision = np.trapz(precision, recall)
        
        plt.plot(recall, precision, linewidth=2, 
                label=f'{name} (AP = {avg_precision:.3f})')
    
    # 기준선 (랜덤 분류기)
    baseline = np.sum(y_test_imb) / len(y_test_imb)
    plt.axhline(y=baseline, color='k', linestyle='--', 
               label=f'베이스라인 (AP = {baseline:.3f})')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall 곡선')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # AUC 비교
    plt.subplot(2, 3, 3)
    auc_scores = [roc_results[name]['auc'] for name in models_roc.keys()]
    model_names = list(models_roc.keys())
    
    bars = plt.bar(model_names, auc_scores, alpha=0.7)
    plt.ylabel('AUC')
    plt.title('모델별 AUC 비교')
    plt.ylim(0, 1.1)
    
    for bar, score in zip(bars, auc_scores):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{score:.3f}', ha='center', va='bottom')
    
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    
    # 임계값에 따른 성능 변화 (최고 AUC 모델)
    best_model_name = max(roc_results.keys(), key=lambda x: roc_results[x]['auc'])
    best_results = roc_results[best_model_name]
    
    plt.subplot(2, 3, 4)
    
    # 다양한 임계값에서 성능 계산
    thresholds_analysis = np.linspace(0, 1, 50)
    accuracies = []
    precisions = []
    recalls = []
    f1_scores = []
    
    y_proba_best = best_results['y_proba']
    
    for threshold in thresholds_analysis:
        y_pred_threshold = (y_proba_best >= threshold).astype(int)
        
        if len(np.unique(y_pred_threshold)) > 1:
            accuracies.append(accuracy_score(y_test_imb, y_pred_threshold))
            precisions.append(precision_score(y_test_imb, y_pred_threshold, zero_division=0))
            recalls.append(recall_score(y_test_imb, y_pred_threshold, zero_division=0))
            f1_scores.append(f1_score(y_test_imb, y_pred_threshold, zero_division=0))
        else:
            accuracies.append(0)
            precisions.append(0)
            recalls.append(0)
            f1_scores.append(0)
    
    plt.plot(thresholds_analysis, accuracies, label='정확도', linewidth=2)
    plt.plot(thresholds_analysis, precisions, label='정밀도', linewidth=2)
    plt.plot(thresholds_analysis, recalls, label='재현율', linewidth=2)
    plt.plot(thresholds_analysis, f1_scores, label='F1-점수', linewidth=2)
    
    # 최적 F1 임계값 표시
    best_f1_idx = np.argmax(f1_scores)
    best_threshold = thresholds_analysis[best_f1_idx]
    plt.axvline(x=best_threshold, color='red', linestyle='--', alpha=0.7,
               label=f'최적 임계값: {best_threshold:.3f}')
    
    plt.xlabel('임계값')
    plt.ylabel('성능 지표')
    plt.title(f'{best_model_name} - 임계값별 성능')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 클래스별 확률 분포
    plt.subplot(2, 3, 5)
    
    class_0_proba = y_proba_best[y_test_imb == 0]
    class_1_proba = y_proba_best[y_test_imb == 1]
    
    plt.hist(class_0_proba, bins=30, alpha=0.7, label='클래스 0', color='lightcoral')
    plt.hist(class_1_proba, bins=30, alpha=0.7, label='클래스 1', color='lightblue')
    plt.axvline(x=0.5, color='black', linestyle='--', alpha=0.7, label='기본 임계값')
    plt.axvline(x=best_threshold, color='red', linestyle='--', alpha=0.7, label='최적 임계값')
    
    plt.xlabel('예측 확률')
    plt.ylabel('빈도')
    plt.title('클래스별 확률 분포')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # ROC 공간에서의 모델 위치
    plt.subplot(2, 3, 6)
    
    for name, results in roc_results.items():
        # 기본 임계값 0.5에서의 위치
        y_pred_05 = (results['y_proba'] >= 0.5).astype(int)
        cm = confusion_matrix(y_test_imb, y_pred_05)
        
        if cm.shape == (2, 2):  # 두 클래스 모두 예측된 경우
            fpr_05 = cm[0, 1] / (cm[0, 1] + cm[0, 0]) if (cm[0, 1] + cm[0, 0]) > 0 else 0
            tpr_05 = cm[1, 1] / (cm[1, 1] + cm[1, 0]) if (cm[1, 1] + cm[1, 0]) > 0 else 0
        else:
            fpr_05, tpr_05 = 0, 0
        
        plt.scatter(fpr_05, tpr_05, s=100, alpha=0.7, label=name)
    
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC 공간에서의 모델 위치\\n(임계값 = 0.5)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    
    plt.tight_layout()
    plt.show()
    
    print(f"\\n최고 성능 모델: {best_model_name}")
    print(f"AUC: {best_results['auc']:.3f}")
    print(f"최적 임계값 (F1 기준): {best_threshold:.3f}")
    
    return roc_results

roc_analysis = demonstrate_roc_auc_advanced()

# 4. 회귀 평가 지표
print("\n4. 회귀 평가 지표")
print("=" * 50)

def demonstrate_regression_metrics():
    """회귀 평가 지표 시연"""
    
    print("주요 회귀 평가 지표:")
    regression_metrics = {
        "MAE (Mean Absolute Error)": "평균 절대 오차 - (1/n)Σ|y_true - y_pred|",
        "MSE (Mean Squared Error)": "평균 제곱 오차 - (1/n)Σ(y_true - y_pred)²",
        "RMSE (Root MSE)": "평균 제곱근 오차 - √MSE",
        "R² (R-squared)": "결정계수 - 1 - (SSres/SStot)",
        "MAPE": "평균 절대 백분율 오차 - (1/n)Σ|y_true - y_pred|/|y_true| × 100"
    }
    
    for metric, definition in regression_metrics.items():
        print(f"  {metric}: {definition}")
    print()
    
    print("지표별 특징:")
    metric_features = {
        "MAE": "이상값에 강건, 해석하기 쉬움, 미분 불가능",
        "MSE": "이상값에 민감, 미분 가능, 큰 오차에 더 큰 가중치",
        "RMSE": "원래 단위와 같음, MSE보다 해석하기 쉬움",
        "R²": "0~1 범위, 모델의 설명력을 나타냄",
        "MAPE": "백분율로 해석 용이, y=0일 때 문제 발생"
    }
    
    for metric, feature in metric_features.items():
        print(f"  {metric}: {feature}")
    print()
    
    # 회귀 데이터 생성
    np.random.seed(42)
    X_reg, y_reg = make_regression(n_samples=500, n_features=5, noise=10, random_state=42)
    
    # 데이터 분할
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
        X_reg, y_reg, test_size=0.3, random_state=42
    )
    
    # 여러 회귀 모델
    regression_models = {
        '선형 회귀': LinearRegression(),
        '결정트리 회귀': DecisionTreeRegressor(random_state=42, max_depth=5),
        '과적합 트리': DecisionTreeRegressor(random_state=42),  # 과적합 모델
        'k-NN 회귀': KNeighborsClassifier(n_neighbors=5)  # KNeighborsRegressor 대신 사용
    }
    
    # KNeighborsRegressor 추가
    from sklearn.neighbors import KNeighborsRegressor
    regression_models['k-NN 회귀'] = KNeighborsRegressor(n_neighbors=5)
    
    reg_results = {}
    
    print("회귀 모델 성능 비교:")
    
    for name, model in regression_models.items():
        # 모델 훈련
        model.fit(X_train_reg, y_train_reg)
        
        # 예측
        y_train_pred = model.predict(X_train_reg)
        y_test_pred = model.predict(X_test_reg)
        
        # 지표 계산
        train_mae = mean_absolute_error(y_train_reg, y_train_pred)
        test_mae = mean_absolute_error(y_test_reg, y_test_pred)
        
        train_mse = mean_squared_error(y_train_reg, y_train_pred)
        test_mse = mean_squared_error(y_test_reg, y_test_pred)
        
        train_rmse = np.sqrt(train_mse)
        test_rmse = np.sqrt(test_mse)
        
        train_r2 = r2_score(y_train_reg, y_train_pred)
        test_r2 = r2_score(y_test_reg, y_test_pred)
        
        # MAPE 계산 (0 값 처리)
        def safe_mape(y_true, y_pred):
            mask = y_true != 0
            if np.sum(mask) == 0:
                return float('inf')
            return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        
        train_mape = safe_mape(y_train_reg, y_train_pred)
        test_mape = safe_mape(y_test_reg, y_test_pred)
        
        reg_results[name] = {
            'train_mae': train_mae, 'test_mae': test_mae,
            'train_mse': train_mse, 'test_mse': test_mse,
            'train_rmse': train_rmse, 'test_rmse': test_rmse,
            'train_r2': train_r2, 'test_r2': test_r2,
            'train_mape': train_mape, 'test_mape': test_mape,
            'y_train_pred': y_train_pred, 'y_test_pred': y_test_pred
        }
        
        print(f"\\n{name}:")
        print(f"  훈련 MAE: {train_mae:.3f}, 테스트 MAE: {test_mae:.3f}")
        print(f"  훈련 RMSE: {train_rmse:.3f}, 테스트 RMSE: {test_rmse:.3f}")
        print(f"  훈련 R²: {train_r2:.3f}, 테스트 R²: {test_r2:.3f}")
        print(f"  테스트 MAPE: {test_mape:.1f}%")
    
    # 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('회귀 모델 성능 비교', fontsize=16)
    
    # 지표별 비교 차트
    metrics_comparison = ['test_mae', 'test_rmse', 'test_r2', 'test_mape']
    metric_titles = ['MAE', 'RMSE', 'R²', 'MAPE (%)']
    
    model_names = list(reg_results.keys())
    
    for i, (metric, title) in enumerate(zip(metrics_comparison, metric_titles)):
        if i < 4:
            row, col = i // 2, i % 2
            ax = axes[row, col]
            
            values = [reg_results[name][metric] for name in model_names]
            bars = ax.bar(model_names, values, alpha=0.7)
            ax.set_ylabel(title)
            ax.set_title(f'{title} 비교')
            
            # R²는 높을수록 좋고, 나머지는 낮을수록 좋음
            if metric == 'test_r2':
                ax.set_ylim(min(0, min(values) * 1.1), max(values) * 1.1)
            else:
                ax.set_ylim(0, max(values) * 1.2)
            
            # 값 표시
            for bar, value in zip(bars, values):
                if metric == 'test_mape':
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(values)*0.02,
                           f'{value:.1f}%', ha='center', va='bottom', fontsize=9)
                else:
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(values)*0.02,
                           f'{value:.3f}', ha='center', va='bottom', fontsize=9)
            
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3)
    
    # 실제 vs 예측 산점도 (최고 성능 모델)
    best_model_name = max(reg_results.keys(), key=lambda x: reg_results[x]['test_r2'])
    best_results = reg_results[best_model_name]
    
    ax = axes[0, 2]
    ax.scatter(y_test_reg, best_results['y_test_pred'], alpha=0.6)
    
    # 완벽한 예측선
    min_val = min(y_test_reg.min(), best_results['y_test_pred'].min())
    max_val = max(y_test_reg.max(), best_results['y_test_pred'].max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
    
    ax.set_xlabel('실제값')
    ax.set_ylabel('예측값')
    ax.set_title(f'{best_model_name}\\n실제 vs 예측')
    ax.grid(True, alpha=0.3)
    
    # 잔차 플롯
    ax = axes[1, 2]
    residuals = y_test_reg - best_results['y_test_pred']
    ax.scatter(best_results['y_test_pred'], residuals, alpha=0.6)
    ax.axhline(y=0, color='r', linestyle='--', linewidth=2)
    ax.set_xlabel('예측값')
    ax.set_ylabel('잔차')
    ax.set_title(f'{best_model_name} 잔차 플롯')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 오차 분포 분석
    print(f"\\n최고 성능 모델 ({best_model_name}) 오차 분석:")
    residuals = y_test_reg - best_results['y_test_pred']
    
    print(f"  잔차 평균: {np.mean(residuals):.3f}")
    print(f"  잔차 표준편차: {np.std(residuals):.3f}")
    print(f"  잔차 최솟값: {np.min(residuals):.3f}")
    print(f"  잔차 최댓값: {np.max(residuals):.3f}")
    
    # 큰 오차 샘플 분석
    large_errors = np.abs(residuals) > 2 * np.std(residuals)
    print(f"  큰 오차 샘플 수: {np.sum(large_errors)} ({np.sum(large_errors)/len(residuals)*100:.1f}%)")
    
    return reg_results

regression_analysis = demonstrate_regression_metrics()

# 5. 교차검증 심화
print("\n5. 교차검증 심화")
print("=" * 50)

def demonstrate_cross_validation_advanced():
    """교차검증 심화 분석"""
    
    print("교차검증의 종류:")
    cv_types = {
        "K-Fold": "데이터를 K개 폴드로 나누어 K번 검증",
        "Stratified K-Fold": "클래스 비율을 유지하면서 K-Fold 수행",
        "Leave-One-Out": "샘플 하나씩 제외하며 검증 (n-1로 훈련)",
        "Time Series Split": "시계열 데이터용, 과거로 훈련 미래로 검증",
        "Group K-Fold": "그룹별로 폴드를 나누어 검증"
    }
    
    for cv_type, description in cv_types.items():
        print(f"  {cv_type}: {description}")
    print()
    
    # 유방암 데이터로 교차검증 비교
    cancer = load_breast_cancer()
    X, y = cancer.data, cancer.target
    
    # 여러 모델
    models_cv = {
        '로지스틱 회귀': LogisticRegression(random_state=42, max_iter=1000),
        '결정트리': DecisionTreeClassifier(random_state=42),
        '랜덤포레스트': RandomForestClassifier(n_estimators=100, random_state=42)
    }
    
    # 교차검증 방법들
    cv_methods = {
        'KFold (5)': KFold(n_splits=5, shuffle=True, random_state=42),
        'StratifiedKFold (5)': StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        'KFold (10)': KFold(n_splits=10, shuffle=True, random_state=42),
        'StratifiedKFold (10)': StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    }
    
    cv_results = {}
    
    print("교차검증 결과:")
    
    for model_name, model in models_cv.items():
        print(f"\\n{model_name}:")
        cv_results[model_name] = {}
        
        for cv_name, cv in cv_methods.items():
            scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
            cv_results[model_name][cv_name] = {
                'scores': scores,
                'mean': scores.mean(),
                'std': scores.std(),
                'ci_lower': scores.mean() - 1.96 * scores.std() / np.sqrt(len(scores)),
                'ci_upper': scores.mean() + 1.96 * scores.std() / np.sqrt(len(scores))
            }
            
            print(f"  {cv_name}: {scores.mean():.3f} (±{scores.std():.3f})")
            print(f"    개별 점수: {[f'{s:.3f}' for s in scores]}")
            print(f"    95% 신뢰구간: [{cv_results[model_name][cv_name]['ci_lower']:.3f}, "
                  f"{cv_results[model_name][cv_name]['ci_upper']:.3f}]")
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('교차검증 성능 분석', fontsize=16)
    
    # 모델별 교차검증 점수 박스플롯
    ax = axes[0, 0]
    
    data_for_boxplot = []
    labels_for_boxplot = []
    
    for model_name in models_cv.keys():
        for cv_name in ['StratifiedKFold (5)']:  # 대표적인 하나만
            scores = cv_results[model_name][cv_name]['scores']
            data_for_boxplot.append(scores)
            labels_for_boxplot.append(model_name)
    
    bp = ax.boxplot(data_for_boxplot, labels=labels_for_boxplot, patch_artist=True)
    
    # 박스플롯 색상 설정
    colors = ['lightblue', 'lightgreen', 'lightcoral']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_ylabel('정확도')
    ax.set_title('모델별 교차검증 점수 분포\\n(Stratified 5-Fold)')
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='x', rotation=45)
    
    # 교차검증 방법별 비교 (로지스틱 회귀)
    ax = axes[0, 1]
    
    cv_names = list(cv_methods.keys())
    lr_means = [cv_results['로지스틱 회귀'][cv_name]['mean'] for cv_name in cv_names]
    lr_stds = [cv_results['로지스틱 회귀'][cv_name]['std'] for cv_name in cv_names]
    
    bars = ax.bar(cv_names, lr_means, yerr=lr_stds, alpha=0.7, capsize=5)
    ax.set_ylabel('정확도')
    ax.set_title('교차검증 방법별 성능\\n(로지스틱 회귀)')
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3)
    
    # 값 표시
    for bar, mean, std in zip(bars, lr_means, lr_stds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.005,
               f'{mean:.3f}', ha='center', va='bottom', fontsize=9)
    
    # 학습 곡선 (데이터 크기에 따른 성능)
    ax = axes[1, 0]
    
    # 로지스틱 회귀로 학습 곡선 그리기
    train_sizes = np.linspace(0.1, 1.0, 10)
    train_sizes_abs, train_scores, val_scores = learning_curve(
        LogisticRegression(random_state=42, max_iter=1000), X, y,
        train_sizes=train_sizes, cv=5, random_state=42, scoring='accuracy'
    )
    
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)
    
    ax.plot(train_sizes_abs, train_mean, 'o-', label='훈련 점수', alpha=0.8)
    ax.fill_between(train_sizes_abs, train_mean - train_std, train_mean + train_std, alpha=0.1)
    
    ax.plot(train_sizes_abs, val_mean, 's-', label='검증 점수', alpha=0.8)
    ax.fill_between(train_sizes_abs, val_mean - val_std, val_mean + val_std, alpha=0.1)
    
    ax.set_xlabel('훈련 샘플 수')
    ax.set_ylabel('정확도')
    ax.set_title('학습 곡선 (로지스틱 회귀)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 검증 곡선 (하이퍼파라미터에 따른 성능)
    ax = axes[1, 1]
    
    # 결정트리의 max_depth에 따른 성능
    param_range = range(1, 21)
    train_scores, val_scores = validation_curve(
        DecisionTreeClassifier(random_state=42), X, y,
        param_name='max_depth', param_range=param_range,
        cv=5, scoring='accuracy'
    )
    
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)
    
    ax.plot(param_range, train_mean, 'o-', label='훈련 점수', alpha=0.8)
    ax.fill_between(param_range, train_mean - train_std, train_mean + train_std, alpha=0.1)
    
    ax.plot(param_range, val_mean, 's-', label='검증 점수', alpha=0.8)
    ax.fill_between(param_range, val_mean - val_std, val_mean + val_std, alpha=0.1)
    
    # 최적 깊이 표시
    best_depth = param_range[np.argmax(val_mean)]
    ax.axvline(x=best_depth, color='red', linestyle='--', alpha=0.7,
              label=f'최적 깊이: {best_depth}')
    
    ax.set_xlabel('max_depth')
    ax.set_ylabel('정확도')
    ax.set_title('검증 곡선 (결정트리)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 통계적 유의성 검정
    print("\\n통계적 유의성 검정:")
    
    # 로지스틱 회귀 vs 결정트리 성능 비교 (paired t-test)
    lr_scores = cv_results['로지스틱 회귀']['StratifiedKFold (5)']['scores']
    dt_scores = cv_results['결정트리']['StratifiedKFold (5)']['scores']
    
    # Paired t-test
    t_stat, p_value = stats.ttest_rel(lr_scores, dt_scores)
    
    print(f"  로지스틱 회귀 vs 결정트리:")
    print(f"    로지스틱 회귀 평균: {lr_scores.mean():.3f} (±{lr_scores.std():.3f})")
    print(f"    결정트리 평균: {dt_scores.mean():.3f} (±{dt_scores.std():.3f})")
    print(f"    t-통계량: {t_stat:.3f}")
    print(f"    p-값: {p_value:.4f}")
    print(f"    유의수준 0.05에서 {'유의한 차이 있음' if p_value < 0.05 else '유의한 차이 없음'}")
    
    return cv_results

cv_advanced_results = demonstrate_cross_validation_advanced()

# 6. 불균형 데이터셋 평가
print("\n6. 불균형 데이터셋 평가")
print("=" * 50)

def demonstrate_imbalanced_evaluation():
    """불균형 데이터셋 평가 심화"""
    
    print("불균형 데이터셋의 문제:")
    print("  - 정확도가 높아도 소수 클래스를 제대로 예측하지 못할 수 있음")
    print("  - 단순히 다수 클래스로만 예측해도 높은 정확도 달성")
    print("  - 소수 클래스의 중요도가 높은 경우 심각한 문제")
    print()
    
    print("불균형 데이터 평가 전략:")
    strategies = [
        "클래스별 성능 지표 확인",
        "정밀도, 재현율, F1-점수 중시",
        "ROC-AUC보다 PR-AUC 활용",
        "클래스 가중치 고려한 지표 사용",
        "혼동행렬 세부 분석"
    ]
    
    for i, strategy in enumerate(strategies, 1):
        print(f"  {i}. {strategy}")
    print()
    
    # 심각한 불균형 데이터 생성
    np.random.seed(42)
    X_severe, y_severe = make_classification(
        n_samples=5000, n_features=10, n_redundant=0,
        n_clusters_per_class=1, weights=[0.95, 0.05], random_state=42
    )
    
    X_train_sev, X_test_sev, y_train_sev, y_test_sev = train_test_split(
        X_severe, y_severe, test_size=0.3, random_state=42, stratify=y_severe
    )
    
    print(f"심각한 불균형 데이터:")
    print(f"  훈련 세트 클래스 분포: {np.bincount(y_train_sev)} ({np.bincount(y_train_sev)/len(y_train_sev)*100}%)")
    print(f"  테스트 세트 클래스 분포: {np.bincount(y_test_sev)} ({np.bincount(y_test_sev)/len(y_test_sev)*100}%)")
    print()
    
    # 여러 접근법으로 모델 훈련
    imbalanced_models = {
        '기본 로지스틱': LogisticRegression(random_state=42),
        '가중치 로지스틱': LogisticRegression(class_weight='balanced', random_state=42),
        '기본 랜덤포레스트': RandomForestClassifier(n_estimators=100, random_state=42),
        '가중치 랜덤포레스트': RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42),
        '항상 다수클래스': None  # 베이스라인
    }
    
    imbalanced_results = {}
    
    print("불균형 데이터 모델 성능:")
    
    for name, model in imbalanced_models.items():
        if name == '항상 다수클래스':
            # 베이스라인: 항상 다수 클래스(0)로 예측
            y_pred = np.zeros_like(y_test_sev)
            y_proba = np.column_stack([np.ones(len(y_test_sev)), np.zeros(len(y_test_sev))])
        else:
            model.fit(X_train_sev, y_train_sev)
            y_pred = model.predict(X_test_sev)
            y_proba = model.predict_proba(X_test_sev)
        
        # 다양한 지표 계산
        accuracy = accuracy_score(y_test_sev, y_pred)
        
        # 클래스별 정밀도, 재현율
        precision_macro = precision_score(y_test_sev, y_pred, average='macro', zero_division=0)
        recall_macro = recall_score(y_test_sev, y_pred, average='macro', zero_division=0)
        f1_macro = f1_score(y_test_sev, y_pred, average='macro', zero_division=0)
        
        precision_weighted = precision_score(y_test_sev, y_pred, average='weighted', zero_division=0)
        recall_weighted = recall_score(y_test_sev, y_pred, average='weighted', zero_division=0)
        f1_weighted = f1_score(y_test_sev, y_pred, average='weighted', zero_division=0)
        
        # 소수 클래스(1) 성능
        precision_minority = precision_score(y_test_sev, y_pred, pos_label=1, zero_division=0)
        recall_minority = recall_score(y_test_sev, y_pred, pos_label=1, zero_division=0)
        f1_minority = f1_score(y_test_sev, y_pred, pos_label=1, zero_division=0)
        
        # AUC 계산 (베이스라인 제외)
        if name != '항상 다수클래스':
            try:
                roc_auc = roc_auc_score(y_test_sev, y_proba[:, 1])
                precision_curve, recall_curve, _ = precision_recall_curve(y_test_sev, y_proba[:, 1])
                pr_auc = auc(recall_curve, precision_curve)
            except:
                roc_auc = 0.5
                pr_auc = 0.0
        else:
            roc_auc = 0.5
            pr_auc = np.sum(y_test_sev) / len(y_test_sev)  # 베이스라인 PR-AUC
        
        imbalanced_results[name] = {
            'accuracy': accuracy,
            'precision_macro': precision_macro,
            'recall_macro': recall_macro,
            'f1_macro': f1_macro,
            'precision_weighted': precision_weighted,
            'recall_weighted': recall_weighted,
            'f1_weighted': f1_weighted,
            'precision_minority': precision_minority,
            'recall_minority': recall_minority,
            'f1_minority': f1_minority,
            'roc_auc': roc_auc,
            'pr_auc': pr_auc,
            'y_pred': y_pred,
            'y_proba': y_proba
        }
        
        print(f"\\n{name}:")
        print(f"  정확도: {accuracy:.3f}")
        print(f"  소수클래스 정밀도: {precision_minority:.3f}")
        print(f"  소수클래스 재현율: {recall_minority:.3f}")
        print(f"  소수클래스 F1: {f1_minority:.3f}")
        print(f"  ROC-AUC: {roc_auc:.3f}")
        print(f"  PR-AUC: {pr_auc:.3f}")
    
    # 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('불균형 데이터셋 평가', fontsize=16)
    
    model_names = list(imbalanced_results.keys())
    
    # 정확도 vs 소수클래스 F1
    ax = axes[0, 0]
    accuracies = [imbalanced_results[name]['accuracy'] for name in model_names]
    f1_minorities = [imbalanced_results[name]['f1_minority'] for name in model_names]
    
    scatter = ax.scatter(accuracies, f1_minorities, s=100, alpha=0.7)
    for i, name in enumerate(model_names):
        ax.annotate(name, (accuracies[i], f1_minorities[i]), 
                   xytext=(5, 5), textcoords='offset points', fontsize=9)
    
    ax.set_xlabel('정확도')
    ax.set_ylabel('소수클래스 F1-점수')
    ax.set_title('정확도 vs 소수클래스 성능')
    ax.grid(True, alpha=0.3)
    
    # ROC vs PR AUC
    ax = axes[0, 1]
    roc_aucs = [imbalanced_results[name]['roc_auc'] for name in model_names]
    pr_aucs = [imbalanced_results[name]['pr_auc'] for name in model_names]
    
    scatter = ax.scatter(roc_aucs, pr_aucs, s=100, alpha=0.7)
    for i, name in enumerate(model_names):
        ax.annotate(name, (roc_aucs[i], pr_aucs[i]), 
                   xytext=(5, 5), textcoords='offset points', fontsize=9)
    
    ax.set_xlabel('ROC-AUC')
    ax.set_ylabel('PR-AUC')
    ax.set_title('ROC-AUC vs PR-AUC')
    ax.grid(True, alpha=0.3)
    
    # 소수클래스 성능 비교
    ax = axes[0, 2]
    precision_minorities = [imbalanced_results[name]['precision_minority'] for name in model_names]
    recall_minorities = [imbalanced_results[name]['recall_minority'] for name in model_names]
    
    x = np.arange(len(model_names))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, precision_minorities, width, label='정밀도', alpha=0.7)
    bars2 = ax.bar(x + width/2, recall_minorities, width, label='재현율', alpha=0.7)
    
    ax.set_xlabel('모델')
    ax.set_ylabel('성능')
    ax.set_title('소수클래스 정밀도 vs 재현율')
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 혼동행렬 히트맵 (가장 좋은 모델)
    best_model_name = max(imbalanced_results.keys(), 
                         key=lambda x: imbalanced_results[x]['f1_minority']
                         if x != '항상 다수클래스' else 0)
    
    ax = axes[1, 0]
    cm = confusion_matrix(y_test_sev, imbalanced_results[best_model_name]['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
               xticklabels=['다수클래스', '소수클래스'], 
               yticklabels=['다수클래스', '소수클래스'], ax=ax)
    ax.set_title(f'{best_model_name} 혼동행렬')
    ax.set_xlabel('예측')
    ax.set_ylabel('실제')
    
    # PR 곡선
    ax = axes[1, 1]
    
    for name in model_names:
        if name != '항상 다수클래스':
            y_proba = imbalanced_results[name]['y_proba'][:, 1]
            precision, recall, _ = precision_recall_curve(y_test_sev, y_proba)
            pr_auc = imbalanced_results[name]['pr_auc']
            ax.plot(recall, precision, label=f'{name} (AUC={pr_auc:.3f})', linewidth=2)
    
    # 베이스라인
    baseline_pr = np.sum(y_test_sev) / len(y_test_sev)
    ax.axhline(y=baseline_pr, color='k', linestyle='--', 
              label=f'베이스라인 (AUC={baseline_pr:.3f})')
    
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall 곡선')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 클래스 불균형 정도에 따른 성능
    ax = axes[1, 2]
    
    # 다양한 불균형 정도에서 성능 측정
    imbalance_ratios = [0.1, 0.05, 0.02, 0.01]  # 소수클래스 비율
    f1_scores_by_ratio = []
    
    for ratio in imbalance_ratios:
        X_temp, y_temp = make_classification(
            n_samples=2000, n_features=10, n_redundant=0,
            weights=[1-ratio, ratio], random_state=42
        )
        
        X_train_temp, X_test_temp, y_train_temp, y_test_temp = train_test_split(
            X_temp, y_temp, test_size=0.3, random_state=42, stratify=y_temp
        )
        
        # 가중치 로지스틱 회귀로 테스트
        model_temp = LogisticRegression(class_weight='balanced', random_state=42)
        model_temp.fit(X_train_temp, y_train_temp)
        y_pred_temp = model_temp.predict(X_test_temp)
        
        f1_temp = f1_score(y_test_temp, y_pred_temp, pos_label=1)
        f1_scores_by_ratio.append(f1_temp)
    
    ax.plot([f'{r*100:.0f}%' for r in imbalance_ratios], f1_scores_by_ratio, 'o-', linewidth=2)
    ax.set_xlabel('소수클래스 비율')
    ax.set_ylabel('소수클래스 F1-점수')
    ax.set_title('불균형 정도별 성능 변화')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print(f"\\n불균형 데이터 분석 결론:")
    print(f"  최고 소수클래스 F1 모델: {best_model_name}")
    print(f"  정확도 함정: '항상 다수클래스' 모델도 {imbalanced_results['항상 다수클래스']['accuracy']:.3f} 달성")
    print(f"  PR-AUC가 ROC-AUC보다 불균형 상황에서 더 민감함")
    
    return imbalanced_results

imbalanced_analysis = demonstrate_imbalanced_evaluation()

# 7. 비즈니스 관점의 평가
print("\n7. 비즈니스 관점의 평가")
print("=" * 50)

def demonstrate_business_metrics():
    """비즈니스 관점의 평가 지표"""
    
    print("비즈니스 중심 평가의 중요성:")
    print("  - 기술적 정확도와 비즈니스 가치는 다를 수 있음")
    print("  - 오분류의 비용이 다를 수 있음")
    print("  - 실제 사용 환경에서의 성능이 중요")
    print()
    
    # 의료 진단 시나리오 시뮬레이션
    print("시나리오: 암 진단 모델")
    print("  True Positive (TP): 암 환자를 암으로 진단 → 조기 치료")
    print("  True Negative (TN): 건강한 사람을 건강하다고 진단 → 불필요한 검사 없음")
    print("  False Positive (FP): 건강한 사람을 암으로 진단 → 불필요한 치료, 스트레스")
    print("  False Negative (FN): 암 환자를 건강하다고 진단 → 치료 지연, 생명 위험")
    print()
    
    # 비용 매트릭스 정의
    cost_matrix = {
        'TP': -1000,   # 조기 발견으로 치료비 절약 (이익)
        'TN': -10,     # 정상적인 검진 비용 (작은 이익)
        'FP': 5000,    # 불필요한 추가 검사 및 치료 비용
        'FN': 50000    # 치료 지연으로 인한 높은 치료비 및 기회비용
    }
    
    print("비용 매트릭스 (단위: 달러):")
    for outcome, cost in cost_matrix.items():
        sign = "이익" if cost < 0 else "비용"
        print(f"  {outcome}: {abs(cost)} ({sign})")
    print()
    
    # 다양한 임계값에서 비즈니스 지표 계산
    def calculate_business_metrics(y_true, y_proba, threshold, cost_matrix):
        """비즈니스 지표 계산"""
        y_pred = (y_proba >= threshold).astype(int)
        
        tp = np.sum((y_true == 1) & (y_pred == 1))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        
        # 비즈니스 지표
        total_cost = (tp * cost_matrix['TP'] + 
                     tn * cost_matrix['TN'] + 
                     fp * cost_matrix['FP'] + 
                     fn * cost_matrix['FN'])
        
        avg_cost_per_case = total_cost / len(y_true)
        
        # 전통적인 지표들
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'threshold': threshold,
            'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
            'total_cost': total_cost,
            'avg_cost_per_case': avg_cost_per_case,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
    
    # 암 데이터 시뮬레이션 (불균형)
    np.random.seed(42)
    X_cancer, y_cancer = make_classification(
        n_samples=1000, n_features=10, n_redundant=0,
        weights=[0.9, 0.1], random_state=42  # 10% 암 환자
    )
    
    X_train_cancer, X_test_cancer, y_train_cancer, y_test_cancer = train_test_split(
        X_cancer, y_cancer, test_size=0.3, random_state=42, stratify=y_cancer
    )
    
    # 모델 훈련
    model_cancer = LogisticRegression(random_state=42)
    model_cancer.fit(X_train_cancer, y_train_cancer)
    y_proba_cancer = model_cancer.predict_proba(X_test_cancer)[:, 1]
    
    # 다양한 임계값에서 분석
    thresholds = np.linspace(0.1, 0.9, 17)
    business_results = []
    
    for threshold in thresholds:
        result = calculate_business_metrics(y_test_cancer, y_proba_cancer, threshold, cost_matrix)
        business_results.append(result)
    
    # 결과를 DataFrame으로 정리
    business_df = pd.DataFrame(business_results)
    
    print("임계값별 비즈니스 성과:")
    print("임계값  정확도   재현율   F1     환자당비용")
    print("-" * 45)
    for _, row in business_df.iterrows():
        print(f"{row['threshold']:.1f}     {row['accuracy']:.3f}   {row['recall']:.3f}   "
              f"{row['f1']:.3f}   ${row['avg_cost_per_case']:>8.0f}")
    
    # 최적 임계값들
    optimal_accuracy = business_df.loc[business_df['accuracy'].idxmax()]
    optimal_f1 = business_df.loc[business_df['f1'].idxmax()]
    optimal_cost = business_df.loc[business_df['avg_cost_per_case'].idxmin()]
    
    print(f"\\n최적 임계값 분석:")
    print(f"  정확도 최적: {optimal_accuracy['threshold']:.1f} (정확도: {optimal_accuracy['accuracy']:.3f})")
    print(f"  F1 최적: {optimal_f1['threshold']:.1f} (F1: {optimal_f1['f1']:.3f})")
    print(f"  비용 최적: {optimal_cost['threshold']:.1f} (환자당: ${optimal_cost['avg_cost_per_case']:.0f})")
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('비즈니스 관점의 모델 평가', fontsize=16)
    
    # 임계값별 성능 지표
    ax = axes[0, 0]
    ax.plot(business_df['threshold'], business_df['accuracy'], 'o-', label='정확도', linewidth=2)
    ax.plot(business_df['threshold'], business_df['precision'], 's-', label='정밀도', linewidth=2)
    ax.plot(business_df['threshold'], business_df['recall'], '^-', label='재현율', linewidth=2)
    ax.plot(business_df['threshold'], business_df['f1'], 'd-', label='F1-점수', linewidth=2)
    
    ax.set_xlabel('임계값')
    ax.set_ylabel('성능 지표')
    ax.set_title('임계값별 전통적 성능 지표')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 임계값별 비용
    ax = axes[0, 1]
    ax.plot(business_df['threshold'], business_df['avg_cost_per_case'], 'ro-', linewidth=2, markersize=6)
    
    # 최적점 표시
    ax.axvline(x=optimal_cost['threshold'], color='red', linestyle='--', alpha=0.7,
              label=f'최적 임계값: {optimal_cost["threshold"]:.1f}')
    ax.scatter([optimal_cost['threshold']], [optimal_cost['avg_cost_per_case']], 
              color='red', s=100, marker='*', zorder=5)
    
    ax.set_xlabel('임계값')
    ax.set_ylabel('환자당 평균 비용 ($)')
    ax.set_title('임계값별 비즈니스 비용')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 비용 vs 재현율 트레이드오프
    ax = axes[1, 0]
    scatter = ax.scatter(business_df['recall'], business_df['avg_cost_per_case'], 
                        c=business_df['threshold'], s=80, alpha=0.8, cmap='viridis')
    
    # 몇 개 포인트에 임계값 표시
    for i in range(0, len(business_df), 4):
        ax.annotate(f"{business_df.iloc[i]['threshold']:.1f}", 
                   (business_df.iloc[i]['recall'], business_df.iloc[i]['avg_cost_per_case']),
                   xytext=(5, 5), textcoords='offset points', fontsize=9)
    
    ax.set_xlabel('재현율 (민감도)')
    ax.set_ylabel('환자당 평균 비용 ($)')
    ax.set_title('재현율 vs 비용 트레이드오프')
    plt.colorbar(scatter, ax=ax, label='임계값')
    ax.grid(True, alpha=0.3)
    
    # 혼동행렬 (비용 최적 임계값)
    ax = axes[1, 1]
    y_pred_optimal = (y_proba_cancer >= optimal_cost['threshold']).astype(int)
    cm_optimal = confusion_matrix(y_test_cancer, y_pred_optimal)
    
    # 비용 매트릭스와 함께 표시
    cost_labels = np.array([['TN\\n(정상→정상)', 'FP\\n(정상→암)'],
                           ['FN\\n(암→정상)', 'TP\\n(암→암)']])
    
    annotations = []
    for i in range(2):
        for j in range(2):
            count = cm_optimal[i, j]
            cost_key = ['TN', 'FP', 'FN', 'TP'][i*2 + j]
            cost = cost_matrix[cost_key]
            total_cost = count * cost
            
            annotation = f"{cost_labels[i, j]}\\n{count}명\\n${cost:+}\\n총 ${total_cost:+}"
            annotations.append(annotation)
    
    sns.heatmap(cm_optimal, annot=np.array(annotations).reshape(2, 2), 
               fmt='', cmap='Blues', ax=ax,
               xticklabels=['예측: 정상', '예측: 암'], 
               yticklabels=['실제: 정상', '실제: 암'])
    ax.set_title(f'비용 최적 혼동행렬\\n(임계값: {optimal_cost["threshold"]:.1f})')
    
    plt.tight_layout()
    plt.show()
    
    # ROI 분석
    print(f"\\n투자 수익률(ROI) 분석:")
    baseline_cost = len(y_test_cancer) * 1000  # 모든 환자를 치료하는 비용
    optimal_total_cost = optimal_cost['total_cost']
    cost_savings = baseline_cost - optimal_total_cost
    
    print(f"  베이스라인 비용 (모든 환자 치료): ${baseline_cost:,}")
    print(f"  최적 모델 비용: ${optimal_total_cost:,}")
    print(f"  비용 절감: ${cost_savings:,}")
    print(f"  ROI: {(cost_savings / abs(optimal_total_cost)) * 100:.1f}%")
    
    return business_df, optimal_cost

business_metrics = demonstrate_business_metrics()

# 8. 학습 요약 및 다음 단계
print("\n8. 학습 요약 및 다음 단계")
print("=" * 50)

summary_topics = [
    "분류 평가 지표의 이해와 계산 (정확도, 정밀도, 재현율, F1)",
    "혼동행렬을 통한 모델 성능 세부 분석",
    "ROC 곡선과 AUC의 심화 활용",
    "회귀 평가 지표 비교 (MAE, MSE, RMSE, R², MAPE)",
    "교차검증 방법론과 통계적 유의성 검정",
    "불균형 데이터셋에서의 평가 전략",
    "비즈니스 관점의 성능 평가와 비용-효과 분석"
]

print("5주차 학습 내용 요약:")
for i, topic in enumerate(summary_topics, 1):
    print(f"{i}. {topic}")

print("\\n핵심 평가 지표 공식:")
formulas = {
    "정확도": "(TP + TN) / (TP + TN + FP + FN)",
    "정밀도": "TP / (TP + FP)",
    "재현율": "TP / (TP + FN)",
    "F1-점수": "2 × (Precision × Recall) / (Precision + Recall)",
    "특이도": "TN / (TN + FP)",
    "MAE": "(1/n) Σ |y_true - y_pred|",
    "MSE": "(1/n) Σ (y_true - y_pred)²",
    "R²": "1 - (SS_res / SS_tot)"
}

for metric, formula in formulas.items():
    print(f"  {metric}: {formula}")

print("\\n평가 지표 선택 가이드:")
selection_guide = {
    "균형 데이터 분류": "정확도, F1-점수",
    "불균형 데이터 분류": "정밀도, 재현율, PR-AUC",
    "의료/안전 분야": "재현율 중시 (FN 최소화)",
    "스팸 필터링": "정밀도 중시 (FP 최소화)",
    "회귀 문제": "MAE (해석성), RMSE (예측 정확성)",
    "비즈니스 의사결정": "비용-효과 분석, ROI"
}

for situation, recommended in selection_guide.items():
    print(f"  {situation}: {recommended}")

print("\\n교차검증 방법 선택:")
cv_selection = {
    "일반적인 경우": "Stratified K-Fold (k=5 or 10)",
    "데이터가 적은 경우": "Leave-One-Out CV",
    "시계열 데이터": "Time Series Split",
    "그룹이 있는 데이터": "Group K-Fold",
    "계산 비용이 큰 경우": "Hold-out validation"
}

for case, method in cv_selection.items():
    print(f"  {case}: {method}")

print("\\n불균형 데이터 대응 전략:")
imbalanced_strategies = [
    "클래스 가중치 조정 (class_weight='balanced')",
    "샘플링 기법 (오버샘플링/언더샘플링)",
    "임계값 조정 (threshold tuning)",
    "앙상블 방법 활용",
    "비용 민감 학습 (cost-sensitive learning)"
]

for i, strategy in enumerate(imbalanced_strategies, 1):
    print(f"  {i}. {strategy}")

print("\\n다음 주차 준비사항:")
next_week_prep = [
    "거리 함수의 종류와 특성 이해",
    "차원의 저주 개념 복습",
    "lazy learning의 개념",
    "최근접 이웃 탐색 알고리즘"
]

for i, prep in enumerate(next_week_prep, 1):
    print(f"{i}. {prep}")

print("\\n추천 실습 과제:")
homework = [
    "다른 데이터셋으로 평가 지표 비교 실습",
    "임계값 조정을 통한 정밀도-재현율 최적화",
    "교차검증 방법별 성능 차이 분석",
    "실제 비즈니스 시나리오의 비용-효과 분석"
]

for i, task in enumerate(homework, 1):
    print(f"{i}. {task}")

print("\\n6주차 예고: k-최근접 이웃 (k-NN)")
print("  - 거리 기반 학습과 lazy learning")
print("  - 다양한 거리 함수 (유클리드, 맨하탄, 민코프스키)")
print("  - k 값 선택과 가중치 방법")
print("  - 차원의 저주와 해결 방법")

<function_calls>
<invoke name="TodoWrite">
<parameter name="todos">[{"content": "5\uc8fc\ucc28: \uc131\ub2a5 \ud3c9\uac00 \uc9c0\ud45c \ud559\uc2b5", "status": "completed"}, {"content": "6\uc8fc\ucc28: k-\ucd5c\uadfc\uc811 \uc774\uc6c3 \ud559\uc2b5", "status": "pending"}]