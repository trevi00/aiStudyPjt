"""
머신러닝 심화 과정 - Week 3: AutoML과 신경 구조 탐색
AutoML 파이프라인 설계, CASH 문제와 하이퍼파라미터 최적화,
Neural Architecture Search (NAS), AutoKeras와 H2O AutoML
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification, make_regression, load_digits, load_boston
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier
import optuna
import time
from typing import Dict, List, Tuple, Optional, Any, Union, Callable
import warnings
warnings.filterwarnings('ignore')

# AutoML 라이브러리들 (설치된 경우만 import)
try:
    import autokeras as ak
    AUTOKERAS_AVAILABLE = True
except ImportError:
    AUTOKERAS_AVAILABLE = False

try:
    import h2o
    from h2o.automl import H2OAutoML
    H2O_AVAILABLE = True
except ImportError:
    H2O_AVAILABLE = False

try:
    import keras
    from keras.models import Sequential
    from keras.layers import Dense, Dropout, Conv2D, MaxPooling2D, Flatten
    from keras.optimizers import Adam, SGD, RMSprop
    KERAS_AVAILABLE = True
except ImportError:
    KERAS_AVAILABLE = False


class CASHSolver:
    """Combined Algorithm Selection and Hyperparameter Optimization"""
    
    def __init__(self, task_type='classification'):
        """CASH 문제 해결기 초기화"""
        self.task_type = task_type
        self.algorithm_space = self._define_algorithm_space()
        self.best_pipeline = None
        self.best_score = float('-inf') if task_type == 'classification' else float('inf')
        
    def _define_algorithm_space(self):
        """알고리즘 공간 정의"""
        if self.task_type == 'classification':
            return {
                'random_forest': {
                    'model': RandomForestClassifier,
                    'params': {
                        'n_estimators': (50, 500),
                        'max_depth': (3, 20),
                        'min_samples_split': (2, 20),
                        'min_samples_leaf': (1, 20),
                        'max_features': ['sqrt', 'log2', None]
                    }
                },
                'logistic_regression': {
                    'model': LogisticRegression,
                    'params': {
                        'C': (0.01, 100.0),
                        'penalty': ['l1', 'l2', 'elasticnet'],
                        'solver': ['liblinear', 'saga'],
                        'max_iter': (100, 1000)
                    }
                },
                'svm': {
                    'model': SVC,
                    'params': {
                        'C': (0.1, 10.0),
                        'kernel': ['linear', 'rbf', 'poly'],
                        'gamma': ['scale', 'auto'],
                        'degree': (2, 5)  # for poly kernel
                    }
                },
                'decision_tree': {
                    'model': DecisionTreeClassifier,
                    'params': {
                        'max_depth': (3, 20),
                        'min_samples_split': (2, 20),
                        'min_samples_leaf': (1, 20),
                        'criterion': ['gini', 'entropy']
                    }
                }
            }
        else:  # regression
            return {
                'random_forest': {
                    'model': RandomForestRegressor,
                    'params': {
                        'n_estimators': (50, 500),
                        'max_depth': (3, 20),
                        'min_samples_split': (2, 20),
                        'min_samples_leaf': (1, 20)
                    }
                },
                'linear_regression': {
                    'model': LinearRegression,
                    'params': {}
                },
                'svr': {
                    'model': SVR,
                    'params': {
                        'C': (0.1, 10.0),
                        'kernel': ['linear', 'rbf', 'poly'],
                        'gamma': ['scale', 'auto'],
                        'epsilon': (0.01, 1.0)
                    }
                }
            }
    
    def solve_cash_problem(self, X_train, y_train, X_val, y_val, n_trials=100):
        """CASH 문제 해결"""
        print("=" * 80)
        print("CASH (Combined Algorithm Selection and Hyperparameter Optimization)")
        print("=" * 80)
        
        def objective(trial):
            """Optuna 목적 함수"""
            # 1. 알고리즘 선택
            algorithm_name = trial.suggest_categorical('algorithm', list(self.algorithm_space.keys()))
            algorithm_config = self.algorithm_space[algorithm_name]
            
            # 2. 하이퍼파라미터 제안
            params = {}
            for param_name, param_config in algorithm_config['params'].items():
                if isinstance(param_config, tuple):
                    if isinstance(param_config[0], int):
                        params[param_name] = trial.suggest_int(param_name, param_config[0], param_config[1])
                    else:
                        params[param_name] = trial.suggest_float(param_name, param_config[0], param_config[1])
                elif isinstance(param_config, list):
                    params[param_name] = trial.suggest_categorical(param_name, param_config)
            
            # 3. 모델 훈련 및 평가
            try:
                model = algorithm_config['model'](**params, random_state=42)
                
                # 특별한 경우 처리
                if algorithm_name == 'logistic_regression':
                    if params.get('penalty') == 'elasticnet':
                        # elasticnet은 saga solver만 지원
                        params['solver'] = 'saga'
                        params['l1_ratio'] = trial.suggest_float('l1_ratio', 0.0, 1.0)
                        model = LogisticRegression(**params, random_state=42)
                elif algorithm_name == 'svm':
                    if params.get('kernel') == 'poly':
                        params['degree'] = trial.suggest_int('degree', 2, 5)
                        model = SVC(**params, random_state=42)
                
                model.fit(X_train, y_train)
                y_pred = model.predict(X_val)
                
                if self.task_type == 'classification':
                    score = accuracy_score(y_val, y_pred)
                else:
                    score = -mean_squared_error(y_val, y_pred)  # 최대화를 위해 음수
                
                return score
            
            except Exception as e:
                # 잘못된 파라미터 조합의 경우 낮은 점수 반환
                return float('-inf') if self.task_type == 'classification' else float('inf')
        
        # 최적화 실행
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        
        # 최적 결과 저장
        best_trial = study.best_trial
        algorithm_name = best_trial.params['algorithm']
        
        # 최적 파라미터로 모델 재생성
        algorithm_config = self.algorithm_space[algorithm_name]
        best_params = {k: v for k, v in best_trial.params.items() if k != 'algorithm'}
        
        self.best_pipeline = {
            'algorithm': algorithm_name,
            'model': algorithm_config['model'](**best_params, random_state=42),
            'params': best_params
        }
        
        self.best_score = best_trial.value
        
        # 결과 출력
        print(f"\n최적 알고리즘: {algorithm_name}")
        print(f"최적 점수: {self.best_score:.4f}")
        print(f"최적 파라미터:")
        for param, value in best_params.items():
            print(f"  {param}: {value}")
        
        # 최적화 과정 시각화
        self._plot_optimization_history(study)
        
        return study
    
    def _plot_optimization_history(self, study):
        """최적화 과정 시각화"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # 최적화 히스토리
        trials = study.trials_dataframe()
        axes[0].plot(trials.index, trials['value'])
        axes[0].set_xlabel('Trial')
        axes[0].set_ylabel('Objective Value')
        axes[0].set_title('CASH Optimization History')
        axes[0].grid(True, alpha=0.3)
        
        # 알고리즘 선택 빈도
        algorithm_counts = trials['params_algorithm'].value_counts()
        axes[1].bar(algorithm_counts.index, algorithm_counts.values)
        axes[1].set_xlabel('Algorithm')
        axes[1].set_ylabel('Selection Frequency')
        axes[1].set_title('Algorithm Selection Distribution')
        axes[1].tick_params(axis='x', rotation=45)
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()


class AutoMLPipeline:
    """AutoML 파이프라인"""
    
    def __init__(self, task_type='classification', time_budget=300):
        """AutoML 파이프라인 초기화"""
        self.task_type = task_type
        self.time_budget = time_budget
        self.preprocessing_steps = []
        self.feature_engineering_steps = []
        self.model_selection_step = None
        self.best_pipeline = None
        
    def explain_automl_pipeline(self):
        """AutoML 파이프라인 설명"""
        print("=" * 80)
        print("AutoML 파이프라인 구조")
        print("=" * 80)
        
        pipeline_steps = {
            "1. 데이터 전처리": [
                "결측값 처리 (평균/최빈값/삭제)",
                "이상치 탐지 및 처리",
                "데이터 타입 변환",
                "범주형 변수 인코딩"
            ],
            "2. 특성 공학": [
                "특성 선택 (상관관계, 중요도 기반)",
                "특성 변환 (로그, 제곱근, 정규화)",
                "특성 생성 (다항식, 상호작용)",
                "차원 축소 (PCA, LDA)"
            ],
            "3. 모델 선택": [
                "알고리즘 공간 정의",
                "하이퍼파라미터 공간 정의",
                "최적화 전략 (베이지안, 진화 알고리즘)",
                "앙상블 기법 적용"
            ],
            "4. 평가 및 검증": [
                "교차 검증",
                "홀드아웃 검증",
                "시간 분할 검증 (시계열)",
                "성능 지표 선택"
            ],
            "5. 모델 해석": [
                "특성 중요도 분석",
                "SHAP 값 계산",
                "부분 의존성 플롯",
                "예측 신뢰구간"
            ]
        }
        
        for step, details in pipeline_steps.items():
            print(f"\n{step}:")
            for detail in details:
                print(f"  • {detail}")
        
        return pipeline_steps
    
    def automated_preprocessing(self, X, y=None):
        """자동화된 전처리"""
        print("\n자동화된 데이터 전처리:")
        print("-" * 50)
        
        X_processed = X.copy()
        
        # 1. 데이터 타입 분석
        numeric_cols = X_processed.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = X_processed.select_dtypes(include=['object']).columns.tolist()
        
        print(f"수치형 변수: {len(numeric_cols)}개")
        print(f"범주형 변수: {len(categorical_cols)}개")
        
        # 2. 결측값 처리
        missing_info = X_processed.isnull().sum()
        if missing_info.sum() > 0:
            print(f"결측값 있는 변수: {missing_info[missing_info > 0].to_dict()}")
            
            # 수치형: 평균으로 채우기
            for col in numeric_cols:
                if X_processed[col].isnull().sum() > 0:
                    X_processed[col].fillna(X_processed[col].mean(), inplace=True)
            
            # 범주형: 최빈값으로 채우기
            for col in categorical_cols:
                if X_processed[col].isnull().sum() > 0:
                    X_processed[col].fillna(X_processed[col].mode()[0], inplace=True)
        
        # 3. 범주형 변수 인코딩
        if categorical_cols:
            print(f"범주형 변수 인코딩: {categorical_cols}")
            
            # 카디널리티 확인
            for col in categorical_cols:
                unique_count = X_processed[col].nunique()
                if unique_count <= 10:
                    # One-hot encoding
                    dummies = pd.get_dummies(X_processed[col], prefix=col, drop_first=True)
                    X_processed = pd.concat([X_processed.drop(col, axis=1), dummies], axis=1)
                else:
                    # Label encoding
                    le = LabelEncoder()
                    X_processed[col] = le.fit_transform(X_processed[col])
        
        # 4. 이상치 탐지 (IQR 방법)
        for col in numeric_cols:
            if col in X_processed.columns:
                Q1 = X_processed[col].quantile(0.25)
                Q3 = X_processed[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers = ((X_processed[col] < lower_bound) | (X_processed[col] > upper_bound)).sum()
                if outliers > 0:
                    print(f"{col}: {outliers}개 이상치 탐지")
                    # 이상치를 경계값으로 클리핑
                    X_processed[col] = X_processed[col].clip(lower_bound, upper_bound)
        
        # 5. 특성 스케일링
        scaler = StandardScaler()
        numeric_cols_final = X_processed.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols_final:
            X_processed[numeric_cols_final] = scaler.fit_transform(X_processed[numeric_cols_final])
            print(f"스케일링 적용: {len(numeric_cols_final)}개 수치형 변수")
        
        print(f"전처리 완료: {X.shape} → {X_processed.shape}")
        
        return X_processed
    
    def automated_feature_engineering(self, X, y, max_features=100):
        """자동화된 특성 공학"""
        print("\n자동화된 특성 공학:")
        print("-" * 50)
        
        X_engineered = X.copy()
        original_features = X.shape[1]
        
        # 1. 다항식 특성 생성 (2차까지)
        from sklearn.preprocessing import PolynomialFeatures
        
        # 수치형 변수만 선택
        numeric_cols = X_engineered.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_cols) >= 2 and len(numeric_cols) <= 10:  # 너무 많으면 조합 폭발
            poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)
            X_poly = poly.fit_transform(X_engineered[numeric_cols])
            
            # 새로운 특성 이름 생성
            poly_feature_names = poly.get_feature_names_out(numeric_cols)
            new_features = poly_feature_names[len(numeric_cols):]  # 원래 특성 제외
            
            if len(new_features) <= 50:  # 너무 많은 특성 생성 방지
                X_poly_df = pd.DataFrame(X_poly[:, len(numeric_cols):], columns=new_features)
                X_engineered = pd.concat([X_engineered, X_poly_df], axis=1)
                print(f"다항식 특성 생성: {len(new_features)}개")
        
        # 2. 특성 선택 (상호 정보량 기반)
        from sklearn.feature_selection import SelectKBest, mutual_info_classif, mutual_info_regression
        
        if X_engineered.shape[1] > max_features:
            if self.task_type == 'classification':
                selector = SelectKBest(score_func=mutual_info_classif, k=max_features)
            else:
                selector = SelectKBest(score_func=mutual_info_regression, k=max_features)
            
            X_selected = selector.fit_transform(X_engineered, y)
            selected_features = X_engineered.columns[selector.get_support()].tolist()
            X_engineered = pd.DataFrame(X_selected, columns=selected_features)
            print(f"특성 선택: {X_selected.shape[1]}개 선택")
        
        print(f"특성 공학 완료: {original_features}개 → {X_engineered.shape[1]}개")
        
        return X_engineered
    
    def run_automl_pipeline(self, X, y, test_size=0.2):
        """전체 AutoML 파이프라인 실행"""
        print("=" * 80)
        print("AutoML 파이프라인 실행")
        print("=" * 80)
        
        start_time = time.time()
        
        # 1. 데이터 분할
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42,
            stratify=y if self.task_type == 'classification' else None
        )
        
        print(f"데이터 분할: 훈련 {X_train.shape[0]}개, 테스트 {X_test.shape[0]}개")
        
        # 2. 자동화된 전처리
        X_train_processed = self.automated_preprocessing(X_train, y_train)
        X_test_processed = self.automated_preprocessing(X_test)
        
        # 3. 특성 공학
        X_train_engineered = self.automated_feature_engineering(X_train_processed, y_train)
        # 테스트 세트는 같은 변환 적용 (실제로는 파이프라인으로 처리해야 함)
        X_test_engineered = X_test_processed[X_train_engineered.columns]
        
        # 4. CASH 문제 해결
        X_train_val, X_val, y_train_val, y_val = train_test_split(
            X_train_engineered, y_train, test_size=0.2, random_state=42,
            stratify=y_train if self.task_type == 'classification' else None
        )
        
        cash_solver = CASHSolver(self.task_type)
        study = cash_solver.solve_cash_problem(X_train_val, y_train_val, X_val, y_val, n_trials=50)
        
        # 5. 최종 모델 훈련 및 평가
        best_model = cash_solver.best_pipeline['model']
        best_model.fit(X_train_engineered, y_train)
        
        y_pred = best_model.predict(X_test_engineered)
        
        if self.task_type == 'classification':
            final_score = accuracy_score(y_test, y_pred)
            metric_name = 'Accuracy'
        else:
            final_score = r2_score(y_test, y_pred)
            metric_name = 'R² Score'
        
        total_time = time.time() - start_time
        
        print(f"\n" + "=" * 50)
        print("AutoML 파이프라인 결과")
        print("=" * 50)
        print(f"최종 {metric_name}: {final_score:.4f}")
        print(f"총 실행 시간: {total_time:.2f}초")
        print(f"최적 알고리즘: {cash_solver.best_pipeline['algorithm']}")
        
        self.best_pipeline = {
            'preprocessing': 'automated',
            'feature_engineering': 'polynomial + selection',
            'model': best_model,
            'score': final_score,
            'time': total_time
        }
        
        return self.best_pipeline


class NeuralArchitectureSearch:
    """Neural Architecture Search (NAS)"""
    
    def __init__(self, search_space_type='micro'):
        """NAS 초기화"""
        self.search_space_type = search_space_type  # 'micro' or 'macro'
        self.architecture_history = []
        self.performance_history = []
        
    def explain_nas_concepts(self):
        """NAS 개념 설명"""
        print("=" * 80)
        print("Neural Architecture Search (NAS)")
        print("=" * 80)
        
        concepts = {
            "1. Search Space": {
                "Macro Search": "전체 네트워크 구조 (레이어 수, 타입, 연결)",
                "Micro Search": "셀/블록 내부 구조 (연산 타입, 연결 패턴)",
                "Mixed Search": "매크로 + 마이크로 결합"
            },
            "2. Search Strategy": {
                "Random Search": "무작위 아키텍처 샘플링",
                "Evolutionary Algorithm": "진화 알고리즘 기반 탐색",
                "Reinforcement Learning": "컨트롤러 네트워크로 아키텍처 생성",
                "Gradient-based": "미분 가능한 아키텍처 탐색",
                "Bayesian Optimization": "베이지안 최적화"
            },
            "3. Performance Estimation": {
                "Training from Scratch": "각 아키텍처를 처음부터 훈련",
                "Weight Sharing": "슈퍼넷에서 가중치 공유",
                "Performance Predictor": "성능 예측 모델 사용",
                "Early Stopping": "조기 종료로 시간 단축"
            }
        }
        
        for category, items in concepts.items():
            print(f"\n{category}:")
            for item, desc in items.items():
                print(f"  • {item}: {desc}")
        
        return concepts
    
    def define_search_space(self, input_shape=(28, 28, 1), num_classes=10):
        """검색 공간 정의"""
        if not KERAS_AVAILABLE:
            print("Keras가 설치되지 않아 검색 공간을 정의할 수 없습니다.")
            return {}
        
        search_space = {
            'conv_layers': {
                'num_layers': (1, 4),
                'filters': [16, 32, 64, 128],
                'kernel_size': [3, 5, 7],
                'activation': ['relu', 'tanh', 'elu']
            },
            'pooling': {
                'type': ['max', 'avg'],
                'pool_size': [2, 3]
            },
            'dense_layers': {
                'num_layers': (1, 3),
                'units': [64, 128, 256, 512],
                'activation': ['relu', 'tanh', 'elu']
            },
            'dropout': {
                'rate': (0.0, 0.5)
            },
            'optimizer': {
                'type': ['adam', 'sgd', 'rmsprop'],
                'learning_rate': (0.0001, 0.1)
            }
        }
        
        print("검색 공간 정의:")
        for component, params in search_space.items():
            print(f"  {component}: {params}")
        
        return search_space
    
    def random_architecture_search(self, X_train, y_train, X_val, y_val, 
                                 num_trials=10, epochs_per_trial=5):
        """랜덤 아키텍처 탐색"""
        if not KERAS_AVAILABLE:
            print("Keras가 설치되지 않아 NAS를 실행할 수 없습니다.")
            return None
        
        print("=" * 80)
        print("Random Architecture Search")
        print("=" * 80)
        
        input_shape = X_train.shape[1:]
        num_classes = len(np.unique(y_train))
        
        search_space = self.define_search_space(input_shape, num_classes)
        best_architecture = None
        best_performance = 0
        
        for trial in range(num_trials):
            print(f"\nTrial {trial + 1}/{num_trials}")
            
            # 랜덤 아키텍처 생성
            architecture = self._generate_random_architecture(search_space)
            
            try:
                # 모델 생성
                model = self._build_model(architecture, input_shape, num_classes)
                
                # 훈련
                model.fit(X_train, y_train, 
                         validation_data=(X_val, y_val),
                         epochs=epochs_per_trial,
                         verbose=0)
                
                # 평가
                loss, accuracy = model.evaluate(X_val, y_val, verbose=0)
                
                print(f"  Architecture: {self._architecture_to_string(architecture)}")
                print(f"  Validation Accuracy: {accuracy:.4f}")
                
                # 최고 성능 업데이트
                if accuracy > best_performance:
                    best_performance = accuracy
                    best_architecture = architecture
                
                # 히스토리 저장
                self.architecture_history.append(architecture)
                self.performance_history.append(accuracy)
                
            except Exception as e:
                print(f"  Architecture failed: {e}")
                continue
        
        print(f"\n최고 성능 아키텍처:")
        print(f"  성능: {best_performance:.4f}")
        print(f"  구조: {self._architecture_to_string(best_architecture)}")
        
        # 결과 시각화
        self._plot_nas_results()
        
        return best_architecture, best_performance
    
    def _generate_random_architecture(self, search_space):
        """랜덤 아키텍처 생성"""
        architecture = {}
        
        # Convolutional layers
        num_conv_layers = np.random.randint(*search_space['conv_layers']['num_layers'])
        architecture['conv_layers'] = []
        for i in range(num_conv_layers):
            layer = {
                'filters': np.random.choice(search_space['conv_layers']['filters']),
                'kernel_size': np.random.choice(search_space['conv_layers']['kernel_size']),
                'activation': np.random.choice(search_space['conv_layers']['activation'])
            }
            architecture['conv_layers'].append(layer)
        
        # Pooling
        architecture['pooling'] = {
            'type': np.random.choice(search_space['pooling']['type']),
            'pool_size': np.random.choice(search_space['pooling']['pool_size'])
        }
        
        # Dense layers
        num_dense_layers = np.random.randint(*search_space['dense_layers']['num_layers'])
        architecture['dense_layers'] = []
        for i in range(num_dense_layers):
            layer = {
                'units': np.random.choice(search_space['dense_layers']['units']),
                'activation': np.random.choice(search_space['dense_layers']['activation'])
            }
            architecture['dense_layers'].append(layer)
        
        # Dropout
        architecture['dropout'] = {
            'rate': np.random.uniform(*search_space['dropout']['rate'])
        }
        
        # Optimizer
        architecture['optimizer'] = {
            'type': np.random.choice(search_space['optimizer']['type']),
            'learning_rate': np.random.uniform(*search_space['optimizer']['learning_rate'])
        }
        
        return architecture
    
    def _build_model(self, architecture, input_shape, num_classes):
        """아키텍처에서 Keras 모델 생성"""
        model = Sequential()
        
        # 첫 번째 Conv layer
        if architecture['conv_layers']:
            first_conv = architecture['conv_layers'][0]
            model.add(Conv2D(
                first_conv['filters'],
                first_conv['kernel_size'],
                activation=first_conv['activation'],
                input_shape=input_shape
            ))
            
            # 나머지 Conv layers
            for conv_layer in architecture['conv_layers'][1:]:
                model.add(Conv2D(
                    conv_layer['filters'],
                    conv_layer['kernel_size'],
                    activation=conv_layer['activation']
                ))
            
            # Pooling
            if architecture['pooling']['type'] == 'max':
                model.add(MaxPooling2D(architecture['pooling']['pool_size']))
            else:
                from keras.layers import AveragePooling2D
                model.add(AveragePooling2D(architecture['pooling']['pool_size']))
        
        # Flatten
        model.add(Flatten())
        
        # Dense layers
        for dense_layer in architecture['dense_layers']:
            model.add(Dense(dense_layer['units'], activation=dense_layer['activation']))
            model.add(Dropout(architecture['dropout']['rate']))
        
        # Output layer
        if num_classes == 2:
            model.add(Dense(1, activation='sigmoid'))
            loss = 'binary_crossentropy'
        else:
            model.add(Dense(num_classes, activation='softmax'))
            loss = 'sparse_categorical_crossentropy'
        
        # Optimizer
        if architecture['optimizer']['type'] == 'adam':
            optimizer = Adam(learning_rate=architecture['optimizer']['learning_rate'])
        elif architecture['optimizer']['type'] == 'sgd':
            optimizer = SGD(learning_rate=architecture['optimizer']['learning_rate'])
        else:
            optimizer = RMSprop(learning_rate=architecture['optimizer']['learning_rate'])
        
        model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])
        
        return model
    
    def _architecture_to_string(self, architecture):
        """아키텍처를 문자열로 변환"""
        parts = []
        parts.append(f"Conv×{len(architecture['conv_layers'])}")
        parts.append(f"Dense×{len(architecture['dense_layers'])}")
        parts.append(f"Drop{architecture['dropout']['rate']:.2f}")
        parts.append(f"LR{architecture['optimizer']['learning_rate']:.4f}")
        return "-".join(parts)
    
    def _plot_nas_results(self):
        """NAS 결과 시각화"""
        if not self.performance_history:
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # 성능 히스토리
        axes[0].plot(range(1, len(self.performance_history) + 1), self.performance_history, 'bo-')
        axes[0].axhline(y=max(self.performance_history), color='r', linestyle='--', alpha=0.7)
        axes[0].set_xlabel('Trial')
        axes[0].set_ylabel('Validation Accuracy')
        axes[0].set_title('NAS Performance History')
        axes[0].grid(True, alpha=0.3)
        
        # 성능 분포
        axes[1].hist(self.performance_history, bins=10, alpha=0.7, edgecolor='black')
        axes[1].axvline(x=max(self.performance_history), color='r', linestyle='--', alpha=0.7)
        axes[1].set_xlabel('Validation Accuracy')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Performance Distribution')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()


class AutoKerasWrapper:
    """AutoKeras 래퍼 클래스"""
    
    def __init__(self):
        """AutoKeras 래퍼 초기화"""
        self.model = None
        
    def run_autokeras_classification(self, X_train, y_train, X_val, y_val, max_trials=10):
        """AutoKeras 분류 실행"""
        if not AUTOKERAS_AVAILABLE:
            print("AutoKeras가 설치되지 않았습니다.")
            print("설치 방법: pip install autokeras")
            return None
        
        print("=" * 80)
        print("AutoKeras Classification")
        print("=" * 80)
        
        # 데이터 형태 변환
        if len(X_train.shape) == 2 and X_train.shape[1] > 100:
            # 고차원 데이터는 Structured Data로 처리
            print("Structured Data Classification 사용")
            clf = ak.StructuredDataClassifier(max_trials=max_trials)
        else:
            # 이미지 데이터로 처리
            print("Image Classification 사용")
            if len(X_train.shape) == 2:
                # 2D를 3D로 변환
                X_train = X_train.reshape(*X_train.shape, 1)
                X_val = X_val.reshape(*X_val.shape, 1)
            clf = ak.ImageClassifier(max_trials=max_trials)
        
        # 모델 훈련
        print(f"AutoKeras 훈련 시작 (최대 {max_trials}번 시도)...")
        
        start_time = time.time()
        clf.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=10, verbose=0)
        training_time = time.time() - start_time
        
        # 평가
        loss, accuracy = clf.evaluate(X_val, y_val, verbose=0)
        
        print(f"\nAutoKeras 결과:")
        print(f"  훈련 시간: {training_time:.2f}초")
        print(f"  검증 정확도: {accuracy:.4f}")
        
        # 최적 모델 구조 출력
        best_model = clf.export_model()
        print(f"\n최적 모델 구조:")
        best_model.summary()
        
        self.model = clf
        return clf, accuracy


class H2OAutoMLWrapper:
    """H2O AutoML 래퍼 클래스"""
    
    def __init__(self):
        """H2O AutoML 래퍼 초기화"""
        self.aml = None
        
    def run_h2o_automl(self, df, target_column, max_runtime_secs=300):
        """H2O AutoML 실행"""
        if not H2O_AVAILABLE:
            print("H2O가 설치되지 않았습니다.")
            print("설치 방법: pip install h2o")
            return None
        
        print("=" * 80)
        print("H2O AutoML")
        print("=" * 80)
        
        # H2O 초기화
        h2o.init(max_mem_size='2G', nthreads=-1)
        
        # 데이터를 H2O 프레임으로 변환
        h2o_frame = h2o.H2OFrame(df)
        
        # 타겟 변수를 범주형으로 변환 (분류 문제인 경우)
        if h2o_frame[target_column].nunique()[0, 0] < 10:
            h2o_frame[target_column] = h2o_frame[target_column].asfactor()
        
        # 훈련/테스트 분할
        train, test = h2o_frame.split_frame(ratios=[0.8], seed=42)
        
        # AutoML 설정
        x = h2o_frame.columns
        x.remove(target_column)
        y = target_column
        
        # AutoML 실행
        print(f"H2O AutoML 실행 (최대 {max_runtime_secs}초)...")
        
        aml = H2OAutoML(
            max_runtime_secs=max_runtime_secs,
            max_models=20,
            seed=42,
            project_name='automl_demo'
        )
        
        start_time = time.time()
        aml.train(x=x, y=y, training_frame=train)
        training_time = time.time() - start_time
        
        # 리더보드 출력
        print(f"\n훈련 완료 (실제 시간: {training_time:.2f}초)")
        print("\nH2O AutoML 리더보드:")
        leaderboard = aml.leaderboard.as_data_frame()
        print(leaderboard.head(10))
        
        # 최고 모델 평가
        best_model = aml.leader
        performance = best_model.model_performance(test)
        
        print(f"\n최고 모델: {best_model.model_id}")
        print(f"테스트 성능:")
        print(performance)
        
        self.aml = aml
        
        # H2O 종료
        h2o.cluster().shutdown(prompt=False)
        
        return aml, leaderboard


def demonstrate_automl_nas():
    """AutoML과 NAS 전체 시연"""
    print("=" * 80)
    print("Week 3: AutoML과 신경 구조 탐색 (NAS)")
    print("=" * 80)
    
    # 1. CASH 문제 해결
    print("\n### 1. CASH 문제 해결 ###")
    
    # 분류 데이터
    X_class, y_class = make_classification(
        n_samples=1000, n_features=20, n_informative=15,
        n_redundant=5, random_state=42
    )
    
    cash_solver = CASHSolver('classification')
    X_train, X_test, y_train, y_test = train_test_split(
        X_class, y_class, test_size=0.2, random_state=42
    )
    X_train_val, X_val, y_train_val, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )
    
    study = cash_solver.solve_cash_problem(X_train_val, y_train_val, X_val, y_val, n_trials=30)
    
    # 2. AutoML 파이프라인
    print("\n### 2. AutoML 파이프라인 ###")
    
    # DataFrame 생성 (전처리 시연용)
    df_class = pd.DataFrame(X_class, columns=[f'feature_{i}' for i in range(X_class.shape[1])])
    # 몇 개 범주형 변수 추가
    df_class['cat_feature_1'] = np.random.choice(['A', 'B', 'C'], len(df_class))
    df_class['cat_feature_2'] = np.random.choice(['X', 'Y'], len(df_class))
    df_class['target'] = y_class
    
    automl_pipeline = AutoMLPipeline('classification', time_budget=600)
    automl_pipeline.explain_automl_pipeline()
    
    # 일부 결측값 추가
    df_class.loc[np.random.choice(df_class.index, 50), 'feature_0'] = np.nan
    df_class.loc[np.random.choice(df_class.index, 30), 'cat_feature_1'] = np.nan
    
    X_automl = df_class.drop('target', axis=1)
    y_automl = df_class['target']
    
    best_pipeline = automl_pipeline.run_automl_pipeline(X_automl, y_automl)
    
    # 3. Neural Architecture Search
    print("\n### 3. Neural Architecture Search ###")
    
    nas = NeuralArchitectureSearch()
    nas.explain_nas_concepts()
    
    if KERAS_AVAILABLE:
        # 간단한 이미지 데이터로 NAS 시연
        from sklearn.datasets import load_digits
        digits = load_digits()
        X_digits = digits.data.reshape(-1, 8, 8, 1).astype('float32') / 16.0
        y_digits = digits.target
        
        X_train_nas, X_test_nas, y_train_nas, y_test_nas = train_test_split(
            X_digits, y_digits, test_size=0.2, random_state=42
        )
        
        # 작은 검증 세트
        X_train_small = X_train_nas[:200]
        y_train_small = y_train_nas[:200]
        X_val_small = X_test_nas[:50]
        y_val_small = y_test_nas[:50]
        
        best_arch, best_perf = nas.random_architecture_search(
            X_train_small, y_train_small, X_val_small, y_val_small,
            num_trials=5, epochs_per_trial=3
        )
    
    # 4. AutoKeras (사용 가능한 경우)
    print("\n### 4. AutoKeras ###")
    
    if AUTOKERAS_AVAILABLE and KERAS_AVAILABLE:
        ak_wrapper = AutoKerasWrapper()
        ak_model, ak_accuracy = ak_wrapper.run_autokeras_classification(
            X_train_small, y_train_small, X_val_small, y_val_small, max_trials=3
        )
    else:
        print("AutoKeras 또는 Keras가 설치되지 않았습니다.")
    
    # 5. H2O AutoML (사용 가능한 경우)
    print("\n### 5. H2O AutoML ###")
    
    if H2O_AVAILABLE:
        h2o_wrapper = H2OAutoMLWrapper()
        try:
            h2o_aml, h2o_leaderboard = h2o_wrapper.run_h2o_automl(
                df_class, 'target', max_runtime_secs=120
            )
        except Exception as e:
            print(f"H2O AutoML 실행 중 오류: {e}")
    else:
        print("H2O가 설치되지 않았습니다.")
    
    print("\n" + "=" * 80)
    print("Week 3: AutoML과 신경 구조 탐색 완료!")
    print("다음 주차: 온라인 학습과 스트림 처리")
    print("=" * 80)


if __name__ == "__main__":
    # 전체 시연 실행
    demonstrate_automl_nas()