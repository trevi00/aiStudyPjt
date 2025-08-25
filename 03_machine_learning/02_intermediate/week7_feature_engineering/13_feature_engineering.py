"""
머신러닝 중급 과정 - Week 7: 특성 공학 (Feature Engineering)

학습 목표:
1. 특성 스케일링과 정규화 기법들
2. 범주형 변수 인코딩 방법들
3. 다항식 특성과 상호작용 항 생성
4. 특성 선택 알고리즘과 자동 특성 생성

작성자: AI 튜터
작성일: 2025년
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_boston, make_classification, load_wine
from sklearn.preprocessing import (StandardScaler, MinMaxScaler, RobustScaler, 
                                 Normalizer, QuantileTransformer, PowerTransformer,
                                 LabelEncoder, OneHotEncoder, OrdinalEncoder,
                                 PolynomialFeatures, KBinsDiscretizer)
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, Lasso
from sklearn.feature_selection import (SelectKBest, f_classif, f_regression, 
                                     mutual_info_classif, RFE, SelectFromModel,
                                     SequentialFeatureSelector)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import mean_squared_error, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = ['Malgun Gothic', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class FeatureEngineeringTutorial:
    """특성 공학 학습을 위한 종합 클래스"""
    
    def __init__(self):
        """초기화"""
        self.models = {}
        self.results = {}
        
    def demonstrate_feature_engineering_importance(self):
        """특성 공학의 중요성 시연"""
        print("=" * 60)
        print("🎯 특성 공학의 중요성")
        print("=" * 60)
        
        print("\n📚 특성 공학이란?")
        print("  • 원시 데이터를 ML 알고리즘에 적합한 형태로 변환")
        print("  • 도메인 지식을 활용한 새로운 특성 창조")
        print("  • 데이터의 품질과 표현력 향상")
        print("  • 모델 성능에 가장 큰 영향을 미치는 요소")
        
        print("\n💡 앤드류 응(Andrew Ng)의 명언:")
        print('  "Coming up with features is difficult, time-consuming, requires')
        print('   expert knowledge. Applied machine learning is basically feature engineering."')
        
        # 특성 공학 전후 성능 비교
        self._demonstrate_before_after_feature_engineering()
        
        print("\n🛠️ 특성 공학의 주요 영역:")
        print("  1. 특성 변환 (Transformation)")
        print("  2. 특성 생성 (Creation)")
        print("  3. 특성 선택 (Selection)")
        print("  4. 특성 추출 (Extraction)")
        
    def _demonstrate_before_after_feature_engineering(self):
        """특성 공학 전후 성능 비교"""
        print(f"\n🔬 특성 공학 효과 실험:")
        
        # 간단한 데이터 생성
        np.random.seed(42)
        n_samples = 1000
        
        # 원시 특성들
        x1 = np.random.randn(n_samples)
        x2 = np.random.randn(n_samples)
        x3 = np.random.randn(n_samples)
        
        # 복잡한 관계로 타겟 생성 (상호작용 포함)
        y = (2 * x1 + 3 * x2 * x3 + 0.5 * x1**2 + 
             np.sin(x2) + np.random.randn(n_samples) * 0.1)
        
        # 원시 데이터
        X_raw = np.column_stack([x1, x2, x3])
        
        # 특성 공학 적용
        X_engineered = np.column_stack([
            x1, x2, x3,           # 원래 특성
            x1**2, x2**2, x3**2,  # 제곱 특성
            x1*x2, x1*x3, x2*x3,  # 상호작용 특성
            np.sin(x1), np.sin(x2), np.sin(x3),  # 비선형 변환
            np.log(np.abs(x1) + 1), np.log(np.abs(x2) + 1)  # 로그 변환
        ])
        
        # 성능 비교
        models = {
            '원시 데이터': X_raw,
            '특성 공학 적용': X_engineered
        }
        
        results = []
        
        for name, X in models.items():
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.3, random_state=42
            )
            
            # 선형 회귀
            lr = LinearRegression()
            lr.fit(X_train, y_train)
            
            train_score = lr.score(X_train, y_train)
            test_score = lr.score(X_test, y_test)
            
            results.append({
                '데이터': name,
                '특성 수': X.shape[1],
                '훈련 R²': f"{train_score:.4f}",
                '테스트 R²': f"{test_score:.4f}"
            })
        
        results_df = pd.DataFrame(results)
        print(results_df.to_string(index=False))
        
        print(f"\n📊 개선 효과:")
        raw_r2 = float(results[0]['테스트 R²'])
        eng_r2 = float(results[1]['테스트 R²'])
        improvement = ((eng_r2 - raw_r2) / raw_r2) * 100
        print(f"  R² 점수 향상: {improvement:.1f}%")
        
    def feature_scaling_comprehensive(self):
        """특성 스케일링 종합 분석"""
        print("\n" + "=" * 60)
        print("📏 특성 스케일링과 정규화")
        print("=" * 60)
        
        print("📚 스케일링이 필요한 이유:")
        print("  • 특성별 단위와 범위가 다름")
        print("  • 거리 기반 알고리즘에 필수")
        print("  • 경사하강법 수렴 속도 향상")
        print("  • 정규화 효과 일관성 확보")
        
        # 다양한 분포의 데이터 생성
        np.random.seed(42)
        n_samples = 1000
        
        # 다양한 특성들
        features = {
            '나이': np.random.normal(35, 10, n_samples),
            '소득': np.random.exponential(50000, n_samples),
            '점수': np.random.uniform(0, 100, n_samples),
            '이상치_포함': np.concatenate([
                np.random.normal(10, 2, int(n_samples*0.95)),
                np.random.normal(50, 5, int(n_samples*0.05))  # 이상치
            ])
        }
        
        df = pd.DataFrame(features)
        
        # 원본 데이터 분포 시각화
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        
        # 원본 분포
        for i, (name, data) in enumerate(features.items()):
            ax = axes[0, i]
            ax.hist(data, bins=50, alpha=0.7, density=True)
            ax.set_title(f'{name} (원본)')
            ax.set_xlabel('값')
            ax.set_ylabel('밀도')
            ax.grid(True, alpha=0.3)
        
        # 다양한 스케일링 방법들
        scalers = {
            'StandardScaler': StandardScaler(),
            'MinMaxScaler': MinMaxScaler(),
            'RobustScaler': RobustScaler(),
            'QuantileTransformer': QuantileTransformer(output_distribution='uniform')
        }
        
        # 각 스케일러별 효과 비교 (첫 번째 특성으로)
        feature_data = df.iloc[:, 0].values.reshape(-1, 1)
        
        for i, (name, scaler) in enumerate(scalers.items()):
            scaled_data = scaler.fit_transform(feature_data)
            
            ax = axes[1, i]
            ax.hist(scaled_data, bins=50, alpha=0.7, density=True)
            ax.set_title(f'{name}')
            ax.set_xlabel('변환된 값')
            ax.set_ylabel('밀도')
            ax.grid(True, alpha=0.3)
        
        plt.suptitle('다양한 특성 스케일링 방법 비교', fontsize=16)
        plt.tight_layout()
        plt.show()
        
        # 스케일러별 특성 설명
        self._explain_scaling_methods()
        
        # 모델 성능에 미치는 영향
        self._demonstrate_scaling_impact_on_models(df)
        
    def _explain_scaling_methods(self):
        """스케일링 방법들 설명"""
        print(f"\n💡 스케일링 방법별 특징:")
        
        print(f"\n  📊 StandardScaler (표준화):")
        print(f"    공식: (x - μ) / σ")
        print(f"    결과: 평균=0, 표준편차=1")
        print(f"    적용: 정규분포 데이터, 대부분의 경우")
        print(f"    주의: 이상치에 민감")
        
        print(f"\n  📏 MinMaxScaler (최소-최대 정규화):")
        print(f"    공식: (x - min) / (max - min)")
        print(f"    결과: 범위 [0, 1]")
        print(f"    적용: 균등분포 데이터, 신경망")
        print(f"    주의: 이상치에 매우 민감")
        
        print(f"\n  🛡️ RobustScaler (로버스트 스케일링):")
        print(f"    공식: (x - median) / IQR")
        print(f"    결과: 중앙값=0, IQR=1")
        print(f"    적용: 이상치가 많은 데이터")
        print(f"    장점: 이상치에 강함")
        
        print(f"\n  📈 QuantileTransformer (분위수 변환):")
        print(f"    방법: 누적분포함수 기반")
        print(f"    결과: 균등분포 또는 정규분포")
        print(f"    적용: 비선형 변환 필요시")
        print(f"    장점: 분포 형태 변경")
        
        print(f"\n  ⚡ PowerTransformer (거듭제곱 변환):")
        print(f"    방법: Box-Cox, Yeo-Johnson")
        print(f"    결과: 정규분포에 가깝게")
        print(f"    적용: 왜곡된 분포 정규화")
        print(f"    장점: 분산 안정화")
        
    def _demonstrate_scaling_impact_on_models(self, df):
        """모델 성능에 대한 스케일링 영향"""
        print(f"\n🎯 모델별 스케일링 영향 분석:")
        
        # 타겟 변수 생성 (분류 문제)
        y = (df['소득'] > df['소득'].median()).astype(int)
        X = df.values
        
        # 훈련/테스트 분할
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        
        # 다양한 모델들
        models = {
            'k-NN': KNeighborsClassifier(n_neighbors=5),
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'SVM': SVC(random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
        }
        
        # 스케일러들
        scalers = {
            '스케일링 없음': None,
            'StandardScaler': StandardScaler(),
            'MinMaxScaler': MinMaxScaler(),
            'RobustScaler': RobustScaler()
        }
        
        results = []
        
        for scaler_name, scaler in scalers.items():
            if scaler is not None:
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)
            else:
                X_train_scaled = X_train
                X_test_scaled = X_test
            
            for model_name, model in models.items():
                try:
                    model.fit(X_train_scaled, y_train)
                    accuracy = model.score(X_test_scaled, y_test)
                    
                    results.append({
                        '스케일링': scaler_name,
                        '모델': model_name,
                        '정확도': f"{accuracy:.4f}"
                    })
                except Exception as e:
                    results.append({
                        '스케일링': scaler_name,
                        '모델': model_name,
                        '정확도': "오류"
                    })
        
        # 결과를 피벗 테이블로 변환
        results_df = pd.DataFrame(results)
        pivot_df = results_df.pivot(index='스케일링', columns='모델', values='정확도')
        
        print(pivot_df)
        
        print(f"\n📊 관찰 결과:")
        print(f"  • k-NN, SVM: 스케일링에 매우 민감")
        print(f"  • Random Forest: 스케일링에 상대적으로 둔감")
        print(f"  • Logistic Regression: 스케일링으로 수렴 개선")
        
    def categorical_encoding_techniques(self):
        """범주형 변수 인코딩 기법들"""
        print("\n" + "=" * 60)
        print("🏷️ 범주형 변수 인코딩")
        print("=" * 60)
        
        print("📚 범주형 변수 처리의 중요성:")
        print("  • 대부분의 ML 알고리즘은 수치형 입력 필요")
        print("  • 잘못된 인코딩은 성능 저하 원인")
        print("  • 범주의 의미와 관계를 보존해야 함")
        
        # 범주형 데이터 생성
        np.random.seed(42)
        n_samples = 1000
        
        # 다양한 유형의 범주형 변수
        data = {
            # 명목형 (순서 없음)
            '도시': np.random.choice(['서울', '부산', '대구', '인천', '광주'], n_samples),
            '직업': np.random.choice(['개발자', '디자이너', '마케터', '영업', '기획자'], n_samples),
            
            # 순서형 (순서 있음)
            '교육수준': np.random.choice(['고졸', '대졸', '석사', '박사'], n_samples),
            '만족도': np.random.choice(['매우불만', '불만', '보통', '만족', '매우만족'], n_samples),
            
            # 고카디널리티 (범주 많음)
            '부서코드': np.random.choice([f'DEPT_{i:03d}' for i in range(50)], n_samples),
            
            # 수치형 (비교용)
            '나이': np.random.randint(20, 65, n_samples),
            '소득': np.random.normal(5000, 1500, n_samples)
        }
        
        df = pd.DataFrame(data)
        
        # 타겟 변수 생성 (복잡한 관계)
        df['타겟'] = (
            (df['교육수준'].map({'고졸': 1, '대졸': 2, '석사': 3, '박사': 4}) * 0.3) +
            (df['만족도'].map({'매우불만': 1, '불만': 2, '보통': 3, '만족': 4, '매우만족': 5}) * 0.2) +
            (df['소득'] / 1000 * 0.1) +
            np.random.randn(n_samples) * 0.1 > 2
        ).astype(int)
        
        print(f"\n📊 데이터 정보:")
        print(f"  샘플 수: {len(df)}")
        print(f"  범주형 변수: 5개")
        print(f"  수치형 변수: 2개")
        
        # 범주형 변수별 고유값 수
        categorical_cols = ['도시', '직업', '교육수준', '만족도', '부서코드']
        for col in categorical_cols:
            print(f"  {col}: {df[col].nunique()}개 범주")
        
        # 다양한 인코딩 방법 시연
        self._demonstrate_encoding_methods(df, categorical_cols)
        
        # 인코딩 방법별 성능 비교
        self._compare_encoding_performance(df, categorical_cols)
        
    def _demonstrate_encoding_methods(self, df, categorical_cols):
        """다양한 인코딩 방법 시연"""
        print(f"\n🔧 인코딩 방법들:")
        
        # 1. 레이블 인코딩
        print(f"\n  1️⃣ 레이블 인코딩 (Label Encoding):")
        le = LabelEncoder()
        city_encoded = le.fit_transform(df['도시'])
        print(f"    원본: {df['도시'].head().tolist()}")
        print(f"    인코딩: {city_encoded[:5].tolist()}")
        print(f"    문제점: 순서 관계 없는데 숫자로 변환 (서울=0 < 부산=1?)")
        
        # 2. 원-핫 인코딩
        print(f"\n  2️⃣ 원-핫 인코딩 (One-Hot Encoding):")
        ohe = OneHotEncoder(sparse_output=False)
        city_onehot = ohe.fit_transform(df[['도시']])
        print(f"    특성 수: 1 → {city_onehot.shape[1]}")
        print(f"    특성명: {ohe.get_feature_names_out()}")
        print(f"    첫 번째 샘플: {city_onehot[0]}")
        
        # 3. 순서 인코딩
        print(f"\n  3️⃣ 순서 인코딩 (Ordinal Encoding):")
        education_order = ['고졸', '대졸', '석사', '박사']
        oe = OrdinalEncoder(categories=[education_order])
        education_encoded = oe.fit_transform(df[['교육수준']])
        print(f"    순서: {education_order}")
        print(f"    인코딩: 고졸=0, 대졸=1, 석사=2, 박사=3")
        
        # 4. 빈도 인코딩
        print(f"\n  4️⃣ 빈도 인코딩 (Frequency Encoding):")
        freq_encoding = df['직업'].value_counts().to_dict()
        job_freq_encoded = df['직업'].map(freq_encoding)
        print(f"    빈도 매핑: {freq_encoding}")
        print(f"    예시: 개발자 → {freq_encoding.get('개발자', 0)}회 출현")
        
        # 5. 타겟 인코딩 (간단 버전)
        print(f"\n  5️⃣ 타겟 인코딩 (Target Encoding):")
        target_encoding = df.groupby('도시')['타겟'].mean().to_dict()
        city_target_encoded = df['도시'].map(target_encoding)
        print(f"    타겟 평균: {target_encoding}")
        print(f"    예시: 서울의 타겟 평균 → {target_encoding.get('서울', 0):.3f}")
        
        # 시각화
        self._visualize_encoding_methods(df)
        
    def _visualize_encoding_methods(self, df):
        """인코딩 방법 시각화"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.ravel()
        
        # 1. 원본 범주형 데이터
        ax = axes[0]
        df['도시'].value_counts().plot(kind='bar', ax=ax)
        ax.set_title('원본 범주형 데이터 (도시)')
        ax.set_ylabel('빈도')
        ax.tick_params(axis='x', rotation=45)
        
        # 2. 레이블 인코딩
        ax = axes[1]
        le = LabelEncoder()
        city_label = le.fit_transform(df['도시'])
        ax.hist(city_label, bins=len(np.unique(city_label)), alpha=0.7)
        ax.set_title('레이블 인코딩')
        ax.set_xlabel('인코딩된 값')
        ax.set_ylabel('빈도')
        
        # 3. 원-핫 인코딩 히트맵
        ax = axes[2]
        ohe = OneHotEncoder(sparse_output=False)
        city_onehot = ohe.fit_transform(df[['도시']])[:10]  # 처음 10개만
        
        im = ax.imshow(city_onehot.T, aspect='auto', cmap='RdYlBu')
        ax.set_title('원-핫 인코딩 (처음 10개 샘플)')
        ax.set_xlabel('샘플')
        ax.set_ylabel('범주')
        ax.set_yticks(range(len(ohe.categories_[0])))
        ax.set_yticklabels(ohe.categories_[0])
        
        # 4. 순서 인코딩
        ax = axes[3]
        education_order = ['고졸', '대졸', '석사', '박사']
        education_mapping = {edu: i for i, edu in enumerate(education_order)}
        education_encoded = df['교육수준'].map(education_mapping)
        
        ax.hist(education_encoded, bins=len(education_order), alpha=0.7)
        ax.set_title('순서 인코딩 (교육수준)')
        ax.set_xlabel('교육 수준 (숫자)')
        ax.set_ylabel('빈도')
        ax.set_xticks(range(len(education_order)))
        ax.set_xticklabels(education_order, rotation=45)
        
        # 5. 빈도 인코딩
        ax = axes[4]
        freq_encoding = df['직업'].value_counts()
        freq_encoding.plot(kind='bar', ax=ax)
        ax.set_title('빈도 인코딩 (직업별 빈도)')
        ax.set_ylabel('빈도')
        ax.tick_params(axis='x', rotation=45)
        
        # 6. 타겟 인코딩
        ax = axes[5]
        target_by_city = df.groupby('도시')['타겟'].mean()
        target_by_city.plot(kind='bar', ax=ax)
        ax.set_title('타겟 인코딩 (도시별 타겟 평균)')
        ax.set_ylabel('타겟 평균')
        ax.tick_params(axis='x', rotation=45)
        
        plt.suptitle('다양한 범주형 변수 인코딩 방법', fontsize=16)
        plt.tight_layout()
        plt.show()
        
    def _compare_encoding_performance(self, df, categorical_cols):
        """인코딩 방법별 성능 비교"""
        print(f"\n📊 인코딩 방법별 성능 비교:")
        
        X_numeric = df[['나이', '소득']].values
        y = df['타겟'].values
        
        # 다양한 인코딩 방법으로 전처리된 데이터셋들
        datasets = {}
        
        # 1. 수치형만 사용 (베이스라인)
        datasets['수치형만'] = X_numeric
        
        # 2. 레이블 인코딩
        X_label = X_numeric.copy()
        for col in categorical_cols:
            le = LabelEncoder()
            encoded = le.fit_transform(df[col]).reshape(-1, 1)
            X_label = np.hstack([X_label, encoded])
        datasets['레이블 인코딩'] = X_label
        
        # 3. 원-핫 인코딩 (저카디널리티만)
        X_onehot = X_numeric.copy()
        low_card_cols = ['도시', '직업', '교육수준', '만족도']  # 부서코드 제외
        
        for col in low_card_cols:
            ohe = OneHotEncoder(sparse_output=False, drop='first')  # 첫 번째 더미 제거
            encoded = ohe.fit_transform(df[[col]])
            X_onehot = np.hstack([X_onehot, encoded])
        datasets['원-핫 인코딩'] = X_onehot
        
        # 4. 순서 인코딩 (순서가 있는 변수만)
        X_ordinal = X_numeric.copy()
        
        # 순서가 있는 변수
        education_order = ['고졸', '대졸', '석사', '박사']
        satisfaction_order = ['매우불만', '불만', '보통', '만족', '매우만족']
        
        education_mapping = {edu: i for i, edu in enumerate(education_order)}
        satisfaction_mapping = {sat: i for i, sat in enumerate(satisfaction_order)}
        
        X_ordinal = np.hstack([X_ordinal, 
                              df['교육수준'].map(education_mapping).values.reshape(-1, 1),
                              df['만족도'].map(satisfaction_mapping).values.reshape(-1, 1)])
        
        # 나머지는 레이블 인코딩
        for col in ['도시', '직업']:
            le = LabelEncoder()
            encoded = le.fit_transform(df[col]).reshape(-1, 1)
            X_ordinal = np.hstack([X_ordinal, encoded])
        datasets['혼합 인코딩'] = X_ordinal
        
        # 성능 비교
        results = []
        
        for name, X in datasets.items():
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
            
            # 스케일링
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # 모델 훈련
            model = LogisticRegression(random_state=42, max_iter=1000)
            model.fit(X_train_scaled, y_train)
            
            accuracy = model.score(X_test_scaled, y_test)
            
            results.append({
                '인코딩 방법': name,
                '특성 수': X.shape[1],
                '정확도': f"{accuracy:.4f}"
            })
        
        results_df = pd.DataFrame(results)
        print(results_df.to_string(index=False))
        
        print(f"\n💡 관찰 결과:")
        print(f"  • 범주형 변수 추가로 성능 향상")
        print(f"  • 적절한 인코딩 방법 선택 중요")
        print(f"  • 특성 수와 성능의 트레이드오프")
        
    def polynomial_features_and_interactions(self):
        """다항식 특성과 상호작용 항"""
        print("\n" + "=" * 60)
        print("🔢 다항식 특성과 상호작용 항")
        print("=" * 60)
        
        print("📚 다항식 특성의 목적:")
        print("  • 비선형 관계 모델링")
        print("  • 특성 간 상호작용 포착")
        print("  • 모델 표현력 향상")
        print("  • 선형 모델의 한계 극복")
        
        # 비선형 관계가 있는 데이터 생성
        np.random.seed(42)
        n_samples = 300
        
        X1 = np.random.uniform(-2, 2, n_samples)
        X2 = np.random.uniform(-2, 2, n_samples)
        
        # 복잡한 비선형 관계
        y = (2 * X1**2 + 3 * X2**2 + 1.5 * X1 * X2 + 
             0.5 * X1**3 + np.random.randn(n_samples) * 0.5)
        
        X_original = np.column_stack([X1, X2])
        
        # 원본 vs 다항식 특성 성능 비교
        self._compare_polynomial_degrees(X_original, y)
        
        # 상호작용 항의 효과
        self._demonstrate_interaction_effects(X_original, y)
        
        # 실제 데이터로 다항식 특성 적용
        self._real_world_polynomial_example()
        
    def _compare_polynomial_degrees(self, X, y):
        """다항식 차수별 성능 비교"""
        print(f"\n🔍 다항식 차수별 성능 비교:")
        
        degrees = [1, 2, 3, 4, 5]
        results = []
        
        plt.figure(figsize=(15, 10))
        
        for i, degree in enumerate(degrees, 1):
            # 다항식 특성 생성
            poly = PolynomialFeatures(degree=degree, include_bias=False)
            X_poly = poly.fit_transform(X)
            
            # 훈련/테스트 분할
            X_train, X_test, y_train, y_test = train_test_split(X_poly, y, test_size=0.3, random_state=42)
            
            # Ridge 회귀 (과적합 방지)
            ridge = Ridge(alpha=1.0)
            ridge.fit(X_train, y_train)
            
            train_score = ridge.score(X_train, y_train)
            test_score = ridge.score(X_test, y_test)
            
            results.append({
                '차수': degree,
                '특성 수': X_poly.shape[1],
                '훈련 R²': f"{train_score:.4f}",
                '테스트 R²': f"{test_score:.4f}"
            })
            
            # 2D 데이터인 경우 결정 경계 시각화
            if X.shape[1] == 2 and degree <= 3:
                plt.subplot(2, 3, i)
                
                # 예측 표면 생성
                x1_range = np.linspace(X[:, 0].min(), X[:, 0].max(), 50)
                x2_range = np.linspace(X[:, 1].min(), X[:, 1].max(), 50)
                X1_grid, X2_grid = np.meshgrid(x1_range, x2_range)
                X_grid = np.column_stack([X1_grid.ravel(), X2_grid.ravel()])
                X_grid_poly = poly.transform(X_grid)
                y_pred_grid = ridge.predict(X_grid_poly).reshape(X1_grid.shape)
                
                # 등고선 그리기
                contour = plt.contour(X1_grid, X2_grid, y_pred_grid, levels=10, alpha=0.6)
                plt.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', alpha=0.8, s=30)
                plt.colorbar(contour)
                plt.title(f'차수 {degree} (R² = {test_score:.3f})')
                plt.xlabel('X1')
                plt.ylabel('X2')
        
        # 학습 곡선
        plt.subplot(2, 3, 6)
        degrees_df = pd.DataFrame(results)
        train_scores = [float(score) for score in degrees_df['훈련 R²']]
        test_scores = [float(score) for score in degrees_df['테스트 R²']]
        
        plt.plot(degrees, train_scores, 'o-', label='훈련 R²', linewidth=2)
        plt.plot(degrees, test_scores, 's-', label='테스트 R²', linewidth=2)
        plt.xlabel('다항식 차수')
        plt.ylabel('R² 점수')
        plt.title('차수별 성능 변화')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.suptitle('다항식 특성 차수별 효과', fontsize=16)
        plt.tight_layout()
        plt.show()
        
        # 결과 테이블
        print(pd.DataFrame(results).to_string(index=False))
        
        # 최적 차수 찾기
        optimal_degree = degrees[np.argmax(test_scores)]
        print(f"\n🏆 최적 차수: {optimal_degree}")
        
    def _demonstrate_interaction_effects(self, X, y):
        """상호작용 항의 효과 시연"""
        print(f"\n🤝 상호작용 항의 효과:")
        
        # 다양한 특성 조합 비교
        feature_sets = {
            '원본 특성만': X,
            '제곱항 추가': np.column_stack([X, X**2]),
            '상호작용항 추가': np.column_stack([X, X[:, 0] * X[:, 1]]),
            '모든 2차 항': PolynomialFeatures(degree=2, include_bias=False).fit_transform(X)
        }
        
        results = []
        
        for name, X_features in feature_sets.items():
            X_train, X_test, y_train, y_test = train_test_split(
                X_features, y, test_size=0.3, random_state=42
            )
            
            # 선형 회귀
            lr = LinearRegression()
            lr.fit(X_train, y_train)
            
            train_score = lr.score(X_train, y_train)
            test_score = lr.score(X_test, y_test)
            
            results.append({
                '특성 조합': name,
                '특성 수': X_features.shape[1],
                '훈련 R²': f"{train_score:.4f}",
                '테스트 R²': f"{test_score:.4f}"
            })
        
        results_df = pd.DataFrame(results)
        print(results_df.to_string(index=False))
        
        print(f"\n💡 상호작용 항 분석:")
        print(f"  • X1 * X2 항이 y = 2X1² + 3X2² + 1.5X1X2 관계 포착")
        print(f"  • 상호작용 없이는 비선형 관계 완전 모델링 불가")
        print(f"  • 과도한 특성 추가는 과적합 위험")
        
    def _real_world_polynomial_example(self):
        """실제 데이터 다항식 특성 예시"""
        print(f"\n🏠 실제 예시: 주택 가격 예측")
        
        # Boston Housing 데이터셋 대신 synthetic 데이터 생성
        np.random.seed(42)
        n_samples = 500
        
        # 주택 관련 특성들
        rooms = np.random.normal(6, 1.5, n_samples)
        age = np.random.uniform(5, 100, n_samples)
        distance = np.random.exponential(5, n_samples)
        
        # 비선형 관계가 있는 가격 모델
        price = (
            50 * rooms +                    # 방 개수
            -0.5 * age +                   # 건물 나이
            -10 * distance +               # 거리
            2 * rooms**2 +                 # 방 개수 제곱효과
            -0.01 * age**2 +              # 노후화 가속
            0.3 * rooms * distance +       # 상호작용
            np.random.randn(n_samples) * 5  # 노이즈
        )
        
        X_housing = np.column_stack([rooms, age, distance])
        feature_names = ['방_개수', '건물_나이', '도심거리']
        
        # 다항식 특성 적용 전후 비교
        models_comparison = []
        
        # 1. 원본 특성만
        X_train, X_test, y_train, y_test = train_test_split(X_housing, price, test_size=0.3, random_state=42)
        
        lr_original = LinearRegression()
        lr_original.fit(X_train, y_train)
        r2_original = lr_original.score(X_test, y_test)
        
        models_comparison.append({
            '모델': '원본 특성',
            '특성 수': X_housing.shape[1],
            'R²': f"{r2_original:.4f}"
        })
        
        # 2. 다항식 특성 (2차)
        poly = PolynomialFeatures(degree=2, include_bias=False)
        X_housing_poly = poly.fit_transform(X_housing)
        
        X_train_poly, X_test_poly, y_train, y_test = train_test_split(
            X_housing_poly, price, test_size=0.3, random_state=42
        )
        
        lr_poly = LinearRegression()
        lr_poly.fit(X_train_poly, y_train)
        r2_poly = lr_poly.score(X_test_poly, y_test)
        
        models_comparison.append({
            '모델': '다항식 특성 (2차)',
            '특성 수': X_housing_poly.shape[1],
            'R²': f"{r2_poly:.4f}"
        })
        
        # 3. 정규화된 다항식 (Ridge)
        ridge = Ridge(alpha=10)
        ridge.fit(X_train_poly, y_train)
        r2_ridge = ridge.score(X_test_poly, y_test)
        
        models_comparison.append({
            '모델': 'Ridge + 다항식',
            '특성 수': X_housing_poly.shape[1],
            'R²': f"{r2_ridge:.4f}"
        })
        
        comparison_df = pd.DataFrame(models_comparison)
        print(comparison_df.to_string(index=False))
        
        # 생성된 특성들 확인
        feature_names_poly = poly.get_feature_names_out(feature_names)
        print(f"\n🔧 생성된 다항식 특성들:")
        for i, name in enumerate(feature_names_poly[:10]):  # 처음 10개만
            print(f"  {i+1:2d}. {name}")
        if len(feature_names_poly) > 10:
            print(f"  ... 총 {len(feature_names_poly)}개 특성")
            
    def advanced_feature_engineering_techniques(self):
        """고급 특성 공학 기법들"""
        print("\n" + "=" * 60)
        print("🚀 고급 특성 공학 기법들")
        print("=" * 60)
        
        print("📚 고급 기법들:")
        print("  1. 자동 특성 생성 (Automated Feature Engineering)")
        print("  2. 특성 교차 (Feature Crossing)")
        print("  3. 비닝 (Binning/Discretization)")
        print("  4. 시간 기반 특성 생성")
        
        # 예시 데이터 생성
        np.random.seed(42)
        n_samples = 1000
        
        dates = pd.date_range('2020-01-01', periods=n_samples, freq='D')
        data = {
            'date': dates,
            'temperature': 20 + 10 * np.sin(2 * np.pi * np.arange(n_samples) / 365) + np.random.randn(n_samples) * 2,
            'humidity': 50 + 20 * np.cos(2 * np.pi * np.arange(n_samples) / 365) + np.random.randn(n_samples) * 5,
            'price': np.random.lognormal(3, 0.5, n_samples),
            'category': np.random.choice(['A', 'B', 'C', 'D'], n_samples),
            'sales': None  # 타겟 변수
        }
        
        df = pd.DataFrame(data)
        
        # 복잡한 관계로 타겟 생성
        df['sales'] = (
            100 +
            0.5 * df['temperature'] +
            -0.2 * df['humidity'] +
            0.3 * df['price'] +
            10 * np.sin(2 * np.pi * df.index / 7) +  # 주간 패턴
            5 * (df['category'] == 'A').astype(int) +
            np.random.randn(n_samples) * 5
        )
        
        # 1. 시간 기반 특성 생성
        self._create_temporal_features(df)
        
        # 2. 비닝 기법
        self._demonstrate_binning_techniques(df)
        
        # 3. 특성 교차
        self._demonstrate_feature_crossing(df)
        
        # 4. 커스텀 변환기
        self._create_custom_transformers(df)
        
    def _create_temporal_features(self, df):
        """시간 기반 특성 생성"""
        print(f"\n📅 시간 기반 특성 생성:")
        
        df_temp = df.copy()
        
        # 시간 특성들 추출
        df_temp['year'] = df_temp['date'].dt.year
        df_temp['month'] = df_temp['date'].dt.month
        df_temp['day'] = df_temp['date'].dt.day
        df_temp['dayofweek'] = df_temp['date'].dt.dayofweek
        df_temp['quarter'] = df_temp['date'].dt.quarter
        df_temp['dayofyear'] = df_temp['date'].dt.dayofyear
        
        # 순환 특성 (원형 인코딩)
        df_temp['month_sin'] = np.sin(2 * np.pi * df_temp['month'] / 12)
        df_temp['month_cos'] = np.cos(2 * np.pi * df_temp['month'] / 12)
        df_temp['dayofweek_sin'] = np.sin(2 * np.pi * df_temp['dayofweek'] / 7)
        df_temp['dayofweek_cos'] = np.cos(2 * np.pi * df_temp['dayofweek'] / 7)
        
        # 시간 특성 효과 비교
        temporal_features = ['year', 'month', 'day', 'dayofweek', 'quarter', 'dayofyear',
                           'month_sin', 'month_cos', 'dayofweek_sin', 'dayofweek_cos']
        
        # 성능 비교
        X_base = df_temp[['temperature', 'humidity', 'price']].values
        X_with_temporal = df_temp[['temperature', 'humidity', 'price'] + temporal_features].values
        y = df_temp['sales'].values
        
        models = {
            '기본 특성': X_base,
            '시간 특성 추가': X_with_temporal
        }
        
        results = []
        for name, X in models.items():
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
            
            rf = RandomForestRegressor(n_estimators=100, random_state=42)
            rf.fit(X_train, y_train)
            r2 = rf.score(X_test, y_test)
            
            results.append({
                '모델': name,
                '특성 수': X.shape[1],
                'R²': f"{r2:.4f}"
            })
        
        results_df = pd.DataFrame(results)
        print(results_df.to_string(index=False))
        
        # 시간 특성의 중요도
        rf_temporal = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_temporal.fit(X_with_temporal, y)
        
        feature_names = ['temperature', 'humidity', 'price'] + temporal_features
        importances = rf_temporal.feature_importances_
        
        plt.figure(figsize=(12, 6))
        sorted_idx = importances.argsort()
        plt.barh(range(len(importances)), importances[sorted_idx])
        plt.yticks(range(len(importances)), [feature_names[i] for i in sorted_idx])
        plt.xlabel('특성 중요도')
        plt.title('시간 특성 포함 모델의 특성 중요도')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        print(f"\n💡 시간 특성의 효과:")
        print(f"  • 계절성과 주기성 포착")
        print(f"  • 원형 인코딩으로 연속성 보장")
        print(f"  • 도메인 지식 활용한 특성 생성")
        
    def _demonstrate_binning_techniques(self, df):
        """비닝 기법 시연"""
        print(f"\n📊 비닝 (Binning) 기법:")
        
        print(f"  목적: 연속형 변수를 범주형으로 변환")
        print(f"  장점: 이상치 영향 감소, 비선형 관계 포착")
        print(f"  방법: 등간격, 등빈도, k-means 기반")
        
        # 온도 변수로 다양한 비닝 방법 비교
        temperature = df['temperature'].values.reshape(-1, 1)
        
        # 1. 등간격 비닝
        equal_width = KBinsDiscretizer(n_bins=5, encode='ordinal', strategy='uniform')
        temp_equal_width = equal_width.fit_transform(temperature)
        
        # 2. 등빈도 비닝
        equal_freq = KBinsDiscretizer(n_bins=5, encode='ordinal', strategy='quantile')
        temp_equal_freq = equal_freq.fit_transform(temperature)
        
        # 3. k-means 비닝
        kmeans_bins = KBinsDiscretizer(n_bins=5, encode='ordinal', strategy='kmeans')
        temp_kmeans = kmeans_bins.fit_transform(temperature)
        
        # 시각화
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 원본 분포
        axes[0, 0].hist(df['temperature'], bins=30, alpha=0.7, density=True)
        axes[0, 0].set_title('원본 온도 분포')
        axes[0, 0].set_xlabel('온도')
        axes[0, 0].set_ylabel('밀도')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 등간격 비닝
        axes[0, 1].hist(temp_equal_width, bins=5, alpha=0.7)
        axes[0, 1].set_title('등간격 비닝')
        axes[0, 1].set_xlabel('빈 번호')
        axes[0, 1].set_ylabel('빈도')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 등빈도 비닝
        axes[1, 0].hist(temp_equal_freq, bins=5, alpha=0.7)
        axes[1, 0].set_title('등빈도 비닝')
        axes[1, 0].set_xlabel('빈 번호')
        axes[1, 0].set_ylabel('빈도')
        axes[1, 0].grid(True, alpha=0.3)
        
        # k-means 비닝
        axes[1, 1].hist(temp_kmeans, bins=5, alpha=0.7)
        axes[1, 1].set_title('k-means 비닝')
        axes[1, 1].set_xlabel('빈 번호')
        axes[1, 1].set_ylabel('빈도')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle('다양한 비닝 기법 비교', fontsize=16)
        plt.tight_layout()
        plt.show()
        
        # 각 비닝의 경계값 출력
        print(f"\n  📏 비닝 경계값:")
        print(f"    등간격: {equal_width.bin_edges_[0]}")
        print(f"    등빈도: {equal_freq.bin_edges_[0]}")
        print(f"    k-means: {kmeans_bins.bin_edges_[0]}")
        
    def _demonstrate_feature_crossing(self, df):
        """특성 교차 시연"""
        print(f"\n🔗 특성 교차 (Feature Crossing):")
        
        print(f"  목적: 범주형 특성들 간의 조합 생성")
        print(f"  예시: 도시 × 시간대 = 지역별 시간 패턴")
        
        # 범주형 특성들 생성
        df_cross = df.copy()
        df_cross['temp_category'] = pd.cut(df_cross['temperature'], 
                                         bins=3, labels=['저온', '중온', '고온'])
        df_cross['price_category'] = pd.cut(df_cross['price'], 
                                          bins=3, labels=['저가', '중가', '고가'])
        
        # 특성 교차 생성
        df_cross['temp_price_cross'] = (df_cross['temp_category'].astype(str) + 
                                      '_' + df_cross['price_category'].astype(str))
        
        # 교차 특성의 효과 분석
        print(f"\n  🔍 생성된 교차 특성:")
        cross_counts = df_cross['temp_price_cross'].value_counts()
        print(f"    총 조합 수: {len(cross_counts)}")
        print(f"    상위 5개 조합:")
        for combo, count in cross_counts.head().items():
            print(f"      {combo}: {count}개")
        
        # 시각화
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        cross_sales = df_cross.groupby('temp_price_cross')['sales'].mean().sort_values(ascending=False)
        cross_sales.plot(kind='bar')
        plt.title('교차 특성별 평균 판매량')
        plt.xlabel('온도_가격 조합')
        plt.ylabel('평균 판매량')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        
        # 히트맵으로 교차 효과 시각화
        plt.subplot(1, 2, 2)
        cross_table = df_cross.pivot_table(values='sales', 
                                         index='temp_category', 
                                         columns='price_category', 
                                         aggfunc='mean')
        sns.heatmap(cross_table, annot=True, fmt='.1f', cmap='YlOrRd')
        plt.title('온도 × 가격 교차 효과')
        
        plt.tight_layout()
        plt.show()
        
    def _create_custom_transformers(self, df):
        """커스텀 변환기 생성"""
        print(f"\n🛠️ 커스텀 변환기 생성:")
        
        print(f"  목적: 도메인 특화 특성 변환")
        print(f"  장점: 재사용 가능, 파이프라인 통합")
        
        # 커스텀 변환기 클래스 정의
        class WeatherIndexTransformer(BaseEstimator, TransformerMixin):
            """날씨 지수 변환기"""
            
            def fit(self, X, y=None):
                return self
            
            def transform(self, X):
                X_df = pd.DataFrame(X, columns=['temperature', 'humidity'])
                
                # 체감온도 계산 (간단한 공식)
                apparent_temp = X_df['temperature'] - 0.4 * (X_df['temperature'] - 10) * (1 - X_df['humidity']/100)
                
                # 불쾌지수 계산
                discomfort_index = 0.81 * X_df['temperature'] + 0.01 * X_df['humidity'] * (0.99 * X_df['temperature'] - 14.3) + 46.3
                
                # 새로운 특성들 추가
                X_new = np.column_stack([
                    X,  # 원본 특성
                    apparent_temp.values,  # 체감온도
                    discomfort_index.values  # 불쾌지수
                ])
                
                return X_new
            
            def get_feature_names_out(self, input_features=None):
                if input_features is None:
                    input_features = ['temperature', 'humidity']
                return list(input_features) + ['apparent_temp', 'discomfort_index']
        
        # 커스텀 변환기 테스트
        X_weather = df[['temperature', 'humidity']].values
        weather_transformer = WeatherIndexTransformer()
        X_transformed = weather_transformer.fit_transform(X_weather)
        
        print(f"\n  📊 변환 결과:")
        print(f"    원본 특성 수: {X_weather.shape[1]}")
        print(f"    변환 후 특성 수: {X_transformed.shape[1]}")
        print(f"    특성 이름: {weather_transformer.get_feature_names_out()}")
        
        # 성능 비교
        y = df['sales'].values
        
        models = {
            '원본 특성': X_weather,
            '커스텀 변환 후': X_transformed
        }
        
        results = []
        for name, X in models.items():
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
            
            rf = RandomForestRegressor(n_estimators=100, random_state=42)
            rf.fit(X_train, y_train)
            r2 = rf.score(X_test, y_test)
            
            results.append({
                '모델': name,
                'R²': f"{r2:.4f}"
            })
        
        results_df = pd.DataFrame(results)
        print(results_df.to_string(index=False))
        
    def feature_selection_comprehensive(self):
        """종합적인 특성 선택"""
        print("\n" + "=" * 60)
        print("🎯 종합적인 특성 선택 전략")
        print("=" * 60)
        
        print("📚 특성 선택의 중요성:")
        print("  • 차원의 저주 방지")
        print("  • 과적합 감소")
        print("  • 계산 효율성 향상")
        print("  • 모델 해석성 개선")
        
        # 고차원 데이터 생성
        X, y = make_classification(n_samples=1000, n_features=50, n_informative=10,
                                 n_redundant=10, n_clusters_per_class=1, 
                                 random_state=42)
        
        feature_names = [f'feature_{i+1}' for i in range(X.shape[1])]
        
        print(f"\n📊 데이터 정보:")
        print(f"  샘플 수: {X.shape[0]}")
        print(f"  전체 특성 수: {X.shape[1]}")
        print(f"  유용한 특성 수: 10개 (시뮬레이션)")
        
        # 다양한 특성 선택 방법 비교
        self._compare_feature_selection_methods(X, y, feature_names)
        
        # 특성 선택 파이프라인
        self._create_feature_selection_pipeline(X, y, feature_names)
        
    def _compare_feature_selection_methods(self, X, y, feature_names):
        """특성 선택 방법들 비교"""
        print(f"\n🔍 특성 선택 방법 비교:")
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        
        # 다양한 특성 선택 방법들
        selectors = {
            '전체 특성': None,
            'SelectKBest (f_classif)': SelectKBest(f_classif, k=15),
            'SelectKBest (mutual_info)': SelectKBest(mutual_info_classif, k=15),
            'RFE (RandomForest)': RFE(RandomForestClassifier(n_estimators=100, random_state=42), 
                                    n_features_to_select=15),
            'SelectFromModel (Lasso)': SelectFromModel(LogisticRegression(penalty='l1', 
                                                                        solver='liblinear', 
                                                                        C=0.1, random_state=42)),
            'Sequential Forward': SequentialFeatureSelector(RandomForestClassifier(n_estimators=50, random_state=42),
                                                          n_features_to_select=15,
                                                          direction='forward',
                                                          cv=3)
        }
        
        results = []
        selected_features = {}
        
        for name, selector in selectors.items():
            print(f"    {name} 처리 중...")
            
            if selector is None:
                X_train_sel = X_train
                X_test_sel = X_test
                n_features = X_train.shape[1]
                selected_idx = list(range(X_train.shape[1]))
            else:
                X_train_sel = selector.fit_transform(X_train, y_train)
                X_test_sel = selector.transform(X_test)
                n_features = X_train_sel.shape[1]
                selected_idx = selector.get_support(indices=True)
            
            # 모델 훈련 및 평가
            rf = RandomForestClassifier(n_estimators=100, random_state=42)
            rf.fit(X_train_sel, y_train)
            accuracy = rf.score(X_test_sel, y_test)
            
            results.append({
                '방법': name,
                '선택된 특성 수': n_features,
                '정확도': f"{accuracy:.4f}"
            })
            
            selected_features[name] = [feature_names[i] for i in selected_idx]
        
        # 결과 출력
        results_df = pd.DataFrame(results)
        print(f"\n📊 성능 비교:")
        print(results_df.to_string(index=False))
        
        # 선택된 특성들의 겹침 분석
        self._analyze_feature_overlap(selected_features)
        
    def _analyze_feature_overlap(self, selected_features):
        """선택된 특성들의 겹침 분석"""
        print(f"\n🔗 선택된 특성들의 겹침 분석:")
        
        # 전체 특성은 제외하고 분석
        methods_to_analyze = {k: v for k, v in selected_features.items() if k != '전체 특성'}
        
        # 각 방법별 선택된 특성 수 제한 (15개)
        for method_name, features in methods_to_analyze.items():
            if len(features) > 15:
                methods_to_analyze[method_name] = features[:15]
        
        # 공통으로 선택된 특성들
        if len(methods_to_analyze) > 1:
            all_features = [set(features) for features in methods_to_analyze.values()]
            common_features = set.intersection(*all_features)
            
            print(f"  모든 방법이 공통으로 선택한 특성: {len(common_features)}개")
            if common_features:
                print(f"    {sorted(list(common_features))}")
            
            # 방법별 고유 특성
            for method_name, features in methods_to_analyze.items():
                unique_features = set(features) - set.union(*[set(f) for n, f in methods_to_analyze.items() if n != method_name])
                print(f"  {method_name} 고유 특성: {len(unique_features)}개")
        
        # 특성 선택 빈도 히트맵
        self._visualize_feature_selection_frequency(methods_to_analyze)
        
    def _visualize_feature_selection_frequency(self, selected_features):
        """특성 선택 빈도 시각화"""
        # 모든 특성에 대해 각 방법에서 선택되었는지 표시
        all_feature_names = set()
        for features in selected_features.values():
            all_feature_names.update(features)
        
        all_feature_names = sorted(list(all_feature_names))
        
        # 선택 행렬 생성
        selection_matrix = []
        for method_name, features in selected_features.items():
            row = [1 if feature in features else 0 for feature in all_feature_names]
            selection_matrix.append(row)
        
        # 히트맵
        plt.figure(figsize=(15, 8))
        
        selection_df = pd.DataFrame(selection_matrix, 
                                  index=list(selected_features.keys()),
                                  columns=all_feature_names)
        
        # 선택 빈도 순으로 정렬
        feature_frequency = selection_df.sum(axis=0).sort_values(ascending=False)
        selection_df = selection_df[feature_frequency.index]
        
        sns.heatmap(selection_df, annot=False, cmap='RdBu_r', 
                   cbar_kws={'label': '선택됨 (1) / 미선택 (0)'})
        plt.title('특성 선택 방법별 선택된 특성들')
        plt.xlabel('특성')
        plt.ylabel('특성 선택 방법')
        plt.xticks(rotation=90)
        plt.tight_layout()
        plt.show()
        
        # 가장 많이 선택된 특성들
        print(f"\n🏆 가장 많이 선택된 특성들 (상위 10개):")
        for feature, count in feature_frequency.head(10).items():
            print(f"    {feature}: {count}개 방법에서 선택")
            
    def _create_feature_selection_pipeline(self, X, y, feature_names):
        """특성 선택 파이프라인 생성"""
        print(f"\n🔧 특성 선택 파이프라인:")
        
        # 단계별 파이프라인 구성
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('feature_selection', SelectKBest(f_classif, k=15)),
            ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
        ])
        
        # 교차검증으로 성능 평가
        cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring='accuracy')
        
        print(f"  파이프라인 구성:")
        print(f"    1. StandardScaler: 특성 표준화")
        print(f"    2. SelectKBest: 상위 15개 특성 선택")
        print(f"    3. RandomForestClassifier: 분류 모델")
        
        print(f"\n  📊 교차검증 결과:")
        print(f"    평균 정확도: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        
        # 파이프라인 훈련 후 선택된 특성 확인
        pipeline.fit(X, y)
        selected_idx = pipeline.named_steps['feature_selection'].get_support(indices=True)
        selected_features = [feature_names[i] for i in selected_idx]
        
        print(f"  🎯 최종 선택된 특성들:")
        for i, feature in enumerate(selected_features, 1):
            print(f"    {i:2d}. {feature}")
            
    def practical_tips_and_best_practices(self):
        """실전 팁과 모범 사례"""
        print("\n" + "=" * 60)
        print("💡 특성 공학 실전 팁과 모범 사례")
        print("=" * 60)
        
        print("🎯 특성 공학 체계적 접근법:")
        
        print("\n  1️⃣ 데이터 이해 단계")
        print("    • EDA를 통한 데이터 분포 파악")
        print("    • 결측값과 이상치 패턴 분석")
        print("    • 타겟 변수와 특성들의 관계 탐색")
        print("    • 도메인 전문가와 협업")
        
        print("\n  2️⃣ 기본 전처리")
        print("    • 결측값 처리 (평균, 중앙값, 최빈값, 예측 모델)")
        print("    • 이상치 처리 (제거, 캡핑, 변환)")
        print("    • 데이터 타입 최적화")
        
        print("\n  3️⃣ 특성 변환")
        print("    • 수치형: 스케일링, 정규화, 로그 변환")
        print("    • 범주형: 적절한 인코딩 방법 선택")
        print("    • 분포 변환: Box-Cox, Yeo-Johnson")
        
        print("\n  4️⃣ 특성 생성")
        print("    • 도메인 지식 활용")
        print("    • 수학적 변환 (제곱, 로그, 삼각함수)")
        print("    • 집계 특성 (평균, 합계, 비율)")
        print("    • 시간 기반 특성")
        
        print("\n  5️⃣ 특성 선택")
        print("    • 다중 방법 조합 사용")
        print("    • 교차검증으로 안정성 확인")
        print("    • 비즈니스 관점 고려")
        
        print("\n⚠️ 주의사항:")
        print("  • 데이터 누수 방지")
        print("    - 타겟 정보 사용한 특성 생성 금지")
        print("    - 미래 정보 사용 금지")
        print("    - 교차검증 내부에서 전처리")
        
        print("\n  • 과적합 방지")
        print("    - 너무 많은 특성 생성 자제")
        print("    - 정규화 기법 활용")
        print("    - 검증 데이터로 성능 확인")
        
        print("\n  • 실무적 고려사항")
        print("    - 모델 해석가능성")
        print("    - 계산 복잡도")
        print("    - 운영 환경에서의 특성 수집 가능성")
        
        print("\n🛠️ 도구와 라이브러리:")
        print("  • pandas: 데이터 조작과 변환")
        print("  • scikit-learn: 전처리와 특성 선택")
        print("  • feature-engine: 전문 특성 공학")
        print("  • category_encoders: 고급 범주형 인코딩")
        print("  • featuretools: 자동 특성 생성")
        
        print("\n📈 성능 개선 전략:")
        print("  1. 베이스라인 모델 구축")
        print("  2. 단계별 특성 추가와 성능 확인")
        print("  3. 특성 중요도 분석")
        print("  4. 불필요한 특성 제거")
        print("  5. 앙상블과 특성 선택 조합")
        print("  6. 하이퍼파라미터 튜닝")
        
        print("\n🔄 반복적 개선:")
        print("  • 모델 성능 → 특성 분석 → 새로운 특성 → 다시 평가")
        print("  • A/B 테스트로 실제 효과 검증")
        print("  • 지속적인 모니터링과 업데이트")

def main():
    """메인 실행 함수"""
    print("🎯 머신러닝 중급 과정 - Week 7: 특성 공학")
    print("=" * 80)
    
    fe_tutorial = FeatureEngineeringTutorial()
    
    try:
        # 1. 특성 공학의 중요성
        fe_tutorial.demonstrate_feature_engineering_importance()
        
        # 2. 특성 스케일링 종합
        fe_tutorial.feature_scaling_comprehensive()
        
        # 3. 범주형 변수 인코딩
        fe_tutorial.categorical_encoding_techniques()
        
        # 4. 다항식 특성과 상호작용
        fe_tutorial.polynomial_features_and_interactions()
        
        # 5. 고급 특성 공학 기법
        fe_tutorial.advanced_feature_engineering_techniques()
        
        # 6. 종합적인 특성 선택
        fe_tutorial.feature_selection_comprehensive()
        
        # 7. 실전 팁과 모범 사례
        fe_tutorial.practical_tips_and_best_practices()
        
    except Exception as e:
        print(f"❌ 오류가 발생했습니다: {str(e)}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("🎉 특성 공학 학습이 완료되었습니다!")
    print("다음 주제: Week 8 - 고급 주제")
    print("=" * 80)

if __name__ == "__main__":
    main()