"""
머신러닝 응용 과정 - Week 5: 시계열 분석과 예측
============================================

학습 내용:
- ARIMA와 계절성 분해
- 상태공간 모델
- Prophet과 시계열 특성 공학
- 다변량 시계열 예측

실습 과제:
- 주식 가격 예측
- 에너지 수요 예측
- 시계열 교차검증
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# 시계열 분석 라이브러리
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit

# Prophet (설치 필요시: pip install prophet)
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    print("Prophet이 설치되지 않았습니다. 일부 기능이 제한됩니다.")

# 한글 폰트 설정
plt.rcParams['font.family'] = ['DejaVu Sans', 'Malgun Gothic', 'AppleGothic']
plt.rcParams['axes.unicode_minus'] = False

print("="*60)
print("Week 5: 시계열 분석과 예측")
print("="*60)

# 1. 시계열 데이터 생성 및 분석
print("\n1. 시계열 데이터 생성 및 기초 분석")
print("-" * 50)

def generate_time_series_data(n_points=1000, freq='D', start_date='2020-01-01'):
    """복잡한 시계열 데이터 생성"""
    np.random.seed(42)
    
    # 날짜 인덱스 생성
    dates = pd.date_range(start=start_date, periods=n_points, freq=freq)
    
    # 시계열 구성 요소
    t = np.arange(n_points)
    
    # 1. 트렌드 (이차 함수)
    trend = 100 + 0.5 * t + 0.001 * t**2
    
    # 2. 계절성 (연간 + 월간)
    yearly_seasonality = 10 * np.sin(2 * np.pi * t / 365.25)
    monthly_seasonality = 5 * np.sin(2 * np.pi * t / 30.44)
    weekly_seasonality = 3 * np.sin(2 * np.pi * t / 7)
    
    # 3. 노이즈
    noise = np.random.normal(0, 5, n_points)
    
    # 4. 특별 이벤트 (휴일 효과 등)
    events = np.zeros(n_points)
    event_dates = np.random.choice(n_points, size=20, replace=False)
    events[event_dates] = np.random.normal(20, 5, 20)
    
    # 시계열 합성
    y = trend + yearly_seasonality + monthly_seasonality + weekly_seasonality + noise + events
    
    # DataFrame 생성
    df = pd.DataFrame({
        'date': dates,
        'value': y,
        'trend': trend,
        'yearly_season': yearly_seasonality,
        'monthly_season': monthly_seasonality,
        'weekly_season': weekly_seasonality,
        'noise': noise,
        'events': events
    })
    
    df.set_index('date', inplace=True)
    
    return df

class TimeSeriesAnalyzer:
    """시계열 분석 클래스"""
    
    def __init__(self):
        self.data = None
        self.decomposition = None
        self.models = {}
    
    def basic_analysis(self, data, target_col='value'):
        """기본 시계열 분석"""
        self.data = data
        
        # 기본 통계
        stats = {
            'mean': data[target_col].mean(),
            'std': data[target_col].std(),
            'min': data[target_col].min(),
            'max': data[target_col].max(),
            'skewness': data[target_col].skew(),
            'kurtosis': data[target_col].kurtosis()
        }
        
        # 정상성 검정 (ADF Test)
        adf_result = adfuller(data[target_col].dropna())
        stats['adf_statistic'] = adf_result[0]
        stats['adf_pvalue'] = adf_result[1]
        stats['is_stationary'] = adf_result[1] < 0.05
        
        return stats
    
    def decompose_time_series(self, data, target_col='value', model='additive', period=None):
        """시계열 분해"""
        if period is None:
            # 자동으로 주기 추정 (간단한 방법)
            if len(data) >= 365:
                period = 365  # 연간 주기
            elif len(data) >= 30:
                period = 30   # 월간 주기
            else:
                period = 7    # 주간 주기
        
        self.decomposition = seasonal_decompose(
            data[target_col], 
            model=model, 
            period=period,
            extrapolate_trend='freq'
        )
        
        return self.decomposition
    
    def plot_analysis(self, data, target_col='value'):
        """시계열 분석 시각화"""
        fig, axes = plt.subplots(3, 3, figsize=(18, 12))
        
        # 1. 원본 시계열
        axes[0, 0].plot(data.index, data[target_col])
        axes[0, 0].set_title('원본 시계열')
        axes[0, 0].set_xlabel('날짜')
        axes[0, 0].set_ylabel('값')
        
        # 2. 히스토그램
        axes[0, 1].hist(data[target_col], bins=50, edgecolor='black')
        axes[0, 1].set_title('값 분포')
        axes[0, 1].set_xlabel('값')
        axes[0, 1].set_ylabel('빈도')
        
        # 3. Box plot (월별)
        if hasattr(data.index, 'month'):
            monthly_data = data.copy()
            monthly_data['month'] = monthly_data.index.month
            monthly_data.boxplot(column=target_col, by='month', ax=axes[0, 2])
            axes[0, 2].set_title('월별 분포')
            axes[0, 2].set_xlabel('월')
        
        # 4. 이동 평균
        ma_7 = data[target_col].rolling(window=7).mean()
        ma_30 = data[target_col].rolling(window=30).mean()
        ma_90 = data[target_col].rolling(window=90).mean()
        
        axes[1, 0].plot(data.index, data[target_col], alpha=0.5, label='원본')
        axes[1, 0].plot(data.index, ma_7, label='7일 이동평균')
        axes[1, 0].plot(data.index, ma_30, label='30일 이동평균')
        axes[1, 0].plot(data.index, ma_90, label='90일 이동평균')
        axes[1, 0].set_title('이동 평균')
        axes[1, 0].legend()
        
        # 5. 차분 (1차)
        diff_1 = data[target_col].diff()
        axes[1, 1].plot(data.index, diff_1)
        axes[1, 1].set_title('1차 차분')
        axes[1, 1].axhline(y=0, color='r', linestyle='--', alpha=0.5)
        
        # 6. 차분 (계절)
        if len(data) > 7:
            diff_seasonal = data[target_col].diff(7)
            axes[1, 2].plot(data.index, diff_seasonal)
            axes[1, 2].set_title('계절 차분 (7일)')
            axes[1, 2].axhline(y=0, color='r', linestyle='--', alpha=0.5)
        
        # 7. ACF
        plot_acf(data[target_col].dropna(), lags=40, ax=axes[2, 0])
        axes[2, 0].set_title('자기상관함수 (ACF)')
        
        # 8. PACF
        plot_pacf(data[target_col].dropna(), lags=40, ax=axes[2, 1])
        axes[2, 1].set_title('편자기상관함수 (PACF)')
        
        # 9. 주기도표 (Periodogram)
        from scipy import signal
        f, Pxx = signal.periodogram(data[target_col].dropna())
        axes[2, 2].semilogy(f[1:100], Pxx[1:100])  # 처음 100개만 표시
        axes[2, 2].set_title('주기도표')
        axes[2, 2].set_xlabel('주파수')
        axes[2, 2].set_ylabel('파워')
        
        plt.tight_layout()
        plt.show()
    
    def plot_decomposition(self):
        """시계열 분해 결과 시각화"""
        if self.decomposition is None:
            print("먼저 decompose_time_series를 실행해주세요.")
            return
        
        fig, axes = plt.subplots(4, 1, figsize=(15, 12))
        
        self.decomposition.observed.plot(ax=axes[0])
        axes[0].set_title('원본 시계열')
        
        self.decomposition.trend.plot(ax=axes[1])
        axes[1].set_title('트렌드')
        
        self.decomposition.seasonal.plot(ax=axes[2])
        axes[2].set_title('계절성')
        
        self.decomposition.resid.plot(ax=axes[3])
        axes[3].set_title('잔차')
        
        plt.tight_layout()
        plt.show()

# 시계열 데이터 생성 및 분석
print("1.1 시계열 데이터 생성")
ts_data = generate_time_series_data(n_points=1000)

print("\n데이터 정보:")
print(f"기간: {ts_data.index[0]} ~ {ts_data.index[-1]}")
print(f"데이터 포인트: {len(ts_data)}")
print(f"평균: {ts_data['value'].mean():.2f}")
print(f"표준편차: {ts_data['value'].std():.2f}")

# 시계열 분석
analyzer = TimeSeriesAnalyzer()

print("\n1.2 기본 통계 분석")
stats = analyzer.basic_analysis(ts_data)
print(f"정상성 검정 (ADF): {stats['adf_statistic']:.4f} (p-value: {stats['adf_pvalue']:.4f})")
print(f"정상성 여부: {'정상' if stats['is_stationary'] else '비정상'}")

# 시각화
analyzer.plot_analysis(ts_data)

# 시계열 분해
print("\n1.3 시계열 분해")
decomposition = analyzer.decompose_time_series(ts_data, period=365)
analyzer.plot_decomposition()

# 2. ARIMA 모델링
print("\n\n2. ARIMA 모델링")
print("-" * 50)

class ARIMAModeling:
    """ARIMA 모델링 클래스"""
    
    def __init__(self):
        self.models = {}
        self.predictions = {}
    
    def auto_arima_manual(self, data, max_p=5, max_d=2, max_q=5):
        """수동 ARIMA 파라미터 탐색"""
        best_aic = np.inf
        best_params = None
        best_model = None
        
        results = []
        
        for p in range(max_p + 1):
            for d in range(max_d + 1):
                for q in range(max_q + 1):
                    try:
                        # ARIMA 모델 학습
                        model = ARIMA(data, order=(p, d, q))
                        fitted_model = model.fit()
                        
                        # AIC, BIC 저장
                        results.append({
                            'p': p, 'd': d, 'q': q,
                            'aic': fitted_model.aic,
                            'bic': fitted_model.bic,
                            'log_likelihood': fitted_model.llf
                        })
                        
                        # 최적 모델 업데이트
                        if fitted_model.aic < best_aic:
                            best_aic = fitted_model.aic
                            best_params = (p, d, q)
                            best_model = fitted_model
                    
                    except Exception as e:
                        continue
        
        results_df = pd.DataFrame(results)
        
        return best_model, best_params, results_df
    
    def fit_sarimax(self, data, order=(1,1,1), seasonal_order=(1,1,1,12)):
        """SARIMAX 모델 학습"""
        model = SARIMAX(data, order=order, seasonal_order=seasonal_order)
        fitted_model = model.fit(disp=False)
        return fitted_model
    
    def forecast_analysis(self, model, train_data, test_data, n_periods):
        """예측 및 평가"""
        # 예측
        forecast = model.forecast(steps=n_periods)
        
        # 신뢰구간
        forecast_result = model.get_forecast(steps=n_periods)
        confidence_int = forecast_result.conf_int()
        
        # 평가 지표
        mae = mean_absolute_error(test_data, forecast)
        mse = mean_squared_error(test_data, forecast)
        rmse = np.sqrt(mse)
        mape = np.mean(np.abs((test_data - forecast) / test_data)) * 100
        
        metrics = {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'mape': mape
        }
        
        return forecast, confidence_int, metrics
    
    def plot_forecast(self, train_data, test_data, forecast, confidence_int=None):
        """예측 결과 시각화"""
        fig, axes = plt.subplots(2, 1, figsize=(15, 10))
        
        # 전체 시계열과 예측
        axes[0].plot(train_data.index, train_data.values, label='학습 데이터', color='blue')
        axes[0].plot(test_data.index, test_data.values, label='실제 값', color='green')
        axes[0].plot(test_data.index, forecast, label='예측 값', color='red', linestyle='--')
        
        if confidence_int is not None:
            axes[0].fill_between(test_data.index, 
                                confidence_int.iloc[:, 0], 
                                confidence_int.iloc[:, 1],
                                color='red', alpha=0.2)
        
        axes[0].set_title('시계열 예측')
        axes[0].legend()
        axes[0].set_xlabel('날짜')
        axes[0].set_ylabel('값')
        
        # 잔차 분석
        residuals = test_data.values - forecast
        axes[1].plot(test_data.index, residuals, 'o-', alpha=0.7)
        axes[1].axhline(y=0, color='red', linestyle='--')
        axes[1].set_title('예측 잔차')
        axes[1].set_xlabel('날짜')
        axes[1].set_ylabel('잔차')
        
        plt.tight_layout()
        plt.show()
    
    def model_diagnostics(self, model):
        """모델 진단"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 잔차 플롯
        residuals = model.resid
        axes[0, 0].plot(residuals)
        axes[0, 0].set_title('잔차')
        axes[0, 0].axhline(y=0, color='red', linestyle='--')
        
        # 잔차 히스토그램
        axes[0, 1].hist(residuals, bins=30, edgecolor='black')
        axes[0, 1].set_title('잔차 분포')
        
        # Q-Q 플롯
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title('Q-Q 플롯')
        
        # 잔차 ACF
        plot_acf(residuals, lags=40, ax=axes[1, 1])
        axes[1, 1].set_title('잔차 ACF')
        
        plt.tight_layout()
        plt.show()

# ARIMA 모델링 실습
print("2.1 데이터 분할")
train_size = int(len(ts_data) * 0.8)
train_data = ts_data['value'][:train_size]
test_data = ts_data['value'][train_size:]

print(f"학습 데이터: {len(train_data)} 포인트")
print(f"테스트 데이터: {len(test_data)} 포인트")

# ARIMA 모델링
arima_modeler = ARIMAModeling()

print("\n2.2 최적 ARIMA 파라미터 탐색")
print("(시간이 걸릴 수 있습니다...)")

# 간단한 탐색 (시간 절약을 위해 범위 축소)
best_model, best_params, param_results = arima_modeler.auto_arima_manual(
    train_data, max_p=3, max_d=2, max_q=3
)

print(f"\n최적 ARIMA 파라미터: {best_params}")
print(f"AIC: {best_model.aic:.2f}")
print(f"BIC: {best_model.bic:.2f}")

# 예측
print("\n2.3 예측 수행")
forecast, conf_int, metrics = arima_modeler.forecast_analysis(
    best_model, train_data, test_data, len(test_data)
)

print("예측 성능:")
print(f"MAE: {metrics['mae']:.2f}")
print(f"RMSE: {metrics['rmse']:.2f}")
print(f"MAPE: {metrics['mape']:.2f}%")

# 시각화
arima_modeler.plot_forecast(train_data, test_data, forecast, conf_int)
arima_modeler.model_diagnostics(best_model)

# 3. Prophet 모델 (설치된 경우)
if PROPHET_AVAILABLE:
    print("\n\n3. Prophet 모델")
    print("-" * 50)
    
    class ProphetModeling:
        """Prophet 모델링 클래스"""
        
        def __init__(self):
            self.model = None
            self.forecast = None
        
        def prepare_data(self, data, target_col='value'):
            """Prophet 형식으로 데이터 준비"""
            df = pd.DataFrame({
                'ds': data.index,
                'y': data[target_col].values
            })
            return df
        
        def fit_prophet(self, train_data, 
                        yearly_seasonality=True,
                        weekly_seasonality=True,
                        daily_seasonality=False,
                        changepoint_prior_scale=0.05):
            """Prophet 모델 학습"""
            self.model = Prophet(
                yearly_seasonality=yearly_seasonality,
                weekly_seasonality=weekly_seasonality,
                daily_seasonality=daily_seasonality,
                changepoint_prior_scale=changepoint_prior_scale
            )
            
            # 추가 계절성 (필요시)
            # self.model.add_seasonality(name='monthly', period=30.5, fourier_order=5)
            
            self.model.fit(train_data)
            return self.model
        
        def make_forecast(self, periods, freq='D'):
            """예측 수행"""
            future = self.model.make_future_dataframe(periods=periods, freq=freq)
            self.forecast = self.model.predict(future)
            return self.forecast
        
        def plot_prophet_results(self, train_df, test_df):
            """Prophet 결과 시각화"""
            fig, axes = plt.subplots(3, 1, figsize=(15, 12))
            
            # 예측 플롯
            forecast_test = self.forecast[len(train_df):]
            
            axes[0].plot(train_df['ds'], train_df['y'], label='학습 데이터', alpha=0.7)
            axes[0].plot(test_df['ds'], test_df['y'], label='실제 값', alpha=0.7)
            axes[0].plot(forecast_test['ds'], forecast_test['yhat'], 
                        label='예측', color='red', linestyle='--')
            axes[0].fill_between(forecast_test['ds'].values,
                                forecast_test['yhat_lower'].values,
                                forecast_test['yhat_upper'].values,
                                alpha=0.2, color='red')
            axes[0].set_title('Prophet 예측')
            axes[0].legend()
            
            # 트렌드
            axes[1].plot(self.forecast['ds'], self.forecast['trend'])
            axes[1].set_title('트렌드')
            
            # 계절성 컴포넌트
            if 'yearly' in self.forecast.columns:
                axes[2].plot(self.forecast['ds'][:365], self.forecast['yearly'][:365])
                axes[2].set_title('연간 계절성')
            elif 'weekly' in self.forecast.columns:
                axes[2].plot(self.forecast['ds'][:7], self.forecast['weekly'][:7])
                axes[2].set_title('주간 계절성')
            
            plt.tight_layout()
            plt.show()
    
    # Prophet 실습
    print("3.1 Prophet 데이터 준비")
    prophet_modeler = ProphetModeling()
    
    train_df = prophet_modeler.prepare_data(ts_data[:train_size])
    test_df = prophet_modeler.prepare_data(ts_data[train_size:])
    
    print("3.2 Prophet 모델 학습")
    prophet_model = prophet_modeler.fit_prophet(train_df)
    
    print("3.3 예측 수행")
    forecast = prophet_modeler.make_forecast(periods=len(test_df))
    
    # 평가
    forecast_test = forecast[len(train_df):]['yhat'].values
    mae = mean_absolute_error(test_df['y'], forecast_test)
    rmse = np.sqrt(mean_squared_error(test_df['y'], forecast_test))
    
    print(f"Prophet MAE: {mae:.2f}")
    print(f"Prophet RMSE: {rmse:.2f}")
    
    # 시각화
    prophet_modeler.plot_prophet_results(train_df, test_df)

# 4. 시계열 특성 공학
print("\n\n4. 시계열 특성 공학")
print("-" * 50)

class TimeSeriesFeatureEngineering:
    """시계열 특성 공학 클래스"""
    
    def create_time_features(self, df):
        """시간 기반 특성 생성"""
        df = df.copy()
        
        # 기본 시간 특성
        df['year'] = df.index.year
        df['month'] = df.index.month
        df['day'] = df.index.day
        df['dayofweek'] = df.index.dayofweek
        df['quarter'] = df.index.quarter
        df['dayofyear'] = df.index.dayofyear
        df['weekofyear'] = df.index.isocalendar().week
        
        # 순환 인코딩 (사인/코사인)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        df['day_sin'] = np.sin(2 * np.pi * df['day'] / 31)
        df['day_cos'] = np.cos(2 * np.pi * df['day'] / 31)
        df['dayofweek_sin'] = np.sin(2 * np.pi * df['dayofweek'] / 7)
        df['dayofweek_cos'] = np.cos(2 * np.pi * df['dayofweek'] / 7)
        
        # 휴일/주말 플래그
        df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
        df['is_month_start'] = (df['day'] == 1).astype(int)
        df['is_month_end'] = (df['day'] == df.index.days_in_month).astype(int)
        
        return df
    
    def create_lag_features(self, df, target_col, lags=[1, 7, 30]):
        """지연 특성 생성"""
        df = df.copy()
        
        for lag in lags:
            df[f'lag_{lag}'] = df[target_col].shift(lag)
        
        return df
    
    def create_rolling_features(self, df, target_col, windows=[7, 30]):
        """이동 통계 특성 생성"""
        df = df.copy()
        
        for window in windows:
            df[f'rolling_mean_{window}'] = df[target_col].rolling(window=window).mean()
            df[f'rolling_std_{window}'] = df[target_col].rolling(window=window).std()
            df[f'rolling_min_{window}'] = df[target_col].rolling(window=window).min()
            df[f'rolling_max_{window}'] = df[target_col].rolling(window=window).max()
        
        return df
    
    def create_expanding_features(self, df, target_col):
        """확장 윈도우 특성 생성"""
        df = df.copy()
        
        df['expanding_mean'] = df[target_col].expanding().mean()
        df['expanding_std'] = df[target_col].expanding().std()
        df['expanding_max'] = df[target_col].expanding().max()
        df['expanding_min'] = df[target_col].expanding().min()
        
        return df
    
    def create_ewm_features(self, df, target_col, spans=[7, 30]):
        """지수가중이동평균 특성 생성"""
        df = df.copy()
        
        for span in spans:
            df[f'ewm_{span}'] = df[target_col].ewm(span=span, adjust=False).mean()
        
        return df

# 특성 공학 실습
print("4.1 시계열 특성 생성")
fe = TimeSeriesFeatureEngineering()

# 시간 특성
ts_features = fe.create_time_features(ts_data)
print(f"시간 특성 추가: {len([c for c in ts_features.columns if c not in ts_data.columns])}개")

# 지연 특성
ts_features = fe.create_lag_features(ts_features, 'value', lags=[1, 2, 3, 7, 14, 30])
print(f"지연 특성 추가: {len([c for c in ts_features.columns if 'lag_' in c])}개")

# 이동 통계
ts_features = fe.create_rolling_features(ts_features, 'value', windows=[7, 14, 30])
print(f"이동 통계 특성 추가: {len([c for c in ts_features.columns if 'rolling_' in c])}개")

# EWM 특성
ts_features = fe.create_ewm_features(ts_features, 'value', spans=[7, 21])
print(f"EWM 특성 추가: {len([c for c in ts_features.columns if 'ewm_' in c])}개")

print(f"\n총 특성 수: {len(ts_features.columns)}개")

# 5. 시계열 교차검증
print("\n\n5. 시계열 교차검증")
print("-" * 50)

class TimeSeriesCrossValidation:
    """시계열 교차검증 클래스"""
    
    def __init__(self, n_splits=5):
        self.n_splits = n_splits
        self.tscv = TimeSeriesSplit(n_splits=n_splits)
    
    def evaluate_model(self, model_class, X, y, params=None):
        """모델 평가 with 시계열 CV"""
        scores = {
            'mae': [],
            'rmse': [],
            'mape': []
        }
        
        for train_idx, test_idx in self.tscv.split(X):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            # 모델 학습
            if params:
                model = model_class(**params)
            else:
                model = model_class()
            
            model.fit(X_train, y_train)
            
            # 예측
            y_pred = model.predict(X_test)
            
            # 평가
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
            
            scores['mae'].append(mae)
            scores['rmse'].append(rmse)
            scores['mape'].append(mape)
        
        # 평균 점수
        avg_scores = {k: np.mean(v) for k, v in scores.items()}
        std_scores = {k: np.std(v) for k, v in scores.items()}
        
        return avg_scores, std_scores, scores
    
    def plot_cv_results(self, scores):
        """교차검증 결과 시각화"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        metrics = ['mae', 'rmse', 'mape']
        titles = ['MAE', 'RMSE', 'MAPE (%)']
        
        for idx, (metric, title) in enumerate(zip(metrics, titles)):
            fold_scores = scores[metric]
            axes[idx].bar(range(1, len(fold_scores) + 1), fold_scores, alpha=0.7)
            axes[idx].axhline(y=np.mean(fold_scores), color='red', 
                            linestyle='--', label=f'평균: {np.mean(fold_scores):.2f}')
            axes[idx].set_xlabel('Fold')
            axes[idx].set_ylabel(title)
            axes[idx].set_title(f'{title} by Fold')
            axes[idx].legend()
        
        plt.tight_layout()
        plt.show()

# 교차검증 실습
print("5.1 시계열 교차검증 수행")

# 데이터 준비 (NaN 제거)
ts_features_clean = ts_features.dropna()

# 특성과 타겟 분리
feature_cols = [c for c in ts_features_clean.columns 
                if c not in ['value', 'trend', 'yearly_season', 'monthly_season', 
                           'weekly_season', 'noise', 'events']]
X = ts_features_clean[feature_cols]
y = ts_features_clean['value']

# 랜덤 포레스트로 교차검증
from sklearn.ensemble import RandomForestRegressor

cv_evaluator = TimeSeriesCrossValidation(n_splits=5)

print("Random Forest 시계열 교차검증...")
avg_scores, std_scores, fold_scores = cv_evaluator.evaluate_model(
    RandomForestRegressor,
    X, y,
    params={'n_estimators': 100, 'random_state': 42}
)

print("\n교차검증 결과:")
print(f"MAE: {avg_scores['mae']:.2f} ± {std_scores['mae']:.2f}")
print(f"RMSE: {avg_scores['rmse']:.2f} ± {std_scores['rmse']:.2f}")
print(f"MAPE: {avg_scores['mape']:.2f}% ± {std_scores['mape']:.2f}%")

# 시각화
cv_evaluator.plot_cv_results(fold_scores)

# 6. 다변량 시계열 예측
print("\n\n6. 다변량 시계열 예측")
print("-" * 50)

def create_multivariate_series(n_points=500):
    """다변량 시계열 데이터 생성"""
    np.random.seed(42)
    
    dates = pd.date_range(start='2022-01-01', periods=n_points, freq='D')
    
    # 상호 연관된 여러 시계열
    t = np.arange(n_points)
    
    # 시계열 1: 기본 신호
    series1 = 50 + 0.1 * t + 10 * np.sin(2 * np.pi * t / 30) + np.random.normal(0, 2, n_points)
    
    # 시계열 2: series1과 양의 상관관계
    series2 = 30 + 0.8 * series1 + 5 * np.sin(2 * np.pi * t / 7) + np.random.normal(0, 3, n_points)
    
    # 시계열 3: series1과 음의 상관관계
    series3 = 100 - 0.5 * series1 + 8 * np.cos(2 * np.pi * t / 14) + np.random.normal(0, 2, n_points)
    
    # 시계열 4: 독립적
    series4 = 25 + 15 * np.sin(2 * np.pi * t / 60) + np.random.normal(0, 4, n_points)
    
    df = pd.DataFrame({
        'date': dates,
        'series1': series1,
        'series2': series2,
        'series3': series3,
        'series4': series4
    })
    
    df.set_index('date', inplace=True)
    
    return df

class MultivariateTimeSeriesAnalysis:
    """다변량 시계열 분석 클래스"""
    
    def correlation_analysis(self, data):
        """상관관계 분석"""
        # 상관 행렬
        corr_matrix = data.corr()
        
        # 교차 상관 (시차 포함)
        cross_corr = {}
        for col1 in data.columns:
            for col2 in data.columns:
                if col1 != col2:
                    # 최대 10일 시차까지 교차상관 계산
                    cc = [data[col1].corr(data[col2].shift(lag)) 
                          for lag in range(-10, 11)]
                    cross_corr[f'{col1}_vs_{col2}'] = cc
        
        return corr_matrix, cross_corr
    
    def plot_multivariate_analysis(self, data):
        """다변량 시계열 시각화"""
        n_series = len(data.columns)
        
        fig, axes = plt.subplots(n_series + 2, 1, figsize=(15, 3 * (n_series + 2)))
        
        # 각 시계열 플롯
        for i, col in enumerate(data.columns):
            axes[i].plot(data.index, data[col], label=col)
            axes[i].set_title(f'{col}')
            axes[i].legend()
        
        # 정규화된 시계열 비교
        normalized = (data - data.mean()) / data.std()
        for col in normalized.columns:
            axes[-2].plot(normalized.index, normalized[col], label=col, alpha=0.7)
        axes[-2].set_title('정규화된 시계열 비교')
        axes[-2].legend()
        
        # 상관 행렬 히트맵
        corr_matrix = data.corr()
        im = axes[-1].imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
        axes[-1].set_xticks(range(len(corr_matrix.columns)))
        axes[-1].set_yticks(range(len(corr_matrix.columns)))
        axes[-1].set_xticklabels(corr_matrix.columns, rotation=45)
        axes[-1].set_yticklabels(corr_matrix.columns)
        axes[-1].set_title('상관 행렬')
        
        # 값 표시
        for i in range(len(corr_matrix.columns)):
            for j in range(len(corr_matrix.columns)):
                text = axes[-1].text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                                    ha="center", va="center", color="black")
        
        plt.colorbar(im, ax=axes[-1])
        plt.tight_layout()
        plt.show()
    
    def multivariate_forecast(self, data, target_col, feature_cols, test_size=0.2):
        """다변량 예측"""
        from sklearn.multioutput import MultiOutputRegressor
        from sklearn.ensemble import GradientBoostingRegressor
        
        # 특성 생성 (각 시계열의 지연값)
        X = pd.DataFrame()
        for col in feature_cols:
            for lag in [1, 2, 3, 7]:
                X[f'{col}_lag_{lag}'] = data[col].shift(lag)
        
        # 타겟
        y = data[target_col]
        
        # NaN 제거
        valid_idx = X.notna().all(axis=1) & y.notna()
        X = X[valid_idx]
        y = y[valid_idx]
        
        # 분할
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # 모델 학습
        model = GradientBoostingRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # 예측
        y_pred = model.predict(X_test)
        
        # 평가
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        # 특성 중요도
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return model, y_test, y_pred, feature_importance, {'mae': mae, 'rmse': rmse}

# 다변량 시계열 실습
print("6.1 다변량 시계열 데이터 생성")
mv_data = create_multivariate_series(n_points=500)

print("데이터 shape:", mv_data.shape)
print("\n상관 행렬:")
print(mv_data.corr())

# 분석
mv_analyzer = MultivariateTimeSeriesAnalysis()

print("\n6.2 다변량 시계열 분석")
mv_analyzer.plot_multivariate_analysis(mv_data)

print("\n6.3 다변량 예측 (series1을 타겟으로)")
model, y_test, y_pred, feature_importance, metrics = mv_analyzer.multivariate_forecast(
    mv_data, 
    target_col='series1',
    feature_cols=['series1', 'series2', 'series3', 'series4']
)

print(f"다변량 예측 성능:")
print(f"MAE: {metrics['mae']:.2f}")
print(f"RMSE: {metrics['rmse']:.2f}")

print("\n상위 5개 중요 특성:")
print(feature_importance.head())

# 예측 결과 시각화
fig, axes = plt.subplots(2, 1, figsize=(15, 10))

axes[0].plot(y_test.index, y_test.values, label='실제', alpha=0.7)
axes[0].plot(y_test.index, y_pred, label='예측', alpha=0.7)
axes[0].set_title('다변량 시계열 예측 결과')
axes[0].legend()

residuals = y_test.values - y_pred
axes[1].plot(y_test.index, residuals, 'o-', alpha=0.7)
axes[1].axhline(y=0, color='red', linestyle='--')
axes[1].set_title('예측 잔차')

plt.tight_layout()
plt.show()

print("\n" + "="*60)
print("Week 5: 시계열 분석과 예측 완료!")
print("="*60)

print("\n주요 학습 내용:")
print("1. 시계열 분해와 정상성 검정")
print("2. ARIMA/SARIMAX 모델링")
print("3. Prophet을 이용한 예측")
print("4. 시계열 특성 공학")
print("5. 시계열 교차검증")
print("6. 다변량 시계열 분석")

print("\n실무 활용 팁:")
print("• 시계열의 정상성 확인 후 적절한 변환 적용")
print("• 다양한 모델 앙상블로 예측 안정성 향상")
print("• 도메인 지식을 활용한 특성 공학")
print("• 시계열 특성에 맞는 교차검증 전략 수립")