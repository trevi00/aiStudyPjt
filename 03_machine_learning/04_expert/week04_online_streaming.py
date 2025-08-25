"""
4주차: 온라인 학습과 스트림 처리 (Online Learning and Stream Processing)

학습 내용:
- 개념 드리프트 탐지 (Concept Drift Detection)  
- 적응적 학습 알고리즘 (Adaptive Learning Algorithms)
- Vowpal Wabbit과 온라인 학습 (Vowpal Wabbit and Online Learning)
- 스트림 데이터 처리 아키텍처 (Stream Data Processing Architecture)

실습 과제:
- 실시간 추천 시스템
- 동적 가격 책정 모델  
- 센서 데이터 실시간 분석
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
from collections import deque, defaultdict
import time
import threading
import queue
import warnings
warnings.filterwarnings('ignore')

# 선택적 의존성 처리
try:
    from river import stream, drift, metrics, linear_model, ensemble, preprocessing
    RIVER_AVAILABLE = True
    print("✅ River 라이브러리 사용 가능")
except ImportError:
    RIVER_AVAILABLE = False
    print("⚠️ River 라이브러리 없음 - 기본 구현으로 대체")

try:
    import vowpalwabbit as vw
    VW_AVAILABLE = True
    print("✅ Vowpal Wabbit 라이브러리 사용 가능")
except ImportError:
    VW_AVAILABLE = False
    print("⚠️ Vowpal Wabbit 라이브러리 없음 - 기본 구현으로 대체")


class ConceptDriftDetector:
    """
    개념 드리프트 탐지를 위한 클래스
    여러 탐지 알고리즘을 구현하고 비교
    """
    
    def __init__(self):
        self.drift_detectors = {}
        self._setup_detectors()
    
    def _setup_detectors(self):
        """다양한 드리프트 탐지기 초기화"""
        # ADWIN (Adaptive Windowing)
        self.drift_detectors['adwin'] = self._create_adwin_detector()
        
        # Page-Hinkley Test
        self.drift_detectors['page_hinkley'] = self._create_page_hinkley_detector()
        
        # DDM (Drift Detection Method)
        self.drift_detectors['ddm'] = self._create_ddm_detector()
        
        print("🔍 드리프트 탐지기 초기화 완료")
    
    def _create_adwin_detector(self, delta=0.002):
        """ADWIN 드리프트 탐지기 생성"""
        if RIVER_AVAILABLE:
            return drift.ADWIN(delta=delta)
        else:
            return CustomADWIN(delta=delta)
    
    def _create_page_hinkley_detector(self, min_instances=30, delta=0.005, threshold=50):
        """Page-Hinkley 드리프트 탐지기 생성"""
        if RIVER_AVAILABLE:
            return drift.PageHinkley(min_instances=min_instances, 
                                   delta=delta, 
                                   threshold=threshold)
        else:
            return CustomPageHinkley(min_instances=min_instances,
                                   delta=delta,
                                   threshold=threshold)
    
    def _create_ddm_detector(self, warning_level=2.0, out_control_level=3.0):
        """DDM 드리프트 탐지기 생성"""
        if RIVER_AVAILABLE:
            return drift.DDM(warning_level=warning_level,
                           out_control_level=out_control_level)
        else:
            return CustomDDM(warning_level=warning_level,
                           out_control_level=out_control_level)
    
    def detect_concept_drift_demonstration(self):
        """개념 드리프트 탐지 시연"""
        print("\n=== 개념 드리프트 탐지 시연 ===")
        
        # 드리프트가 있는 합성 데이터 생성
        np.random.seed(42)
        n_samples = 1000
        
        # 첫 500개: 정상 분포 N(0, 1)
        # 다음 500개: 정상 분포 N(2, 1.5) - 개념 드리프트 발생
        data_stream = []
        true_drift_point = 500
        
        for i in range(n_samples):
            if i < true_drift_point:
                value = np.random.normal(0, 1)
                error = abs(value - 0) > 2  # 임계값 2
            else:
                value = np.random.normal(2, 1.5)
                error = abs(value - 2) > 2  # 임계값 2
            
            data_stream.append((value, error))
        
        # 각 탐지기로 드리프트 탐지
        drift_points = {}
        
        for detector_name, detector in self.drift_detectors.items():
            detected_points = []
            
            for i, (value, error) in enumerate(data_stream):
                if hasattr(detector, 'update'):
                    detector.update(value)
                    if hasattr(detector, 'drift_detected') and detector.drift_detected:
                        detected_points.append(i)
                        print(f"🚨 {detector_name}: 드리프트 탐지 at sample {i}")
                else:
                    # 커스텀 구현의 경우
                    drift_detected = detector.update(error if 'ddm' in detector_name else value)
                    if drift_detected:
                        detected_points.append(i)
                        print(f"🚨 {detector_name}: 드리프트 탐지 at sample {i}")
            
            drift_points[detector_name] = detected_points
        
        # 결과 시각화
        self._visualize_drift_detection(data_stream, drift_points, true_drift_point)
        
        return drift_points
    
    def _visualize_drift_detection(self, data_stream, drift_points, true_drift_point):
        """드리프트 탐지 결과 시각화"""
        plt.figure(figsize=(15, 10))
        
        # 데이터 스트림 플롯
        plt.subplot(2, 2, 1)
        values = [x[0] for x in data_stream]
        plt.plot(values, alpha=0.7, label='Data Stream')
        plt.axvline(x=true_drift_point, color='red', linestyle='--', 
                   label=f'True Drift Point ({true_drift_point})')
        
        # 각 탐지기의 결과 표시
        colors = ['orange', 'green', 'purple']
        for i, (detector_name, points) in enumerate(drift_points.items()):
            for point in points:
                plt.axvline(x=point, color=colors[i % len(colors)], 
                           linestyle=':', alpha=0.7)
        
        plt.title('데이터 스트림과 드리프트 탐지점')
        plt.legend()
        plt.xlabel('Sample Index')
        plt.ylabel('Value')
        
        # 탐지 성능 비교
        plt.subplot(2, 2, 2)
        detector_names = list(drift_points.keys())
        detection_delays = []
        
        for detector_name in detector_names:
            points = drift_points[detector_name]
            if points:
                # 실제 드리프트 포인트 이후 첫 탐지까지의 지연
                delay = min([abs(p - true_drift_point) for p in points 
                           if p >= true_drift_point], default=float('inf'))
                detection_delays.append(delay if delay != float('inf') else 1000)
            else:
                detection_delays.append(1000)  # 탐지 실패
        
        plt.bar(detector_names, detection_delays)
        plt.title('드리프트 탐지 지연 시간')
        plt.ylabel('Detection Delay (samples)')
        plt.xticks(rotation=45)
        
        # 분포 변화 시각화
        plt.subplot(2, 2, 3)
        before_drift = values[:true_drift_point]
        after_drift = values[true_drift_point:]
        
        plt.hist(before_drift, alpha=0.5, label='Before Drift', bins=30, density=True)
        plt.hist(after_drift, alpha=0.5, label='After Drift', bins=30, density=True)
        plt.title('드리프트 전후 분포 변화')
        plt.legend()
        plt.xlabel('Value')
        plt.ylabel('Density')
        
        # 누적 평균 변화
        plt.subplot(2, 2, 4)
        cumulative_mean = np.cumsum(values) / np.arange(1, len(values) + 1)
        plt.plot(cumulative_mean)
        plt.axvline(x=true_drift_point, color='red', linestyle='--', 
                   label=f'True Drift Point')
        plt.title('누적 평균의 변화')
        plt.xlabel('Sample Index')
        plt.ylabel('Cumulative Mean')
        plt.legend()
        
        plt.tight_layout()
        plt.show()


class CustomADWIN:
    """ADWIN 드리프트 탐지기의 간단한 구현"""
    
    def __init__(self, delta=0.002):
        self.delta = delta
        self.window = deque()
        self.drift_detected = False
    
    def update(self, value):
        self.window.append(value)
        self.drift_detected = False
        
        if len(self.window) > 10:  # 최소 윈도우 크기
            # 윈도우를 두 부분으로 나누어 평균 차이 계산
            mid = len(self.window) // 2
            left_mean = np.mean(list(self.window)[:mid])
            right_mean = np.mean(list(self.window)[mid:])
            
            # 간단한 임계값 기반 탐지
            if abs(left_mean - right_mean) > 2.0:
                self.drift_detected = True
                self.window.clear()
        
        return self.drift_detected


class CustomPageHinkley:
    """Page-Hinkley 테스트의 간단한 구현"""
    
    def __init__(self, min_instances=30, delta=0.005, threshold=50):
        self.min_instances = min_instances
        self.delta = delta  
        self.threshold = threshold
        self.sum_x = 0
        self.sum_x_squared = 0
        self.n = 0
        self.x_mean = 0
        self.sum_abs_diff = 0
        
    def update(self, value):
        self.n += 1
        
        if self.n == 1:
            self.x_mean = value
            return False
        
        # 평균 업데이트
        old_mean = self.x_mean
        self.x_mean = old_mean + (value - old_mean) / self.n
        
        # Page-Hinkley 통계량 계산
        self.sum_abs_diff += abs(value - old_mean) - self.delta
        
        if self.n >= self.min_instances and self.sum_abs_diff > self.threshold:
            self.sum_abs_diff = 0
            return True
        
        return False


class CustomDDM:
    """DDM (Drift Detection Method)의 간단한 구현"""
    
    def __init__(self, warning_level=2.0, out_control_level=3.0):
        self.warning_level = warning_level
        self.out_control_level = out_control_level
        self.min_instances = 30
        self.n = 0
        self.error_rate = 0
        self.error_rate_std = 0
        self.min_error_rate = float('inf')
        self.min_error_rate_std = float('inf')
        
    def update(self, error):
        self.n += 1
        
        # 오류율과 표준편차 계산
        self.error_rate = (self.error_rate * (self.n - 1) + error) / self.n
        
        if self.n >= self.min_instances:
            self.error_rate_std = np.sqrt(self.error_rate * (1 - self.error_rate) / self.n)
            
            # 최소 오류율 업데이트
            if self.error_rate + self.error_rate_std < self.min_error_rate + self.min_error_rate_std:
                self.min_error_rate = self.error_rate
                self.min_error_rate_std = self.error_rate_std
            
            # 드리프트 탐지
            if self.error_rate + self.error_rate_std > self.min_error_rate + self.min_error_rate_std * self.out_control_level:
                self.n = 1
                self.error_rate = error
                self.min_error_rate = float('inf')
                return True
        
        return False


class AdaptiveLearning:
    """적응적 학습 알고리즘 구현"""
    
    def __init__(self):
        self.models = {}
        self._setup_adaptive_models()
    
    def _setup_adaptive_models(self):
        """적응적 학습 모델들 초기화"""
        if RIVER_AVAILABLE:
            # River 기반 온라인 학습 모델들
            self.models['sgd'] = linear_model.LogisticRegression()
            self.models['pa'] = linear_model.PAClassifier()
            self.models['adaptive_rf'] = ensemble.AdaptiveRandomForestClassifier(
                n_models=10,
                max_depth=5
            )
        else:
            # 커스텀 구현
            self.models['online_sgd'] = OnlineSGD()
            self.models['perceptron'] = OnlinePerceptron()
        
        print("🤖 적응적 학습 모델 초기화 완료")
    
    def adaptive_learning_demonstration(self):
        """적응적 학습 시연"""
        print("\n=== 적응적 학습 시연 ===")
        
        # 시간에 따라 변하는 데이터 생성
        n_samples = 1000
        X_stream, y_stream = self._generate_evolving_data(n_samples)
        
        # 각 모델의 성능 추적
        model_scores = {name: [] for name in self.models.keys()}
        model_predictions = {name: [] for name in self.models.keys()}
        
        # 온라인 학습 수행
        window_size = 50
        for i in range(n_samples):
            X_i = X_stream[i]
            y_i = y_stream[i]
            
            # 각 모델에 대해 예측 후 학습
            for model_name, model in self.models.items():
                try:
                    if RIVER_AVAILABLE and hasattr(model, 'predict_proba_one'):
                        # River 모델
                        pred_proba = model.predict_proba_one(X_i)
                        pred = max(pred_proba, key=pred_proba.get) if pred_proba else 0
                        model.learn_one(X_i, y_i)
                    else:
                        # 커스텀 모델
                        pred = model.predict(X_i)
                        model.update(X_i, y_i)
                    
                    model_predictions[model_name].append(pred)
                    
                    # 윈도우 기반 정확도 계산
                    if i >= window_size:
                        start_idx = i - window_size + 1
                        window_predictions = model_predictions[model_name][start_idx:i+1]
                        window_true = y_stream[start_idx:i+1]
                        accuracy = np.mean([p == t for p, t in zip(window_predictions, window_true)])
                        model_scores[model_name].append(accuracy)
                    
                except Exception as e:
                    print(f"⚠️ 모델 {model_name} 오류: {e}")
                    model_predictions[model_name].append(0)
                    if i >= window_size:
                        model_scores[model_name].append(0)
        
        # 결과 시각화
        self._visualize_adaptive_learning(model_scores, X_stream, y_stream)
        
        return model_scores
    
    def _generate_evolving_data(self, n_samples):
        """시간에 따라 진화하는 데이터 생성"""
        np.random.seed(42)
        X_stream = []
        y_stream = []
        
        for i in range(n_samples):
            # 시간에 따른 개념 변화
            phase = i / (n_samples / 4)  # 4개 단계로 나눔
            
            if phase < 1:
                # 단계 1: 선형 분리 가능
                x1 = np.random.normal(0, 1)
                x2 = np.random.normal(0, 1)
                y = 1 if x1 + x2 > 0 else 0
            elif phase < 2:
                # 단계 2: 원형 분리
                x1 = np.random.normal(0, 1)
                x2 = np.random.normal(0, 1)
                y = 1 if x1**2 + x2**2 > 1 else 0
            elif phase < 3:
                # 단계 3: XOR 패턴
                x1 = np.random.normal(0, 1)
                x2 = np.random.normal(0, 1)
                y = 1 if (x1 > 0) != (x2 > 0) else 0
            else:
                # 단계 4: 노이즈가 많은 선형
                x1 = np.random.normal(0, 2)
                x2 = np.random.normal(0, 2)
                y = 1 if x1 - x2 + np.random.normal(0, 0.5) > 0 else 0
            
            X_stream.append({'x1': x1, 'x2': x2})
            y_stream.append(y)
        
        return X_stream, y_stream
    
    def _visualize_adaptive_learning(self, model_scores, X_stream, y_stream):
        """적응적 학습 결과 시각화"""
        plt.figure(figsize=(15, 10))
        
        # 모델 성능 비교
        plt.subplot(2, 2, 1)
        for model_name, scores in model_scores.items():
            if scores:  # 빈 리스트가 아닌 경우에만
                plt.plot(scores, label=model_name, alpha=0.8)
        
        plt.title('적응적 학습 모델 성능 비교')
        plt.xlabel('Time Window')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 데이터 분포 변화 시각화
        plt.subplot(2, 2, 2)
        x1_values = [x['x1'] for x in X_stream[::10]]  # 10개마다 샘플링
        x2_values = [x['x2'] for x in X_stream[::10]]
        y_values = y_stream[::10]
        
        colors = ['red' if y == 0 else 'blue' for y in y_values]
        plt.scatter(x1_values, x2_values, c=colors, alpha=0.6)
        plt.title('데이터 분포 (빨강: 클래스 0, 파랑: 클래스 1)')
        plt.xlabel('Feature 1')
        plt.ylabel('Feature 2')
        
        # 시간대별 데이터 분포
        plt.subplot(2, 2, 3)
        n_samples = len(X_stream)
        quarters = n_samples // 4
        
        for i, (start, end, label) in enumerate([
            (0, quarters, '1단계'),
            (quarters, 2*quarters, '2단계'),
            (2*quarters, 3*quarters, '3단계'),
            (3*quarters, n_samples, '4단계')
        ]):
            x1_quarter = [X_stream[j]['x1'] for j in range(start, end, max(1, (end-start)//50))]
            x2_quarter = [X_stream[j]['x2'] for j in range(start, end, max(1, (end-start)//50))]
            plt.scatter(x1_quarter, x2_quarter, label=label, alpha=0.6)
        
        plt.title('시간대별 데이터 분포 변화')
        plt.xlabel('Feature 1')
        plt.ylabel('Feature 2')
        plt.legend()
        
        # 평균 성능 비교
        plt.subplot(2, 2, 4)
        avg_scores = {name: np.mean(scores) if scores else 0 
                     for name, scores in model_scores.items()}
        
        model_names = list(avg_scores.keys())
        scores_values = list(avg_scores.values())
        
        plt.bar(model_names, scores_values)
        plt.title('평균 성능 비교')
        plt.ylabel('Average Accuracy')
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.show()


class OnlineSGD:
    """온라인 확률적 경사하강법 구현"""
    
    def __init__(self, learning_rate=0.01):
        self.learning_rate = learning_rate
        self.weights = None
        self.bias = 0
        
    def predict(self, x):
        if self.weights is None:
            return 0
        
        if isinstance(x, dict):
            features = np.array([x.get('x1', 0), x.get('x2', 0)])
        else:
            features = np.array(x)
        
        logits = np.dot(self.weights, features) + self.bias
        probability = 1 / (1 + np.exp(-logits))
        return 1 if probability > 0.5 else 0
    
    def update(self, x, y):
        if isinstance(x, dict):
            features = np.array([x.get('x1', 0), x.get('x2', 0)])
        else:
            features = np.array(x)
        
        if self.weights is None:
            self.weights = np.random.normal(0, 0.1, len(features))
        
        # 예측
        logits = np.dot(self.weights, features) + self.bias
        prediction = 1 / (1 + np.exp(-logits))
        
        # 그래디언트 계산 및 업데이트
        error = prediction - y
        self.weights -= self.learning_rate * error * features
        self.bias -= self.learning_rate * error


class OnlinePerceptron:
    """온라인 퍼셉트론 구현"""
    
    def __init__(self, learning_rate=0.01):
        self.learning_rate = learning_rate
        self.weights = None
        self.bias = 0
        
    def predict(self, x):
        if self.weights is None:
            return 0
        
        if isinstance(x, dict):
            features = np.array([x.get('x1', 0), x.get('x2', 0)])
        else:
            features = np.array(x)
        
        activation = np.dot(self.weights, features) + self.bias
        return 1 if activation > 0 else 0
    
    def update(self, x, y):
        if isinstance(x, dict):
            features = np.array([x.get('x1', 0), x.get('x2', 0)])
        else:
            features = np.array(x)
        
        if self.weights is None:
            self.weights = np.random.normal(0, 0.1, len(features))
        
        prediction = self.predict(x)
        if prediction != y:
            error = y - prediction
            self.weights += self.learning_rate * error * features
            self.bias += self.learning_rate * error


class VowpalWabbitIntegration:
    """Vowpal Wabbit 통합 및 온라인 학습"""
    
    def __init__(self):
        self.vw_available = VW_AVAILABLE
        self.model = None
        
    def vowpal_wabbit_demonstration(self):
        """Vowpal Wabbit 온라인 학습 시연"""
        print("\n=== Vowpal Wabbit 온라인 학습 시연 ===")
        
        if not self.vw_available:
            print("⚠️ Vowpal Wabbit 라이브러리가 없어 기본 구현으로 대체합니다.")
            return self._basic_online_learning_demo()
        
        try:
            # VW 모델 초기화
            self.model = vw.Workspace(
                "--oaa 3 --learning_rate 0.1 --quadratic :: --quiet"
            )
            
            # 온라인 학습 데이터 생성
            n_samples = 1000
            training_data = []
            
            for i in range(n_samples):
                # 3-class 분류 문제
                features = {
                    'x1': np.random.normal(0, 1),
                    'x2': np.random.normal(0, 1),
                    'x3': np.random.normal(0, 1)
                }
                
                # 복잡한 결정 경계
                if features['x1'] + features['x2'] > 1:
                    label = 1
                elif features['x1'] * features['x2'] < -0.5:
                    label = 2  
                else:
                    label = 3
                
                training_data.append((features, label))
            
            # 온라인 학습 수행
            predictions = []
            accuracies = []
            
            for i, (features, true_label) in enumerate(training_data):
                # VW 형식으로 변환
                vw_format = self._convert_to_vw_format(features, true_label)
                
                # 예측
                if i > 0:  # 첫 번째 샘플은 학습만
                    pred_vw_format = self._convert_to_vw_format(features)
                    prediction = self.model.predict(pred_vw_format)
                    predictions.append(prediction)
                    
                    # 정확도 계산
                    if i >= 10:  # 충분한 예측 후
                        recent_preds = predictions[-10:]
                        recent_true = [training_data[j][1] for j in range(i-9, i+1)]
                        accuracy = np.mean([p == t for p, t in zip(recent_preds, recent_true)])
                        accuracies.append(accuracy)
                
                # 학습
                self.model.learn(vw_format)
            
            print(f"✅ VW 온라인 학습 완료 - 최종 정확도: {accuracies[-1]:.3f}")
            
            # 성능 시각화
            self._visualize_vw_performance(accuracies)
            
            return accuracies
            
        except Exception as e:
            print(f"❌ VW 오류: {e}")
            return self._basic_online_learning_demo()
    
    def _convert_to_vw_format(self, features, label=None):
        """딕셔너리를 VW 형식으로 변환"""
        feature_str = " ".join([f"{k}:{v}" for k, v in features.items()])
        
        if label is not None:
            return f"{label} | {feature_str}"
        else:
            return f"| {feature_str}"
    
    def _basic_online_learning_demo(self):
        """기본 온라인 학습 데모 (VW 없이)"""
        print("기본 온라인 학습 알고리즘으로 시연합니다.")
        
        # 간단한 온라인 나이브 베이즈 구현
        online_nb = OnlineNaiveBayes()
        
        # 데이터 생성 및 온라인 학습
        n_samples = 1000
        accuracies = []
        predictions = []
        
        for i in range(n_samples):
            # 특성 생성
            x = np.random.normal(0, 1, 3)
            
            # 레이블 생성
            if x[0] + x[1] > 1:
                y = 0
            elif x[0] * x[1] < -0.5:
                y = 1
            else:
                y = 2
            
            # 예측 (첫 번째 샘플 제외)
            if i > 0:
                pred = online_nb.predict(x)
                predictions.append(pred)
                
                # 정확도 계산
                if i >= 10:
                    recent_acc = np.mean([predictions[j] == (0 if j < 500 else 1 if j < 800 else 2) 
                                        for j in range(max(0, i-10), i)])
                    accuracies.append(recent_acc)
            
            # 학습
            online_nb.update(x, y)
        
        print(f"✅ 기본 온라인 학습 완료 - 최종 정확도: {accuracies[-1]:.3f}")
        
        return accuracies
    
    def _visualize_vw_performance(self, accuracies):
        """VW 성능 시각화"""
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        plt.plot(accuracies)
        plt.title('Vowpal Wabbit 온라인 학습 성능')
        plt.xlabel('Time Steps')
        plt.ylabel('Accuracy (10-step window)')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        # 학습 곡선의 평활화
        window_size = 50
        smoothed_acc = []
        for i in range(window_size, len(accuracies)):
            smoothed_acc.append(np.mean(accuracies[i-window_size:i]))
        
        plt.plot(smoothed_acc)
        plt.title(f'평활화된 학습 곡선 (윈도우 크기: {window_size})')
        plt.xlabel('Time Steps') 
        plt.ylabel('Smoothed Accuracy')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()


class OnlineNaiveBayes:
    """온라인 나이브 베이즈 분류기"""
    
    def __init__(self):
        self.class_counts = defaultdict(int)
        self.feature_stats = defaultdict(lambda: {'sum': 0, 'sum_sq': 0, 'count': 0})
        self.total_samples = 0
    
    def update(self, x, y):
        """새로운 샘플로 모델 업데이트"""
        self.class_counts[y] += 1
        self.total_samples += 1
        
        for i, feature_value in enumerate(x):
            key = (y, i)
            self.feature_stats[key]['sum'] += feature_value
            self.feature_stats[key]['sum_sq'] += feature_value ** 2
            self.feature_stats[key]['count'] += 1
    
    def predict(self, x):
        """예측 수행"""
        if self.total_samples == 0:
            return 0
        
        best_class = 0
        best_score = float('-inf')
        
        for class_label in self.class_counts:
            # 클래스 사전 확률
            class_prob = self.class_counts[class_label] / self.total_samples
            log_prob = np.log(class_prob)
            
            # 각 특성의 우도
            for i, feature_value in enumerate(x):
                key = (class_label, i)
                if key in self.feature_stats and self.feature_stats[key]['count'] > 0:
                    # 평균과 분산 계산
                    stats = self.feature_stats[key]
                    mean = stats['sum'] / stats['count']
                    variance = max(1e-6, (stats['sum_sq'] / stats['count']) - mean**2)
                    
                    # 가우시안 우도
                    likelihood = -0.5 * np.log(2 * np.pi * variance) - \
                               0.5 * ((feature_value - mean)**2) / variance
                    log_prob += likelihood
            
            if log_prob > best_score:
                best_score = log_prob
                best_class = class_label
        
        return best_class


class StreamProcessingArchitecture:
    """스트림 데이터 처리 아키텍처"""
    
    def __init__(self):
        self.data_queue = queue.Queue(maxsize=1000)
        self.processing_threads = []
        self.is_running = False
        self.processed_count = 0
        self.error_count = 0
        
    def stream_processing_demonstration(self):
        """스트림 처리 아키텍처 시연"""
        print("\n=== 스트림 데이터 처리 아키텍처 시연 ===")
        
        # 실시간 추천 시스템
        self._realtime_recommendation_demo()
        
        # 동적 가격 책정 모델
        self._dynamic_pricing_demo()
        
        # 센서 데이터 실시간 분석
        self._sensor_data_analysis_demo()
    
    def _realtime_recommendation_demo(self):
        """실시간 추천 시스템 시연"""
        print("\n--- 실시간 추천 시스템 ---")
        
        # 사용자-아이템 매트릭스 시뮬레이션
        n_users = 100
        n_items = 50
        
        # 초기 사용자 프로필
        user_profiles = {}
        item_features = {}
        
        for user_id in range(n_users):
            # 사용자 선호도 벡터
            user_profiles[user_id] = {
                'genre_preference': np.random.dirichlet([1, 1, 1, 1, 1]),  # 5개 장르
                'price_sensitivity': np.random.beta(2, 2),
                'activity_level': np.random.gamma(2, 2)
            }
        
        for item_id in range(n_items):
            item_features[item_id] = {
                'genre': np.random.randint(0, 5),
                'price': np.random.gamma(2, 10),
                'popularity': np.random.beta(2, 5),
                'quality_score': np.random.beta(8, 2)
            }
        
        # 스트림 이벤트 시뮬레이션
        recommendations_made = 0
        successful_recommendations = 0
        
        for event_id in range(500):
            user_id = np.random.randint(0, n_users)
            
            # 사용자 행동 이벤트 생성
            event_type = np.random.choice(['view', 'purchase', 'like', 'skip'], 
                                        p=[0.5, 0.1, 0.2, 0.2])
            
            if event_type in ['view', 'purchase', 'like']:
                # 긍정적 피드백 - 추천
                recommended_items = self._generate_recommendations(
                    user_id, user_profiles, item_features, n_recommendations=3
                )
                recommendations_made += len(recommended_items)
                
                # 추천 성공 시뮬레이션
                for item_id in recommended_items:
                    success_prob = self._calculate_recommendation_success_prob(
                        user_id, item_id, user_profiles, item_features
                    )
                    if np.random.random() < success_prob:
                        successful_recommendations += 1
                        # 사용자 프로필 업데이트
                        self._update_user_profile(user_id, item_id, user_profiles, item_features)
        
        recommendation_accuracy = successful_recommendations / max(recommendations_made, 1)
        print(f"📊 추천 정확도: {recommendation_accuracy:.3f}")
        print(f"📈 총 추천 수: {recommendations_made}")
        print(f"✅ 성공한 추천 수: {successful_recommendations}")
    
    def _generate_recommendations(self, user_id, user_profiles, item_features, n_recommendations=3):
        """사용자에게 개인화된 추천 생성"""
        user_profile = user_profiles[user_id]
        scores = []
        
        for item_id, item_feature in item_features.items():
            # 장르 선호도 점수
            genre_score = user_profile['genre_preference'][item_feature['genre']]
            
            # 가격 민감도 점수
            price_score = 1 - (user_profile['price_sensitivity'] * 
                             (item_feature['price'] / 100))  # 정규화
            
            # 인기도 및 품질 점수
            popularity_score = item_feature['popularity']
            quality_score = item_feature['quality_score']
            
            # 종합 점수 계산
            total_score = (0.4 * genre_score + 0.2 * price_score + 
                          0.2 * popularity_score + 0.2 * quality_score)
            scores.append((item_id, total_score))
        
        # 상위 N개 추천
        scores.sort(key=lambda x: x[1], reverse=True)
        return [item_id for item_id, _ in scores[:n_recommendations]]
    
    def _calculate_recommendation_success_prob(self, user_id, item_id, user_profiles, item_features):
        """추천 성공 확률 계산"""
        user_profile = user_profiles[user_id]
        item_feature = item_features[item_id]
        
        # 장르 일치도
        genre_match = user_profile['genre_preference'][item_feature['genre']]
        
        # 가격 적합성
        price_fit = max(0, 1 - (user_profile['price_sensitivity'] * 
                               (item_feature['price'] / 100)))
        
        # 품질 점수
        quality_score = item_feature['quality_score']
        
        # 종합 성공 확률
        success_prob = (0.5 * genre_match + 0.3 * price_fit + 0.2 * quality_score)
        return min(success_prob, 0.9)  # 최대 90% 제한
    
    def _update_user_profile(self, user_id, item_id, user_profiles, item_features):
        """성공한 추천을 바탕으로 사용자 프로필 업데이트"""
        item_genre = item_features[item_id]['genre']
        
        # 선호 장르 가중치 증가
        learning_rate = 0.1
        user_profiles[user_id]['genre_preference'][item_genre] *= (1 + learning_rate)
        
        # 정규화
        total = sum(user_profiles[user_id]['genre_preference'])
        user_profiles[user_id]['genre_preference'] /= total
    
    def _dynamic_pricing_demo(self):
        """동적 가격 책정 모델 시연"""
        print("\n--- 동적 가격 책정 모델 ---")
        
        # 멀티암드 밴딧 기반 동적 가격 책정
        n_products = 5
        price_arms = [10, 15, 20, 25, 30]  # 가능한 가격대
        
        # 각 제품별 밴딧 모델
        bandits = {}
        for product_id in range(n_products):
            bandits[product_id] = EpsilonGreedyBandit(n_arms=len(price_arms), epsilon=0.1)
        
        # 시뮬레이션
        total_revenue = 0
        pricing_history = []
        
        for time_step in range(1000):
            # 랜덤 제품 선택
            product_id = np.random.randint(0, n_products)
            
            # 가격 선택 (밴딧 알고리즘)
            selected_arm = bandits[product_id].select_arm()
            selected_price = price_arms[selected_arm]
            
            # 구매 확률 계산 (가격 탄력성 고려)
            base_demand = 0.5
            price_elasticity = -0.02
            purchase_prob = base_demand + price_elasticity * (selected_price - 20)  # 기준 가격 20
            purchase_prob = max(0.1, min(0.9, purchase_prob))  # 0.1~0.9 범위로 제한
            
            # 구매 발생 여부
            purchase_made = np.random.random() < purchase_prob
            
            # 보상 계산 (구매시 가격, 미구매시 0)
            reward = selected_price if purchase_made else 0
            total_revenue += reward
            
            # 밴딧 업데이트
            bandits[product_id].update(selected_arm, reward)
            
            # 기록
            pricing_history.append({
                'time': time_step,
                'product': product_id,
                'price': selected_price,
                'purchased': purchase_made,
                'revenue': reward
            })
        
        print(f"💰 총 수익: ${total_revenue:.2f}")
        
        # 제품별 최적 가격 분석
        for product_id in range(n_products):
            best_arm = np.argmax(bandits[product_id].q_values)
            optimal_price = price_arms[best_arm]
            avg_reward = bandits[product_id].q_values[best_arm]
            print(f"📦 제품 {product_id}: 최적 가격 ${optimal_price}, 평균 보상 ${avg_reward:.2f}")
    
    def _sensor_data_analysis_demo(self):
        """센서 데이터 실시간 분석 시연"""
        print("\n--- 센서 데이터 실시간 분석 ---")
        
        # 이상 탐지를 위한 온라인 알고리즘
        anomaly_detector = OnlineAnomalyDetector()
        
        # 센서 데이터 스트림 시뮬레이션
        n_sensors = 3
        n_timesteps = 500
        
        anomaly_counts = {f'sensor_{i}': 0 for i in range(n_sensors)}
        sensor_data_history = []
        
        for t in range(n_timesteps):
            sensor_readings = {}
            
            for sensor_id in range(n_sensors):
                # 정상 데이터 (사인파 + 노이즈)
                base_signal = 10 * np.sin(2 * np.pi * t / 100) + np.random.normal(0, 1)
                
                # 가끔 이상치 주입
                if np.random.random() < 0.05:  # 5% 확률
                    anomaly_offset = np.random.choice([-1, 1]) * np.random.uniform(15, 25)
                    reading = base_signal + anomaly_offset
                    is_anomaly = True
                else:
                    reading = base_signal
                    is_anomaly = False
                
                sensor_readings[f'sensor_{sensor_id}'] = reading
                
                # 이상 탐지
                detected_anomaly = anomaly_detector.detect_anomaly(
                    f'sensor_{sensor_id}', reading
                )
                
                if detected_anomaly:
                    anomaly_counts[f'sensor_{sensor_id}'] += 1
                    print(f"🚨 이상치 탐지: {f'sensor_{sensor_id}'} at t={t}, value={reading:.2f}")
                
                sensor_data_history.append({
                    'time': t,
                    'sensor': f'sensor_{sensor_id}',
                    'value': reading,
                    'true_anomaly': is_anomaly,
                    'detected_anomaly': detected_anomaly
                })
        
        # 결과 요약
        print(f"\n📊 이상 탐지 결과:")
        for sensor, count in anomaly_counts.items():
            print(f"   {sensor}: {count}개 이상치 탐지")
        
        # 센서 데이터 시각화
        self._visualize_sensor_data(sensor_data_history, n_sensors)
    
    def _visualize_sensor_data(self, sensor_data_history, n_sensors):
        """센서 데이터 및 이상 탐지 결과 시각화"""
        plt.figure(figsize=(15, 8))
        
        for sensor_id in range(n_sensors):
            plt.subplot(n_sensors, 1, sensor_id + 1)
            
            # 해당 센서 데이터 필터링
            sensor_name = f'sensor_{sensor_id}'
            sensor_data = [x for x in sensor_data_history if x['sensor'] == sensor_name]
            
            times = [x['time'] for x in sensor_data]
            values = [x['value'] for x in sensor_data]
            anomalies = [x['detected_anomaly'] for x in sensor_data]
            
            # 정상 데이터 플롯
            normal_times = [t for t, a in zip(times, anomalies) if not a]
            normal_values = [v for v, a in zip(values, anomalies) if not a]
            
            # 이상 데이터 플롯
            anomaly_times = [t for t, a in zip(times, anomalies) if a]
            anomaly_values = [v for v, a in zip(values, anomalies) if a]
            
            plt.plot(normal_times, normal_values, 'b-', alpha=0.7, label='Normal')
            if anomaly_times:
                plt.scatter(anomaly_times, anomaly_values, c='red', s=50, 
                           label='Detected Anomaly', zorder=5)
            
            plt.title(f'{sensor_name} 데이터 스트림')
            plt.xlabel('Time')
            plt.ylabel('Sensor Value')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()


class EpsilonGreedyBandit:
    """엡실론-그리디 멀티암드 밴딧"""
    
    def __init__(self, n_arms, epsilon=0.1):
        self.n_arms = n_arms
        self.epsilon = epsilon
        self.q_values = np.zeros(n_arms)
        self.action_counts = np.zeros(n_arms)
    
    def select_arm(self):
        """액션 선택 (엡실론-그리디)"""
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_arms)  # 탐험
        else:
            return np.argmax(self.q_values)  # 활용
    
    def update(self, arm, reward):
        """선택한 액션의 Q-값 업데이트"""
        self.action_counts[arm] += 1
        learning_rate = 1.0 / self.action_counts[arm]
        self.q_values[arm] += learning_rate * (reward - self.q_values[arm])


class OnlineAnomalyDetector:
    """온라인 이상 탐지기"""
    
    def __init__(self, window_size=50, threshold=2.5):
        self.window_size = window_size
        self.threshold = threshold
        self.sensor_windows = defaultdict(lambda: deque(maxlen=window_size))
        self.sensor_stats = defaultdict(lambda: {'mean': 0, 'std': 1, 'count': 0})
    
    def detect_anomaly(self, sensor_id, value):
        """이상치 탐지"""
        # 윈도우에 값 추가
        self.sensor_windows[sensor_id].append(value)
        
        # 통계 업데이트
        stats = self.sensor_stats[sensor_id]
        stats['count'] += 1
        
        if len(self.sensor_windows[sensor_id]) < 10:
            return False  # 충분한 데이터가 없음
        
        # 온라인 평균과 표준편차 계산
        window_data = list(self.sensor_windows[sensor_id])
        mean = np.mean(window_data)
        std = np.std(window_data)
        
        stats['mean'] = mean
        stats['std'] = max(std, 0.1)  # 최소 표준편차
        
        # Z-score 기반 이상 탐지
        z_score = abs(value - mean) / stats['std']
        
        return z_score > self.threshold


def main():
    """메인 실행 함수"""
    print("🚀 4주차: 온라인 학습과 스트림 처리 시작!")
    print("=" * 60)
    
    # 1. 개념 드리프트 탐지
    print("\n1️⃣ 개념 드리프트 탐지")
    drift_detector = ConceptDriftDetector()
    drift_results = drift_detector.detect_concept_drift_demonstration()
    
    # 2. 적응적 학습
    print("\n2️⃣ 적응적 학습")
    adaptive_learning = AdaptiveLearning()
    adaptive_results = adaptive_learning.adaptive_learning_demonstration()
    
    # 3. Vowpal Wabbit 온라인 학습
    print("\n3️⃣ Vowpal Wabbit 온라인 학습")
    vw_integration = VowpalWabbitIntegration()
    vw_results = vw_integration.vowpal_wabbit_demonstration()
    
    # 4. 스트림 처리 아키텍처
    print("\n4️⃣ 스트림 처리 아키텍처")
    stream_processor = StreamProcessingArchitecture()
    stream_processor.stream_processing_demonstration()
    
    print("\n" + "=" * 60)
    print("✅ 4주차 온라인 학습과 스트림 처리 완료!")
    
    # 학습 요약
    print("\n📚 학습 내용 요약:")
    print("• 개념 드리프트 탐지: ADWIN, Page-Hinkley, DDM")
    print("• 적응적 학습: 온라인 SGD, 퍼셉트론, 적응형 랜덤 포레스트")
    print("• Vowpal Wabbit: 대규모 온라인 학습")
    print("• 스트림 처리: 실시간 추천, 동적 가격책정, 센서 분석")
    
    print("\n🎯 다음 단계:")
    print("• 연합 학습 (Federated Learning)")
    print("• 개인정보 보호 기법")
    print("• 분산된 데이터에서의 학습")


if __name__ == "__main__":
    main()