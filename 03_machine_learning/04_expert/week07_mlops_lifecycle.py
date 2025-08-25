"""
7주차: MLOps와 모델 라이프사이클 (MLOps and Model Lifecycle)

학습 내용:
- CI/CD 파이프라인 구축 (CI/CD Pipeline Construction)
- 모델 버전 관리 (Model Version Management)
- A/B 테스트와 카나리 배포 (A/B Testing and Canary Deployment)
- 모니터링과 알람 시스템 (Monitoring and Alerting System)

실습 과제:
- 엔드투엔드 MLOps 파이프라인
- 자동화된 모델 재훈련
- 프로덕션 모니터링 대시보드
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import time
import datetime
from collections import defaultdict, deque
import threading
import queue
import warnings
warnings.filterwarnings('ignore')

# 선택적 의존성 처리
try:
    import mlflow
    import mlflow.sklearn
    import mlflow.tensorflow
    MLFLOW_AVAILABLE = True
    print("✅ MLflow 사용 가능")
except ImportError:
    MLFLOW_AVAILABLE = False
    print("⚠️ MLflow 없음 - 기본 구현으로 대체")

try:
    import docker
    DOCKER_AVAILABLE = True
    print("✅ Docker 사용 가능")
except ImportError:
    DOCKER_AVAILABLE = False
    print("⚠️ Docker 없음 - 시뮬레이션으로 대체")

try:
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("⚠️ Scikit-learn 없음")


class MLOpsPipeline:
    """
    MLOps 파이프라인 구현
    모델 개발부터 배포, 모니터링까지의 전체 라이프사이클 관리
    """
    
    def __init__(self):
        self.models = {}
        self.experiments = {}
        self.deployments = {}
        self.pipeline_history = []
        
    def mlops_pipeline_demo(self):
        """MLOps 파이프라인 종합 시연"""
        print("\n🔄 MLOps 파이프라인 종합 시연")
        
        # 1. 데이터 준비 및 전처리
        X_train, X_test, y_train, y_test = self._prepare_data()
        
        # 2. 모델 개발 및 실험 추적
        experiment_results = self._model_development_phase(X_train, y_train, X_test, y_test)
        
        # 3. 모델 검증 및 선택
        best_model = self._model_validation_phase(experiment_results)
        
        # 4. CI/CD 파이프라인 실행
        pipeline_result = self._cicd_pipeline_simulation(best_model, X_test, y_test)
        
        # 5. 배포 전략 실행
        deployment_result = self._deployment_strategy_simulation(best_model)
        
        # 결과 시각화
        self._visualize_pipeline_results(experiment_results, pipeline_result, deployment_result)
        
        return {
            'experiments': experiment_results,
            'pipeline': pipeline_result,
            'deployment': deployment_result
        }
    
    def _prepare_data(self):
        """데이터 준비 및 전처리"""
        print("📊 데이터 준비 및 전처리")
        
        # 이진 분류 문제를 위한 합성 데이터
        np.random.seed(42)
        n_samples = 2000
        n_features = 20
        
        # 특성 생성
        X = np.random.normal(0, 1, (n_samples, n_features))
        
        # 복잡한 결정 경계 생성
        decision_boundary = (
            2 * X[:, 0] + X[:, 1] - 0.5 * X[:, 2] +
            0.3 * X[:, 3] * X[:, 4] +
            np.sin(X[:, 5]) +
            np.random.normal(0, 0.1, n_samples)
        )
        
        y = (decision_boundary > 0).astype(int)
        
        # 훈련/테스트 분할
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"   훈련 데이터: {X_train.shape[0]}개 샘플")
        print(f"   테스트 데이터: {X_test.shape[0]}개 샘플")
        print(f"   특성 수: {X_train.shape[1]}개")
        print(f"   클래스 분포: {np.bincount(y_train)}")
        
        return X_train, X_test, y_train, y_test
    
    def _model_development_phase(self, X_train, y_train, X_test, y_test):
        """모델 개발 및 실험 추적 단계"""
        print("\n🧪 모델 개발 및 실험 추적")
        
        # 다양한 모델 후보
        model_candidates = {
            'logistic_regression': LogisticRegression(random_state=42, max_iter=1000),
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'random_forest_tuned': RandomForestClassifier(
                n_estimators=200, max_depth=10, min_samples_split=5, random_state=42
            )
        }
        
        experiment_results = {}
        
        for model_name, model in model_candidates.items():
            print(f"   🔬 {model_name} 실험 중...")
            
            # 모델 훈련
            start_time = time.time()
            model.fit(X_train, y_train)
            training_time = time.time() - start_time
            
            # 예측
            y_pred_train = model.predict(X_train)
            y_pred_test = model.predict(X_test)
            
            # 성능 메트릭 계산
            metrics = {
                'train_accuracy': accuracy_score(y_train, y_pred_train),
                'test_accuracy': accuracy_score(y_test, y_pred_test),
                'precision': precision_score(y_test, y_pred_test),
                'recall': recall_score(y_test, y_pred_test),
                'f1_score': f1_score(y_test, y_pred_test),
                'training_time': training_time
            }
            
            # MLflow 로깅 (사용 가능한 경우)
            if MLFLOW_AVAILABLE:
                self._log_mlflow_experiment(model_name, model, metrics)
            
            experiment_results[model_name] = {
                'model': model,
                'metrics': metrics,
                'timestamp': datetime.datetime.now()
            }
            
            print(f"     테스트 정확도: {metrics['test_accuracy']:.4f}")
            print(f"     F1 점수: {metrics['f1_score']:.4f}")
            print(f"     훈련 시간: {training_time:.2f}초")
        
        return experiment_results
    
    def _log_mlflow_experiment(self, model_name, model, metrics):
        """MLflow 실험 로깅"""
        try:
            with mlflow.start_run(run_name=model_name):
                # 메트릭 로깅
                for metric_name, metric_value in metrics.items():
                    mlflow.log_metric(metric_name, metric_value)
                
                # 모델 로깅
                mlflow.sklearn.log_model(model, f"model_{model_name}")
                
                # 모델 매개변수 로깅
                if hasattr(model, 'get_params'):
                    mlflow.log_params(model.get_params())
                
        except Exception as e:
            print(f"     ⚠️ MLflow 로깅 실패: {e}")
    
    def _model_validation_phase(self, experiment_results):
        """모델 검증 및 선택"""
        print("\n✅ 모델 검증 및 선택")
        
        # 최고 성능 모델 선택 (F1 점수 기준)
        best_model_name = max(experiment_results.keys(), 
                             key=lambda x: experiment_results[x]['metrics']['f1_score'])
        
        best_model_info = experiment_results[best_model_name]
        
        print(f"   🏆 선택된 모델: {best_model_name}")
        print(f"   📊 성능 지표:")
        for metric, value in best_model_info['metrics'].items():
            if isinstance(value, float):
                print(f"     {metric}: {value:.4f}")
            else:
                print(f"     {metric}: {value}")
        
        # 모델 검증 체크리스트
        validation_checks = self._perform_model_validation(best_model_info)
        
        print(f"   🔍 검증 결과: {sum(validation_checks.values())}/{len(validation_checks)} 통과")
        
        return best_model_info
    
    def _perform_model_validation(self, model_info):
        """모델 검증 체크리스트"""
        checks = {}
        metrics = model_info['metrics']
        
        # 성능 임계값 검사
        checks['accuracy_threshold'] = metrics['test_accuracy'] >= 0.7
        checks['f1_threshold'] = metrics['f1_score'] >= 0.6
        checks['precision_threshold'] = metrics['precision'] >= 0.6
        checks['recall_threshold'] = metrics['recall'] >= 0.6
        
        # 오버피팅 검사
        overfitting_gap = metrics['train_accuracy'] - metrics['test_accuracy']
        checks['overfitting_check'] = overfitting_gap <= 0.1
        
        # 훈련 시간 검사
        checks['training_time_check'] = metrics['training_time'] <= 300  # 5분 이하
        
        for check, passed in checks.items():
            status = "✅" if passed else "❌"
            print(f"     {status} {check}: {passed}")
        
        return checks
    
    def _cicd_pipeline_simulation(self, model_info, X_test, y_test):
        """CI/CD 파이프라인 시뮬레이션"""
        print("\n🚀 CI/CD 파이프라인 실행")
        
        pipeline_steps = [
            ('code_quality_check', self._code_quality_check),
            ('unit_tests', self._unit_tests),
            ('integration_tests', self._integration_tests),
            ('model_tests', self._model_tests),
            ('security_scan', self._security_scan),
            ('performance_tests', self._performance_tests),
            ('build_docker_image', self._build_docker_image),
            ('deploy_staging', self._deploy_staging)
        ]
        
        pipeline_result = {
            'steps': [],
            'overall_status': 'success',
            'execution_time': 0
        }
        
        total_start_time = time.time()
        
        for step_name, step_function in pipeline_steps:
            print(f"   🔄 {step_name} 실행 중...")
            
            step_start_time = time.time()
            step_result = step_function(model_info, X_test, y_test)
            step_duration = time.time() - step_start_time
            
            step_info = {
                'name': step_name,
                'status': step_result['status'],
                'duration': step_duration,
                'details': step_result.get('details', {})
            }
            
            pipeline_result['steps'].append(step_info)
            
            if step_result['status'] == 'failed':
                pipeline_result['overall_status'] = 'failed'
                print(f"     ❌ {step_name} 실패: {step_result.get('error', 'Unknown error')}")
                break
            else:
                print(f"     ✅ {step_name} 성공 ({step_duration:.2f}초)")
        
        pipeline_result['execution_time'] = time.time() - total_start_time
        
        print(f"\n📋 파이프라인 결과: {pipeline_result['overall_status']}")
        print(f"🕐 총 실행 시간: {pipeline_result['execution_time']:.2f}초")
        
        return pipeline_result
    
    def _code_quality_check(self, model_info, X_test, y_test):
        """코드 품질 검사"""
        # 시뮬레이션: 실제로는 pylint, black, mypy 등 사용
        time.sleep(0.1)  # 시뮬레이션 지연
        
        quality_score = np.random.uniform(0.8, 1.0)  # 시뮬레이션 점수
        
        return {
            'status': 'passed' if quality_score >= 0.8 else 'failed',
            'details': {'quality_score': quality_score}
        }
    
    def _unit_tests(self, model_info, X_test, y_test):
        """단위 테스트"""
        time.sleep(0.2)
        
        # 모델 기본 기능 테스트
        model = model_info['model']
        test_sample = X_test[:1]
        
        try:
            prediction = model.predict(test_sample)
            prediction_proba = model.predict_proba(test_sample) if hasattr(model, 'predict_proba') else None
            
            tests_passed = 5  # 시뮬레이션
            total_tests = 5
            
            return {
                'status': 'passed' if tests_passed == total_tests else 'failed',
                'details': {'tests_passed': tests_passed, 'total_tests': total_tests}
            }
        except Exception as e:
            return {
                'status': 'failed',
                'error': str(e)
            }
    
    def _integration_tests(self, model_info, X_test, y_test):
        """통합 테스트"""
        time.sleep(0.3)
        
        # API 엔드포인트 시뮬레이션 테스트
        integration_success = np.random.random() > 0.05  # 95% 성공률
        
        return {
            'status': 'passed' if integration_success else 'failed',
            'details': {'api_tests_passed': integration_success}
        }
    
    def _model_tests(self, model_info, X_test, y_test):
        """모델 특화 테스트"""
        time.sleep(0.2)
        
        model = model_info['model']
        
        # 모델 성능 테스트
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        
        # 데이터 드리프트 시뮬레이션 테스트
        drift_detected = np.random.random() < 0.1  # 10% 확률로 드리프트 탐지
        
        model_tests_passed = accuracy >= 0.6 and not drift_detected
        
        return {
            'status': 'passed' if model_tests_passed else 'failed',
            'details': {
                'accuracy': accuracy,
                'drift_detected': drift_detected
            }
        }
    
    def _security_scan(self, model_info, X_test, y_test):
        """보안 스캔"""
        time.sleep(0.4)
        
        # 보안 취약점 시뮬레이션
        vulnerabilities_found = np.random.randint(0, 3)
        
        return {
            'status': 'passed' if vulnerabilities_found == 0 else 'failed',
            'details': {'vulnerabilities_count': vulnerabilities_found}
        }
    
    def _performance_tests(self, model_info, X_test, y_test):
        """성능 테스트"""
        time.sleep(0.3)
        
        model = model_info['model']
        
        # 추론 시간 측정
        start_time = time.time()
        for _ in range(100):  # 100번 반복
            _ = model.predict(X_test[:10])
        inference_time = (time.time() - start_time) / 100
        
        # 메모리 사용량 시뮬레이션
        memory_usage_mb = np.random.uniform(50, 200)
        
        # 성능 기준 검사
        performance_ok = inference_time < 0.1 and memory_usage_mb < 150
        
        return {
            'status': 'passed' if performance_ok else 'failed',
            'details': {
                'inference_time': inference_time,
                'memory_usage_mb': memory_usage_mb
            }
        }
    
    def _build_docker_image(self, model_info, X_test, y_test):
        """Docker 이미지 빌드"""
        time.sleep(0.5)
        
        if DOCKER_AVAILABLE:
            try:
                # 실제 Docker 이미지 빌드 시뮬레이션
                client = docker.from_env()
                image_built = True
            except:
                image_built = False
        else:
            # Docker 없이 시뮬레이션
            image_built = np.random.random() > 0.05  # 95% 성공률
        
        return {
            'status': 'passed' if image_built else 'failed',
            'details': {'image_size_mb': np.random.uniform(100, 500)}
        }
    
    def _deploy_staging(self, model_info, X_test, y_test):
        """스테이징 환경 배포"""
        time.sleep(0.3)
        
        # 스테이징 배포 시뮬레이션
        deployment_success = np.random.random() > 0.02  # 98% 성공률
        
        return {
            'status': 'passed' if deployment_success else 'failed',
            'details': {'staging_url': 'http://staging.mlops.example.com'}
        }
    
    def _deployment_strategy_simulation(self, model_info):
        """배포 전략 시뮬레이션"""
        print("\n🚢 배포 전략 실행")
        
        deployment_strategies = ['blue_green', 'canary', 'rolling']
        selected_strategy = np.random.choice(deployment_strategies)
        
        print(f"   📋 선택된 배포 전략: {selected_strategy}")
        
        if selected_strategy == 'blue_green':
            return self._blue_green_deployment(model_info)
        elif selected_strategy == 'canary':
            return self._canary_deployment(model_info)
        else:
            return self._rolling_deployment(model_info)
    
    def _blue_green_deployment(self, model_info):
        """블루-그린 배포"""
        print("   🔵🟢 블루-그린 배포 실행")
        
        deployment_result = {
            'strategy': 'blue_green',
            'phases': [],
            'success': True
        }
        
        phases = [
            ('green_environment_setup', 2.0),
            ('model_deployment_green', 1.5),
            ('health_check_green', 0.5),
            ('traffic_switch', 0.2),
            ('blue_environment_shutdown', 1.0)
        ]
        
        for phase_name, duration in phases:
            print(f"     🔄 {phase_name}...")
            time.sleep(min(duration/10, 0.1))  # 시뮬레이션 지연
            
            # 성공/실패 시뮬레이션
            success = np.random.random() > 0.02
            
            phase_result = {
                'name': phase_name,
                'duration': duration,
                'success': success
            }
            
            deployment_result['phases'].append(phase_result)
            
            if success:
                print(f"       ✅ {phase_name} 성공")
            else:
                print(f"       ❌ {phase_name} 실패")
                deployment_result['success'] = False
                break
        
        return deployment_result
    
    def _canary_deployment(self, model_info):
        """카나리 배포"""
        print("   🐤 카나리 배포 실행")
        
        deployment_result = {
            'strategy': 'canary',
            'traffic_splits': [],
            'success': True
        }
        
        # 단계적 트래픽 증가
        traffic_percentages = [5, 10, 25, 50, 100]
        
        for percentage in traffic_percentages:
            print(f"     📊 트래픽 {percentage}% 카나리로 전환...")
            time.sleep(0.1)
            
            # 메트릭 모니터링 시뮬레이션
            error_rate = np.random.uniform(0, 0.02)  # 0-2% 에러율
            latency_ms = np.random.uniform(50, 150)
            
            metrics_ok = error_rate < 0.01 and latency_ms < 120
            
            traffic_split = {
                'percentage': percentage,
                'error_rate': error_rate,
                'latency_ms': latency_ms,
                'metrics_ok': metrics_ok
            }
            
            deployment_result['traffic_splits'].append(traffic_split)
            
            if metrics_ok:
                print(f"       ✅ {percentage}% 트래픽 - 메트릭 정상")
            else:
                print(f"       ❌ {percentage}% 트래픽 - 메트릭 이상")
                deployment_result['success'] = False
                break
        
        return deployment_result
    
    def _rolling_deployment(self, model_info):
        """롤링 배포"""
        print("   🔄 롤링 배포 실행")
        
        deployment_result = {
            'strategy': 'rolling',
            'instances': [],
            'success': True
        }
        
        n_instances = 5  # 가상의 인스턴스 수
        
        for i in range(n_instances):
            print(f"     🖥️ 인스턴스 {i+1}/{n_instances} 업데이트...")
            time.sleep(0.1)
            
            # 업데이트 성공/실패 시뮬레이션
            update_success = np.random.random() > 0.01
            
            instance_result = {
                'instance_id': f'instance_{i+1}',
                'update_success': update_success,
                'health_check': update_success
            }
            
            deployment_result['instances'].append(instance_result)
            
            if update_success:
                print(f"       ✅ 인스턴스 {i+1} 업데이트 성공")
            else:
                print(f"       ❌ 인스턴스 {i+1} 업데이트 실패")
                deployment_result['success'] = False
                break
        
        return deployment_result
    
    def _visualize_pipeline_results(self, experiment_results, pipeline_result, deployment_result):
        """파이프라인 결과 시각화"""
        plt.figure(figsize=(16, 12))
        
        # 실험 결과 비교
        plt.subplot(2, 3, 1)
        model_names = list(experiment_results.keys())
        f1_scores = [experiment_results[name]['metrics']['f1_score'] for name in model_names]
        accuracies = [experiment_results[name]['metrics']['test_accuracy'] for name in model_names]
        
        x_pos = np.arange(len(model_names))
        width = 0.35
        
        plt.bar(x_pos - width/2, accuracies, width, label='Accuracy', alpha=0.7)
        plt.bar(x_pos + width/2, f1_scores, width, label='F1 Score', alpha=0.7)
        
        plt.title('모델 성능 비교')
        plt.xlabel('Models')
        plt.ylabel('Score')
        plt.xticks(x_pos, model_names, rotation=45, ha='right')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # CI/CD 파이프라인 단계별 시간
        plt.subplot(2, 3, 2)
        if pipeline_result['steps']:
            step_names = [step['name'] for step in pipeline_result['steps']]
            step_durations = [step['duration'] for step in pipeline_result['steps']]
            step_statuses = [step['status'] for step in pipeline_result['steps']]
            
            colors = ['green' if status == 'passed' else 'red' for status in step_statuses]
            
            plt.barh(step_names, step_durations, color=colors, alpha=0.7)
            plt.title('CI/CD 파이프라인 실행 시간')
            plt.xlabel('Duration (seconds)')
        
        # 배포 전략 결과
        plt.subplot(2, 3, 3)
        if deployment_result['strategy'] == 'canary' and 'traffic_splits' in deployment_result:
            percentages = [split['percentage'] for split in deployment_result['traffic_splits']]
            error_rates = [split['error_rate'] * 100 for split in deployment_result['traffic_splits']]
            
            plt.plot(percentages, error_rates, 'ro-', linewidth=2, markersize=6)
            plt.title('카나리 배포 - 에러율 변화')
            plt.xlabel('Traffic Percentage (%)')
            plt.ylabel('Error Rate (%)')
            plt.grid(True, alpha=0.3)
        
        # 모델 메트릭 히트맵
        plt.subplot(2, 3, 4)
        metrics_data = []
        metrics_names = ['test_accuracy', 'precision', 'recall', 'f1_score']
        
        for model_name in model_names:
            row = [experiment_results[model_name]['metrics'][metric] for metric in metrics_names]
            metrics_data.append(row)
        
        sns.heatmap(metrics_data,
                   xticklabels=metrics_names,
                   yticklabels=model_names,
                   annot=True,
                   fmt='.3f',
                   cmap='Blues')
        plt.title('모델 메트릭 히트맵')
        
        # 파이프라인 성공률
        plt.subplot(2, 3, 5)
        if pipeline_result['steps']:
            passed_steps = sum(1 for step in pipeline_result['steps'] if step['status'] == 'passed')
            total_steps = len(pipeline_result['steps'])
            success_rate = passed_steps / total_steps
            
            plt.pie([success_rate, 1 - success_rate], 
                   labels=[f'Passed ({passed_steps})', f'Failed ({total_steps - passed_steps})'],
                   colors=['lightgreen', 'lightcoral'],
                   autopct='%1.1f%%')
            plt.title('파이프라인 성공률')
        
        # 배포 시간 분석
        plt.subplot(2, 3, 6)
        if deployment_result.get('phases'):
            phase_names = [phase['name'] for phase in deployment_result['phases']]
            phase_durations = [phase['duration'] for phase in deployment_result['phases']]
            
            plt.bar(range(len(phase_names)), phase_durations, alpha=0.7)
            plt.title(f"{deployment_result['strategy']} 배포 단계별 시간")
            plt.xlabel('Phases')
            plt.ylabel('Duration (seconds)')
            plt.xticks(range(len(phase_names)), 
                      [name.replace('_', '\n') for name in phase_names], 
                      rotation=45, ha='right')
        
        plt.tight_layout()
        plt.show()


class ModelVersioning:
    """모델 버전 관리 시스템"""
    
    def __init__(self):
        self.model_registry = {}
        self.version_history = defaultdict(list)
        
    def model_versioning_demo(self):
        """모델 버전 관리 시연"""
        print("\n📦 모델 버전 관리 시연")
        
        # 여러 버전의 모델 생성
        model_versions = self._create_model_versions()
        
        # 버전별 성능 추적
        performance_tracking = self._track_version_performance(model_versions)
        
        # 모델 비교 및 롤백 시뮬레이션
        rollback_simulation = self._model_rollback_simulation(model_versions)
        
        # A/B 테스트 시뮬레이션
        ab_test_results = self._ab_test_simulation(model_versions)
        
        # 결과 시각화
        self._visualize_versioning_results(performance_tracking, rollback_simulation, ab_test_results)
        
        return {
            'versions': model_versions,
            'performance': performance_tracking,
            'rollback': rollback_simulation,
            'ab_test': ab_test_results
        }
    
    def _create_model_versions(self):
        """여러 버전의 모델 생성"""
        print("🔄 모델 버전 생성")
        
        # 기본 데이터셋
        X, y = self._generate_dataset()
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        versions = {}
        
        # v1.0 - 기본 모델
        model_v1 = LogisticRegression(random_state=42)
        model_v1.fit(X_train, y_train)
        
        versions['v1.0'] = {
            'model': model_v1,
            'release_date': datetime.datetime.now() - datetime.timedelta(days=30),
            'description': '초기 베이스라인 모델',
            'performance': accuracy_score(y_test, model_v1.predict(X_test)),
            'status': 'deprecated'
        }
        
        # v1.1 - 개선된 모델
        model_v1_1 = LogisticRegression(C=0.5, random_state=42)
        model_v1_1.fit(X_train, y_train)
        
        versions['v1.1'] = {
            'model': model_v1_1,
            'release_date': datetime.datetime.now() - datetime.timedelta(days=15),
            'description': '정규화 파라미터 조정',
            'performance': accuracy_score(y_test, model_v1_1.predict(X_test)),
            'status': 'stable'
        }
        
        # v2.0 - 새로운 알고리즘
        model_v2 = RandomForestClassifier(n_estimators=100, random_state=42)
        model_v2.fit(X_train, y_train)
        
        versions['v2.0'] = {
            'model': model_v2,
            'release_date': datetime.datetime.now() - datetime.timedelta(days=7),
            'description': 'Random Forest로 알고리즘 변경',
            'performance': accuracy_score(y_test, model_v2.predict(X_test)),
            'status': 'beta'
        }
        
        # v2.1 - 최신 모델
        model_v2_1 = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
        model_v2_1.fit(X_train, y_train)
        
        versions['v2.1'] = {
            'model': model_v2_1,
            'release_date': datetime.datetime.now(),
            'description': '하이퍼파라미터 최적화',
            'performance': accuracy_score(y_test, model_v2_1.predict(X_test)),
            'status': 'production'
        }
        
        for version, info in versions.items():
            print(f"   📋 {version}: {info['description']} (성능: {info['performance']:.4f})")
        
        return versions
    
    def _generate_dataset(self):
        """데이터셋 생성"""
        np.random.seed(42)
        n_samples = 1000
        n_features = 10
        
        X = np.random.normal(0, 1, (n_samples, n_features))
        y = (X[:, 0] + X[:, 1] - X[:, 2] + np.random.normal(0, 0.1, n_samples) > 0).astype(int)
        
        return X, y
    
    def _track_version_performance(self, model_versions):
        """버전별 성능 추적"""
        print("\n📊 버전별 성능 추적")
        
        # 시뮬레이션된 프로덕션 메트릭
        performance_history = {}
        
        for version, info in model_versions.items():
            # 30일간의 일일 성능 데이터 시뮬레이션
            days = 30
            base_performance = info['performance']
            
            daily_performance = []
            for day in range(days):
                # 성능 변동 시뮬레이션 (점진적 성능 저하)
                degradation = 0.001 * day  # 하루마다 0.1% 성능 저하
                noise = np.random.normal(0, 0.01)  # 일일 변동
                
                daily_perf = max(0, base_performance - degradation + noise)
                daily_performance.append(daily_perf)
            
            performance_history[version] = {
                'daily_accuracy': daily_performance,
                'avg_accuracy': np.mean(daily_performance),
                'std_accuracy': np.std(daily_performance),
                'trend': 'declining' if daily_performance[-1] < daily_performance[0] else 'stable'
            }
            
            print(f"   📈 {version}: 평균 {np.mean(daily_performance):.4f} ± {np.std(daily_performance):.4f}")
        
        return performance_history
    
    def _model_rollback_simulation(self, model_versions):
        """모델 롤백 시뮬레이션"""
        print("\n🔙 모델 롤백 시뮬레이션")
        
        # 시나리오: v2.1이 프로덕션에서 문제 발생
        current_version = 'v2.1'
        rollback_version = 'v1.1'  # 안정적인 버전으로 롤백
        
        print(f"   ⚠️ {current_version}에서 성능 이상 감지")
        print(f"   🔄 {rollback_version}으로 롤백 시작...")
        
        rollback_steps = [
            ('traffic_rerouting', 30, 'success'),  # 초 단위
            ('health_check', 15, 'success'),
            ('performance_validation', 45, 'success'),
            ('monitoring_setup', 20, 'success')
        ]
        
        rollback_result = {
            'from_version': current_version,
            'to_version': rollback_version,
            'steps': [],
            'total_duration': 0,
            'success': True
        }
        
        total_duration = 0
        for step_name, duration, status in rollback_steps:
            print(f"     🔄 {step_name} ({duration}초)...")
            time.sleep(min(duration/100, 0.1))  # 시뮬레이션 지연
            
            rollback_result['steps'].append({
                'name': step_name,
                'duration': duration,
                'status': status
            })
            
            total_duration += duration
            
            if status == 'success':
                print(f"       ✅ {step_name} 완료")
            else:
                print(f"       ❌ {step_name} 실패")
                rollback_result['success'] = False
                break
        
        rollback_result['total_duration'] = total_duration
        
        print(f"   📋 롤백 결과: {'성공' if rollback_result['success'] else '실패'}")
        print(f"   ⏱️ 총 소요 시간: {total_duration}초")
        
        return rollback_result
    
    def _ab_test_simulation(self, model_versions):
        """A/B 테스트 시뮬레이션"""
        print("\n🧪 A/B 테스트 시뮬레이션")
        
        # v1.1 vs v2.1 A/B 테스트
        model_a = model_versions['v1.1']['model']  # Control
        model_b = model_versions['v2.1']['model']  # Treatment
        
        print("   📊 A/B 테스트: v1.1 (Control) vs v2.1 (Treatment)")
        
        # 테스트 데이터 생성
        X_test, y_test = self._generate_dataset()
        X_test = X_test[:200]  # 200개 샘플로 테스트
        y_test = y_test[:200]
        
        # 트래픽 분할 (50:50)
        n_samples = len(X_test)
        split_point = n_samples // 2
        
        X_group_a = X_test[:split_point]
        y_group_a = y_test[:split_point]
        X_group_b = X_test[split_point:]
        y_group_b = y_test[split_point:]
        
        # 각 그룹에 대한 예측
        pred_a = model_a.predict(X_group_a)
        pred_b = model_b.predict(X_group_b)
        
        # 메트릭 계산
        accuracy_a = accuracy_score(y_group_a, pred_a)
        accuracy_b = accuracy_score(y_group_b, pred_b)
        
        # 통계적 유의성 검사 (시뮬레이션)
        # 실제로는 chi-square test, t-test 등 사용
        effect_size = abs(accuracy_b - accuracy_a)
        statistical_significance = effect_size > 0.05  # 임계값
        
        ab_test_result = {
            'model_a': 'v1.1',
            'model_b': 'v2.1', 
            'sample_size_a': len(X_group_a),
            'sample_size_b': len(X_group_b),
            'accuracy_a': accuracy_a,
            'accuracy_b': accuracy_b,
            'lift': (accuracy_b - accuracy_a) / accuracy_a * 100,
            'effect_size': effect_size,
            'statistically_significant': statistical_significance,
            'winner': 'v2.1' if accuracy_b > accuracy_a else 'v1.1',
            'confidence_level': 0.95 if statistical_significance else 0.80
        }
        
        print(f"     📊 그룹 A (v1.1): {accuracy_a:.4f} (n={len(X_group_a)})")
        print(f"     📊 그룹 B (v2.1): {accuracy_b:.4f} (n={len(X_group_b)})")
        print(f"     📈 리프트: {ab_test_result['lift']:+.2f}%")
        print(f"     🎯 승자: {ab_test_result['winner']}")
        print(f"     📉 통계적 유의성: {'유의함' if statistical_significance else '유의하지 않음'}")
        
        return ab_test_result
    
    def _visualize_versioning_results(self, performance_tracking, rollback_simulation, ab_test_results):
        """버전 관리 결과 시각화"""
        plt.figure(figsize=(15, 12))
        
        # 버전별 성능 추이
        plt.subplot(2, 3, 1)
        for version, data in performance_tracking.items():
            days = range(len(data['daily_accuracy']))
            plt.plot(days, data['daily_accuracy'], label=version, linewidth=2)
        
        plt.title('버전별 성능 추이 (30일)')
        plt.xlabel('Days')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 롤백 프로세스 시간
        plt.subplot(2, 3, 2)
        if rollback_simulation['steps']:
            step_names = [step['name'] for step in rollback_simulation['steps']]
            step_durations = [step['duration'] for step in rollback_simulation['steps']]
            
            plt.bar(step_names, step_durations, alpha=0.7)
            plt.title('롤백 프로세스 단계별 시간')
            plt.ylabel('Duration (seconds)')
            plt.xticks(rotation=45, ha='right')
        
        # A/B 테스트 결과
        plt.subplot(2, 3, 3)
        models = [ab_test_results['model_a'], ab_test_results['model_b']]
        accuracies = [ab_test_results['accuracy_a'], ab_test_results['accuracy_b']]
        colors = ['lightblue', 'lightgreen']
        
        bars = plt.bar(models, accuracies, color=colors, alpha=0.7)
        plt.title('A/B 테스트 결과')
        plt.ylabel('Accuracy')
        
        # 승자 표시
        winner_idx = 1 if ab_test_results['winner'] == ab_test_results['model_b'] else 0
        bars[winner_idx].set_color('gold')
        bars[winner_idx].set_alpha(1.0)
        
        # 성능 분포
        plt.subplot(2, 3, 4)
        versions = list(performance_tracking.keys())
        avg_performances = [performance_tracking[v]['avg_accuracy'] for v in versions]
        std_performances = [performance_tracking[v]['std_accuracy'] for v in versions]
        
        plt.errorbar(versions, avg_performances, yerr=std_performances, 
                    fmt='o', capsize=5, capthick=2, markersize=8)
        plt.title('버전별 평균 성능 ± 표준편차')
        plt.ylabel('Accuracy')
        plt.xticks(rotation=45, ha='right')
        plt.grid(True, alpha=0.3)
        
        # 리프트 분석
        plt.subplot(2, 3, 5)
        lift = ab_test_results['lift']
        confidence = ab_test_results['confidence_level']
        
        colors = ['red' if lift < 0 else 'green']
        plt.bar(['A/B Test Lift'], [lift], color=colors, alpha=0.7)
        plt.title(f'A/B 테스트 리프트 ({confidence*100:.0f}% 신뢰도)')
        plt.ylabel('Lift (%)')
        plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        
        # 통계적 유의성
        plt.annotate(f"{'통계적으로 유의함' if ab_test_results['statistically_significant'] else '통계적으로 유의하지 않음'}",
                    xy=(0, lift), xytext=(0.3, lift),
                    arrowprops=dict(arrowstyle='->', color='black', alpha=0.7))
        
        # 모델 성능 히트맵
        plt.subplot(2, 3, 6)
        
        # 성능 매트릭스 생성
        versions = list(performance_tracking.keys())
        metrics_matrix = []
        
        for version in versions:
            row = [
                performance_tracking[version]['avg_accuracy'],
                1 - performance_tracking[version]['std_accuracy'],  # 안정성 (낮은 표준편차가 좋음)
                1.0 if version == ab_test_results.get('winner', '') else 0.5  # A/B 테스트 승리
            ]
            metrics_matrix.append(row)
        
        sns.heatmap(metrics_matrix,
                   xticklabels=['Avg Accuracy', 'Stability', 'A/B Winner'],
                   yticklabels=versions,
                   annot=True,
                   fmt='.3f',
                   cmap='RdYlGn')
        plt.title('버전별 종합 성능 매트릭스')
        
        plt.tight_layout()
        plt.show()


class MonitoringAlertingSystem:
    """모니터링 및 알람 시스템"""
    
    def __init__(self):
        self.metrics_buffer = deque(maxlen=1000)
        self.alert_thresholds = {
            'accuracy': 0.7,
            'latency_ms': 100,
            'error_rate': 0.05,
            'memory_usage_mb': 500
        }
        self.alerts = []
        
    def monitoring_system_demo(self):
        """모니터링 시스템 시연"""
        print("\n📊 모니터링 및 알람 시스템 시연")
        
        # 실시간 메트릭 수집 시뮬레이션
        metrics_data = self._simulate_realtime_metrics()
        
        # 이상 탐지 및 알람
        anomaly_detection = self._anomaly_detection_simulation(metrics_data)
        
        # 성능 드리프트 탐지
        drift_detection = self._performance_drift_detection(metrics_data)
        
        # 대시보드 시뮬레이션
        dashboard_data = self._create_dashboard_data(metrics_data, anomaly_detection, drift_detection)
        
        # 결과 시각화
        self._visualize_monitoring_results(dashboard_data)
        
        return dashboard_data
    
    def _simulate_realtime_metrics(self):
        """실시간 메트릭 수집 시뮬레이션"""
        print("📡 실시간 메트릭 수집 시뮬레이션")
        
        n_datapoints = 500  # 500개 시점의 데이터
        timestamps = [datetime.datetime.now() - datetime.timedelta(minutes=i) 
                     for i in range(n_datapoints, 0, -1)]
        
        metrics_data = {
            'timestamps': timestamps,
            'accuracy': [],
            'latency_ms': [],
            'error_rate': [],
            'memory_usage_mb': [],
            'requests_per_minute': []
        }
        
        # 정상적인 베이스라인 메트릭
        base_accuracy = 0.85
        base_latency = 75
        base_error_rate = 0.01
        base_memory = 250
        base_rpm = 1000
        
        for i in range(n_datapoints):
            # 시간에 따른 변화 패턴
            time_factor = i / n_datapoints
            
            # 정확도 (점진적 감소 + 노이즈)
            accuracy = base_accuracy - 0.1 * time_factor + np.random.normal(0, 0.02)
            
            # 지연시간 (점진적 증가 + 노이즈 + 가끔 스파이크)
            latency = base_latency + 20 * time_factor + np.random.normal(0, 5)
            if np.random.random() < 0.05:  # 5% 확률로 스파이크
                latency += np.random.uniform(50, 200)
            
            # 에러율 (가끔 급증)
            error_rate = base_error_rate + 0.01 * time_factor + np.random.normal(0, 0.002)
            if np.random.random() < 0.02:  # 2% 확률로 에러 급증
                error_rate += np.random.uniform(0.02, 0.1)
            
            # 메모리 사용량 (점진적 증가 - 메모리 누수 시뮬레이션)
            memory = base_memory + 50 * time_factor + np.random.normal(0, 10)
            
            # 분당 요청 수 (시간대별 패턴)
            hour_pattern = np.sin(2 * np.pi * time_factor) * 300  # 일일 패턴
            rpm = max(0, base_rpm + hour_pattern + np.random.normal(0, 50))
            
            # 메트릭 저장
            metrics_data['accuracy'].append(max(0, min(1, accuracy)))
            metrics_data['latency_ms'].append(max(0, latency))
            metrics_data['error_rate'].append(max(0, min(1, error_rate)))
            metrics_data['memory_usage_mb'].append(max(0, memory))
            metrics_data['requests_per_minute'].append(max(0, rpm))
        
        print(f"   📈 수집된 메트릭: {len(metrics_data['timestamps'])}개 데이터포인트")
        
        return metrics_data
    
    def _anomaly_detection_simulation(self, metrics_data):
        """이상 탐지 시뮬레이션"""
        print("🚨 이상 탐지 실행")
        
        anomalies = {
            'accuracy_anomalies': [],
            'latency_anomalies': [],
            'error_rate_anomalies': [],
            'memory_anomalies': []
        }
        
        # 각 메트릭별 이상치 탐지
        for metric_name, threshold in self.alert_thresholds.items():
            if metric_name in metrics_data:
                values = metrics_data[metric_name]
                
                for i, value in enumerate(values):
                    is_anomaly = False
                    alert_type = None
                    
                    if metric_name == 'accuracy' and value < threshold:
                        is_anomaly = True
                        alert_type = 'low_accuracy'
                    elif metric_name == 'latency_ms' and value > threshold:
                        is_anomaly = True
                        alert_type = 'high_latency'
                    elif metric_name == 'error_rate' and value > threshold:
                        is_anomaly = True
                        alert_type = 'high_error_rate'
                    elif metric_name == 'memory_usage_mb' and value > threshold:
                        is_anomaly = True
                        alert_type = 'high_memory_usage'
                    
                    if is_anomaly:
                        anomaly = {
                            'timestamp': metrics_data['timestamps'][i],
                            'metric': metric_name,
                            'value': value,
                            'threshold': threshold,
                            'alert_type': alert_type,
                            'severity': self._calculate_severity(metric_name, value, threshold)
                        }
                        
                        anomalies[f'{metric_name}_anomalies'].append(anomaly)
                        self.alerts.append(anomaly)
        
        # 알람 요약
        total_anomalies = sum(len(anomaly_list) for anomaly_list in anomalies.values())
        print(f"   🚨 탐지된 이상치: {total_anomalies}개")
        
        # 심각도별 분류
        severity_counts = defaultdict(int)
        for anomaly_list in anomalies.values():
            for anomaly in anomaly_list:
                severity_counts[anomaly['severity']] += 1
        
        for severity, count in severity_counts.items():
            print(f"     {severity}: {count}개")
        
        return anomalies
    
    def _calculate_severity(self, metric_name, value, threshold):
        """알람 심각도 계산"""
        if metric_name == 'accuracy':
            deviation = (threshold - value) / threshold
        else:
            deviation = (value - threshold) / threshold
        
        if deviation < 0.1:
            return 'low'
        elif deviation < 0.3:
            return 'medium'
        else:
            return 'high'
    
    def _performance_drift_detection(self, metrics_data):
        """성능 드리프트 탐지"""
        print("📉 성능 드리프트 탐지")
        
        drift_results = {}
        
        # 정확도 드리프트 탐지
        accuracy_values = metrics_data['accuracy']
        window_size = 50  # 50개 데이터포인트 윈도우
        
        if len(accuracy_values) >= window_size * 2:
            # 초기 윈도우와 최근 윈도우 비교
            initial_window = accuracy_values[:window_size]
            recent_window = accuracy_values[-window_size:]
            
            initial_mean = np.mean(initial_window)
            recent_mean = np.mean(recent_window)
            
            # 통계적 유의성 검사 (단순화)
            drift_magnitude = abs(recent_mean - initial_mean)
            drift_detected = drift_magnitude > 0.05  # 5% 이상 변화
            
            drift_results['accuracy_drift'] = {
                'detected': drift_detected,
                'initial_mean': initial_mean,
                'recent_mean': recent_mean,
                'drift_magnitude': drift_magnitude,
                'direction': 'decrease' if recent_mean < initial_mean else 'increase'
            }
            
            if drift_detected:
                print(f"   📉 정확도 드리프트 탐지: {initial_mean:.4f} → {recent_mean:.4f}")
            else:
                print("   ✅ 정확도 드리프트 없음")
        
        # 지연시간 드리프트
        latency_values = metrics_data['latency_ms']
        if len(latency_values) >= window_size * 2:
            initial_latency = np.mean(latency_values[:window_size])
            recent_latency = np.mean(latency_values[-window_size:])
            
            latency_drift_magnitude = abs(recent_latency - initial_latency)
            latency_drift_detected = latency_drift_magnitude > 10  # 10ms 이상 변화
            
            drift_results['latency_drift'] = {
                'detected': latency_drift_detected,
                'initial_mean': initial_latency,
                'recent_mean': recent_latency,
                'drift_magnitude': latency_drift_magnitude,
                'direction': 'increase' if recent_latency > initial_latency else 'decrease'
            }
            
            if latency_drift_detected:
                print(f"   ⏱️ 지연시간 드리프트 탐지: {initial_latency:.1f}ms → {recent_latency:.1f}ms")
            else:
                print("   ✅ 지연시간 드리프트 없음")
        
        return drift_results
    
    def _create_dashboard_data(self, metrics_data, anomalies, drift_detection):
        """대시보드 데이터 생성"""
        print("📊 대시보드 데이터 생성")
        
        dashboard_data = {
            'current_status': self._get_current_status(metrics_data),
            'sla_compliance': self._calculate_sla_compliance(metrics_data),
            'anomaly_summary': self._summarize_anomalies(anomalies),
            'drift_summary': drift_detection,
            'key_metrics': self._calculate_key_metrics(metrics_data),
            'alerts': self.alerts[-10:],  # 최근 10개 알람
            'system_health': self._calculate_system_health(metrics_data, anomalies)
        }
        
        print(f"   🎯 시스템 상태: {dashboard_data['current_status']}")
        print(f"   📋 SLA 준수율: {dashboard_data['sla_compliance']:.1f}%")
        print(f"   💊 시스템 건강도: {dashboard_data['system_health']:.1f}/10")
        
        return dashboard_data
    
    def _get_current_status(self, metrics_data):
        """현재 시스템 상태 계산"""
        if not metrics_data['accuracy']:
            return 'unknown'
        
        current_accuracy = metrics_data['accuracy'][-1]
        current_latency = metrics_data['latency_ms'][-1]
        current_error_rate = metrics_data['error_rate'][-1]
        
        if (current_accuracy >= self.alert_thresholds['accuracy'] and
            current_latency <= self.alert_thresholds['latency_ms'] and
            current_error_rate <= self.alert_thresholds['error_rate']):
            return 'healthy'
        elif current_accuracy < 0.6 or current_error_rate > 0.1:
            return 'critical'
        else:
            return 'degraded'
    
    def _calculate_sla_compliance(self, metrics_data):
        """SLA 준수율 계산"""
        total_points = len(metrics_data['accuracy'])
        if total_points == 0:
            return 0.0
        
        compliant_points = 0
        
        for i in range(total_points):
            if (metrics_data['accuracy'][i] >= self.alert_thresholds['accuracy'] and
                metrics_data['latency_ms'][i] <= self.alert_thresholds['latency_ms'] and
                metrics_data['error_rate'][i] <= self.alert_thresholds['error_rate']):
                compliant_points += 1
        
        return (compliant_points / total_points) * 100
    
    def _summarize_anomalies(self, anomalies):
        """이상치 요약"""
        summary = {}
        
        for anomaly_type, anomaly_list in anomalies.items():
            if anomaly_list:
                summary[anomaly_type] = {
                    'count': len(anomaly_list),
                    'latest': anomaly_list[-1],
                    'severity_distribution': {}
                }
                
                # 심각도 분포
                for anomaly in anomaly_list:
                    severity = anomaly['severity']
                    summary[anomaly_type]['severity_distribution'][severity] = \
                        summary[anomaly_type]['severity_distribution'].get(severity, 0) + 1
        
        return summary
    
    def _calculate_key_metrics(self, metrics_data):
        """주요 메트릭 계산"""
        if not metrics_data['accuracy']:
            return {}
        
        return {
            'avg_accuracy_24h': np.mean(metrics_data['accuracy'][-24:]),
            'avg_latency_24h': np.mean(metrics_data['latency_ms'][-24:]),
            'avg_error_rate_24h': np.mean(metrics_data['error_rate'][-24:]),
            'max_memory_24h': np.max(metrics_data['memory_usage_mb'][-24:]),
            'total_requests_24h': np.sum(metrics_data['requests_per_minute'][-24:])
        }
    
    def _calculate_system_health(self, metrics_data, anomalies):
        """시스템 건강도 점수 계산 (0-10)"""
        if not metrics_data['accuracy']:
            return 5.0
        
        health_score = 10.0
        
        # 성능 기반 점수 감점
        current_accuracy = metrics_data['accuracy'][-1]
        if current_accuracy < self.alert_thresholds['accuracy']:
            health_score -= 2.0
        
        current_latency = metrics_data['latency_ms'][-1]
        if current_latency > self.alert_thresholds['latency_ms']:
            health_score -= 1.5
        
        current_error_rate = metrics_data['error_rate'][-1]
        if current_error_rate > self.alert_thresholds['error_rate']:
            health_score -= 2.0
        
        # 이상치 개수에 따른 감점
        total_anomalies = sum(len(anomaly_list) for anomaly_list in anomalies.values())
        anomaly_penalty = min(2.0, total_anomalies / 10)  # 최대 2점 감점
        health_score -= anomaly_penalty
        
        return max(0.0, health_score)
    
    def _visualize_monitoring_results(self, dashboard_data):
        """모니터링 결과 시각화"""
        plt.figure(figsize=(16, 12))
        
        # 시스템 상태 개요
        plt.subplot(2, 3, 1)
        status_colors = {'healthy': 'green', 'degraded': 'orange', 'critical': 'red'}
        status = dashboard_data['current_status']
        
        plt.pie([1], labels=[f'Status: {status.upper()}'], 
               colors=[status_colors.get(status, 'gray')],
               startangle=90)
        plt.title(f'현재 시스템 상태\n건강도: {dashboard_data["system_health"]:.1f}/10')
        
        # SLA 준수율
        plt.subplot(2, 3, 2)
        sla_compliance = dashboard_data['sla_compliance']
        non_compliance = 100 - sla_compliance
        
        plt.pie([sla_compliance, non_compliance], 
               labels=[f'준수 ({sla_compliance:.1f}%)', f'위반 ({non_compliance:.1f}%)'],
               colors=['lightgreen', 'lightcoral'],
               autopct='%1.1f%%')
        plt.title('SLA 준수율')
        
        # 주요 메트릭 현황
        plt.subplot(2, 3, 3)
        if dashboard_data['key_metrics']:
            metrics = dashboard_data['key_metrics']
            metric_names = ['Accuracy\n(24h avg)', 'Latency\n(24h avg)', 'Error Rate\n(24h avg)']
            metric_values = [
                metrics.get('avg_accuracy_24h', 0),
                metrics.get('avg_latency_24h', 0) / 100,  # 정규화
                metrics.get('avg_error_rate_24h', 0) * 100  # 퍼센트로 변환
            ]
            
            plt.bar(metric_names, metric_values, alpha=0.7)
            plt.title('24시간 평균 메트릭')
            plt.ylabel('Normalized Values')
        
        # 이상치 분포
        plt.subplot(2, 3, 4)
        if dashboard_data['anomaly_summary']:
            anomaly_types = []
            anomaly_counts = []
            
            for anomaly_type, summary in dashboard_data['anomaly_summary'].items():
                anomaly_types.append(anomaly_type.replace('_anomalies', ''))
                anomaly_counts.append(summary['count'])
            
            plt.bar(anomaly_types, anomaly_counts, alpha=0.7, color='red')
            plt.title('이상치 탐지 현황')
            plt.ylabel('Count')
            plt.xticks(rotation=45, ha='right')
        
        # 드리프트 탐지 결과
        plt.subplot(2, 3, 5)
        if dashboard_data['drift_summary']:
            drift_types = []
            drift_magnitudes = []
            
            for drift_type, drift_info in dashboard_data['drift_summary'].items():
                if drift_info['detected']:
                    drift_types.append(drift_type.replace('_drift', ''))
                    drift_magnitudes.append(drift_info['drift_magnitude'])
            
            if drift_types:
                plt.bar(drift_types, drift_magnitudes, alpha=0.7, color='orange')
                plt.title('성능 드리프트 탐지')
                plt.ylabel('Drift Magnitude')
            else:
                plt.text(0.5, 0.5, '드리프트 없음', ha='center', va='center', 
                        transform=plt.gca().transAxes, fontsize=12)
                plt.title('성능 드리프트 탐지')
        
        # 최근 알람
        plt.subplot(2, 3, 6)
        if dashboard_data['alerts']:
            severity_counts = defaultdict(int)
            for alert in dashboard_data['alerts']:
                severity_counts[alert['severity']] += 1
            
            severities = list(severity_counts.keys())
            counts = list(severity_counts.values())
            colors = {'low': 'yellow', 'medium': 'orange', 'high': 'red'}
            bar_colors = [colors.get(severity, 'gray') for severity in severities]
            
            plt.bar(severities, counts, color=bar_colors, alpha=0.7)
            plt.title(f'최근 알람 ({len(dashboard_data["alerts"])}개)')
            plt.ylabel('Count')
        
        plt.tight_layout()
        plt.show()


def main():
    """메인 실행 함수"""
    print("⚙️ 7주차: MLOps와 모델 라이프사이클 시작!")
    print("=" * 60)
    
    # 1. MLOps 파이프라인
    print("\n1️⃣ MLOps 파이프라인")
    pipeline = MLOpsPipeline()
    pipeline_results = pipeline.mlops_pipeline_demo()
    
    # 2. 모델 버전 관리
    print("\n2️⃣ 모델 버전 관리")
    versioning = ModelVersioning()
    versioning_results = versioning.model_versioning_demo()
    
    # 3. 모니터링 및 알람 시스템
    print("\n3️⃣ 모니터링 및 알람 시스템")
    monitoring = MonitoringAlertingSystem()
    monitoring_results = monitoring.monitoring_system_demo()
    
    print("\n" + "=" * 60)
    print("✅ 7주차 MLOps와 모델 라이프사이클 완료!")
    
    # 학습 요약
    print("\n📚 학습 내용 요약:")
    print("• CI/CD 파이프라인: 자동화된 테스트, 빌드, 배포")
    print("• 모델 버전 관리: 버전 추적, A/B 테스트, 롤백")
    print("• 배포 전략: 블루-그린, 카나리, 롤링 배포")
    print("• 모니터링: 실시간 메트릭, 이상 탐지, 드리프트 탐지")
    print("• 알람 시스템: SLA 모니터링, 자동 알림")
    
    # 주요 성과 지표
    print(f"\n📊 주요 성과:")
    if pipeline_results.get('pipeline'):
        pipeline_success = pipeline_results['pipeline']['overall_status'] == 'success'
        print(f"• 파이프라인 성공률: {'100%' if pipeline_success else '실패'}")
    
    if versioning_results.get('ab_test'):
        ab_winner = versioning_results['ab_test']['winner']
        ab_lift = versioning_results['ab_test']['lift']
        print(f"• A/B 테스트 우승 모델: {ab_winner} (리프트: {ab_lift:+.2f}%)")
    
    if monitoring_results.get('sla_compliance'):
        sla = monitoring_results['sla_compliance']
        print(f"• SLA 준수율: {sla:.1f}%")
    
    print("\n🎯 다음 단계:")
    print("• 확장 가능한 ML 시스템")
    print("• 마이크로서비스 아키텍처")
    print("• 컨테이너화 및 오케스트레이션")


if __name__ == "__main__":
    main()