"""
8주차: 확장 가능한 ML 시스템 (Scalable ML Systems)

학습 내용:
- 마이크로서비스 아키텍처 (Microservices Architecture)
- 컨테이너와 쿠버네티스 (Containers and Kubernetes)
- 서버리스 ML 배포 (Serverless ML Deployment)
- 로드 밸런싱과 오토스케일링 (Load Balancing and Auto-scaling)

실습 과제:
- 클라우드 네이티브 ML 플랫폼
- 트래픽 급증 대응 시스템
- 다중 지역 배포
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import time
import threading
import queue
from collections import defaultdict, deque
import datetime
import warnings
warnings.filterwarnings('ignore')

# 선택적 의존성 처리
try:
    import docker
    DOCKER_AVAILABLE = True
    print("✅ Docker 사용 가능")
except ImportError:
    DOCKER_AVAILABLE = False
    print("⚠️ Docker 없음 - 시뮬레이션으로 대체")

try:
    from kubernetes import client, config
    KUBERNETES_AVAILABLE = True
    print("✅ Kubernetes 클라이언트 사용 가능")
except ImportError:
    KUBERNETES_AVAILABLE = False
    print("⚠️ Kubernetes 클라이언트 없음 - 시뮬레이션으로 대체")

try:
    import boto3
    AWS_AVAILABLE = True
    print("✅ AWS SDK 사용 가능")
except ImportError:
    AWS_AVAILABLE = False
    print("⚠️ AWS SDK 없음 - 시뮬레이션으로 대체")

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("⚠️ Scikit-learn 없음")


class MicroservicesArchitecture:
    """
    마이크로서비스 아키텍처 구현
    ML 시스템을 독립적인 서비스들로 분해
    """
    
    def __init__(self):
        self.services = {}
        self.service_registry = {}
        self.api_gateway = None
        
    def microservices_demo(self):
        """마이크로서비스 아키텍처 시연"""
        print("\n🏗️ 마이크로서비스 아키텍처 시연")
        
        # 서비스 정의 및 생성
        services = self._define_ml_services()
        
        # API 게이트웨이 구성
        api_gateway = self._setup_api_gateway(services)
        
        # 서비스 간 통신 시뮬레이션
        service_communication = self._simulate_service_communication(services)
        
        # 서비스 메시 구성
        service_mesh = self._configure_service_mesh(services)
        
        # 장애 처리 및 복구
        failure_recovery = self._simulate_failure_recovery(services)
        
        # 결과 시각화
        self._visualize_microservices_architecture(services, service_communication, failure_recovery)
        
        return {
            'services': services,
            'api_gateway': api_gateway,
            'service_communication': service_communication,
            'service_mesh': service_mesh,
            'failure_recovery': failure_recovery
        }
    
    def _define_ml_services(self):
        """ML 서비스들 정의"""
        print("📋 ML 마이크로서비스 정의")
        
        services = {
            'data-preprocessing': {
                'type': 'data_service',
                'description': '데이터 전처리 및 정제',
                'endpoints': ['/preprocess', '/validate', '/transform'],
                'dependencies': [],
                'resources': {'cpu': 2, 'memory': '4Gi', 'replicas': 3},
                'status': 'running',
                'health': 0.99,
                'latency_ms': 50
            },
            'feature-engineering': {
                'type': 'feature_service',
                'description': '특성 추출 및 엔지니어링',
                'endpoints': ['/extract', '/select', '/encode'],
                'dependencies': ['data-preprocessing'],
                'resources': {'cpu': 4, 'memory': '8Gi', 'replicas': 2},
                'status': 'running',
                'health': 0.95,
                'latency_ms': 120
            },
            'model-training': {
                'type': 'training_service',
                'description': '모델 훈련 및 검증',
                'endpoints': ['/train', '/validate', '/tune'],
                'dependencies': ['feature-engineering'],
                'resources': {'cpu': 8, 'memory': '16Gi', 'gpu': 2, 'replicas': 1},
                'status': 'running',
                'health': 0.92,
                'latency_ms': 5000
            },
            'model-inference': {
                'type': 'inference_service',
                'description': '실시간 모델 추론',
                'endpoints': ['/predict', '/batch_predict', '/explain'],
                'dependencies': ['feature-engineering'],
                'resources': {'cpu': 4, 'memory': '8Gi', 'replicas': 5},
                'status': 'running',
                'health': 0.98,
                'latency_ms': 25
            },
            'model-registry': {
                'type': 'registry_service',
                'description': '모델 버전 관리 및 저장',
                'endpoints': ['/register', '/download', '/list'],
                'dependencies': [],
                'resources': {'cpu': 2, 'memory': '4Gi', 'storage': '100Gi', 'replicas': 2},
                'status': 'running',
                'health': 0.97,
                'latency_ms': 30
            },
            'monitoring': {
                'type': 'observability_service',
                'description': '시스템 모니터링 및 로깅',
                'endpoints': ['/metrics', '/logs', '/traces'],
                'dependencies': ['data-preprocessing', 'model-inference'],
                'resources': {'cpu': 2, 'memory': '4Gi', 'replicas': 2},
                'status': 'running',
                'health': 0.94,
                'latency_ms': 15
            }
        }
        
        for service_name, service_info in services.items():
            print(f"   🔧 {service_name}: {service_info['description']}")
            print(f"     엔드포인트: {', '.join(service_info['endpoints'])}")
            print(f"     의존성: {service_info['dependencies'] or 'None'}")
            print(f"     상태: {service_info['status']} (건강도: {service_info['health']:.2%})")
        
        return services
    
    def _setup_api_gateway(self, services):
        """API 게이트웨이 구성"""
        print("\n🚪 API 게이트웨이 구성")
        
        api_gateway = {
            'name': 'ml-api-gateway',
            'routes': [],
            'middleware': ['authentication', 'rate_limiting', 'logging', 'caching'],
            'load_balancing': 'round_robin',
            'circuit_breaker': True,
            'retry_policy': {'max_retries': 3, 'backoff': 'exponential'}
        }
        
        # 서비스별 라우팅 규칙 생성
        for service_name, service_info in services.items():
            for endpoint in service_info['endpoints']:
                route = {
                    'path': f'/api/v1/{service_name}{endpoint}',
                    'service': service_name,
                    'method': 'POST',
                    'timeout_ms': service_info['latency_ms'] * 2,
                    'rate_limit': self._calculate_rate_limit(service_info)
                }
                api_gateway['routes'].append(route)
        
        print(f"   📍 생성된 라우트: {len(api_gateway['routes'])}개")
        print(f"   🛡️ 미들웨어: {', '.join(api_gateway['middleware'])}")
        print(f"   ⚖️ 로드 밸런싱: {api_gateway['load_balancing']}")
        
        return api_gateway
    
    def _calculate_rate_limit(self, service_info):
        """서비스별 속도 제한 계산"""
        base_rps = 1000  # 기본 초당 요청 수
        
        # 서비스 타입에 따른 조정
        type_multipliers = {
            'data_service': 2.0,
            'feature_service': 1.5,
            'training_service': 0.1,
            'inference_service': 3.0,
            'registry_service': 1.0,
            'observability_service': 5.0
        }
        
        multiplier = type_multipliers.get(service_info['type'], 1.0)
        adjusted_rps = int(base_rps * multiplier * service_info['health'])
        
        return f"{adjusted_rps} req/sec"
    
    def _simulate_service_communication(self, services):
        """서비스 간 통신 시뮬레이션"""
        print("\n🔄 서비스 간 통신 시뮬레이션")
        
        communication_patterns = {
            'synchronous_calls': [],
            'asynchronous_messages': [],
            'event_streams': []
        }
        
        # 동기 호출 패턴 (API 호출)
        sync_calls = [
            ('api-gateway', 'data-preprocessing', 'HTTP POST', 200),
            ('data-preprocessing', 'feature-engineering', 'HTTP POST', 150),
            ('feature-engineering', 'model-inference', 'HTTP POST', 100),
            ('model-inference', 'monitoring', 'HTTP POST', 50)
        ]
        
        for source, target, protocol, freq_per_hour in sync_calls:
            call_pattern = {
                'source': source,
                'target': target,
                'protocol': protocol,
                'frequency': freq_per_hour,
                'pattern': 'synchronous',
                'avg_latency_ms': services.get(target, {}).get('latency_ms', 50)
            }
            communication_patterns['synchronous_calls'].append(call_pattern)
        
        # 비동기 메시지 패턴 (이벤트 기반)
        async_messages = [
            ('model-training', 'model-registry', 'Event Bus', 10),
            ('monitoring', 'model-training', 'Message Queue', 5),
            ('data-preprocessing', 'monitoring', 'Event Stream', 1000)
        ]
        
        for source, target, protocol, freq_per_hour in async_messages:
            message_pattern = {
                'source': source,
                'target': target,
                'protocol': protocol,
                'frequency': freq_per_hour,
                'pattern': 'asynchronous',
                'reliability': 0.99
            }
            communication_patterns['asynchronous_messages'].append(message_pattern)
        
        # 통신 메트릭 시뮬레이션
        total_sync_calls = sum(pattern['frequency'] for pattern in communication_patterns['synchronous_calls'])
        total_async_messages = sum(pattern['frequency'] for pattern in communication_patterns['asynchronous_messages'])
        
        print(f"   📞 동기 호출: {total_sync_calls}/시간")
        print(f"   📨 비동기 메시지: {total_async_messages}/시간")
        print(f"   📊 통신 패턴: {len(communication_patterns['synchronous_calls'])}개 동기, {len(communication_patterns['asynchronous_messages'])}개 비동기")
        
        return communication_patterns
    
    def _configure_service_mesh(self, services):
        """서비스 메시 구성"""
        print("\n🕸️ 서비스 메시 구성")
        
        service_mesh = {
            'name': 'ml-service-mesh',
            'proxy': 'envoy',
            'control_plane': 'istio',
            'features': {
                'traffic_management': True,
                'security': True,
                'observability': True,
                'policy_enforcement': True
            },
            'policies': []
        }
        
        # 트래픽 관리 정책
        traffic_policies = [
            {
                'name': 'circuit_breaker',
                'target': 'model-inference',
                'config': {
                    'failure_threshold': 5,
                    'timeout_ms': 1000,
                    'recovery_time_ms': 30000
                }
            },
            {
                'name': 'retry_policy',
                'target': 'all',
                'config': {
                    'max_retries': 3,
                    'retry_on': ['5xx', 'timeout'],
                    'backoff': 'exponential'
                }
            },
            {
                'name': 'rate_limiting',
                'target': 'model-training',
                'config': {
                    'requests_per_hour': 100,
                    'burst_size': 10
                }
            }
        ]
        
        service_mesh['policies'].extend(traffic_policies)
        
        # 보안 정책
        security_policies = [
            {
                'name': 'mutual_tls',
                'target': 'all',
                'config': {'mode': 'strict'}
            },
            {
                'name': 'authorization',
                'target': 'model-registry',
                'config': {
                    'allow': ['model-training', 'model-inference'],
                    'deny': ['external']
                }
            }
        ]
        
        service_mesh['policies'].extend(security_policies)
        
        print(f"   🔧 프록시: {service_mesh['proxy']}")
        print(f"   🎛️ 컨트롤 플레인: {service_mesh['control_plane']}")
        print(f"   📋 정책 수: {len(service_mesh['policies'])}개")
        print(f"   ✨ 기능: {', '.join([k for k, v in service_mesh['features'].items() if v])}")
        
        return service_mesh
    
    def _simulate_failure_recovery(self, services):
        """장애 처리 및 복구 시뮬레이션"""
        print("\n🚨 장애 처리 및 복구 시뮬레이션")
        
        # 장애 시나리오 시뮬레이션
        failure_scenarios = [
            {
                'service': 'model-inference',
                'type': 'service_down',
                'duration_minutes': 5,
                'impact': 'high',
                'root_cause': 'memory_leak'
            },
            {
                'service': 'feature-engineering',
                'type': 'high_latency',
                'duration_minutes': 15,
                'impact': 'medium',
                'root_cause': 'database_connection_pool_exhaustion'
            },
            {
                'service': 'data-preprocessing',
                'type': 'intermittent_errors',
                'duration_minutes': 30,
                'impact': 'low',
                'root_cause': 'external_api_throttling'
            }
        ]
        
        recovery_results = []
        
        for scenario in failure_scenarios:
            print(f"\n   🚨 장애 시나리오: {scenario['service']} - {scenario['type']}")
            
            # 장애 감지 시뮬레이션
            detection_time = np.random.uniform(30, 120)  # 30초-2분
            
            # 자동 복구 조치
            recovery_actions = self._execute_recovery_actions(scenario, services)
            
            # 복구 시간 계산
            recovery_time = self._calculate_recovery_time(scenario, recovery_actions)
            
            # 전체 다운타임
            total_downtime = detection_time + recovery_time
            
            recovery_result = {
                'scenario': scenario,
                'detection_time_sec': detection_time,
                'recovery_actions': recovery_actions,
                'recovery_time_sec': recovery_time,
                'total_downtime_sec': total_downtime,
                'success': recovery_time < scenario['duration_minutes'] * 60
            }
            
            recovery_results.append(recovery_result)
            
            print(f"     탐지 시간: {detection_time:.1f}초")
            print(f"     복구 시간: {recovery_time:.1f}초")
            print(f"     총 다운타임: {total_downtime:.1f}초")
            print(f"     복구 성공: {'Yes' if recovery_result['success'] else 'No'}")
        
        # 복구 통계
        total_scenarios = len(recovery_results)
        successful_recoveries = sum(1 for r in recovery_results if r['success'])
        avg_recovery_time = np.mean([r['recovery_time_sec'] for r in recovery_results])
        
        print(f"\n   📊 복구 통계:")
        print(f"     성공률: {successful_recoveries}/{total_scenarios} ({successful_recoveries/total_scenarios:.1%})")
        print(f"     평균 복구 시간: {avg_recovery_time:.1f}초")
        
        return {
            'scenarios': failure_scenarios,
            'results': recovery_results,
            'statistics': {
                'success_rate': successful_recoveries / total_scenarios,
                'avg_recovery_time_sec': avg_recovery_time
            }
        }
    
    def _execute_recovery_actions(self, scenario, services):
        """복구 조치 실행"""
        service_name = scenario['service']
        failure_type = scenario['type']
        
        actions = []
        
        if failure_type == 'service_down':
            actions = [
                {'action': 'restart_service', 'duration': 30},
                {'action': 'health_check', 'duration': 10},
                {'action': 'scale_up', 'duration': 60},
                {'action': 'reroute_traffic', 'duration': 5}
            ]
        elif failure_type == 'high_latency':
            actions = [
                {'action': 'scale_out', 'duration': 90},
                {'action': 'optimize_queries', 'duration': 30},
                {'action': 'cache_warmup', 'duration': 45}
            ]
        elif failure_type == 'intermittent_errors':
            actions = [
                {'action': 'adjust_timeouts', 'duration': 5},
                {'action': 'enable_retries', 'duration': 5},
                {'action': 'fallback_activation', 'duration': 15}
            ]
        
        return actions
    
    def _calculate_recovery_time(self, scenario, actions):
        """복구 시간 계산"""
        base_time = sum(action['duration'] for action in actions)
        
        # 복잡성에 따른 추가 시간
        complexity_multiplier = {
            'low': 1.0,
            'medium': 1.5,
            'high': 2.0
        }
        
        impact_multiplier = complexity_multiplier.get(scenario['impact'], 1.0)
        
        # 랜덤 변동 (실제 환경의 불확실성)
        variation = np.random.uniform(0.8, 1.2)
        
        return base_time * impact_multiplier * variation
    
    def _visualize_microservices_architecture(self, services, communication, failure_recovery):
        """마이크로서비스 아키텍처 시각화"""
        plt.figure(figsize=(16, 12))
        
        # 서비스 건강도
        plt.subplot(2, 3, 1)
        service_names = list(services.keys())
        health_scores = [services[name]['health'] * 100 for name in service_names]
        colors = ['green' if h >= 95 else 'orange' if h >= 90 else 'red' for h in health_scores]
        
        plt.bar(service_names, health_scores, color=colors, alpha=0.7)
        plt.title('서비스 건강도')
        plt.ylabel('Health Score (%)')
        plt.xticks(rotation=45, ha='right')
        plt.axhline(y=95, color='green', linestyle='--', alpha=0.5, label='Excellent')
        plt.axhline(y=90, color='orange', linestyle='--', alpha=0.5, label='Good')
        plt.legend()
        
        # 서비스 지연시간
        plt.subplot(2, 3, 2)
        latencies = [services[name]['latency_ms'] for name in service_names]
        plt.bar(service_names, latencies, alpha=0.7)
        plt.title('서비스 지연시간')
        plt.ylabel('Latency (ms)')
        plt.xticks(rotation=45, ha='right')
        plt.yscale('log')
        
        # 리소스 사용량
        plt.subplot(2, 3, 3)
        cpu_usage = [services[name]['resources']['cpu'] for name in service_names]
        memory_usage = [int(services[name]['resources']['memory'].replace('Gi', '')) for name in service_names]
        
        x_pos = np.arange(len(service_names))
        width = 0.35
        
        plt.bar(x_pos - width/2, cpu_usage, width, label='CPU (cores)', alpha=0.7)
        plt.bar(x_pos + width/2, memory_usage, width, label='Memory (Gi)', alpha=0.7)
        
        plt.title('리소스 사용량')
        plt.xticks(x_pos, service_names, rotation=45, ha='right')
        plt.legend()
        
        # 통신 패턴
        plt.subplot(2, 3, 4)
        sync_calls = len(communication['synchronous_calls'])
        async_messages = len(communication['asynchronous_messages'])
        
        plt.pie([sync_calls, async_messages], 
               labels=[f'Synchronous ({sync_calls})', f'Asynchronous ({async_messages})'],
               colors=['lightblue', 'lightgreen'],
               autopct='%1.1f%%')
        plt.title('통신 패턴 분포')
        
        # 장애 복구 성능
        plt.subplot(2, 3, 5)
        if failure_recovery['results']:
            recovery_times = [r['recovery_time_sec'] / 60 for r in failure_recovery['results']]  # 분 단위
            scenario_names = [r['scenario']['service'] for r in failure_recovery['results']]
            success_colors = ['green' if r['success'] else 'red' for r in failure_recovery['results']]
            
            plt.bar(scenario_names, recovery_times, color=success_colors, alpha=0.7)
            plt.title('장애 복구 시간')
            plt.ylabel('Recovery Time (minutes)')
            plt.xticks(rotation=45, ha='right')
        
        # 서비스 의존성 그래프
        plt.subplot(2, 3, 6)
        # 의존성 매트릭스 생성
        n_services = len(service_names)
        dependency_matrix = np.zeros((n_services, n_services))
        
        for i, service_name in enumerate(service_names):
            dependencies = services[service_name]['dependencies']
            for dep in dependencies:
                if dep in service_names:
                    j = service_names.index(dep)
                    dependency_matrix[i][j] = 1
        
        sns.heatmap(dependency_matrix,
                   xticklabels=[name.replace('-', '\n') for name in service_names],
                   yticklabels=[name.replace('-', '\n') for name in service_names],
                   annot=True,
                   fmt='d',
                   cmap='Blues',
                   cbar_kws={'label': 'Dependency'})
        plt.title('서비스 의존성 매트릭스')
        
        plt.tight_layout()
        plt.show()


class ContainerOrchestration:
    """컨테이너 오케스트레이션 (Kubernetes)"""
    
    def __init__(self):
        self.cluster_info = {}
        self.deployments = {}
        self.services = {}
        
    def kubernetes_demo(self):
        """Kubernetes 오케스트레이션 시연"""
        print("\n☸️ Kubernetes 오케스트레이션 시연")
        
        # 클러스터 구성
        cluster_setup = self._setup_kubernetes_cluster()
        
        # 워크로드 배포
        workload_deployment = self._deploy_ml_workloads()
        
        # 오토스케일링 설정
        autoscaling_config = self._configure_autoscaling()
        
        # 로드밸런싱 및 서비스 메시
        load_balancing = self._setup_load_balancing()
        
        # 운영 시뮬레이션
        operations_simulation = self._simulate_operations()
        
        # 결과 시각화
        self._visualize_kubernetes_deployment(cluster_setup, workload_deployment, operations_simulation)
        
        return {
            'cluster': cluster_setup,
            'workloads': workload_deployment,
            'autoscaling': autoscaling_config,
            'load_balancing': load_balancing,
            'operations': operations_simulation
        }
    
    def _setup_kubernetes_cluster(self):
        """Kubernetes 클러스터 설정"""
        print("🏗️ Kubernetes 클러스터 설정")
        
        cluster_setup = {
            'cluster_name': 'ml-production-cluster',
            'version': '1.28',
            'node_pools': [
                {
                    'name': 'cpu-nodes',
                    'node_count': 5,
                    'machine_type': 'n1-standard-8',
                    'cpu': 8,
                    'memory_gb': 32,
                    'disk_gb': 100,
                    'labels': {'workload-type': 'cpu-intensive'}
                },
                {
                    'name': 'gpu-nodes',
                    'node_count': 2,
                    'machine_type': 'n1-standard-4',
                    'cpu': 4,
                    'memory_gb': 16,
                    'gpu': {'type': 'nvidia-tesla-v100', 'count': 1},
                    'disk_gb': 200,
                    'labels': {'workload-type': 'gpu-training'}
                },
                {
                    'name': 'memory-nodes',
                    'node_count': 3,
                    'machine_type': 'n1-highmem-8',
                    'cpu': 8,
                    'memory_gb': 52,
                    'disk_gb': 100,
                    'labels': {'workload-type': 'memory-intensive'}
                }
            ],
            'namespaces': ['ml-training', 'ml-inference', 'ml-data', 'monitoring'],
            'storage_classes': ['fast-ssd', 'standard-disk', 'nfs-shared'],
            'networking': {
                'cni': 'calico',
                'service_mesh': 'istio',
                'ingress_controller': 'nginx'
            }
        }
        
        # 클러스터 리소스 계산
        total_cpu = sum(pool['node_count'] * pool['cpu'] for pool in cluster_setup['node_pools'])
        total_memory = sum(pool['node_count'] * pool['memory_gb'] for pool in cluster_setup['node_pools'])
        total_gpus = sum(pool['node_count'] * pool.get('gpu', {}).get('count', 0) for pool in cluster_setup['node_pools'])
        
        cluster_setup['total_resources'] = {
            'cpu_cores': total_cpu,
            'memory_gb': total_memory,
            'gpus': total_gpus,
            'total_nodes': sum(pool['node_count'] for pool in cluster_setup['node_pools'])
        }
        
        print(f"   🎯 클러스터: {cluster_setup['cluster_name']} (v{cluster_setup['version']})")
        print(f"   🖥️ 총 노드: {cluster_setup['total_resources']['total_nodes']}개")
        print(f"   💾 총 리소스: {total_cpu} CPU, {total_memory}GB RAM, {total_gpus} GPU")
        print(f"   📁 네임스페이스: {', '.join(cluster_setup['namespaces'])}")
        
        return cluster_setup
    
    def _deploy_ml_workloads(self):
        """ML 워크로드 배포"""
        print("\n🚀 ML 워크로드 배포")
        
        workloads = {
            'data-preprocessing-deployment': {
                'namespace': 'ml-data',
                'replicas': 3,
                'container': {
                    'image': 'ml-platform/data-processor:v1.2',
                    'resources': {
                        'requests': {'cpu': '500m', 'memory': '1Gi'},
                        'limits': {'cpu': '2', 'memory': '4Gi'}
                    },
                    'env_vars': {
                        'DATA_SOURCE_URL': 'postgres://data-db:5432/ml_data',
                        'REDIS_URL': 'redis://cache:6379',
                        'LOG_LEVEL': 'INFO'
                    }
                },
                'service': {
                    'type': 'ClusterIP',
                    'ports': [{'port': 8080, 'targetPort': 8080}]
                },
                'status': 'running',
                'ready_replicas': 3
            },
            'model-training-job': {
                'namespace': 'ml-training',
                'job_type': 'batch',
                'parallelism': 1,
                'container': {
                    'image': 'ml-platform/trainer:v2.0',
                    'resources': {
                        'requests': {'cpu': '4', 'memory': '8Gi', 'nvidia.com/gpu': '1'},
                        'limits': {'cpu': '8', 'memory': '16Gi', 'nvidia.com/gpu': '1'}
                    },
                    'env_vars': {
                        'MODEL_TYPE': 'deep_learning',
                        'EPOCHS': '100',
                        'BATCH_SIZE': '32'
                    }
                },
                'volume_mounts': [
                    {'name': 'model-storage', 'mountPath': '/models'},
                    {'name': 'data-storage', 'mountPath': '/data'}
                ],
                'status': 'completed',
                'completion_time': '45m'
            },
            'model-inference-deployment': {
                'namespace': 'ml-inference',
                'replicas': 5,
                'container': {
                    'image': 'ml-platform/inference-server:v1.8',
                    'resources': {
                        'requests': {'cpu': '1', 'memory': '2Gi'},
                        'limits': {'cpu': '4', 'memory': '8Gi'}
                    },
                    'env_vars': {
                        'MODEL_PATH': '/models/latest',
                        'BATCH_SIZE': '1',
                        'MAX_CONCURRENT_REQUESTS': '100'
                    },
                    'health_check': {
                        'path': '/health',
                        'port': 8080,
                        'initial_delay': 30,
                        'period': 10
                    }
                },
                'service': {
                    'type': 'LoadBalancer',
                    'ports': [{'port': 80, 'targetPort': 8080}],
                    'annotations': {
                        'cloud.google.com/load-balancer-type': 'External'
                    }
                },
                'status': 'running',
                'ready_replicas': 5
            },
            'monitoring-stack': {
                'namespace': 'monitoring',
                'components': {
                    'prometheus': {
                        'replicas': 2,
                        'storage': '50Gi',
                        'retention': '15d'
                    },
                    'grafana': {
                        'replicas': 1,
                        'storage': '10Gi'
                    },
                    'alertmanager': {
                        'replicas': 2
                    }
                },
                'status': 'running'
            }
        }
        
        # 배포 상태 요약
        total_deployments = len(workloads)
        running_deployments = sum(1 for w in workloads.values() if w['status'] == 'running')
        
        # 총 리소스 사용량 계산
        total_cpu_requests = 0
        total_memory_requests = 0
        
        for workload_name, workload in workloads.items():
            if 'container' in workload and 'resources' in workload['container']:
                resources = workload['container']['resources']['requests']
                replicas = workload.get('replicas', 1)
                
                cpu_str = resources.get('cpu', '0')
                if cpu_str.endswith('m'):
                    cpu_cores = int(cpu_str[:-1]) / 1000
                else:
                    cpu_cores = int(cpu_str)
                
                memory_str = resources.get('memory', '0Gi')
                memory_gb = int(memory_str.replace('Gi', ''))
                
                total_cpu_requests += cpu_cores * replicas
                total_memory_requests += memory_gb * replicas
            
            print(f"   📦 {workload_name}: {workload['status']}")
            if 'replicas' in workload:
                ready_replicas = workload.get('ready_replicas', workload['replicas'])
                print(f"     레플리카: {ready_replicas}/{workload['replicas']}")
        
        print(f"\n   📊 배포 요약:")
        print(f"     실행 중인 워크로드: {running_deployments}/{total_deployments}")
        print(f"     총 CPU 요청: {total_cpu_requests:.1f} cores")
        print(f"     총 메모리 요청: {total_memory_requests:.1f} GB")
        
        return workloads
    
    def _configure_autoscaling(self):
        """오토스케일링 구성"""
        print("\n📈 오토스케일링 구성")
        
        autoscaling_config = {
            'horizontal_pod_autoscaler': {
                'model-inference-deployment': {
                    'min_replicas': 2,
                    'max_replicas': 20,
                    'target_cpu_utilization': 70,
                    'target_memory_utilization': 80,
                    'scale_up_stabilization': '3m',
                    'scale_down_stabilization': '5m'
                },
                'data-preprocessing-deployment': {
                    'min_replicas': 1,
                    'max_replicas': 10,
                    'target_cpu_utilization': 60,
                    'custom_metrics': [
                        {'name': 'queue_length', 'target': 100}
                    ]
                }
            },
            'vertical_pod_autoscaler': {
                'model-training-job': {
                    'update_mode': 'Auto',
                    'resource_policy': {
                        'cpu': {'min': '2', 'max': '16'},
                        'memory': {'min': '4Gi', 'max': '32Gi'}
                    }
                }
            },
            'cluster_autoscaler': {
                'enabled': True,
                'scale_down_delay': '10m',
                'scale_down_utilization_threshold': 0.5,
                'max_node_provision_time': '15m',
                'node_groups': [
                    {
                        'name': 'cpu-nodes',
                        'min_size': 2,
                        'max_size': 20
                    },
                    {
                        'name': 'gpu-nodes',
                        'min_size': 0,
                        'max_size': 10
                    }
                ]
            }
        }
        
        print(f"   🔄 HPA 대상: {len(autoscaling_config['horizontal_pod_autoscaler'])}개 배포")
        print(f"   📏 VPA 대상: {len(autoscaling_config['vertical_pod_autoscaler'])}개 워크로드")
        print(f"   🏗️ 클러스터 오토스케일러: {'활성화' if autoscaling_config['cluster_autoscaler']['enabled'] else '비활성화'}")
        
        # 스케일링 시뮬레이션
        scaling_simulation = self._simulate_autoscaling_behavior(autoscaling_config)
        
        return {
            'config': autoscaling_config,
            'simulation': scaling_simulation
        }
    
    def _simulate_autoscaling_behavior(self, autoscaling_config):
        """오토스케일링 동작 시뮬레이션"""
        print("   🧪 스케일링 시뮬레이션 실행...")
        
        # 24시간 동안의 트래픽 패턴 시뮬레이션
        hours = np.arange(24)
        traffic_pattern = 100 + 80 * np.sin(2 * np.pi * (hours - 6) / 24) + 20 * np.random.normal(0, 1, 24)
        traffic_pattern = np.maximum(traffic_pattern, 20)  # 최소 20% 트래픽
        
        # 인퍼런스 서비스 스케일링 시뮬레이션
        inference_hpa = autoscaling_config['horizontal_pod_autoscaler']['model-inference-deployment']
        min_replicas = inference_hpa['min_replicas']
        max_replicas = inference_hpa['max_replicas']
        target_cpu = inference_hpa['target_cpu_utilization']
        
        replicas_over_time = []
        cpu_utilization_over_time = []
        
        current_replicas = min_replicas
        
        for hour in range(24):
            # 현재 트래픽에 기반한 CPU 사용률 계산
            traffic_load = traffic_pattern[hour] / 100
            cpu_utilization = min(100, (traffic_load * 100) / current_replicas)
            cpu_utilization_over_time.append(cpu_utilization)
            
            # 스케일링 결정
            if cpu_utilization > target_cpu:
                # 스케일 업
                desired_replicas = min(max_replicas, 
                                     int(np.ceil(current_replicas * cpu_utilization / target_cpu)))
            elif cpu_utilization < target_cpu * 0.7:  # 70% 임계값 이하에서 스케일 다운
                # 스케일 다운
                desired_replicas = max(min_replicas,
                                     int(np.floor(current_replicas * cpu_utilization / target_cpu)))
            else:
                desired_replicas = current_replicas
            
            current_replicas = desired_replicas
            replicas_over_time.append(current_replicas)
        
        simulation_results = {
            'hours': hours.tolist(),
            'traffic_pattern': traffic_pattern.tolist(),
            'replicas_over_time': replicas_over_time,
            'cpu_utilization_over_time': cpu_utilization_over_time,
            'avg_replicas': np.mean(replicas_over_time),
            'max_replicas_used': max(replicas_over_time),
            'scaling_events': sum(1 for i in range(1, len(replicas_over_time)) 
                                if replicas_over_time[i] != replicas_over_time[i-1])
        }
        
        print(f"     평균 레플리카 수: {simulation_results['avg_replicas']:.1f}")
        print(f"     최대 레플리카 수: {simulation_results['max_replicas_used']}")
        print(f"     스케일링 이벤트: {simulation_results['scaling_events']}회")
        
        return simulation_results
    
    def _setup_load_balancing(self):
        """로드밸런싱 설정"""
        print("\n⚖️ 로드밸런싱 설정")
        
        load_balancing_config = {
            'ingress_controller': {
                'type': 'nginx',
                'replicas': 3,
                'config': {
                    'ssl_redirect': True,
                    'rate_limiting': {
                        'requests_per_second': 1000,
                        'burst_size': 50
                    },
                    'timeout': {
                        'client_body': '60s',
                        'proxy_read': '60s',
                        'proxy_send': '60s'
                    }
                }
            },
            'service_routing': {
                'ml-inference-service': {
                    'algorithm': 'round_robin',
                    'session_affinity': 'None',
                    'health_check': {
                        'path': '/health',
                        'interval': 10,
                        'timeout': 5,
                        'healthy_threshold': 2,
                        'unhealthy_threshold': 3
                    }
                },
                'data-preprocessing-service': {
                    'algorithm': 'least_connections',
                    'session_affinity': 'ClientIP',
                    'health_check': {
                        'path': '/status',
                        'interval': 15,
                        'timeout': 3
                    }
                }
            },
            'external_load_balancer': {
                'type': 'cloud_load_balancer',
                'backend_services': [
                    {
                        'name': 'ml-inference',
                        'protocol': 'HTTP',
                        'port': 80,
                        'health_check': '/health',
                        'timeout': 30
                    },
                    {
                        'name': 'ml-api',
                        'protocol': 'HTTPS',
                        'port': 443,
                        'ssl_certificate': 'managed',
                        'timeout': 60
                    }
                ]
            }
        }
        
        print(f"   🚪 Ingress Controller: {load_balancing_config['ingress_controller']['type']}")
        print(f"   🔄 서비스 라우팅: {len(load_balancing_config['service_routing'])}개")
        print(f"   ☁️ 외부 로드밸런서: {load_balancing_config['external_load_balancer']['type']}")
        
        return load_balancing_config
    
    def _simulate_operations(self):
        """운영 시뮬레이션"""
        print("\n🔄 운영 시뮬레이션")
        
        operations_data = {
            'pod_lifecycle_events': [],
            'resource_utilization': {},
            'scaling_events': [],
            'network_metrics': {}
        }
        
        # 파드 라이프사이클 이벤트 시뮬레이션
        for i in range(50):  # 50개 이벤트
            event = {
                'timestamp': datetime.datetime.now() - datetime.timedelta(minutes=np.random.randint(1, 1440)),
                'pod_name': f"model-inference-{np.random.randint(1000, 9999)}",
                'event_type': np.random.choice(['Created', 'Running', 'Terminated', 'Failed'], 
                                             p=[0.2, 0.6, 0.15, 0.05]),
                'reason': np.random.choice(['Scheduled', 'Pulled', 'Started', 'OOMKilled', 'Completed'])
            }
            operations_data['pod_lifecycle_events'].append(event)
        
        # 리소스 사용률 시뮬레이션 (24시간)
        for hour in range(24):
            operations_data['resource_utilization'][hour] = {
                'cpu_utilization': np.random.normal(65, 15),  # 평균 65%, 표준편차 15%
                'memory_utilization': np.random.normal(70, 12),  # 평균 70%, 표준편차 12%
                'network_io_mbps': np.random.normal(150, 30),  # 평균 150 Mbps
                'disk_io_iops': np.random.normal(500, 100)  # 평균 500 IOPS
            }
        
        # 스케일링 이벤트 시뮬레이션
        for i in range(15):  # 15개 스케일링 이벤트
            scaling_event = {
                'timestamp': datetime.datetime.now() - datetime.timedelta(hours=np.random.randint(1, 24)),
                'deployment': np.random.choice(['model-inference', 'data-preprocessing']),
                'type': np.random.choice(['scale_up', 'scale_down'], p=[0.7, 0.3]),
                'from_replicas': np.random.randint(1, 10),
                'to_replicas': np.random.randint(1, 15),
                'trigger': np.random.choice(['cpu_threshold', 'memory_threshold', 'custom_metric'])
            }
            operations_data['scaling_events'].append(scaling_event)
        
        # 네트워크 메트릭
        operations_data['network_metrics'] = {
            'total_requests_24h': np.random.randint(500000, 2000000),
            'avg_response_time_ms': np.random.uniform(25, 150),
            'error_rate_percent': np.random.uniform(0.1, 2.0),
            'throughput_rps': np.random.uniform(100, 500)
        }
        
        # 요약 통계
        cpu_utilizations = [data['cpu_utilization'] for data in operations_data['resource_utilization'].values()]
        memory_utilizations = [data['memory_utilization'] for data in operations_data['resource_utilization'].values()]
        
        print(f"   📊 파드 이벤트: {len(operations_data['pod_lifecycle_events'])}개")
        print(f"   📈 평균 CPU 사용률: {np.mean(cpu_utilizations):.1f}%")
        print(f"   💾 평균 메모리 사용률: {np.mean(memory_utilizations):.1f}%")
        print(f"   🔄 스케일링 이벤트: {len(operations_data['scaling_events'])}개")
        print(f"   🌐 24시간 총 요청: {operations_data['network_metrics']['total_requests_24h']:,}")
        
        return operations_data
    
    def _visualize_kubernetes_deployment(self, cluster_setup, workload_deployment, operations_simulation):
        """Kubernetes 배포 시각화"""
        plt.figure(figsize=(16, 12))
        
        # 클러스터 리소스 분포
        plt.subplot(2, 3, 1)
        node_pools = cluster_setup['node_pools']
        pool_names = [pool['name'] for pool in node_pools]
        pool_nodes = [pool['node_count'] for pool in node_pools]
        
        plt.pie(pool_nodes, labels=pool_names, autopct='%1.1f%%', startangle=90)
        plt.title('노드 풀 분포')
        
        # 워크로드 상태
        plt.subplot(2, 3, 2)
        workload_names = []
        workload_statuses = []
        status_colors = []
        
        for name, workload in workload_deployment.items():
            workload_names.append(name.replace('-deployment', '').replace('-job', ''))
            status = workload['status']
            workload_statuses.append(status)
            
            if status == 'running':
                status_colors.append('green')
            elif status == 'completed':
                status_colors.append('blue')
            else:
                status_colors.append('red')
        
        plt.bar(workload_names, [1] * len(workload_names), color=status_colors, alpha=0.7)
        plt.title('워크로드 상태')
        plt.ylabel('Status')
        plt.xticks(rotation=45, ha='right')
        
        # 리소스 사용률 시계열
        plt.subplot(2, 3, 3)
        hours = list(operations_simulation['resource_utilization'].keys())
        cpu_utils = [operations_simulation['resource_utilization'][h]['cpu_utilization'] 
                    for h in hours]
        memory_utils = [operations_simulation['resource_utilization'][h]['memory_utilization'] 
                       for h in hours]
        
        plt.plot(hours, cpu_utils, 'b-', label='CPU Utilization', linewidth=2)
        plt.plot(hours, memory_utils, 'r-', label='Memory Utilization', linewidth=2)
        plt.title('24시간 리소스 사용률')
        plt.xlabel('Hour')
        plt.ylabel('Utilization (%)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 파드 이벤트 분포
        plt.subplot(2, 3, 4)
        event_types = [event['event_type'] for event in operations_simulation['pod_lifecycle_events']]
        event_type_counts = {}
        for event_type in event_types:
            event_type_counts[event_type] = event_type_counts.get(event_type, 0) + 1
        
        plt.bar(event_type_counts.keys(), event_type_counts.values(), alpha=0.7)
        plt.title('파드 이벤트 분포')
        plt.ylabel('Count')
        plt.xticks(rotation=45, ha='right')
        
        # 스케일링 이벤트
        plt.subplot(2, 3, 5)
        scale_up_count = sum(1 for event in operations_simulation['scaling_events'] 
                           if event['type'] == 'scale_up')
        scale_down_count = sum(1 for event in operations_simulation['scaling_events'] 
                             if event['type'] == 'scale_down')
        
        plt.pie([scale_up_count, scale_down_count], 
               labels=[f'Scale Up ({scale_up_count})', f'Scale Down ({scale_down_count})'],
               colors=['lightgreen', 'lightcoral'],
               autopct='%1.1f%%')
        plt.title('스케일링 이벤트')
        
        # 네트워크 메트릭
        plt.subplot(2, 3, 6)
        network_metrics = operations_simulation['network_metrics']
        metric_names = ['Requests\n(24h)', 'Avg Response\nTime (ms)', 'Error Rate\n(%)', 'Throughput\n(RPS)']
        metric_values = [
            network_metrics['total_requests_24h'] / 1000000,  # 백만 단위
            network_metrics['avg_response_time_ms'],
            network_metrics['error_rate_percent'],
            network_metrics['throughput_rps']
        ]
        
        # 정규화 (0-1 범위)
        normalized_values = []
        for i, value in enumerate(metric_values):
            if i == 0:  # Requests (백만 단위)
                normalized_values.append(value)
            elif i == 1:  # Response time (ms)
                normalized_values.append(value / 100)
            elif i == 2:  # Error rate (%)
                normalized_values.append(value)
            else:  # Throughput (RPS)
                normalized_values.append(value / 100)
        
        plt.bar(metric_names, normalized_values, alpha=0.7)
        plt.title('네트워크 성능 메트릭')
        plt.ylabel('Normalized Values')
        
        plt.tight_layout()
        plt.show()


class ServerlessMLDeployment:
    """서버리스 ML 배포"""
    
    def __init__(self):
        self.functions = {}
        self.cold_start_metrics = {}
        
    def serverless_demo(self):
        """서버리스 ML 배포 시연"""
        print("\n⚡ 서버리스 ML 배포 시연")
        
        # 서버리스 함수 정의
        serverless_functions = self._define_serverless_functions()
        
        # 콜드 스타트 분석
        cold_start_analysis = self._analyze_cold_start_performance()
        
        # 비용 최적화
        cost_optimization = self._serverless_cost_optimization()
        
        # 이벤트 기반 처리
        event_driven_processing = self._simulate_event_driven_ml()
        
        # 성능 벤치마킹
        performance_benchmark = self._benchmark_serverless_performance()
        
        # 결과 시각화
        self._visualize_serverless_deployment(serverless_functions, cold_start_analysis, performance_benchmark)
        
        return {
            'functions': serverless_functions,
            'cold_start': cold_start_analysis,
            'cost_optimization': cost_optimization,
            'event_driven': event_driven_processing,
            'performance': performance_benchmark
        }
    
    def _define_serverless_functions(self):
        """서버리스 함수 정의"""
        print("📝 서버리스 함수 정의")
        
        functions = {
            'ml-inference-lambda': {
                'runtime': 'python3.9',
                'memory_mb': 1024,
                'timeout_seconds': 30,
                'trigger': 'api_gateway',
                'code_size_mb': 50,
                'dependencies': ['sklearn', 'numpy', 'pandas'],
                'cold_start_time_ms': 500,
                'warm_execution_time_ms': 25,
                'cost_per_invocation': 0.0001,
                'concurrent_executions': 1000
            },
            'data-preprocessing-function': {
                'runtime': 'python3.9',
                'memory_mb': 2048,
                'timeout_seconds': 60,
                'trigger': 's3_event',
                'code_size_mb': 25,
                'dependencies': ['pandas', 'numpy'],
                'cold_start_time_ms': 300,
                'warm_execution_time_ms': 150,
                'cost_per_invocation': 0.0002,
                'concurrent_executions': 500
            },
            'model-training-batch': {
                'runtime': 'python3.9',
                'memory_mb': 10240,  # 10GB
                'timeout_seconds': 900,  # 15분
                'trigger': 'scheduled_event',
                'code_size_mb': 200,
                'dependencies': ['tensorflow', 'scikit-learn', 'pandas', 'numpy'],
                'cold_start_time_ms': 2000,
                'warm_execution_time_ms': 300000,  # 5분
                'cost_per_invocation': 0.01,
                'concurrent_executions': 10
            },
            'feature-extraction-stream': {
                'runtime': 'python3.9',
                'memory_mb': 512,
                'timeout_seconds': 10,
                'trigger': 'kinesis_stream',
                'code_size_mb': 15,
                'dependencies': ['numpy'],
                'cold_start_time_ms': 200,
                'warm_execution_time_ms': 5,
                'cost_per_invocation': 0.00005,
                'concurrent_executions': 2000
            },
            'model-monitoring-alert': {
                'runtime': 'python3.9',
                'memory_mb': 256,
                'timeout_seconds': 30,
                'trigger': 'cloudwatch_alarm',
                'code_size_mb': 10,
                'dependencies': ['boto3'],
                'cold_start_time_ms': 150,
                'warm_execution_time_ms': 100,
                'cost_per_invocation': 0.00003,
                'concurrent_executions': 100
            }
        }
        
        for func_name, func_info in functions.items():
            print(f"   ⚡ {func_name}:")
            print(f"     메모리: {func_info['memory_mb']}MB")
            print(f"     타임아웃: {func_info['timeout_seconds']}초")
            print(f"     트리거: {func_info['trigger']}")
            print(f"     콜드 스타트: {func_info['cold_start_time_ms']}ms")
        
        return functions
    
    def _analyze_cold_start_performance(self):
        """콜드 스타트 성능 분석"""
        print("\n🥶 콜드 스타트 성능 분석")
        
        # 다양한 시나리오에서 콜드 스타트 시뮬레이션
        scenarios = {
            'low_traffic': {'invocations_per_hour': 10, 'cold_start_probability': 0.8},
            'medium_traffic': {'invocations_per_hour': 100, 'cold_start_probability': 0.3},
            'high_traffic': {'invocations_per_hour': 1000, 'cold_start_probability': 0.1},
            'burst_traffic': {'invocations_per_hour': 5000, 'cold_start_probability': 0.4}
        }
        
        analysis_results = {}
        
        for scenario_name, scenario in scenarios.items():
            invocations = scenario['invocations_per_hour']
            cold_prob = scenario['cold_start_probability']
            
            # 각 함수별 콜드 스타트 영향 계산
            function_impacts = {}
            
            for func_name, func_info in self.functions.items():
                cold_start_time = func_info.get('cold_start_time_ms', 500)
                warm_time = func_info.get('warm_execution_time_ms', 50)
                
                # 평균 실행 시간 계산
                avg_execution_time = (cold_prob * cold_start_time + 
                                    (1 - cold_prob) * warm_time)
                
                # 콜드 스타트로 인한 지연 오버헤드
                cold_start_overhead = cold_prob * (cold_start_time - warm_time)
                
                function_impacts[func_name] = {
                    'avg_execution_time_ms': avg_execution_time,
                    'cold_start_overhead_ms': cold_start_overhead,
                    'cold_starts_per_hour': int(invocations * cold_prob),
                    'total_cold_start_time_per_hour': int(invocations * cold_prob * cold_start_time / 1000)  # 초 단위
                }
            
            analysis_results[scenario_name] = {
                'scenario': scenario,
                'function_impacts': function_impacts
            }
        
        # 콜드 스타트 최적화 전략
        optimization_strategies = {
            'provisioned_concurrency': {
                'description': '예약된 동시성으로 콜드 스타트 방지',
                'cost_increase_percent': 25,
                'cold_start_reduction_percent': 90
            },
            'smaller_packages': {
                'description': '패키지 크기 최적화',
                'cost_increase_percent': 0,
                'cold_start_reduction_percent': 30
            },
            'connection_pooling': {
                'description': '연결 풀링 및 재사용',
                'cost_increase_percent': 0,
                'cold_start_reduction_percent': 20
            },
            'warm_up_schedule': {
                'description': '주기적 웜업 호출',
                'cost_increase_percent': 10,
                'cold_start_reduction_percent': 60
            }
        }
        
        print(f"   📊 분석된 시나리오: {len(scenarios)}개")
        for scenario_name in scenarios:
            total_overhead = sum(func['cold_start_overhead_ms'] for func in 
                               analysis_results[scenario_name]['function_impacts'].values())
            print(f"     {scenario_name}: 평균 콜드 스타트 오버헤드 {total_overhead:.1f}ms")
        
        return {
            'scenarios': analysis_results,
            'optimization_strategies': optimization_strategies
        }
    
    def _serverless_cost_optimization(self):
        """서버리스 비용 최적화"""
        print("\n💰 서버리스 비용 최적화")
        
        # 월간 사용량 시나리오
        monthly_usage_scenarios = {
            'startup': {
                'total_invocations': 100000,
                'avg_duration_ms': 200,
                'avg_memory_mb': 512
            },
            'growth': {
                'total_invocations': 1000000,
                'avg_duration_ms': 150,
                'avg_memory_mb': 1024
            },
            'enterprise': {
                'total_invocations': 10000000,
                'avg_duration_ms': 100,
                'avg_memory_mb': 2048
            }
        }
        
        cost_analysis = {}
        
        for scenario_name, usage in monthly_usage_scenarios.items():
            # 서버리스 비용 계산 (AWS Lambda 기준)
            invocations = usage['total_invocations']
            duration_ms = usage['avg_duration_ms']
            memory_mb = usage['avg_memory_mb']
            
            # 요청 비용 (첫 100만 요청 무료)
            free_invocations = min(invocations, 1000000)
            paid_invocations = max(0, invocations - 1000000)
            request_cost = paid_invocations * 0.0000002  # $0.0000002 per request
            
            # 컴퓨팅 비용
            gb_seconds = (memory_mb / 1024) * (duration_ms / 1000) * invocations
            # 첫 400,000 GB-초 무료
            free_gb_seconds = min(gb_seconds, 400000)
            paid_gb_seconds = max(0, gb_seconds - 400000)
            compute_cost = paid_gb_seconds * 0.0000166667  # $0.0000166667 per GB-second
            
            total_serverless_cost = request_cost + compute_cost
            
            # 컨테이너 비용과 비교 (가상적)
            # 24/7 실행되는 컨테이너 인스턴스
            container_monthly_cost = {
                'startup': 50,    # 작은 인스턴스
                'growth': 200,    # 중간 인스턴스
                'enterprise': 800  # 큰 인스턴스
            }[scenario_name]
            
            cost_analysis[scenario_name] = {
                'usage': usage,
                'serverless_cost': total_serverless_cost,
                'container_cost': container_monthly_cost,
                'cost_savings': container_monthly_cost - total_serverless_cost,
                'savings_percentage': ((container_monthly_cost - total_serverless_cost) / 
                                     container_monthly_cost * 100) if container_monthly_cost > 0 else 0
            }
        
        # 비용 최적화 권장사항
        optimization_recommendations = [
            {
                'strategy': '메모리 크기 최적화',
                'description': '실제 필요 메모리에 맞춰 할당',
                'potential_savings_percent': 20
            },
            {
                'strategy': '실행 시간 최적화',
                'description': '코드 최적화로 실행 시간 단축',
                'potential_savings_percent': 15
            },
            {
                'strategy': '배치 처리',
                'description': '여러 작업을 하나의 호출로 묶기',
                'potential_savings_percent': 30
            },
            {
                'strategy': '캐싱 활용',
                'description': '중복 계산 결과 캐싱',
                'potential_savings_percent': 25
            }
        ]
        
        print(f"   📊 비용 분석 시나리오: {len(monthly_usage_scenarios)}개")
        for scenario_name, analysis in cost_analysis.items():
            print(f"     {scenario_name}: 서버리스 ${analysis['serverless_cost']:.2f} vs 컨테이너 ${analysis['container_cost']:.2f}")
            print(f"       비용 절약: ${analysis['cost_savings']:.2f} ({analysis['savings_percentage']:.1f}%)")
        
        return {
            'scenarios': cost_analysis,
            'recommendations': optimization_recommendations
        }
    
    def _simulate_event_driven_ml(self):
        """이벤트 기반 ML 처리 시뮬레이션"""
        print("\n🎯 이벤트 기반 ML 처리 시뮬레이션")
        
        # 이벤트 기반 워크플로우 정의
        event_workflows = {
            'real_time_inference': {
                'trigger': 'api_request',
                'functions': ['feature-extraction-stream', 'ml-inference-lambda'],
                'expected_latency_ms': 50,
                'sla_threshold_ms': 100
            },
            'batch_data_processing': {
                'trigger': 's3_upload',
                'functions': ['data-preprocessing-function', 'feature-extraction-stream', 'model-training-batch'],
                'expected_latency_minutes': 30,
                'sla_threshold_minutes': 60
            },
            'model_monitoring': {
                'trigger': 'metric_threshold',
                'functions': ['model-monitoring-alert'],
                'expected_latency_ms': 200,
                'sla_threshold_ms': 500
            }
        }
        
        # 시뮬레이션 결과
        simulation_results = {}
        
        for workflow_name, workflow in event_workflows.items():
            # 이벤트 발생 시뮬레이션
            num_events = np.random.randint(100, 1000)
            
            event_processing_times = []
            sla_violations = 0
            
            for _ in range(num_events):
                # 각 함수의 실행 시간 시뮬레이션
                total_processing_time = 0
                
                for func_name in workflow['functions']:
                    if func_name in self.functions:
                        func_info = self.functions[func_name]
                        
                        # 콜드 스타트 확률 (낮은 트래픽 가정)
                        is_cold_start = np.random.random() < 0.2
                        
                        if is_cold_start:
                            execution_time = func_info.get('cold_start_time_ms', 500)
                        else:
                            execution_time = func_info.get('warm_execution_time_ms', 50)
                        
                        # 실행 시간 변동성 추가
                        execution_time *= np.random.uniform(0.8, 1.2)
                        total_processing_time += execution_time
                
                event_processing_times.append(total_processing_time)
                
                # SLA 위반 확인
                if 'latency_ms' in workflow['expected_latency_ms']:
                    if total_processing_time > workflow['sla_threshold_ms']:
                        sla_violations += 1
                else:
                    # 분 단위 SLA
                    if total_processing_time > workflow['sla_threshold_minutes'] * 60 * 1000:
                        sla_violations += 1
            
            simulation_results[workflow_name] = {
                'total_events': num_events,
                'avg_processing_time_ms': np.mean(event_processing_times),
                'p95_processing_time_ms': np.percentile(event_processing_times, 95),
                'p99_processing_time_ms': np.percentile(event_processing_times, 99),
                'sla_violations': sla_violations,
                'sla_compliance_rate': (num_events - sla_violations) / num_events * 100
            }
        
        print(f"   📊 시뮬레이션된 워크플로우: {len(event_workflows)}개")
        for workflow_name, results in simulation_results.items():
            print(f"     {workflow_name}: 평균 처리 시간 {results['avg_processing_time_ms']:.1f}ms")
            print(f"       SLA 준수율: {results['sla_compliance_rate']:.1f}%")
        
        return {
            'workflows': event_workflows,
            'simulation_results': simulation_results
        }
    
    def _benchmark_serverless_performance(self):
        """서버리스 성능 벤치마킹"""
        print("\n🏁 서버리스 성능 벤치마킹")
        
        # 다양한 부하 조건에서 성능 테스트
        load_conditions = {
            'low_load': {'concurrent_requests': 10, 'duration_minutes': 5},
            'medium_load': {'concurrent_requests': 100, 'duration_minutes': 10},
            'high_load': {'concurrent_requests': 1000, 'duration_minutes': 15},
            'spike_load': {'concurrent_requests': 5000, 'duration_minutes': 2}
        }
        
        benchmark_results = {}
        
        for condition_name, condition in load_conditions.items():
            concurrent_requests = condition['concurrent_requests']
            duration_minutes = condition['duration_minutes']
            
            # 처리량 계산
            total_requests = concurrent_requests * duration_minutes * 60  # 분당 60회 요청 가정
            
            # 응답 시간 시뮬레이션
            response_times = []
            
            for _ in range(min(1000, total_requests)):  # 최대 1000개 샘플
                # 콜드 스타트 확률 (부하에 따라 달라짐)
                cold_start_prob = {
                    'low_load': 0.5,
                    'medium_load': 0.2,
                    'high_load': 0.1,
                    'spike_load': 0.3  # 스파이크 시 새로운 인스턴스 생성
                }[condition_name]
                
                if np.random.random() < cold_start_prob:
                    response_time = np.random.normal(500, 100)  # 콜드 스타트
                else:
                    response_time = np.random.normal(25, 5)  # 웜 실행
                
                # 부하가 높을 때 추가 지연
                if condition_name == 'high_load':
                    response_time *= 1.2
                elif condition_name == 'spike_load':
                    response_time *= 1.5
                
                response_times.append(max(10, response_time))  # 최소 10ms
            
            # 에러율 시뮬레이션
            error_rate = {
                'low_load': 0.1,
                'medium_load': 0.5,
                'high_load': 1.0,
                'spike_load': 2.0
            }[condition_name]
            
            # 비용 계산
            cost_per_request = 0.0001  # 평균 비용
            total_cost = total_requests * cost_per_request
            
            benchmark_results[condition_name] = {
                'load_condition': condition,
                'total_requests': total_requests,
                'avg_response_time_ms': np.mean(response_times),
                'p95_response_time_ms': np.percentile(response_times, 95),
                'p99_response_time_ms': np.percentile(response_times, 99),
                'error_rate_percent': error_rate,
                'throughput_rps': total_requests / (duration_minutes * 60),
                'total_cost_usd': total_cost
            }
        
        print(f"   📊 벤치마크 조건: {len(load_conditions)}개")
        for condition_name, results in benchmark_results.items():
            print(f"     {condition_name}: {results['throughput_rps']:.1f} RPS, {results['avg_response_time_ms']:.1f}ms")
            print(f"       에러율: {results['error_rate_percent']:.1f}%, 비용: ${results['total_cost_usd']:.4f}")
        
        return benchmark_results
    
    def _visualize_serverless_deployment(self, functions, cold_start_analysis, performance_benchmark):
        """서버리스 배포 결과 시각화"""
        plt.figure(figsize=(16, 12))
        
        # 함수별 메모리 할당
        plt.subplot(2, 3, 1)
        func_names = list(functions.keys())
        memory_allocations = [functions[name]['memory_mb'] for name in func_names]
        
        plt.bar(func_names, memory_allocations, alpha=0.7)
        plt.title('함수별 메모리 할당')
        plt.ylabel('Memory (MB)')
        plt.xticks(rotation=45, ha='right')
        plt.yscale('log')
        
        # 콜드 스타트 vs 웜 실행 시간
        plt.subplot(2, 3, 2)
        cold_start_times = [functions[name]['cold_start_time_ms'] for name in func_names]
        warm_times = [functions[name]['warm_execution_time_ms'] for name in func_names]
        
        x_pos = np.arange(len(func_names))
        width = 0.35
        
        plt.bar(x_pos - width/2, cold_start_times, width, label='Cold Start', alpha=0.7)
        plt.bar(x_pos + width/2, warm_times, width, label='Warm Execution', alpha=0.7)
        
        plt.title('콜드 스타트 vs 웜 실행 시간')
        plt.ylabel('Time (ms)')
        plt.xticks(x_pos, [name.replace('-', '\n') for name in func_names], rotation=45, ha='right')
        plt.legend()
        plt.yscale('log')
        
        # 부하별 응답 시간
        plt.subplot(2, 3, 3)
        if performance_benchmark:
            load_names = list(performance_benchmark.keys())
            avg_response_times = [performance_benchmark[name]['avg_response_time_ms'] 
                                for name in load_names]
            p95_response_times = [performance_benchmark[name]['p95_response_time_ms'] 
                                for name in load_names]
            
            x_pos = np.arange(len(load_names))
            width = 0.35
            
            plt.bar(x_pos - width/2, avg_response_times, width, label='Average', alpha=0.7)
            plt.bar(x_pos + width/2, p95_response_times, width, label='P95', alpha=0.7)
            
            plt.title('부하별 응답 시간')
            plt.ylabel('Response Time (ms)')
            plt.xticks(x_pos, load_names, rotation=45, ha='right')
            plt.legend()
        
        # 에러율 vs 처리량
        plt.subplot(2, 3, 4)
        if performance_benchmark:
            throughputs = [performance_benchmark[name]['throughput_rps'] for name in load_names]
            error_rates = [performance_benchmark[name]['error_rate_percent'] for name in load_names]
            
            plt.scatter(throughputs, error_rates, s=100, alpha=0.7)
            
            for i, name in enumerate(load_names):
                plt.annotate(name, (throughputs[i], error_rates[i]),
                           xytext=(5, 5), textcoords='offset points')
            
            plt.title('처리량 vs 에러율')
            plt.xlabel('Throughput (RPS)')
            plt.ylabel('Error Rate (%)')
            plt.grid(True, alpha=0.3)
        
        # 함수별 비용
        plt.subplot(2, 3, 5)
        costs_per_invocation = [functions[name]['cost_per_invocation'] * 1000 
                               for name in func_names]  # 0.001 단위로 변환
        
        plt.bar(func_names, costs_per_invocation, alpha=0.7, color='green')
        plt.title('함수별 호출당 비용')
        plt.ylabel('Cost per Invocation ($0.001)')
        plt.xticks(rotation=45, ha='right')
        
        # 콜드 스타트 최적화 효과
        plt.subplot(2, 3, 6)
        if 'optimization_strategies' in cold_start_analysis:
            strategies = cold_start_analysis['optimization_strategies']
            strategy_names = list(strategies.keys())
            cold_start_reductions = [strategies[name]['cold_start_reduction_percent'] 
                                   for name in strategy_names]
            cost_increases = [strategies[name]['cost_increase_percent'] 
                            for name in strategy_names]
            
            # 버블 차트 (크기는 비용 증가)
            plt.scatter(cold_start_reductions, range(len(strategy_names)), 
                       s=[c*10 + 50 for c in cost_increases], alpha=0.6)
            
            plt.yticks(range(len(strategy_names)), 
                      [name.replace('_', '\n') for name in strategy_names])
            plt.xlabel('Cold Start Reduction (%)')
            plt.title('최적화 전략 효과\n(버블 크기: 비용 증가)')
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()


def main():
    """메인 실행 함수"""
    print("🏗️ 8주차: 확장 가능한 ML 시스템 시작!")
    print("=" * 60)
    
    # 1. 마이크로서비스 아키텍처
    print("\n1️⃣ 마이크로서비스 아키텍처")
    microservices = MicroservicesArchitecture()
    microservices_results = microservices.microservices_demo()
    
    # 2. 컨테이너 오케스트레이션 (Kubernetes)
    print("\n2️⃣ 컨테이너 오케스트레이션 (Kubernetes)")
    k8s = ContainerOrchestration()
    k8s_results = k8s.kubernetes_demo()
    
    # 3. 서버리스 ML 배포
    print("\n3️⃣ 서버리스 ML 배포")
    serverless = ServerlessMLDeployment()
    serverless_results = serverless.serverless_demo()
    
    print("\n" + "=" * 60)
    print("✅ 8주차 확장 가능한 ML 시스템 완료!")
    
    # 학습 요약
    print("\n📚 학습 내용 요약:")
    print("• 마이크로서비스: 서비스 분해, API 게이트웨이, 서비스 메시")
    print("• Kubernetes: 컨테이너 오케스트레이션, 오토스케일링, 로드밸런싱")
    print("• 서버리스: 이벤트 기반 처리, 콜드 스타트 최적화, 비용 효율성")
    print("• 확장성: 수평/수직 스케일링, 부하 분산, 장애 복구")
    
    # 주요 성과 지표
    print(f"\n📊 주요 성과:")
    
    # 마이크로서비스 통계
    if microservices_results.get('services'):
        total_services = len(microservices_results['services'])
        healthy_services = sum(1 for s in microservices_results['services'].values() 
                             if s['health'] > 0.95)
        print(f"• 마이크로서비스: {healthy_services}/{total_services} 건강한 서비스 ({healthy_services/total_services:.1%})")
    
    # Kubernetes 리소스
    if k8s_results.get('cluster'):
        cluster_resources = k8s_results['cluster']['total_resources']
        print(f"• Kubernetes 클러스터: {cluster_resources['total_nodes']}개 노드, {cluster_resources['cpu_cores']}개 CPU")
    
    # 서버리스 함수
    if serverless_results.get('functions'):
        total_functions = len(serverless_results['functions'])
        avg_cold_start = np.mean([f['cold_start_time_ms'] for f in serverless_results['functions'].values()])
        print(f"• 서버리스: {total_functions}개 함수, 평균 콜드 스타트 {avg_cold_start:.0f}ms")
    
    print("\n🎯 다음 단계:")
    print("• 고급 특성 저장소")
    print("• 특성 파이프라인 및 버전 관리")
    print("• 실시간/배치 특성 계산")


if __name__ == "__main__":
    main()