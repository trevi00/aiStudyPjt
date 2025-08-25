"""
9주차: 고급 특성 저장소 (Advanced Feature Store)

학습 내용:
- 특성 저장소 아키텍처 (Feature Store Architecture)
- 실시간/배치 특성 파이프라인 (Real-time/Batch Feature Pipelines)
- 특성 버전 관리 (Feature Versioning)
- 데이터 품질 모니터링 (Data Quality Monitoring)

실습 과제:
- Feast 기반 특성 저장소
- 스트리밍 특성 계산
- 특성 드리프트 탐지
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
    from feast import FeatureStore, Entity, FeatureView, Field, FileSource
    from feast.types import Float32, Int64, String
    FEAST_AVAILABLE = True
    print("✅ Feast 사용 가능")
except ImportError:
    FEAST_AVAILABLE = False
    print("⚠️ Feast 없음 - 기본 구현으로 대체")

try:
    import redis
    REDIS_AVAILABLE = True
    print("✅ Redis 사용 가능")
except ImportError:
    REDIS_AVAILABLE = False
    print("⚠️ Redis 없음 - 메모리 기반으로 대체")

try:
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import IsolationForest
    from sklearn.metrics import accuracy_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("⚠️ Scikit-learn 없음")

try:
    import apache_beam as beam
    BEAM_AVAILABLE = True
    print("✅ Apache Beam 사용 가능")
except ImportError:
    BEAM_AVAILABLE = False
    print("⚠️ Apache Beam 없음 - 기본 구현으로 대체")


class FeatureStoreArchitecture:
    """
    특성 저장소 아키텍처 구현
    온라인/오프라인 특성 저장 및 서빙
    """
    
    def __init__(self):
        self.online_store = {}  # Redis 대신 메모리 사용
        self.offline_store = {}  # 데이터 웨어하우스 대신 메모리 사용
        self.feature_registry = {}
        self.metadata_store = {}
        
    def feature_store_demo(self):
        """특성 저장소 시연"""
        print("\n🏪 특성 저장소 아키텍처 시연")
        
        # 특성 정의 및 등록
        feature_definitions = self._define_features()
        
        # 온라인/오프라인 저장소 설정
        store_setup = self._setup_feature_stores()
        
        # 배치 특성 수집
        batch_ingestion = self._batch_feature_ingestion()
        
        # 실시간 특성 서빙
        online_serving = self._online_feature_serving()
        
        # 특성 검색 및 발견
        feature_discovery = self._feature_discovery_demo()
        
        # 결과 시각화
        self._visualize_feature_store_architecture(feature_definitions, batch_ingestion, online_serving)
        
        return {
            'feature_definitions': feature_definitions,
            'store_setup': store_setup,
            'batch_ingestion': batch_ingestion,
            'online_serving': online_serving,
            'feature_discovery': feature_discovery
        }
    
    def _define_features(self):
        """특성 정의 및 등록"""
        print("📝 특성 정의 및 등록")
        
        feature_definitions = {
            'user_features': {
                'entity': 'user_id',
                'features': {
                    'age': {'type': 'int64', 'description': '사용자 나이'},
                    'gender': {'type': 'string', 'description': '사용자 성별'},
                    'registration_date': {'type': 'timestamp', 'description': '가입일'},
                    'total_purchases': {'type': 'float32', 'description': '총 구매 금액'},
                    'avg_session_duration': {'type': 'float32', 'description': '평균 세션 시간(분)'},
                    'preferred_category': {'type': 'string', 'description': '선호 카테고리'}
                },
                'source': 'user_profile_table',
                'freshness': '24h',
                'tags': ['user', 'demographics', 'behavior']
            },
            'product_features': {
                'entity': 'product_id',
                'features': {
                    'category': {'type': 'string', 'description': '제품 카테고리'},
                    'price': {'type': 'float32', 'description': '제품 가격'},
                    'rating': {'type': 'float32', 'description': '평균 평점'},
                    'review_count': {'type': 'int64', 'description': '리뷰 수'},
                    'brand': {'type': 'string', 'description': '브랜드'},
                    'in_stock': {'type': 'bool', 'description': '재고 여부'}
                },
                'source': 'product_catalog',
                'freshness': '1h',
                'tags': ['product', 'catalog', 'inventory']
            },
            'interaction_features': {
                'entity': 'user_id',
                'features': {
                    'last_purchase_days': {'type': 'int64', 'description': '마지막 구매 후 경과일'},
                    'total_clicks_7d': {'type': 'int64', 'description': '최근 7일 클릭 수'},
                    'total_views_30d': {'type': 'int64', 'description': '최근 30일 조회 수'},
                    'conversion_rate_30d': {'type': 'float32', 'description': '최근 30일 전환율'},
                    'avg_cart_value': {'type': 'float32', 'description': '평균 장바구니 금액'},
                    'session_count_7d': {'type': 'int64', 'description': '최근 7일 세션 수'}
                },
                'source': 'user_events',
                'freshness': '1h',
                'tags': ['interaction', 'behavioral', 'aggregated']
            },
            'real_time_features': {
                'entity': 'user_id',
                'features': {
                    'current_session_duration': {'type': 'float32', 'description': '현재 세션 시간'},
                    'items_in_cart': {'type': 'int64', 'description': '장바구니 아이템 수'},
                    'current_page_category': {'type': 'string', 'description': '현재 페이지 카테고리'},
                    'time_since_last_click': {'type': 'float32', 'description': '마지막 클릭 후 경과시간(초)'},
                    'device_type': {'type': 'string', 'description': '디바이스 유형'},
                    'location': {'type': 'string', 'description': '현재 위치(도시)'}
                },
                'source': 'streaming_events',
                'freshness': '1m',
                'tags': ['real_time', 'session', 'contextual']
            }
        }
        
        # 특성 메타데이터 저장
        for feature_group_name, feature_group in feature_definitions.items():
            self.feature_registry[feature_group_name] = feature_group
            
            print(f"   📊 {feature_group_name}:")
            print(f"     엔티티: {feature_group['entity']}")
            print(f"     특성 수: {len(feature_group['features'])}개")
            print(f"     신선도: {feature_group['freshness']}")
            print(f"     태그: {', '.join(feature_group['tags'])}")
        
        # 특성 계보 및 의존성 정의
        feature_lineage = self._define_feature_lineage(feature_definitions)
        
        return {
            'definitions': feature_definitions,
            'lineage': feature_lineage
        }
    
    def _define_feature_lineage(self, feature_definitions):
        """특성 계보 및 의존성 정의"""
        lineage = {
            'user_features': {
                'dependencies': ['raw_user_data'],
                'transformations': ['data_cleaning', 'type_conversion'],
                'downstream': ['interaction_features', 'recommendation_model']
            },
            'product_features': {
                'dependencies': ['product_catalog', 'inventory_system'],
                'transformations': ['price_normalization', 'category_encoding'],
                'downstream': ['recommendation_model', 'pricing_model']
            },
            'interaction_features': {
                'dependencies': ['user_features', 'user_events', 'product_features'],
                'transformations': ['temporal_aggregation', 'conversion_calculation'],
                'downstream': ['recommendation_model', 'churn_prediction']
            },
            'real_time_features': {
                'dependencies': ['streaming_events', 'session_data'],
                'transformations': ['streaming_aggregation', 'contextual_enrichment'],
                'downstream': ['real_time_recommendation', 'fraud_detection']
            }
        }
        
        return lineage
    
    def _setup_feature_stores(self):
        """온라인/오프라인 특성 저장소 설정"""
        print("\n🏗️ 특성 저장소 설정")
        
        store_setup = {
            'online_store': {
                'type': 'redis' if REDIS_AVAILABLE else 'memory',
                'config': {
                    'host': 'localhost' if REDIS_AVAILABLE else 'memory',
                    'port': 6379 if REDIS_AVAILABLE else None,
                    'ttl_seconds': 86400,  # 24시간
                    'max_connections': 100
                },
                'features_stored': [],
                'total_keys': 0,
                'memory_usage_mb': 0
            },
            'offline_store': {
                'type': 'parquet' if not FEAST_AVAILABLE else 'bigquery',
                'config': {
                    'path': '/data/feature_store/' if not FEAST_AVAILABLE else 'project.dataset',
                    'partitioning': ['year', 'month', 'day'],
                    'compression': 'snappy'
                },
                'tables': [],
                'total_records': 0,
                'storage_gb': 0
            },
            'registry': {
                'type': 'sql' if not FEAST_AVAILABLE else 'feast_registry',
                'config': {
                    'connection_string': 'sqlite:///feature_registry.db',
                    'table_prefix': 'feast_'
                }
            }
        }
        
        # 온라인 저장소 초기화
        if REDIS_AVAILABLE:
            try:
                self.online_store = redis.Redis(
                    host=store_setup['online_store']['config']['host'],
                    port=store_setup['online_store']['config']['port'],
                    decode_responses=True
                )
                print("   ✅ Redis 온라인 저장소 연결 완료")
            except:
                print("   ⚠️ Redis 연결 실패 - 메모리 저장소 사용")
                self.online_store = {}
        else:
            self.online_store = {}
            print("   💾 메모리 기반 온라인 저장소 사용")
        
        # 오프라인 저장소 초기화 (시뮬레이션)
        self.offline_store = {
            'user_features': pd.DataFrame(),
            'product_features': pd.DataFrame(),
            'interaction_features': pd.DataFrame()
        }
        print("   📊 오프라인 저장소 초기화 완료")
        
        # Feast 설정 (사용 가능한 경우)
        if FEAST_AVAILABLE:
            feast_config = self._setup_feast_store()
            store_setup['feast'] = feast_config
        
        print(f"   🏪 온라인 저장소: {store_setup['online_store']['type']}")
        print(f"   📚 오프라인 저장소: {store_setup['offline_store']['type']}")
        
        return store_setup
    
    def _setup_feast_store(self):
        """Feast 특성 저장소 설정"""
        try:
            # 간단한 Feast 설정 시뮬레이션
            feast_config = {
                'project': 'ml_feature_store',
                'registry': 'data/registry.db',
                'provider': 'local',
                'online_store': {
                    'type': 'sqlite',
                    'path': 'data/online_store.db'
                },
                'offline_store': {
                    'type': 'file',
                    'path': 'data/offline_store'
                }
            }
            
            print("   🍽️ Feast 저장소 설정 완료")
            return feast_config
        
        except Exception as e:
            print(f"   ⚠️ Feast 설정 실패: {e}")
            return None
    
    def _batch_feature_ingestion(self):
        """배치 특성 수집"""
        print("\n📥 배치 특성 수집")
        
        # 샘플 데이터 생성
        sample_data = self._generate_sample_data()
        
        # 배치 처리 파이프라인 시뮬레이션
        batch_jobs = {
            'user_feature_batch': {
                'source': 'user_database',
                'target': 'offline_store.user_features',
                'schedule': 'daily',
                'processing_time_minutes': 45,
                'records_processed': len(sample_data['users']),
                'status': 'completed'
            },
            'product_feature_batch': {
                'source': 'product_catalog',
                'target': 'offline_store.product_features',
                'schedule': 'hourly',
                'processing_time_minutes': 15,
                'records_processed': len(sample_data['products']),
                'status': 'completed'
            },
            'interaction_aggregation': {
                'source': 'event_logs',
                'target': 'offline_store.interaction_features',
                'schedule': 'hourly',
                'processing_time_minutes': 30,
                'records_processed': len(sample_data['interactions']),
                'status': 'completed'
            }
        }
        
        # 오프라인 저장소에 데이터 저장 (시뮬레이션)
        self.offline_store['user_features'] = sample_data['users']
        self.offline_store['product_features'] = sample_data['products']
        self.offline_store['interaction_features'] = sample_data['interactions']
        
        # 배치 처리 메트릭
        total_records = sum(job['records_processed'] for job in batch_jobs.values())
        total_time = sum(job['processing_time_minutes'] for job in batch_jobs.values())
        
        print(f"   📊 배치 작업: {len(batch_jobs)}개 완료")
        print(f"   📝 총 처리 레코드: {total_records:,}개")
        print(f"   ⏱️ 총 처리 시간: {total_time}분")
        
        # 데이터 품질 체크
        quality_metrics = self._check_data_quality(sample_data)
        
        return {
            'batch_jobs': batch_jobs,
            'sample_data': sample_data,
            'quality_metrics': quality_metrics,
            'ingestion_stats': {
                'total_records': total_records,
                'total_time_minutes': total_time,
                'throughput_records_per_minute': total_records / total_time if total_time > 0 else 0
            }
        }
    
    def _generate_sample_data(self):
        """샘플 데이터 생성"""
        np.random.seed(42)
        
        # 사용자 데이터
        n_users = 10000
        users_df = pd.DataFrame({
            'user_id': range(n_users),
            'age': np.random.randint(18, 70, n_users),
            'gender': np.random.choice(['M', 'F'], n_users),
            'registration_date': pd.date_range('2020-01-01', periods=n_users, freq='H'),
            'total_purchases': np.random.exponential(500, n_users),
            'avg_session_duration': np.random.gamma(2, 10, n_users),
            'preferred_category': np.random.choice(['Electronics', 'Clothing', 'Books', 'Home', 'Sports'], n_users)
        })
        
        # 제품 데이터
        n_products = 5000
        products_df = pd.DataFrame({
            'product_id': range(n_products),
            'category': np.random.choice(['Electronics', 'Clothing', 'Books', 'Home', 'Sports'], n_products),
            'price': np.random.gamma(2, 50, n_products),
            'rating': np.random.beta(8, 2, n_products) * 5,
            'review_count': np.random.poisson(50, n_products),
            'brand': np.random.choice([f'Brand_{i}' for i in range(1, 101)], n_products),
            'in_stock': np.random.choice([True, False], n_products, p=[0.8, 0.2])
        })
        
        # 상호작용 데이터
        n_interactions = 50000
        interactions_df = pd.DataFrame({
            'user_id': np.random.randint(0, n_users, n_interactions),
            'last_purchase_days': np.random.exponential(30, n_interactions),
            'total_clicks_7d': np.random.poisson(15, n_interactions),
            'total_views_30d': np.random.poisson(100, n_interactions),
            'conversion_rate_30d': np.random.beta(2, 8, n_interactions),
            'avg_cart_value': np.random.gamma(3, 100, n_interactions),
            'session_count_7d': np.random.poisson(5, n_interactions)
        })
        
        return {
            'users': users_df,
            'products': products_df,
            'interactions': interactions_df
        }
    
    def _check_data_quality(self, sample_data):
        """데이터 품질 체크"""
        quality_metrics = {}
        
        for dataset_name, df in sample_data.items():
            metrics = {
                'completeness': 1 - df.isnull().sum().sum() / (len(df) * len(df.columns)),
                'uniqueness': {},
                'validity': {},
                'consistency': 1.0  # 단순화
            }
            
            # 고유성 체크 (ID 컬럼들)
            for col in df.columns:
                if 'id' in col.lower():
                    metrics['uniqueness'][col] = len(df[col].unique()) / len(df)
            
            # 유효성 체크 (범위, 타입 등)
            for col in df.columns:
                if df[col].dtype in ['int64', 'float64']:
                    # 음수값이 있으면 안되는 컬럼들
                    if col in ['price', 'rating', 'age', 'total_purchases']:
                        metrics['validity'][col] = (df[col] >= 0).mean()
                    else:
                        metrics['validity'][col] = 1.0
                else:
                    metrics['validity'][col] = 1.0
            
            quality_metrics[dataset_name] = metrics
        
        return quality_metrics
    
    def _online_feature_serving(self):
        """온라인 특성 서빙"""
        print("\n⚡ 온라인 특성 서빙")
        
        # 온라인 저장소에 특성 캐싱
        serving_stats = {
            'cache_hit_rate': 0.85,
            'avg_latency_ms': 2.5,
            'p95_latency_ms': 8.0,
            'p99_latency_ms': 15.0,
            'requests_per_second': 5000,
            'errors_per_hour': 12
        }
        
        # 실시간 특성 서빙 시뮬레이션
        serving_simulation = self._simulate_online_serving()
        
        # 특성 서빙 API 엔드포인트
        api_endpoints = {
            '/features/user/{user_id}': {
                'method': 'GET',
                'response_time_ms': 3.2,
                'cache_strategy': 'user_based',
                'ttl_seconds': 300
            },
            '/features/batch': {
                'method': 'POST',
                'response_time_ms': 25.0,
                'max_batch_size': 1000,
                'cache_strategy': 'feature_based'
            },
            '/features/real_time/{user_id}': {
                'method': 'GET',
                'response_time_ms': 1.8,
                'cache_strategy': 'no_cache',
                'includes_streaming': True
            }
        }
        
        print(f"   ⚡ 평균 응답 시간: {serving_stats['avg_latency_ms']}ms")
        print(f"   📈 초당 요청 수: {serving_stats['requests_per_second']:,}")
        print(f"   🎯 캐시 적중률: {serving_stats['cache_hit_rate']:.1%}")
        print(f"   🔌 API 엔드포인트: {len(api_endpoints)}개")
        
        return {
            'serving_stats': serving_stats,
            'api_endpoints': api_endpoints,
            'simulation_results': serving_simulation
        }
    
    def _simulate_online_serving(self):
        """온라인 서빙 시뮬레이션"""
        simulation_results = {
            'requests': [],
            'latencies': [],
            'cache_hits': [],
            'errors': []
        }
        
        # 1000개 요청 시뮬레이션
        for i in range(1000):
            # 요청 타입
            request_type = np.random.choice(['single_user', 'batch', 'real_time'], 
                                          p=[0.6, 0.3, 0.1])
            
            # 캐시 히트/미스
            cache_hit = np.random.random() < 0.85
            
            # 지연시간 계산
            if cache_hit:
                latency = np.random.gamma(2, 1.0)  # 평균 2ms
            else:
                latency = np.random.gamma(5, 2.0)  # 평균 10ms
            
            # 에러 발생
            error = np.random.random() < 0.001  # 0.1% 에러율
            
            simulation_results['requests'].append(request_type)
            simulation_results['latencies'].append(latency)
            simulation_results['cache_hits'].append(cache_hit)
            simulation_results['errors'].append(error)
        
        return simulation_results
    
    def _feature_discovery_demo(self):
        """특성 검색 및 발견"""
        print("\n🔍 특성 검색 및 발견")
        
        # 특성 카탈로그
        feature_catalog = {
            'total_features': sum(len(fg['features']) for fg in self.feature_registry.values()),
            'feature_groups': len(self.feature_registry),
            'entities': list(set(fg['entity'] for fg in self.feature_registry.values())),
            'tags': list(set(tag for fg in self.feature_registry.values() for tag in fg['tags']))
        }
        
        # 특성 추천 시스템
        feature_recommendations = self._generate_feature_recommendations()
        
        # 특성 사용 통계
        usage_stats = {
            'most_used_features': [
                ('total_purchases', 1500),
                ('avg_session_duration', 1200),
                ('conversion_rate_30d', 980),
                ('rating', 850),
                ('price', 720)
            ],
            'least_used_features': [
                ('registration_date', 45),
                ('brand', 78),
                ('device_type', 120)
            ],
            'feature_health_score': 0.87
        }
        
        print(f"   📊 총 특성 수: {feature_catalog['total_features']}개")
        print(f"   🏷️ 엔티티: {', '.join(feature_catalog['entities'])}")
        print(f"   🔖 태그: {', '.join(feature_catalog['tags'])}")
        print(f"   💡 추천 특성: {len(feature_recommendations)}개")
        
        return {
            'catalog': feature_catalog,
            'recommendations': feature_recommendations,
            'usage_stats': usage_stats
        }
    
    def _generate_feature_recommendations(self):
        """특성 추천 생성"""
        recommendations = [
            {
                'feature_name': 'user_lifetime_value',
                'description': '사용자 생애 가치 예측',
                'source_features': ['total_purchases', 'avg_session_duration', 'conversion_rate_30d'],
                'confidence': 0.85,
                'use_cases': ['churn_prediction', 'customer_segmentation']
            },
            {
                'feature_name': 'product_similarity_score',
                'description': '제품 간 유사도 점수',
                'source_features': ['category', 'price', 'rating', 'brand'],
                'confidence': 0.78,
                'use_cases': ['recommendation_system', 'cross_selling']
            },
            {
                'feature_name': 'seasonal_demand_factor',
                'description': '계절별 수요 요인',
                'source_features': ['category', 'registration_date', 'total_clicks_7d'],
                'confidence': 0.72,
                'use_cases': ['inventory_optimization', 'pricing_strategy']
            }
        ]
        
        return recommendations
    
    def _visualize_feature_store_architecture(self, feature_definitions, batch_ingestion, online_serving):
        """특성 저장소 아키텍처 시각화"""
        plt.figure(figsize=(16, 12))
        
        # 특성 그룹별 특성 수
        plt.subplot(2, 3, 1)
        feature_groups = list(feature_definitions['definitions'].keys())
        feature_counts = [len(feature_definitions['definitions'][group]['features']) 
                         for group in feature_groups]
        
        plt.bar(feature_groups, feature_counts, alpha=0.7)
        plt.title('특성 그룹별 특성 수')
        plt.ylabel('Number of Features')
        plt.xticks(rotation=45, ha='right')
        
        # 배치 처리 성능
        plt.subplot(2, 3, 2)
        if batch_ingestion['batch_jobs']:
            job_names = list(batch_ingestion['batch_jobs'].keys())
            processing_times = [batch_ingestion['batch_jobs'][job]['processing_time_minutes'] 
                               for job in job_names]
            
            plt.bar(job_names, processing_times, alpha=0.7, color='orange')
            plt.title('배치 작업 처리 시간')
            plt.ylabel('Processing Time (minutes)')
            plt.xticks(rotation=45, ha='right')
        
        # 온라인 서빙 지연시간 분포
        plt.subplot(2, 3, 3)
        if online_serving['simulation_results']['latencies']:
            latencies = online_serving['simulation_results']['latencies']
            plt.hist(latencies, bins=30, alpha=0.7, color='green')
            plt.axvline(np.mean(latencies), color='red', linestyle='--', 
                       label=f'Mean: {np.mean(latencies):.1f}ms')
            plt.title('온라인 서빙 지연시간 분포')
            plt.xlabel('Latency (ms)')
            plt.ylabel('Frequency')
            plt.legend()
        
        # 데이터 품질 히트맵
        plt.subplot(2, 3, 4)
        if batch_ingestion['quality_metrics']:
            quality_data = []
            dataset_names = []
            
            for dataset_name, metrics in batch_ingestion['quality_metrics'].items():
                dataset_names.append(dataset_name)
                quality_row = [
                    metrics['completeness'],
                    np.mean(list(metrics['uniqueness'].values())) if metrics['uniqueness'] else 1.0,
                    np.mean(list(metrics['validity'].values())) if metrics['validity'] else 1.0,
                    metrics['consistency']
                ]
                quality_data.append(quality_row)
            
            quality_df = pd.DataFrame(quality_data, 
                                    columns=['Completeness', 'Uniqueness', 'Validity', 'Consistency'],
                                    index=dataset_names)
            
            sns.heatmap(quality_df, annot=True, fmt='.2f', cmap='RdYlGn', 
                       vmin=0, vmax=1, cbar_kws={'label': 'Quality Score'})
            plt.title('데이터 품질 메트릭')
        
        # 캐시 성능
        plt.subplot(2, 3, 5)
        if online_serving['simulation_results']['cache_hits']:
            cache_hits = online_serving['simulation_results']['cache_hits']
            hit_rate = np.mean(cache_hits)
            
            plt.pie([hit_rate, 1-hit_rate], 
                   labels=[f'Cache Hit ({hit_rate:.1%})', f'Cache Miss ({1-hit_rate:.1%})'],
                   colors=['lightgreen', 'lightcoral'],
                   autopct='%1.1f%%')
            plt.title('캐시 적중률')
        
        # 특성 타입 분포
        plt.subplot(2, 3, 6)
        type_counts = defaultdict(int)
        
        for feature_group in feature_definitions['definitions'].values():
            for feature_name, feature_info in feature_group['features'].items():
                feature_type = feature_info['type']
                type_counts[feature_type] += 1
        
        plt.pie(type_counts.values(), labels=type_counts.keys(), autopct='%1.1f%%')
        plt.title('특성 타입 분포')
        
        plt.tight_layout()
        plt.show()


class StreamingFeaturePipeline:
    """스트리밍 특성 파이프라인"""
    
    def __init__(self):
        self.streaming_processors = {}
        self.feature_cache = {}
        
    def streaming_pipeline_demo(self):
        """스트리밍 특성 파이프라인 시연"""
        print("\n🌊 스트리밍 특성 파이프라인 시연")
        
        # 실시간 특성 변환
        real_time_transformations = self._setup_real_time_transformations()
        
        # 스트리밍 집계
        streaming_aggregations = self._streaming_aggregation_demo()
        
        # 윈도우 기반 특성
        windowed_features = self._windowed_feature_computation()
        
        # 복합 이벤트 처리
        complex_event_processing = self._complex_event_processing_demo()
        
        # 성능 벤치마킹
        performance_metrics = self._benchmark_streaming_performance()
        
        # 결과 시각화
        self._visualize_streaming_pipeline(streaming_aggregations, windowed_features, performance_metrics)
        
        return {
            'transformations': real_time_transformations,
            'aggregations': streaming_aggregations,
            'windowed_features': windowed_features,
            'complex_events': complex_event_processing,
            'performance': performance_metrics
        }
    
    def _setup_real_time_transformations(self):
        """실시간 특성 변환 설정"""
        print("⚡ 실시간 특성 변환 설정")
        
        transformations = {
            'user_session_enrichment': {
                'input_stream': 'user_events',
                'output_stream': 'enriched_user_events',
                'transformations': [
                    {
                        'name': 'session_duration',
                        'function': 'current_timestamp - session_start',
                        'output_type': 'float32'
                    },
                    {
                        'name': 'pages_per_session',
                        'function': 'count(page_views) by session_id',
                        'output_type': 'int64'
                    },
                    {
                        'name': 'bounce_rate',
                        'function': 'if(pages_per_session == 1, 1.0, 0.0)',
                        'output_type': 'float32'
                    }
                ],
                'processing_latency_ms': 5,
                'throughput_events_per_sec': 10000
            },
            'product_interaction_scoring': {
                'input_stream': 'product_events',
                'output_stream': 'scored_interactions',
                'transformations': [
                    {
                        'name': 'interaction_score',
                        'function': 'view=1, click=3, cart=5, purchase=10',
                        'output_type': 'int64'
                    },
                    {
                        'name': 'time_spent',
                        'function': 'exit_timestamp - enter_timestamp',
                        'output_type': 'float32'
                    },
                    {
                        'name': 'engagement_level',
                        'function': 'interaction_score * log(time_spent + 1)',
                        'output_type': 'float32'
                    }
                ],
                'processing_latency_ms': 8,
                'throughput_events_per_sec': 5000
            },
            'contextual_enrichment': {
                'input_stream': 'raw_events',
                'output_stream': 'contextualized_events',
                'transformations': [
                    {
                        'name': 'device_category',
                        'function': 'categorize_device(user_agent)',
                        'output_type': 'string'
                    },
                    {
                        'name': 'geo_region',
                        'function': 'ip_to_region(ip_address)',
                        'output_type': 'string'
                    },
                    {
                        'name': 'time_of_day_category',
                        'function': 'categorize_time(timestamp)',
                        'output_type': 'string'
                    }
                ],
                'processing_latency_ms': 12,
                'throughput_events_per_sec': 8000
            }
        }
        
        for transform_name, transform_config in transformations.items():
            print(f"   🔄 {transform_name}:")
            print(f"     변환 수: {len(transform_config['transformations'])}개")
            print(f"     지연시간: {transform_config['processing_latency_ms']}ms")
            print(f"     처리량: {transform_config['throughput_events_per_sec']:,} events/sec")
        
        return transformations
    
    def _streaming_aggregation_demo(self):
        """스트리밍 집계 시연"""
        print("\n📊 스트리밍 집계 시연")
        
        # 시간 윈도우별 집계 정의
        aggregation_windows = {
            'sliding_window_5min': {
                'window_type': 'sliding',
                'window_size_minutes': 5,
                'slide_interval_minutes': 1,
                'aggregations': {
                    'total_clicks': 'sum',
                    'unique_users': 'count_distinct',
                    'avg_session_duration': 'avg',
                    'conversion_rate': 'custom_ratio'
                }
            },
            'tumbling_window_1hour': {
                'window_type': 'tumbling',
                'window_size_minutes': 60,
                'aggregations': {
                    'total_revenue': 'sum',
                    'total_orders': 'count',
                    'avg_order_value': 'avg',
                    'top_products': 'top_k(10)'
                }
            },
            'session_window': {
                'window_type': 'session',
                'session_timeout_minutes': 30,
                'aggregations': {
                    'session_length': 'duration',
                    'pages_viewed': 'count',
                    'final_action': 'last',
                    'conversion_funnel': 'sequence_analysis'
                }
            }
        }
        
        # 집계 결과 시뮬레이션
        aggregation_results = {}
        
        for window_name, window_config in aggregation_windows.items():
            # 시뮬레이션된 집계 결과
            n_windows = 100  # 100개 윈도우
            
            results = {
                'window_count': n_windows,
                'avg_processing_time_ms': np.random.gamma(10, 2),
                'max_processing_time_ms': np.random.gamma(20, 3),
                'memory_usage_mb': np.random.gamma(50, 10),
                'output_records_per_window': len(window_config['aggregations']) * np.random.poisson(100)
            }
            
            aggregation_results[window_name] = results
        
        # 상태 저장 집계 (State Store)
        state_store_config = {
            'storage_backend': 'rocksdb',
            'checkpoint_interval_ms': 10000,
            'state_ttl_hours': 24,
            'compaction_strategy': 'size_tiered',
            'memory_budget_mb': 1024
        }
        
        print(f"   🪟 윈도우 타입: {len(aggregation_windows)}종류")
        for window_name, results in aggregation_results.items():
            print(f"     {window_name}: 평균 처리시간 {results['avg_processing_time_ms']:.1f}ms")
        print(f"   💾 상태 저장소: {state_store_config['storage_backend']}")
        
        return {
            'windows': aggregation_windows,
            'results': aggregation_results,
            'state_store': state_store_config
        }
    
    def _windowed_feature_computation(self):
        """윈도우 기반 특성 계산"""
        print("\n🪟 윈도우 기반 특성 계산")
        
        windowed_features = {
            'user_behavior_features': {
                'entity': 'user_id',
                'time_windows': ['1h', '6h', '24h', '7d', '30d'],
                'features': {
                    'click_count': {
                        'aggregation': 'count',
                        'filter': 'event_type = click',
                        'windows': ['1h', '6h', '24h']
                    },
                    'unique_products_viewed': {
                        'aggregation': 'count_distinct',
                        'field': 'product_id',
                        'filter': 'event_type = view',
                        'windows': ['24h', '7d']
                    },
                    'conversion_rate': {
                        'aggregation': 'ratio',
                        'numerator': 'count(event_type = purchase)',
                        'denominator': 'count(event_type = view)',
                        'windows': ['7d', '30d']
                    },
                    'avg_time_between_actions': {
                        'aggregation': 'avg',
                        'field': 'time_diff',
                        'windows': ['1h', '24h']
                    }
                }
            },
            'product_performance_features': {
                'entity': 'product_id',
                'time_windows': ['1h', '4h', '24h'],
                'features': {
                    'view_count': {
                        'aggregation': 'count',
                        'filter': 'event_type = view',
                        'windows': ['1h', '4h', '24h']
                    },
                    'unique_viewers': {
                        'aggregation': 'count_distinct',
                        'field': 'user_id',
                        'windows': ['4h', '24h']
                    },
                    'view_to_purchase_rate': {
                        'aggregation': 'ratio',
                        'numerator': 'count(event_type = purchase)',
                        'denominator': 'count(event_type = view)',
                        'windows': ['24h']
                    }
                }
            },
            'real_time_anomaly_scores': {
                'entity': 'user_id',
                'time_windows': ['5m', '15m', '1h'],
                'features': {
                    'activity_anomaly_score': {
                        'aggregation': 'anomaly_detection',
                        'algorithm': 'isolation_forest',
                        'features': ['click_rate', 'session_duration', 'page_depth'],
                        'windows': ['5m', '15m']
                    },
                    'spending_anomaly_score': {
                        'aggregation': 'z_score',
                        'field': 'purchase_amount',
                        'baseline_window': '7d',
                        'windows': ['1h']
                    }
                }
            }
        }
        
        # 윈도우 특성 계산 성능 시뮬레이션
        computation_metrics = {}
        
        for feature_group_name, feature_group in windowed_features.items():
            total_features = sum(len(feature['windows']) for feature in feature_group['features'].values())
            
            metrics = {
                'total_feature_combinations': total_features,
                'avg_computation_time_ms': np.random.gamma(15, 3),
                'memory_per_window_mb': np.random.gamma(20, 5),
                'update_frequency_sec': 60,  # 1분마다 업데이트
                'accuracy_score': np.random.uniform(0.85, 0.95)
            }
            
            computation_metrics[feature_group_name] = metrics
        
        print(f"   📊 특성 그룹: {len(windowed_features)}개")
        for group_name, metrics in computation_metrics.items():
            print(f"     {group_name}: {metrics['total_feature_combinations']}개 특성 조합")
            print(f"       평균 계산 시간: {metrics['avg_computation_time_ms']:.1f}ms")
        
        return {
            'features': windowed_features,
            'computation_metrics': computation_metrics
        }
    
    def _complex_event_processing_demo(self):
        """복합 이벤트 처리 시연"""
        print("\n🔗 복합 이벤트 처리 시연")
        
        # 복합 이벤트 패턴 정의
        event_patterns = {
            'abandoned_cart_pattern': {
                'pattern': 'ADD_TO_CART -> (!PURCHASE within 30min) -> EXIT_SESSION',
                'window': '30 minutes',
                'action': 'trigger_recovery_email',
                'expected_frequency': 'high',
                'business_value': 'customer_retention'
            },
            'fraud_detection_pattern': {
                'pattern': 'MULTIPLE_FAILED_PAYMENTS -> HIGH_VALUE_PURCHASE -> DIFFERENT_LOCATION',
                'window': '10 minutes',
                'action': 'flag_for_review',
                'expected_frequency': 'low',
                'business_value': 'fraud_prevention'
            },
            'upsell_opportunity_pattern': {
                'pattern': 'VIEW_PRODUCT(category=X) -> ADD_TO_CART -> VIEW_COMPLEMENTARY_PRODUCT',
                'window': '1 hour',
                'action': 'show_bundle_recommendation',
                'expected_frequency': 'medium',
                'business_value': 'revenue_optimization'
            },
            'churn_risk_pattern': {
                'pattern': 'DECREASING_ACTIVITY(7d) -> CUSTOMER_SERVICE_CONTACT -> NO_PURCHASE(14d)',
                'window': '21 days',
                'action': 'proactive_retention_campaign',
                'expected_frequency': 'low',
                'business_value': 'customer_retention'
            }
        }
        
        # 패턴 매칭 결과 시뮬레이션
        pattern_results = {}
        
        for pattern_name, pattern_config in event_patterns.items():
            # 시뮬레이션된 패턴 매칭 통계
            results = {
                'matches_per_hour': np.random.poisson(
                    {'high': 100, 'medium': 30, 'low': 5}[pattern_config['expected_frequency']]
                ),
                'false_positive_rate': np.random.uniform(0.01, 0.05),
                'avg_processing_latency_ms': np.random.gamma(50, 10),
                'action_success_rate': np.random.uniform(0.7, 0.9)
            }
            
            pattern_results[pattern_name] = results
        
        # 상태 기계 및 패턴 엔진
        pattern_engine_config = {
            'engine_type': 'Flink CEP',
            'max_concurrent_patterns': 1000,
            'state_backend': 'filesystem',
            'checkpoint_interval': '5 minutes',
            'pattern_timeout': '1 hour',
            'memory_budget_gb': 4
        }
        
        print(f"   🔍 이벤트 패턴: {len(event_patterns)}개")
        for pattern_name, results in pattern_results.items():
            print(f"     {pattern_name}: {results['matches_per_hour']}회/시간 매칭")
        print(f"   ⚙️ 패턴 엔진: {pattern_engine_config['engine_type']}")
        
        return {
            'patterns': event_patterns,
            'results': pattern_results,
            'engine_config': pattern_engine_config
        }
    
    def _benchmark_streaming_performance(self):
        """스트리밍 성능 벤치마킹"""
        print("\n🏁 스트리밍 성능 벤치마킹")
        
        # 다양한 부하 조건에서 성능 측정
        load_scenarios = {
            'low_load': {
                'events_per_second': 1000,
                'feature_complexity': 'simple',
                'window_count': 10
            },
            'medium_load': {
                'events_per_second': 10000,
                'feature_complexity': 'medium',
                'window_count': 50
            },
            'high_load': {
                'events_per_second': 100000,
                'feature_complexity': 'complex',
                'window_count': 200
            },
            'spike_load': {
                'events_per_second': 500000,
                'feature_complexity': 'simple',
                'window_count': 100
            }
        }
        
        benchmark_results = {}
        
        for scenario_name, scenario in load_scenarios.items():
            # 성능 메트릭 시뮬레이션
            base_latency = {
                'simple': 5, 'medium': 15, 'complex': 50
            }[scenario['feature_complexity']]
            
            # 부하에 따른 지연시간 증가
            load_factor = scenario['events_per_second'] / 1000
            latency = base_latency * (1 + np.log(load_factor) * 0.1)
            
            # 처리량 한계
            max_throughput = 200000  # 초당 최대 20만 이벤트
            actual_throughput = min(scenario['events_per_second'], max_throughput)
            
            results = {
                'scenario': scenario,
                'avg_latency_ms': latency + np.random.normal(0, latency * 0.1),
                'p95_latency_ms': latency * 2.5 + np.random.normal(0, latency * 0.2),
                'p99_latency_ms': latency * 4.0 + np.random.normal(0, latency * 0.3),
                'throughput_events_per_sec': actual_throughput,
                'cpu_utilization_percent': min(95, (actual_throughput / max_throughput) * 100),
                'memory_usage_gb': scenario['window_count'] * 0.1 + np.random.normal(0, 0.05),
                'error_rate_percent': max(0, (actual_throughput / max_throughput - 0.8) * 10)
            }
            
            benchmark_results[scenario_name] = results
        
        print(f"   📊 벤치마크 시나리오: {len(load_scenarios)}개")
        for scenario_name, results in benchmark_results.items():
            print(f"     {scenario_name}: {results['throughput_events_per_sec']:,} events/sec")
            print(f"       평균 지연시간: {results['avg_latency_ms']:.1f}ms")
            print(f"       CPU 사용률: {results['cpu_utilization_percent']:.1f}%")
        
        return benchmark_results
    
    def _visualize_streaming_pipeline(self, aggregations, windowed_features, performance):
        """스트리밍 파이프라인 시각화"""
        plt.figure(figsize=(16, 12))
        
        # 윈도우별 처리 시간
        plt.subplot(2, 3, 1)
        if aggregations['results']:
            window_names = list(aggregations['results'].keys())
            processing_times = [aggregations['results'][name]['avg_processing_time_ms'] 
                               for name in window_names]
            
            plt.bar(window_names, processing_times, alpha=0.7)
            plt.title('윈도우별 평균 처리 시간')
            plt.ylabel('Processing Time (ms)')
            plt.xticks(rotation=45, ha='right')
        
        # 메모리 사용량
        plt.subplot(2, 3, 2)
        if aggregations['results']:
            memory_usage = [aggregations['results'][name]['memory_usage_mb'] 
                           for name in window_names]
            
            plt.bar(window_names, memory_usage, alpha=0.7, color='orange')
            plt.title('윈도우별 메모리 사용량')
            plt.ylabel('Memory Usage (MB)')
            plt.xticks(rotation=45, ha='right')
        
        # 성능 벤치마크 - 처리량 vs 지연시간
        plt.subplot(2, 3, 3)
        if performance:
            throughputs = [results['throughput_events_per_sec'] for results in performance.values()]
            latencies = [results['avg_latency_ms'] for results in performance.values()]
            scenario_names = list(performance.keys())
            
            plt.scatter(throughputs, latencies, s=100, alpha=0.7)
            
            for i, name in enumerate(scenario_names):
                plt.annotate(name, (throughputs[i], latencies[i]),
                           xytext=(5, 5), textcoords='offset points')
            
            plt.title('처리량 vs 지연시간')
            plt.xlabel('Throughput (events/sec)')
            plt.ylabel('Latency (ms)')
            plt.xscale('log')
            plt.grid(True, alpha=0.3)
        
        # 특성 그룹별 계산 메트릭
        plt.subplot(2, 3, 4)
        if windowed_features['computation_metrics']:
            group_names = list(windowed_features['computation_metrics'].keys())
            computation_times = [windowed_features['computation_metrics'][name]['avg_computation_time_ms'] 
                               for name in group_names]
            
            plt.bar(group_names, computation_times, alpha=0.7, color='green')
            plt.title('특성 그룹별 계산 시간')
            plt.ylabel('Computation Time (ms)')
            plt.xticks(rotation=45, ha='right')
        
        # 시스템 리소스 사용률
        plt.subplot(2, 3, 5)
        if performance:
            scenarios = list(performance.keys())
            cpu_usage = [performance[name]['cpu_utilization_percent'] for name in scenarios]
            memory_usage = [performance[name]['memory_usage_gb'] for name in scenarios]
            
            x_pos = np.arange(len(scenarios))
            width = 0.35
            
            plt.bar(x_pos - width/2, cpu_usage, width, label='CPU (%)', alpha=0.7)
            plt.bar(x_pos + width/2, [m * 10 for m in memory_usage], width, 
                   label='Memory (GB x10)', alpha=0.7)
            
            plt.title('시나리오별 리소스 사용률')
            plt.xticks(x_pos, scenarios, rotation=45, ha='right')
            plt.legend()
        
        # 에러율
        plt.subplot(2, 3, 6)
        if performance:
            error_rates = [performance[name]['error_rate_percent'] for name in scenarios]
            colors = ['green' if rate < 1 else 'orange' if rate < 5 else 'red' 
                     for rate in error_rates]
            
            plt.bar(scenarios, error_rates, color=colors, alpha=0.7)
            plt.title('시나리오별 에러율')
            plt.ylabel('Error Rate (%)')
            plt.xticks(rotation=45, ha='right')
        
        plt.tight_layout()
        plt.show()


class FeatureDriftDetection:
    """특성 드리프트 탐지"""
    
    def __init__(self):
        self.drift_detectors = {}
        self.baseline_statistics = {}
        
    def feature_drift_demo(self):
        """특성 드리프트 탐지 시연"""
        print("\n🌊 특성 드리프트 탐지 시연")
        
        # 베이스라인 데이터 생성
        baseline_data = self._generate_baseline_data()
        
        # 드리프트가 있는 데이터 생성
        drifted_data = self._generate_drifted_data()
        
        # 통계적 드리프트 탐지
        statistical_drift = self._statistical_drift_detection(baseline_data, drifted_data)
        
        # 모델 기반 드리프트 탐지
        model_based_drift = self._model_based_drift_detection(baseline_data, drifted_data)
        
        # 다변량 드리프트 탐지
        multivariate_drift = self._multivariate_drift_detection(baseline_data, drifted_data)
        
        # 드리프트 모니터링 시스템
        monitoring_system = self._setup_drift_monitoring()
        
        # 결과 시각화
        self._visualize_drift_detection(baseline_data, drifted_data, statistical_drift)
        
        return {
            'baseline_data': baseline_data,
            'drifted_data': drifted_data,
            'statistical_drift': statistical_drift,
            'model_based_drift': model_based_drift,
            'multivariate_drift': multivariate_drift,
            'monitoring_system': monitoring_system
        }
    
    def _generate_baseline_data(self):
        """베이스라인 데이터 생성"""
        np.random.seed(42)
        n_samples = 10000
        
        baseline_data = pd.DataFrame({
            'user_age': np.random.normal(35, 12, n_samples),
            'session_duration': np.random.exponential(15, n_samples),
            'page_views': np.random.poisson(8, n_samples),
            'cart_value': np.random.gamma(2, 50, n_samples),
            'time_on_site': np.random.lognormal(3, 0.5, n_samples),
            'device_score': np.random.beta(7, 3, n_samples) * 10,
            'engagement_rate': np.random.uniform(0.1, 0.9, n_samples),
            'conversion_flag': np.random.binomial(1, 0.15, n_samples)
        })
        
        # 베이스라인 통계 계산
        self.baseline_statistics = {
            col: {
                'mean': baseline_data[col].mean(),
                'std': baseline_data[col].std(),
                'min': baseline_data[col].min(),
                'max': baseline_data[col].max(),
                'q25': baseline_data[col].quantile(0.25),
                'q50': baseline_data[col].quantile(0.50),
                'q75': baseline_data[col].quantile(0.75)
            }
            for col in baseline_data.columns
        }
        
        return baseline_data
    
    def _generate_drifted_data(self):
        """드리프트가 있는 데이터 생성"""
        np.random.seed(123)  # 다른 시드 사용
        n_samples = 5000
        
        # 다양한 드리프트 패턴 적용
        drifted_data = pd.DataFrame({
            # 평균 이동 드리프트 (나이 증가)
            'user_age': np.random.normal(42, 12, n_samples),
            
            # 분산 증가 드리프트 (세션 시간 변동성 증가)
            'session_duration': np.random.exponential(20, n_samples),
            
            # 분포 변화 드리프트 (페이지 뷰가 이중 모드로 변화)
            'page_views': np.concatenate([
                np.random.poisson(3, n_samples//2),
                np.random.poisson(15, n_samples//2)
            ]),
            
            # 극값 증가 드리프트 (일부 고객의 장바구니 금액 급증)
            'cart_value': np.concatenate([
                np.random.gamma(2, 50, int(n_samples*0.8)),
                np.random.gamma(5, 200, int(n_samples*0.2))
            ]),
            
            # 점진적 드리프트 (사이트 체류 시간 점진적 감소)
            'time_on_site': np.random.lognormal(2.7, 0.6, n_samples),
            
            # 갑작스러운 드리프트 (디바이스 점수 전체적 하락)
            'device_score': np.random.beta(5, 5, n_samples) * 10,
            
            # 계절적 드리프트 (참여율 주기적 변화)
            'engagement_rate': np.random.uniform(0.3, 0.7, n_samples),
            
            # 개념 드리프트 (전환율 패턴 변화)
            'conversion_flag': np.random.binomial(1, 0.08, n_samples)
        })
        
        return drifted_data
    
    def _statistical_drift_detection(self, baseline_data, current_data):
        """통계적 드리프트 탐지"""
        print("📊 통계적 드리프트 탐지")
        
        drift_results = {}
        
        for column in baseline_data.columns:
            baseline_values = baseline_data[column].dropna()
            current_values = current_data[column].dropna()
            
            # Kolmogorov-Smirnov 테스트
            from scipy import stats
            ks_statistic, ks_p_value = stats.ks_2samp(baseline_values, current_values)
            
            # Mann-Whitney U 테스트 (중앙값 차이)
            mw_statistic, mw_p_value = stats.mannwhitneyu(baseline_values, current_values, 
                                                          alternative='two-sided')
            
            # Population Stability Index (PSI)
            psi_score = self._calculate_psi(baseline_values, current_values)
            
            # 통계적 요약
            baseline_stats = self.baseline_statistics[column]
            current_stats = {
                'mean': current_values.mean(),
                'std': current_values.std(),
                'min': current_values.min(),
                'max': current_values.max()
            }
            
            # 드리프트 판정
            drift_detected = (
                ks_p_value < 0.05 or  # KS 테스트 유의
                psi_score > 0.25 or   # PSI 임계값 초과
                abs(current_stats['mean'] - baseline_stats['mean']) > 2 * baseline_stats['std']
            )
            
            drift_results[column] = {
                'drift_detected': drift_detected,
                'ks_statistic': ks_statistic,
                'ks_p_value': ks_p_value,
                'psi_score': psi_score,
                'mean_shift': current_stats['mean'] - baseline_stats['mean'],
                'std_ratio': current_stats['std'] / baseline_stats['std'],
                'baseline_stats': baseline_stats,
                'current_stats': current_stats
            }
        
        # 요약 통계
        drift_count = sum(1 for result in drift_results.values() if result['drift_detected'])
        avg_psi = np.mean([result['psi_score'] for result in drift_results.values()])
        
        print(f"   🚨 드리프트 탐지된 특성: {drift_count}/{len(drift_results)}개")
        print(f"   📈 평균 PSI 점수: {avg_psi:.3f}")
        
        return drift_results
    
    def _calculate_psi(self, baseline, current, bins=10):
        """Population Stability Index 계산"""
        # 베이스라인 데이터 기준으로 bin 경계 설정
        bin_edges = np.percentile(baseline, np.linspace(0, 100, bins+1))
        
        # 각 bin에서의 비율 계산
        baseline_counts, _ = np.histogram(baseline, bins=bin_edges)
        current_counts, _ = np.histogram(current, bins=bin_edges)
        
        # 비율 계산 (0으로 나누기 방지)
        baseline_pct = baseline_counts / len(baseline)
        current_pct = current_counts / len(current)
        
        # PSI 계산
        psi = 0
        for i in range(len(baseline_pct)):
            if baseline_pct[i] > 0 and current_pct[i] > 0:
                psi += (current_pct[i] - baseline_pct[i]) * np.log(current_pct[i] / baseline_pct[i])
            elif current_pct[i] > 0:  # baseline이 0인 경우
                psi += current_pct[i] * np.log(current_pct[i] / 0.001)  # 작은 값으로 대체
        
        return psi
    
    def _model_based_drift_detection(self, baseline_data, current_data):
        """모델 기반 드리프트 탐지"""
        print("🤖 모델 기반 드리프트 탐지")
        
        # 도메인 분류기 (Domain Classifier) 접근법
        # 베이스라인과 현재 데이터를 구분하는 모델 훈련
        
        # 레이블 생성 (0: 베이스라인, 1: 현재)
        X_combined = np.vstack([
            baseline_data.select_dtypes(include=[np.number]).values,
            current_data.select_dtypes(include=[np.number]).values
        ])
        y_combined = np.hstack([
            np.zeros(len(baseline_data)),
            np.ones(len(current_data))
        ])
        
        # 모델 훈련
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import cross_val_score
        
        domain_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        
        # 교차 검증으로 성능 평가
        cv_scores = cross_val_score(domain_classifier, X_combined, y_combined, cv=5)
        avg_accuracy = np.mean(cv_scores)
        
        # 특성 중요도 분석
        domain_classifier.fit(X_combined, y_combined)
        feature_importances = domain_classifier.feature_importances_
        feature_names = baseline_data.select_dtypes(include=[np.number]).columns
        
        # 드리프트 스코어 (모델이 구분을 잘 할수록 드리프트 존재)
        drift_score = (avg_accuracy - 0.5) * 2  # 0.5에서 1.0 범위로 정규화
        
        model_based_results = {
            'drift_score': drift_score,
            'model_accuracy': avg_accuracy,
            'drift_detected': avg_accuracy > 0.7,  # 70% 이상이면 드리프트 존재
            'feature_importances': dict(zip(feature_names, feature_importances)),
            'most_important_features': [
                feature_names[i] for i in np.argsort(feature_importances)[-3:][::-1]
            ]
        }
        
        print(f"   🎯 도메인 분류기 정확도: {avg_accuracy:.3f}")
        print(f"   🚨 드리프트 점수: {drift_score:.3f}")
        print(f"   🔍 주요 드리프트 특성: {', '.join(model_based_results['most_important_features'])}")
        
        return model_based_results
    
    def _multivariate_drift_detection(self, baseline_data, current_data):
        """다변량 드리프트 탐지"""
        print("🔀 다변량 드리프트 탐지")
        
        # 수치형 데이터만 선택
        baseline_numeric = baseline_data.select_dtypes(include=[np.number])
        current_numeric = current_data.select_dtypes(include=[np.number])
        
        # Maximum Mean Discrepancy (MMD) 계산
        mmd_score = self._calculate_mmd(baseline_numeric.values, current_numeric.values)
        
        # Energy Distance 계산
        energy_distance = self._calculate_energy_distance(baseline_numeric.values, 
                                                        current_numeric.values)
        
        # 주성분 분석 기반 드리프트 탐지
        pca_drift = self._pca_based_drift_detection(baseline_numeric, current_numeric)
        
        multivariate_results = {
            'mmd_score': mmd_score,
            'energy_distance': energy_distance,
            'pca_drift': pca_drift,
            'drift_detected': mmd_score > 0.1 or energy_distance > 0.5,
            'drift_magnitude': 'high' if mmd_score > 0.2 else 'medium' if mmd_score > 0.1 else 'low'
        }
        
        print(f"   📏 MMD 점수: {mmd_score:.4f}")
        print(f"   ⚡ Energy Distance: {energy_distance:.4f}")
        print(f"   📊 PCA 드리프트: {pca_drift['total_drift']:.4f}")
        
        return multivariate_results
    
    def _calculate_mmd(self, X, Y, gamma=1.0):
        """Maximum Mean Discrepancy 계산"""
        def gaussian_kernel(x, y, gamma):
            return np.exp(-gamma * np.linalg.norm(x - y) ** 2)
        
        n, m = len(X), len(Y)
        
        # 샘플링으로 계산 속도 향상
        n_sample = min(1000, n, m)
        X_sample = X[np.random.choice(n, n_sample, replace=False)]
        Y_sample = Y[np.random.choice(m, n_sample, replace=False)]
        
        # XX 항
        xx = 0
        for i in range(n_sample):
            for j in range(n_sample):
                if i != j:
                    xx += gaussian_kernel(X_sample[i], X_sample[j], gamma)
        xx /= (n_sample * (n_sample - 1))
        
        # YY 항
        yy = 0
        for i in range(n_sample):
            for j in range(n_sample):
                if i != j:
                    yy += gaussian_kernel(Y_sample[i], Y_sample[j], gamma)
        yy /= (n_sample * (n_sample - 1))
        
        # XY 항
        xy = 0
        for i in range(n_sample):
            for j in range(n_sample):
                xy += gaussian_kernel(X_sample[i], Y_sample[j], gamma)
        xy /= (n_sample * n_sample)
        
        mmd = xx + yy - 2 * xy
        return max(0, mmd)  # 음수 방지
    
    def _calculate_energy_distance(self, X, Y):
        """Energy Distance 계산"""
        n, m = len(X), len(Y)
        
        # 샘플링
        n_sample = min(500, n, m)
        X_sample = X[np.random.choice(n, n_sample, replace=False)]
        Y_sample = Y[np.random.choice(m, n_sample, replace=False)]
        
        # E[||X - Y||]
        xy_dist = 0
        for x in X_sample:
            for y in Y_sample:
                xy_dist += np.linalg.norm(x - y)
        xy_dist /= (n_sample * n_sample)
        
        # E[||X - X'||]
        xx_dist = 0
        for i in range(n_sample):
            for j in range(n_sample):
                if i != j:
                    xx_dist += np.linalg.norm(X_sample[i] - X_sample[j])
        xx_dist /= (n_sample * (n_sample - 1))
        
        # E[||Y - Y'||]
        yy_dist = 0
        for i in range(n_sample):
            for j in range(n_sample):
                if i != j:
                    yy_dist += np.linalg.norm(Y_sample[i] - Y_sample[j])
        yy_dist /= (n_sample * (n_sample - 1))
        
        energy_distance = 2 * xy_dist - xx_dist - yy_dist
        return energy_distance
    
    def _pca_based_drift_detection(self, baseline_data, current_data):
        """PCA 기반 드리프트 탐지"""
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        
        # 데이터 정규화
        scaler = StandardScaler()
        baseline_scaled = scaler.fit_transform(baseline_data)
        current_scaled = scaler.transform(current_data)
        
        # PCA 적용
        pca = PCA(n_components=min(5, baseline_data.shape[1]))
        baseline_pca = pca.fit_transform(baseline_scaled)
        current_pca = pca.transform(current_scaled)
        
        # 각 주성분별 분포 비교
        pc_drifts = []
        for i in range(pca.n_components_):
            pc_baseline = baseline_pca[:, i]
            pc_current = current_pca[:, i]
            
            # KL divergence 근사
            try:
                from scipy import stats
                ks_stat, _ = stats.ks_2samp(pc_baseline, pc_current)
                pc_drifts.append(ks_stat)
            except:
                # 평균과 분산 차이로 근사
                mean_diff = abs(np.mean(pc_current) - np.mean(pc_baseline))
                std_diff = abs(np.std(pc_current) - np.std(pc_baseline))
                pc_drifts.append(mean_diff + std_diff)
        
        pca_results = {
            'principal_component_drifts': pc_drifts,
            'total_drift': np.mean(pc_drifts),
            'max_drift_component': np.argmax(pc_drifts),
            'explained_variance_ratio': pca.explained_variance_ratio_.tolist()
        }
        
        return pca_results
    
    def _setup_drift_monitoring(self):
        """드리프트 모니터링 시스템 설정"""
        print("\n🔍 드리프트 모니터링 시스템 설정")
        
        monitoring_config = {
            'detection_methods': [
                'statistical_tests',
                'domain_classifier',
                'multivariate_analysis',
                'model_performance_monitoring'
            ],
            'monitoring_schedule': {
                'real_time_features': '5 minutes',
                'batch_features': '1 hour',
                'aggregated_features': '1 day',
                'model_performance': '6 hours'
            },
            'alert_thresholds': {
                'psi_score': 0.25,
                'model_accuracy_drop': 0.05,
                'feature_importance_change': 0.1,
                'data_volume_change': 0.3
            },
            'notification_channels': [
                'email',
                'slack',
                'pagerduty',
                'dashboard'
            ],
            'remediation_actions': {
                'retrain_model': 'automatic',
                'feature_engineering': 'manual_review',
                'data_pipeline_check': 'automatic',
                'stakeholder_notification': 'automatic'
            }
        }
        
        # 모니터링 대시보드 메트릭
        dashboard_metrics = {
            'drift_alerts_24h': np.random.randint(0, 5),
            'features_monitored': 25,
            'avg_detection_time_minutes': 8.5,
            'false_positive_rate': 0.03,
            'model_performance_impact': 0.02
        }
        
        print(f"   📊 모니터링 방법: {len(monitoring_config['detection_methods'])}가지")
        print(f"   ⏰ 실시간 모니터링 주기: {monitoring_config['monitoring_schedule']['real_time_features']}")
        print(f"   🚨 24시간 드리프트 알람: {dashboard_metrics['drift_alerts_24h']}건")
        print(f"   🎯 평균 탐지 시간: {dashboard_metrics['avg_detection_time_minutes']}분")
        
        return {
            'config': monitoring_config,
            'dashboard_metrics': dashboard_metrics
        }
    
    def _visualize_drift_detection(self, baseline_data, drifted_data, statistical_drift):
        """드리프트 탐지 결과 시각화"""
        plt.figure(figsize=(16, 12))
        
        # 특성별 PSI 점수
        plt.subplot(2, 3, 1)
        features = list(statistical_drift.keys())
        psi_scores = [statistical_drift[f]['psi_score'] for f in features]
        colors = ['red' if statistical_drift[f]['drift_detected'] else 'blue' for f in features]
        
        plt.bar(features, psi_scores, color=colors, alpha=0.7)
        plt.axhline(y=0.25, color='red', linestyle='--', alpha=0.5, label='Alert Threshold')
        plt.title('특성별 PSI 점수')
        plt.ylabel('PSI Score')
        plt.xticks(rotation=45, ha='right')
        plt.legend()
        
        # 평균 변화량
        plt.subplot(2, 3, 2)
        mean_shifts = [statistical_drift[f]['mean_shift'] for f in features]
        plt.bar(features, mean_shifts, alpha=0.7, color='orange')
        plt.title('특성별 평균 변화량')
        plt.ylabel('Mean Shift')
        plt.xticks(rotation=45, ha='right')
        plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        
        # 분산 비율 변화
        plt.subplot(2, 3, 3)
        std_ratios = [statistical_drift[f]['std_ratio'] for f in features]
        plt.bar(features, std_ratios, alpha=0.7, color='green')
        plt.axhline(y=1, color='red', linestyle='--', alpha=0.5, label='No Change')
        plt.title('특성별 분산 비율')
        plt.ylabel('Std Ratio (Current/Baseline)')
        plt.xticks(rotation=45, ha='right')
        plt.legend()
        
        # 몇 가지 특성의 분포 비교 (예: 처음 3개)
        for i, feature in enumerate(features[:3]):
            plt.subplot(2, 3, 4 + i)
            
            baseline_values = baseline_data[feature].dropna()
            current_values = drifted_data[feature].dropna()
            
            plt.hist(baseline_values, bins=30, alpha=0.6, label='Baseline', density=True)
            plt.hist(current_values, bins=30, alpha=0.6, label='Current', density=True)
            
            is_drifted = statistical_drift[feature]['drift_detected']
            plt.title(f'{feature} 분포\n{"(드리프트 감지됨)" if is_drifted else "(정상)"}')
            plt.legend()
        
        plt.tight_layout()
        plt.show()


def main():
    """메인 실행 함수"""
    print("🏪 9주차: 고급 특성 저장소 시작!")
    print("=" * 60)
    
    # 1. 특성 저장소 아키텍처
    print("\n1️⃣ 특성 저장소 아키텍처")
    feature_store = FeatureStoreArchitecture()
    store_results = feature_store.feature_store_demo()
    
    # 2. 스트리밍 특성 파이프라인
    print("\n2️⃣ 스트리밍 특성 파이프라인")
    streaming_pipeline = StreamingFeaturePipeline()
    streaming_results = streaming_pipeline.streaming_pipeline_demo()
    
    # 3. 특성 드리프트 탐지
    print("\n3️⃣ 특성 드리프트 탐지")
    drift_detection = FeatureDriftDetection()
    drift_results = drift_detection.feature_drift_demo()
    
    print("\n" + "=" * 60)
    print("✅ 9주차 고급 특성 저장소 완료!")
    
    # 학습 요약
    print("\n📚 학습 내용 요약:")
    print("• 특성 저장소: 온라인/오프라인 저장, 메타데이터 관리, 특성 서빙")
    print("• 스트리밍 파이프라인: 실시간 변환, 윈도우 집계, 복합 이벤트 처리")
    print("• 드리프트 탐지: 통계적 테스트, 모델 기반 탐지, 다변량 분석")
    print("• 데이터 품질: 완전성, 유효성, 일관성 모니터링")
    
    # 주요 성과 지표
    print(f"\n📊 주요 성과:")
    
    # 특성 저장소 통계
    if store_results.get('feature_definitions'):
        total_features = sum(len(fg['definitions']['features']) 
                           for fg in [store_results['feature_definitions']] 
                           for fg in fg['definitions'].values())
        print(f"• 등록된 특성: {total_features}개")
    
    # 스트리밍 성능
    if streaming_results.get('performance'):
        avg_latency = np.mean([results['avg_latency_ms'] 
                              for results in streaming_results['performance'].values()])
        print(f"• 평균 스트리밍 지연시간: {avg_latency:.1f}ms")
    
    # 드리프트 탐지 통계
    if drift_results.get('statistical_drift'):
        drift_count = sum(1 for result in drift_results['statistical_drift'].values() 
                         if result['drift_detected'])
        total_features = len(drift_results['statistical_drift'])
        print(f"• 드리프트 탐지: {drift_count}/{total_features}개 특성에서 감지")
    
    print("\n🎯 다음 단계:")
    print("• 모델 거버넌스와 규제 준수")
    print("• 알고리즘 감사 및 공정성 평가")
    print("• AI 윤리 및 편향 탐지")


if __name__ == "__main__":
    main()