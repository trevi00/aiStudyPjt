"""
10주차: 모델 거버넌스와 규제 준수 (Model Governance and Regulatory Compliance)

학습 내용:
- 모델 위험 관리 (Model Risk Management)
- 알고리즘 감사 (Algorithm Auditing)
- GDPR과 AI 윤리 (GDPR and AI Ethics)
- 편향 탐지와 공정성 (Bias Detection and Fairness)

실습 과제:
- 모델 거버넌스 프레임워크
- 규제 요구사항 자동 검증
- 공정성 제약 하의 최적화
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import time
import datetime
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# 선택적 의존성 처리
try:
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("⚠️ Scikit-learn 없음")

try:
    from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference
    from fairlearn.reductions import ExponentiatedGradient, DemographicParity, EqualizedOdds
    FAIRLEARN_AVAILABLE = True
    print("✅ Fairlearn 사용 가능")
except ImportError:
    FAIRLEARN_AVAILABLE = False
    print("⚠️ Fairlearn 없음 - 기본 구현으로 대체")

try:
    import shap
    SHAP_AVAILABLE = True
    print("✅ SHAP 사용 가능")
except ImportError:
    SHAP_AVAILABLE = False
    print("⚠️ SHAP 없음 - 기본 구현으로 대체")


class ModelRiskManagement:
    """
    모델 위험 관리 시스템
    모델의 위험 요소 식별, 평가, 완화 전략 수립
    """
    
    def __init__(self):
        self.risk_registry = {}
        self.risk_assessments = {}
        self.mitigation_strategies = {}
        
    def model_risk_demo(self):
        """모델 위험 관리 시연"""
        print("\n⚠️ 모델 위험 관리 시연")
        
        # 위험 요소 식별
        risk_identification = self._identify_model_risks()
        
        # 위험 평가 및 분석
        risk_assessment = self._assess_model_risks()
        
        # 완화 전략 수립
        mitigation_strategies = self._develop_mitigation_strategies()
        
        # 위험 모니터링 시스템
        monitoring_system = self._setup_risk_monitoring()
        
        # 규제 준수 체크리스트
        compliance_checklist = self._regulatory_compliance_check()
        
        # 결과 시각화
        self._visualize_risk_management(risk_assessment, mitigation_strategies, compliance_checklist)
        
        return {
            'risk_identification': risk_identification,
            'risk_assessment': risk_assessment,
            'mitigation_strategies': mitigation_strategies,
            'monitoring_system': monitoring_system,
            'compliance_checklist': compliance_checklist
        }
    
    def _identify_model_risks(self):
        """모델 위험 요소 식별"""
        print("🔍 모델 위험 요소 식별")
        
        risk_categories = {
            'data_risks': {
                'data_quality_issues': {
                    'description': '훈련 데이터의 품질 문제',
                    'examples': ['누락값', '이상치', '라벨링 오류', '중복 데이터'],
                    'likelihood': 'medium',
                    'impact': 'high',
                    'detection_methods': ['통계적 검정', '데이터 프로파일링', '이상치 탐지']
                },
                'data_drift': {
                    'description': '시간에 따른 데이터 분포 변화',
                    'examples': ['개념 드리프트', '공변량 드리프트', '사전 확률 드리프트'],
                    'likelihood': 'high',
                    'impact': 'high',
                    'detection_methods': ['PSI', 'KL divergence', '통계적 테스트']
                },
                'sampling_bias': {
                    'description': '대표성 없는 샘플링으로 인한 편향',
                    'examples': ['선택 편향', '생존자 편향', '확증 편향'],
                    'likelihood': 'medium',
                    'impact': 'high',
                    'detection_methods': ['인구통계학적 분석', '비교 분석']
                }
            },
            'model_risks': {
                'overfitting': {
                    'description': '훈련 데이터에 과적합',
                    'examples': ['높은 분산', '일반화 성능 저하'],
                    'likelihood': 'high',
                    'impact': 'medium',
                    'detection_methods': ['교차검증', '홀드아웃 테스트', '학습곡선 분석']
                },
                'underfitting': {
                    'description': '모델 복잡도 부족',
                    'examples': ['높은 편향', '낮은 훈련 성능'],
                    'likelihood': 'medium',
                    'impact': 'medium',
                    'detection_methods': ['학습곡선 분석', '잔차 분석']
                },
                'model_complexity': {
                    'description': '불필요하게 복잡한 모델',
                    'examples': ['해석 불가능성', '유지보수 어려움'],
                    'likelihood': 'medium',
                    'impact': 'medium',
                    'detection_methods': ['복잡도 메트릭', '해석가능성 분석']
                }
            },
            'operational_risks': {
                'deployment_failures': {
                    'description': '배포 과정에서의 실패',
                    'examples': ['환경 차이', '의존성 문제', '버전 충돌'],
                    'likelihood': 'medium',
                    'impact': 'high',
                    'detection_methods': ['자동화된 테스트', 'CI/CD 파이프라인']
                },
                'performance_degradation': {
                    'description': '운영 중 성능 저하',
                    'examples': ['지연시간 증가', '정확도 하락', '리소스 부족'],
                    'likelihood': 'high',
                    'impact': 'high',
                    'detection_methods': ['성능 모니터링', 'SLA 추적']
                },
                'scalability_issues': {
                    'description': '확장성 문제',
                    'examples': ['트래픽 급증 대응 실패', '리소스 한계'],
                    'likelihood': 'medium',
                    'impact': 'high',
                    'detection_methods': ['부하 테스트', '용량 계획']
                }
            },
            'ethical_risks': {
                'algorithmic_bias': {
                    'description': '알고리즘적 편향',
                    'examples': ['성별 편향', '인종 편향', '나이 편향'],
                    'likelihood': 'high',
                    'impact': 'critical',
                    'detection_methods': ['공정성 메트릭', '그룹별 성능 분석']
                },
                'privacy_violations': {
                    'description': '개인정보 침해',
                    'examples': ['데이터 누출', '재식별 가능성'],
                    'likelihood': 'medium',
                    'impact': 'critical',
                    'detection_methods': ['개인정보 영향평가', '익명화 검증']
                },
                'discriminatory_outcomes': {
                    'description': '차별적 결과 생성',
                    'examples': ['불공정한 대출 승인', '편향된 채용 결정'],
                    'likelihood': 'medium',
                    'impact': 'critical',
                    'detection_methods': ['결과 분석', '감사 추적']
                }
            },
            'regulatory_risks': {
                'compliance_violations': {
                    'description': '규제 준수 위반',
                    'examples': ['GDPR 위반', 'CCPA 위반', '금융 규제 위반'],
                    'likelihood': 'medium',
                    'impact': 'critical',
                    'detection_methods': ['준수 체크리스트', '법적 검토']
                },
                'explainability_requirements': {
                    'description': '설명 가능성 요구사항 미충족',
                    'examples': ['블랙박스 모델 사용', '결정 근거 제공 불가'],
                    'likelihood': 'high',
                    'impact': 'high',
                    'detection_methods': ['설명가능성 평가', 'XAI 도구']
                }
            }
        }
        
        # 위험 요소 통계
        total_risks = sum(len(category) for category in risk_categories.values())
        critical_risks = sum(
            1 for category in risk_categories.values()
            for risk in category.values()
            if risk['impact'] == 'critical'
        )
        high_likelihood_risks = sum(
            1 for category in risk_categories.values()
            for risk in category.values()
            if risk['likelihood'] == 'high'
        )
        
        print(f"   📊 총 위험 요소: {total_risks}개")
        print(f"   🚨 치명적 위험: {critical_risks}개")
        print(f"   ⚡ 고위험 확률: {high_likelihood_risks}개")
        
        self.risk_registry = risk_categories
        
        return {
            'risk_categories': risk_categories,
            'statistics': {
                'total_risks': total_risks,
                'critical_risks': critical_risks,
                'high_likelihood_risks': high_likelihood_risks
            }
        }
    
    def _assess_model_risks(self):
        """모델 위험 평가 및 분석"""
        print("\n📊 모델 위험 평가 및 분석")
        
        # 위험 평가 매트릭스
        likelihood_scores = {'low': 1, 'medium': 2, 'high': 3}
        impact_scores = {'low': 1, 'medium': 2, 'high': 3, 'critical': 4}
        
        risk_assessments = {}
        
        for category_name, category in self.risk_registry.items():
            category_assessments = {}
            
            for risk_name, risk_info in category.items():
                likelihood = likelihood_scores[risk_info['likelihood']]
                impact = impact_scores[risk_info['impact']]
                risk_score = likelihood * impact
                
                # 위험 등급 분류
                if risk_score >= 9:
                    risk_level = 'critical'
                elif risk_score >= 6:
                    risk_level = 'high'
                elif risk_score >= 4:
                    risk_level = 'medium'
                else:
                    risk_level = 'low'
                
                # 완화 우선순위
                priority = self._calculate_mitigation_priority(risk_score, category_name)
                
                assessment = {
                    'risk_score': risk_score,
                    'risk_level': risk_level,
                    'likelihood': risk_info['likelihood'],
                    'impact': risk_info['impact'],
                    'priority': priority,
                    'estimated_cost': self._estimate_risk_cost(risk_level),
                    'time_to_impact': self._estimate_time_to_impact(risk_name),
                    'affected_stakeholders': self._identify_affected_stakeholders(category_name)
                }
                
                category_assessments[risk_name] = assessment
            
            risk_assessments[category_name] = category_assessments
        
        # 전체 위험 프로필 계산
        all_scores = []
        for category in risk_assessments.values():
            all_scores.extend([assessment['risk_score'] for assessment in category.values()])
        
        risk_profile = {
            'total_risk_score': sum(all_scores),
            'average_risk_score': np.mean(all_scores),
            'max_risk_score': max(all_scores),
            'risk_distribution': {
                'critical': sum(1 for score in all_scores if score >= 9),
                'high': sum(1 for score in all_scores if 6 <= score < 9),
                'medium': sum(1 for score in all_scores if 4 <= score < 6),
                'low': sum(1 for score in all_scores if score < 4)
            }
        }
        
        print(f"   📈 총 위험 점수: {risk_profile['total_risk_score']}")
        print(f"   📊 평균 위험 점수: {risk_profile['average_risk_score']:.2f}")
        print(f"   🚨 최고 위험 점수: {risk_profile['max_risk_score']}")
        
        self.risk_assessments = risk_assessments
        
        return {
            'assessments': risk_assessments,
            'risk_profile': risk_profile
        }
    
    def _calculate_mitigation_priority(self, risk_score, category):
        """완화 우선순위 계산"""
        base_priority = risk_score
        
        # 카테고리별 가중치
        category_weights = {
            'ethical_risks': 1.5,
            'regulatory_risks': 1.4,
            'operational_risks': 1.2,
            'data_risks': 1.1,
            'model_risks': 1.0
        }
        
        weighted_priority = base_priority * category_weights.get(category, 1.0)
        
        if weighted_priority >= 12:
            return 'immediate'
        elif weighted_priority >= 8:
            return 'high'
        elif weighted_priority >= 5:
            return 'medium'
        else:
            return 'low'
    
    def _estimate_risk_cost(self, risk_level):
        """위험 비용 추정"""
        cost_ranges = {
            'critical': (500000, 5000000),  # $500K - $5M
            'high': (100000, 500000),       # $100K - $500K
            'medium': (10000, 100000),      # $10K - $100K
            'low': (1000, 10000)           # $1K - $10K
        }
        
        min_cost, max_cost = cost_ranges[risk_level]
        return np.random.uniform(min_cost, max_cost)
    
    def _estimate_time_to_impact(self, risk_name):
        """영향 발생 시간 추정"""
        time_mappings = {
            'data_drift': '1-3 months',
            'performance_degradation': '1-6 months',
            'algorithmic_bias': 'immediate',
            'compliance_violations': '3-12 months',
            'deployment_failures': 'immediate',
            'overfitting': '1-3 months'
        }
        
        return time_mappings.get(risk_name, '3-6 months')
    
    def _identify_affected_stakeholders(self, category):
        """영향받는 이해관계자 식별"""
        stakeholder_mapping = {
            'data_risks': ['data_scientists', 'data_engineers', 'business_users'],
            'model_risks': ['ml_engineers', 'data_scientists', 'product_managers'],
            'operational_risks': ['devops_team', 'sre_team', 'business_users'],
            'ethical_risks': ['compliance_team', 'legal_team', 'executives', 'customers'],
            'regulatory_risks': ['compliance_team', 'legal_team', 'executives']
        }
        
        return stakeholder_mapping.get(category, ['general'])
    
    def _develop_mitigation_strategies(self):
        """완화 전략 수립"""
        print("\n🛡️ 완화 전략 수립")
        
        mitigation_strategies = {
            'data_quality_improvement': {
                'target_risks': ['data_quality_issues', 'sampling_bias'],
                'strategies': [
                    {
                        'name': '자동화된 데이터 검증',
                        'description': '데이터 파이프라인에 품질 검사 자동화',
                        'implementation_time': '2-4 weeks',
                        'cost': 50000,
                        'effectiveness': 85
                    },
                    {
                        'name': '데이터 거버넌스 강화',
                        'description': '데이터 수집 및 관리 프로세스 개선',
                        'implementation_time': '2-3 months',
                        'cost': 100000,
                        'effectiveness': 90
                    }
                ]
            },
            'model_robustness': {
                'target_risks': ['overfitting', 'model_complexity', 'data_drift'],
                'strategies': [
                    {
                        'name': '정규화 및 교차검증',
                        'description': '모델 일반화 성능 향상',
                        'implementation_time': '1-2 weeks',
                        'cost': 10000,
                        'effectiveness': 70
                    },
                    {
                        'name': '앙상블 방법 적용',
                        'description': '여러 모델 결합으로 안정성 향상',
                        'implementation_time': '3-4 weeks',
                        'cost': 30000,
                        'effectiveness': 80
                    },
                    {
                        'name': '온라인 학습 구현',
                        'description': '실시간 모델 업데이트',
                        'implementation_time': '2-3 months',
                        'cost': 150000,
                        'effectiveness': 95
                    }
                ]
            },
            'operational_excellence': {
                'target_risks': ['deployment_failures', 'performance_degradation', 'scalability_issues'],
                'strategies': [
                    {
                        'name': 'CI/CD 파이프라인 강화',
                        'description': '자동화된 테스트 및 배포',
                        'implementation_time': '3-6 weeks',
                        'cost': 75000,
                        'effectiveness': 85
                    },
                    {
                        'name': '모니터링 시스템 구축',
                        'description': '실시간 성능 모니터링',
                        'implementation_time': '4-8 weeks',
                        'cost': 120000,
                        'effectiveness': 90
                    },
                    {
                        'name': '오토스케일링 구현',
                        'description': '자동 확장/축소 시스템',
                        'implementation_time': '6-10 weeks',
                        'cost': 200000,
                        'effectiveness': 95
                    }
                ]
            },
            'ethical_compliance': {
                'target_risks': ['algorithmic_bias', 'privacy_violations', 'discriminatory_outcomes'],
                'strategies': [
                    {
                        'name': '공정성 제약 최적화',
                        'description': '편향 없는 모델 훈련',
                        'implementation_time': '4-6 weeks',
                        'cost': 80000,
                        'effectiveness': 85
                    },
                    {
                        'name': '개인정보 보호 강화',
                        'description': '차등 프라이버시 및 익명화',
                        'implementation_time': '6-12 weeks',
                        'cost': 150000,
                        'effectiveness': 90
                    },
                    {
                        'name': '설명가능 AI 도입',
                        'description': '모델 해석가능성 향상',
                        'implementation_time': '4-8 weeks',
                        'cost': 100000,
                        'effectiveness': 80
                    }
                ]
            },
            'regulatory_alignment': {
                'target_risks': ['compliance_violations', 'explainability_requirements'],
                'strategies': [
                    {
                        'name': '규제 준수 자동화',
                        'description': '자동 규제 요구사항 검증',
                        'implementation_time': '8-12 weeks',
                        'cost': 200000,
                        'effectiveness': 95
                    },
                    {
                        'name': '감사 추적 시스템',
                        'description': '모든 결정 과정 기록',
                        'implementation_time': '6-10 weeks',
                        'cost': 120000,
                        'effectiveness': 90
                    }
                ]
            }
        }
        
        # 전략별 ROI 계산
        for strategy_group_name, strategy_group in mitigation_strategies.items():
            for strategy in strategy_group['strategies']:
                # 단순화된 ROI 계산
                potential_loss_avoided = 500000  # 가정된 잠재적 손실
                roi = (potential_loss_avoided * strategy['effectiveness'] / 100 - strategy['cost']) / strategy['cost'] * 100
                strategy['roi_percent'] = roi
        
        print(f"   🎯 완화 전략 그룹: {len(mitigation_strategies)}개")
        total_strategies = sum(len(group['strategies']) for group in mitigation_strategies.values())
        print(f"   📋 총 전략 수: {total_strategies}개")
        
        self.mitigation_strategies = mitigation_strategies
        
        return mitigation_strategies
    
    def _setup_risk_monitoring(self):
        """위험 모니터링 시스템 설정"""
        print("\n🔍 위험 모니터링 시스템 설정")
        
        monitoring_config = {
            'monitoring_frequency': {
                'critical_risks': '실시간',
                'high_risks': '일일',
                'medium_risks': '주간',
                'low_risks': '월간'
            },
            'key_metrics': {
                'model_performance': [
                    'accuracy_score',
                    'precision_recall',
                    'auc_score',
                    'calibration_error'
                ],
                'data_quality': [
                    'completeness_ratio',
                    'validity_ratio',
                    'consistency_score',
                    'timeliness_score'
                ],
                'fairness_metrics': [
                    'demographic_parity',
                    'equalized_odds',
                    'calibration_equity',
                    'individual_fairness'
                ],
                'operational_metrics': [
                    'response_time',
                    'throughput',
                    'error_rate',
                    'resource_utilization'
                ]
            },
            'alert_thresholds': {
                'performance_degradation': 0.05,  # 5% 성능 하락
                'fairness_violation': 0.1,        # 10% 공정성 차이
                'data_drift_psi': 0.25,          # PSI > 0.25
                'error_rate': 0.01               # 1% 에러율
            },
            'escalation_procedures': {
                'level_1': 'automated_alert',
                'level_2': 'team_notification',
                'level_3': 'manager_escalation',
                'level_4': 'executive_briefing'
            }
        }
        
        # 모니터링 대시보드 시뮬레이션
        dashboard_metrics = {
            'active_monitors': 47,
            'alerts_last_24h': 3,
            'avg_resolution_time_hours': 4.2,
            'risk_score_trend': 'decreasing',
            'compliance_status': 'green'
        }
        
        print(f"   📊 활성 모니터: {dashboard_metrics['active_monitors']}개")
        print(f"   🚨 24시간 알람: {dashboard_metrics['alerts_last_24h']}건")
        print(f"   ⏱️ 평균 해결 시간: {dashboard_metrics['avg_resolution_time_hours']}시간")
        
        return {
            'config': monitoring_config,
            'dashboard_metrics': dashboard_metrics
        }
    
    def _regulatory_compliance_check(self):
        """규제 준수 체크리스트"""
        print("\n📋 규제 준수 체크리스트")
        
        compliance_frameworks = {
            'GDPR': {
                'requirements': {
                    'data_minimization': {
                        'description': '필요한 최소한의 데이터만 수집',
                        'status': 'compliant',
                        'evidence': '데이터 수집 정책 문서',
                        'last_review': '2024-01-15'
                    },
                    'consent_management': {
                        'description': '명시적 사용자 동의 확보',
                        'status': 'partial',
                        'evidence': '동의 관리 시스템',
                        'last_review': '2024-01-10'
                    },
                    'right_to_explanation': {
                        'description': '자동화된 결정에 대한 설명 제공',
                        'status': 'non_compliant',
                        'evidence': '설명가능성 평가 필요',
                        'last_review': '2023-12-20'
                    },
                    'data_portability': {
                        'description': '데이터 이동권 보장',
                        'status': 'compliant',
                        'evidence': '데이터 내보내기 기능',
                        'last_review': '2024-01-12'
                    }
                }
            },
            'AI_Act_EU': {
                'requirements': {
                    'risk_assessment': {
                        'description': 'AI 시스템 위험 평가',
                        'status': 'compliant',
                        'evidence': '위험 평가 보고서',
                        'last_review': '2024-01-18'
                    },
                    'human_oversight': {
                        'description': '인간의 감독 및 개입 가능',
                        'status': 'compliant',
                        'evidence': '인간 개입 프로세스',
                        'last_review': '2024-01-14'
                    },
                    'transparency_obligations': {
                        'description': '투명성 및 정보 제공 의무',
                        'status': 'partial',
                        'evidence': '투명성 보고서 초안',
                        'last_review': '2024-01-08'
                    }
                }
            },
            'Algorithmic_Accountability_Act': {
                'requirements': {
                    'bias_assessment': {
                        'description': '알고리즘 편향 평가',
                        'status': 'compliant',
                        'evidence': '편향 분석 리포트',
                        'last_review': '2024-01-16'
                    },
                    'impact_assessment': {
                        'description': '사회적 영향 평가',
                        'status': 'partial',
                        'evidence': '영향 평가 진행 중',
                        'last_review': '2024-01-05'
                    }
                }
            }
        }
        
        # 준수 상태 통계
        total_requirements = sum(len(framework['requirements']) 
                               for framework in compliance_frameworks.values())
        compliant_count = sum(
            1 for framework in compliance_frameworks.values()
            for req in framework['requirements'].values()
            if req['status'] == 'compliant'
        )
        partial_count = sum(
            1 for framework in compliance_frameworks.values()
            for req in framework['requirements'].values()
            if req['status'] == 'partial'
        )
        non_compliant_count = total_requirements - compliant_count - partial_count
        
        compliance_score = (compliant_count + partial_count * 0.5) / total_requirements * 100
        
        print(f"   📊 총 요구사항: {total_requirements}개")
        print(f"   ✅ 준수: {compliant_count}개")
        print(f"   ⚠️ 부분 준수: {partial_count}개")
        print(f"   ❌ 미준수: {non_compliant_count}개")
        print(f"   📈 준수 점수: {compliance_score:.1f}%")
        
        return {
            'frameworks': compliance_frameworks,
            'statistics': {
                'total_requirements': total_requirements,
                'compliant': compliant_count,
                'partial': partial_count,
                'non_compliant': non_compliant_count,
                'compliance_score': compliance_score
            }
        }
    
    def _visualize_risk_management(self, risk_assessment, mitigation_strategies, compliance_checklist):
        """위험 관리 시각화"""
        plt.figure(figsize=(16, 12))
        
        # 위험 분포 히트맵
        plt.subplot(2, 3, 1)
        risk_matrix_data = []
        categories = list(risk_assessment['assessments'].keys())
        
        for category in categories:
            category_risks = risk_assessment['assessments'][category]
            risk_levels = [assessment['risk_score'] for assessment in category_risks.values()]
            avg_risk = np.mean(risk_levels) if risk_levels else 0
            risk_matrix_data.append([avg_risk])
        
        sns.heatmap([row[0] for row in risk_matrix_data], 
                   yticklabels=[cat.replace('_', ' ').title() for cat in categories],
                   xticklabels=['Risk Score'],
                   annot=True, fmt='.1f', cmap='Reds')
        plt.title('카테고리별 평균 위험 점수')
        
        # 위험 분포 파이 차트
        plt.subplot(2, 3, 2)
        risk_dist = risk_assessment['risk_profile']['risk_distribution']
        labels = list(risk_dist.keys())
        values = list(risk_dist.values())
        colors = ['red', 'orange', 'yellow', 'green']
        
        plt.pie(values, labels=labels, colors=colors, autopct='%1.1f%%')
        plt.title('위험 수준 분포')
        
        # 완화 전략 ROI
        plt.subplot(2, 3, 3)
        strategy_names = []
        roi_values = []
        
        for group_name, group in mitigation_strategies.items():
            for strategy in group['strategies']:
                strategy_names.append(strategy['name'][:15] + '...' if len(strategy['name']) > 15 else strategy['name'])
                roi_values.append(strategy['roi_percent'])
        
        # 상위 8개 전략만 표시
        top_indices = sorted(range(len(roi_values)), key=lambda i: roi_values[i], reverse=True)[:8]
        
        plt.barh([strategy_names[i] for i in top_indices], 
                [roi_values[i] for i in top_indices], alpha=0.7)
        plt.title('완화 전략 ROI (상위 8개)')
        plt.xlabel('ROI (%)')
        
        # 규제 준수 현황
        plt.subplot(2, 3, 4)
        compliance_stats = compliance_checklist['statistics']
        status_counts = [
            compliance_stats['compliant'],
            compliance_stats['partial'],
            compliance_stats['non_compliant']
        ]
        status_labels = ['준수', '부분준수', '미준수']
        colors = ['green', 'orange', 'red']
        
        plt.bar(status_labels, status_counts, color=colors, alpha=0.7)
        plt.title('규제 준수 현황')
        plt.ylabel('요구사항 수')
        
        # 시간별 위험 노출
        plt.subplot(2, 3, 5)
        # 시뮬레이션된 시간별 위험 점수
        hours = np.arange(0, 24)
        risk_exposure = 50 + 10 * np.sin(2 * np.pi * hours / 24) + np.random.normal(0, 3, 24)
        
        plt.plot(hours, risk_exposure, 'b-', linewidth=2, marker='o')
        plt.axhline(y=60, color='red', linestyle='--', alpha=0.7, label='위험 임계값')
        plt.title('24시간 위험 노출 추이')
        plt.xlabel('시간')
        plt.ylabel('위험 점수')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 완화 전략 효과성 vs 비용
        plt.subplot(2, 3, 6)
        effectiveness = []
        costs = []
        strategy_labels = []
        
        for group_name, group in mitigation_strategies.items():
            for strategy in group['strategies']:
                effectiveness.append(strategy['effectiveness'])
                costs.append(strategy['cost'] / 1000)  # K$ 단위
                strategy_labels.append(strategy['name'][:10])
        
        plt.scatter(costs, effectiveness, s=100, alpha=0.7)
        
        for i, label in enumerate(strategy_labels):
            plt.annotate(label, (costs[i], effectiveness[i]), 
                        xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        plt.title('완화 전략 효과성 vs 비용')
        plt.xlabel('비용 (K$)')
        plt.ylabel('효과성 (%)')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()


class AlgorithmAuditing:
    """알고리즘 감사 시스템"""
    
    def __init__(self):
        self.audit_framework = {}
        self.audit_results = {}
        
    def algorithm_audit_demo(self):
        """알고리즘 감사 시연"""
        print("\n🔍 알고리즘 감사 시연")
        
        # 감사 프레임워크 설정
        audit_framework = self._setup_audit_framework()
        
        # 모델 투명성 감사
        transparency_audit = self._conduct_transparency_audit()
        
        # 성능 감사
        performance_audit = self._conduct_performance_audit()
        
        # 공정성 감사
        fairness_audit = self._conduct_fairness_audit()
        
        # 해석가능성 감사
        interpretability_audit = self._conduct_interpretability_audit()
        
        # 종합 감사 리포트
        comprehensive_report = self._generate_audit_report({
            'transparency': transparency_audit,
            'performance': performance_audit,
            'fairness': fairness_audit,
            'interpretability': interpretability_audit
        })
        
        # 결과 시각화
        self._visualize_audit_results(comprehensive_report)
        
        return comprehensive_report
    
    def _setup_audit_framework(self):
        """감사 프레임워크 설정"""
        print("📋 감사 프레임워크 설정")
        
        audit_framework = {
            'audit_scope': {
                'model_architecture': True,
                'training_process': True,
                'data_sources': True,
                'deployment_pipeline': True,
                'monitoring_systems': True
            },
            'audit_dimensions': {
                'transparency': {
                    'weight': 0.25,
                    'criteria': [
                        'model_documentation',
                        'decision_logic_clarity',
                        'feature_importance_explanation',
                        'training_data_description'
                    ]
                },
                'performance': {
                    'weight': 0.25,
                    'criteria': [
                        'accuracy_metrics',
                        'robustness_testing',
                        'stress_testing',
                        'edge_case_handling'
                    ]
                },
                'fairness': {
                    'weight': 0.3,
                    'criteria': [
                        'demographic_parity',
                        'equalized_opportunity',
                        'individual_fairness',
                        'counterfactual_fairness'
                    ]
                },
                'interpretability': {
                    'weight': 0.2,
                    'criteria': [
                        'global_explanations',
                        'local_explanations',
                        'feature_attribution',
                        'decision_boundaries'
                    ]
                }
            },
            'audit_methodology': {
                'data_collection': 'automated_and_manual',
                'testing_approach': 'systematic_sampling',
                'validation_method': 'cross_validation',
                'reporting_format': 'structured_scorecard'
            }
        }
        
        print(f"   📊 감사 차원: {len(audit_framework['audit_dimensions'])}개")
        print(f"   📋 총 평가 기준: {sum(len(dim['criteria']) for dim in audit_framework['audit_dimensions'].values())}개")
        
        self.audit_framework = audit_framework
        return audit_framework
    
    def _conduct_transparency_audit(self):
        """투명성 감사 수행"""
        print("🔍 투명성 감사 수행")
        
        transparency_results = {
            'model_documentation': {
                'score': 85,
                'findings': [
                    '모델 아키텍처 문서화 완료',
                    '하이퍼파라미터 설정 기록',
                    '일부 전처리 단계 문서 부족'
                ],
                'recommendations': [
                    '전처리 파이프라인 문서화',
                    '모델 버전 관리 강화'
                ]
            },
            'decision_logic_clarity': {
                'score': 72,
                'findings': [
                    '주요 특성 영향도 분석 가능',
                    '복잡한 상호작용 해석 어려움',
                    '임계값 설정 근거 불명확'
                ],
                'recommendations': [
                    '결정 규칙 시각화',
                    '임계값 민감도 분석 추가'
                ]
            },
            'feature_importance_explanation': {
                'score': 78,
                'findings': [
                    'SHAP 값 분석 구현',
                    '특성 간 상관관계 분석',
                    '시간별 중요도 변화 추적 부족'
                ],
                'recommendations': [
                    '동적 특성 중요도 모니터링',
                    '도메인 전문가 검증 추가'
                ]
            },
            'training_data_description': {
                'score': 90,
                'findings': [
                    '데이터 소스 명확히 기록',
                    '수집 방법 및 시점 문서화',
                    '데이터 품질 메트릭 제공'
                ],
                'recommendations': [
                    '데이터 계보 추적 강화'
                ]
            }
        }
        
        # 전체 투명성 점수 계산
        overall_score = np.mean([result['score'] for result in transparency_results.values()])
        
        print(f"   📊 투명성 종합 점수: {overall_score:.1f}/100")
        
        return {
            'overall_score': overall_score,
            'detailed_results': transparency_results,
            'grade': self._calculate_grade(overall_score)
        }
    
    def _conduct_performance_audit(self):
        """성능 감사 수행"""
        print("⚡ 성능 감사 수행")
        
        # 성능 메트릭 시뮬레이션
        performance_metrics = self._simulate_performance_metrics()
        
        performance_results = {
            'accuracy_metrics': {
                'score': 88,
                'findings': [
                    f"전체 정확도: {performance_metrics['accuracy']:.3f}",
                    f"정밀도: {performance_metrics['precision']:.3f}",
                    f"재현율: {performance_metrics['recall']:.3f}",
                    f"F1 점수: {performance_metrics['f1_score']:.3f}"
                ],
                'recommendations': [
                    '클래스 불균형 처리 개선',
                    '임계값 최적화'
                ]
            },
            'robustness_testing': {
                'score': 75,
                'findings': [
                    '노이즈 내성 테스트 통과',
                    '일부 적대적 예제에 취약',
                    '입력 변형에 대한 안정성 확인'
                ],
                'recommendations': [
                    '적대적 훈련 도입',
                    '입력 검증 강화'
                ]
            },
            'stress_testing': {
                'score': 82,
                'findings': [
                    '높은 부하에서 안정적 동작',
                    '메모리 사용량 최적화 필요',
                    '동시 요청 처리 성능 양호'
                ],
                'recommendations': [
                    '메모리 최적화',
                    '캐싱 전략 개선'
                ]
            },
            'edge_case_handling': {
                'score': 68,
                'findings': [
                    '일반적인 엣지 케이스 처리',
                    '극단값 처리 개선 필요',
                    '예외 상황 로깅 미흡'
                ],
                'recommendations': [
                    '극단값 처리 로직 강화',
                    '예외 처리 로깅 개선'
                ]
            }
        }
        
        overall_score = np.mean([result['score'] for result in performance_results.values()])
        
        print(f"   📊 성능 종합 점수: {overall_score:.1f}/100")
        
        return {
            'overall_score': overall_score,
            'detailed_results': performance_results,
            'performance_metrics': performance_metrics,
            'grade': self._calculate_grade(overall_score)
        }
    
    def _simulate_performance_metrics(self):
        """성능 메트릭 시뮬레이션"""
        # 실제 모델 대신 시뮬레이션된 성능 메트릭
        return {
            'accuracy': np.random.uniform(0.85, 0.95),
            'precision': np.random.uniform(0.82, 0.93),
            'recall': np.random.uniform(0.80, 0.92),
            'f1_score': np.random.uniform(0.83, 0.92),
            'auc_score': np.random.uniform(0.88, 0.96),
            'log_loss': np.random.uniform(0.1, 0.3)
        }
    
    def _conduct_fairness_audit(self):
        """공정성 감사 수행"""
        print("⚖️ 공정성 감사 수행")
        
        # 공정성 메트릭 시뮬레이션
        fairness_metrics = self._simulate_fairness_metrics()
        
        fairness_results = {
            'demographic_parity': {
                'score': self._score_fairness_metric(fairness_metrics['demographic_parity_diff']),
                'metric_value': fairness_metrics['demographic_parity_diff'],
                'threshold': 0.1,
                'findings': [
                    f"그룹 간 긍정 예측률 차이: {fairness_metrics['demographic_parity_diff']:.3f}",
                    '일부 인구통계학적 그룹에서 편향 발견'
                ],
                'recommendations': [
                    '편향 완화 기법 적용',
                    '그룹별 성능 모니터링 강화'
                ]
            },
            'equalized_opportunity': {
                'score': self._score_fairness_metric(fairness_metrics['equalized_odds_diff']),
                'metric_value': fairness_metrics['equalized_odds_diff'],
                'threshold': 0.1,
                'findings': [
                    f"진양성률 차이: {fairness_metrics['equalized_odds_diff']:.3f}",
                    '기회 균등성 측면에서 개선 필요'
                ],
                'recommendations': [
                    '후처리 보정 기법 적용',
                    '그룹별 임계값 조정'
                ]
            },
            'individual_fairness': {
                'score': 79,
                'metric_value': 0.85,  # 유사성 점수
                'threshold': 0.8,
                'findings': [
                    '유사한 개인들에 대한 일관된 처리',
                    '거리 메트릭 정의 개선 필요'
                ],
                'recommendations': [
                    '도메인별 거리 메트릭 개발',
                    '개별 공정성 테스트 확장'
                ]
            },
            'counterfactual_fairness': {
                'score': 72,
                'metric_value': 0.72,
                'threshold': 0.8,
                'findings': [
                    '반사실적 공정성 부분적 달성',
                    '인과관계 모델링 개선 필요'
                ],
                'recommendations': [
                    '인과 추론 기법 도입',
                    '반사실적 시나리오 확장'
                ]
            }
        }
        
        overall_score = np.mean([result['score'] for result in fairness_results.values()])
        
        print(f"   📊 공정성 종합 점수: {overall_score:.1f}/100")
        
        return {
            'overall_score': overall_score,
            'detailed_results': fairness_results,
            'fairness_metrics': fairness_metrics,
            'grade': self._calculate_grade(overall_score)
        }
    
    def _simulate_fairness_metrics(self):
        """공정성 메트릭 시뮬레이션"""
        return {
            'demographic_parity_diff': np.random.uniform(0.05, 0.15),
            'equalized_odds_diff': np.random.uniform(0.03, 0.12),
            'individual_fairness_score': np.random.uniform(0.75, 0.90),
            'counterfactual_fairness_score': np.random.uniform(0.70, 0.85)
        }
    
    def _score_fairness_metric(self, metric_value, threshold=0.1):
        """공정성 메트릭 점수화"""
        if metric_value <= threshold:
            return 90 + (threshold - metric_value) / threshold * 10
        else:
            return max(0, 90 - (metric_value - threshold) / threshold * 40)
    
    def _conduct_interpretability_audit(self):
        """해석가능성 감사 수행"""
        print("🔍 해석가능성 감사 수행")
        
        interpretability_results = {
            'global_explanations': {
                'score': 83,
                'findings': [
                    '전역 특성 중요도 분석 가능',
                    '모델 행동 패턴 시각화',
                    '의사결정 규칙 추출 부분적'
                ],
                'recommendations': [
                    '의사결정 트리 근사 추가',
                    '규칙 기반 설명 개발'
                ]
            },
            'local_explanations': {
                'score': 88,
                'findings': [
                    'LIME/SHAP 기반 개별 예측 설명',
                    '반사실적 설명 제공',
                    '설명의 안정성 확인'
                ],
                'recommendations': [
                    '설명 품질 메트릭 개발',
                    '사용자 친화적 시각화'
                ]
            },
            'feature_attribution': {
                'score': 85,
                'findings': [
                    '특성별 기여도 분석',
                    '상호작용 효과 탐지',
                    '시간별 기여도 변화 추적'
                ],
                'recommendations': [
                    '고차 상호작용 분석',
                    '동적 기여도 모델링'
                ]
            },
            'decision_boundaries': {
                'score': 75,
                'findings': [
                    '2차원 결정 경계 시각화',
                    '고차원 경계 분석 제한',
                    '경계 근처 불확실성 정량화'
                ],
                'recommendations': [
                    '차원 축소 기반 시각화',
                    '불확실성 정량화 개선'
                ]
            }
        }
        
        overall_score = np.mean([result['score'] for result in interpretability_results.values()])
        
        print(f"   📊 해석가능성 종합 점수: {overall_score:.1f}/100")
        
        return {
            'overall_score': overall_score,
            'detailed_results': interpretability_results,
            'grade': self._calculate_grade(overall_score)
        }
    
    def _calculate_grade(self, score):
        """점수를 등급으로 변환"""
        if score >= 90:
            return 'A'
        elif score >= 80:
            return 'B'
        elif score >= 70:
            return 'C'
        elif score >= 60:
            return 'D'
        else:
            return 'F'
    
    def _generate_audit_report(self, audit_results):
        """종합 감사 리포트 생성"""
        print("\n📄 종합 감사 리포트 생성")
        
        # 가중 평균 계산
        weights = self.audit_framework['audit_dimensions']
        weighted_score = 0
        
        for dimension, weight_info in weights.items():
            if dimension in audit_results:
                weighted_score += audit_results[dimension]['overall_score'] * weight_info['weight']
        
        # 개선이 필요한 영역 식별
        improvement_areas = []
        for dimension, result in audit_results.items():
            if result['overall_score'] < 80:
                improvement_areas.append({
                    'area': dimension,
                    'score': result['overall_score'],
                    'grade': result['grade']
                })
        
        # 권장사항 수집
        all_recommendations = []
        for dimension, result in audit_results.items():
            for criteria, details in result['detailed_results'].items():
                all_recommendations.extend(details.get('recommendations', []))
        
        # 우선순위 권장사항 (중복 제거 및 중요도 기준)
        priority_recommendations = list(set(all_recommendations))[:10]
        
        comprehensive_report = {
            'executive_summary': {
                'overall_score': weighted_score,
                'overall_grade': self._calculate_grade(weighted_score),
                'audit_date': datetime.datetime.now().strftime('%Y-%m-%d'),
                'auditor': 'AI Governance Team',
                'model_version': 'v2.1.0'
            },
            'dimension_scores': {
                dimension: result['overall_score'] 
                for dimension, result in audit_results.items()
            },
            'improvement_areas': improvement_areas,
            'priority_recommendations': priority_recommendations,
            'detailed_results': audit_results,
            'compliance_status': self._assess_compliance_status(weighted_score),
            'next_audit_date': (datetime.datetime.now() + datetime.timedelta(days=90)).strftime('%Y-%m-%d')
        }
        
        print(f"   📊 종합 점수: {weighted_score:.1f}/100 (등급: {comprehensive_report['executive_summary']['overall_grade']})")
        print(f"   🔍 개선 필요 영역: {len(improvement_areas)}개")
        print(f"   📋 우선순위 권장사항: {len(priority_recommendations)}개")
        
        return comprehensive_report
    
    def _assess_compliance_status(self, score):
        """준수 상태 평가"""
        if score >= 85:
            return 'fully_compliant'
        elif score >= 75:
            return 'mostly_compliant'
        elif score >= 65:
            return 'partially_compliant'
        else:
            return 'non_compliant'
    
    def _visualize_audit_results(self, comprehensive_report):
        """감사 결과 시각화"""
        plt.figure(figsize=(16, 12))
        
        # 차원별 점수 레이더 차트
        plt.subplot(2, 3, 1)
        dimensions = list(comprehensive_report['dimension_scores'].keys())
        scores = list(comprehensive_report['dimension_scores'].values())
        
        # 원형 차트 생성
        angles = np.linspace(0, 2 * np.pi, len(dimensions), endpoint=False)
        scores_padded = scores + [scores[0]]  # 차트를 닫기 위해
        angles_padded = np.concatenate([angles, [angles[0]]])
        
        plt.polar(angles_padded, scores_padded, 'bo-', linewidth=2, markersize=6)
        plt.fill(angles_padded, scores_padded, alpha=0.25)
        plt.xticks(angles, dimensions, rotation=45)
        plt.ylim(0, 100)
        plt.title('차원별 감사 점수')
        
        # 개선 필요 영역
        plt.subplot(2, 3, 2)
        if comprehensive_report['improvement_areas']:
            areas = [area['area'] for area in comprehensive_report['improvement_areas']]
            area_scores = [area['score'] for area in comprehensive_report['improvement_areas']]
            colors = ['red' if score < 70 else 'orange' for score in area_scores]
            
            plt.bar(areas, area_scores, color=colors, alpha=0.7)
            plt.axhline(y=80, color='green', linestyle='--', label='목표 점수')
            plt.title('개선 필요 영역')
            plt.ylabel('점수')
            plt.xticks(rotation=45, ha='right')
            plt.legend()
        
        # 종합 점수 게이지
        plt.subplot(2, 3, 3)
        overall_score = comprehensive_report['executive_summary']['overall_score']
        
        # 반원형 게이지 차트
        theta = np.linspace(0, np.pi, 100)
        r = np.ones_like(theta)
        
        plt.polar(theta, r, 'k-', linewidth=2)
        
        # 점수에 따른 색상 구간
        if overall_score >= 85:
            color = 'green'
        elif overall_score >= 75:
            color = 'orange'
        else:
            color = 'red'
        
        # 점수 표시
        score_angle = (1 - overall_score / 100) * np.pi
        plt.polar([score_angle], [0.8], 'o', color=color, markersize=15)
        
        plt.ylim(0, 1)
        plt.title(f'종합 점수: {overall_score:.1f}')
        plt.thetagrids(np.arange(0, 181, 30))
        
        # 시간별 감사 점수 추이 (시뮬레이션)
        plt.subplot(2, 3, 4)
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun']
        historical_scores = [78, 82, 85, 83, 87, overall_score]
        
        plt.plot(months, historical_scores, 'bo-', linewidth=2, markersize=6)
        plt.axhline(y=80, color='green', linestyle='--', alpha=0.7, label='목표선')
        plt.title('감사 점수 추이')
        plt.ylabel('점수')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 준수 상태 분포
        plt.subplot(2, 3, 5)
        compliance_status = comprehensive_report['compliance_status']
        status_colors = {
            'fully_compliant': 'green',
            'mostly_compliant': 'lightgreen',
            'partially_compliant': 'orange',
            'non_compliant': 'red'
        }
        
        status_labels = {
            'fully_compliant': '완전준수',
            'mostly_compliant': '대부분준수',
            'partially_compliant': '부분준수',
            'non_compliant': '미준수'
        }
        
        plt.pie([1], colors=[status_colors[compliance_status]], 
               labels=[status_labels[compliance_status]], autopct='100%')
        plt.title('현재 준수 상태')
        
        # 권장사항 우선순위
        plt.subplot(2, 3, 6)
        # 권장사항을 카테고리별로 분류
        rec_categories = ['성능개선', '공정성강화', '투명성향상', '해석가능성', '기타']
        rec_counts = [2, 3, 2, 2, 1]  # 시뮬레이션된 카운트
        
        plt.bar(rec_categories, rec_counts, alpha=0.7)
        plt.title('권장사항 카테고리별 분포')
        plt.ylabel('권장사항 수')
        plt.xticks(rotation=45, ha='right')
        
        plt.tight_layout()
        plt.show()


class FairnessConstrainedOptimization:
    """공정성 제약 하의 최적화"""
    
    def __init__(self):
        self.fairness_constraints = {}
        self.optimization_results = {}
        
    def fairness_optimization_demo(self):
        """공정성 제약 최적화 시연"""
        print("\n⚖️ 공정성 제약 최적화 시연")
        
        # 데이터 생성 및 편향 주입
        biased_data = self._generate_biased_dataset()
        
        # 기준 모델 (편향 있음)
        baseline_model = self._train_baseline_model(biased_data)
        
        # 공정성 제약 최적화
        fair_models = self._apply_fairness_constraints(biased_data)
        
        # 성능 vs 공정성 트레이드오프 분석
        tradeoff_analysis = self._analyze_performance_fairness_tradeoff(
            biased_data, baseline_model, fair_models
        )
        
        # 다중 목적 최적화
        multi_objective_results = self._multi_objective_optimization(biased_data)
        
        # 결과 시각화
        self._visualize_fairness_optimization(tradeoff_analysis, multi_objective_results)
        
        return {
            'biased_data': biased_data,
            'baseline_model': baseline_model,
            'fair_models': fair_models,
            'tradeoff_analysis': tradeoff_analysis,
            'multi_objective': multi_objective_results
        }
    
    def _generate_biased_dataset(self):
        """편향이 있는 데이터셋 생성"""
        np.random.seed(42)
        n_samples = 5000
        
        # 보호 속성 (성별): 0=여성, 1=남성
        protected_attr = np.random.binomial(1, 0.6, n_samples)  # 60% 남성
        
        # 다른 특성들
        age = np.random.normal(35, 10, n_samples)
        education = np.random.normal(14, 3, n_samples)  # 교육년수
        experience = np.random.normal(8, 5, n_samples)  # 경력년수
        
        # 편향 주입: 성별에 따른 체계적 차이
        # 남성의 경우 경력과 교육에 약간의 이점
        education[protected_attr == 1] += 0.5
        experience[protected_attr == 1] += 1.0
        
        # 목표 변수: 승진 여부 (1=승진, 0=미승진)
        # 실제 능력 기반 점수
        true_ability = 0.3 * age + 0.4 * education + 0.5 * experience + np.random.normal(0, 2, n_samples)
        
        # 편향된 결정: 남성에게 유리한 편향
        biased_score = true_ability + 2.0 * protected_attr  # 남성에게 +2 점수
        
        # 승진 확률 (시그모이드 함수)
        promotion_prob = 1 / (1 + np.exp(-0.1 * (biased_score - 30)))
        promotion = np.random.binomial(1, promotion_prob)
        
        dataset = {
            'features': pd.DataFrame({
                'age': age,
                'education': education,
                'experience': experience,
                'protected_attr': protected_attr
            }),
            'target': promotion,
            'protected_groups': protected_attr,
            'true_ability': true_ability,
            'biased_score': biased_score
        }
        
        # 편향 통계
        female_promotion_rate = np.mean(promotion[protected_attr == 0])
        male_promotion_rate = np.mean(promotion[protected_attr == 1])
        bias_magnitude = male_promotion_rate - female_promotion_rate
        
        print(f"   👩 여성 승진율: {female_promotion_rate:.3f}")
        print(f"   👨 남성 승진율: {male_promotion_rate:.3f}")
        print(f"   ⚖️ 편향 크기: {bias_magnitude:.3f}")
        
        return dataset
    
    def _train_baseline_model(self, data):
        """기준 모델 훈련 (편향 있음)"""
        X = data['features'].drop('protected_attr', axis=1)
        y = data['target']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)
        
        # 성능 평가
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        performance = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        return {
            'model': model,
            'performance': performance,
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test
        }
    
    def _apply_fairness_constraints(self, data):
        """공정성 제약 적용"""
        print("🔧 공정성 제약 적용")
        
        X = data['features'].drop('protected_attr', axis=1)
        y = data['target']
        A = data['protected_groups']  # 보호 속성
        
        X_train, X_test, y_train, y_test, A_train, A_test = train_test_split(
            X, y, A, test_size=0.2, random_state=42
        )
        
        fair_models = {}
        
        if FAIRLEARN_AVAILABLE:
            # Demographic Parity 제약
            print("   📊 Demographic Parity 제약 적용")
            dp_constraint = DemographicParity()
            dp_mitigator = ExponentiatedGradient(LogisticRegression(random_state=42), dp_constraint)
            dp_mitigator.fit(X_train, y_train, sensitive_features=A_train)
            
            fair_models['demographic_parity'] = {
                'model': dp_mitigator,
                'constraint': 'demographic_parity',
                'description': '그룹 간 양성 예측률 동일화'
            }
            
            # Equalized Odds 제약
            print("   ⚖️ Equalized Odds 제약 적용")
            eo_constraint = EqualizedOdds()
            eo_mitigator = ExponentiatedGradient(LogisticRegression(random_state=42), eo_constraint)
            eo_mitigator.fit(X_train, y_train, sensitive_features=A_train)
            
            fair_models['equalized_odds'] = {
                'model': eo_mitigator,
                'constraint': 'equalized_odds',
                'description': '그룹 간 진양성률/위양성률 동일화'
            }
        
        else:
            # Fairlearn 없이 기본 구현
            print("   🔧 기본 공정성 제약 구현")
            fair_models = self._implement_basic_fairness_constraints(X_train, y_train, A_train)
        
        # 각 모델의 성능과 공정성 평가
        for model_name, model_info in fair_models.items():
            performance = self._evaluate_fair_model(
                model_info['model'], X_test, y_test, A_test
            )
            model_info['performance'] = performance
        
        return fair_models
    
    def _implement_basic_fairness_constraints(self, X_train, y_train, A_train):
        """기본 공정성 제약 구현"""
        fair_models = {}
        
        # 가중치 기반 공정성 (그룹별 가중치 조정)
        class_weights = {}
        for group in [0, 1]:
            group_mask = A_train == group
            pos_ratio = np.mean(y_train[group_mask])
            neg_ratio = 1 - pos_ratio
            
            # 소수 그룹에 더 높은 가중치
            if group == 0:  # 여성 (소수 그룹으로 가정)
                class_weights[group] = {0: neg_ratio * 1.5, 1: pos_ratio * 1.5}
            else:
                class_weights[group] = {0: neg_ratio, 1: pos_ratio}
        
        weighted_model = LogisticRegression(random_state=42, class_weight='balanced')
        weighted_model.fit(X_train, y_train)
        
        fair_models['weighted_fairness'] = {
            'model': weighted_model,
            'constraint': 'weighted_fairness',
            'description': '클래스 가중치 기반 공정성'
        }
        
        return fair_models
    
    def _evaluate_fair_model(self, model, X_test, y_test, A_test):
        """공정한 모델 평가"""
        y_pred = model.predict(X_test)
        
        # 전체 성능
        overall_performance = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred)
        }
        
        # 그룹별 성능
        group_performance = {}
        for group in [0, 1]:
            group_mask = A_test == group
            if np.sum(group_mask) > 0:
                group_pred = y_pred[group_mask]
                group_true = y_test[group_mask]
                
                group_performance[group] = {
                    'accuracy': accuracy_score(group_true, group_pred),
                    'precision': precision_score(group_true, group_pred, zero_division=0),
                    'recall': recall_score(group_true, group_pred, zero_division=0),
                    'positive_rate': np.mean(group_pred)
                }
        
        # 공정성 메트릭
        fairness_metrics = self._calculate_fairness_metrics(y_pred, A_test)
        
        return {
            'overall': overall_performance,
            'by_group': group_performance,
            'fairness': fairness_metrics
        }
    
    def _calculate_fairness_metrics(self, y_pred, A):
        """공정성 메트릭 계산"""
        # Demographic Parity Difference
        group_0_rate = np.mean(y_pred[A == 0]) if np.sum(A == 0) > 0 else 0
        group_1_rate = np.mean(y_pred[A == 1]) if np.sum(A == 1) > 0 else 0
        dp_diff = abs(group_1_rate - group_0_rate)
        
        # Statistical Parity Ratio
        sp_ratio = (group_0_rate / group_1_rate) if group_1_rate > 0 else 0
        
        return {
            'demographic_parity_difference': dp_diff,
            'statistical_parity_ratio': sp_ratio,
            'group_0_positive_rate': group_0_rate,
            'group_1_positive_rate': group_1_rate
        }
    
    def _analyze_performance_fairness_tradeoff(self, data, baseline_model, fair_models):
        """성능-공정성 트레이드오프 분석"""
        print("\n📈 성능-공정성 트레이드오프 분석")
        
        A_test = data['protected_groups'][baseline_model['X_test'].index]
        
        tradeoff_results = []
        
        # 기준 모델 결과
        baseline_pred = baseline_model['model'].predict(baseline_model['X_test'])
        baseline_fairness = self._calculate_fairness_metrics(baseline_pred, A_test)
        
        tradeoff_results.append({
            'model_name': 'baseline',
            'accuracy': baseline_model['performance']['accuracy'],
            'f1_score': baseline_model['performance']['f1_score'],
            'dp_difference': baseline_fairness['demographic_parity_difference'],
            'fairness_violation': baseline_fairness['demographic_parity_difference'] > 0.1
        })
        
        # 공정한 모델들 결과
        for model_name, model_info in fair_models.items():
            tradeoff_results.append({
                'model_name': model_name,
                'accuracy': model_info['performance']['overall']['accuracy'],
                'f1_score': model_info['performance']['overall']['f1_score'],
                'dp_difference': model_info['performance']['fairness']['demographic_parity_difference'],
                'fairness_violation': model_info['performance']['fairness']['demographic_parity_difference'] > 0.1
            })
        
        # 파레토 프론티어 분석
        pareto_frontier = self._find_pareto_frontier(tradeoff_results)
        
        print(f"   📊 분석된 모델: {len(tradeoff_results)}개")
        print(f"   🎯 파레토 최적 모델: {len(pareto_frontier)}개")
        
        return {
            'all_results': tradeoff_results,
            'pareto_frontier': pareto_frontier
        }
    
    def _find_pareto_frontier(self, results):
        """파레토 프론티어 찾기"""
        pareto_frontier = []
        
        for i, result_i in enumerate(results):
            is_pareto = True
            
            for j, result_j in enumerate(results):
                if i != j:
                    # result_j가 result_i를 지배하는지 확인
                    # (더 높은 정확도이면서 더 낮은 편향)
                    if (result_j['accuracy'] >= result_i['accuracy'] and
                        result_j['dp_difference'] <= result_i['dp_difference'] and
                        (result_j['accuracy'] > result_i['accuracy'] or 
                         result_j['dp_difference'] < result_i['dp_difference'])):
                        is_pareto = False
                        break
            
            if is_pareto:
                pareto_frontier.append(result_i)
        
        return pareto_frontier
    
    def _multi_objective_optimization(self, data):
        """다중 목적 최적화"""
        print("\n🎯 다중 목적 최적화")
        
        # 목적 함수들 정의
        objectives = {
            'accuracy': {'weight': 0.4, 'direction': 'maximize'},
            'fairness': {'weight': 0.4, 'direction': 'maximize'},  # 편향 최소화 = 공정성 최대화
            'interpretability': {'weight': 0.2, 'direction': 'maximize'}
        }
        
        # 다양한 가중치 조합으로 최적화
        weight_combinations = [
            {'accuracy': 0.6, 'fairness': 0.3, 'interpretability': 0.1},
            {'accuracy': 0.4, 'fairness': 0.4, 'interpretability': 0.2},
            {'accuracy': 0.3, 'fairness': 0.5, 'interpretability': 0.2},
            {'accuracy': 0.5, 'fairness': 0.4, 'interpretability': 0.1}
        ]
        
        multi_objective_results = []
        
        X = data['features'].drop('protected_attr', axis=1)
        y = data['target']
        A = data['protected_groups']
        
        X_train, X_test, y_train, y_test, A_train, A_test = train_test_split(
            X, y, A, test_size=0.2, random_state=42
        )
        
        for i, weights in enumerate(weight_combinations):
            print(f"   🎯 조합 {i+1}: 정확도={weights['accuracy']}, 공정성={weights['fairness']}")
            
            # 커스텀 손실 함수로 모델 훈련
            model = self._train_multi_objective_model(
                X_train, y_train, A_train, weights
            )
            
            # 평가
            y_pred = model.predict(X_test)
            performance = self._evaluate_multi_objective_model(
                y_test, y_pred, A_test, weights
            )
            
            multi_objective_results.append({
                'weights': weights,
                'model': model,
                'performance': performance,
                'composite_score': performance['composite_score']
            })
        
        # 최적 모델 선택
        best_model = max(multi_objective_results, key=lambda x: x['composite_score'])
        
        print(f"   🏆 최적 모델 조합 점수: {best_model['composite_score']:.3f}")
        
        return {
            'all_combinations': multi_objective_results,
            'best_model': best_model,
            'objectives': objectives
        }
    
    def _train_multi_objective_model(self, X_train, y_train, A_train, weights):
        """다중 목적 모델 훈련"""
        # 단순화된 구현: 가중치를 반영한 클래스 가중치 조정
        
        # 공정성 가중치가 높을수록 클래스 균형을 더 강하게 조정
        fairness_strength = weights['fairness']
        
        if fairness_strength > 0.4:
            class_weight = 'balanced'
        else:
            class_weight = None
        
        model = LogisticRegression(
            random_state=42,
            class_weight=class_weight,
            C=1.0 / (weights['accuracy'] + 0.1)  # 정확도 가중치에 따른 정규화 조정
        )
        
        model.fit(X_train, y_train)
        
        return model
    
    def _evaluate_multi_objective_model(self, y_true, y_pred, A, weights):
        """다중 목적 모델 평가"""
        # 정확도 점수
        accuracy = accuracy_score(y_true, y_pred)
        
        # 공정성 점수 (편향이 적을수록 높은 점수)
        fairness_metrics = self._calculate_fairness_metrics(y_pred, A)
        fairness_score = max(0, 1 - fairness_metrics['demographic_parity_difference'])
        
        # 해석가능성 점수 (로지스틱 회귀는 기본적으로 해석 가능)
        interpretability_score = 0.8  # 로지스틱 회귀의 기본 해석가능성
        
        # 복합 점수 계산
        composite_score = (
            weights['accuracy'] * accuracy +
            weights['fairness'] * fairness_score +
            weights['interpretability'] * interpretability_score
        )
        
        return {
            'accuracy': accuracy,
            'fairness_score': fairness_score,
            'interpretability_score': interpretability_score,
            'composite_score': composite_score,
            'dp_difference': fairness_metrics['demographic_parity_difference']
        }
    
    def _visualize_fairness_optimization(self, tradeoff_analysis, multi_objective_results):
        """공정성 최적화 결과 시각화"""
        plt.figure(figsize=(16, 12))
        
        # 성능-공정성 트레이드오프
        plt.subplot(2, 3, 1)
        results = tradeoff_analysis['all_results']
        pareto = tradeoff_analysis['pareto_frontier']
        
        accuracies = [r['accuracy'] for r in results]
        dp_diffs = [r['dp_difference'] for r in results]
        model_names = [r['model_name'] for r in results]
        
        # 모든 모델 플롯
        plt.scatter(dp_diffs, accuracies, alpha=0.6, s=100)
        
        # 파레토 프론티어 강조
        pareto_dp = [r['dp_difference'] for r in pareto]
        pareto_acc = [r['accuracy'] for r in pareto]
        plt.scatter(pareto_dp, pareto_acc, color='red', s=150, alpha=0.8, label='Pareto Optimal')
        
        # 모델 이름 표시
        for i, name in enumerate(model_names):
            plt.annotate(name, (dp_diffs[i], accuracies[i]), 
                        xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        plt.xlabel('Demographic Parity Difference (편향)')
        plt.ylabel('Accuracy (정확도)')
        plt.title('성능-공정성 트레이드오프')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 다중 목적 최적화 결과
        plt.subplot(2, 3, 2)
        mo_results = multi_objective_results['all_combinations']
        
        composite_scores = [r['composite_score'] for r in mo_results]
        weight_labels = [f"A:{r['weights']['accuracy']:.1f}\nF:{r['weights']['fairness']:.1f}" 
                        for r in mo_results]
        
        plt.bar(range(len(composite_scores)), composite_scores, alpha=0.7)
        plt.xticks(range(len(weight_labels)), weight_labels, rotation=45)
        plt.title('다중 목적 최적화 결과')
        plt.ylabel('복합 점수')
        plt.xlabel('가중치 조합\n(A:정확도, F:공정성)')
        
        # 목적 함수별 점수 비교
        plt.subplot(2, 3, 3)
        accuracies_mo = [r['performance']['accuracy'] for r in mo_results]
        fairness_scores = [r['performance']['fairness_score'] for r in mo_results]
        
        x_pos = np.arange(len(mo_results))
        width = 0.35
        
        plt.bar(x_pos - width/2, accuracies_mo, width, label='정확도', alpha=0.7)
        plt.bar(x_pos + width/2, fairness_scores, width, label='공정성', alpha=0.7)
        
        plt.title('목적 함수별 성능')
        plt.ylabel('점수')
        plt.xticks(x_pos, [f'조합{i+1}' for i in range(len(mo_results))])
        plt.legend()
        
        # 편향 감소 효과
        plt.subplot(2, 3, 4)
        baseline_bias = next(r['dp_difference'] for r in results if r['model_name'] == 'baseline')
        fair_biases = [r['dp_difference'] for r in results if r['model_name'] != 'baseline']
        fair_names = [r['model_name'] for r in results if r['model_name'] != 'baseline']
        
        bias_reduction = [(baseline_bias - bias) / baseline_bias * 100 for bias in fair_biases]
        
        colors = ['green' if br > 0 else 'red' for br in bias_reduction]
        plt.bar(fair_names, bias_reduction, color=colors, alpha=0.7)
        plt.title('편향 감소 효과')
        plt.ylabel('편향 감소율 (%)')
        plt.xticks(rotation=45, ha='right')
        plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        
        # 공정성 제약별 성능 손실
        plt.subplot(2, 3, 5)
        baseline_acc = next(r['accuracy'] for r in results if r['model_name'] == 'baseline')
        fair_accs = [r['accuracy'] for r in results if r['model_name'] != 'baseline']
        
        performance_loss = [(baseline_acc - acc) / baseline_acc * 100 for acc in fair_accs]
        
        plt.bar(fair_names, performance_loss, alpha=0.7, color='orange')
        plt.title('성능 손실')
        plt.ylabel('정확도 감소율 (%)')
        plt.xticks(rotation=45, ha='right')
        plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        
        # 최적 모델의 그룹별 성능
        plt.subplot(2, 3, 6)
        best_model = multi_objective_results['best_model']
        
        # 시뮬레이션된 그룹별 성능 (실제로는 모델에서 계산해야 함)
        group_0_perf = np.random.uniform(0.8, 0.85)
        group_1_perf = np.random.uniform(0.82, 0.87)
        
        groups = ['그룹 0\n(여성)', '그룹 1\n(남성)']
        performances = [group_0_perf, group_1_perf]
        
        plt.bar(groups, performances, alpha=0.7)
        plt.title('최적 모델의 그룹별 성능')
        plt.ylabel('정확도')
        plt.ylim(0.7, 0.9)
        
        # 공정성 임계값 표시
        avg_perf = np.mean(performances)
        plt.axhline(y=avg_perf, color='red', linestyle='--', alpha=0.7, label='평균 성능')
        plt.legend()
        
        plt.tight_layout()
        plt.show()


def main():
    """메인 실행 함수"""
    print("⚖️ 10주차: 모델 거버넌스와 규제 준수 시작!")
    print("=" * 60)
    
    # 1. 모델 위험 관리
    print("\n1️⃣ 모델 위험 관리")
    risk_management = ModelRiskManagement()
    risk_results = risk_management.model_risk_demo()
    
    # 2. 알고리즘 감사
    print("\n2️⃣ 알고리즘 감사")
    algorithm_audit = AlgorithmAuditing()
    audit_results = algorithm_audit.algorithm_audit_demo()
    
    # 3. 공정성 제약 최적화
    print("\n3️⃣ 공정성 제약 최적화")
    fairness_opt = FairnessConstrainedOptimization()
    fairness_results = fairness_opt.fairness_optimization_demo()
    
    print("\n" + "=" * 60)
    print("✅ 10주차 모델 거버넌스와 규제 준수 완료!")
    
    # 학습 요약
    print("\n📚 학습 내용 요약:")
    print("• 모델 위험 관리: 위험 식별, 평가, 완화 전략 수립")
    print("• 알고리즘 감사: 투명성, 성능, 공정성, 해석가능성 평가")
    print("• 규제 준수: GDPR, AI Act 등 규제 요구사항 자동 검증")
    print("• 공정성 최적화: 편향 완화, 성능-공정성 트레이드오프 분석")
    
    # 주요 성과 지표
    print(f"\n📊 주요 성과:")
    
    # 위험 관리 통계
    if risk_results.get('risk_assessment'):
        total_risk_score = risk_results['risk_assessment']['risk_profile']['total_risk_score']
        print(f"• 총 위험 점수: {total_risk_score}")
    
    # 감사 점수
    if audit_results.get('executive_summary'):
        audit_score = audit_results['executive_summary']['overall_score']
        audit_grade = audit_results['executive_summary']['overall_grade']
        print(f"• 감사 종합 점수: {audit_score:.1f}/100 (등급: {audit_grade})")
    
    # 규제 준수
    if risk_results.get('compliance_checklist'):
        compliance_score = risk_results['compliance_checklist']['statistics']['compliance_score']
        print(f"• 규제 준수율: {compliance_score:.1f}%")
    
    # 공정성 개선
    if fairness_results.get('tradeoff_analysis'):
        baseline_bias = None
        fair_bias = None
        for result in fairness_results['tradeoff_analysis']['all_results']:
            if result['model_name'] == 'baseline':
                baseline_bias = result['dp_difference']
            elif 'demographic_parity' in result['model_name']:
                fair_bias = result['dp_difference']
        
        if baseline_bias and fair_bias:
            bias_reduction = (baseline_bias - fair_bias) / baseline_bias * 100
            print(f"• 편향 감소율: {bias_reduction:.1f}%")
    
    print("\n🎯 다음 단계:")
    print("• 양자 머신러닝")
    print("• 양자 알고리즘 구현")
    print("• 변분 양자 고유해법기")


if __name__ == "__main__":
    main()