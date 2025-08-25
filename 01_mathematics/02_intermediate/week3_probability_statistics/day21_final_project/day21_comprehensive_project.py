#!/usr/bin/env python3
"""
Day 21: Week 3 확률과 통계 종합 프로젝트
4가지 실무 중심 프로젝트로 확률과 통계 개념 종합 적용

프로젝트:
1. 베이지안 고객 행동 분석
2. 완전한 A/B 테스트 분석
3. 의료 진단 모델 불확실성 분석
4. 금융 리스크 모델링

Week 3 모든 개념 (Day 15-20) 통합 활용
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.optimize import minimize
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix
from sklearn.utils import resample
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.figsize'] = (12, 8)

print("🎯 Day 21: Week 3 확률과 통계 종합 프로젝트")
print("=" * 60)
print("\n4가지 실무 프로젝트:")
print("1. 🛒 베이지안 고객 행동 분석")
print("2. 🧪 완전한 A/B 테스트 분석") 
print("3. 🏥 의료 진단 모델 불확실성 분석")
print("4. 💰 금융 리스크 모델링")
print("=" * 60)

# =============================================================================
# 프로젝트 1: 베이지안 고객 행동 분석 🛒
# =============================================================================

class BayesianCustomerAnalysis:
    """베이지안 고객 행동 분석"""
    
    def __init__(self):
        self.customer_data = None
        self.segments = ['신규', '일반', 'VIP']
        
    def generate_customer_data(self, n_customers=1000):
        """고객 데이터 생성"""
        np.random.seed(42)
        
        # 고객 세그먼트 분배
        segment_probs = [0.4, 0.5, 0.1]  # 신규 40%, 일반 50%, VIP 10%
        segments = np.random.choice(self.segments, n_customers, p=segment_probs)
        
        # 세그먼트별 파라미터 (방문빈도, 구매확률, 평균구매금액)
        segment_params = {
            '신규': {'visit_rate': 2.0, 'purchase_prob': 0.15, 'avg_amount': 50, 'std_amount': 20},
            '일반': {'visit_rate': 5.0, 'purchase_prob': 0.25, 'avg_amount': 80, 'std_amount': 30},
            'VIP': {'visit_rate': 15.0, 'purchase_prob': 0.45, 'avg_amount': 200, 'std_amount': 80}
        }
        
        data = []
        for i, segment in enumerate(segments):
            params = segment_params[segment]
            
            # 방문 횟수 (포아송 분포)
            visits = np.random.poisson(params['visit_rate'])
            
            # 구매 횟수 (이항분포)
            purchases = np.random.binomial(visits, params['purchase_prob'])
            
            # 구매 금액 (로그정규분포)
            if purchases > 0:
                amounts = np.random.lognormal(
                    np.log(params['avg_amount']), 
                    params['std_amount'] / params['avg_amount']
                )
                total_amount = amounts * purchases
            else:
                total_amount = 0
            
            # 마지막 방문으로부터 시간 (지수분포)
            days_since_last = np.random.exponential(30 if segment != 'VIP' else 15)
            
            data.append({
                'customer_id': i,
                'segment': segment,
                'visits': visits,
                'purchases': purchases,
                'total_amount': total_amount,
                'days_since_last': days_since_last,
                'purchase_rate': purchases / max(visits, 1)
            })
        
        self.customer_data = pd.DataFrame(data)
        return self.customer_data
    
    def bayesian_clv_model(self):
        """베이지안 고객 생애 가치(CLV) 모델"""
        print("\n🔍 베이지안 CLV 모델링")
        
        # 세그먼트별 베타-이항 모델 for 구매확률
        clv_results = {}
        
        for segment in self.segments:
            segment_data = self.customer_data[self.customer_data['segment'] == segment]
            
            # 사전분포: Beta(1, 1) - 균등분포
            alpha_prior, beta_prior = 1, 1
            
            # 데이터에서 성공(구매)과 실패 계산
            total_visits = segment_data['visits'].sum()
            total_purchases = segment_data['purchases'].sum()
            
            # 사후분포 파라미터
            alpha_post = alpha_prior + total_purchases
            beta_post = beta_prior + (total_visits - total_purchases)
            
            # 사후 통계
            posterior_mean = alpha_post / (alpha_post + beta_post)
            posterior_var = (alpha_post * beta_post) / \
                          ((alpha_post + beta_post)**2 * (alpha_post + beta_post + 1))
            
            # 신용구간 (베이지안)
            credible_interval = stats.beta.interval(0.95, alpha_post, beta_post)
            
            # 구매금액 모델 (감마 분포)
            purchase_amounts = segment_data[segment_data['total_amount'] > 0]['total_amount']
            if len(purchase_amounts) > 0:
                # 방법론적 추정 (단순화)
                shape = purchase_amounts.mean()**2 / purchase_amounts.var()
                scale = purchase_amounts.var() / purchase_amounts.mean()
                
                avg_amount_mean = purchase_amounts.mean()
                avg_amount_std = purchase_amounts.std() / np.sqrt(len(purchase_amounts))
            else:
                shape = scale = avg_amount_mean = avg_amount_std = 0
            
            clv_results[segment] = {
                'n_customers': len(segment_data),
                'purchase_prob_mean': posterior_mean,
                'purchase_prob_std': np.sqrt(posterior_var),
                'purchase_prob_ci': credible_interval,
                'avg_amount_mean': avg_amount_mean,
                'avg_amount_std': avg_amount_std,
                'clv_estimate': posterior_mean * avg_amount_mean * 12  # 연간 CLV 추정
            }
        
        self.clv_results = clv_results
        return clv_results
    
    def predict_future_behavior(self, n_simulations=1000):
        """미래 고객 행동 예측"""
        print("📈 미래 행동 예측 시뮬레이션")
        
        predictions = {}
        
        for segment in self.segments:
            if segment not in self.clv_results:
                continue
                
            results = self.clv_results[segment]
            
            # 사후분포에서 파라미터 샘플링
            alpha_post = results['purchase_prob_mean'] * \
                        (results['purchase_prob_mean'] * (1 - results['purchase_prob_mean']) / 
                         results['purchase_prob_std']**2 - 1)
            beta_post = (1 - results['purchase_prob_mean']) * \
                       (results['purchase_prob_mean'] * (1 - results['purchase_prob_mean']) / 
                        results['purchase_prob_std']**2 - 1)
            
            # 시뮬레이션
            future_revenues = []
            for _ in range(n_simulations):
                # 구매확률 샘플링
                prob = np.random.beta(max(1, alpha_post), max(1, beta_post))
                
                # 미래 방문 횟수 (포아송)
                future_visits = np.random.poisson(5)  # 가정: 향후 5회 평균 방문
                
                # 구매 횟수
                future_purchases = np.random.binomial(future_visits, prob)
                
                # 구매 금액
                if future_purchases > 0:
                    amount = np.random.normal(
                        results['avg_amount_mean'], 
                        results['avg_amount_std']
                    )
                    revenue = max(0, amount) * future_purchases
                else:
                    revenue = 0
                
                future_revenues.append(revenue)
            
            predictions[segment] = {
                'revenue_mean': np.mean(future_revenues),
                'revenue_std': np.std(future_revenues),
                'revenue_ci': np.percentile(future_revenues, [2.5, 97.5]),
                'revenue_samples': future_revenues
            }
        
        self.predictions = predictions
        return predictions
    
    def visualize_results(self):
        """결과 시각화"""
        if not hasattr(self, 'clv_results') or not hasattr(self, 'predictions'):
            print("먼저 분석을 실행해주세요.")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. 세그먼트별 데이터 분포
        segments = list(self.clv_results.keys())
        colors = ['skyblue', 'lightcoral', 'lightgreen']
        
        for i, segment in enumerate(segments):
            data = self.customer_data[self.customer_data['segment'] == segment]
            axes[0,i].hist(data['purchase_rate'], bins=20, alpha=0.7, color=colors[i])
            axes[0,i].set_title(f'{segment} 세그먼트\n구매율 분포')
            axes[0,i].set_xlabel('구매율')
            axes[0,i].set_ylabel('빈도')
        
        # 2. 베이지안 구매확률 추정
        prob_means = [self.clv_results[seg]['purchase_prob_mean'] for seg in segments]
        prob_stds = [self.clv_results[seg]['purchase_prob_std'] for seg in segments]
        
        x_pos = np.arange(len(segments))
        bars = axes[1,0].bar(x_pos, prob_means, yerr=prob_stds, 
                           capsize=5, color=colors, alpha=0.7)
        axes[1,0].set_xlabel('세그먼트')
        axes[1,0].set_ylabel('구매 확률')
        axes[1,0].set_title('세그먼트별 구매확률\n(베이지안 추정)')
        axes[1,0].set_xticks(x_pos)
        axes[1,0].set_xticklabels(segments)
        
        # 각 바 위에 신뢰구간 표시
        for i, (bar, segment) in enumerate(zip(bars, segments)):
            ci = self.clv_results[segment]['purchase_prob_ci']
            axes[1,0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + prob_stds[i] + 0.01,
                          f'[{ci[0]:.3f}, {ci[1]:.3f}]',
                          ha='center', va='bottom', fontsize=8)
        
        # 3. CLV 추정
        clv_estimates = [self.clv_results[seg]['clv_estimate'] for seg in segments]
        axes[1,1].bar(x_pos, clv_estimates, color=colors, alpha=0.7)
        axes[1,1].set_xlabel('세그먼트')
        axes[1,1].set_ylabel('연간 CLV (원)')
        axes[1,1].set_title('세그먼트별 고객생애가치')
        axes[1,1].set_xticks(x_pos)
        axes[1,1].set_xticklabels(segments)
        
        # 값 표시
        for i, (clv, segment) in enumerate(zip(clv_estimates, segments)):
            axes[1,1].text(i, clv + max(clv_estimates)*0.02, f'{clv:.0f}원',
                          ha='center', va='bottom', fontweight='bold')
        
        # 4. 미래 수익 예측 분포
        for i, segment in enumerate(segments):
            if segment in self.predictions:
                revenue_samples = self.predictions[segment]['revenue_samples']
                axes[1,2].hist(revenue_samples, bins=30, alpha=0.5, 
                             label=segment, color=colors[i], density=True)
        
        axes[1,2].set_xlabel('예상 수익 (원)')
        axes[1,2].set_ylabel('확률 밀도')
        axes[1,2].set_title('미래 수익 예측 분포')
        axes[1,2].legend()
        
        plt.tight_layout()
        plt.show()
        
        # 결과 요약 출력
        print("\n📊 베이지안 고객 분석 결과:")
        print("-" * 50)
        for segment in segments:
            result = self.clv_results[segment]
            pred = self.predictions.get(segment, {})
            
            print(f"\n{segment} 세그먼트:")
            print(f"  고객 수: {result['n_customers']}명")
            print(f"  구매확률: {result['purchase_prob_mean']:.3f} ± {result['purchase_prob_std']:.3f}")
            print(f"  95% 신용구간: [{result['purchase_prob_ci'][0]:.3f}, {result['purchase_prob_ci'][1]:.3f}]")
            print(f"  연간 CLV: {result['clv_estimate']:.0f}원")
            
            if pred:
                print(f"  미래 예상수익: {pred['revenue_mean']:.0f}원 ± {pred['revenue_std']:.0f}원")
                print(f"  95% 예측구간: [{pred['revenue_ci'][0]:.0f}, {pred['revenue_ci'][1]:.0f}]원")

# =============================================================================
# 프로젝트 2: 완전한 A/B 테스트 분석 🧪
# =============================================================================

class ComprehensiveABTest:
    """완전한 A/B 테스트 분석"""
    
    def __init__(self):
        self.experiment_data = None
        self.results = {}
        
    def design_experiment(self, effect_size=0.02, alpha=0.05, power=0.8):
        """실험 설계 및 표본 크기 계산"""
        print("\n🧪 A/B 테스트 실험 설계")
        
        # 표본 크기 계산 (비율의 차이)
        p1 = 0.12  # 컨트롤 그룹 기준 전환율
        p2 = p1 + effect_size  # 테스트 그룹 전환율
        
        # 풀드 표준편차
        p_pooled = (p1 + p2) / 2
        
        # Cohen의 h (효과크기)
        h = 2 * (np.arcsin(np.sqrt(p2)) - np.arcsin(np.sqrt(p1)))
        
        # 표본 크기 계산
        z_alpha = stats.norm.ppf(1 - alpha/2)
        z_beta = stats.norm.ppf(power)
        
        n_per_group = ((z_alpha + z_beta) / h)**2
        
        self.experiment_design = {
            'control_rate': p1,
            'treatment_rate': p2,
            'effect_size': effect_size,
            'alpha': alpha,
            'power': power,
            'sample_size_per_group': int(np.ceil(n_per_group)),
            'total_sample_size': int(np.ceil(n_per_group)) * 2
        }
        
        print(f"실험 설계 결과:")
        print(f"  기대 효과크기: {effect_size:.1%}p")
        print(f"  유의수준 (α): {alpha}")
        print(f"  검정력 (1-β): {power}")
        print(f"  그룹당 필요 표본크기: {int(np.ceil(n_per_group)):,}명")
        print(f"  총 필요 표본크기: {int(np.ceil(n_per_group)) * 2:,}명")
        
        return self.experiment_design
    
    def generate_experiment_data(self, n_control=None, n_treatment=None):
        """실험 데이터 생성"""
        if n_control is None:
            n_control = self.experiment_design['sample_size_per_group']
        if n_treatment is None:
            n_treatment = self.experiment_design['sample_size_per_group']
            
        np.random.seed(42)
        
        # 컨트롤 그룹
        control_conversions = np.random.binomial(1, self.experiment_design['control_rate'], n_control)
        
        # 트리트먼트 그룹
        treatment_conversions = np.random.binomial(1, self.experiment_design['treatment_rate'], n_treatment)
        
        # 추가 메트릭: 페이지 체류시간 (초)
        control_time = np.random.gamma(2, 30, n_control)  # 평균 60초
        treatment_time = np.random.gamma(2.2, 32, n_treatment)  # 평균 70초 (개선)
        
        # 사용자 세그먼트 정보
        segments = ['신규방문자', '재방문자']
        control_segments = np.random.choice(segments, n_control, p=[0.6, 0.4])
        treatment_segments = np.random.choice(segments, n_treatment, p=[0.6, 0.4])
        
        # 데이터프레임 생성
        control_df = pd.DataFrame({
            'group': 'control',
            'conversion': control_conversions,
            'time_on_page': control_time,
            'segment': control_segments,
            'user_id': range(n_control)
        })
        
        treatment_df = pd.DataFrame({
            'group': 'treatment',
            'conversion': treatment_conversions,
            'time_on_page': treatment_time,
            'segment': treatment_segments,
            'user_id': range(n_control, n_control + n_treatment)
        })
        
        self.experiment_data = pd.concat([control_df, treatment_df], ignore_index=True)
        
        print(f"\n📊 실험 데이터 생성 완료:")
        print(f"  컨트롤 그룹: {n_control:,}명")
        print(f"  트리트먼트 그룹: {n_treatment:,}명")
        print(f"  총 참가자: {len(self.experiment_data):,}명")
        
        return self.experiment_data
    
    def frequentist_analysis(self):
        """빈도주의 분석"""
        print("\n📈 빈도주의 통계 분석")
        
        control_data = self.experiment_data[self.experiment_data['group'] == 'control']
        treatment_data = self.experiment_data[self.experiment_data['group'] == 'treatment']
        
        # 전환율 분석
        control_conversions = control_data['conversion'].sum()
        control_total = len(control_data)
        treatment_conversions = treatment_data['conversion'].sum()
        treatment_total = len(treatment_data)
        
        control_rate = control_conversions / control_total
        treatment_rate = treatment_conversions / treatment_total
        effect_size = treatment_rate - control_rate
        
        # 비율의 차이에 대한 z-검정
        p_pooled = (control_conversions + treatment_conversions) / (control_total + treatment_total)
        se_diff = np.sqrt(p_pooled * (1 - p_pooled) * (1/control_total + 1/treatment_total))
        z_stat = effect_size / se_diff
        p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
        
        # 신뢰구간 (Wilson 구간)
        def wilson_ci(successes, trials, confidence=0.95):
            z = stats.norm.ppf(1 - (1 - confidence)/2)
            p = successes / trials
            center = (p + z**2/(2*trials)) / (1 + z**2/trials)
            width = z * np.sqrt(p*(1-p)/trials + z**2/(4*trials**2)) / (1 + z**2/trials)
            return center - width, center + width
        
        control_ci = wilson_ci(control_conversions, control_total)
        treatment_ci = wilson_ci(treatment_conversions, treatment_total)
        
        # 효과크기 신뢰구간
        effect_se = se_diff
        effect_ci = (effect_size - 1.96*effect_se, effect_size + 1.96*effect_se)
        
        # 체류시간 분석
        time_ttest = stats.ttest_ind(treatment_data['time_on_page'], control_data['time_on_page'])
        
        # 세그먼트별 분석
        segment_results = {}
        for segment in ['신규방문자', '재방문자']:
            seg_control = control_data[control_data['segment'] == segment]['conversion']
            seg_treatment = treatment_data[treatment_data['segment'] == segment]['conversion']
            
            if len(seg_control) > 0 and len(seg_treatment) > 0:
                seg_control_rate = seg_control.mean()
                seg_treatment_rate = seg_treatment.mean()
                seg_effect = seg_treatment_rate - seg_control_rate
                
                # 피셔의 정확검정
                table = [[seg_treatment.sum(), len(seg_treatment) - seg_treatment.sum()],
                        [seg_control.sum(), len(seg_control) - seg_control.sum()]]
                _, seg_p_value = stats.fisher_exact(table)
                
                segment_results[segment] = {
                    'control_rate': seg_control_rate,
                    'treatment_rate': seg_treatment_rate,
                    'effect': seg_effect,
                    'p_value': seg_p_value
                }
        
        self.frequentist_results = {
            'control_rate': control_rate,
            'treatment_rate': treatment_rate,
            'effect_size': effect_size,
            'effect_ci': effect_ci,
            'z_statistic': z_stat,
            'p_value': p_value,
            'control_ci': control_ci,
            'treatment_ci': treatment_ci,
            'time_effect': {
                'control_mean': control_data['time_on_page'].mean(),
                'treatment_mean': treatment_data['time_on_page'].mean(),
                'difference': treatment_data['time_on_page'].mean() - control_data['time_on_page'].mean(),
                't_statistic': time_ttest.statistic,
                'p_value': time_ttest.pvalue
            },
            'segment_analysis': segment_results
        }
        
        return self.frequentist_results
    
    def bayesian_analysis(self):
        """베이지안 분석"""
        print("🎲 베이지안 분석")
        
        control_data = self.experiment_data[self.experiment_data['group'] == 'control']
        treatment_data = self.experiment_data[self.experiment_data['group'] == 'treatment']
        
        # 베타-이항 모델
        # 사전분포: Beta(1, 1) - 무정보 사전분포
        alpha_prior, beta_prior = 1, 1
        
        # 컨트롤 그룹 사후분포
        control_successes = control_data['conversion'].sum()
        control_failures = len(control_data) - control_successes
        control_alpha_post = alpha_prior + control_successes
        control_beta_post = beta_prior + control_failures
        
        # 트리트먼트 그룹 사후분포  
        treatment_successes = treatment_data['conversion'].sum()
        treatment_failures = len(treatment_data) - treatment_successes
        treatment_alpha_post = alpha_prior + treatment_successes
        treatment_beta_post = beta_prior + treatment_failures
        
        # 사후 샘플링
        n_samples = 10000
        control_samples = np.random.beta(control_alpha_post, control_beta_post, n_samples)
        treatment_samples = np.random.beta(treatment_alpha_post, treatment_beta_post, n_samples)
        effect_samples = treatment_samples - control_samples
        
        # 베이지안 통계
        effect_mean = np.mean(effect_samples)
        effect_std = np.std(effect_samples)
        effect_credible = np.percentile(effect_samples, [2.5, 97.5])
        
        # 확률 계산
        prob_positive = np.mean(effect_samples > 0)
        prob_meaningful = np.mean(effect_samples > 0.01)  # 1%p 이상 개선
        prob_harmful = np.mean(effect_samples < -0.005)  # 0.5%p 이상 악화
        
        # 베이즈 팩터 (간단한 버전)
        # H1: effect > 0 vs H0: effect = 0
        prior_odds = 1  # 무정보 사전분포
        posterior_odds = prob_positive / (1 - prob_positive)
        bayes_factor = posterior_odds / prior_odds
        
        self.bayesian_results = {
            'effect_mean': effect_mean,
            'effect_std': effect_std,
            'effect_credible': effect_credible,
            'prob_positive': prob_positive,
            'prob_meaningful': prob_meaningful,
            'prob_harmful': prob_harmful,
            'bayes_factor': bayes_factor,
            'control_samples': control_samples,
            'treatment_samples': treatment_samples,
            'effect_samples': effect_samples
        }
        
        return self.bayesian_results
    
    def multiple_comparison_correction(self):
        """다중 비교 보정"""
        print("🔧 다중 비교 보정")
        
        # 여러 메트릭의 p-값들
        p_values = [
            self.frequentist_results['p_value'],  # 전환율
            self.frequentist_results['time_effect']['p_value'],  # 체류시간
        ]
        
        # 세그먼트별 p-값 추가
        for segment_result in self.frequentist_results['segment_analysis'].values():
            p_values.append(segment_result['p_value'])
        
        p_values = np.array(p_values)
        
        # 본페로니 보정
        alpha = 0.05
        bonferroni_alpha = alpha / len(p_values)
        bonferroni_significant = p_values < bonferroni_alpha
        
        # 홀름 보정
        sorted_indices = np.argsort(p_values)
        holm_significant = np.zeros(len(p_values), dtype=bool)
        
        for i, idx in enumerate(sorted_indices):
            holm_alpha = alpha / (len(p_values) - i)
            if p_values[idx] < holm_alpha:
                holm_significant[idx] = True
            else:
                break
        
        # FDR 보정 (Benjamini-Hochberg)
        fdr_significant = np.zeros(len(p_values), dtype=bool)
        for i in range(len(p_values)-1, -1, -1):
            idx = sorted_indices[i]
            if p_values[idx] <= (i + 1) / len(p_values) * alpha:
                fdr_significant[sorted_indices[:i+1]] = True
                break
        
        self.correction_results = {
            'p_values': p_values,
            'bonferroni_significant': bonferroni_significant,
            'holm_significant': holm_significant,
            'fdr_significant': fdr_significant,
            'test_names': ['전환율', '체류시간'] + [f'{seg} 세그먼트' for seg in self.frequentist_results['segment_analysis'].keys()]
        }
        
        return self.correction_results
    
    def make_recommendation(self):
        """의사결정 권고"""
        print("\n🎯 의사결정 권고")
        
        freq_significant = self.frequentist_results['p_value'] < 0.05
        bayes_meaningful = self.bayesian_results['prob_meaningful'] > 0.95
        effect_size = abs(self.frequentist_results['effect_size'])
        
        # 실용적 의미 (최소 감지 가능 효과)
        mde = 0.01  # 1%p
        practically_meaningful = effect_size > mde
        
        print(f"📊 결과 종합:")
        print(f"  빈도주의 유의성: {'✓' if freq_significant else '✗'} (p = {self.frequentist_results['p_value']:.4f})")
        print(f"  베이지안 의미성: {'✓' if bayes_meaningful else '✗'} (P(효과>1%p) = {self.bayesian_results['prob_meaningful']:.3f})")
        print(f"  실용적 의미성: {'✓' if practically_meaningful else '✗'} (|효과| = {effect_size:.1%}p)")
        print(f"  베이즈 팩터: {self.bayesian_results['bayes_factor']:.2f}")
        
        # 의사결정 로직
        if bayes_meaningful and practically_meaningful:
            if self.bayesian_results['prob_harmful'] < 0.05:
                recommendation = "강력히 권장 - 새 버전 도입"
                confidence = "높음"
            else:
                recommendation = "조건부 권장 - 추가 모니터링 필요"
                confidence = "중간"
        elif freq_significant and practically_meaningful:
            recommendation = "신중한 고려 - 더 많은 증거 수집"
            confidence = "낮음"
        else:
            recommendation = "기각 - 현재 버전 유지"
            confidence = "높음"
        
        print(f"\n🎯 최종 권고사항: {recommendation}")
        print(f"   신뢰도: {confidence}")
        
        # 추가 고려사항
        print(f"\n💡 추가 고려사항:")
        print(f"  - 구현 비용 vs 예상 수익")
        print(f"  - 장기적 사용자 경험 영향")
        print(f"  - 기술적 위험도 평가")
        
        return recommendation, confidence

# =============================================================================
# 프로젝트 3: 의료 진단 모델 불확실성 분석 🏥
# =============================================================================

class MedicalDiagnosisUncertainty:
    """의료 진단 모델의 불확실성 분석"""
    
    def __init__(self):
        self.models = {}
        self.uncertainty_results = {}
        
    def generate_medical_data(self, n_samples=2000):
        """의료 진단 데이터 생성"""
        np.random.seed(42)
        
        # 클래스 불균형: 암 환자 15%, 정상 85%
        n_positive = int(n_samples * 0.15)
        n_negative = n_samples - n_positive
        
        # 특징 생성 (의료 영상의 특징이라고 가정)
        # 양성 사례 (암)
        positive_features = {
            'feature_1': np.random.normal(0.7, 0.2, n_positive),  # 종양 크기
            'feature_2': np.random.normal(0.6, 0.15, n_positive), # 경계 불규칙성
            'feature_3': np.random.normal(0.8, 0.1, n_positive),  # 밀도
            'age': np.random.normal(65, 10, n_positive),
            'gender': np.random.choice([0, 1], n_positive, p=[0.4, 0.6])  # 0: 남성, 1: 여성
        }
        
        # 음성 사례 (정상)
        negative_features = {
            'feature_1': np.random.normal(0.3, 0.15, n_negative),
            'feature_2': np.random.normal(0.2, 0.1, n_negative),
            'feature_3': np.random.normal(0.4, 0.12, n_negative),
            'age': np.random.normal(45, 15, n_negative),
            'gender': np.random.choice([0, 1], n_negative, p=[0.5, 0.5])
        }
        
        # 데이터 결합
        features = []
        labels = []
        
        for i in range(n_positive):
            features.append([
                positive_features['feature_1'][i],
                positive_features['feature_2'][i], 
                positive_features['feature_3'][i],
                positive_features['age'][i],
                positive_features['gender'][i]
            ])
            labels.append(1)  # 양성
            
        for i in range(n_negative):
            features.append([
                negative_features['feature_1'][i],
                negative_features['feature_2'][i],
                negative_features['feature_3'][i], 
                negative_features['age'][i],
                negative_features['gender'][i]
            ])
            labels.append(0)  # 음성
        
        self.X = np.array(features)
        self.y = np.array(labels)
        
        # 특징명
        self.feature_names = ['종양크기', '경계불규칙성', '밀도', '나이', '성별']
        
        print(f"📊 의료 데이터 생성 완료:")
        print(f"  전체 샘플: {n_samples:,}개")
        print(f"  양성 (암): {n_positive:,}개 ({n_positive/n_samples:.1%})")
        print(f"  음성 (정상): {n_negative:,}개 ({n_negative/n_samples:.1%})")
        
        return self.X, self.y
    
    def train_multiple_models(self):
        """여러 모델 학습"""
        print("\n🤖 다중 모델 학습")
        
        # 데이터 분할
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=0.3, random_state=42, stratify=self.y
        )
        
        # 모델들
        models_config = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(random_state=42)
        }
        
        self.X_train, self.X_test = X_train, X_test
        self.y_train, self.y_test = y_train, y_test
        
        # 모델별 학습 및 예측
        for name, model in models_config.items():
            print(f"  {name} 학습 중...")
            
            # 교차검증
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
            
            # 전체 데이터로 학습
            model.fit(X_train, y_train)
            
            # 예측
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            y_pred = model.predict(X_test)
            
            # 성능 메트릭
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            roc_auc = auc(fpr, tpr)
            
            precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
            pr_auc = auc(recall, precision)
            
            cm = confusion_matrix(y_test, y_pred)
            sensitivity = cm[1,1] / (cm[1,1] + cm[1,0])  # 민감도
            specificity = cm[0,0] / (cm[0,0] + cm[0,1])  # 특이도
            
            self.models[name] = {
                'model': model,
                'cv_scores': cv_scores,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'y_pred_proba': y_pred_proba,
                'y_pred': y_pred,
                'fpr': fpr,
                'tpr': tpr,
                'roc_auc': roc_auc,
                'precision': precision,
                'recall': recall, 
                'pr_auc': pr_auc,
                'confusion_matrix': cm,
                'sensitivity': sensitivity,
                'specificity': specificity
            }
            
        print("✓ 모델 학습 완료")
        return self.models
    
    def bootstrap_model_comparison(self, n_bootstrap=1000):
        """부트스트랩을 통한 모델 비교"""
        print("🔄 부트스트랩 모델 성능 비교")
        
        model_names = list(self.models.keys())
        n_test = len(self.y_test)
        
        bootstrap_results = {name: {'auc_scores': [], 'sensitivity_scores': [], 'specificity_scores': []} 
                           for name in model_names}
        
        for i in range(n_bootstrap):
            # 부트스트랩 샘플 생성
            boot_indices = np.random.choice(n_test, n_test, replace=True)
            y_boot = self.y_test[boot_indices]
            
            for name in model_names:
                y_pred_boot = self.models[name]['y_pred_proba'][boot_indices]
                y_pred_class_boot = self.models[name]['y_pred'][boot_indices]
                
                # AUC 계산
                if len(np.unique(y_boot)) > 1:  # 양성/음성 클래스 모두 존재
                    fpr, tpr, _ = roc_curve(y_boot, y_pred_boot)
                    auc_score = auc(fpr, tpr)
                    bootstrap_results[name]['auc_scores'].append(auc_score)
                    
                    # 민감도, 특이도
                    cm = confusion_matrix(y_boot, y_pred_class_boot)
                    if cm.shape == (2, 2):
                        sensitivity = cm[1,1] / (cm[1,1] + cm[1,0]) if (cm[1,1] + cm[1,0]) > 0 else 0
                        specificity = cm[0,0] / (cm[0,0] + cm[0,1]) if (cm[0,0] + cm[0,1]) > 0 else 0
                        bootstrap_results[name]['sensitivity_scores'].append(sensitivity)
                        bootstrap_results[name]['specificity_scores'].append(specificity)
        
        # 통계 계산
        for name in model_names:
            auc_scores = np.array(bootstrap_results[name]['auc_scores'])
            sens_scores = np.array(bootstrap_results[name]['sensitivity_scores'])
            spec_scores = np.array(bootstrap_results[name]['specificity_scores'])
            
            self.models[name]['bootstrap'] = {
                'auc_mean': np.mean(auc_scores),
                'auc_std': np.std(auc_scores),
                'auc_ci': np.percentile(auc_scores, [2.5, 97.5]),
                'sensitivity_mean': np.mean(sens_scores),
                'sensitivity_ci': np.percentile(sens_scores, [2.5, 97.5]),
                'specificity_mean': np.mean(spec_scores),
                'specificity_ci': np.percentile(spec_scores, [2.5, 97.5])
            }
        
        return bootstrap_results
    
    def cost_sensitive_analysis(self):
        """비용-민감 분석"""
        print("💰 비용-민감 분석")
        
        # 의료 진단에서의 비용 매트릭스
        # False Negative (놓친 암)이 False Positive (오진)보다 심각
        cost_matrix = {
            'TN': 0,    # True Negative - 정상을 정상으로
            'FP': 1,    # False Positive - 정상을 암으로 (불필요한 검사/스트레스)
            'FN': 10,   # False Negative - 암을 정상으로 (생명 위험)
            'TP': 0     # True Positive - 암을 암으로
        }
        
        # 최적 임계값 찾기
        optimal_thresholds = {}
        
        for name, model_info in self.models.items():
            y_pred_proba = model_info['y_pred_proba']
            
            thresholds = np.linspace(0, 1, 100)
            costs = []
            
            for threshold in thresholds:
                y_pred_thresh = (y_pred_proba >= threshold).astype(int)
                cm = confusion_matrix(self.y_test, y_pred_thresh)
                
                if cm.shape == (2, 2):
                    tn, fp, fn, tp = cm.ravel()
                    total_cost = (tn * cost_matrix['TN'] + 
                                fp * cost_matrix['FP'] + 
                                fn * cost_matrix['FN'] + 
                                tp * cost_matrix['TP'])
                    costs.append(total_cost)
                else:
                    costs.append(float('inf'))
            
            # 최소 비용 임계값
            min_cost_idx = np.argmin(costs)
            optimal_threshold = thresholds[min_cost_idx]
            min_cost = costs[min_cost_idx]
            
            # 최적 임계값에서의 성능
            y_pred_optimal = (y_pred_proba >= optimal_threshold).astype(int)
            cm_optimal = confusion_matrix(self.y_test, y_pred_optimal)
            
            if cm_optimal.shape == (2, 2):
                tn, fp, fn, tp = cm_optimal.ravel()
                sensitivity_optimal = tp / (tp + fn)
                specificity_optimal = tn / (tn + fp)
                precision_optimal = tp / (tp + fp) if (tp + fp) > 0 else 0
            else:
                sensitivity_optimal = specificity_optimal = precision_optimal = 0
            
            optimal_thresholds[name] = {
                'threshold': optimal_threshold,
                'cost': min_cost,
                'sensitivity': sensitivity_optimal,
                'specificity': specificity_optimal,
                'precision': precision_optimal,
                'confusion_matrix': cm_optimal
            }
        
        self.cost_analysis = optimal_thresholds
        return optimal_thresholds
    
    def visualize_uncertainty(self):
        """불확실성 시각화"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        model_names = list(self.models.keys())
        colors = ['blue', 'red', 'green']
        
        # 1. ROC 곡선 with 신뢰구간
        for i, (name, color) in enumerate(zip(model_names, colors)):
            model_info = self.models[name]
            axes[0,0].plot(model_info['fpr'], model_info['tpr'], 
                          color=color, label=f"{name} (AUC={model_info['roc_auc']:.3f})")
            
            # 부트스트랩 신뢰구간 추가
            if 'bootstrap' in model_info:
                auc_ci = model_info['bootstrap']['auc_ci']
                axes[0,0].fill_between([], [], [], alpha=0.1, color=color,
                                      label=f"95% CI: [{auc_ci[0]:.3f}, {auc_ci[1]:.3f}]")
        
        axes[0,0].plot([0, 1], [0, 1], 'k--', alpha=0.5)
        axes[0,0].set_xlabel('1 - 특이도 (False Positive Rate)')
        axes[0,0].set_ylabel('민감도 (True Positive Rate)')
        axes[0,0].set_title('ROC 곡선 비교')
        axes[0,0].legend()
        
        # 2. AUC 비교 with 신뢰구간
        auc_means = [self.models[name]['bootstrap']['auc_mean'] for name in model_names]
        auc_stds = [self.models[name]['bootstrap']['auc_std'] for name in model_names]
        
        x_pos = np.arange(len(model_names))
        bars = axes[0,1].bar(x_pos, auc_means, yerr=auc_stds, capsize=5, 
                           color=colors, alpha=0.7)
        axes[0,1].set_xlabel('모델')
        axes[0,1].set_ylabel('AUC')
        axes[0,1].set_title('모델별 AUC 비교\n(부트스트랩 95% 신뢰구간)')
        axes[0,1].set_xticks(x_pos)
        axes[0,1].set_xticklabels([name.replace(' ', '\n') for name in model_names], fontsize=10)
        
        # 각 바 위에 신뢰구간 표시
        for i, (bar, name) in enumerate(zip(bars, model_names)):
            ci = self.models[name]['bootstrap']['auc_ci']
            axes[0,1].text(bar.get_x() + bar.get_width()/2., 
                         bar.get_height() + auc_stds[i] + 0.02,
                         f'[{ci[0]:.3f}, {ci[1]:.3f}]',
                         ha='center', va='bottom', fontsize=8)
        
        # 3. 민감도 vs 특이도
        for i, (name, color) in enumerate(zip(model_names, colors)):
            sens = self.models[name]['bootstrap']['sensitivity_mean']
            spec = self.models[name]['bootstrap']['specificity_mean']
            axes[0,2].scatter(1-spec, sens, s=100, color=color, label=name, alpha=0.7)
            
            # 신뢰구간 표시
            sens_ci = self.models[name]['bootstrap']['sensitivity_ci']
            spec_ci = self.models[name]['bootstrap']['specificity_ci']
            axes[0,2].errorbar(1-spec, sens, 
                             xerr=[[spec-spec_ci[0]], [spec_ci[1]-spec]], 
                             yerr=[[sens-sens_ci[0]], [sens_ci[1]-sens]],
                             color=color, alpha=0.5)
        
        axes[0,2].set_xlabel('1 - 특이도')
        axes[0,2].set_ylabel('민감도')
        axes[0,2].set_title('민감도-특이도 트레이드오프')
        axes[0,2].legend()
        axes[0,2].grid(True, alpha=0.3)
        
        # 4. 비용-민감 임계값 분석
        threshold_data = []
        cost_data = []
        sens_data = []
        
        for name in model_names:
            threshold_data.append(self.cost_analysis[name]['threshold'])
            cost_data.append(self.cost_analysis[name]['cost'])
            sens_data.append(self.cost_analysis[name]['sensitivity'])
        
        x_pos = np.arange(len(model_names))
        bars1 = axes[1,0].bar(x_pos - 0.2, threshold_data, 0.4, color=colors, alpha=0.7, label='최적 임계값')
        axes[1,0].set_xlabel('모델')
        axes[1,0].set_ylabel('임계값')
        axes[1,0].set_title('비용 최소화 임계값')
        axes[1,0].set_xticks(x_pos)
        axes[1,0].set_xticklabels([name.replace(' ', '\n') for name in model_names], fontsize=10)
        
        # 값 표시
        for bar, thresh in zip(bars1, threshold_data):
            axes[1,0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                         f'{thresh:.3f}', ha='center', va='bottom', fontsize=9)
        
        # 5. 총 비용 비교
        bars2 = axes[1,1].bar(x_pos, cost_data, color=colors, alpha=0.7)
        axes[1,1].set_xlabel('모델')
        axes[1,1].set_ylabel('총 비용')
        axes[1,1].set_title('최적 임계값에서의 총 비용')
        axes[1,1].set_xticks(x_pos)
        axes[1,1].set_xticklabels([name.replace(' ', '\n') for name in model_names], fontsize=10)
        
        # 값 표시
        for bar, cost in zip(bars2, cost_data):
            axes[1,1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                         f'{cost:.0f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # 6. 모델 불확실성 비교 (예측 분산)
        prediction_vars = []
        for name in model_names:
            y_pred_proba = self.models[name]['y_pred_proba']
            # 예측의 분산을 불확실성의 척도로 사용
            pred_var = np.var(y_pred_proba)
            prediction_vars.append(pred_var)
        
        bars3 = axes[1,2].bar(x_pos, prediction_vars, color=colors, alpha=0.7)
        axes[1,2].set_xlabel('모델')
        axes[1,2].set_ylabel('예측 분산')
        axes[1,2].set_title('모델 불확실성 비교\n(예측 확률의 분산)')
        axes[1,2].set_xticks(x_pos)
        axes[1,2].set_xticklabels([name.replace(' ', '\n') for name in model_names], fontsize=10)
        
        plt.tight_layout()
        plt.show()
        
        # 결과 요약
        print("\n📊 의료 진단 모델 불확실성 분석 결과:")
        print("=" * 60)
        
        for name in model_names:
            model_info = self.models[name]
            cost_info = self.cost_analysis[name]
            
            print(f"\n🏥 {name}:")
            print(f"  AUC: {model_info['bootstrap']['auc_mean']:.3f} "
                  f"(95% CI: [{model_info['bootstrap']['auc_ci'][0]:.3f}, "
                  f"{model_info['bootstrap']['auc_ci'][1]:.3f}])")
            print(f"  민감도: {model_info['bootstrap']['sensitivity_mean']:.3f} "
                  f"(95% CI: [{model_info['bootstrap']['sensitivity_ci'][0]:.3f}, "
                  f"{model_info['bootstrap']['sensitivity_ci'][1]:.3f}])")
            print(f"  특이도: {model_info['bootstrap']['specificity_mean']:.3f} "
                  f"(95% CI: [{model_info['bootstrap']['specificity_ci'][0]:.3f}, "
                  f"{model_info['bootstrap']['specificity_ci'][1]:.3f}])")
            print(f"  최적 임계값: {cost_info['threshold']:.3f}")
            print(f"  최소 비용: {cost_info['cost']:.0f}")
        
        # 최종 추천
        best_auc_idx = np.argmax([self.models[name]['bootstrap']['auc_mean'] for name in model_names])
        best_cost_idx = np.argmin([self.cost_analysis[name]['cost'] for name in model_names])
        
        print(f"\n🎯 권장 모델:")
        print(f"  성능 기준: {model_names[best_auc_idx]}")
        print(f"  비용 기준: {model_names[best_cost_idx]}")
        
        if best_auc_idx == best_cost_idx:
            print(f"  ✓ {model_names[best_auc_idx]}가 성능과 비용 모두 최적")
        else:
            print(f"  ⚠️ 성능과 비용 기준이 다름 - 임상 상황에 따라 선택")

# =============================================================================
# 프로젝트 4: 금융 리스크 모델링 💰  
# =============================================================================

class FinancialRiskModeling:
    """금융 리스크 모델링과 불확실성 정량화"""
    
    def __init__(self):
        self.returns_data = None
        self.portfolio_weights = None
        self.risk_models = {}
        
    def generate_financial_data(self, n_days=1000, n_assets=5):
        """금융 시계열 데이터 생성"""
        np.random.seed(42)
        
        # 자산 이름
        asset_names = ['주식A', '주식B', '채권A', '원자재', '리츠'][:n_assets]
        
        # 각 자산의 연간 수익률과 변동성 (가정)
        annual_returns = [0.08, 0.12, 0.04, 0.10, 0.06][:n_assets]
        annual_volatilities = [0.15, 0.25, 0.08, 0.30, 0.18][:n_assets]
        
        # 상관관계 매트릭스 (가정)
        correlation_matrix = np.array([
            [1.0, 0.7, -0.2, 0.3, 0.5],
            [0.7, 1.0, -0.1, 0.4, 0.6],
            [-0.2, -0.1, 1.0, -0.3, 0.1],
            [0.3, 0.4, -0.3, 1.0, 0.2],
            [0.5, 0.6, 0.1, 0.2, 1.0]
        ])[:n_assets, :n_assets]
        
        # 일간 수익률과 변동성으로 변환
        daily_returns = np.array(annual_returns) / 252
        daily_volatilities = np.array(annual_volatilities) / np.sqrt(252)
        
        # 공분산 매트릭스
        cov_matrix = np.outer(daily_volatilities, daily_volatilities) * correlation_matrix
        
        # 시계열 수익률 생성 (다변량 정규분포)
        returns = np.random.multivariate_normal(daily_returns, cov_matrix, n_days)
        
        # 일부 극단적 사건 추가 (금융 위기 시뮬레이션)
        crisis_days = np.random.choice(n_days, size=int(n_days * 0.02), replace=False)
        for day in crisis_days:
            returns[day] *= np.random.uniform(-3, -1.5, n_assets)  # 큰 손실
        
        self.returns_data = pd.DataFrame(returns, columns=asset_names)
        
        # 누적 수익률 (가격 지수)
        self.price_data = (1 + self.returns_data).cumprod()
        
        print(f"📈 금융 데이터 생성 완료:")
        print(f"  기간: {n_days:,}일")
        print(f"  자산 수: {n_assets}개")
        print(f"  극단 사건: {len(crisis_days)}일")
        
        # 기본 통계
        print(f"\n📊 자산별 통계 (연간 기준):")
        for asset in asset_names:
            daily_ret = self.returns_data[asset]
            annual_ret = daily_ret.mean() * 252
            annual_vol = daily_ret.std() * np.sqrt(252)
            print(f"  {asset}: 수익률 {annual_ret:.1%}, 변동성 {annual_vol:.1%}")
        
        return self.returns_data
    
    def var_estimation(self, confidence_levels=[0.95, 0.99]):
        """VaR (Value at Risk) 추정"""
        print("\n💰 VaR (Value at Risk) 추정")
        
        # 동등 가중 포트폴리오
        n_assets = len(self.returns_data.columns)
        equal_weights = np.ones(n_assets) / n_assets
        portfolio_returns = (self.returns_data * equal_weights).sum(axis=1)
        
        self.portfolio_returns = portfolio_returns
        
        var_results = {}
        
        for confidence in confidence_levels:
            alpha = 1 - confidence
            
            # 1. 역사적 시뮬레이션 VaR
            historical_var = np.percentile(portfolio_returns, alpha * 100)
            
            # 2. 모수적 VaR (정규분포 가정)
            mean_return = portfolio_returns.mean()
            std_return = portfolio_returns.std()
            parametric_var = mean_return + stats.norm.ppf(alpha) * std_return
            
            # 3. 수정된 VaR (왜도와 첨도 고려)
            skewness = stats.skew(portfolio_returns)
            kurtosis = stats.kurtosis(portfolio_returns, fisher=True)
            
            # Cornish-Fisher 확장
            z_alpha = stats.norm.ppf(alpha)
            cf_z = (z_alpha + 
                   (z_alpha**2 - 1) * skewness / 6 +
                   (z_alpha**3 - 3*z_alpha) * kurtosis / 24 -
                   (2*z_alpha**3 - 5*z_alpha) * skewness**2 / 36)
            
            modified_var = mean_return + cf_z * std_return
            
            # 4. 극값 이론 VaR (GPD fitting)
            threshold = np.percentile(portfolio_returns, 10)  # 하위 10%를 극값으로
            exceedances = portfolio_returns[portfolio_returns < threshold] - threshold
            
            if len(exceedances) > 10:
                # GPD 파라미터 추정 (간단한 버전)
                shape = -0.1  # 가정값
                scale = np.std(exceedances)
                
                n_exceedances = len(exceedances)
                n_total = len(portfolio_returns)
                
                # POT (Peaks Over Threshold) VaR
                if shape != 0:
                    pot_var = threshold + (scale / shape) * \
                             (((n_total / n_exceedances) * alpha)**(-shape) - 1)
                else:
                    pot_var = threshold - scale * np.log((n_total / n_exceedances) * alpha)
            else:
                pot_var = historical_var
            
            var_results[confidence] = {
                'historical': historical_var,
                'parametric': parametric_var,
                'modified': modified_var,
                'pot': pot_var
            }
        
        self.var_results = var_results
        
        # 결과 출력
        print(f"\n{'신뢰수준':<8} {'역사적':<10} {'모수적':<10} {'수정된':<10} {'POT':<10}")
        print("-" * 50)
        for conf in confidence_levels:
            results = var_results[conf]
            print(f"{conf:.0%}{'':>4} {results['historical']:<10.1%} {results['parametric']:<10.1%} "
                  f"{results['modified']:<10.1%} {results['pot']:<10.1%}")
        
        return var_results
    
    def portfolio_optimization(self, target_return=0.08):
        """포트폴리오 최적화 (불확실성 고려)"""
        print(f"\n📊 포트폴리오 최적화 (목표수익률: {target_return:.1%})")
        
        # 연간 수익률과 공분산 매트릭스
        annual_returns = self.returns_data.mean() * 252
        annual_cov = self.returns_data.cov() * 252
        
        n_assets = len(annual_returns)
        
        # 1. 전통적 평균-분산 최적화
        def portfolio_volatility(weights):
            return np.sqrt(np.dot(weights.T, np.dot(annual_cov, weights)))
        
        def portfolio_return(weights):
            return np.dot(weights, annual_returns)
        
        # 제약조건
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},  # 가중치 합 = 1
            {'type': 'eq', 'fun': lambda w: portfolio_return(w) - target_return}  # 목표수익률
        ]
        
        bounds = [(0, 1) for _ in range(n_assets)]  # 롱온리 포지션
        
        # 최적화 실행
        initial_weights = np.ones(n_assets) / n_assets
        result = minimize(portfolio_volatility, initial_weights, 
                         method='SLSQP', bounds=bounds, constraints=constraints)
        
        optimal_weights = result.x
        optimal_volatility = portfolio_volatility(optimal_weights)
        
        # 2. 베이지안 블랙-리터만 모델 (간단한 버전)
        # 시장 균형 수익률
        risk_aversion = 3.0
        market_weights = np.ones(n_assets) / n_assets  # 시장 캡 가중치 (단순화)
        equilibrium_returns = risk_aversion * np.dot(annual_cov, market_weights)
        
        # 투자자 견해 (예시: 첫 번째 자산이 5% 추가 수익)
        P = np.zeros((1, n_assets))  # 견해 매트릭스
        P[0, 0] = 1  # 첫 번째 자산
        Q = np.array([0.05])  # 견해 (5% 추가 수익)
        omega = np.array([[0.001]])  # 견해의 불확실성
        
        # 블랙-리터만 수익률
        tau = 0.025  # 스케일링 팩터
        M1 = np.linalg.inv(tau * annual_cov)
        M2 = np.dot(P.T, np.dot(np.linalg.inv(omega), P))
        M3 = np.dot(np.linalg.inv(tau * annual_cov), equilibrium_returns)
        M4 = np.dot(P.T, np.dot(np.linalg.inv(omega), Q))
        
        bl_cov = np.linalg.inv(M1 + M2)
        bl_returns = np.dot(bl_cov, M3 + M4)
        
        # BL 최적화
        def bl_portfolio_volatility(weights):
            return np.sqrt(np.dot(weights.T, np.dot(bl_cov, weights)))
        
        def bl_portfolio_return(weights):
            return np.dot(weights, bl_returns)
        
        bl_constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
            {'type': 'eq', 'fun': lambda w: bl_portfolio_return(w) - target_return}
        ]
        
        bl_result = minimize(bl_portfolio_volatility, initial_weights,
                           method='SLSQP', bounds=bounds, constraints=bl_constraints)
        
        bl_optimal_weights = bl_result.x
        bl_optimal_volatility = bl_portfolio_volatility(bl_optimal_weights)
        
        # 3. 견고한 최적화 (최악의 경우 고려)
        n_scenarios = 1000
        scenario_returns = np.random.multivariate_normal(annual_returns, annual_cov, n_scenarios)
        
        def robust_portfolio_return(weights):
            # 최악의 10% 시나리오에서의 평균 수익률
            scenario_portfolio_returns = np.dot(scenario_returns, weights)
            worst_10_percent = np.percentile(scenario_portfolio_returns, 10)
            return worst_10_percent
        
        # 견고한 최적화 (최악의 경우 수익률 최대화)
        robust_result = minimize(lambda w: -robust_portfolio_return(w), initial_weights,
                               method='SLSQP', bounds=bounds, 
                               constraints=[{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}])
        
        robust_weights = robust_result.x
        robust_volatility = portfolio_volatility(robust_weights)
        robust_return = portfolio_return(robust_weights)
        
        self.optimization_results = {
            'traditional': {
                'weights': optimal_weights,
                'return': target_return,
                'volatility': optimal_volatility
            },
            'black_litterman': {
                'weights': bl_optimal_weights,
                'return': target_return,
                'volatility': bl_optimal_volatility
            },
            'robust': {
                'weights': robust_weights,
                'return': robust_return,
                'volatility': robust_volatility
            }
        }
        
        return self.optimization_results
    
    def monte_carlo_simulation(self, n_simulations=10000, horizon_days=252):
        """몬테카를로 시뮬레이션"""
        print(f"\n🎲 몬테카를로 시뮬레이션 ({n_simulations:,}회, {horizon_days}일)")
        
        # 전통적 최적화 포트폴리오 사용
        optimal_weights = self.optimization_results['traditional']['weights']
        
        # 포트폴리오 통계
        portfolio_mean = np.dot(optimal_weights, self.returns_data.mean())
        portfolio_std = np.sqrt(np.dot(optimal_weights.T, 
                                     np.dot(self.returns_data.cov(), optimal_weights)))
        
        # 시뮬레이션
        simulation_results = []
        
        for _ in range(n_simulations):
            # 일간 수익률 생성
            daily_returns = np.random.normal(portfolio_mean, portfolio_std, horizon_days)
            
            # 누적 수익률
            cumulative_return = np.prod(1 + daily_returns) - 1
            simulation_results.append(cumulative_return)
        
        simulation_results = np.array(simulation_results)
        
        # 통계 계산
        mean_return = np.mean(simulation_results)
        std_return = np.std(simulation_results)
        var_95 = np.percentile(simulation_results, 5)
        var_99 = np.percentile(simulation_results, 1)
        cvar_95 = np.mean(simulation_results[simulation_results <= var_95])  # Expected Shortfall
        
        # 손실 확률
        prob_loss = np.mean(simulation_results < 0)
        prob_large_loss = np.mean(simulation_results < -0.2)  # 20% 이상 손실
        
        self.simulation_results = {
            'returns': simulation_results,
            'mean': mean_return,
            'std': std_return,
            'var_95': var_95,
            'var_99': var_99,
            'cvar_95': cvar_95,
            'prob_loss': prob_loss,
            'prob_large_loss': prob_large_loss,
            'horizon_days': horizon_days
        }
        
        print(f"\n📊 시뮬레이션 결과 ({horizon_days}일 투자기간):")
        print(f"  평균 수익률: {mean_return:.1%}")
        print(f"  표준편차: {std_return:.1%}")
        print(f"  95% VaR: {var_95:.1%}")
        print(f"  99% VaR: {var_99:.1%}")
        print(f"  95% CVaR (Expected Shortfall): {cvar_95:.1%}")
        print(f"  손실 확률: {prob_loss:.1%}")
        print(f"  20% 이상 손실 확률: {prob_large_loss:.1%}")
        
        return self.simulation_results
    
    def visualize_risk_analysis(self):
        """리스크 분석 시각화"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. 포트폴리오 수익률 시계열
        portfolio_returns = (self.returns_data * self.optimization_results['traditional']['weights']).sum(axis=1)
        cumulative_returns = (1 + portfolio_returns).cumprod()
        
        axes[0,0].plot(cumulative_returns.index, cumulative_returns.values)
        axes[0,0].set_title('포트폴리오 누적 수익률')
        axes[0,0].set_xlabel('일')
        axes[0,0].set_ylabel('누적 수익률')
        axes[0,0].grid(True, alpha=0.3)
        
        # 2. 수익률 분포와 VaR
        axes[0,1].hist(portfolio_returns, bins=50, density=True, alpha=0.7, color='skyblue')
        
        for conf in [0.95, 0.99]:
            var_val = self.var_results[conf]['historical']
            axes[0,1].axvline(var_val, color='red', linestyle='--', 
                            label=f'{conf:.0%} VaR: {var_val:.1%}')
        
        axes[0,1].set_xlabel('일간 수익률')
        axes[0,1].set_ylabel('밀도')
        axes[0,1].set_title('수익률 분포와 VaR')
        axes[0,1].legend()
        
        # 3. VaR 방법 비교
        methods = ['역사적', '모수적', '수정된', 'POT']
        var_95_values = [self.var_results[0.95][key] for key in ['historical', 'parametric', 'modified', 'pot']]
        
        bars = axes[0,2].bar(methods, var_95_values, color=['skyblue', 'lightcoral', 'lightgreen', 'orange'], alpha=0.7)
        axes[0,2].set_ylabel('95% VaR')
        axes[0,2].set_title('VaR 방법론 비교')
        axes[0,2].tick_params(axis='x', rotation=45)
        
        # 값 표시
        for bar, val in zip(bars, var_95_values):
            axes[0,2].text(bar.get_x() + bar.get_width()/2., val - 0.002,
                         f'{val:.1%}', ha='center', va='top', fontweight='bold')
        
        # 4. 포트폴리오 가중치 비교
        methods = ['전통적', 'BL', '견고한']
        n_assets = len(self.returns_data.columns)
        asset_names = self.returns_data.columns
        
        x = np.arange(len(asset_names))
        width = 0.25
        
        for i, method in enumerate(['traditional', 'black_litterman', 'robust']):
            weights = self.optimization_results[method]['weights']
            bars = axes[1,0].bar(x + i*width, weights, width, label=methods[i], alpha=0.7)
        
        axes[1,0].set_xlabel('자산')
        axes[1,0].set_ylabel('가중치')
        axes[1,0].set_title('최적화 방법별 포트폴리오 가중치')
        axes[1,0].set_xticks(x + width)
        axes[1,0].set_xticklabels([name.replace('주식', '주\n식').replace('채권', '채\n권') for name in asset_names])
        axes[1,0].legend()
        
        # 5. 몬테카를로 시뮬레이션 결과
        simulation_returns = self.simulation_results['returns']
        
        axes[1,1].hist(simulation_returns, bins=50, density=True, alpha=0.7, color='lightgreen')
        axes[1,1].axvline(self.simulation_results['mean'], color='blue', linestyle='-', 
                        label=f'평균: {self.simulation_results["mean"]:.1%}')
        axes[1,1].axvline(self.simulation_results['var_95'], color='red', linestyle='--',
                        label=f'95% VaR: {self.simulation_results["var_95"]:.1%}')
        axes[1,1].axvline(self.simulation_results['cvar_95'], color='darkred', linestyle=':',
                        label=f'95% CVaR: {self.simulation_results["cvar_95"]:.1%}')
        
        axes[1,1].set_xlabel(f'{self.simulation_results["horizon_days"]}일 수익률')
        axes[1,1].set_ylabel('밀도')
        axes[1,1].set_title('몬테카를로 시뮬레이션 결과')
        axes[1,1].legend()
        
        # 6. 리스크-수익률 관계
        methods = ['전통적', 'BL', '견고한']
        returns = [self.optimization_results[method]['return'] for method in ['traditional', 'black_litterman', 'robust']]
        volatilities = [self.optimization_results[method]['volatility'] for method in ['traditional', 'black_litterman', 'robust']]
        
        colors = ['blue', 'red', 'green']
        for i, (method, ret, vol, color) in enumerate(zip(methods, returns, volatilities, colors)):
            axes[1,2].scatter(vol, ret, s=100, color=color, label=method, alpha=0.7)
            axes[1,2].annotate(method, (vol, ret), xytext=(5, 5), textcoords='offset points')
        
        axes[1,2].set_xlabel('연간 변동성')
        axes[1,2].set_ylabel('연간 수익률')
        axes[1,2].set_title('리스크-수익률 관계')
        axes[1,2].grid(True, alpha=0.3)
        axes[1,2].legend()
        
        plt.tight_layout()
        plt.show()
        
        # 최종 권고사항
        print(f"\n🎯 포트폴리오 권고사항:")
        print(f"=" * 50)
        
        # 리스크 수준별 권고
        risk_tolerance = {
            '보수적': self.optimization_results['black_litterman'],
            '균형잡힌': self.optimization_results['traditional'],
            '공격적': self.optimization_results['robust']
        }
        
        for risk_type, portfolio in risk_tolerance.items():
            print(f"\n{risk_type} 투자자:")
            print(f"  예상 수익률: {portfolio['return']:.1%}")
            print(f"  예상 변동성: {portfolio['volatility']:.1%}")
            print(f"  주요 자산:")
            
            top_weights = sorted(enumerate(portfolio['weights']), key=lambda x: x[1], reverse=True)[:3]
            for idx, weight in top_weights:
                if weight > 0.1:  # 10% 이상인 자산만
                    print(f"    {self.returns_data.columns[idx]}: {weight:.1%}")

def run_all_projects():
    """모든 프로젝트 실행"""
    print("🚀 Week 3 종합 프로젝트 시작!")
    print("=" * 60)
    
    # 프로젝트 1: 베이지안 고객 분석
    print("\n" + "🛒" * 20 + " 프로젝트 1: 베이지안 고객 행동 분석 " + "🛒" * 20)
    customer_analysis = BayesianCustomerAnalysis()
    customer_data = customer_analysis.generate_customer_data(1000)
    clv_results = customer_analysis.bayesian_clv_model()
    predictions = customer_analysis.predict_future_behavior()
    customer_analysis.visualize_results()
    
    input("계속하려면 엔터를 누르세요...")
    
    # 프로젝트 2: A/B 테스트
    print("\n" + "🧪" * 20 + " 프로젝트 2: 완전한 A/B 테스트 분석 " + "🧪" * 20)
    ab_test = ComprehensiveABTest()
    experiment_design = ab_test.design_experiment()
    experiment_data = ab_test.generate_experiment_data()
    freq_results = ab_test.frequentist_analysis()
    bayes_results = ab_test.bayesian_analysis()
    correction_results = ab_test.multiple_comparison_correction()
    recommendation = ab_test.make_recommendation()
    
    input("계속하려면 엔터를 누르세요...")
    
    # 프로젝트 3: 의료 진단
    print("\n" + "🏥" * 20 + " 프로젝트 3: 의료 진단 모델 불확실성 분석 " + "🏥" * 20)
    medical_analysis = MedicalDiagnosisUncertainty()
    X, y = medical_analysis.generate_medical_data(2000)
    models = medical_analysis.train_multiple_models()
    bootstrap_results = medical_analysis.bootstrap_model_comparison()
    cost_analysis = medical_analysis.cost_sensitive_analysis()
    medical_analysis.visualize_uncertainty()
    
    input("계속하려면 엔터를 누르세요...")
    
    # 프로젝트 4: 금융 리스크
    print("\n" + "💰" * 20 + " 프로젝트 4: 금융 리스크 모델링 " + "💰" * 20)
    risk_model = FinancialRiskModeling()
    returns_data = risk_model.generate_financial_data(1000, 5)
    var_results = risk_model.var_estimation()
    optimization_results = risk_model.portfolio_optimization()
    simulation_results = risk_model.monte_carlo_simulation()
    risk_model.visualize_risk_analysis()
    
    print("\n" + "🎉" * 60)
    print("🎯 Week 3 종합 프로젝트 완료!")
    print("=" * 60)
    print("\n✅ 완료된 프로젝트:")
    print("  1. 🛒 베이지안 고객 행동 분석 - CLV 모델링과 예측")
    print("  2. 🧪 완전한 A/B 테스트 분석 - 다중 비교와 의사결정")
    print("  3. 🏥 의료 진단 모델 불확실성 - 성능 평가와 비용 분석")
    print("  4. 💰 금융 리스크 모델링 - VaR과 포트폴리오 최적화")
    
    print("\n🎓 습득한 핵심 역량:")
    print("  ✓ 베이지안 추론과 MCMC 활용")
    print("  ✓ 가설검정과 다중 비교 보정")  
    print("  ✓ 부트스트랩과 불확실성 정량화")
    print("  ✓ 비모수 통계와 견고한 방법")
    print("  ✓ 실무 중심 의사결정 지원")
    
    print(f"\n🚀 축하합니다! Week 3 확률과 통계를 완전히 마스터했습니다!")

if __name__ == "__main__":
    run_all_projects()