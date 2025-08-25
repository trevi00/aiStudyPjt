"""
머신러닝 중급 과정 - Week 2: 나이브 베이즈 (Naive Bayes)

학습 목표:
1. 베이즈 정리와 조건부 독립성 가정 이해
2. 가우시안, 다항, 베르누이 나이브 베이즈 구현
3. 텍스트 분류와 감정 분석 실습
4. 라플라스 평활화의 효과 분석

작성자: AI 튜터
작성일: 2025년
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re
from sklearn.datasets import load_iris, fetch_20newsgroups, make_classification
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = ['Malgun Gothic', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class NaiveBayesTutorial:
    """나이브 베이즈 학습을 위한 종합 클래스"""
    
    def __init__(self):
        """초기화"""
        self.models = {}
        self.results = {}
        
    def demonstrate_bayes_theorem(self):
        """베이즈 정리 기본 개념 설명"""
        print("=" * 60)
        print("🎯 베이즈 정리와 나이브 베이즈의 핵심 아이디어")
        print("=" * 60)
        
        print("\n📚 베이즈 정리:")
        print("   P(A|B) = P(B|A) × P(A) / P(B)")
        print("   • P(A|B): 사후 확률 (B가 관찰된 후 A의 확률)")
        print("   • P(B|A): 우도 (A가 주어졌을 때 B의 확률)")
        print("   • P(A): 사전 확률 (A의 확률)")
        print("   • P(B): 정규화 상수")
        
        print("\n🤖 나이브 베이즈 분류:")
        print("   P(클래스|특성들) = P(특성들|클래스) × P(클래스) / P(특성들)")
        print("   '나이브' 가정: 특성들이 조건부 독립")
        print("   P(x1,x2,...,xn|클래스) = P(x1|클래스) × P(x2|클래스) × ... × P(xn|클래스)")
        
        # 간단한 예시로 설명
        print("\n💡 실생활 예시: 스팸 메일 분류")
        
        # 가상의 이메일 데이터
        emails = {
            '스팸': [
                '무료 상품 당첨 축하합니다',
                '지금 바로 클릭하세요 돈벌기',
                '특별 할인 무료 배송',
                '당첨 축하 무료 선물'
            ],
            '정상': [
                '회의 일정을 확인해주세요',
                '프로젝트 보고서 첨부합니다',
                '내일 점심 약속 어떠세요',
                '생일 축하합니다'
            ]
        }
        
        # 단어 빈도 계산
        spam_words = []
        normal_words = []
        
        for email in emails['스팸']:
            spam_words.extend(email.split())
        for email in emails['정상']:
            normal_words.extend(email.split())
            
        spam_word_count = Counter(spam_words)
        normal_word_count = Counter(normal_words)
        
        # 확률 계산 예시
        print(f"\n📊 단어별 출현 빈도:")
        print(f"  스팸에서 '무료': {spam_word_count['무료']}회")
        print(f"  정상에서 '무료': {normal_word_count.get('무료', 0)}회")
        
        # 새로운 이메일 분류 예시
        test_email = "무료 선물을 받으세요"
        print(f"\n🔍 새 이메일 분류: '{test_email}'")
        
        # 사전 확률
        P_spam = 0.5  # 50% 가정
        P_normal = 0.5
        
        # 우도 계산 (단순화)
        words = test_email.split()
        spam_likelihood = 1
        normal_likelihood = 1
        
        for word in words:
            spam_prob = (spam_word_count.get(word, 0) + 1) / (len(spam_words) + len(set(spam_words + normal_words)))
            normal_prob = (normal_word_count.get(word, 0) + 1) / (len(normal_words) + len(set(spam_words + normal_words)))
            spam_likelihood *= spam_prob
            normal_likelihood *= normal_prob
            
        spam_score = spam_likelihood * P_spam
        normal_score = normal_likelihood * P_normal
        
        print(f"  스팸 점수: {spam_score:.6f}")
        print(f"  정상 점수: {normal_score:.6f}")
        print(f"  예측: {'스팸' if spam_score > normal_score else '정상'}")
        
    def gaussian_naive_bayes_demo(self):
        """가우시안 나이브 베이즈 시연"""
        print("\n" + "=" * 60)
        print("📊 가우시안 나이브 베이즈 (연속형 특성)")
        print("=" * 60)
        
        # 아이리스 데이터셋 로드
        iris = load_iris()
        X, y = iris.data, iris.target
        
        # 훈련/테스트 분할
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        # 가우시안 나이브 베이즈 모델 훈련
        gnb = GaussianNB()
        gnb.fit(X_train, y_train)
        
        # 예측
        y_pred = gnb.predict(X_test)
        y_pred_proba = gnb.predict_proba(X_test)
        
        print(f"📈 가우시안 나이브 베이즈 성능:")
        print(f"  정확도: {accuracy_score(y_test, y_pred):.4f}")
        
        # 각 클래스별 가우시안 분포 매개변수 출력
        print(f"\n📊 클래스별 가우시안 분포 매개변수:")
        feature_names = iris.feature_names
        target_names = iris.target_names
        
        for i, target in enumerate(target_names):
            print(f"\n  {target}:")
            for j, feature in enumerate(feature_names):
                mean = gnb.theta_[i, j]
                var = gnb.var_[i, j]
                print(f"    {feature}: 평균={mean:.3f}, 분산={var:.3f}")
        
        # 특성별 분포 시각화
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.ravel()
        
        for i, feature_name in enumerate(feature_names):
            ax = axes[i]
            
            for j, target in enumerate(target_names):
                mask = y == j
                data = X[mask, i]
                ax.hist(data, alpha=0.6, label=target, bins=15, density=True)
                
                # 가우시안 분포 곡선 그리기
                x_range = np.linspace(data.min(), data.max(), 100)
                mean = gnb.theta_[j, i]
                var = gnb.var_[j, i]
                gaussian = (1/np.sqrt(2*np.pi*var)) * np.exp(-0.5*(x_range-mean)**2/var)
                ax.plot(x_range, gaussian, '--', linewidth=2)
            
            ax.set_title(f'{feature_name}')
            ax.set_xlabel('값')
            ax.set_ylabel('밀도')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # 예측 확률 시각화
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        conf_matrix = confusion_matrix(y_test, y_pred)
        sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                   xticklabels=target_names, yticklabels=target_names)
        plt.title('혼동 행렬')
        plt.xlabel('예측')
        plt.ylabel('실제')
        
        plt.subplot(1, 2, 2)
        # 첫 번째 테스트 샘플의 예측 확률
        sample_proba = y_pred_proba[0]
        plt.bar(target_names, sample_proba)
        plt.title('첫 번째 샘플의 예측 확률')
        plt.ylabel('확률')
        plt.ylim(0, 1)
        for i, prob in enumerate(sample_proba):
            plt.text(i, prob + 0.01, f'{prob:.3f}', ha='center')
        
        plt.tight_layout()
        plt.show()
        
        self.models['gaussian_nb'] = gnb
        
    def multinomial_naive_bayes_demo(self):
        """다항 나이브 베이즈 시연 - 텍스트 분류"""
        print("\n" + "=" * 60)
        print("📝 다항 나이브 베이즈 (텍스트 분류)")
        print("=" * 60)
        
        # 20 뉴스그룹 데이터셋의 일부 카테고리 사용
        categories = ['alt.atheism', 'soc.religion.christian', 'comp.graphics', 'sci.med']
        
        print("📰 20 뉴스그룹 데이터셋 로딩...")
        newsgroups_train = fetch_20newsgroups(subset='train', categories=categories, 
                                            shuffle=True, random_state=42)
        newsgroups_test = fetch_20newsgroups(subset='test', categories=categories,
                                           shuffle=True, random_state=42)
        
        print(f"  훈련 샘플: {len(newsgroups_train.data)}")
        print(f"  테스트 샘플: {len(newsgroups_test.data)}")
        print(f"  카테고리: {newsgroups_train.target_names}")
        
        # 텍스트 전처리 및 벡터화
        vectorizer = CountVectorizer(max_features=1000, stop_words='english')
        X_train_counts = vectorizer.fit_transform(newsgroups_train.data)
        X_test_counts = vectorizer.transform(newsgroups_test.data)
        
        print(f"\n📊 특성 벡터화 결과:")
        print(f"  어휘 크기: {len(vectorizer.vocabulary_)}")
        print(f"  훈련 데이터 형태: {X_train_counts.shape}")
        
        # 다항 나이브 베이즈 모델 훈련
        mnb = MultinomialNB(alpha=1.0)  # 라플라스 평활화
        mnb.fit(X_train_counts, newsgroups_train.target)
        
        # 예측
        y_pred = mnb.predict(X_test_counts)
        accuracy = accuracy_score(newsgroups_test.target, y_pred)
        
        print(f"\n🎯 다항 나이브 베이즈 성능:")
        print(f"  정확도: {accuracy:.4f}")
        
        # 상세 분류 리포트
        print(f"\n📋 분류 리포트:")
        print(classification_report(newsgroups_test.target, y_pred, 
                                  target_names=newsgroups_train.target_names))
        
        # 각 클래스별 가장 특징적인 단어들 찾기
        feature_names = vectorizer.get_feature_names_out()
        
        print(f"\n🔍 각 카테고리별 특징 단어 (상위 10개):")
        for i, category in enumerate(newsgroups_train.target_names):
            # 로그 확률에서 가장 높은 단어들
            log_prob = mnb.feature_log_prob_[i]
            top_indices = log_prob.argsort()[-10:][::-1]
            top_words = [feature_names[idx] for idx in top_indices]
            print(f"  {category:25}: {', '.join(top_words)}")
        
        # 라플라스 평활화 효과 분석
        self._analyze_smoothing_effect(X_train_counts, newsgroups_train.target,
                                     X_test_counts, newsgroups_test.target)
        
        self.models['multinomial_nb'] = mnb
        self.vectorizer = vectorizer
        
    def _analyze_smoothing_effect(self, X_train, y_train, X_test, y_test):
        """라플라스 평활화 효과 분석"""
        print(f"\n📈 라플라스 평활화(alpha) 효과 분석:")
        
        alpha_values = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
        train_scores = []
        test_scores = []
        
        for alpha in alpha_values:
            mnb = MultinomialNB(alpha=alpha)
            mnb.fit(X_train, y_train)
            
            train_score = mnb.score(X_train, y_train)
            test_score = mnb.score(X_test, y_test)
            
            train_scores.append(train_score)
            test_scores.append(test_score)
            
        # 시각화
        plt.figure(figsize=(10, 6))
        plt.plot(alpha_values, train_scores, 'o-', label='훈련 정확도', linewidth=2)
        plt.plot(alpha_values, test_scores, 's-', label='테스트 정확도', linewidth=2)
        plt.xlabel('Alpha (평활화 매개변수)')
        plt.ylabel('정확도')
        plt.title('라플라스 평활화가 성능에 미치는 영향')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xscale('log')
        plt.show()
        
        # 최적 alpha 찾기
        best_alpha_idx = np.argmax(test_scores)
        best_alpha = alpha_values[best_alpha_idx]
        best_score = test_scores[best_alpha_idx]
        
        print(f"  최적 alpha: {best_alpha} (테스트 정확도: {best_score:.4f})")
        
    def bernoulli_naive_bayes_demo(self):
        """베르누이 나이브 베이즈 시연"""
        print("\n" + "=" * 60)
        print("🎲 베르누이 나이브 베이즈 (이진 특성)")
        print("=" * 60)
        
        # 텍스트 데이터를 이진 특성으로 변환
        print("📝 이진 특성 벡터화 (단어 존재/부재)...")
        
        # 간단한 스팸 메일 데이터셋 생성
        spam_emails = [
            "win money now click here free",
            "congratulations you won lottery claim prize",
            "free viagra pills discount offer",
            "urgent business proposal money transfer",
            "click here win cash prize immediately"
        ]
        
        normal_emails = [
            "meeting scheduled for tomorrow afternoon",
            "project report attached please review",
            "lunch appointment next week available",
            "conference call rescheduled to friday",
            "birthday party invitation this weekend"
        ]
        
        # 데이터 준비
        all_emails = spam_emails + normal_emails
        labels = [1] * len(spam_emails) + [0] * len(normal_emails)  # 1: 스팸, 0: 정상
        
        # 더 많은 데이터 생성
        np.random.seed(42)
        expanded_emails = []
        expanded_labels = []
        
        # 기존 이메일들을 조합하여 더 많은 데이터 생성
        spam_words = set()
        normal_words = set()
        
        for email in spam_emails:
            spam_words.update(email.split())
        for email in normal_emails:
            normal_words.update(email.split())
            
        # 추가 데이터 생성
        for _ in range(50):
            if np.random.random() < 0.5:  # 스팸 생성
                words = np.random.choice(list(spam_words), size=np.random.randint(3, 8), replace=True)
                expanded_emails.append(' '.join(words))
                expanded_labels.append(1)
            else:  # 정상 메일 생성
                words = np.random.choice(list(normal_words), size=np.random.randint(3, 8), replace=True)
                expanded_emails.append(' '.join(words))
                expanded_labels.append(0)
        
        all_emails.extend(expanded_emails)
        labels.extend(expanded_labels)
        
        # 이진 벡터화 (단어의 존재/부재만 고려)
        binary_vectorizer = CountVectorizer(binary=True, max_features=50)
        X_binary = binary_vectorizer.fit_transform(all_emails)
        y = np.array(labels)
        
        print(f"  총 이메일 수: {len(all_emails)}")
        print(f"  어휘 크기: {X_binary.shape[1]}")
        print(f"  스팸 비율: {(y == 1).mean():.2f}")
        
        # 훈련/테스트 분할
        X_train, X_test, y_train, y_test = train_test_split(
            X_binary, y, test_size=0.3, random_state=42, stratify=y
        )
        
        # 베르누이 나이브 베이즈 vs 다항 나이브 베이즈 비교
        models = {
            'BernoulliNB': BernoulliNB(alpha=1.0),
            'MultinomialNB': MultinomialNB(alpha=1.0)
        }
        
        results = {}
        for name, model in models.items():
            model.fit(X_train, y_train)
            train_acc = model.score(X_train, y_train)
            test_acc = model.score(X_test, y_test)
            
            results[name] = {
                'train_accuracy': train_acc,
                'test_accuracy': test_acc,
                'model': model
            }
            
            print(f"\n🎯 {name} 성능:")
            print(f"  훈련 정확도: {train_acc:.4f}")
            print(f"  테스트 정확도: {test_acc:.4f}")
        
        # 특성별 확률 비교 시각화
        feature_names = binary_vectorizer.get_feature_names_out()
        
        plt.figure(figsize=(15, 6))
        
        for i, (name, result) in enumerate(results.items()):
            plt.subplot(1, 2, i+1)
            model = result['model']
            
            if hasattr(model, 'feature_log_prob_'):
                # 스팸 클래스에서 각 단어의 확률
                spam_probs = np.exp(model.feature_log_prob_[1])
                normal_probs = np.exp(model.feature_log_prob_[0])
                
                # 상위 15개 특징적인 단어 선택
                spam_diff = spam_probs - normal_probs
                top_spam_indices = spam_diff.argsort()[-15:][::-1]
                
                top_words = [feature_names[idx] for idx in top_spam_indices]
                spam_vals = [spam_probs[idx] for idx in top_spam_indices]
                normal_vals = [normal_probs[idx] for idx in top_spam_indices]
                
                x = np.arange(len(top_words))
                width = 0.35
                
                plt.bar(x - width/2, spam_vals, width, label='스팸', alpha=0.8)
                plt.bar(x + width/2, normal_vals, width, label='정상', alpha=0.8)
                
                plt.xlabel('단어')
                plt.ylabel('확률')
                plt.title(f'{name} - 단어별 조건부 확률')
                plt.xticks(x, top_words, rotation=45)
                plt.legend()
                plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        self.models['bernoulli_nb'] = results['BernoulliNB']['model']
        
    def sentiment_analysis_project(self):
        """감정 분석 프로젝트"""
        print("\n" + "=" * 60)
        print("💭 실전 프로젝트: 영화 리뷰 감정 분석")
        print("=" * 60)
        
        # 간단한 영화 리뷰 데이터셋 생성
        positive_reviews = [
            "this movie is absolutely fantastic and amazing",
            "brilliant performance by all actors wonderful story",
            "excellent cinematography and outstanding direction",
            "loved every minute of this masterpiece film",
            "incredible acting and beautiful storyline perfect",
            "amazing visual effects and great character development",
            "outstanding movie with brilliant performances throughout",
            "wonderful film that exceeded all my expectations",
            "fantastic story with excellent acting and direction",
            "beautiful movie with incredible emotional depth"
        ]
        
        negative_reviews = [
            "terrible movie with poor acting and bad story",
            "boring film that wasted my time completely",
            "awful direction and terrible screenplay writing",
            "disappointing movie with weak character development",
            "horrible acting and confusing plot structure",
            "worst movie ever seen terrible in every way",
            "boring storyline with poor visual effects",
            "disappointing film with terrible dialogue writing",
            "awful movie that completely failed my expectations",
            "terrible acting and boring plot development"
        ]
        
        # 데이터 확장
        np.random.seed(42)
        
        # 긍정/부정 키워드
        positive_words = ["amazing", "fantastic", "excellent", "brilliant", "wonderful", 
                         "outstanding", "incredible", "beautiful", "perfect", "great"]
        negative_words = ["terrible", "awful", "horrible", "boring", "disappointing", 
                         "worst", "poor", "bad", "weak", "failed"]
        
        # 추가 리뷰 생성
        for _ in range(90):
            if np.random.random() < 0.5:  # 긍정 리뷰
                words = np.random.choice(positive_words, size=np.random.randint(3, 7), replace=True)
                review = "movie " + " ".join(words) + " film"
                positive_reviews.append(review)
            else:  # 부정 리뷰
                words = np.random.choice(negative_words, size=np.random.randint(3, 7), replace=True)
                review = "movie " + " ".join(words) + " film"
                negative_reviews.append(review)
        
        # 전체 데이터셋 구성
        all_reviews = positive_reviews + negative_reviews
        sentiments = [1] * len(positive_reviews) + [0] * len(negative_reviews)  # 1: 긍정, 0: 부정
        
        print(f"📊 데이터셋 정보:")
        print(f"  총 리뷰 수: {len(all_reviews)}")
        print(f"  긍정 리뷰: {len(positive_reviews)}개")
        print(f"  부정 리뷰: {len(negative_reviews)}개")
        
        # 훈련/테스트 분할
        X_train, X_test, y_train, y_test = train_test_split(
            all_reviews, sentiments, test_size=0.2, random_state=42, stratify=sentiments
        )
        
        # 다양한 벡터화 방법과 나이브 베이즈 모델 조합 실험
        vectorizers = {
            'Count': CountVectorizer(max_features=1000, stop_words='english'),
            'TF-IDF': TfidfVectorizer(max_features=1000, stop_words='english'),
            'Binary': CountVectorizer(binary=True, max_features=1000, stop_words='english')
        }
        
        models = {
            'MultinomialNB': MultinomialNB(alpha=1.0),
            'BernoulliNB': BernoulliNB(alpha=1.0)
        }
        
        # 모든 조합 실험
        results = []
        
        for vec_name, vectorizer in vectorizers.items():
            X_train_vec = vectorizer.fit_transform(X_train)
            X_test_vec = vectorizer.transform(X_test)
            
            for model_name, model in models.items():
                # TF-IDF는 MultinomialNB와만 호환 (음수 값 문제)
                if vec_name == 'TF-IDF' and model_name == 'BernoulliNB':
                    continue
                    
                try:
                    model.fit(X_train_vec, y_train)
                    train_acc = model.score(X_train_vec, y_train)
                    test_acc = model.score(X_test_vec, y_test)
                    
                    # 교차검증
                    cv_scores = cross_val_score(model, X_train_vec, y_train, cv=5)
                    
                    results.append({
                        'Vectorizer': vec_name,
                        'Model': model_name,
                        'Train_Acc': f"{train_acc:.4f}",
                        'Test_Acc': f"{test_acc:.4f}",
                        'CV_Mean': f"{cv_scores.mean():.4f}",
                        'CV_Std': f"{cv_scores.std():.4f}"
                    })
                except:
                    continue
        
        # 결과 표시
        results_df = pd.DataFrame(results)
        print(f"\n🎯 모델 성능 비교:")
        print(results_df.to_string(index=False))
        
        # 최고 성능 모델로 상세 분석
        best_vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        best_model = MultinomialNB(alpha=1.0)
        
        X_train_best = best_vectorizer.fit_transform(X_train)
        X_test_best = best_vectorizer.transform(X_test)
        
        best_model.fit(X_train_best, y_train)
        y_pred = best_model.predict(X_test_best)
        y_pred_proba = best_model.predict_proba(X_test_best)
        
        print(f"\n📋 최고 성능 모델 상세 분석:")
        print(classification_report(y_test, y_pred, target_names=['부정', '긍정']))
        
        # 특징적인 단어들 분석
        feature_names = best_vectorizer.get_feature_names_out()
        
        # 각 클래스별 가장 특징적인 단어
        log_prob_diff = best_model.feature_log_prob_[1] - best_model.feature_log_prob_[0]
        
        # 긍정적 단어 (높은 차이)
        positive_indices = log_prob_diff.argsort()[-20:][::-1]
        positive_words = [feature_names[idx] for idx in positive_indices]
        
        # 부정적 단어 (낮은 차이)
        negative_indices = log_prob_diff.argsort()[:20]
        negative_words = [feature_names[idx] for idx in negative_indices]
        
        print(f"\n🔍 특징 단어 분석:")
        print(f"  긍정 단어: {', '.join(positive_words[:10])}")
        print(f"  부정 단어: {', '.join(negative_words[:10])}")
        
        # 새로운 리뷰 예측 예시
        new_reviews = [
            "this movie is absolutely amazing and fantastic",
            "terrible film with awful acting and boring story",
            "okay movie nothing special but not bad either"
        ]
        
        print(f"\n🔮 새로운 리뷰 예측:")
        for review in new_reviews:
            review_vec = best_vectorizer.transform([review])
            pred = best_model.predict(review_vec)[0]
            proba = best_model.predict_proba(review_vec)[0]
            sentiment = "긍정" if pred == 1 else "부정"
            confidence = max(proba)
            
            print(f"  '{review}'")
            print(f"    → {sentiment} (신뢰도: {confidence:.3f})")
        
        self.models['sentiment_model'] = best_model
        self.sentiment_vectorizer = best_vectorizer
        
    def naive_bayes_comparison(self):
        """나이브 베이즈 변형들 비교"""
        print("\n" + "=" * 60)
        print("⚖️ 나이브 베이즈 변형들 비교 분석")
        print("=" * 60)
        
        # 다양한 타입의 데이터셋에서 성능 비교
        datasets = {}
        
        # 1. 연속형 데이터 (가우시안에 적합)
        X_gaussian, y_gaussian = make_classification(
            n_samples=1000, n_features=10, n_classes=3, n_redundant=0, 
            n_informative=10, random_state=42
        )
        datasets['연속형 (가우시안)'] = (X_gaussian, y_gaussian)
        
        # 2. 카운트 데이터 (다항에 적합)
        np.random.seed(42)
        X_count = np.random.poisson(2, size=(1000, 20))  # 포아송 분포
        y_count = (X_count.sum(axis=1) > X_count.sum(axis=1).median()).astype(int)
        datasets['카운트 (다항)'] = (X_count, y_count)
        
        # 3. 이진 데이터 (베르누이에 적합)
        X_binary = np.random.binomial(1, 0.3, size=(1000, 15))
        y_binary = (X_binary.sum(axis=1) > 4).astype(int)
        datasets['이진 (베르누이)'] = (X_binary, y_binary)
        
        # 각 데이터셋에서 모든 나이브 베이즈 모델 성능 비교
        models = {
            'GaussianNB': GaussianNB(),
            'MultinomialNB': MultinomialNB(alpha=1.0),
            'BernoulliNB': BernoulliNB(alpha=1.0)
        }
        
        comparison_results = []
        
        for dataset_name, (X, y) in datasets.items():
            print(f"\n📊 {dataset_name} 데이터셋:")
            print(f"  크기: {X.shape}")
            print(f"  클래스 분포: {np.bincount(y)}")
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.3, random_state=42, stratify=y
            )
            
            for model_name, model in models.items():
                try:
                    # 다항 나이브 베이즈는 음수 값을 허용하지 않음
                    if model_name == 'MultinomialNB' and X.min() < 0:
                        X_train_pos = X_train - X_train.min() + 1
                        X_test_pos = X_test - X_test.min() + 1
                        model.fit(X_train_pos, y_train)
                        test_acc = model.score(X_test_pos, y_test)
                    else:
                        model.fit(X_train, y_train)
                        test_acc = model.score(X_test, y_test)
                    
                    comparison_results.append({
                        'Dataset': dataset_name,
                        'Model': model_name,
                        'Accuracy': f"{test_acc:.4f}"
                    })
                    
                except Exception as e:
                    comparison_results.append({
                        'Dataset': dataset_name,
                        'Model': model_name,
                        'Accuracy': 'Error'
                    })
        
        # 결과 시각화
        comp_df = pd.DataFrame(comparison_results)
        pivot_df = comp_df.pivot(index='Dataset', columns='Model', values='Accuracy')
        
        print(f"\n🏆 성능 비교 결과:")
        print(pivot_df.to_string())
        
        # 히트맵으로 시각화
        plt.figure(figsize=(10, 6))
        
        # 숫자 값으로 변환 (Error 제외)
        numeric_data = pivot_df.copy()
        for col in numeric_data.columns:
            numeric_data[col] = pd.to_numeric(numeric_data[col], errors='coerce')
        
        sns.heatmap(numeric_data, annot=True, cmap='YlOrRd', fmt='.4f',
                   cbar_kws={'label': '정확도'})
        plt.title('데이터 타입별 나이브 베이즈 모델 성능')
        plt.xlabel('모델')
        plt.ylabel('데이터셋')
        plt.tight_layout()
        plt.show()
        
    def practical_tips_and_limitations(self):
        """실전 팁과 한계점"""
        print("\n" + "=" * 60)
        print("💡 나이브 베이즈 실전 활용 팁 & 한계점")
        print("=" * 60)
        
        print("🎯 나이브 베이즈의 장점:")
        print("  1. 빠른 훈련 및 예측 속도")
        print("  2. 적은 데이터로도 좋은 성능")
        print("  3. 다중 클래스 분류에 자연스럽게 적용")
        print("  4. 특성들이 독립적일 때 이론적으로 최적")
        print("  5. 확률적 예측 제공")
        print("  6. 텍스트 분류에서 뛰어난 성능")
        
        print("\n⚠️ 나이브 베이즈의 한계점:")
        print("  1. 조건부 독립성 가정 (현실적으로 거의 성립하지 않음)")
        print("  2. 연속형 특성에서 분포 가정 필요")
        print("  3. 범주형 변수의 카테고리 조합 문제")
        print("  4. 제로 빈도 문제 (라플라스 평활화로 해결)")
        print("  5. 특성 간 상관관계를 무시")
        
        print("\n🛠️ 실전 활용 가이드:")
        print("\n  📝 텍스트 분류:")
        print("    • MultinomialNB: 단어 빈도 기반 (TF-IDF)")
        print("    • BernoulliNB: 단어 존재/부재 기반")
        print("    • 스팸 필터, 감정 분석, 문서 분류에 효과적")
        
        print("\n  📊 연속형 데이터:")
        print("    • GaussianNB: 정규분포 가정")
        print("    • 의료 진단, 품질 관리, 센서 데이터 분석")
        
        print("\n  🔧 매개변수 튜닝:")
        print("    • alpha (평활화): 0.1 ~ 10 범위에서 실험")
        print("    • var_smoothing (가우시안): 분산 평활화")
        print("    • 교차검증으로 최적값 탐색")
        
        print("\n  🎨 전처리 팁:")
        print("    • 텍스트: 불용어 제거, 어간 추출, n-gram")
        print("    • 연속형: 스케일링 불필요 (가우시안)")
        print("    • 범주형: 원-핫 인코딩")
        
        print("\n  🚀 성능 개선:")
        print("    • 특성 선택으로 노이즈 제거")
        print("    • 앙상블과 결합 (보팅, 스태킹)")
        print("    • 도메인 지식 활용한 특성 공학")
        
        print("\n  ⚡ 언제 사용하면 좋은가:")
        print("    • 베이스라인 모델로 빠른 프로토타입")
        print("    • 실시간 예측이 필요한 경우")
        print("    • 텍스트 분류 문제")
        print("    • 작은 데이터셋")
        print("    • 해석 가능성이 중요한 경우")
        
        print("\n  🔄 대안 고려:")
        print("    • 로지스틱 회귀: 특성 간 상관관계 고려")
        print("    • SVM: 복잡한 결정 경계")
        print("    • 랜덤 포레스트: 비선형 관계")
        print("    • 신경망: 복잡한 패턴 학습")

def main():
    """메인 실행 함수"""
    print("🎯 머신러닝 중급 과정 - Week 2: 나이브 베이즈(Naive Bayes)")
    print("=" * 80)
    
    nb_tutorial = NaiveBayesTutorial()
    
    try:
        # 1. 베이즈 정리 기본 개념
        nb_tutorial.demonstrate_bayes_theorem()
        
        # 2. 가우시안 나이브 베이즈
        nb_tutorial.gaussian_naive_bayes_demo()
        
        # 3. 다항 나이브 베이즈 (텍스트 분류)
        nb_tutorial.multinomial_naive_bayes_demo()
        
        # 4. 베르누이 나이브 베이즈
        nb_tutorial.bernoulli_naive_bayes_demo()
        
        # 5. 감정 분석 프로젝트
        nb_tutorial.sentiment_analysis_project()
        
        # 6. 나이브 베이즈 변형들 비교
        nb_tutorial.naive_bayes_comparison()
        
        # 7. 실전 팁과 한계점
        nb_tutorial.practical_tips_and_limitations()
        
    except Exception as e:
        print(f"❌ 오류가 발생했습니다: {str(e)}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("🎉 나이브 베이즈 학습이 완료되었습니다!")
    print("다음 주제: Week 3 - 앙상블 기초 (Ensemble Basics)")
    print("=" * 80)

if __name__ == "__main__":
    main()