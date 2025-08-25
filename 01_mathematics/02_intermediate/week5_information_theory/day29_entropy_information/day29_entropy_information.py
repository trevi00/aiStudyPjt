"""
Day 29: 엔트로피와 정보량 완전 구현
Entropy and Information Theory - Complete Implementation

이 파일은 정보 이론의 핵심 개념인 엔트로피와 정보량을 완전히 구현합니다:
- Shannon 엔트로피와 정보량
- 조건부 엔트로피와 결합 엔트로피
- 연속/이산 분포의 엔트로피 계산
- 정보 이론의 응용 (의사결정트리, 언어모델, 압축)
- 실제 데이터에서의 엔트로피 분석
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from sklearn.datasets import load_iris, load_wine, make_classification
from sklearn.feature_selection import mutual_info_classif
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

print("=== Day 29: 엔트로피와 정보량 완전 구현 ===\n")

# ============================================================================
# 1. 기본 정보 이론 함수들
# ============================================================================

class InformationTheory:
    """정보 이론의 기본 함수들을 구현하는 클래스"""
    
    @staticmethod
    def self_information(probability, base=2):
        """
        자기 정보량 계산: I(x) = -log P(x)
        
        Args:
            probability: 사건의 확률
            base: 로그의 밑 (2=bit, e=nat, 10=dit)
        
        Returns:
            자기 정보량
        """
        if probability <= 0:
            return float('inf')
        if probability >= 1:
            return 0.0
        
        if base == 2:
            return -np.log2(probability)
        elif base == np.e:
            return -np.log(probability)
        elif base == 10:
            return -np.log10(probability)
        else:
            return -np.log(probability) / np.log(base)
    
    @staticmethod
    def entropy_discrete(data, base=2):
        """
        이산 데이터의 Shannon 엔트로피 계산
        
        Args:
            data: 이산 데이터 (리스트 또는 배열)
            base: 로그의 밑
        
        Returns:
            엔트로피 값
        """
        if len(data) == 0:
            return 0.0
        
        # 빈도 계산
        counts = Counter(data)
        total = len(data)
        
        # 확률 계산
        probabilities = [count / total for count in counts.values()]
        
        # 엔트로피 계산
        entropy = 0.0
        for p in probabilities:
            if p > 0:  # 0 log 0 = 0 처리
                if base == 2:
                    entropy -= p * np.log2(p)
                elif base == np.e:
                    entropy -= p * np.log(p)
                elif base == 10:
                    entropy -= p * np.log10(p)
                else:
                    entropy -= p * np.log(p) / np.log(base)
        
        return entropy
    
    @staticmethod
    def entropy_from_probabilities(probabilities, base=2):
        """
        확률 분포로부터 엔트로피 계산
        
        Args:
            probabilities: 확률 분포 (합이 1이어야 함)
            base: 로그의 밑
        
        Returns:
            엔트로피 값
        """
        probabilities = np.array(probabilities)
        probabilities = probabilities[probabilities > 0]  # 0 제거
        
        if base == 2:
            return -np.sum(probabilities * np.log2(probabilities))
        elif base == np.e:
            return -np.sum(probabilities * np.log(probabilities))
        elif base == 10:
            return -np.sum(probabilities * np.log10(probabilities))
        else:
            return -np.sum(probabilities * np.log(probabilities)) / np.log(base)
    
    @staticmethod
    def conditional_entropy(X, Y, base=2):
        """
        조건부 엔트로피 H(X|Y) 계산
        
        Args:
            X, Y: 이산 데이터 배열
            base: 로그의 밑
        
        Returns:
            조건부 엔트로피 H(X|Y)
        """
        if len(X) != len(Y):
            raise ValueError("X와 Y의 길이가 같아야 합니다.")
        
        # 결합 빈도 계산
        joint_counts = Counter(zip(X, Y))
        y_counts = Counter(Y)
        total = len(X)
        
        conditional_entropy = 0.0
        
        for (x, y), joint_count in joint_counts.items():
            p_xy = joint_count / total
            p_y = y_counts[y] / total
            p_x_given_y = p_xy / p_y
            
            if p_x_given_y > 0:
                if base == 2:
                    conditional_entropy -= p_xy * np.log2(p_x_given_y)
                elif base == np.e:
                    conditional_entropy -= p_xy * np.log(p_x_given_y)
                elif base == 10:
                    conditional_entropy -= p_xy * np.log10(p_x_given_y)
                else:
                    conditional_entropy -= p_xy * np.log(p_x_given_y) / np.log(base)
        
        return conditional_entropy
    
    @staticmethod
    def joint_entropy(X, Y, base=2):
        """
        결합 엔트로피 H(X,Y) 계산
        
        Args:
            X, Y: 이산 데이터 배열
            base: 로그의 밑
        
        Returns:
            결합 엔트로피 H(X,Y)
        """
        joint_data = list(zip(X, Y))
        return InformationTheory.entropy_discrete(joint_data, base)
    
    @staticmethod
    def differential_entropy_gaussian(mu, sigma, base=2):
        """
        가우시안 분포의 미분 엔트로피 계산
        
        Args:
            mu: 평균
            sigma: 표준편차
            base: 로그의 밑
        
        Returns:
            미분 엔트로피
        """
        if base == 2:
            return 0.5 * np.log2(2 * np.pi * np.e * sigma**2)
        elif base == np.e:
            return 0.5 * np.log(2 * np.pi * np.e * sigma**2)
        elif base == 10:
            return 0.5 * np.log10(2 * np.pi * np.e * sigma**2)
        else:
            return 0.5 * np.log(2 * np.pi * np.e * sigma**2) / np.log(base)
    
    @staticmethod
    def entropy_histogram(data, bins=10, base=2):
        """
        히스토그램 기반 엔트로피 추정 (연속 데이터용)
        
        Args:
            data: 연속 데이터
            bins: 히스토그램 bin 수
            base: 로그의 밑
        
        Returns:
            추정된 엔트로피
        """
        hist, bin_edges = np.histogram(data, bins=bins, density=False)
        
        # 빈도를 확률로 변환
        probabilities = hist / np.sum(hist)
        
        # 0인 값 제거
        probabilities = probabilities[probabilities > 0]
        
        return InformationTheory.entropy_from_probabilities(probabilities, base)

print("1. 기본 정보 이론 함수 구현")
print("-" * 50)

# 기본 함수들 테스트
it = InformationTheory()

# 동전 던지기 예제
coin_flips = ['H', 'T', 'H', 'H', 'T', 'T', 'H', 'T', 'H', 'T']
coin_entropy = it.entropy_discrete(coin_flips)
print(f"동전 던지기 엔트로피: {coin_entropy:.4f} bits")

# 주사위 던지기 예제  
dice_rolls = [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6]
dice_entropy = it.entropy_discrete(dice_rolls)
print(f"주사위 던지기 엔트로피: {dice_entropy:.4f} bits")
print(f"이론적 주사위 엔트로피: {np.log2(6):.4f} bits")

# 편향된 동전
biased_coin = ['H'] * 8 + ['T'] * 2
biased_entropy = it.entropy_discrete(biased_coin)
print(f"편향된 동전 엔트로피: {biased_entropy:.4f} bits")

# 가우시안 분포의 미분 엔트로피
gaussian_entropy = it.differential_entropy_gaussian(0, 1)
print(f"표준 가우시안 미분 엔트로피: {gaussian_entropy:.4f} bits")

print()

# ============================================================================
# 2. 엔트로피 분석 및 시각화
# ============================================================================

class EntropyAnalyzer:
    """엔트로피 분석과 시각화를 위한 클래스"""
    
    def __init__(self):
        self.it = InformationTheory()
    
    def binary_entropy_function(self, p_values=None):
        """이진 엔트로피 함수 H(p) = -p log p - (1-p) log(1-p)"""
        if p_values is None:
            p_values = np.linspace(0.001, 0.999, 1000)
        
        entropies = []
        for p in p_values:
            if 0 < p < 1:
                entropy = -p * np.log2(p) - (1-p) * np.log2(1-p)
            else:
                entropy = 0
            entropies.append(entropy)
        
        return p_values, np.array(entropies)
    
    def plot_binary_entropy(self):
        """이진 엔트로피 함수 시각화"""
        p_values, entropies = self.binary_entropy_function()
        
        plt.figure(figsize=(10, 6))
        plt.plot(p_values, entropies, 'b-', linewidth=2)
        plt.axhline(y=1, color='r', linestyle='--', alpha=0.7, label='Maximum (1 bit)')
        plt.axvline(x=0.5, color='r', linestyle='--', alpha=0.7)
        plt.xlabel('Probability p')
        plt.ylabel('Entropy H(p) [bits]')
        plt.title('Binary Entropy Function')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.ylim(0, 1.1)
        plt.show()
        
        print("이진 엔트로피 함수:")
        print(f"- 최대값: p=0.5에서 1 bit")
        print(f"- 최소값: p=0 또는 p=1에서 0 bit")
        print(f"- 대칭성: H(p) = H(1-p)")
    
    def compare_distributions_entropy(self):
        """다양한 분포의 엔트로피 비교"""
        # 균등 분포들
        uniform_sizes = [2, 4, 6, 8, 10]
        uniform_entropies = [np.log2(n) for n in uniform_sizes]
        
        # 가우시안 분포들 (다양한 분산)
        sigmas = [0.5, 1.0, 1.5, 2.0, 2.5]
        gaussian_entropies = [self.it.differential_entropy_gaussian(0, sigma) 
                             for sigma in sigmas]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 균등 분포 엔트로피
        ax1.bar(range(len(uniform_sizes)), uniform_entropies, alpha=0.7)
        ax1.set_xlabel('Number of States')
        ax1.set_ylabel('Entropy [bits]')
        ax1.set_title('Entropy of Uniform Distributions')
        ax1.set_xticks(range(len(uniform_sizes)))
        ax1.set_xticklabels(uniform_sizes)
        ax1.grid(True, alpha=0.3)
        
        # 가우시안 분포 엔트로피
        ax2.plot(sigmas, gaussian_entropies, 'bo-', linewidth=2, markersize=8)
        ax2.set_xlabel('Standard Deviation σ')
        ax2.set_ylabel('Differential Entropy [bits]')
        ax2.set_title('Differential Entropy of Gaussian Distributions')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        print("분포별 엔트로피 특성:")
        print("- 균등 분포: 상태 수가 많을수록 엔트로피 증가")
        print("- 가우시안 분포: 분산이 클수록 엔트로피 증가")
        print("- 가우시안은 고정된 분산에서 최대 엔트로피 분포")
    
    def entropy_vs_sample_size(self, true_dist, sample_sizes):
        """샘플 크기에 따른 엔트로피 추정의 수렴성"""
        true_entropy = self.it.entropy_from_probabilities(true_dist)
        
        estimated_entropies = []
        std_errors = []
        
        for n in sample_sizes:
            # 여러 번 샘플링하여 통계량 계산
            entropies_trials = []
            for _ in range(50):  # 50번 반복
                # 다항 분포에서 샘플링
                samples = np.random.choice(len(true_dist), size=n, p=true_dist)
                estimated_entropy = self.it.entropy_discrete(samples)
                entropies_trials.append(estimated_entropy)
            
            estimated_entropies.append(np.mean(entropies_trials))
            std_errors.append(np.std(entropies_trials))
        
        plt.figure(figsize=(10, 6))
        plt.errorbar(sample_sizes, estimated_entropies, yerr=std_errors, 
                    fmt='bo-', capsize=5, label='Estimated')
        plt.axhline(y=true_entropy, color='r', linestyle='--', 
                   label=f'True Entropy = {true_entropy:.3f} bits')
        plt.xlabel('Sample Size')
        plt.ylabel('Estimated Entropy [bits]')
        plt.title('Entropy Estimation vs Sample Size')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xscale('log')
        plt.show()
        
        return estimated_entropies, std_errors

print("2. 엔트로피 분석 및 시각화")
print("-" * 50)

analyzer = EntropyAnalyzer()

# 이진 엔트로피 함수 플롯
analyzer.plot_binary_entropy()

print()

# 다양한 분포의 엔트로피 비교
analyzer.compare_distributions_entropy()

print()

# 샘플 크기에 따른 엔트로피 추정 수렴성
true_distribution = [0.3, 0.2, 0.2, 0.15, 0.1, 0.05]  # 6상태 분포
sample_sizes = [10, 50, 100, 500, 1000, 5000]
est_entropies, errors = analyzer.entropy_vs_sample_size(true_distribution, sample_sizes)

print(f"실제 엔트로피: {analyzer.it.entropy_from_probabilities(true_distribution):.4f} bits")
print(f"큰 샘플에서 추정 엔트로피: {est_entropies[-1]:.4f} ± {errors[-1]:.4f} bits")

print()

# ============================================================================
# 3. 조건부 엔트로피와 정보 획득량
# ============================================================================

class ConditionalEntropyAnalyzer:
    """조건부 엔트로피와 정보 획득량 분석"""
    
    def __init__(self):
        self.it = InformationTheory()
    
    def information_gain(self, target, feature):
        """
        정보 획득량 계산: IG(S,A) = H(S) - H(S|A)
        
        Args:
            target: 목표 변수
            feature: 특성 변수
        
        Returns:
            정보 획득량
        """
        h_target = self.it.entropy_discrete(target)
        h_target_given_feature = self.it.conditional_entropy(target, feature)
        
        return h_target - h_target_given_feature
    
    def analyze_weather_data(self):
        """날씨 데이터로 조건부 엔트로피 분석"""
        # 합성 날씨 데이터 생성
        np.random.seed(42)
        
        # 계절에 따른 날씨 패턴
        seasons = ['Spring', 'Summer', 'Fall', 'Winter'] * 25
        
        weather_probs = {
            'Spring': [0.4, 0.3, 0.2, 0.1],  # [Sunny, Cloudy, Rainy, Snowy]
            'Summer': [0.6, 0.2, 0.15, 0.05],
            'Fall': [0.3, 0.4, 0.25, 0.05],
            'Winter': [0.2, 0.3, 0.2, 0.3]
        }
        
        weather_types = ['Sunny', 'Cloudy', 'Rainy', 'Snowy']
        weather = []
        
        for season in seasons:
            weather.append(np.random.choice(weather_types, p=weather_probs[season]))
        
        # 엔트로피 계산
        h_weather = self.it.entropy_discrete(weather)
        h_season = self.it.entropy_discrete(seasons)
        h_weather_given_season = self.it.conditional_entropy(weather, seasons)
        h_season_given_weather = self.it.conditional_entropy(seasons, weather)
        h_joint = self.it.joint_entropy(weather, seasons)
        
        # 정보 획득량
        ig_weather_season = self.information_gain(weather, seasons)
        ig_season_weather = self.information_gain(seasons, weather)
        
        print("날씨-계절 데이터 분석:")
        print(f"H(날씨) = {h_weather:.4f} bits")
        print(f"H(계절) = {h_season:.4f} bits")
        print(f"H(날씨|계절) = {h_weather_given_season:.4f} bits")
        print(f"H(계절|날씨) = {h_season_given_weather:.4f} bits")
        print(f"H(날씨,계절) = {h_joint:.4f} bits")
        print()
        print("정보 획득량:")
        print(f"IG(날씨, 계절) = {ig_weather_season:.4f} bits")
        print(f"IG(계절, 날씨) = {ig_season_weather:.4f} bits")
        
        # 연쇄 법칙 검증
        chain_rule_check1 = h_weather + h_season_given_weather
        chain_rule_check2 = h_season + h_weather_given_season
        print()
        print("연쇄 법칙 검증:")
        print(f"H(날씨,계절) = {h_joint:.4f}")
        print(f"H(날씨) + H(계절|날씨) = {chain_rule_check1:.4f}")
        print(f"H(계절) + H(날씨|계절) = {chain_rule_check2:.4f}")
        
        return weather, seasons
    
    def decision_tree_entropy_analysis(self, X, y):
        """의사결정트리에서 엔트로피 기반 분할"""
        print("\n의사결정트리 엔트로피 분석:")
        
        # 전체 데이터의 엔트로피
        initial_entropy = self.it.entropy_discrete(y)
        print(f"초기 엔트로피: {initial_entropy:.4f} bits")
        
        # 각 특성에 대한 정보 획득량 계산
        n_features = X.shape[1]
        information_gains = []
        
        for i in range(n_features):
            # 연속 특성을 이산화 (중앙값 기준)
            median_val = np.median(X[:, i])
            discretized_feature = ['Low' if x <= median_val else 'High' 
                                 for x in X[:, i]]
            
            ig = self.information_gain(y, discretized_feature)
            information_gains.append(ig)
            print(f"특성 {i+1} 정보 획득량: {ig:.4f} bits")
        
        # 가장 좋은 특성으로 분할
        best_feature = np.argmax(information_gains)
        print(f"\n최적 분할 특성: {best_feature+1} (IG = {max(information_gains):.4f})")
        
        # 분할 후 조건부 엔트로피 계산
        median_val = np.median(X[:, best_feature])
        best_discretized = ['Low' if x <= median_val else 'High' 
                           for x in X[:, best_feature]]
        
        conditional_entropy = self.it.conditional_entropy(y, best_discretized)
        print(f"분할 후 조건부 엔트로피: {conditional_entropy:.4f} bits")
        print(f"엔트로피 감소량: {initial_entropy - conditional_entropy:.4f} bits")
        
        return information_gains, best_feature

print("3. 조건부 엔트로피와 정보 획득량")
print("-" * 50)

ce_analyzer = ConditionalEntropyAnalyzer()

# 날씨 데이터 분석
weather_data, season_data = ce_analyzer.analyze_weather_data()

print()

# 실제 데이터셋으로 의사결정트리 분석
iris = load_iris()
X_iris, y_iris = iris.data, iris.target

# 목표 변수를 문자열로 변환
target_names = iris.target_names
y_iris_str = [target_names[label] for label in y_iris]

ig_scores, best_feat = ce_analyzer.decision_tree_entropy_analysis(X_iris, y_iris_str)

print()

# ============================================================================
# 4. 실제 응용: 언어 모델의 엔트로피
# ============================================================================

class LanguageModelEntropy:
    """언어 모델의 엔트로피 분석"""
    
    def __init__(self):
        self.it = InformationTheory()
    
    def character_level_entropy(self, text):
        """문자 수준 엔트로피 계산"""
        # 문자 빈도 계산
        char_counts = Counter(text.lower())
        total_chars = len(text)
        
        # 확률 분포
        char_probs = [count/total_chars for count in char_counts.values()]
        
        return self.it.entropy_from_probabilities(char_probs)
    
    def word_level_entropy(self, text):
        """단어 수준 엔트로피 계산"""
        # 간단한 토큰화
        words = text.lower().split()
        word_counts = Counter(words)
        total_words = len(words)
        
        # 확률 분포
        word_probs = [count/total_words for count in word_counts.values()]
        
        return self.it.entropy_from_probabilities(word_probs)
    
    def bigram_entropy(self, text):
        """바이그램 엔트로피 계산"""
        text = text.lower().replace(' ', '')  # 공백 제거
        
        # 바이그램 생성
        bigrams = [text[i:i+2] for i in range(len(text)-1)]
        bigram_counts = Counter(bigrams)
        total_bigrams = len(bigrams)
        
        # 확률 분포
        bigram_probs = [count/total_bigrams for count in bigram_counts.values()]
        
        return self.it.entropy_from_probabilities(bigram_probs)
    
    def conditional_character_entropy(self, text):
        """조건부 문자 엔트로피 H(X_n|X_{n-1})"""
        text = text.lower().replace(' ', '')
        
        # 문자 전이 계산
        char_transitions = defaultdict(list)
        for i in range(len(text)-1):
            current_char = text[i]
            next_char = text[i+1]
            char_transitions[current_char].append(next_char)
        
        # 각 문자에 대한 조건부 엔트로피 계산
        total_entropy = 0
        total_count = 0
        
        for current_char, next_chars in char_transitions.items():
            if len(next_chars) > 0:
                char_entropy = self.it.entropy_discrete(next_chars)
                weight = len(next_chars)
                total_entropy += weight * char_entropy
                total_count += weight
        
        return total_entropy / total_count if total_count > 0 else 0
    
    def perplexity_from_entropy(self, entropy):
        """엔트로피로부터 퍼플렉시티 계산"""
        return 2 ** entropy
    
    def analyze_different_languages(self):
        """다양한 언어의 엔트로피 분석"""
        texts = {
            'English': "The quick brown fox jumps over the lazy dog. This is a sample English text.",
            'Korean': "안녕하세요. 이것은 한국어 텍스트 샘플입니다. 정보 이론을 공부하고 있습니다.",
            'Numbers': "1234567890123456789012345678901234567890",
            'Random': "xqpfnwjklzcvbn,mghtyuioplkjhgfdsaqwertyuiop"
        }
        
        results = {}
        
        print("다양한 텍스트의 엔트로피 분석:")
        print("-" * 40)
        
        for lang, text in texts.items():
            char_entropy = self.character_level_entropy(text)
            word_entropy = self.word_level_entropy(text)
            bigram_entropy = self.bigram_entropy(text)
            conditional_entropy = self.conditional_character_entropy(text)
            
            char_perplexity = self.perplexity_from_entropy(char_entropy)
            
            results[lang] = {
                'char_entropy': char_entropy,
                'word_entropy': word_entropy,
                'bigram_entropy': bigram_entropy,
                'conditional_entropy': conditional_entropy,
                'char_perplexity': char_perplexity
            }
            
            print(f"{lang}:")
            print(f"  문자 엔트로피: {char_entropy:.3f} bits")
            print(f"  단어 엔트로피: {word_entropy:.3f} bits")
            print(f"  바이그램 엔트로피: {bigram_entropy:.3f} bits")
            print(f"  조건부 문자 엔트로피: {conditional_entropy:.3f} bits")
            print(f"  문자 퍼플렉시티: {char_perplexity:.3f}")
            print()
        
        return results

print("4. 실제 응용: 언어 모델의 엔트로피")
print("-" * 50)

lm_entropy = LanguageModelEntropy()
language_results = lm_entropy.analyze_different_languages()

# 결과 시각화
languages = list(language_results.keys())
char_entropies = [language_results[lang]['char_entropy'] for lang in languages]
conditional_entropies = [language_results[lang]['conditional_entropy'] for lang in languages]

plt.figure(figsize=(12, 5))

plt.subplot(121)
plt.bar(languages, char_entropies, alpha=0.7, color='skyblue')
plt.title('Character Entropy by Language/Text Type')
plt.ylabel('Entropy [bits]')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

plt.subplot(122)
plt.bar(languages, conditional_entropies, alpha=0.7, color='lightcoral')
plt.title('Conditional Character Entropy H(X_n|X_{n-1})')
plt.ylabel('Conditional Entropy [bits]')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print()

# ============================================================================
# 5. 정보 이론의 압축 응용
# ============================================================================

class CompressionAnalysis:
    """정보 이론을 이용한 압축 분석"""
    
    def __init__(self):
        self.it = InformationTheory()
    
    def shannon_coding_lengths(self, probabilities):
        """Shannon 코딩의 이론적 코드 길이"""
        return [-np.log2(p) for p in probabilities if p > 0]
    
    def huffman_coding_simulation(self, data):
        """허프만 코딩 시뮬레이션"""
        # 빈도 계산
        freq = Counter(data)
        total = len(data)
        
        # 확률 계산
        symbols = list(freq.keys())
        probabilities = [freq[symbol]/total for symbol in symbols]
        
        # Shannon 이론적 길이
        shannon_lengths = self.shannon_coding_lengths(probabilities)
        avg_shannon_length = sum(p * l for p, l in zip(probabilities, shannon_lengths))
        
        # 엔트로피 계산
        entropy = self.it.entropy_from_probabilities(probabilities)
        
        # 간단한 허프만 코딩 시뮬레이션 (정확한 구현은 아님)
        # 실제로는 허프만 트리 구축이 필요
        sorted_probs = sorted(probabilities, reverse=True)
        
        # 근사적 허프만 길이 (최적은 아님)
        huffman_lengths = []
        for i, p in enumerate(sorted_probs):
            if i == 0:
                huffman_lengths.append(1)
            elif i == 1 and len(sorted_probs) > 1:
                huffman_lengths.append(1)
            else:
                huffman_lengths.append(int(np.ceil(-np.log2(p))))
        
        avg_huffman_length = sum(p * l for p, l in zip(sorted_probs, huffman_lengths))
        
        return {
            'entropy': entropy,
            'shannon_length': avg_shannon_length,
            'huffman_length': avg_huffman_length,
            'symbols': symbols,
            'probabilities': probabilities
        }
    
    def compression_efficiency(self, original_data, compressed_size):
        """압축 효율성 분석"""
        # 원본 데이터의 엔트로피
        entropy = self.it.entropy_discrete(original_data)
        
        # 이론적 최소 비트 수
        theoretical_min = len(original_data) * entropy
        
        # 실제 압축 크기 (비트)
        actual_compressed = compressed_size * 8
        
        # 효율성 계산
        efficiency = theoretical_min / actual_compressed
        compression_ratio = len(original_data) / compressed_size
        
        return {
            'entropy': entropy,
            'theoretical_min_bits': theoretical_min,
            'actual_compressed_bits': actual_compressed,
            'efficiency': efficiency,
            'compression_ratio': compression_ratio
        }
    
    def analyze_text_compression(self):
        """텍스트 압축 분석"""
        # 다양한 텍스트 타입
        texts = {
            'Repeated': 'aaaaaabbbbbbccccccdddddd',
            'Random': 'abcdefghijklmnopqrstuvwxyz',
            'English': 'the quick brown fox jumps over the lazy dog',
            'Pattern': 'abcabcabcabcabcabcabcabc'
        }
        
        results = {}
        
        print("텍스트 압축 분석:")
        print("-" * 40)
        
        for name, text in texts.items():
            compression_result = self.huffman_coding_simulation(text)
            
            print(f"{name} 텍스트:")
            print(f"  엔트로피: {compression_result['entropy']:.3f} bits/symbol")
            print(f"  Shannon 평균 길이: {compression_result['shannon_length']:.3f} bits/symbol")
            print(f"  허프만 평균 길이: {compression_result['huffman_length']:.3f} bits/symbol")
            print(f"  압축 효율성: {compression_result['entropy']/compression_result['huffman_length']:.3f}")
            print()
            
            results[name] = compression_result
        
        return results

print("5. 정보 이론의 압축 응용")
print("-" * 50)

compression_analyzer = CompressionAnalysis()
compression_results = compression_analyzer.analyze_text_compression()

# 압축 효율성 시각화
text_types = list(compression_results.keys())
entropies = [compression_results[t]['entropy'] for t in text_types]
huffman_lengths = [compression_results[t]['huffman_length'] for t in text_types]

plt.figure(figsize=(10, 6))
x = np.arange(len(text_types))
width = 0.35

plt.bar(x - width/2, entropies, width, label='Entropy (Theoretical Minimum)', alpha=0.7)
plt.bar(x + width/2, huffman_lengths, width, label='Huffman Average Length', alpha=0.7)

plt.xlabel('Text Type')
plt.ylabel('Bits per Symbol')
plt.title('Compression Efficiency: Entropy vs Huffman Coding')
plt.xticks(x, text_types)
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

print()

# ============================================================================
# 6. k-최근접 이웃 기반 엔트로피 추정
# ============================================================================

class KNNEntropyEstimator:
    """k-최근접 이웃을 이용한 엔트로피 추정"""
    
    def __init__(self, k=3):
        self.k = k
    
    def knn_entropy_estimate(self, data):
        """
        Kozachenko-Leonenko k-NN 엔트로피 추정기
        연속 데이터에 대한 미분 엔트로피 추정
        """
        data = np.array(data)
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        
        n, d = data.shape
        
        # 각 점에서 k번째 최근접 이웃까지의 거리
        distances = pdist(data)
        dist_matrix = squareform(distances)
        
        # 자기 자신 제외하고 정렬
        knn_distances = []
        for i in range(n):
            sorted_distances = np.sort(dist_matrix[i])
            knn_distances.append(sorted_distances[self.k])  # k번째 거리 (0번째는 자기 자신)
        
        knn_distances = np.array(knn_distances)
        
        # Kozachenko-Leonenko 추정기
        from scipy.special import digamma
        
        # d차원 단위구의 부피: V_d = π^(d/2) / Γ(d/2 + 1)
        if d == 1:
            c_d = 2
        elif d == 2:
            c_d = np.pi
        elif d == 3:
            c_d = 4 * np.pi / 3
        else:
            from scipy.special import gamma
            c_d = np.pi**(d/2) / gamma(d/2 + 1)
        
        # 엔트로피 추정
        log_distances = np.log(knn_distances + 1e-10)  # 수치 안정성
        entropy_estimate = (digamma(n) - digamma(self.k) + 
                          np.log(c_d) + (d/n) * np.sum(log_distances))
        
        return entropy_estimate / np.log(2)  # bit 단위로 변환
    
    def compare_with_theoretical(self):
        """이론적 값과 k-NN 추정치 비교"""
        print("k-NN 엔트로피 추정 vs 이론적 값:")
        print("-" * 40)
        
        # 1차원 가우시안
        np.random.seed(42)
        sigma = 1.0
        gaussian_data = np.random.normal(0, sigma, 1000)
        
        theoretical_entropy = 0.5 * np.log2(2 * np.pi * np.e * sigma**2)
        knn_entropy = self.knn_entropy_estimate(gaussian_data)
        
        print(f"1차원 가우시안 (σ={sigma}):")
        print(f"  이론적 엔트로피: {theoretical_entropy:.3f} bits")
        print(f"  k-NN 추정 엔트로피: {knn_entropy:.3f} bits")
        print(f"  오차: {abs(theoretical_entropy - knn_entropy):.3f} bits")
        
        # 2차원 가우시안
        mean = [0, 0]
        cov = [[1, 0], [0, 1]]
        gaussian_2d = np.random.multivariate_normal(mean, cov, 1000)
        
        theoretical_entropy_2d = np.log2(2 * np.pi * np.e)  # det(cov) = 1
        knn_entropy_2d = self.knn_entropy_estimate(gaussian_2d)
        
        print(f"\n2차원 가우시안:")
        print(f"  이론적 엔트로피: {theoretical_entropy_2d:.3f} bits")
        print(f"  k-NN 추정 엔트로피: {knn_entropy_2d:.3f} bits")
        print(f"  오차: {abs(theoretical_entropy_2d - knn_entropy_2d):.3f} bits")
        
        # 균등 분포
        uniform_data = np.random.uniform(0, 1, 1000)
        theoretical_uniform = np.log2(1)  # log(b-a) = log(1) = 0
        knn_uniform = self.knn_entropy_estimate(uniform_data)
        
        print(f"\n1차원 균등 분포 [0,1]:")
        print(f"  이론적 엔트로피: {theoretical_uniform:.3f} bits")
        print(f"  k-NN 추정 엔트로피: {knn_uniform:.3f} bits")
        print(f"  오차: {abs(theoretical_uniform - knn_uniform):.3f} bits")

print("6. k-최근접 이웃 기반 엔트로피 추정")
print("-" * 50)

knn_estimator = KNNEntropyEstimator(k=3)
knn_estimator.compare_with_theoretical()

print()

# ============================================================================
# 7. 종합 분석 및 실제 데이터 적용
# ============================================================================

def comprehensive_entropy_analysis():
    """실제 데이터셋에 대한 종합 엔트로피 분석"""
    print("7. 종합 분석: 실제 데이터셋 엔트로피 분석")
    print("-" * 50)
    
    # Wine 데이터셋 로드
    wine = load_wine()
    X_wine, y_wine = wine.data, wine.target
    
    # 목표 변수 엔트로피
    target_entropy = InformationTheory.entropy_discrete(y_wine)
    print(f"Wine 데이터셋 목표 변수 엔트로피: {target_entropy:.4f} bits")
    
    # 각 특성과 목표 변수 간의 상호 정보량 (sklearn 사용)
    mi_scores = mutual_info_classif(X_wine, y_wine, random_state=42)
    
    # 특성별 정보 획득량 (이산화 후)
    ce_analyzer = ConditionalEntropyAnalyzer()
    feature_names = wine.feature_names
    
    print("\n특성별 정보 획득량 (상위 5개):")
    mi_with_names = list(zip(feature_names, mi_scores))
    mi_with_names.sort(key=lambda x: x[1], reverse=True)
    
    for i, (name, score) in enumerate(mi_with_names[:5]):
        print(f"  {i+1}. {name}: {score:.4f}")
    
    # 최고 특성으로 의사결정트리 분할 시뮬레이션
    best_feature_idx = np.argmax(mi_scores)
    best_feature_name = feature_names[best_feature_idx]
    
    # 특성을 이진으로 이산화
    threshold = np.median(X_wine[:, best_feature_idx])
    discretized_feature = ['Low' if x <= threshold else 'High' 
                          for x in X_wine[:, best_feature_idx]]
    
    # 조건부 엔트로피와 정보 획득량 계산
    conditional_entropy = InformationTheory.conditional_entropy(y_wine, discretized_feature)
    information_gain = target_entropy - conditional_entropy
    
    print(f"\n최적 분할 특성: {best_feature_name}")
    print(f"임계값: {threshold:.2f}")
    print(f"분할 후 조건부 엔트로피: {conditional_entropy:.4f} bits")
    print(f"정보 획득량: {information_gain:.4f} bits")
    print(f"엔트로피 감소율: {(information_gain/target_entropy)*100:.1f}%")
    
    # 실제 의사결정트리와 비교
    dt = DecisionTreeClassifier(max_depth=1, criterion='entropy', random_state=42)
    dt.fit(X_wine, y_wine)
    
    tree_feature = dt.tree_.feature[0]
    tree_threshold = dt.tree_.threshold[0]
    
    print(f"\nDecisionTreeClassifier 결과:")
    print(f"선택된 특성: {feature_names[tree_feature]}")
    print(f"임계값: {tree_threshold:.2f}")
    
    # 시각화: 상위 10개 특성의 상호 정보량
    plt.figure(figsize=(12, 8))
    top_10_features = mi_with_names[:10]
    feature_names_top10 = [name for name, _ in top_10_features]
    mi_scores_top10 = [score for _, score in top_10_features]
    
    plt.barh(range(len(feature_names_top10)), mi_scores_top10)
    plt.yticks(range(len(feature_names_top10)), feature_names_top10)
    plt.xlabel('Mutual Information Score')
    plt.title('Top 10 Features by Mutual Information with Target')
    plt.gca().invert_yaxis()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

comprehensive_entropy_analysis()

print("\n" + "="*60)
print("Day 29 엔트로피와 정보량 완료!")
print("="*60)
print("\n구현된 핵심 기능들:")
print("1. Shannon 엔트로피와 정보량 계산")
print("2. 조건부 엔트로피와 결합 엔트로피")
print("3. 정보 획득량과 의사결정트리")
print("4. 언어 모델의 엔트로피 분석")
print("5. 압축 이론과 허프만 코딩")
print("6. k-NN 기반 연속 분포 엔트로피 추정")
print("7. 실제 데이터셋의 종합 분석")
print("\n정보 이론의 기초를 완전히 마스터했습니다!")