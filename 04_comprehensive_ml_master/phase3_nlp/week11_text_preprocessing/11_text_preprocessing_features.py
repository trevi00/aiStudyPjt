"""
Phase 3: Natural Language Processing
Week 11: Text Preprocessing and Feature Extraction
===================================================

이번 주차에서는 자연어 처리의 기초인 텍스트 전처리와 특징 추출을 학습합니다.
- 텍스트 정제 및 토큰화 (Tokenization)
- 불용어 처리 및 어간 추출 (Stemming/Lemmatization)
- 특징 추출: Bag of Words, TF-IDF, Word2Vec
- 한국어 자연어 처리 (KoNLPy)
- 텍스트 임베딩과 유사도 계산
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import string
from collections import Counter, defaultdict
from typing import List, Dict, Tuple, Optional, Union
import warnings
warnings.filterwarnings('ignore')

# NLP 라이브러리들
import nltk
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# NLTK 데이터 다운로드 (첫 실행시)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')
    nltk.download('averaged_perceptron_tagger')
    nltk.download('omw-1.4')

from nltk.tokenize import word_tokenize, sent_tokenize, RegexpTokenizer
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, LancasterStemmer, SnowballStemmer
from nltk.stem import WordNetLemmatizer
from nltk.chunk import ne_chunk
from nltk.tag import pos_tag

# 한글 폰트 설정
plt.rcParams['font.family'] = ['DejaVu Sans', 'Malgun Gothic', 'NanumGothic']
plt.rcParams['axes.unicode_minus'] = False

print("Phase 3: Natural Language Processing")
print("Week 11: Text Preprocessing and Feature Extraction")
print("=" * 60)

# =====================================================
# 1. 텍스트 전처리 기본
# =====================================================

class TextPreprocessor:
    """텍스트 전처리 클래스"""
    
    def __init__(self, language='english'):
        self.language = language
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words(language))
        
    def clean_text(self, text: str) -> str:
        """텍스트 정제"""
        # 소문자 변환
        text = text.lower()
        
        # HTML 태그 제거
        text = re.sub(r'<[^>]+>', '', text)
        
        # URL 제거
        text = re.sub(r'http\S+|www.\S+', '', text)
        
        # 이메일 제거
        text = re.sub(r'\S+@\S+', '', text)
        
        # 특수문자를 공백으로 치환
        text = re.sub(r'[^a-zA-Z0-9\s가-힣]', ' ', text)
        
        # 연속된 공백 제거
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()
    
    def tokenize(self, text: str, method: str = 'word') -> List[str]:
        """토큰화"""
        if method == 'word':
            return word_tokenize(text)
        elif method == 'sentence':
            return sent_tokenize(text)
        elif method == 'regexp':
            tokenizer = RegexpTokenizer(r'\w+')
            return tokenizer.tokenize(text)
        else:
            return text.split()
    
    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """불용어 제거"""
        return [token for token in tokens if token not in self.stop_words]
    
    def stem(self, tokens: List[str], method: str = 'porter') -> List[str]:
        """어간 추출"""
        if method == 'porter':
            stemmer = PorterStemmer()
        elif method == 'lancaster':
            stemmer = LancasterStemmer()
        elif method == 'snowball':
            stemmer = SnowballStemmer('english')
        else:
            return tokens
        
        return [stemmer.stem(token) for token in tokens]
    
    def lemmatize(self, tokens: List[str], pos: str = 'v') -> List[str]:
        """표제어 추출"""
        return [self.lemmatizer.lemmatize(token, pos=pos) for token in tokens]
    
    def pos_tagging(self, tokens: List[str]) -> List[Tuple[str, str]]:
        """품사 태깅"""
        return pos_tag(tokens)
    
    def named_entity_recognition(self, text: str) -> List:
        """개체명 인식"""
        tokens = word_tokenize(text)
        pos_tags = pos_tag(tokens)
        return ne_chunk(pos_tags)
    
    def preprocess_pipeline(self, text: str, 
                          clean: bool = True,
                          tokenize: bool = True,
                          remove_stop: bool = True,
                          stem: bool = False,
                          lemmatize: bool = True) -> Union[str, List[str]]:
        """전처리 파이프라인"""
        # 1. 텍스트 정제
        if clean:
            text = self.clean_text(text)
        
        # 2. 토큰화
        if tokenize:
            tokens = self.tokenize(text)
        else:
            return text
        
        # 3. 불용어 제거
        if remove_stop:
            tokens = self.remove_stopwords(tokens)
        
        # 4. 어간 추출 또는 표제어 추출
        if stem:
            tokens = self.stem(tokens)
        elif lemmatize:
            tokens = self.lemmatize(tokens)
        
        return tokens

print("\n1. 텍스트 전처리 기본")
print("-" * 25)

# 전처리 예시
preprocessor = TextPreprocessor()

sample_text = """
Hello World! This is a sample text for NLP preprocessing.
Visit our website at www.example.com or email us at info@example.com.
Natural Language Processing (NLP) is amazing! #NLP #AI
"""

print("원본 텍스트:")
print(sample_text[:100] + "...")

# 텍스트 정제
cleaned_text = preprocessor.clean_text(sample_text)
print(f"\n정제된 텍스트: {cleaned_text[:100]}...")

# 토큰화
tokens = preprocessor.tokenize(cleaned_text)
print(f"\n토큰화 결과 (첫 10개): {tokens[:10]}")

# 불용어 제거
filtered_tokens = preprocessor.remove_stopwords(tokens)
print(f"\n불용어 제거 후: {filtered_tokens[:10]}")

# 어간 추출
stemmed_tokens = preprocessor.stem(filtered_tokens)
print(f"\n어간 추출 후: {stemmed_tokens[:10]}")

# 표제어 추출
lemmatized_tokens = preprocessor.lemmatize(filtered_tokens)
print(f"\n표제어 추출 후: {lemmatized_tokens[:10]}")

# =====================================================
# 2. Bag of Words & TF-IDF
# =====================================================

class TextVectorizer:
    """텍스트 벡터화 클래스"""
    
    def __init__(self):
        self.bow_vectorizer = None
        self.tfidf_vectorizer = None
        self.vocabulary = {}
        
    def fit_bow(self, documents: List[str], 
                max_features: int = None,
                ngram_range: Tuple[int, int] = (1, 1)) -> np.ndarray:
        """Bag of Words 벡터화"""
        self.bow_vectorizer = CountVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            token_pattern=r'\b\w+\b'
        )
        bow_matrix = self.bow_vectorizer.fit_transform(documents)
        self.vocabulary = self.bow_vectorizer.vocabulary_
        return bow_matrix.toarray()
    
    def fit_tfidf(self, documents: List[str],
                  max_features: int = None,
                  ngram_range: Tuple[int, int] = (1, 1),
                  use_idf: bool = True,
                  sublinear_tf: bool = True) -> np.ndarray:
        """TF-IDF 벡터화"""
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            use_idf=use_idf,
            sublinear_tf=sublinear_tf,
            token_pattern=r'\b\w+\b'
        )
        tfidf_matrix = self.tfidf_vectorizer.fit_transform(documents)
        self.vocabulary = self.tfidf_vectorizer.vocabulary_
        return tfidf_matrix.toarray()
    
    def get_feature_names(self, method: str = 'tfidf') -> List[str]:
        """특징 이름 반환"""
        if method == 'bow' and self.bow_vectorizer:
            return self.bow_vectorizer.get_feature_names_out()
        elif method == 'tfidf' and self.tfidf_vectorizer:
            return self.tfidf_vectorizer.get_feature_names_out()
        return []
    
    def calculate_similarity(self, vectors: np.ndarray) -> np.ndarray:
        """코사인 유사도 계산"""
        return cosine_similarity(vectors)
    
    def get_top_terms(self, vectors: np.ndarray, 
                     feature_names: List[str],
                     n_terms: int = 10) -> List[Tuple[str, float]]:
        """상위 단어 추출"""
        # 전체 문서에서 각 단어의 평균 점수
        avg_scores = np.mean(vectors, axis=0)
        
        # 점수가 높은 순으로 정렬
        top_indices = np.argsort(avg_scores)[::-1][:n_terms]
        
        top_terms = [(feature_names[i], avg_scores[i]) for i in top_indices]
        return top_terms

print("\n2. Bag of Words & TF-IDF")
print("-" * 30)

# 샘플 문서들
documents = [
    "Machine learning is a subset of artificial intelligence.",
    "Deep learning is a subset of machine learning.",
    "Natural language processing uses machine learning techniques.",
    "Computer vision is another application of deep learning.",
    "AI technologies are transforming various industries."
]

vectorizer = TextVectorizer()

# Bag of Words
bow_matrix = vectorizer.fit_bow(documents, max_features=20)
print(f"BoW 행렬 크기: {bow_matrix.shape}")
print(f"어휘 크기: {len(vectorizer.vocabulary)}")

# TF-IDF
tfidf_matrix = vectorizer.fit_tfidf(documents, max_features=20)
print(f"\nTF-IDF 행렬 크기: {tfidf_matrix.shape}")

# 상위 단어들
feature_names = vectorizer.get_feature_names('tfidf')
top_terms = vectorizer.get_top_terms(tfidf_matrix, feature_names, n_terms=10)

print("\n상위 10개 단어 (TF-IDF):")
for term, score in top_terms:
    print(f"  {term}: {score:.3f}")

# 문서 유사도
similarity_matrix = vectorizer.calculate_similarity(tfidf_matrix)

# 유사도 시각화
plt.figure(figsize=(8, 6))
sns.heatmap(similarity_matrix, annot=True, fmt='.2f', cmap='coolwarm',
            xticklabels=[f"Doc {i+1}" for i in range(len(documents))],
            yticklabels=[f"Doc {i+1}" for i in range(len(documents))])
plt.title('Document Similarity Matrix (TF-IDF)')
plt.tight_layout()
plt.show()

# =====================================================
# 3. Word Embeddings (Word2Vec 구현)
# =====================================================

class SimpleWord2Vec:
    """간단한 Word2Vec 구현 (Skip-gram)"""
    
    def __init__(self, embedding_dim: int = 100, window_size: int = 2):
        self.embedding_dim = embedding_dim
        self.window_size = window_size
        self.vocabulary = {}
        self.word_to_idx = {}
        self.idx_to_word = {}
        self.embeddings = None
        
    def build_vocabulary(self, sentences: List[List[str]]):
        """어휘 구축"""
        word_counts = Counter()
        for sentence in sentences:
            word_counts.update(sentence)
        
        # 빈도순으로 정렬
        sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
        
        # 인덱스 매핑
        for idx, (word, count) in enumerate(sorted_words):
            self.word_to_idx[word] = idx
            self.idx_to_word[idx] = word
            self.vocabulary[word] = count
        
        self.vocab_size = len(self.vocabulary)
        
    def generate_training_data(self, sentences: List[List[str]]) -> List[Tuple[int, int]]:
        """Skip-gram 훈련 데이터 생성"""
        training_data = []
        
        for sentence in sentences:
            for i, target_word in enumerate(sentence):
                if target_word not in self.word_to_idx:
                    continue
                    
                target_idx = self.word_to_idx[target_word]
                
                # 컨텍스트 윈도우
                context_indices = list(range(max(0, i - self.window_size), i)) + \
                                list(range(i + 1, min(len(sentence), i + self.window_size + 1)))
                
                for j in context_indices:
                    if sentence[j] in self.word_to_idx:
                        context_idx = self.word_to_idx[sentence[j]]
                        training_data.append((target_idx, context_idx))
        
        return training_data
    
    def initialize_embeddings(self):
        """임베딩 초기화"""
        # Xavier 초기화
        self.W1 = np.random.randn(self.vocab_size, self.embedding_dim) * 0.01
        self.W2 = np.random.randn(self.embedding_dim, self.vocab_size) * 0.01
        
    def softmax(self, x: np.ndarray) -> np.ndarray:
        """Softmax 함수"""
        exp_x = np.exp(x - np.max(x))
        return exp_x / np.sum(exp_x)
    
    def train_simple(self, sentences: List[List[str]], epochs: int = 10, lr: float = 0.01):
        """간단한 훈련 (실제로는 더 복잡한 최적화 필요)"""
        self.build_vocabulary(sentences)
        self.initialize_embeddings()
        
        training_data = self.generate_training_data(sentences)
        
        print(f"어휘 크기: {self.vocab_size}")
        print(f"훈련 데이터: {len(training_data)} pairs")
        
        for epoch in range(epochs):
            total_loss = 0
            np.random.shuffle(training_data)
            
            for target_idx, context_idx in training_data[:1000]:  # 샘플링
                # Forward pass
                target_vector = np.zeros(self.vocab_size)
                target_vector[target_idx] = 1
                
                hidden = np.dot(target_vector, self.W1)  # (1, embedding_dim)
                output = np.dot(hidden, self.W2)  # (1, vocab_size)
                y_pred = self.softmax(output)
                
                # Loss (negative log likelihood)
                loss = -np.log(y_pred[context_idx] + 1e-7)
                total_loss += loss
                
                # Backward pass (simplified)
                grad_output = y_pred.copy()
                grad_output[context_idx] -= 1
                
                # Update weights
                grad_W2 = np.outer(hidden, grad_output)
                grad_W1 = np.outer(target_vector, np.dot(grad_output, self.W2.T))
                
                self.W2 -= lr * grad_W2
                self.W1 -= lr * grad_W1
            
            if epoch % 2 == 0:
                avg_loss = total_loss / min(1000, len(training_data))
                print(f"Epoch {epoch}: Loss = {avg_loss:.4f}")
        
        # 최종 임베딩은 W1 사용
        self.embeddings = self.W1
    
    def get_embedding(self, word: str) -> np.ndarray:
        """단어 임베딩 반환"""
        if word in self.word_to_idx:
            idx = self.word_to_idx[word]
            return self.embeddings[idx]
        return None
    
    def find_similar_words(self, word: str, top_n: int = 5) -> List[Tuple[str, float]]:
        """유사 단어 찾기"""
        if word not in self.word_to_idx:
            return []
        
        word_embedding = self.get_embedding(word)
        similarities = []
        
        for other_word in self.vocabulary:
            if other_word == word:
                continue
            
            other_embedding = self.get_embedding(other_word)
            similarity = np.dot(word_embedding, other_embedding) / \
                        (np.linalg.norm(word_embedding) * np.linalg.norm(other_embedding) + 1e-7)
            similarities.append((other_word, similarity))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_n]

print("\n3. Word Embeddings (Word2Vec)")
print("-" * 35)

# Word2Vec 훈련용 문장들
sentences = [
    ["machine", "learning", "is", "powerful"],
    ["deep", "learning", "is", "subset", "machine", "learning"],
    ["natural", "language", "processing", "uses", "machine", "learning"],
    ["computer", "vision", "uses", "deep", "learning"],
    ["artificial", "intelligence", "includes", "machine", "learning"]
]

# Word2Vec 모델 훈련
word2vec = SimpleWord2Vec(embedding_dim=50, window_size=2)
word2vec.train_simple(sentences, epochs=10)

# 단어 임베딩 확인
test_word = "learning"
if test_word in word2vec.word_to_idx:
    embedding = word2vec.get_embedding(test_word)
    print(f"\n'{test_word}' 임베딩 (첫 10차원): {embedding[:10]}")
    
    # 유사 단어 찾기
    similar_words = word2vec.find_similar_words(test_word, top_n=3)
    print(f"\n'{test_word}'와 유사한 단어:")
    for word, similarity in similar_words:
        print(f"  {word}: {similarity:.3f}")

# =====================================================
# 4. 한국어 자연어 처리
# =====================================================

class KoreanTextProcessor:
    """한국어 텍스트 처리 클래스"""
    
    def __init__(self):
        self.korean_stopwords = set([
            '의', '가', '이', '은', '들', '는', '좀', '잘', '걍', '과',
            '도', '를', '으로', '자', '에', '와', '한', '하다', '을', '를'
        ])
        
    def tokenize_korean(self, text: str) -> List[str]:
        """한국어 토큰화 (간단한 공백 기반)"""
        # 실제로는 KoNLPy 라이브러리 사용 권장
        return text.split()
    
    def remove_korean_stopwords(self, tokens: List[str]) -> List[str]:
        """한국어 불용어 제거"""
        return [token for token in tokens if token not in self.korean_stopwords]
    
    def extract_korean_nouns(self, text: str) -> List[str]:
        """한국어 명사 추출 (간단한 패턴 기반)"""
        # 실제로는 형태소 분석기 사용 필요
        patterns = [
            r'[가-힣]+(?:학|자|화|법|론|적|성|력|도|부|실|원|장|관|실)',
            r'[가-힣]+(?:하다|되다|이다|있다|없다)',
        ]
        
        nouns = []
        for pattern in patterns:
            matches = re.findall(pattern, text)
            nouns.extend(matches)
        
        return list(set(nouns))
    
    def normalize_korean(self, text: str) -> str:
        """한국어 정규화"""
        # 반복되는 자음/모음 제거
        text = re.sub(r'([ㄱ-ㅎㅏ-ㅣ])\1+', r'\1', text)
        
        # 이모티콘 제거
        text = re.sub(r'[^\w\s가-힣]', ' ', text)
        
        # 연속된 공백 제거
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()

print("\n4. 한국어 자연어 처리")
print("-" * 25)

korean_processor = KoreanTextProcessor()

korean_text = """
자연어 처리는 인공지능의 중요한 분야입니다.
딥러닝 기술이 발전하면서 한국어 처리도 많이 개선되었습니다.
형태소 분석과 개체명 인식이 핵심 기술입니다.
"""

print("원본 한국어 텍스트:")
print(korean_text)

# 한국어 정규화
normalized = korean_processor.normalize_korean(korean_text)
print(f"\n정규화된 텍스트: {normalized}")

# 토큰화
korean_tokens = korean_processor.tokenize_korean(normalized)
print(f"\n토큰화 결과: {korean_tokens[:10]}")

# 불용어 제거
filtered_korean = korean_processor.remove_korean_stopwords(korean_tokens)
print(f"\n불용어 제거 후: {filtered_korean[:10]}")

# =====================================================
# 5. 텍스트 분류 실전 프로젝트
# =====================================================

class TextClassificationProject:
    """텍스트 분류 프로젝트"""
    
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.vectorizer = TfidfVectorizer(max_features=1000)
        self.classifier = MultinomialNB()
        
    def generate_synthetic_data(self, n_samples: int = 1000) -> Tuple[List[str], np.ndarray]:
        """합성 텍스트 데이터 생성"""
        categories = ['sports', 'technology', 'politics', 'entertainment']
        
        # 카테고리별 주요 단어들
        category_words = {
            'sports': ['game', 'player', 'team', 'score', 'win', 'match', 'championship', 'athlete'],
            'technology': ['computer', 'software', 'AI', 'algorithm', 'data', 'internet', 'app', 'digital'],
            'politics': ['government', 'election', 'policy', 'president', 'law', 'vote', 'congress', 'democracy'],
            'entertainment': ['movie', 'music', 'actor', 'film', 'show', 'concert', 'artist', 'performance']
        }
        
        texts = []
        labels = []
        
        for _ in range(n_samples):
            # 랜덤 카테고리 선택
            category_idx = np.random.randint(0, len(categories))
            category = categories[category_idx]
            
            # 해당 카테고리의 단어들로 문장 생성
            words = category_words[category]
            num_words = np.random.randint(10, 30)
            
            # 랜덤 문장 생성
            sentence_words = np.random.choice(words, size=min(num_words, len(words)), replace=True)
            
            # 일반 단어 추가
            common_words = ['the', 'is', 'was', 'are', 'have', 'been', 'will', 'can', 'very', 'much']
            common_sample = np.random.choice(common_words, size=num_words//2, replace=True)
            
            # 문장 조합
            all_words = list(sentence_words) + list(common_sample)
            np.random.shuffle(all_words)
            text = ' '.join(all_words)
            
            texts.append(text)
            labels.append(category_idx)
        
        return texts, np.array(labels)
    
    def train_classifier(self, X_train: List[str], y_train: np.ndarray):
        """분류기 훈련"""
        # 텍스트 벡터화
        X_train_vec = self.vectorizer.fit_transform(X_train)
        
        # 분류기 훈련
        self.classifier.fit(X_train_vec, y_train)
        
        return X_train_vec
    
    def evaluate_classifier(self, X_test: List[str], y_test: np.ndarray) -> Dict:
        """분류기 평가"""
        # 테스트 데이터 벡터화
        X_test_vec = self.vectorizer.transform(X_test)
        
        # 예측
        y_pred = self.classifier.predict(X_test_vec)
        
        # 평가 지표
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        
        return {
            'accuracy': accuracy,
            'predictions': y_pred,
            'report': report
        }
    
    def visualize_features(self, X_vec: np.ndarray, y: np.ndarray, method: str = 'pca'):
        """특징 시각화"""
        if method == 'pca':
            reducer = PCA(n_components=2)
        elif method == 'tsne':
            reducer = TSNE(n_components=2, random_state=42)
        else:
            reducer = TruncatedSVD(n_components=2)
        
        X_reduced = reducer.fit_transform(X_vec)
        
        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(X_reduced[:, 0], X_reduced[:, 1], 
                            c=y, cmap='viridis', alpha=0.6)
        plt.colorbar(scatter)
        plt.title(f'Text Features Visualization ({method.upper()})')
        plt.xlabel('Component 1')
        plt.ylabel('Component 2')
        plt.tight_layout()
        plt.show()
        
        return X_reduced
    
    def run_complete_pipeline(self):
        """전체 파이프라인 실행"""
        print("\n=== 텍스트 분류 프로젝트 ===")
        
        # 1. 데이터 생성
        print("\n1. 합성 데이터 생성...")
        texts, labels = self.generate_synthetic_data(n_samples=500)
        
        # 2. 데이터 분할
        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels, test_size=0.2, random_state=42
        )
        
        print(f"훈련 데이터: {len(X_train)}개")
        print(f"테스트 데이터: {len(X_test)}개")
        
        # 3. 모델 훈련
        print("\n2. 모델 훈련...")
        X_train_vec = self.train_classifier(X_train, y_train)
        
        # 4. 모델 평가
        print("\n3. 모델 평가...")
        results = self.evaluate_classifier(X_test, y_test)
        
        print(f"정확도: {results['accuracy']:.3f}")
        
        # 분류 보고서
        categories = ['sports', 'technology', 'politics', 'entertainment']
        print("\n분류 보고서:")
        for i, category in enumerate(categories):
            if str(i) in results['report']:
                metrics = results['report'][str(i)]
                print(f"  {category}:")
                print(f"    Precision: {metrics['precision']:.3f}")
                print(f"    Recall: {metrics['recall']:.3f}")
                print(f"    F1-Score: {metrics['f1-score']:.3f}")
        
        # 5. 특징 시각화
        print("\n4. 특징 시각화...")
        self.visualize_features(X_train_vec.toarray()[:200], y_train[:200], method='pca')
        
        return results

print("\n5. 텍스트 분류 실전 프로젝트")
print("-" * 35)

# 프로젝트 실행
project = TextClassificationProject()
project_results = project.run_complete_pipeline()

# =====================================================
# 6. 고급 텍스트 분석
# =====================================================

class AdvancedTextAnalyzer:
    """고급 텍스트 분석 클래스"""
    
    def __init__(self):
        self.documents = []
        self.tfidf_matrix = None
        self.vectorizer = None
        
    def calculate_text_statistics(self, text: str) -> Dict:
        """텍스트 통계 계산"""
        words = text.split()
        sentences = sent_tokenize(text)
        
        stats = {
            'char_count': len(text),
            'word_count': len(words),
            'sentence_count': len(sentences),
            'avg_word_length': np.mean([len(word) for word in words]),
            'avg_sentence_length': np.mean([len(sent.split()) for sent in sentences]),
            'unique_words': len(set(words)),
            'lexical_diversity': len(set(words)) / len(words) if words else 0
        }
        
        return stats
    
    def extract_ngrams(self, text: str, n: int = 2) -> List[Tuple]:
        """N-gram 추출"""
        words = text.split()
        ngrams = []
        
        for i in range(len(words) - n + 1):
            ngram = tuple(words[i:i+n])
            ngrams.append(ngram)
        
        return ngrams
    
    def topic_modeling_simple(self, documents: List[str], n_topics: int = 3):
        """간단한 토픽 모델링 (K-means 클러스터링)"""
        # TF-IDF 벡터화
        self.vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
        self.tfidf_matrix = self.vectorizer.fit_transform(documents)
        
        # K-means 클러스터링
        kmeans = KMeans(n_clusters=n_topics, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(self.tfidf_matrix)
        
        # 각 토픽의 주요 단어
        feature_names = self.vectorizer.get_feature_names_out()
        topics = []
        
        for topic_idx in range(n_topics):
            # 클러스터 중심
            top_indices = kmeans.cluster_centers_[topic_idx].argsort()[-10:][::-1]
            top_words = [feature_names[i] for i in top_indices]
            topics.append(top_words)
        
        return clusters, topics
    
    def document_summarization(self, text: str, num_sentences: int = 3) -> str:
        """문서 요약 (추출적 요약)"""
        sentences = sent_tokenize(text)
        
        if len(sentences) <= num_sentences:
            return text
        
        # 문장 벡터화
        vectorizer = TfidfVectorizer()
        sentence_vectors = vectorizer.fit_transform(sentences)
        
        # 문장 점수 계산 (TF-IDF 합)
        sentence_scores = np.array(sentence_vectors.sum(axis=1)).flatten()
        
        # 상위 문장 선택
        top_indices = sentence_scores.argsort()[-num_sentences:][::-1]
        top_indices = sorted(top_indices)  # 원래 순서 유지
        
        summary = ' '.join([sentences[i] for i in top_indices])
        return summary
    
    def sentiment_analysis_simple(self, text: str) -> Dict[str, float]:
        """간단한 감성 분석"""
        # 긍정/부정 단어 사전
        positive_words = set(['good', 'great', 'excellent', 'amazing', 'wonderful', 
                            'fantastic', 'love', 'best', 'happy', 'beautiful'])
        negative_words = set(['bad', 'terrible', 'awful', 'horrible', 'hate', 
                            'worst', 'sad', 'angry', 'disappointed', 'ugly'])
        
        words = text.lower().split()
        
        positive_count = sum(1 for word in words if word in positive_words)
        negative_count = sum(1 for word in words if word in negative_words)
        total_sentiment_words = positive_count + negative_count
        
        if total_sentiment_words == 0:
            return {'positive': 0.5, 'negative': 0.5, 'neutral': 1.0}
        
        sentiment_scores = {
            'positive': positive_count / total_sentiment_words,
            'negative': negative_count / total_sentiment_words,
            'neutral': 1 - (total_sentiment_words / len(words))
        }
        
        return sentiment_scores

print("\n6. 고급 텍스트 분석")
print("-" * 25)

analyzer = AdvancedTextAnalyzer()

# 샘플 텍스트
sample_document = """
Artificial intelligence is transforming the world. Machine learning algorithms 
are becoming more sophisticated. Deep learning has achieved remarkable results 
in computer vision and natural language processing. The future of AI is very promising.
However, we must also consider ethical implications and potential risks.
"""

# 텍스트 통계
stats = analyzer.calculate_text_statistics(sample_document)
print("\n텍스트 통계:")
for key, value in stats.items():
    print(f"  {key}: {value:.2f}" if isinstance(value, float) else f"  {key}: {value}")

# N-gram 추출
bigrams = analyzer.extract_ngrams(sample_document, n=2)
print(f"\nBigrams (첫 5개): {bigrams[:5]}")

# 토픽 모델링
test_documents = [
    "Machine learning and deep learning are subsets of artificial intelligence.",
    "Sports teams compete in championships to win trophies.",
    "The stock market showed significant gains today.",
    "New smartphones feature advanced camera technology.",
    "Climate change is a pressing global issue."
]

clusters, topics = analyzer.topic_modeling_simple(test_documents, n_topics=3)
print("\n토픽 모델링 결과:")
for i, topic_words in enumerate(topics):
    print(f"  Topic {i+1}: {', '.join(topic_words[:5])}")

# 문서 요약
summary = analyzer.document_summarization(sample_document, num_sentences=2)
print(f"\n문서 요약:\n{summary}")

# 감성 분석
sentiment = analyzer.sentiment_analysis_simple(sample_document)
print(f"\n감성 분석:")
for key, score in sentiment.items():
    print(f"  {key}: {score:.3f}")

# =====================================================
# 7. 텍스트 임베딩 시각화
# =====================================================

print("\n7. 텍스트 임베딩 시각화")
print("-" * 30)

# 다양한 문서들 생성
categories_docs = {
    'AI': [
        "Machine learning is revolutionizing technology",
        "Deep learning neural networks are powerful",
        "Artificial intelligence will change the future"
    ],
    'Sports': [
        "The team won the championship game",
        "Athletes train hard for competitions",
        "Sports bring people together"
    ],
    'Business': [
        "The stock market is volatile today",
        "Companies invest in new technologies",
        "Business strategies drive growth"
    ]
}

# 모든 문서와 레이블
all_docs = []
all_labels = []
all_categories = []

for category, docs in categories_docs.items():
    for doc in docs:
        all_docs.append(doc)
        all_categories.append(category)
        all_labels.append(list(categories_docs.keys()).index(category))

# TF-IDF 벡터화
vectorizer = TfidfVectorizer(max_features=50)
doc_vectors = vectorizer.fit_transform(all_docs)

# PCA로 차원 축소
pca = PCA(n_components=2)
doc_embeddings = pca.fit_transform(doc_vectors.toarray())

# 시각화
plt.figure(figsize=(12, 8))
colors = ['red', 'blue', 'green']
markers = ['o', 's', '^']

for i, category in enumerate(categories_docs.keys()):
    mask = np.array(all_categories) == category
    plt.scatter(doc_embeddings[mask, 0], doc_embeddings[mask, 1], 
               c=colors[i], marker=markers[i], s=100, label=category, alpha=0.7)
    
    # 텍스트 레이블 추가
    for j, (x, y) in enumerate(doc_embeddings[mask]):
        plt.annotate(f"{category[:2]}{j+1}", (x, y), fontsize=8)

plt.xlabel('First Principal Component')
plt.ylabel('Second Principal Component')
plt.title('Document Embeddings Visualization (TF-IDF + PCA)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# =====================================================
# Week 11 총정리
# =====================================================

print("\n" + "="*60)
print("Week 11: Text Preprocessing and Feature Extraction 완료!")
print("="*60)

summary = """
이번 주차에서 학습한 내용:

1. 텍스트 전처리:
   - 텍스트 정제 (HTML, URL, 특수문자 제거)
   - 토큰화 (단어, 문장, 정규표현식)
   - 불용어 제거
   - 어간 추출 (Stemming) & 표제어 추출 (Lemmatization)
   - 품사 태깅 & 개체명 인식

2. 특징 추출:
   - Bag of Words (BoW)
   - TF-IDF (Term Frequency-Inverse Document Frequency)
   - N-gram 추출

3. Word Embeddings:
   - Word2Vec (Skip-gram) 구현
   - 단어 유사도 계산
   - 임베딩 시각화

4. 한국어 자연어 처리:
   - 한국어 토큰화
   - 한국어 불용어 처리
   - 한국어 정규화

5. 텍스트 분류 프로젝트:
   - TF-IDF + Naive Bayes 분류기
   - 모델 평가 및 시각화
   - PCA/t-SNE 차원 축소

6. 고급 텍스트 분석:
   - 텍스트 통계 분석
   - 토픽 모델링 (K-means)
   - 문서 요약 (추출적)
   - 감성 분석

다음 주차에서는 언어 모델과 텍스트 생성에 대해 학습합니다.
"""

print(summary)