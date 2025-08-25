"""
머신러닝 응용 과정 - Week 7: 그래프 머신러닝
========================================

학습 내용:
- 그래프 특성 추출
- 그래프 임베딩 (Node2Vec, DeepWalk)
- 그래프 클러스터링
- 링크 예측

실습 과제:
- 소셜 네트워크 분석
- 추천 시스템 구현
- 지식 그래프 완성
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score, silhouette_score
import warnings
warnings.filterwarnings('ignore')

# 그래프 라이브러리
try:
    from node2vec import Node2Vec
    NODE2VEC_AVAILABLE = True
except ImportError:
    NODE2VEC_AVAILABLE = False
    print("node2vec 패키지가 설치되지 않았습니다. 일부 기능이 제한됩니다.")

try:
    from gensim.models import Word2Vec
    GENSIM_AVAILABLE = True
except ImportError:
    GENSIM_AVAILABLE = False
    print("gensim 패키지가 설치되지 않았습니다. 일부 기능이 제한됩니다.")

# 한글 폰트 설정
plt.rcParams['font.family'] = ['DejaVu Sans', 'Malgun Gothic', 'AppleGothic']
plt.rcParams['axes.unicode_minus'] = False

print("="*60)
print("Week 7: 그래프 머신러닝")
print("="*60)

# 1. 그래프 특성 추출
print("\n1. 그래프 특성 추출")
print("-" * 50)

class GraphFeatureExtractor:
    """그래프 특성 추출 클래스"""
    
    def __init__(self):
        self.features = {}
    
    def extract_node_features(self, G):
        """노드 특성 추출"""
        features = {}
        
        # 기본 중심성 지표
        features['degree_centrality'] = nx.degree_centrality(G)
        features['betweenness_centrality'] = nx.betweenness_centrality(G)
        features['closeness_centrality'] = nx.closeness_centrality(G)
        features['eigenvector_centrality'] = nx.eigenvector_centrality(G, max_iter=1000)
        
        # PageRank
        features['pagerank'] = nx.pagerank(G)
        
        # 클러스터링 계수
        features['clustering'] = nx.clustering(G)
        
        # 노드의 이웃 수
        features['degree'] = dict(G.degree())
        
        # 2-홉 이웃 수
        features['two_hop_neighbors'] = {}
        for node in G.nodes():
            two_hop = set()
            for neighbor in G.neighbors(node):
                for second_neighbor in G.neighbors(neighbor):
                    if second_neighbor != node:
                        two_hop.add(second_neighbor)
            features['two_hop_neighbors'][node] = len(two_hop)
        
        # 삼각형 참여도
        features['triangles'] = nx.triangles(G)
        
        return features
    
    def extract_graph_features(self, G):
        """전체 그래프 특성 추출"""
        features = {}
        
        # 기본 통계
        features['num_nodes'] = G.number_of_nodes()
        features['num_edges'] = G.number_of_edges()
        features['density'] = nx.density(G)
        features['transitivity'] = nx.transitivity(G)
        features['average_clustering'] = nx.average_clustering(G)
        
        # 연결성
        if nx.is_connected(G):
            features['diameter'] = nx.diameter(G)
            features['radius'] = nx.radius(G)
            features['average_shortest_path'] = nx.average_shortest_path_length(G)
        else:
            # 연결되지 않은 그래프의 경우 가장 큰 연결 구성 요소만 고려
            largest_cc = max(nx.connected_components(G), key=len)
            largest_cc_subgraph = G.subgraph(largest_cc)
            features['diameter'] = nx.diameter(largest_cc_subgraph)
            features['radius'] = nx.radius(largest_cc_subgraph)
            features['average_shortest_path'] = nx.average_shortest_path_length(largest_cc_subgraph)
        
        # 차수 분포
        degrees = [d for n, d in G.degree()]
        features['average_degree'] = np.mean(degrees)
        features['degree_std'] = np.std(degrees)
        features['max_degree'] = max(degrees)
        features['min_degree'] = min(degrees)
        
        return features
    
    def create_feature_matrix(self, G, node_list=None):
        """노드 특성 매트릭스 생성"""
        if node_list is None:
            node_list = list(G.nodes())
        
        # 노드 특성 추출
        node_features = self.extract_node_features(G)
        
        # 매트릭스 형태로 변환
        feature_names = list(node_features.keys())
        feature_matrix = np.zeros((len(node_list), len(feature_names)))
        
        for i, node in enumerate(node_list):
            for j, feature_name in enumerate(feature_names):
                feature_matrix[i, j] = node_features[feature_name][node]
        
        return feature_matrix, feature_names

def create_sample_graphs():
    """샘플 그래프 생성"""
    graphs = {}
    
    # 1. Karate Club 그래프
    graphs['karate'] = nx.karate_club_graph()
    
    # 2. 소규모 소셜 네트워크 시뮬레이션
    np.random.seed(42)
    graphs['social'] = nx.barabasi_albert_graph(n=100, m=3, seed=42)
    
    # 3. 작은 세상 네트워크
    graphs['small_world'] = nx.watts_strogatz_graph(n=50, k=6, p=0.3, seed=42)
    
    # 4. 커뮤니티가 있는 그래프
    graphs['community'] = nx.planted_partition_graph([20, 15, 25], 0.7, 0.1, seed=42)
    
    return graphs

# 그래프 생성 및 특성 추출
print("1.1 샘플 그래프 생성 및 특성 추출")
sample_graphs = create_sample_graphs()
feature_extractor = GraphFeatureExtractor()

# 각 그래프의 특성 분석
for name, G in sample_graphs.items():
    print(f"\n--- {name.upper()} 그래프 ---")
    graph_features = feature_extractor.extract_graph_features(G)
    
    print(f"노드 수: {graph_features['num_nodes']}")
    print(f"엣지 수: {graph_features['num_edges']}")
    print(f"밀도: {graph_features['density']:.4f}")
    print(f"평균 클러스터링: {graph_features['average_clustering']:.4f}")
    print(f"평균 차수: {graph_features['average_degree']:.2f}")

# 시각화
def plot_graph_analysis(graphs):
    """그래프 분석 시각화"""
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    
    for idx, (name, G) in enumerate(graphs.items()):
        # 그래프 그리기
        ax = axes[0, idx]
        pos = nx.spring_layout(G, seed=42)
        
        # 노드 크기는 차수에 비례
        node_sizes = [G.degree(n) * 50 for n in G.nodes()]
        
        nx.draw(G, pos, ax=ax, node_size=node_sizes, node_color='lightblue',
                edge_color='gray', alpha=0.7, with_labels=False)
        ax.set_title(f'{name.upper()} 그래프')
        
        # 차수 분포
        ax = axes[1, idx]
        degrees = [d for n, d in G.degree()]
        ax.hist(degrees, bins=15, alpha=0.7, edgecolor='black')
        ax.set_title(f'{name.upper()} 차수 분포')
        ax.set_xlabel('차수')
        ax.set_ylabel('빈도')
    
    plt.tight_layout()
    plt.show()

plot_graph_analysis(sample_graphs)

# 2. 그래프 임베딩
print("\n\n2. 그래프 임베딩")
print("-" * 50)

class GraphEmbedding:
    """그래프 임베딩 클래스"""
    
    def __init__(self):
        self.embeddings = {}
        self.models = {}
    
    def random_walk_embedding(self, G, dimensions=128, walk_length=80, num_walks=10, window_size=10):
        """랜덤 워크 기반 임베딩 (Node2Vec 스타일)"""
        if not NODE2VEC_AVAILABLE or not GENSIM_AVAILABLE:
            print("node2vec 또는 gensim이 필요합니다. 간단한 구현을 사용합니다.")
            return self.simple_spectral_embedding(G, dimensions)
        
        # Node2Vec 모델 생성
        node2vec = Node2Vec(G, dimensions=dimensions, walk_length=walk_length, 
                           num_walks=num_walks, workers=4, seed=42)
        
        # 임베딩 학습
        model = node2vec.fit(window=window_size, min_count=1, batch_words=4)
        
        # 임베딩 추출
        embeddings = {}
        for node in G.nodes():
            embeddings[node] = model.wv[str(node)]
        
        self.models['node2vec'] = model
        return embeddings
    
    def simple_spectral_embedding(self, G, dimensions=128):
        """간단한 스펙트럼 임베딩"""
        # 인접 행렬
        A = nx.adjacency_matrix(G).toarray()
        
        # 라플라시안 행렬
        D = np.diag(np.sum(A, axis=1))
        L = D - A
        
        # 고유값 분해
        eigenvals, eigenvecs = np.linalg.eigh(L)
        
        # 가장 작은 고유값들에 해당하는 고유벡터 선택
        # (첫 번째 고유벡터는 제외 - 상수 벡터)
        n_components = min(dimensions, len(eigenvals) - 1)
        embedding_matrix = eigenvecs[:, 1:n_components+1]
        
        # 차원이 부족한 경우 0으로 패딩
        if embedding_matrix.shape[1] < dimensions:
            padding = np.zeros((embedding_matrix.shape[0], dimensions - embedding_matrix.shape[1]))
            embedding_matrix = np.hstack([embedding_matrix, padding])
        
        # 노드별 임베딩
        embeddings = {}
        for i, node in enumerate(G.nodes()):
            embeddings[node] = embedding_matrix[i]
        
        return embeddings
    
    def deepwalk_style_embedding(self, G, dimensions=128, num_walks=10, walk_length=40):
        """DeepWalk 스타일 임베딩"""
        if not GENSIM_AVAILABLE:
            print("gensim이 필요합니다. 스펙트럼 임베딩을 사용합니다.")
            return self.simple_spectral_embedding(G, dimensions)
        
        # 랜덤 워크 생성
        walks = []
        nodes = list(G.nodes())
        
        for _ in range(num_walks):
            np.random.shuffle(nodes)
            for node in nodes:
                walk = self.random_walk(G, node, walk_length)
                walks.append([str(n) for n in walk])
        
        # Word2Vec 모델 학습
        model = Word2Vec(walks, vector_size=dimensions, window=10, min_count=1, 
                        sg=1, workers=4, epochs=5, seed=42)
        
        # 임베딩 추출
        embeddings = {}
        for node in G.nodes():
            if str(node) in model.wv:
                embeddings[node] = model.wv[str(node)]
            else:
                embeddings[node] = np.random.randn(dimensions)
        
        self.models['deepwalk'] = model
        return embeddings
    
    def random_walk(self, G, start_node, walk_length):
        """단일 랜덤 워크 생성"""
        walk = [start_node]
        current_node = start_node
        
        for _ in range(walk_length - 1):
            neighbors = list(G.neighbors(current_node))
            if len(neighbors) == 0:
                break
            current_node = np.random.choice(neighbors)
            walk.append(current_node)
        
        return walk
    
    def visualize_embeddings(self, embeddings, labels=None, method='tsne'):
        """임베딩 시각화"""
        # 임베딩 매트릭스 생성
        nodes = list(embeddings.keys())
        embedding_matrix = np.array([embeddings[node] for node in nodes])
        
        # 차원 축소
        if method == 'tsne':
            reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(nodes)-1))
        else:
            reducer = PCA(n_components=2, random_state=42)
        
        embedded_2d = reducer.fit_transform(embedding_matrix)
        
        # 시각화
        plt.figure(figsize=(10, 8))
        
        if labels is not None:
            unique_labels = list(set(labels.values()))
            colors = plt.cm.Set3(np.linspace(0, 1, len(unique_labels)))
            
            for i, label in enumerate(unique_labels):
                mask = [labels.get(node, 0) == label for node in nodes]
                plt.scatter(embedded_2d[mask, 0], embedded_2d[mask, 1], 
                           c=[colors[i]], label=f'Group {label}', alpha=0.7, s=50)
            plt.legend()
        else:
            plt.scatter(embedded_2d[:, 0], embedded_2d[:, 1], alpha=0.7, s=50)
        
        plt.title(f'그래프 임베딩 시각화 ({method.upper()})')
        plt.xlabel('Dimension 1')
        plt.ylabel('Dimension 2')
        plt.grid(True, alpha=0.3)
        plt.show()
        
        return embedded_2d

# 그래프 임베딩 실습
print("2.1 다양한 임베딩 방법 비교")

# Karate Club 그래프로 임베딩 테스트
G = sample_graphs['karate']
embedding_model = GraphEmbedding()

# 다양한 임베딩 방법 적용
embeddings = {}
embeddings['spectral'] = embedding_model.simple_spectral_embedding(G, dimensions=64)

if NODE2VEC_AVAILABLE and GENSIM_AVAILABLE:
    embeddings['node2vec'] = embedding_model.random_walk_embedding(G, dimensions=64)
    embeddings['deepwalk'] = embedding_model.deepwalk_style_embedding(G, dimensions=64)

# 실제 클럽 라벨 (Karate Club 그래프의 경우)
true_labels = {}
for node in G.nodes():
    true_labels[node] = G.nodes[node]['club']

# 임베딩 시각화
for name, emb in embeddings.items():
    print(f"\n{name.upper()} 임베딩 시각화")
    embedding_model.visualize_embeddings(emb, labels=true_labels, method='tsne')

# 3. 그래프 클러스터링
print("\n\n3. 그래프 클러스터링")
print("-" * 50)

class GraphClustering:
    """그래프 클러스터링 클래스"""
    
    def __init__(self):
        self.clusters = {}
    
    def spectral_clustering(self, G, n_clusters=2):
        """스펙트럼 클러스터링"""
        # 인접 행렬
        A = nx.adjacency_matrix(G)
        
        # 스펙트럼 클러스터링
        clustering = SpectralClustering(n_clusters=n_clusters, random_state=42, 
                                       affinity='precomputed')
        cluster_labels = clustering.fit_predict(A)
        
        # 노드-클러스터 매핑
        clusters = {}
        for i, node in enumerate(G.nodes()):
            clusters[node] = cluster_labels[i]
        
        return clusters
    
    def modularity_clustering(self, G):
        """모듈라리티 기반 클러스터링 (Louvain 알고리즘)"""
        try:
            # NetworkX의 community detection
            import networkx.algorithms.community as nx_comm
            communities = nx_comm.greedy_modularity_communities(G)
            
            # 노드-클러스터 매핑
            clusters = {}
            for i, community in enumerate(communities):
                for node in community:
                    clusters[node] = i
            
            return clusters
            
        except ImportError:
            print("NetworkX community 모듈이 필요합니다. 간단한 클러스터링을 사용합니다.")
            return self.spectral_clustering(G, n_clusters=2)
    
    def embedding_based_clustering(self, embeddings, n_clusters=2):
        """임베딩 기반 클러스터링"""
        # 임베딩 매트릭스 생성
        nodes = list(embeddings.keys())
        embedding_matrix = np.array([embeddings[node] for node in nodes])
        
        # K-means 클러스터링
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        cluster_labels = kmeans.fit_predict(embedding_matrix)
        
        # 노드-클러스터 매핑
        clusters = {}
        for i, node in enumerate(nodes):
            clusters[node] = cluster_labels[i]
        
        return clusters
    
    def evaluate_clustering(self, true_labels, predicted_labels):
        """클러스터링 평가"""
        # 공통 노드만 고려
        common_nodes = set(true_labels.keys()) & set(predicted_labels.keys())
        
        if len(common_nodes) == 0:
            return None
        
        y_true = [true_labels[node] for node in common_nodes]
        y_pred = [predicted_labels[node] for node in common_nodes]
        
        # 평가 지표
        ari = adjusted_rand_score(y_true, y_pred)
        
        return {'ari': ari, 'n_common_nodes': len(common_nodes)}
    
    def visualize_clustering(self, G, clusters, title="Graph Clustering"):
        """클러스터링 결과 시각화"""
        plt.figure(figsize=(12, 8))
        
        pos = nx.spring_layout(G, seed=42)
        
        # 클러스터별 색상
        unique_clusters = list(set(clusters.values()))
        colors = plt.cm.Set3(np.linspace(0, 1, len(unique_clusters)))
        
        for i, cluster in enumerate(unique_clusters):
            cluster_nodes = [node for node, c in clusters.items() if c == cluster]
            nx.draw_networkx_nodes(G, pos, nodelist=cluster_nodes, 
                                 node_color=[colors[i]], node_size=300, 
                                 alpha=0.8, label=f'Cluster {cluster}')
        
        # 엣지 그리기
        nx.draw_networkx_edges(G, pos, alpha=0.5, edge_color='gray')
        nx.draw_networkx_labels(G, pos, font_size=8)
        
        plt.title(title)
        plt.legend()
        plt.axis('off')
        plt.tight_layout()
        plt.show()

# 그래프 클러스터링 실습
print("3.1 다양한 클러스터링 방법 비교")

G = sample_graphs['karate']
clustering_model = GraphClustering()

# 다양한 클러스터링 방법 적용
clustering_results = {}

# 스펙트럼 클러스터링
clustering_results['spectral'] = clustering_model.spectral_clustering(G, n_clusters=2)

# 모듈라리티 기반 클러스터링
clustering_results['modularity'] = clustering_model.modularity_clustering(G)

# 임베딩 기반 클러스터링
if 'spectral' in embeddings:
    clustering_results['embedding'] = clustering_model.embedding_based_clustering(
        embeddings['spectral'], n_clusters=2
    )

# 클러스터링 결과 평가
print("\n클러스터링 성능 비교:")
for method, clusters in clustering_results.items():
    evaluation = clustering_model.evaluate_clustering(true_labels, clusters)
    if evaluation:
        print(f"{method.upper()}: ARI = {evaluation['ari']:.3f}")

# 시각화
for method, clusters in clustering_results.items():
    clustering_model.visualize_clustering(G, clusters, f"{method.upper()} 클러스터링")

# 4. 링크 예측
print("\n\n4. 링크 예측")
print("-" * 50)

class LinkPrediction:
    """링크 예측 클래스"""
    
    def __init__(self):
        self.models = {}
        self.features = {}
    
    def create_link_features(self, G, edge_list):
        """링크 특성 생성"""
        features = []
        
        for u, v in edge_list:
            feature_vector = []
            
            # 1. Common neighbors
            common_neighbors = len(list(nx.common_neighbors(G, u, v)))
            feature_vector.append(common_neighbors)
            
            # 2. Jaccard coefficient
            if G.degree(u) + G.degree(v) - common_neighbors > 0:
                jaccard = common_neighbors / (G.degree(u) + G.degree(v) - common_neighbors)
            else:
                jaccard = 0
            feature_vector.append(jaccard)
            
            # 3. Adamic-Adar index
            aa_index = 0
            for cn in nx.common_neighbors(G, u, v):
                if G.degree(cn) > 1:
                    aa_index += 1 / np.log(G.degree(cn))
            feature_vector.append(aa_index)
            
            # 4. Preferential attachment
            pref_attachment = G.degree(u) * G.degree(v)
            feature_vector.append(pref_attachment)
            
            # 5. Resource allocation
            ra_index = 0
            for cn in nx.common_neighbors(G, u, v):
                if G.degree(cn) > 0:
                    ra_index += 1 / G.degree(cn)
            feature_vector.append(ra_index)
            
            # 6. Shortest path (존재하는 경우)
            try:
                shortest_path = nx.shortest_path_length(G, u, v)
            except nx.NetworkXNoPath:
                shortest_path = float('inf')
            feature_vector.append(shortest_path if shortest_path != float('inf') else 10)
            
            features.append(feature_vector)
        
        return np.array(features)
    
    def prepare_link_prediction_data(self, G, test_ratio=0.2):
        """링크 예측을 위한 데이터 준비"""
        # 모든 엣지
        all_edges = list(G.edges())
        
        # 테스트용 엣지 선택 (제거할 엣지)
        n_test_edges = int(len(all_edges) * test_ratio)
        test_edges = np.random.choice(len(all_edges), n_test_edges, replace=False)
        
        # 학습용 그래프 생성 (테스트 엣지 제거)
        G_train = G.copy()
        removed_edges = []
        for i in test_edges:
            edge = all_edges[i]
            # 연결성을 깨뜨리지 않는 엣지만 제거
            G_train.remove_edge(*edge)
            if nx.is_connected(G_train):
                removed_edges.append(edge)
            else:
                G_train.add_edge(*edge)  # 다시 추가
        
        # 음성 샘플 생성 (존재하지 않는 엣지)
        non_edges = []
        nodes = list(G.nodes())
        while len(non_edges) < len(removed_edges):
            u, v = np.random.choice(nodes, 2, replace=False)
            if not G.has_edge(u, v) and u != v:
                non_edges.append((u, v))
        
        # 특성 생성
        positive_features = self.create_link_features(G_train, removed_edges)
        negative_features = self.create_link_features(G_train, non_edges)
        
        # 데이터 결합
        X = np.vstack([positive_features, negative_features])
        y = np.hstack([np.ones(len(removed_edges)), np.zeros(len(non_edges))])
        
        return G_train, X, y, removed_edges, non_edges
    
    def train_link_predictor(self, X, y):
        """링크 예측 모델 학습"""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        # 모델들
        models = {
            'logistic': LogisticRegression(random_state=42),
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42)
        }
        
        results = {}
        for name, model in models.items():
            # 학습
            model.fit(X_train, y_train)
            
            # 예측
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]
            
            # 평가
            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            auc = roc_auc_score(y_test, y_proba)
            
            results[name] = {
                'model': model,
                'accuracy': accuracy,
                'f1': f1,
                'auc': auc
            }
        
        self.models = results
        return results
    
    def embedding_based_link_prediction(self, embeddings, removed_edges, non_edges):
        """임베딩 기반 링크 예측"""
        # 임베딩 기반 특성 생성
        def get_edge_embedding(u, v, embeddings):
            # 노드 임베딩의 요소별 곱 (Hadamard product)
            return embeddings[u] * embeddings[v]
        
        positive_features = [get_edge_embedding(u, v, embeddings) for u, v in removed_edges]
        negative_features = [get_edge_embedding(u, v, embeddings) for u, v in non_edges]
        
        X = np.vstack([positive_features, negative_features])
        y = np.hstack([np.ones(len(removed_edges)), np.zeros(len(non_edges))])
        
        # 모델 학습
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)
        
        # 평가
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        
        return {
            'model': model,
            'accuracy': accuracy,
            'f1': f1,
            'auc': auc
        }

# 링크 예측 실습
print("4.1 링크 예측 데이터 준비")

G = sample_graphs['social']
link_predictor = LinkPrediction()

# 데이터 준비
np.random.seed(42)
G_train, X, y, removed_edges, non_edges = link_predictor.prepare_link_prediction_data(G)

print(f"원본 그래프: {G.number_of_nodes()}개 노드, {G.number_of_edges()}개 엣지")
print(f"학습 그래프: {G_train.number_of_nodes()}개 노드, {G_train.number_of_edges()}개 엣지")
print(f"제거된 엣지: {len(removed_edges)}개")
print(f"음성 샘플: {len(non_edges)}개")

# 전통적인 방법으로 링크 예측
print("\n4.2 전통적인 특성 기반 링크 예측")
traditional_results = link_predictor.train_link_predictor(X, y)

print("전통적인 방법 성능:")
for method, result in traditional_results.items():
    print(f"{method.upper()}: Accuracy={result['accuracy']:.3f}, F1={result['f1']:.3f}, AUC={result['auc']:.3f}")

# 임베딩 기반 링크 예측
if 'spectral' in embeddings and len(embeddings['spectral']) >= len(removed_edges[0]) if removed_edges else False:
    print("\n4.3 임베딩 기반 링크 예측")
    
    # 새로운 그래프로 임베딩 생성
    train_embeddings = embedding_model.simple_spectral_embedding(G_train, dimensions=64)
    
    embedding_result = link_predictor.embedding_based_link_prediction(
        train_embeddings, removed_edges, non_edges
    )
    
    print("임베딩 기반 방법 성능:")
    print(f"Accuracy={embedding_result['accuracy']:.3f}, F1={embedding_result['f1']:.3f}, AUC={embedding_result['auc']:.3f}")

# 5. 추천 시스템 구현
print("\n\n5. 그래프 기반 추천 시스템")
print("-" * 50)

class GraphRecommendationSystem:
    """그래프 기반 추천 시스템"""
    
    def __init__(self):
        self.user_item_graph = None
        self.embeddings = {}
    
    def create_bipartite_graph(self, user_item_matrix):
        """사용자-아이템 이분 그래프 생성"""
        G = nx.Graph()
        
        n_users, n_items = user_item_matrix.shape
        
        # 노드 추가
        user_nodes = [f'u_{i}' for i in range(n_users)]
        item_nodes = [f'i_{j}' for j in range(n_items)]
        
        G.add_nodes_from(user_nodes, bipartite=0)
        G.add_nodes_from(item_nodes, bipartite=1)
        
        # 엣지 추가 (평점이 있는 경우)
        for i in range(n_users):
            for j in range(n_items):
                if user_item_matrix[i, j] > 0:
                    G.add_edge(f'u_{i}', f'i_{j}', weight=user_item_matrix[i, j])
        
        self.user_item_graph = G
        return G
    
    def collaborative_filtering_recommendations(self, user_id, n_recommendations=5):
        """협업 필터링 기반 추천"""
        user_node = f'u_{user_id}'
        
        # 사용자가 상호작용한 아이템들
        user_items = set(self.user_item_graph.neighbors(user_node))
        
        # 아이템별 점수 계산
        item_scores = {}
        
        # 모든 아이템에 대해
        for item_node in self.user_item_graph.nodes():
            if item_node.startswith('i_') and item_node not in user_items:
                score = 0
                
                # 해당 아이템과 연결된 사용자들
                item_users = set(self.user_item_graph.neighbors(item_node))
                
                # 공통 아이템을 가진 유사한 사용자들과의 유사도 계산
                for other_user in item_users:
                    if other_user != user_node:
                        # 사용자 간 유사도 (공통 아이템 수)
                        other_user_items = set(self.user_item_graph.neighbors(other_user))
                        similarity = len(user_items & other_user_items) / len(user_items | other_user_items)
                        
                        # 평점 가중치
                        if self.user_item_graph.has_edge(other_user, item_node):
                            rating = self.user_item_graph[other_user][item_node].get('weight', 1)
                            score += similarity * rating
                
                if score > 0:
                    item_scores[item_node] = score
        
        # 상위 N개 추천
        sorted_items = sorted(item_scores.items(), key=lambda x: x[1], reverse=True)
        recommendations = [item for item, score in sorted_items[:n_recommendations]]
        
        return recommendations, item_scores
    
    def random_walk_recommendations(self, user_id, n_recommendations=5, walk_length=10, n_walks=100):
        """랜덤 워크 기반 추천"""
        user_node = f'u_{user_id}'
        
        # 사용자가 이미 상호작용한 아이템
        user_items = set(self.user_item_graph.neighbors(user_node))
        
        # 랜덤 워크로 아이템 방문 빈도 계산
        item_visit_counts = {}
        
        for _ in range(n_walks):
            current_node = user_node
            
            for _ in range(walk_length):
                neighbors = list(self.user_item_graph.neighbors(current_node))
                if len(neighbors) == 0:
                    break
                
                # 가중치가 있는 경우 가중 선택
                weights = []
                for neighbor in neighbors:
                    if self.user_item_graph.has_edge(current_node, neighbor):
                        weight = self.user_item_graph[current_node][neighbor].get('weight', 1)
                        weights.append(weight)
                    else:
                        weights.append(1)
                
                # 정규화
                weights = np.array(weights)
                weights = weights / weights.sum()
                
                # 다음 노드 선택
                current_node = np.random.choice(neighbors, p=weights)
                
                # 아이템 노드인 경우 카운트
                if current_node.startswith('i_') and current_node not in user_items:
                    item_visit_counts[current_node] = item_visit_counts.get(current_node, 0) + 1
        
        # 상위 N개 추천
        sorted_items = sorted(item_visit_counts.items(), key=lambda x: x[1], reverse=True)
        recommendations = [item for item, count in sorted_items[:n_recommendations]]
        
        return recommendations, item_visit_counts

def create_sample_rating_data(n_users=50, n_items=30, sparsity=0.1):
    """샘플 평점 데이터 생성"""
    np.random.seed(42)
    
    # 희소 평점 매트릭스 생성
    user_item_matrix = np.zeros((n_users, n_items))
    
    # 일부 사용자-아이템 쌍에만 평점 부여
    n_ratings = int(n_users * n_items * sparsity)
    
    for _ in range(n_ratings):
        user_id = np.random.randint(0, n_users)
        item_id = np.random.randint(0, n_items)
        rating = np.random.randint(1, 6)  # 1-5 평점
        user_item_matrix[user_id, item_id] = rating
    
    return user_item_matrix

# 추천 시스템 실습
print("5.1 그래프 기반 추천 시스템 구축")

# 샘플 평점 데이터 생성
rating_matrix = create_sample_rating_data(n_users=30, n_items=20, sparsity=0.15)

print(f"평점 매트릭스: {rating_matrix.shape}")
print(f"총 평점 수: {np.sum(rating_matrix > 0)}")
print(f"희소성: {np.sum(rating_matrix > 0) / (rating_matrix.shape[0] * rating_matrix.shape[1]):.3f}")

# 추천 시스템 생성
rec_system = GraphRecommendationSystem()
bipartite_graph = rec_system.create_bipartite_graph(rating_matrix)

print(f"이분 그래프: {bipartite_graph.number_of_nodes()}개 노드, {bipartite_graph.number_of_edges()}개 엣지")

# 특정 사용자에 대한 추천
test_user = 5
print(f"\n사용자 {test_user}에 대한 추천:")

# 협업 필터링 추천
cf_recs, cf_scores = rec_system.collaborative_filtering_recommendations(test_user)
print(f"협업 필터링 추천: {cf_recs}")

# 랜덤 워크 추천
rw_recs, rw_counts = rec_system.random_walk_recommendations(test_user)
print(f"랜덤 워크 추천: {rw_recs}")

# 추천 시스템 시각화
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# 이분 그래프 시각화
pos = nx.spring_layout(bipartite_graph, seed=42)
user_nodes = [n for n in bipartite_graph.nodes() if n.startswith('u_')]
item_nodes = [n for n in bipartite_graph.nodes() if n.startswith('i_')]

nx.draw_networkx_nodes(bipartite_graph, pos, nodelist=user_nodes, 
                       node_color='lightblue', node_size=100, ax=axes[0])
nx.draw_networkx_nodes(bipartite_graph, pos, nodelist=item_nodes, 
                       node_color='lightcoral', node_size=100, ax=axes[0])
nx.draw_networkx_edges(bipartite_graph, pos, alpha=0.3, ax=axes[0])

axes[0].set_title('사용자-아이템 이분 그래프')
axes[0].axis('off')

# 평점 분포
ratings = rating_matrix[rating_matrix > 0]
axes[1].hist(ratings, bins=5, alpha=0.7, edgecolor='black')
axes[1].set_title('평점 분포')
axes[1].set_xlabel('평점')
axes[1].set_ylabel('빈도')

plt.tight_layout()
plt.show()

print("\n" + "="*60)
print("Week 7: 그래프 머신러닝 완료!")
print("="*60)

print("\n주요 학습 내용:")
print("1. 그래프 특성 추출 (중심성 지표, 클러스터링 계수 등)")
print("2. 그래프 임베딩 (Node2Vec, DeepWalk, Spectral Embedding)")
print("3. 그래프 클러스터링 (스펙트럼, 모듈라리티, 임베딩 기반)")
print("4. 링크 예측 (전통적 특성, 임베딩 기반)")
print("5. 그래프 기반 추천 시스템")

print("\n실무 활용 팁:")
print("• 소셜 네트워크 분석에서 영향력 있는 노드 식별")
print("• 추천 시스템에서 사용자-아이템 관계 모델링")
print("• 지식 그래프에서 누락된 관계 예측")
print("• 생물학적 네트워크에서 단백질 상호작용 분석")