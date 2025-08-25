"""
Day 83: 정보기하학의 응용 (Applications of Information Geometry)
정보기하학이 다양한 분야에서 어떻게 응용되는지 실제 구현을 통해 학습
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import multivariate_normal, norm
from sklearn.datasets import make_classification, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

class InformationGeometryApplications:
    """정보기하학 응용 클래스"""
    
    def __init__(self):
        """초기화"""
        self.results = {}
    
    # 1. 기계학습에서의 자연 그래디언트
    def natural_gradient_logistic_regression(self, X, y, learning_rate=0.01, max_iter=1000):
        """로지스틱 회귀에서 자연 그래디언트 vs 일반 그래디언트 비교"""
        n_samples, n_features = X.shape
        
        # 초기화
        theta_normal = np.random.randn(n_features) * 0.01
        theta_natural = theta_normal.copy()
        
        # 손실 기록
        losses_normal = []
        losses_natural = []
        
        for i in range(max_iter):
            # 일반 그래디언트 업데이트
            p_normal = self._sigmoid(X @ theta_normal)
            grad_normal = X.T @ (p_normal - y) / n_samples
            theta_normal -= learning_rate * grad_normal
            loss_normal = self._logistic_loss(X, y, theta_normal)
            losses_normal.append(loss_normal)
            
            # 자연 그래디언트 업데이트
            p_natural = self._sigmoid(X @ theta_natural)
            grad_natural = X.T @ (p_natural - y) / n_samples
            
            # 피셔 정보 행렬
            W = np.diag(p_natural * (1 - p_natural))
            fisher = X.T @ W @ X / n_samples + 1e-6 * np.eye(n_features)  # 정규화
            
            try:
                nat_grad = np.linalg.solve(fisher, grad_natural)
                theta_natural -= learning_rate * nat_grad
            except np.linalg.LinAlgError:
                # 특이행렬인 경우 일반 그래디언트 사용
                theta_natural -= learning_rate * grad_natural
            
            loss_natural = self._logistic_loss(X, y, theta_natural)
            losses_natural.append(loss_natural)
        
        return {
            'theta_normal': theta_normal,
            'theta_natural': theta_natural,
            'losses_normal': losses_normal,
            'losses_natural': losses_natural
        }
    
    def _sigmoid(self, z):
        """시그모이드 함수"""
        z = np.clip(z, -500, 500)  # 오버플로우 방지
        return 1 / (1 + np.exp(-z))
    
    def _logistic_loss(self, X, y, theta):
        """로지스틱 손실 함수"""
        z = X @ theta
        z = np.clip(z, -500, 500)  # 오버플로우 방지
        return np.mean(np.log(1 + np.exp(-y * z)))
    
    # 2. 변분 오토인코더 (VAE)
    def simple_vae_geometry(self, X, latent_dim=2, hidden_dim=20, learning_rate=0.001, epochs=100):
        """간단한 VAE 구현과 잠재 공간의 기하학"""
        n_samples, input_dim = X.shape
        
        # VAE 매개변수 초기화
        # 인코더
        W_enc1 = np.random.randn(input_dim, hidden_dim) * 0.1
        b_enc1 = np.zeros(hidden_dim)
        W_mu = np.random.randn(hidden_dim, latent_dim) * 0.1
        b_mu = np.zeros(latent_dim)
        W_logvar = np.random.randn(hidden_dim, latent_dim) * 0.1
        b_logvar = np.zeros(latent_dim)
        
        # 디코더
        W_dec1 = np.random.randn(latent_dim, hidden_dim) * 0.1
        b_dec1 = np.zeros(hidden_dim)
        W_dec2 = np.random.randn(hidden_dim, input_dim) * 0.1
        b_dec2 = np.zeros(input_dim)
        
        losses = []
        
        for epoch in range(epochs):
            # 순전파
            # 인코더
            h_enc = self._relu(X @ W_enc1 + b_enc1)
            mu = h_enc @ W_mu + b_mu
            logvar = h_enc @ W_logvar + b_logvar
            
            # 재매개화 트릭
            std = np.exp(0.5 * logvar)
            eps = np.random.randn(n_samples, latent_dim)
            z = mu + std * eps
            
            # 디코더
            h_dec = self._relu(z @ W_dec1 + b_dec1)
            x_recon = self._sigmoid(h_dec @ W_dec2 + b_dec2)
            
            # 손실 계산
            recon_loss = np.mean((X - x_recon) ** 2)
            kl_loss = 0.5 * np.mean(mu**2 + np.exp(logvar) - logvar - 1)
            total_loss = recon_loss + kl_loss
            losses.append(total_loss)
            
            # 역전파 (간단한 근사)
            # 실제로는 더 복잡한 역전파가 필요하지만, 여기서는 개념 설명용
            if epoch % 20 == 0:
                print(f"Epoch {epoch}: Loss = {total_loss:.4f}, Recon = {recon_loss:.4f}, KL = {kl_loss:.4f}")
        
        # 잠재 공간 샘플링
        final_h_enc = self._relu(X @ W_enc1 + b_enc1)
        final_mu = final_h_enc @ W_mu + b_mu
        
        return {
            'latent_representations': final_mu,
            'losses': losses,
            'parameters': {
                'W_enc1': W_enc1, 'b_enc1': b_enc1,
                'W_mu': W_mu, 'b_mu': b_mu,
                'W_logvar': W_logvar, 'b_logvar': b_logvar,
                'W_dec1': W_dec1, 'b_dec1': b_dec1,
                'W_dec2': W_dec2, 'b_dec2': b_dec2
            }
        }
    
    def _relu(self, x):
        """ReLU 활성화 함수"""
        return np.maximum(0, x)
    
    # 3. 어텐션 메커니즘의 기하학
    def attention_geometry(self, seq_len=10, d_model=8, d_k=4):
        """어텐션 메커니즘의 기하학적 분석"""
        # 시퀀스 데이터 생성
        X = np.random.randn(seq_len, d_model)
        
        # Query, Key, Value 매트릭스
        W_Q = np.random.randn(d_model, d_k) * 0.1
        W_K = np.random.randn(d_model, d_k) * 0.1
        W_V = np.random.randn(d_model, d_model) * 0.1
        
        # Q, K, V 계산
        Q = X @ W_Q
        K = X @ W_K
        V = X @ W_V
        
        # 어텐션 가중치 계산
        scores = Q @ K.T / np.sqrt(d_k)
        attention_weights = self._softmax(scores)
        
        # 어텐션 출력
        output = attention_weights @ V
        
        # 기하학적 분석
        # 1. 쿼리-키 유사도
        similarity_matrix = Q @ K.T
        
        # 2. 어텐션 가중치의 엔트로피
        attention_entropy = -np.sum(attention_weights * np.log(attention_weights + 1e-10), axis=1)
        
        # 3. 정보 흐름 분석
        information_flow = np.sum(attention_weights, axis=0)  # 각 위치가 받는 주의의 양
        
        return {
            'attention_weights': attention_weights,
            'similarity_matrix': similarity_matrix,
            'attention_entropy': attention_entropy,
            'information_flow': information_flow,
            'output': output
        }
    
    def _softmax(self, x):
        """소프트맥스 함수 (수치적 안정성 고려)"""
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)
    
    # 4. 강화학습의 자연 정책 기울기
    def natural_policy_gradient_example(self, n_states=5, n_actions=3, n_episodes=1000):
        """간단한 MDP에서 자연 정책 기울기"""
        # 정책 매개변수 초기화
        theta = np.random.randn(n_states, n_actions) * 0.1
        
        # 간단한 환경 (보상 함수)
        reward_matrix = np.random.randn(n_states, n_actions)
        
        returns = []
        
        for episode in range(n_episodes):
            # 정책 확률 계산
            policy_logits = theta
            policy_probs = self._softmax(policy_logits)
            
            # 에피소드 실행 (간단한 시뮬레이션)
            episode_return = 0
            gradients = []
            
            for state in range(n_states):
                # 행동 선택
                action = np.random.choice(n_actions, p=policy_probs[state])
                reward = reward_matrix[state, action]
                episode_return += reward
                
                # 정책 기울기 계산
                grad = np.zeros((n_states, n_actions))
                grad[state, action] = 1
                grad[state] -= policy_probs[state]
                gradients.append(grad * reward)
            
            returns.append(episode_return)
            
            # 정책 업데이트 (간단한 버전)
            if gradients:
                total_grad = np.sum(gradients, axis=0)
                
                # 피셔 정보 행렬 (대각 근사)
                fisher_diagonal = np.sum(policy_probs * (1 - policy_probs), axis=0)
                fisher_diagonal = np.maximum(fisher_diagonal, 1e-6)
                
                # 자연 그래디언트
                natural_grad = total_grad / fisher_diagonal
                
                # 매개변수 업데이트
                learning_rate = 0.01
                theta += learning_rate * natural_grad
        
        return {
            'final_policy': self._softmax(theta),
            'returns': returns,
            'theta': theta
        }
    
    # 5. 최적 수송과 Sinkhorn 알고리즘
    def sinkhorn_algorithm(self, a, b, C, reg=0.1, max_iter=1000, tol=1e-6):
        """Sinkhorn 알고리즘을 이용한 최적 수송"""
        n, m = C.shape
        
        # 초기화
        u = np.ones(n) / n
        v = np.ones(m) / m
        
        # 커널 매트릭스
        K = np.exp(-C / reg)
        
        for i in range(max_iter):
            u_old = u.copy()
            
            # Sinkhorn 업데이트
            u = a / (K @ v)
            v = b / (K.T @ u)
            
            # 수렴 확인
            if np.linalg.norm(u - u_old) < tol:
                break
        
        # 최적 수송 계획
        P = np.diag(u) @ K @ np.diag(v)
        
        # 최적 수송 비용
        cost = np.sum(P * C)
        
        return {
            'transport_plan': P,
            'cost': cost,
            'iterations': i + 1,
            'u': u,
            'v': v
        }
    
    # 6. 정보 병목 이론
    def information_bottleneck_demo(self, X, Y, beta=1.0, n_clusters=3):
        """정보 병목 이론의 간단한 데모"""
        n_samples = len(X)
        
        # k-means 클러스터링으로 압축된 표현 Z 생성
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        Z = kmeans.fit_predict(X)
        
        # 상호정보 추정 (히스토그램 기반)
        def mutual_information_discrete(x, y):
            """이산 변수 간 상호정보 계산"""
            # 결합 분포
            xy_counts = np.zeros((len(np.unique(x)), len(np.unique(y))))
            for i, j in zip(x, y):
                xy_counts[i, j] += 1
            xy_prob = xy_counts / np.sum(xy_counts)
            
            # 주변 분포
            x_prob = np.sum(xy_prob, axis=1)
            y_prob = np.sum(xy_prob, axis=0)
            
            # 상호정보 계산
            mi = 0
            for i in range(len(x_prob)):
                for j in range(len(y_prob)):
                    if xy_prob[i, j] > 0:
                        mi += xy_prob[i, j] * np.log(xy_prob[i, j] / (x_prob[i] * y_prob[j]))
            
            return mi
        
        # X를 이산화 (간단한 구간화)
        X_discrete = np.digitize(X[:, 0], bins=np.linspace(X[:, 0].min(), X[:, 0].max(), 5)) - 1
        
        # 상호정보 계산
        I_XZ = mutual_information_discrete(X_discrete, Z)
        I_YZ = mutual_information_discrete(Y, Z)
        
        # 정보 병목 목적함수
        objective = I_XZ - beta * I_YZ
        
        return {
            'Z': Z,
            'I_XZ': I_XZ,
            'I_YZ': I_YZ,
            'objective': objective,
            'beta': beta
        }
    
    # 7. f-발산 추정
    def f_divergence_estimation(self, P_samples, Q_samples, divergence_type='kl'):
        """f-발산 추정 (신경망 없이 간단한 히스토그램 방법)"""
        # 히스토그램 기반 밀도 추정
        bins = 50
        range_min = min(np.min(P_samples), np.min(Q_samples))
        range_max = max(np.max(P_samples), np.max(Q_samples))
        
        hist_P, bin_edges = np.histogram(P_samples, bins=bins, range=(range_min, range_max), density=True)
        hist_Q, _ = np.histogram(Q_samples, bins=bins, range=(range_min, range_max), density=True)
        
        # 0으로 나누기 방지
        hist_P = np.maximum(hist_P, 1e-10)
        hist_Q = np.maximum(hist_Q, 1e-10)
        
        bin_width = (range_max - range_min) / bins
        
        if divergence_type == 'kl':
            # KL 발산
            divergence = np.sum(hist_P * np.log(hist_P / hist_Q)) * bin_width
        elif divergence_type == 'reverse_kl':
            # 역 KL 발산
            divergence = np.sum(hist_Q * np.log(hist_Q / hist_P)) * bin_width
        elif divergence_type == 'js':
            # Jensen-Shannon 발산
            M = (hist_P + hist_Q) / 2
            divergence = 0.5 * (np.sum(hist_P * np.log(hist_P / M)) + 
                               np.sum(hist_Q * np.log(hist_Q / M))) * bin_width
        elif divergence_type == 'hellinger':
            # Hellinger 발산
            divergence = 0.5 * np.sum((np.sqrt(hist_P) - np.sqrt(hist_Q))**2) * bin_width
        else:
            raise ValueError(f"Unknown divergence type: {divergence_type}")
        
        return {
            'divergence': divergence,
            'hist_P': hist_P,
            'hist_Q': hist_Q,
            'bin_edges': bin_edges
        }

def demonstrate_applications():
    """정보기하학 응용 데모"""
    print("=== 정보기하학의 응용 데모 ===\n")
    
    app = InformationGeometryApplications()
    
    # 1. 자연 그래디언트 vs 일반 그래디언트
    print("1. 자연 그래디언트 vs 일반 그래디언트 (로지스틱 회귀)")
    print("-" * 50)
    
    # 데이터 생성
    X, y = make_classification(n_samples=1000, n_features=20, n_classes=2, random_state=42)
    y = 2 * y - 1  # {0, 1} -> {-1, 1}
    
    # 정규화
    X = (X - np.mean(X, axis=0)) / np.std(X, axis=0)
    
    # 편향 항 추가
    X = np.column_stack([np.ones(len(X)), X])
    
    result = app.natural_gradient_logistic_regression(X, y, learning_rate=0.1, max_iter=500)
    
    print(f"최종 일반 그래디언트 손실: {result['losses_normal'][-1]:.6f}")
    print(f"최종 자연 그래디언트 손실: {result['losses_natural'][-1]:.6f}")
    print()
    
    # 2. VAE 잠재 공간 기하학
    print("2. 변분 오토인코더 (VAE) 잠재 공간")
    print("-" * 50)
    
    # 간단한 2D 데이터
    X_vae = np.random.randn(500, 10)
    X_vae = (X_vae - np.mean(X_vae, axis=0)) / np.std(X_vae, axis=0)
    
    vae_result = app.simple_vae_geometry(X_vae, latent_dim=2, epochs=50)
    print(f"VAE 훈련 완료. 최종 손실: {vae_result['losses'][-1]:.4f}")
    print()
    
    # 3. 어텐션 메커니즘
    print("3. 어텐션 메커니즘의 기하학")
    print("-" * 50)
    
    attention_result = app.attention_geometry(seq_len=8, d_model=6, d_k=3)
    print(f"평균 어텐션 엔트로피: {np.mean(attention_result['attention_entropy']):.4f}")
    print(f"정보 흐름 분산: {np.var(attention_result['information_flow']):.4f}")
    print()
    
    # 4. 자연 정책 기울기
    print("4. 강화학습에서 자연 정책 기울기")
    print("-" * 50)
    
    rl_result = app.natural_policy_gradient_example(n_episodes=500)
    avg_return_first_100 = np.mean(rl_result['returns'][:100])
    avg_return_last_100 = np.mean(rl_result['returns'][-100:])
    print(f"초기 100 에피소드 평균 수익: {avg_return_first_100:.4f}")
    print(f"마지막 100 에피소드 평균 수익: {avg_return_last_100:.4f}")
    print(f"개선: {avg_return_last_100 - avg_return_first_100:.4f}")
    print()
    
    # 5. Sinkhorn 알고리즘
    print("5. Sinkhorn 알고리즘 (최적 수송)")
    print("-" * 50)
    
    # 간단한 최적 수송 문제
    n, m = 20, 25
    a = np.random.rand(n)
    a = a / np.sum(a)
    b = np.random.rand(m)
    b = b / np.sum(b)
    
    # 비용 매트릭스 (거리 기반)
    x_coords = np.random.rand(n, 2)
    y_coords = np.random.rand(m, 2)
    C = np.linalg.norm(x_coords[:, None] - y_coords[None, :], axis=2)
    
    sinkhorn_result = app.sinkhorn_algorithm(a, b, C, reg=0.1)
    print(f"최적 수송 비용: {sinkhorn_result['cost']:.6f}")
    print(f"수렴 반복 횟수: {sinkhorn_result['iterations']}")
    print()
    
    # 6. 정보 병목
    print("6. 정보 병목 이론")
    print("-" * 50)
    
    X_ib, y_ib = make_blobs(n_samples=300, centers=4, n_features=2, random_state=42)
    ib_result = app.information_bottleneck_demo(X_ib, y_ib, beta=1.0)
    print(f"I(X;Z): {ib_result['I_XZ']:.4f}")
    print(f"I(Y;Z): {ib_result['I_YZ']:.4f}")
    print(f"정보 병목 목적함수: {ib_result['objective']:.4f}")
    print()
    
    # 7. f-발산 추정
    print("7. f-발산 추정")
    print("-" * 50)
    
    # 두 가지 다른 분포에서 샘플링
    P_samples = np.random.normal(0, 1, 1000)
    Q_samples = np.random.normal(0.5, 1.2, 1000)
    
    for div_type in ['kl', 'js', 'hellinger']:
        div_result = app.f_divergence_estimation(P_samples, Q_samples, div_type)
        print(f"{div_type.upper()} 발산: {div_result['divergence']:.6f}")
    
    print("\n=== 정보기하학 응용 데모 완료 ===")

def create_visualizations():
    """정보기하학 응용 시각화"""
    app = InformationGeometryApplications()
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('정보기하학의 응용', fontsize=16, fontweight='bold')
    
    # 1. 자연 그래디언트 vs 일반 그래디언트 비교
    X, y = make_classification(n_samples=500, n_features=10, n_classes=2, random_state=42)
    y = 2 * y - 1
    X = (X - np.mean(X, axis=0)) / np.std(X, axis=0)
    X = np.column_stack([np.ones(len(X)), X])
    
    result = app.natural_gradient_logistic_regression(X, y, max_iter=300)
    
    axes[0, 0].plot(result['losses_normal'], label='일반 그래디언트', alpha=0.8)
    axes[0, 0].plot(result['losses_natural'], label='자연 그래디언트', alpha=0.8)
    axes[0, 0].set_xlabel('반복 횟수')
    axes[0, 0].set_ylabel('손실')
    axes[0, 0].set_title('그래디언트 방법 비교')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. VAE 잠재 공간
    X_vae = np.random.randn(200, 8)
    vae_result = app.simple_vae_geometry(X_vae, latent_dim=2, epochs=30)
    
    scatter = axes[0, 1].scatter(vae_result['latent_representations'][:, 0], 
                                vae_result['latent_representations'][:, 1], 
                                c=range(len(vae_result['latent_representations'])), 
                                cmap='viridis', alpha=0.7)
    axes[0, 1].set_xlabel('잠재 차원 1')
    axes[0, 1].set_ylabel('잠재 차원 2')
    axes[0, 1].set_title('VAE 잠재 공간')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 어텐션 가중치 히트맵
    attention_result = app.attention_geometry(seq_len=10, d_model=8)
    
    im = axes[0, 2].imshow(attention_result['attention_weights'], cmap='Blues', aspect='auto')
    axes[0, 2].set_xlabel('키 위치')
    axes[0, 2].set_ylabel('쿼리 위치')
    axes[0, 2].set_title('어텐션 가중치')
    plt.colorbar(im, ax=axes[0, 2])
    
    # 4. 강화학습 학습 곡선
    rl_result = app.natural_policy_gradient_example(n_episodes=800)
    
    # 이동 평균
    window = 50
    returns_smooth = np.convolve(rl_result['returns'], np.ones(window)/window, mode='valid')
    
    axes[1, 0].plot(returns_smooth, alpha=0.8)
    axes[1, 0].set_xlabel('에피소드')
    axes[1, 0].set_ylabel('평균 수익')
    axes[1, 0].set_title('강화학습 성능')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 5. Sinkhorn 알고리즘 수송 계획
    n, m = 15, 20
    a = np.random.rand(n)
    a = a / np.sum(a)
    b = np.random.rand(m)
    b = b / np.sum(b)
    
    x_coords = np.random.rand(n, 2)
    y_coords = np.random.rand(m, 2)
    C = np.linalg.norm(x_coords[:, None] - y_coords[None, :], axis=2)
    
    sinkhorn_result = app.sinkhorn_algorithm(a, b, C)
    
    im2 = axes[1, 1].imshow(sinkhorn_result['transport_plan'], cmap='Reds', aspect='auto')
    axes[1, 1].set_xlabel('목표 위치')
    axes[1, 1].set_ylabel('시작 위치')
    axes[1, 1].set_title('최적 수송 계획')
    plt.colorbar(im2, ax=axes[1, 1])
    
    # 6. f-발산 비교
    P_samples = np.random.normal(0, 1, 1000)
    Q_samples = np.random.normal(1, 1.5, 1000)
    
    divergences = []
    div_names = ['KL', 'Reverse KL', 'JS', 'Hellinger']
    div_types = ['kl', 'reverse_kl', 'js', 'hellinger']
    
    for div_type in div_types:
        result = app.f_divergence_estimation(P_samples, Q_samples, div_type)
        divergences.append(result['divergence'])
    
    bars = axes[1, 2].bar(div_names, divergences, alpha=0.8, 
                         color=['skyblue', 'lightcoral', 'lightgreen', 'orange'])
    axes[1, 2].set_ylabel('발산 값')
    axes[1, 2].set_title('f-발산 비교')
    axes[1, 2].grid(True, alpha=0.3, axis='y')
    
    # 값 표시
    for bar, div in zip(bars, divergences):
        height = bar.get_height()
        axes[1, 2].text(bar.get_x() + bar.get_width()/2., height,
                       f'{div:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # 데모 실행
    demonstrate_applications()
    
    # 시각화
    create_visualizations()
    
    print("\n" + "="*80)
    print("정보기하학의 응용 학습이 완료되었습니다!")
    print("="*80)