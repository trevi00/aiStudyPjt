"""
고급 강화학습 빠른 테스트
PPO, SAC, Multi-Agent RL 핵심 검증
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, Categorical
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import random
import warnings
warnings.filterwarnings('ignore')

print("="*50)
print("고급 강화학습 빠른 테스트")
print("="*50)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"디바이스: {device}")

try:
    # 1. 간단한 연속 제어 환경
    print("\n[1] 연속 제어 환경...")
    
    class SimplePendulum:
        def __init__(self):
            self.max_speed = 8
            self.max_torque = 2
            self.dt = 0.05
            self.g = 10.0
            
        def reset(self):
            high = np.array([np.pi, 1])
            self.state = np.random.uniform(low=-high, high=high)
            return self._get_obs()
        
        def _get_obs(self):
            theta, thetadot = self.state
            return np.array([np.cos(theta), np.sin(theta), thetadot])
        
        def step(self, action):
            th, thdot = self.state
            u = np.clip(action[0], -self.max_torque, self.max_torque)
            
            newthdot = thdot + (-3*self.g/(2*1) * np.sin(th + np.pi) + 3./(1*1**2)*u) * self.dt
            newth = th + newthdot*self.dt
            newthdot = np.clip(newthdot, -self.max_speed, self.max_speed)
            
            self.state = np.array([newth, newthdot])
            
            costs = self.angle_normalize(newth)**2 + .1*newthdot**2 + .001*(u**2)
            return self._get_obs(), -costs, False
        
        def angle_normalize(self, x):
            return (((x+np.pi) % (2*np.pi)) - np.pi)
    
    env = SimplePendulum()
    state = env.reset()
    print(f"   환경 상태 차원: {len(state)}")
    print(f"   행동 차원: 1 (연속)")
    
    # 2. 간단한 PPO 구현
    print("\n[2] PPO 구현...")
    
    class SimplePPONetwork(nn.Module):
        def __init__(self, state_dim, action_dim, hidden=64):
            super().__init__()
            
            # 공유 피처
            self.shared = nn.Sequential(
                nn.Linear(state_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU()
            )
            
            # 액터 (정책)
            self.actor_mean = nn.Linear(hidden, action_dim)
            self.actor_std = nn.Parameter(torch.zeros(action_dim))
            
            # 크리틱 (가치)
            self.critic = nn.Linear(hidden, 1)
        
        def forward(self, state):
            features = self.shared(state)
            
            # 액터
            mean = torch.tanh(self.actor_mean(features))
            std = F.softplus(self.actor_std) + 1e-5
            
            # 크리틱
            value = self.critic(features)
            
            return mean, std, value
        
        def get_action_and_value(self, state, action=None):
            mean, std, value = self.forward(state)
            
            dist = Normal(mean, std)
            
            if action is None:
                action = dist.sample()
            
            log_prob = dist.log_prob(action).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1)
            
            return action, log_prob, entropy, value.squeeze()
    
    class SimplePPO:
        def __init__(self, state_dim, action_dim, lr=3e-4, clip_ratio=0.2):
            self.clip_ratio = clip_ratio
            
            self.network = SimplePPONetwork(state_dim, action_dim).to(device)
            self.optimizer = torch.optim.Adam(self.network.parameters(), lr=lr)
            
            self.states = []
            self.actions = []
            self.log_probs = []
            self.values = []
            self.rewards = []
            self.dones = []
        
        def get_action(self, state):
            state = torch.FloatTensor(state).unsqueeze(0).to(device)
            
            with torch.no_grad():
                action, log_prob, _, value = self.network.get_action_and_value(state)
            
            return action.cpu().numpy().flatten(), log_prob.item(), value.item()
        
        def store(self, state, action, log_prob, value, reward, done):
            self.states.append(state)
            self.actions.append(action)
            self.log_probs.append(log_prob)
            self.values.append(value)
            self.rewards.append(reward)
            self.dones.append(done)
        
        def compute_gae(self, gamma=0.99, lam=0.95):
            advantages = []
            gae = 0
            
            for t in reversed(range(len(self.rewards))):
                if t == len(self.rewards) - 1:
                    next_value = 0
                else:
                    next_value = self.values[t + 1]
                
                delta = self.rewards[t] + gamma * next_value * (1 - self.dones[t]) - self.values[t]
                gae = delta + gamma * lam * (1 - self.dones[t]) * gae
                advantages.insert(0, gae)
            
            returns = [adv + val for adv, val in zip(advantages, self.values)]
            return advantages, returns
        
        def update(self):
            if len(self.states) < 10:
                return 0
            
            advantages, returns = self.compute_gae()
            
            states = torch.FloatTensor(self.states).to(device)
            actions = torch.FloatTensor(self.actions).to(device)
            old_log_probs = torch.FloatTensor(self.log_probs).to(device)
            advantages = torch.FloatTensor(advantages).to(device)
            returns = torch.FloatTensor(returns).to(device)
            
            # 정규화
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            
            total_loss = 0
            
            for _ in range(5):  # PPO epochs
                _, log_probs, entropy, values = self.network.get_action_and_value(states, actions)
                
                # 비율 계산
                ratio = torch.exp(log_probs - old_log_probs)
                
                # PPO 손실
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # 가치 손실
                value_loss = F.mse_loss(values, returns)
                
                # 엔트로피 보너스
                entropy_loss = entropy.mean()
                
                # 전체 손실
                loss = policy_loss + 0.5 * value_loss - 0.01 * entropy_loss
                
                # 업데이트
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
                self.optimizer.step()
                
                total_loss += loss.item()
            
            # 버퍼 클리어
            self.clear_buffer()
            
            return total_loss / 5
        
        def clear_buffer(self):
            self.states = []
            self.actions = []
            self.log_probs = []
            self.values = []
            self.rewards = []
            self.dones = []
    
    ppo = SimplePPO(state_dim=3, action_dim=1)
    print(f"   PPO 파라미터: {sum(p.numel() for p in ppo.network.parameters()):,}")
    
    # 3. 간단한 SAC 구현
    print("\n[3] SAC 구현...")
    
    class SimpleSACNetwork(nn.Module):
        def __init__(self, state_dim, action_dim, hidden=64):
            super().__init__()
            
            # Q 네트워크들
            self.q1 = nn.Sequential(
                nn.Linear(state_dim + action_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, 1)
            )
            
            self.q2 = nn.Sequential(
                nn.Linear(state_dim + action_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, 1)
            )
            
            # 정책 네트워크
            self.policy = nn.Sequential(
                nn.Linear(state_dim, hidden),
                nn.ReLU()
            )
            
            self.mean = nn.Linear(hidden, action_dim)
            self.log_std = nn.Linear(hidden, action_dim)
        
        def get_q_values(self, state, action):
            sa = torch.cat([state, action], dim=-1)
            q1 = self.q1(sa)
            q2 = self.q2(sa)
            return q1, q2
        
        def get_action_and_log_prob(self, state):
            x = self.policy(state)
            mean = self.mean(x)
            log_std = torch.clamp(self.log_std(x), -20, 2)
            std = torch.exp(log_std)
            
            normal = Normal(mean, std)
            x_t = normal.rsample()  # reparameterization trick
            action = torch.tanh(x_t)
            
            # log_prob with Jacobian correction
            log_prob = normal.log_prob(x_t)
            log_prob -= torch.log(1 - action.pow(2) + 1e-6)
            log_prob = log_prob.sum(dim=-1, keepdim=True)
            
            return action, log_prob
    
    class SimpleSAC:
        def __init__(self, state_dim, action_dim, lr=3e-4):
            self.network = SimpleSACNetwork(state_dim, action_dim).to(device)
            self.target_network = SimpleSACNetwork(state_dim, action_dim).to(device)
            self.target_network.load_state_dict(self.network.state_dict())
            
            self.q_optimizer = torch.optim.Adam(
                list(self.network.q1.parameters()) + list(self.network.q2.parameters()), lr=lr
            )
            self.policy_optimizer = torch.optim.Adam(
                list(self.network.policy.parameters()) + 
                list(self.network.mean.parameters()) + 
                list(self.network.log_std.parameters()), lr=lr
            )
            
            # 자동 온도 조정
            self.alpha = 0.2
            
            # 리플레이 버퍼
            self.buffer = deque(maxlen=10000)
            
        def get_action(self, state):
            state = torch.FloatTensor(state).unsqueeze(0).to(device)
            
            with torch.no_grad():
                action, _ = self.network.get_action_and_log_prob(state)
            
            return action.cpu().numpy().flatten()
        
        def store(self, state, action, reward, next_state, done):
            self.buffer.append((state, action, reward, next_state, done))
        
        def soft_update(self, tau=0.005):
            for target_param, param in zip(self.target_network.parameters(), self.network.parameters()):
                target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)
        
        def update(self, batch_size=64):
            if len(self.buffer) < batch_size:
                return 0
            
            # 배치 샘플링
            batch = random.sample(self.buffer, batch_size)
            states, actions, rewards, next_states, dones = zip(*batch)
            
            states = torch.FloatTensor(states).to(device)
            actions = torch.FloatTensor(actions).to(device)
            rewards = torch.FloatTensor(rewards).unsqueeze(1).to(device)
            next_states = torch.FloatTensor(next_states).to(device)
            dones = torch.BoolTensor(dones).unsqueeze(1).to(device)
            
            # Q 업데이트
            with torch.no_grad():
                next_actions, next_log_probs = self.network.get_action_and_log_prob(next_states)
                target_q1, target_q2 = self.target_network.get_q_values(next_states, next_actions)
                target_q = torch.min(target_q1, target_q2) - self.alpha * next_log_probs
                target_q = rewards + 0.99 * target_q * (~dones)
            
            current_q1, current_q2 = self.network.get_q_values(states, actions)
            q_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)
            
            # Q 네트워크 업데이트
            self.q_optimizer.zero_grad()
            q_loss.backward()
            self.q_optimizer.step()
            
            # 정책 업데이트
            new_actions, log_probs = self.network.get_action_and_log_prob(states)
            q1_new, q2_new = self.network.get_q_values(states, new_actions)
            q_new = torch.min(q1_new, q2_new)
            
            policy_loss = (self.alpha * log_probs - q_new).mean()
            
            self.policy_optimizer.zero_grad()
            policy_loss.backward()
            self.policy_optimizer.step()
            
            # 소프트 업데이트
            self.soft_update()
            
            return (q_loss + policy_loss).item()
    
    sac = SimpleSAC(state_dim=3, action_dim=1)
    print(f"   SAC 파라미터: {sum(p.numel() for p in sac.network.parameters()):,}")
    
    # 4. 간단한 멀티 에이전트 환경
    print("\n[4] 멀티 에이전트 환경...")
    
    class SimpleMultiAgentEnv:
        def __init__(self, num_agents=2):
            self.num_agents = num_agents
            self.world_size = 10
            self.reset()
        
        def reset(self):
            # 에이전트 위치 초기화
            self.positions = np.random.rand(self.num_agents, 2) * self.world_size
            self.target = np.random.rand(2) * self.world_size
            return self.get_observations()
        
        def get_observations(self):
            obs = []
            for i in range(self.num_agents):
                # 자신의 위치 + 타겟 위치 + 다른 에이전트 위치
                other_positions = [self.positions[j] for j in range(self.num_agents) if j != i]
                obs_i = np.concatenate([
                    self.positions[i] / self.world_size,  # 자신의 위치
                    self.target / self.world_size,       # 타겟 위치
                    np.concatenate(other_positions).flatten() / self.world_size  # 다른 에이전트들
                ])
                obs.append(obs_i)
            return obs
        
        def step(self, actions):
            # 행동 적용
            for i, action in enumerate(actions):
                velocity = np.array(action) * 0.5
                new_pos = self.positions[i] + velocity
                self.positions[i] = np.clip(new_pos, 0, self.world_size)
            
            # 보상 계산
            rewards = []
            for i in range(self.num_agents):
                # 타겟까지의 거리
                dist_to_target = np.linalg.norm(self.positions[i] - self.target)
                reward = -dist_to_target * 0.1
                
                # 타겟에 도달하면 보너스
                if dist_to_target < 1.0:
                    reward += 10
                
                rewards.append(reward)
            
            done = any(np.linalg.norm(self.positions[i] - self.target) < 1.0 for i in range(self.num_agents))
            
            return self.get_observations(), rewards, done
    
    multi_env = SimpleMultiAgentEnv(num_agents=2)
    obs = multi_env.reset()
    print(f"   에이전트 수: {multi_env.num_agents}")
    print(f"   관찰 차원: {len(obs[0])}")
    
    # 5. 훈련 및 평가
    print("\n[5] 훈련 실행...")
    
    # PPO 훈련
    print("   PPO 훈련...")
    ppo_rewards = []
    
    for episode in range(30):
        state = env.reset()
        episode_reward = 0
        
        for step in range(50):
            action, log_prob, value = ppo.get_action(state)
            next_state, reward, done = env.step(action)
            
            ppo.store(state, action, log_prob, value, reward, done)
            
            episode_reward += reward
            state = next_state
            
            if done:
                break
        
        # 업데이트
        if episode % 5 == 0:
            loss = ppo.update()
            if episode % 10 == 0 and episode > 0:
                print(f"     Episode {episode}: Reward = {np.mean(ppo_rewards[-5:]):.2f}")
        
        ppo_rewards.append(episode_reward)
    
    print(f"   PPO 최종 평균 보상: {np.mean(ppo_rewards[-5:]):.2f}")
    
    # SAC 훈련
    print("   SAC 훈련...")
    sac_rewards = []
    
    for episode in range(30):
        state = env.reset()
        episode_reward = 0
        
        for step in range(50):
            action = sac.get_action(state)
            next_state, reward, done = env.step(action)
            
            sac.store(state, action, reward, next_state, done)
            
            # 업데이트
            if len(sac.buffer) > 64:
                loss = sac.update()
            
            episode_reward += reward
            state = next_state
            
            if done:
                break
        
        sac_rewards.append(episode_reward)
        
        if episode % 10 == 0 and episode > 0:
            print(f"     Episode {episode}: Reward = {np.mean(sac_rewards[-5:]):.2f}")
    
    print(f"   SAC 최종 평균 보상: {np.mean(sac_rewards[-5:]):.2f}")
    
    # 멀티 에이전트 테스트
    print("   멀티 에이전트 테스트...")
    multi_rewards = []
    
    # 간단한 랜덤 정책으로 테스트
    for episode in range(15):
        obs = multi_env.reset()
        episode_reward = 0
        
        for step in range(30):
            # 랜덤 행동
            actions = [np.random.uniform(-1, 1, 2) for _ in range(multi_env.num_agents)]
            
            next_obs, rewards, done = multi_env.step(actions)
            episode_reward += sum(rewards)
            obs = next_obs
            
            if done:
                break
        
        multi_rewards.append(episode_reward)
    
    print(f"   멀티 에이전트 평균 보상: {np.mean(multi_rewards):.2f}")
    
    # 6. 고급 기법 시뮬레이션
    print("\n[6] 고급 기법들...")
    
    # Curiosity-driven exploration
    class SimpleCuriosity:
        def __init__(self, state_dim, action_dim):
            # Forward model: (state, action) -> next_state
            self.forward_model = nn.Sequential(
                nn.Linear(state_dim + action_dim, 64),
                nn.ReLU(),
                nn.Linear(64, state_dim)
            ).to(device)
            
            self.optimizer = torch.optim.Adam(self.forward_model.parameters(), lr=1e-3)
        
        def compute_intrinsic_reward(self, state, action, next_state):
            state_t = torch.FloatTensor(state).to(device)
            action_t = torch.FloatTensor(action).to(device)
            next_state_t = torch.FloatTensor(next_state).to(device)
            
            # 다음 상태 예측
            input_t = torch.cat([state_t, action_t])
            predicted_next_state = self.forward_model(input_t)
            
            # 예측 오차 = 호기심
            prediction_error = F.mse_loss(predicted_next_state, next_state_t)
            return prediction_error.item()
    
    curiosity = SimpleCuriosity(state_dim=3, action_dim=1)
    
    # 테스트
    state = env.reset()
    action = [0.5]
    next_state, _, _ = env.step(action)
    intrinsic_reward = curiosity.compute_intrinsic_reward(state, action, next_state)
    
    print(f"   내재적 보상 (호기심): {intrinsic_reward:.4f}")
    
    # Prioritized Experience Replay 간단 버전
    class SimplePER:
        def __init__(self, capacity=1000):
            self.capacity = capacity
            self.buffer = []
            self.priorities = []
            self.alpha = 0.6
        
        def push(self, experience, priority=1.0):
            if len(self.buffer) >= self.capacity:
                self.buffer.pop(0)
                self.priorities.pop(0)
            
            self.buffer.append(experience)
            self.priorities.append(priority)
        
        def sample(self, batch_size=32):
            if len(self.buffer) < batch_size:
                return []
            
            # 우선순위 기반 샘플링
            priorities = np.array(self.priorities) ** self.alpha
            probs = priorities / priorities.sum()
            
            indices = np.random.choice(len(self.buffer), batch_size, p=probs)
            samples = [self.buffer[i] for i in indices]
            
            return samples
    
    per_buffer = SimplePER()
    
    # 더미 경험들 저장
    for i in range(100):
        experience = (np.random.randn(3), [0.1], 0.5, np.random.randn(3), False)
        priority = np.random.uniform(0.1, 2.0)
        per_buffer.push(experience, priority)
    
    samples = per_buffer.sample(16)
    print(f"   PER 샘플 수: {len(samples)}")
    
    # 7. 결과 시각화
    print("\n[7] 결과 시각화...")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # PPO 학습 곡선
    episodes = range(len(ppo_rewards))
    axes[0, 0].plot(episodes, ppo_rewards, 'b-', alpha=0.7, linewidth=2)
    
    # 이동 평균
    window = 5
    if len(ppo_rewards) >= window:
        moving_avg = []
        for i in range(window, len(ppo_rewards)):
            avg = np.mean(ppo_rewards[i-window:i])
            moving_avg.append(avg)
        
        axes[0, 0].plot(range(window, len(ppo_rewards)), moving_avg, 'r-', linewidth=2, label='Moving Avg')
        axes[0, 0].legend()
    
    axes[0, 0].set_title('PPO Learning Curve')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].grid(True, alpha=0.3)
    
    # SAC 학습 곡선
    episodes = range(len(sac_rewards))
    axes[0, 1].plot(episodes, sac_rewards, 'g-', alpha=0.7, linewidth=2)
    axes[0, 1].set_title('SAC Learning Curve')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Reward')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 알고리즘 성능 비교
    algorithms = ['PPO', 'SAC', 'Multi-Agent']
    final_performance = [
        np.mean(ppo_rewards[-5:]) if len(ppo_rewards) >= 5 else np.mean(ppo_rewards),
        np.mean(sac_rewards[-5:]) if len(sac_rewards) >= 5 else np.mean(sac_rewards),
        np.mean(multi_rewards[-3:]) if len(multi_rewards) >= 3 else np.mean(multi_rewards)
    ]
    
    colors = ['blue', 'green', 'orange']
    bars = axes[1, 0].bar(algorithms, final_performance, color=colors, alpha=0.7)
    axes[1, 0].set_title('Algorithm Performance')
    axes[1, 0].set_ylabel('Final Average Reward')
    
    # 값 표시
    for bar, performance in zip(bars, final_performance):
        height = bar.get_height()
        axes[1, 0].text(bar.get_x() + bar.get_width()/2., height,
                       f'{performance:.1f}', ha='center', va='bottom')
    
    # 멀티 에이전트 보상
    if multi_rewards:
        episodes = range(len(multi_rewards))
        axes[1, 1].plot(episodes, multi_rewards, 'orange', linewidth=2, marker='o')
        axes[1, 1].set_title('Multi-Agent Rewards')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Total Reward')
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('quick_advanced_rl_test.png', dpi=300, bbox_inches='tight')
    print("   quick_advanced_rl_test.png 저장 완료")
    
    # 8. 핵심 개념 요약
    print("\n[8] 고급 강화학습 핵심 개념...")
    
    total_params = sum([
        sum(p.numel() for p in ppo.network.parameters()),
        sum(p.numel() for p in sac.network.parameters()),
    ])
    
    print("   [PPO (Proximal Policy Optimization)]")
    print(f"   - 파라미터: {sum(p.numel() for p in ppo.network.parameters()):,}")
    print(f"   - 최종 성능: {np.mean(ppo_rewards[-5:]) if len(ppo_rewards) >= 5 else np.mean(ppo_rewards):.2f}")
    print("   - Actor-Critic 구조")
    print("   - Clipped surrogate objective")
    print("   - GAE (Generalized Advantage Estimation)")
    
    print("\n   [SAC (Soft Actor-Critic)]")
    print(f"   - 파라미터: {sum(p.numel() for p in sac.network.parameters()):,}")
    print(f"   - 최종 성능: {np.mean(sac_rewards[-5:]) if len(sac_rewards) >= 5 else np.mean(sac_rewards):.2f}")
    print("   - Maximum entropy RL")
    print("   - Off-policy 학습")
    print("   - 연속 행동 공간")
    print("   - Double Q-learning")
    
    print("\n   [Multi-Agent RL]")
    print(f"   - 에이전트 수: {multi_env.num_agents}")
    print(f"   - 평균 성능: {np.mean(multi_rewards):.2f}")
    print("   - 분산 학습")
    print("   - 협력적 태스크")
    
    print("\n   [연속 제어 환경]")
    print("   - Pendulum 기반 환경")
    print("   - 연속 행동 공간 [-2, 2]")
    print("   - 물리 기반 시뮬레이션")
    print("   - 각도 정규화")
    
    print("\n   [고급 기법들]")
    print(f"   - Curiosity: 내재적 보상 {intrinsic_reward:.4f}")
    print(f"   - PER: {len(per_buffer.buffer)} 경험 저장")
    print("   - Soft target updates")
    print("   - Entropy regularization")
    
    print("\n   [핵심 알고리즘]")
    print("   - Policy Gradient Methods")
    print("   - Actor-Critic Architecture")
    print("   - Experience Replay")
    print("   - Target Networks")
    
    print("\n   [성능 비교]")
    print(f"   - PPO vs SAC: {np.mean(ppo_rewards[-5:]) if len(ppo_rewards) >= 5 else np.mean(ppo_rewards):.2f} vs {np.mean(sac_rewards[-5:]) if len(sac_rewards) >= 5 else np.mean(sac_rewards):.2f}")
    
    if len(ppo_rewards) >= 5 and len(sac_rewards) >= 5:
        ppo_stability = np.std(ppo_rewards[-10:])
        sac_stability = np.std(sac_rewards[-10:])
        print(f"   - 안정성 (표준편차): PPO {ppo_stability:.2f}, SAC {sac_stability:.2f}")
    
    print("\n   [응용 분야]")
    print("   - 로보틱스 제어")
    print("   - 자율주행")
    print("   - 게임 AI")
    print("   - 자원 최적화")
    print("   - 포트폴리오 관리")
    
    print(f"\n   [시스템 규모]")
    print(f"   - 총 파라미터: {total_params:,}")
    print(f"   - 훈련 에피소드: PPO {len(ppo_rewards)}, SAC {len(sac_rewards)}")
    print(f"   - 환경: 연속 제어 + 멀티 에이전트")
    
    print("\n" + "="*50)
    print("[완료] 고급 강화학습 빠른 테스트!")
    print("="*50)
    print(f"PPO 성능: {np.mean(ppo_rewards[-5:]) if len(ppo_rewards) >= 5 else np.mean(ppo_rewards):.2f}")
    print(f"SAC 성능: {np.mean(sac_rewards[-5:]) if len(sac_rewards) >= 5 else np.mean(sac_rewards):.2f}")
    print(f"멀티 에이전트: {np.mean(multi_rewards):.2f}")
    print("핵심: Actor-Critic + 연속 제어 + 멀티 에이전트")

except Exception as e:
    print(f"오류 발생: {e}")
    import traceback
    traceback.print_exc()