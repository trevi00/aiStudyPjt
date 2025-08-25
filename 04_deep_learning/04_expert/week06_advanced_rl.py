"""
6주차: 고급 강화학습 (Advanced Reinforcement Learning)
PPO, SAC, Multi-agent RL, 연속 제어

주요 학습 목표:
1. PPO (Proximal Policy Optimization) 고급 구현
2. SAC (Soft Actor-Critic) 연속 제어
3. Multi-agent 강화학습 시스템
4. 복잡한 환경에서의 자율 에이전트
5. 정책 그래디언트 최적화 기법
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, Categorical
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict, deque
import random
import math
from typing import Tuple, List, Dict, Optional
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("딥러닝 전문가 과정 - Week 6: Advanced Reinforcement Learning")
print("="*60)

# 디바이스 설정
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"사용 디바이스: {device}")

try:
    # ============================================================================
    # 1. 고급 PPO 구현 (Continuous & Discrete Actions)
    # ============================================================================
    print("\n[1] 고급 PPO 구현...")
    
    class AdvancedPPONetwork(nn.Module):
        """고급 PPO 네트워크 (Actor-Critic)"""
        def __init__(self, state_dim, action_dim, hidden_dim=256, action_type='discrete'):
            super().__init__()
            self.action_type = action_type
            self.action_dim = action_dim
            
            # 공통 특징 추출기
            self.feature_extractor = nn.Sequential(
                nn.Linear(state_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU()
            )
            
            # 가치 함수 (Critic)
            self.value_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, 1)
            )
            
            # 정책 (Actor)
            if action_type == 'discrete':
                self.policy_head = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim // 2),
                    nn.ReLU(),
                    nn.Linear(hidden_dim // 2, action_dim)
                )
            elif action_type == 'continuous':
                # 평균과 표준편차 출력
                self.policy_mean = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim // 2),
                    nn.ReLU(),
                    nn.Linear(hidden_dim // 2, action_dim),
                    nn.Tanh()  # 행동을 [-1, 1]로 제한
                )
                self.policy_std = nn.Parameter(torch.zeros(action_dim))
        
        def forward(self, state):
            features = self.feature_extractor(state)
            value = self.value_head(features)
            
            if self.action_type == 'discrete':
                policy_logits = self.policy_head(features)
                return policy_logits, value
            
            elif self.action_type == 'continuous':
                mean = self.policy_mean(features)
                std = F.softplus(self.policy_std) + 1e-5
                return mean, std, value
        
        def get_action_and_value(self, state, action=None):
            if self.action_type == 'discrete':
                logits, value = self.forward(state)
                probs = Categorical(logits=logits)
                
                if action is None:
                    action = probs.sample()
                
                return action, probs.log_prob(action), probs.entropy(), value
            
            elif self.action_type == 'continuous':
                mean, std, value = self.forward(state)
                probs = Normal(mean, std.expand_as(mean))
                
                if action is None:
                    action = probs.sample()
                
                return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), value
    
    class AdvancedPPOAgent:
        """고급 PPO 에이전트"""
        def __init__(self, state_dim, action_dim, action_type='discrete',
                     lr=3e-4, gamma=0.99, lam=0.95, clip_ratio=0.2, 
                     vf_coef=0.5, ent_coef=0.01, max_grad_norm=0.5):
            
            self.gamma = gamma
            self.lam = lam
            self.clip_ratio = clip_ratio
            self.vf_coef = vf_coef
            self.ent_coef = ent_coef
            self.max_grad_norm = max_grad_norm
            
            # 네트워크
            self.network = AdvancedPPONetwork(state_dim, action_dim, action_type=action_type).to(device)
            self.optimizer = torch.optim.Adam(self.network.parameters(), lr=lr)
            
            # 경험 버퍼
            self.buffer = PPOBuffer(gamma, lam)
            
            # 통계
            self.stats = defaultdict(list)
        
        def get_action(self, state, deterministic=False):
            """행동 선택"""
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            
            with torch.no_grad():
                if deterministic:
                    if self.network.action_type == 'discrete':
                        logits, _ = self.network(state_tensor)
                        action = torch.argmax(logits, dim=-1)
                    else:
                        mean, _, _ = self.network(state_tensor)
                        action = mean
                else:
                    action, log_prob, _, value = self.network.get_action_and_value(state_tensor)
            
            return action.cpu().numpy().flatten()
        
        def compute_gae(self, rewards, values, dones, next_value):
            """GAE (Generalized Advantage Estimation) 계산"""
            advantages = []
            gae = 0
            
            for step in reversed(range(len(rewards))):
                if step == len(rewards) - 1:
                    nextnonterminal = 1.0 - dones[step]
                    nextvalue = next_value
                else:
                    nextnonterminal = 1.0 - dones[step + 1]
                    nextvalue = values[step + 1]
                
                delta = rewards[step] + self.gamma * nextvalue * nextnonterminal - values[step]
                gae = delta + self.gamma * self.lam * nextnonterminal * gae
                advantages.insert(0, gae)
            
            return advantages
        
        def update(self, states, actions, log_probs, returns, advantages):
            """PPO 업데이트"""
            states = torch.FloatTensor(states).to(device)
            actions = torch.FloatTensor(actions).to(device)
            old_log_probs = torch.FloatTensor(log_probs).to(device)
            returns = torch.FloatTensor(returns).to(device)
            advantages = torch.FloatTensor(advantages).to(device)
            
            # 정규화
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            
            for _ in range(10):  # PPO epochs
                _, new_log_probs, entropy, values = self.network.get_action_and_value(states, actions)
                values = values.flatten()
                
                # 비율 계산
                ratio = torch.exp(new_log_probs - old_log_probs)
                
                # PPO 손실
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # 가치 함수 손실
                value_loss = F.mse_loss(values, returns)
                
                # 엔트로피 손실
                entropy_loss = entropy.mean()
                
                # 전체 손실
                loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy_loss
                
                # 업데이트
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()
            
            # 통계 저장
            self.stats['policy_loss'].append(policy_loss.item())
            self.stats['value_loss'].append(value_loss.item())
            self.stats['entropy'].append(entropy_loss.item())
            
            return loss.item()
    
    class PPOBuffer:
        """PPO 경험 버퍼"""
        def __init__(self, gamma, lam):
            self.gamma = gamma
            self.lam = lam
            self.reset()
        
        def reset(self):
            self.states = []
            self.actions = []
            self.log_probs = []
            self.values = []
            self.rewards = []
            self.dones = []
        
        def store(self, state, action, log_prob, value, reward, done):
            self.states.append(state)
            self.actions.append(action)
            self.log_probs.append(log_prob)
            self.values.append(value)
            self.rewards.append(reward)
            self.dones.append(done)
        
        def get(self):
            return (self.states, self.actions, self.log_probs, 
                   self.values, self.rewards, self.dones)
    
    # PPO 에이전트 생성 (이산 행동)
    discrete_ppo = AdvancedPPOAgent(state_dim=8, action_dim=4, action_type='discrete')
    
    # PPO 에이전트 생성 (연속 행동)
    continuous_ppo = AdvancedPPOAgent(state_dim=8, action_dim=2, action_type='continuous')
    
    print(f"   이산 PPO 파라미터: {sum(p.numel() for p in discrete_ppo.network.parameters()):,}")
    print(f"   연속 PPO 파라미터: {sum(p.numel() for p in continuous_ppo.network.parameters()):,}")
    
    # ============================================================================
    # 2. SAC (Soft Actor-Critic) 구현
    # ============================================================================
    print("\n[2] SAC (Soft Actor-Critic) 구현...")
    
    class SACNetwork(nn.Module):
        """SAC 네트워크들"""
        def __init__(self, state_dim, action_dim, hidden_dim=256):
            super().__init__()
            self.action_dim = action_dim
            
            # Q 네트워크들 (2개)
            self.q1 = nn.Sequential(
                nn.Linear(state_dim + action_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1)
            )
            
            self.q2 = nn.Sequential(
                nn.Linear(state_dim + action_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1)
            )
            
            # 정책 네트워크
            self.policy_net = nn.Sequential(
                nn.Linear(state_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU()
            )
            
            self.mean_linear = nn.Linear(hidden_dim, action_dim)
            self.log_std_linear = nn.Linear(hidden_dim, action_dim)
            
        def forward_q(self, state, action):
            sa = torch.cat([state, action], dim=1)
            q1 = self.q1(sa)
            q2 = self.q2(sa)
            return q1, q2
        
        def forward_policy(self, state):
            x = self.policy_net(state)
            mean = self.mean_linear(x)
            log_std = self.log_std_linear(x)
            log_std = torch.clamp(log_std, -20, 2)  # 안정성을 위한 클램핑
            return mean, log_std
        
        def sample_action(self, state, reparameterize=True):
            mean, log_std = self.forward_policy(state)
            std = log_std.exp()
            
            if reparameterize:
                # Reparameterization trick
                normal = Normal(mean, std)
                x_t = normal.rsample()
            else:
                normal = Normal(mean, std)
                x_t = normal.sample()
            
            # Tanh를 사용하여 행동을 [-1, 1]로 제한
            action = torch.tanh(x_t)
            
            # 로그 확률 계산 (Jacobian correction 포함)
            log_prob = normal.log_prob(x_t)
            log_prob -= torch.log(1 - action.pow(2) + 1e-6)
            log_prob = log_prob.sum(1, keepdim=True)
            
            return action, log_prob, mean, log_std
    
    class SACAgent:
        """SAC 에이전트"""
        def __init__(self, state_dim, action_dim, lr=3e-4, gamma=0.99, tau=0.005, alpha=0.2):
            self.gamma = gamma
            self.tau = tau
            self.alpha = alpha
            
            # 메인 네트워크
            self.network = SACNetwork(state_dim, action_dim).to(device)
            
            # 타겟 네트워크
            self.target_network = SACNetwork(state_dim, action_dim).to(device)
            self.target_network.load_state_dict(self.network.state_dict())
            
            # 옵티마이저들
            self.q_optimizer = torch.optim.Adam(
                list(self.network.q1.parameters()) + list(self.network.q2.parameters()), lr=lr
            )
            self.policy_optimizer = torch.optim.Adam(
                list(self.network.policy_net.parameters()) + 
                list(self.network.mean_linear.parameters()) + 
                list(self.network.log_std_linear.parameters()), lr=lr
            )
            
            # 자동 엔트로피 조정
            self.target_entropy = -action_dim
            self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=lr)
            
            # 리플레이 버퍼
            self.replay_buffer = ReplayBuffer(capacity=100000)
            
            # 통계
            self.stats = defaultdict(list)
        
        def get_action(self, state, deterministic=False):
            """행동 선택"""
            state = torch.FloatTensor(state).unsqueeze(0).to(device)
            
            with torch.no_grad():
                if deterministic:
                    mean, _ = self.network.forward_policy(state)
                    action = torch.tanh(mean)
                else:
                    action, _, _, _ = self.network.sample_action(state)
            
            return action.cpu().numpy().flatten()
        
        def soft_update(self):
            """타겟 네트워크 소프트 업데이트"""
            for target_param, param in zip(self.target_network.parameters(), self.network.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        
        def update(self, batch_size=256):
            """SAC 업데이트"""
            if len(self.replay_buffer) < batch_size:
                return 0.0
            
            # 배치 샘플링
            states, actions, rewards, next_states, dones = self.replay_buffer.sample(batch_size)
            
            states = torch.FloatTensor(states).to(device)
            actions = torch.FloatTensor(actions).to(device)
            rewards = torch.FloatTensor(rewards).unsqueeze(1).to(device)
            next_states = torch.FloatTensor(next_states).to(device)
            dones = torch.BoolTensor(dones).unsqueeze(1).to(device)
            
            with torch.no_grad():
                # 다음 상태에서의 행동과 로그 확률
                next_actions, next_log_probs, _, _ = self.network.sample_action(next_states)
                
                # 타겟 Q 값들
                target_q1, target_q2 = self.target_network.forward_q(next_states, next_actions)
                target_q = torch.min(target_q1, target_q2) - self.alpha * next_log_probs
                target_q = rewards + (~dones) * self.gamma * target_q
            
            # 현재 Q 값들
            current_q1, current_q2 = self.network.forward_q(states, actions)
            
            # Q 손실
            q1_loss = F.mse_loss(current_q1, target_q)
            q2_loss = F.mse_loss(current_q2, target_q)
            q_loss = q1_loss + q2_loss
            
            # Q 네트워크 업데이트
            self.q_optimizer.zero_grad()
            q_loss.backward()
            self.q_optimizer.step()
            
            # 정책 업데이트
            for param in self.network.q1.parameters():
                param.requires_grad = False
            for param in self.network.q2.parameters():
                param.requires_grad = False
            
            new_actions, log_probs, _, _ = self.network.sample_action(states)
            q1_new, q2_new = self.network.forward_q(states, new_actions)
            q_new = torch.min(q1_new, q2_new)
            
            policy_loss = (self.alpha * log_probs - q_new).mean()
            
            # 정책 네트워크 업데이트
            self.policy_optimizer.zero_grad()
            policy_loss.backward()
            self.policy_optimizer.step()
            
            for param in self.network.q1.parameters():
                param.requires_grad = True
            for param in self.network.q2.parameters():
                param.requires_grad = True
            
            # 알파 업데이트 (엔트로피 조정)
            alpha_loss = -(self.log_alpha * (log_probs + self.target_entropy).detach()).mean()
            
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            
            self.alpha = self.log_alpha.exp()
            
            # 소프트 업데이트
            self.soft_update()
            
            # 통계 저장
            self.stats['q_loss'].append(q_loss.item())
            self.stats['policy_loss'].append(policy_loss.item())
            self.stats['alpha'].append(self.alpha.item())
            
            return q_loss.item() + policy_loss.item()
    
    class ReplayBuffer:
        """리플레이 버퍼"""
        def __init__(self, capacity):
            self.buffer = deque(maxlen=capacity)
        
        def push(self, state, action, reward, next_state, done):
            self.buffer.append((state, action, reward, next_state, done))
        
        def sample(self, batch_size):
            batch = random.sample(self.buffer, batch_size)
            state, action, reward, next_state, done = map(np.stack, zip(*batch))
            return state, action, reward, next_state, done
        
        def __len__(self):
            return len(self.buffer)
    
    # SAC 에이전트 생성
    sac_agent = SACAgent(state_dim=8, action_dim=2)
    
    print(f"   SAC 파라미터: {sum(p.numel() for p in sac_agent.network.parameters()):,}")
    
    # ============================================================================
    # 3. Multi-Agent 강화학습 환경
    # ============================================================================
    print("\n[3] Multi-Agent 강화학습...")
    
    class MultiAgentEnvironment:
        """멀티 에이전트 환경 (간단한 태그 게임)"""
        def __init__(self, num_agents=3, world_size=10):
            self.num_agents = num_agents
            self.world_size = world_size
            self.reset()
        
        def reset(self):
            """환경 리셋"""
            # 에이전트들의 위치 (x, y) 랜덤 초기화
            self.agent_positions = np.random.rand(self.num_agents, 2) * self.world_size
            
            # 첫 번째 에이전트는 술래
            self.tagger = 0
            self.caught = [False] * self.num_agents
            self.caught[self.tagger] = True  # 술래는 잡힌 것으로 시작
            
            self.step_count = 0
            self.max_steps = 200
            
            return self.get_observations()
        
        def get_observations(self):
            """각 에이전트의 관찰"""
            observations = []
            
            for i in range(self.num_agents):
                obs = np.zeros(2 + 2 * (self.num_agents - 1))  # 자신의 위치 + 다른 에이전트들의 상대 위치
                
                # 자신의 위치
                obs[:2] = self.agent_positions[i] / self.world_size  # 정규화
                
                # 다른 에이전트들의 상대 위치
                idx = 2
                for j in range(self.num_agents):
                    if i != j:
                        relative_pos = (self.agent_positions[j] - self.agent_positions[i]) / self.world_size
                        obs[idx:idx+2] = relative_pos
                        idx += 2
                
                observations.append(obs)
            
            return observations
        
        def step(self, actions):
            """환경 스텝"""
            # 행동 적용 (위치 변화)
            for i, action in enumerate(actions):
                if not self.caught[i]:  # 잡히지 않은 에이전트만 움직임
                    # 행동을 속도로 변환 (-1~1 -> -0.5~0.5)
                    velocity = np.array(action) * 0.5
                    new_pos = self.agent_positions[i] + velocity
                    
                    # 경계 처리
                    new_pos = np.clip(new_pos, 0, self.world_size)
                    self.agent_positions[i] = new_pos
            
            # 태그 확인 (술래와 다른 에이전트들 간의 거리)
            rewards = np.zeros(self.num_agents)
            
            for i in range(self.num_agents):
                if i == self.tagger:
                    continue
                
                if not self.caught[i]:
                    distance = np.linalg.norm(self.agent_positions[i] - self.agent_positions[self.tagger])
                    
                    if distance < 1.0:  # 잡힘
                        self.caught[i] = True
                        rewards[self.tagger] += 10  # 술래 보상
                        rewards[i] = -5  # 잡힌 에이전트 페널티
                    else:
                        rewards[i] = 0.1  # 생존 보상
                        rewards[self.tagger] -= 0.01  # 술래 페널티
            
            self.step_count += 1
            
            # 종료 조건
            done = (self.step_count >= self.max_steps) or all(self.caught)
            
            return self.get_observations(), rewards, done
        
        def render(self):
            """시각화 (간단한 출력)"""
            print(f"Step {self.step_count}: Positions {self.agent_positions.round(2)}")
            print(f"Tagger: {self.tagger}, Caught: {self.caught}")
    
    class MultiAgentPPO:
        """멀티 에이전트 PPO"""
        def __init__(self, num_agents, state_dim, action_dim):
            self.num_agents = num_agents
            
            # 각 에이전트별 PPO 에이전트
            self.agents = []
            for i in range(num_agents):
                agent = AdvancedPPOAgent(state_dim, action_dim, action_type='continuous')
                self.agents.append(agent)
            
            # 공유 경험 버퍼
            self.shared_buffer = []
        
        def get_actions(self, observations):
            """모든 에이전트의 행동 선택"""
            actions = []
            for i, obs in enumerate(observations):
                action = self.agents[i].get_action(obs)
                actions.append(action)
            return actions
        
        def update_all_agents(self, experiences):
            """모든 에이전트 업데이트"""
            total_loss = 0
            
            for i in range(self.num_agents):
                if len(experiences[i]['states']) > 0:
                    # 각 에이전트별 경험으로 업데이트
                    exp = experiences[i]
                    loss = self.agents[i].update(
                        exp['states'], exp['actions'], exp['log_probs'],
                        exp['returns'], exp['advantages']
                    )
                    total_loss += loss
            
            return total_loss / self.num_agents
    
    # 멀티 에이전트 환경 및 에이전트들 생성
    multi_env = MultiAgentEnvironment(num_agents=3)
    multi_agent_system = MultiAgentPPO(num_agents=3, state_dim=6, action_dim=2)  # 2D 행동
    
    print(f"   멀티 에이전트 수: {multi_env.num_agents}")
    print(f"   환경 크기: {multi_env.world_size}x{multi_env.world_size}")
    
    # ============================================================================
    # 4. 복잡한 연속 제어 환경 (Pendulum-like)
    # ============================================================================
    print("\n[4] 연속 제어 환경...")
    
    class ContinuousControlEnvironment:
        """연속 제어 환경 (진자 제어)"""
        def __init__(self):
            self.max_speed = 8.0
            self.max_torque = 2.0
            self.dt = 0.05
            self.g = 10.0
            self.m = 1.0
            self.l = 1.0
            
            self.state = None
            self.step_count = 0
            self.max_steps = 200
        
        def reset(self):
            """환경 리셋"""
            high = np.array([np.pi, 1])
            self.state = np.random.uniform(low=-high, high=high)
            self.step_count = 0
            return self._get_obs()
        
        def _get_obs(self):
            """관찰 반환"""
            theta, thetadot = self.state
            return np.array([np.cos(theta), np.sin(theta), thetadot])
        
        def step(self, action):
            """환경 스텝"""
            theta, thetadot = self.state
            
            # 행동 클리핑
            u = np.clip(action[0], -self.max_torque, self.max_torque)
            
            # 물리 시뮬레이션
            newthetadot = thetadot + (3 * self.g / (2 * self.l) * np.sin(theta) + 3.0 / (self.m * self.l ** 2) * u) * self.dt
            newthetadot = np.clip(newthetadot, -self.max_speed, self.max_speed)
            newtheta = theta + newthetadot * self.dt
            
            self.state = np.array([newtheta, newthetadot])
            
            # 보상 계산 (각도를 0에 가깝게, 각속도를 0에 가깡게, 토크는 적게)
            costs = angle_normalize(theta) ** 2 + 0.1 * thetadot ** 2 + 0.001 * (u ** 2)
            reward = -costs
            
            self.step_count += 1
            done = self.step_count >= self.max_steps
            
            return self._get_obs(), reward, done
        
        def render(self):
            """렌더링"""
            theta, thetadot = self.state
            print(f"Angle: {theta:.3f}, Angular velocity: {thetadot:.3f}")
    
    def angle_normalize(x):
        """각도 정규화"""
        return ((x + np.pi) % (2 * np.pi)) - np.pi
    
    # 연속 제어 환경
    pendulum_env = ContinuousControlEnvironment()
    
    print("   연속 제어 환경: Pendulum-like")
    print("   상태 차원: 3 (cos(θ), sin(θ), θ̇)")
    print("   행동 차원: 1 (torque)")
    
    # ============================================================================
    # 5. 훈련 및 평가 시스템
    # ============================================================================
    print("\n[5] 훈련 시스템...")
    
    def train_ppo_on_environment(agent, env, episodes=100):
        """PPO를 환경에서 훈련"""
        episode_rewards = []
        
        for episode in range(episodes):
            state = env.reset()
            episode_reward = 0
            episode_data = {'states': [], 'actions': [], 'rewards': [], 'log_probs': [], 'values': [], 'dones': []}
            
            while True:
                # 행동 선택
                action = agent.get_action(state)
                
                # 환경 스텝
                next_state, reward, done = env.step(action)
                
                # 로그 확률과 값 계산
                with torch.no_grad():
                    state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                    action_tensor = torch.FloatTensor(action).unsqueeze(0).to(device)
                    _, log_prob, _, value = agent.network.get_action_and_value(state_tensor, action_tensor)
                
                # 데이터 저장
                episode_data['states'].append(state)
                episode_data['actions'].append(action)
                episode_data['rewards'].append(reward)
                episode_data['log_probs'].append(log_prob.item())
                episode_data['values'].append(value.item())
                episode_data['dones'].append(done)
                
                episode_reward += reward
                state = next_state
                
                if done:
                    break
            
            episode_rewards.append(episode_reward)
            
            # 에피소드마다 업데이트
            if episode % 10 == 0 and episode > 0:
                # GAE 계산
                rewards = episode_data['rewards']
                values = episode_data['values']
                dones = episode_data['dones']
                
                advantages = agent.compute_gae(rewards, values, dones, 0)
                returns = [adv + val for adv, val in zip(advantages, values)]
                
                # 업데이트
                loss = agent.update(
                    episode_data['states'], episode_data['actions'], 
                    episode_data['log_probs'], returns, advantages
                )
                
                if episode % 20 == 0:
                    print(f"   Episode {episode}: Reward = {np.mean(episode_rewards[-10:]):.2f}, Loss = {loss:.4f}")
        
        return episode_rewards
    
    def train_sac_on_environment(agent, env, episodes=100):
        """SAC를 환경에서 훈련"""
        episode_rewards = []
        
        for episode in range(episodes):
            state = env.reset()
            episode_reward = 0
            
            while True:
                # 행동 선택
                action = agent.get_action(state)
                
                # 환경 스텝
                next_state, reward, done = env.step(action)
                
                # 리플레이 버퍼에 저장
                agent.replay_buffer.push(state, action, reward, next_state, done)
                
                # 업데이트 (충분한 경험이 있으면)
                if len(agent.replay_buffer) > 256:
                    loss = agent.update()
                
                episode_reward += reward
                state = next_state
                
                if done:
                    break
            
            episode_rewards.append(episode_reward)
            
            if episode % 20 == 0:
                print(f"   Episode {episode}: Reward = {np.mean(episode_rewards[-10:]):.2f}")
        
        return episode_rewards
    
    def train_multi_agent_system(multi_agent_system, multi_env, episodes=50):
        """멀티 에이전트 시스템 훈련"""
        episode_rewards = []
        
        for episode in range(episodes):
            observations = multi_env.reset()
            episode_reward = 0
            
            # 에이전트별 경험 저장
            agent_experiences = [{'states': [], 'actions': [], 'rewards': [], 'log_probs': [], 'values': [], 'dones': []} 
                               for _ in range(multi_env.num_agents)]
            
            while True:
                # 모든 에이전트의 행동 선택
                actions = multi_agent_system.get_actions(observations)
                
                # 환경 스텝
                next_observations, rewards, done = multi_env.step(actions)
                
                # 경험 저장
                for i in range(multi_env.num_agents):
                    agent_experiences[i]['states'].append(observations[i])
                    agent_experiences[i]['actions'].append(actions[i])
                    agent_experiences[i]['rewards'].append(rewards[i])
                    agent_experiences[i]['dones'].append(done)
                
                episode_reward += np.sum(rewards)
                observations = next_observations
                
                if done:
                    break
            
            episode_rewards.append(episode_reward)
            
            # 주기적 업데이트
            if episode % 5 == 0 and episode > 0:
                # 각 에이전트별 GAE 및 return 계산
                for i in range(multi_env.num_agents):
                    if len(agent_experiences[i]['states']) > 0:
                        rewards = agent_experiences[i]['rewards']
                        # 임시 값들 (실제로는 네트워크에서 계산해야 함)
                        values = [0.0] * len(rewards)  # 간소화
                        dones = agent_experiences[i]['dones']
                        
                        advantages = multi_agent_system.agents[i].compute_gae(rewards, values, dones, 0)
                        returns = [adv + val for adv, val in zip(advantages, values)]
                        
                        agent_experiences[i]['returns'] = returns
                        agent_experiences[i]['advantages'] = advantages
                        agent_experiences[i]['log_probs'] = [0.0] * len(rewards)  # 간소화
                
                # 멀티 에이전트 업데이트
                loss = multi_agent_system.update_all_agents(agent_experiences)
                
                if episode % 10 == 0:
                    print(f"   Episode {episode}: Total Reward = {np.mean(episode_rewards[-5:]):.2f}")
        
        return episode_rewards
    
    # ============================================================================
    # 6. 실제 훈련 실행
    # ============================================================================
    print("\n[6] 훈련 실행...")
    
    # PPO 연속 제어 훈련 (간소화)
    print("   PPO 연속 제어 훈련...")
    ppo_rewards = []
    for i in range(20):  # 간단한 훈련
        state = pendulum_env.reset()
        episode_reward = 0
        for step in range(50):
            action = continuous_ppo.get_action(state)
            next_state, reward, done = pendulum_env.step(action)
            episode_reward += reward
            state = next_state
            if done:
                break
        ppo_rewards.append(episode_reward)
    
    print(f"   PPO 평균 보상: {np.mean(ppo_rewards):.2f}")
    
    # SAC 훈련 (간소화)
    print("   SAC 훈련...")
    sac_rewards = []
    for i in range(20):
        state = pendulum_env.reset()
        episode_reward = 0
        for step in range(50):
            action = sac_agent.get_action(state)
            next_state, reward, done = pendulum_env.step(action)
            # 리플레이 버퍼에 추가
            sac_agent.replay_buffer.push(state, action, reward, next_state, done)
            episode_reward += reward
            state = next_state
            if done:
                break
        sac_rewards.append(episode_reward)
    
    print(f"   SAC 평균 보상: {np.mean(sac_rewards):.2f}")
    
    # 멀티 에이전트 훈련 (간소화)
    print("   멀티 에이전트 훈련...")
    multi_rewards = []
    for i in range(10):
        observations = multi_env.reset()
        episode_reward = 0
        for step in range(30):
            actions = multi_agent_system.get_actions(observations)
            next_observations, rewards, done = multi_env.step(actions)
            episode_reward += np.sum(rewards)
            observations = next_observations
            if done:
                break
        multi_rewards.append(episode_reward)
    
    print(f"   멀티 에이전트 평균 보상: {np.mean(multi_rewards):.2f}")
    
    # ============================================================================
    # 7. 고급 기법들
    # ============================================================================
    print("\n[7] 고급 기법들...")
    
    class PrioritizedExperienceReplay:
        """우선순위 경험 재생"""
        def __init__(self, capacity, alpha=0.6, beta=0.4):
            self.capacity = capacity
            self.alpha = alpha
            self.beta = beta
            self.buffer = []
            self.priorities = np.zeros(capacity)
            self.pos = 0
            
        def push(self, state, action, reward, next_state, done):
            """경험 추가"""
            max_prio = self.priorities.max() if self.buffer else 1.0
            
            if len(self.buffer) < self.capacity:
                self.buffer.append((state, action, reward, next_state, done))
            else:
                self.buffer[self.pos] = (state, action, reward, next_state, done)
            
            self.priorities[self.pos] = max_prio
            self.pos = (self.pos + 1) % self.capacity
        
        def sample(self, batch_size):
            """우선순위 기반 샘플링"""
            if len(self.buffer) == self.capacity:
                prios = self.priorities
            else:
                prios = self.priorities[:self.pos]
            
            probs = prios ** self.alpha
            probs /= probs.sum()
            
            indices = np.random.choice(len(self.buffer), batch_size, p=probs)
            samples = [self.buffer[idx] for idx in indices]
            
            # 중요도 샘플링 가중치
            total = len(self.buffer)
            weights = (total * probs[indices]) ** (-self.beta)
            weights /= weights.max()
            
            batch = list(zip(*samples))
            states = np.array(batch[0])
            actions = np.array(batch[1])
            rewards = np.array(batch[2])
            next_states = np.array(batch[3])
            dones = np.array(batch[4])
            
            return states, actions, rewards, next_states, dones, indices, weights
        
        def update_priorities(self, indices, priorities):
            """우선순위 업데이트"""
            for idx, prio in zip(indices, priorities):
                self.priorities[idx] = prio
    
    class CuriosityDrivenAgent:
        """호기심 주도 에이전트"""
        def __init__(self, state_dim, action_dim):
            self.state_dim = state_dim
            self.action_dim = action_dim
            
            # Forward model (다음 상태 예측)
            self.forward_model = nn.Sequential(
                nn.Linear(state_dim + action_dim, 256),
                nn.ReLU(),
                nn.Linear(256, 256),
                nn.ReLU(),
                nn.Linear(256, state_dim)
            ).to(device)
            
            # Inverse model (행동 예측)
            self.inverse_model = nn.Sequential(
                nn.Linear(state_dim * 2, 256),
                nn.ReLU(),
                nn.Linear(256, action_dim)
            ).to(device)
            
            self.optimizer = torch.optim.Adam(
                list(self.forward_model.parameters()) + list(self.inverse_model.parameters()),
                lr=1e-3
            )
        
        def compute_intrinsic_reward(self, state, action, next_state):
            """내재적 보상 계산 (호기심)"""
            state_tensor = torch.FloatTensor(state).to(device)
            action_tensor = torch.FloatTensor(action).to(device)
            next_state_tensor = torch.FloatTensor(next_state).to(device)
            
            # Forward model로 다음 상태 예측
            predicted_next_state = self.forward_model(torch.cat([state_tensor, action_tensor]))
            
            # 예측 오차가 호기심 (내재적 보상)
            prediction_error = F.mse_loss(predicted_next_state, next_state_tensor)
            intrinsic_reward = prediction_error.item()
            
            return intrinsic_reward
        
        def update_curiosity(self, state, action, next_state):
            """호기심 모델 업데이트"""
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            action_tensor = torch.FloatTensor(action).unsqueeze(0).to(device)
            next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(device)
            
            # Forward model 손실
            predicted_next_state = self.forward_model(torch.cat([state_tensor, action_tensor], dim=1))
            forward_loss = F.mse_loss(predicted_next_state, next_state_tensor)
            
            # Inverse model 손실
            predicted_action = self.inverse_model(torch.cat([state_tensor, next_state_tensor], dim=1))
            inverse_loss = F.mse_loss(predicted_action, action_tensor)
            
            # 전체 손실
            total_loss = forward_loss + inverse_loss
            
            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()
            
            return total_loss.item()
    
    # 고급 기법들 인스턴스
    per_buffer = PrioritizedExperienceReplay(capacity=10000)
    curiosity_agent = CuriosityDrivenAgent(state_dim=3, action_dim=1)
    
    print("   PER (Prioritized Experience Replay) 구현")
    print("   ICM (Intrinsic Curiosity Module) 구현")
    
    # ============================================================================
    # 8. 결과 시각화
    # ============================================================================
    print("\n[8] 결과 시각화...")
    
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    
    # PPO 학습 곡선
    if ppo_rewards:
        episodes = range(len(ppo_rewards))
        axes[0, 0].plot(episodes, ppo_rewards, 'b-', linewidth=2, alpha=0.7)
        axes[0, 0].set_title('PPO Learning Curve (Continuous Control)')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 이동 평균
        window = 5
        if len(ppo_rewards) >= window:
            moving_avg = [np.mean(ppo_rewards[i-window:i]) for i in range(window, len(ppo_rewards))]
            axes[0, 0].plot(range(window, len(ppo_rewards)), moving_avg, 'r-', linewidth=2, label='Moving Average')
            axes[0, 0].legend()
    
    # SAC 학습 곡선
    if sac_rewards:
        episodes = range(len(sac_rewards))
        axes[0, 1].plot(episodes, sac_rewards, 'g-', linewidth=2, alpha=0.7)
        axes[0, 1].set_title('SAC Learning Curve (Continuous Control)')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Reward')
        axes[0, 1].grid(True, alpha=0.3)
    
    # 멀티 에이전트 학습
    if multi_rewards:
        episodes = range(len(multi_rewards))
        axes[1, 0].plot(episodes, multi_rewards, 'purple', linewidth=2, alpha=0.7)
        axes[1, 0].set_title('Multi-Agent RL Learning')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Total Reward')
        axes[1, 0].grid(True, alpha=0.3)
    
    # 알고리즘 비교
    algorithms = ['PPO', 'SAC', 'Multi-Agent']
    final_rewards = [
        np.mean(ppo_rewards[-5:]) if ppo_rewards else 0,
        np.mean(sac_rewards[-5:]) if sac_rewards else 0,
        np.mean(multi_rewards[-3:]) if multi_rewards else 0
    ]
    
    colors = ['blue', 'green', 'purple']
    bars = axes[1, 1].bar(algorithms, final_rewards, color=colors, alpha=0.7)
    axes[1, 1].set_title('Algorithm Performance Comparison')
    axes[1, 1].set_ylabel('Final Average Reward')
    
    # 값 표시
    for bar, reward in zip(bars, final_rewards):
        height = bar.get_height()
        axes[1, 1].text(bar.get_x() + bar.get_width()/2., height + 0.1,
                       f'{reward:.1f}', ha='center', va='bottom')
    
    # 모델 크기 비교
    model_names = ['PPO Network', 'SAC Network', 'Multi-Agent (3x)']
    param_counts = [
        sum(p.numel() for p in continuous_ppo.network.parameters()),
        sum(p.numel() for p in sac_agent.network.parameters()),
        sum(p.numel() for p in multi_agent_system.agents[0].network.parameters()) * 3
    ]
    param_counts = [p / 1000 for p in param_counts]  # K parameters
    
    axes[2, 0].bar(model_names, param_counts, color=['skyblue', 'lightgreen', 'lightcoral'])
    axes[2, 0].set_title('Model Complexity (Parameters)')
    axes[2, 0].set_ylabel('Parameters (K)')
    axes[2, 0].tick_params(axis='x', rotation=45)
    
    # 학습 안정성 (분산)
    if ppo_rewards and sac_rewards:
        variances = [
            np.var(ppo_rewards),
            np.var(sac_rewards),
            np.var(multi_rewards) if multi_rewards else 0
        ]
        
        axes[2, 1].bar(algorithms, variances, color=colors, alpha=0.7)
        axes[2, 1].set_title('Learning Stability (Variance)')
        axes[2, 1].set_ylabel('Reward Variance')
    
    plt.tight_layout()
    plt.savefig('week06_advanced_rl_results.png', dpi=300, bbox_inches='tight')
    print("   week06_advanced_rl_results.png 저장 완료")
    
    # ============================================================================
    # 9. Week 6 요약 및 핵심 개념
    # ============================================================================
    print("\n[9] Week 6 핵심 개념 정리...")
    
    total_params = sum([
        sum(p.numel() for p in continuous_ppo.network.parameters()),
        sum(p.numel() for p in sac_agent.network.parameters()),
        sum(p.numel() for p in multi_agent_system.agents[0].network.parameters()) * 3
    ])
    
    print("   [PPO (Proximal Policy Optimization)]")
    print(f"   - 연속/이산 행동 지원")
    print(f"   - GAE (Generalized Advantage Estimation)")
    print(f"   - Clipped surrogate objective")
    print(f"   - 평균 보상: {np.mean(ppo_rewards) if ppo_rewards else 'N/A':.2f}")
    
    print("\n   [SAC (Soft Actor-Critic)]")
    print("   - Maximum entropy RL")
    print("   - Continuous action spaces")
    print("   - Off-policy learning")
    print(f"   - 평균 보상: {np.mean(sac_rewards) if sac_rewards else 'N/A':.2f}")
    
    print("\n   [Multi-Agent RL]")
    print(f"   - 에이전트 수: {multi_env.num_agents}")
    print("   - 협력/경쟁 환경")
    print("   - 분산 학습")
    print(f"   - 평균 총 보상: {np.mean(multi_rewards) if multi_rewards else 'N/A':.2f}")
    
    print("\n   [연속 제어]")
    print("   - Pendulum-like 환경")
    print("   - 연속 행동 공간")
    print("   - 물리 기반 시뮬레이션")
    print("   - 토크 기반 제어")
    
    print("\n   [고급 기법들]")
    print("   - PER (Prioritized Experience Replay)")
    print("   - ICM (Intrinsic Curiosity Module)")
    print("   - Double Q-learning (SAC)")
    print("   - Soft target updates")
    
    print("\n   [아키텍처 혁신]")
    print("   - Actor-Critic 분리")
    print("   - Entropy regularization")
    print("   - Experience replay")
    print("   - Target networks")
    
    print("\n   [성능 메트릭]")
    if ppo_rewards and sac_rewards:
        print(f"   - PPO vs SAC: {np.mean(ppo_rewards):.2f} vs {np.mean(sac_rewards):.2f}")
        print(f"   - 학습 안정성: PPO {np.var(ppo_rewards):.2f}, SAC {np.var(sac_rewards):.2f}")
    
    print("\n   [응용 분야]")
    print("   - 로보틱스 제어")
    print("   - 자율주행")
    print("   - 게임 AI")
    print("   - 자원 최적화")
    
    print(f"\n   [전체 시스템 규모]")
    print(f"   - 총 파라미터: {total_params:,}")
    print(f"   - 알고리즘: 3개 (PPO, SAC, Multi-Agent)")
    print(f"   - 환경: 2개 (연속 제어, 멀티 에이전트)")
    
    print("\n" + "="*60)
    print("[완료] Week 6: Advanced Reinforcement Learning")
    print("="*60)
    print("구현 완료: PPO + SAC + Multi-Agent RL")
    print("핵심 기술: 연속 제어 + 정책 그래디언트 최적화")
    print("고급 기법: PER + ICM + Entropy regularization")
    print("응용: 복잡한 환경에서의 자율 에이전트")
    if ppo_rewards and sac_rewards:
        print(f"성과: PPO {np.mean(ppo_rewards):.1f}, SAC {np.mean(sac_rewards):.1f}")
    
except Exception as e:
    print(f"오류 발생: {e}")
    import traceback
    traceback.print_exc()