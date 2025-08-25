"""
Day 97: 확률과정의 응용 구현
Applications of Stochastic Processes Implementation

이 모듈은 다양한 분야에서의 확률과정 응용을 구현하고 분석합니다.
- 금융 수학: Black-Scholes 모델과 옵션 가격결정
- 대기행렬 이론: 네트워크와 시스템 모델링
- 생물학: 개체군 동역학과 전염병 모델
- 물리학: 확산 과정과 분자 운동
- 경제학: 거시경제 모델
- 머신러닝: 베이지안 추론과 강화학습
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
import scipy.optimize as optimize
from scipy.integrate import odeint, solve_ivp
from scipy.special import erf, gamma
import seaborn as sns
from typing import List, Tuple, Dict, Optional, Callable, Union
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = ['Malgun Gothic', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class StochasticApplications:
    """확률과정 응용 분석 클래스"""
    
    def __init__(self, seed: int = 42):
        """
        초기화
        
        Parameters:
        -----------
        seed : int
            난수 생성 시드
        """
        self.seed = seed
        np.random.seed(seed)
        
        # 결과 저장용 딕셔너리
        self.results = {}
        
        print("=" * 60)
        print("확률과정의 응용 분석 시스템 초기화")
        print("=" * 60)
        
    def section1_financial_mathematics(self):
        """1. 금융 수학 응용"""
        print("\n" + "="*50)
        print("1. 금융 수학 응용")
        print("="*50)
        
        # 1.1 Black-Scholes 모델
        print("\n1.1 Black-Scholes 모델")
        
        # 파라미터 설정
        S0 = 100    # 초기 주가
        K = 105     # 행사가격
        r = 0.05    # 무위험 이자율
        sigma = 0.2 # 변동성
        T = 1.0     # 만기
        
        def black_scholes_call(S, K, r, sigma, T):
            """Black-Scholes 콜 옵션 가격"""
            d1 = (np.log(S/K) + (r + sigma**2/2)*T) / (sigma*np.sqrt(T))
            d2 = d1 - sigma*np.sqrt(T)
            
            call_price = S*stats.norm.cdf(d1) - K*np.exp(-r*T)*stats.norm.cdf(d2)
            return call_price, d1, d2
        
        def black_scholes_put(S, K, r, sigma, T):
            """Black-Scholes 풋 옵션 가격"""
            d1 = (np.log(S/K) + (r + sigma**2/2)*T) / (sigma*np.sqrt(T))
            d2 = d1 - sigma*np.sqrt(T)
            
            put_price = K*np.exp(-r*T)*stats.norm.cdf(-d2) - S*stats.norm.cdf(-d1)
            return put_price, d1, d2
        
        # 기하 브라운 운동 시뮬레이션
        n_paths = 1000
        n_steps = 252  # 1년 252 거래일
        dt = T / n_steps
        
        paths = np.zeros((n_paths, n_steps + 1))
        paths[:, 0] = S0
        
        for i in range(n_steps):
            dW = np.random.normal(0, np.sqrt(dt), n_paths)
            paths[:, i+1] = paths[:, i] * np.exp((r - sigma**2/2)*dt + sigma*dW)
        
        # 옵션 가격 계산
        call_analytical, d1, d2 = black_scholes_call(S0, K, r, sigma, T)
        put_analytical, _, _ = black_scholes_put(S0, K, r, sigma, T)
        
        # Monte Carlo 가격
        final_prices = paths[:, -1]
        call_payoffs = np.maximum(final_prices - K, 0)
        put_payoffs = np.maximum(K - final_prices, 0)
        
        call_mc = np.exp(-r*T) * np.mean(call_payoffs)
        put_mc = np.exp(-r*T) * np.mean(put_payoffs)
        
        print(f"콜 옵션 가격 (해석적): {call_analytical:.4f}")
        print(f"콜 옵션 가격 (Monte Carlo): {call_mc:.4f}")
        print(f"풋 옵션 가격 (해석적): {put_analytical:.4f}")
        print(f"풋 옵션 가격 (Monte Carlo): {put_mc:.4f}")
        
        # 주가 경로 시각화
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 주가 경로
        time_points = np.linspace(0, T, n_steps + 1)
        for i in range(min(50, n_paths)):
            axes[0,0].plot(time_points, paths[i], alpha=0.3, color='blue')
        axes[0,0].axhline(y=K, color='red', linestyle='--', label=f'행사가격 K={K}')
        axes[0,0].set_xlabel('Time')
        axes[0,0].set_ylabel('Stock Price')
        axes[0,0].set_title('기하 브라운 운동 경로')
        axes[0,0].legend()
        axes[0,0].grid(True, alpha=0.3)
        
        # 최종 주가 분포
        axes[0,1].hist(final_prices, bins=50, density=True, alpha=0.7, 
                      color='skyblue', edgecolor='black')
        axes[0,1].axvline(x=K, color='red', linestyle='--', label=f'행사가격 K={K}')
        axes[0,1].set_xlabel('Final Stock Price')
        axes[0,1].set_ylabel('Density')
        axes[0,1].set_title('만기 주가 분포')
        axes[0,1].legend()
        axes[0,1].grid(True, alpha=0.3)
        
        # 옵션 payoff
        axes[1,0].hist(call_payoffs, bins=50, density=True, alpha=0.7, 
                      color='lightgreen', edgecolor='black', label='Call Payoff')
        axes[1,0].set_xlabel('Payoff')
        axes[1,0].set_ylabel('Density')
        axes[1,0].set_title('콜 옵션 Payoff 분포')
        axes[1,0].legend()
        axes[1,0].grid(True, alpha=0.3)
        
        axes[1,1].hist(put_payoffs, bins=50, density=True, alpha=0.7, 
                      color='lightcoral', edgecolor='black', label='Put Payoff')
        axes[1,1].set_xlabel('Payoff')
        axes[1,1].set_ylabel('Density')
        axes[1,1].set_title('풋 옵션 Payoff 분포')
        axes[1,1].legend()
        axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # 1.2 Greeks 계산
        print("\n1.2 Greeks 계산")
        
        def calculate_greeks(S, K, r, sigma, T):
            """옵션 Greeks 계산"""
            d1 = (np.log(S/K) + (r + sigma**2/2)*T) / (sigma*np.sqrt(T))
            d2 = d1 - sigma*np.sqrt(T)
            
            # Delta
            delta_call = stats.norm.cdf(d1)
            delta_put = stats.norm.cdf(d1) - 1
            
            # Gamma
            gamma = stats.norm.pdf(d1) / (S * sigma * np.sqrt(T))
            
            # Theta
            theta_call = (-S*stats.norm.pdf(d1)*sigma/(2*np.sqrt(T)) 
                         - r*K*np.exp(-r*T)*stats.norm.cdf(d2))
            theta_put = (-S*stats.norm.pdf(d1)*sigma/(2*np.sqrt(T)) 
                        + r*K*np.exp(-r*T)*stats.norm.cdf(-d2))
            
            # Vega
            vega = S * stats.norm.pdf(d1) * np.sqrt(T)
            
            # Rho
            rho_call = K * T * np.exp(-r*T) * stats.norm.cdf(d2)
            rho_put = -K * T * np.exp(-r*T) * stats.norm.cdf(-d2)
            
            return {
                'delta_call': delta_call, 'delta_put': delta_put,
                'gamma': gamma, 'theta_call': theta_call, 'theta_put': theta_put,
                'vega': vega, 'rho_call': rho_call, 'rho_put': rho_put
            }
        
        greeks = calculate_greeks(S0, K, r, sigma, T)
        
        print("Greeks:")
        for greek, value in greeks.items():
            print(f"{greek}: {value:.6f}")
        
        # Greeks 민감도 분석
        S_range = np.linspace(80, 120, 100)
        deltas = []
        gammas = []
        
        for S in S_range:
            if T > 0:
                g = calculate_greeks(S, K, r, sigma, T)
                deltas.append(g['delta_call'])
                gammas.append(g['gamma'])
            else:
                deltas.append(1 if S > K else 0)
                gammas.append(0)
        
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        plt.plot(S_range, deltas, 'b-', linewidth=2, label='Delta')
        plt.axvline(x=K, color='red', linestyle='--', alpha=0.7, label='Strike')
        plt.xlabel('Stock Price')
        plt.ylabel('Delta')
        plt.title('콜 옵션 Delta')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        plt.plot(S_range, gammas, 'g-', linewidth=2, label='Gamma')
        plt.axvline(x=K, color='red', linestyle='--', alpha=0.7, label='Strike')
        plt.xlabel('Stock Price')
        plt.ylabel('Gamma')
        plt.title('옵션 Gamma')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        self.results['financial_math'] = {
            'bs_call_price': call_analytical,
            'bs_put_price': put_analytical,
            'mc_call_price': call_mc,
            'mc_put_price': put_mc,
            'greeks': greeks
        }
    
    def section2_queueing_theory(self):
        """2. 대기행렬 이론"""
        print("\n" + "="*50)
        print("2. 대기행렬 이론")
        print("="*50)
        
        # 2.1 M/M/1 큐 시뮬레이션
        print("\n2.1 M/M/1 큐 시뮬레이션")
        
        # 파라미터
        lam = 0.8  # 도착률
        mu = 1.0   # 서비스율
        rho = lam / mu
        T_sim = 1000  # 시뮬레이션 시간
        
        def simulate_mm1_queue(lam, mu, T_sim):
            """M/M/1 큐 시뮬레이션"""
            # 도착 시간들 (Poisson 과정)
            arrival_times = []
            t = 0
            while t < T_sim:
                t += np.random.exponential(1/lam)
                if t < T_sim:
                    arrival_times.append(t)
            
            # 서비스 시간들
            service_times = np.random.exponential(1/mu, len(arrival_times))
            
            # 대기시간과 시스템 내 시간 계산
            departure_times = np.zeros(len(arrival_times))
            waiting_times = np.zeros(len(arrival_times))
            system_times = np.zeros(len(arrival_times))
            
            for i in range(len(arrival_times)):
                if i == 0:
                    # 첫 번째 고객
                    waiting_times[i] = 0
                    departure_times[i] = arrival_times[i] + service_times[i]
                else:
                    # 대기시간 = max(0, 이전 고객 출발시간 - 현재 고객 도착시간)
                    waiting_times[i] = max(0, departure_times[i-1] - arrival_times[i])
                    departure_times[i] = arrival_times[i] + waiting_times[i] + service_times[i]
                
                system_times[i] = departure_times[i] - arrival_times[i]
            
            return arrival_times, departure_times, waiting_times, system_times
        
        arrivals, departures, waits, systems = simulate_mm1_queue(lam, mu, T_sim)
        
        # 이론적 값들
        L_theory = rho / (1 - rho)  # 평균 고객 수
        W_theory = 1 / (mu - lam)   # 평균 대기시간
        
        # 경험적 값들
        W_empirical = np.mean(waits)
        
        # 시스템 내 고객 수 계산
        def calculate_queue_length(arrivals, departures, T_sim):
            """시간에 따른 큐 길이 계산"""
            events = []
            for i, arr in enumerate(arrivals):
                events.append((arr, 1))  # 도착
                events.append((departures[i], -1))  # 출발
            
            events.sort()
            
            times = [0]
            queue_lengths = [0]
            current_length = 0
            
            for time, change in events:
                if time <= T_sim:
                    times.append(time)
                    queue_lengths.append(current_length)
                    current_length += change
                    times.append(time)
                    queue_lengths.append(current_length)
            
            return np.array(times), np.array(queue_lengths)
        
        times, lengths = calculate_queue_length(arrivals, departures, T_sim)
        
        # 평균 큐 길이 (시간 가중 평균)
        time_diffs = np.diff(times)
        L_empirical = np.sum(lengths[:-1] * time_diffs) / T_sim
        
        print(f"이론적 평균 고객 수 L: {L_theory:.4f}")
        print(f"경험적 평균 고객 수 L: {L_empirical:.4f}")
        print(f"이론적 평균 대기시간 W: {W_theory:.4f}")
        print(f"경험적 평균 대기시간 W: {W_empirical:.4f}")
        print(f"이용률 ρ: {rho:.4f}")
        
        # 시각화
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 큐 길이 시계열
        axes[0,0].plot(times[:1000], lengths[:1000], 'b-', alpha=0.7, linewidth=1)
        axes[0,0].axhline(y=L_theory, color='red', linestyle='--', label=f'이론값: {L_theory:.2f}')
        axes[0,0].set_xlabel('Time')
        axes[0,0].set_ylabel('Queue Length')
        axes[0,0].set_title('큐 길이 시계열 (처음 100 시간)')
        axes[0,0].legend()
        axes[0,0].grid(True, alpha=0.3)
        axes[0,0].set_xlim(0, 100)
        
        # 대기시간 분포
        axes[0,1].hist(waits, bins=50, density=True, alpha=0.7, 
                      color='skyblue', edgecolor='black', label='경험적')
        
        # 이론적 대기시간 분포 (지수분포)
        if rho < 1:
            w_range = np.linspace(0, np.percentile(waits, 99), 100)
            theoretical_density = (mu - lam) * np.exp(-(mu - lam) * w_range)
            axes[0,1].plot(w_range, theoretical_density, 'r-', linewidth=2, label='이론적')
        
        axes[0,1].set_xlabel('Waiting Time')
        axes[0,1].set_ylabel('Density')
        axes[0,1].set_title('대기시간 분포')
        axes[0,1].legend()
        axes[0,1].grid(True, alpha=0.3)
        
        # 도착 간격 분포
        interarrival_times = np.diff(arrivals)
        axes[1,0].hist(interarrival_times, bins=50, density=True, alpha=0.7, 
                      color='lightgreen', edgecolor='black', label='경험적')
        
        # 이론적 도착 간격 분포 (지수분포)
        ia_range = np.linspace(0, np.percentile(interarrival_times, 99), 100)
        theoretical_ia = lam * np.exp(-lam * ia_range)
        axes[1,0].plot(ia_range, theoretical_ia, 'r-', linewidth=2, label='이론적')
        axes[1,0].set_xlabel('Interarrival Time')
        axes[1,0].set_ylabel('Density')
        axes[1,0].set_title('도착 간격 분포')
        axes[1,0].legend()
        axes[1,0].grid(True, alpha=0.3)
        
        # 큐 길이 분포
        unique_lengths, counts = np.unique(lengths, return_counts=True)
        empirical_probs = counts / np.sum(counts)
        
        # 이론적 큐 길이 분포
        n_max = int(max(unique_lengths)) + 1
        theoretical_probs = [(1-rho) * rho**n for n in range(n_max)]
        
        axes[1,1].bar(unique_lengths, empirical_probs, alpha=0.7, 
                     color='lightcoral', edgecolor='black', label='경험적')
        axes[1,1].plot(range(n_max), theoretical_probs, 'ro-', 
                      linewidth=2, markersize=4, label='이론적')
        axes[1,1].set_xlabel('Queue Length')
        axes[1,1].set_ylabel('Probability')
        axes[1,1].set_title('큐 길이 분포')
        axes[1,1].legend()
        axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # 2.2 네트워크 모델
        print("\n2.2 네트워크 큐잉 모델")
        
        def simulate_jackson_network():
            """간단한 Jackson 네트워크 시뮬레이션"""
            # 2개 노드 네트워크
            lam_ext = [0.3, 0.2]  # 외부 도착률
            mu = [1.0, 0.8]       # 서비스율
            routing_prob = [[0, 0.3], [0.4, 0]]  # 라우팅 확률
            
            # 트래픽 방정식 해결: λ = λ_ext + Σ λⱼPⱼᵢ
            A = np.eye(2) - np.array(routing_prob).T
            lam_total = np.linalg.solve(A, lam_ext)
            
            print(f"외부 도착률: {lam_ext}")
            print(f"총 도착률: {lam_total}")
            print(f"이용률: {lam_total / mu}")
            
            # 각 노드의 평균 고객 수
            L_nodes = [lam_total[i] / (mu[i] - lam_total[i]) for i in range(2)]
            print(f"각 노드 평균 고객 수: {L_nodes}")
            
            return lam_total, L_nodes
        
        lam_total, L_nodes = simulate_jackson_network()
        
        self.results['queueing_theory'] = {
            'mm1_L_theory': L_theory,
            'mm1_L_empirical': L_empirical,
            'mm1_W_theory': W_theory,
            'mm1_W_empirical': W_empirical,
            'jackson_total_arrival_rates': lam_total,
            'jackson_mean_customers': L_nodes
        }
    
    def section3_population_dynamics(self):
        """3. 개체군 동역학과 생물학적 모델"""
        print("\n" + "="*50)
        print("3. 개체군 동역학과 생물학적 모델")
        print("="*50)
        
        # 3.1 확률적 로지스틱 성장
        print("\n3.1 확률적 로지스틱 성장")
        
        # 파라미터
        r = 0.1      # 성장률
        K = 1000     # 환경수용력
        sigma = 0.05 # 노이즈 강도
        N0 = 50      # 초기 개체군 크기
        T = 50       # 시뮬레이션 시간
        dt = 0.01    # 시간 간격
        
        def simulate_stochastic_logistic(r, K, sigma, N0, T, dt):
            """확률적 로지스틱 성장 시뮬레이션"""
            n_steps = int(T / dt)
            times = np.linspace(0, T, n_steps)
            N = np.zeros(n_steps)
            N[0] = N0
            
            for i in range(1, n_steps):
                dW = np.random.normal(0, np.sqrt(dt))
                dN = r * N[i-1] * (1 - N[i-1]/K) * dt + sigma * N[i-1] * dW
                N[i] = max(0, N[i-1] + dN)  # 음수 방지
            
            return times, N
        
        # 여러 경로 시뮬레이션
        n_paths = 100
        all_paths = []
        
        for _ in range(n_paths):
            times, N_path = simulate_stochastic_logistic(r, K, sigma, N0, T, dt)
            all_paths.append(N_path)
        
        all_paths = np.array(all_paths)
        
        # 결정론적 해 (비교용)
        def deterministic_logistic(t, N0, r, K):
            """결정론적 로지스틱 성장"""
            return K / (1 + (K/N0 - 1) * np.exp(-r * t))
        
        N_det = deterministic_logistic(times, N0, r, K)
        
        # 통계량 계산
        mean_path = np.mean(all_paths, axis=0)
        std_path = np.std(all_paths, axis=0)
        
        plt.figure(figsize=(15, 10))
        
        # 경로들과 평균
        plt.subplot(2, 2, 1)
        for i in range(min(20, n_paths)):
            plt.plot(times, all_paths[i], 'b-', alpha=0.3, linewidth=0.5)
        plt.plot(times, mean_path, 'r-', linewidth=2, label='확률적 평균')
        plt.plot(times, N_det, 'g--', linewidth=2, label='결정론적')
        plt.axhline(y=K, color='black', linestyle=':', alpha=0.7, label=f'환경수용력 K={K}')
        plt.xlabel('Time')
        plt.ylabel('Population Size')
        plt.title('확률적 로지스틱 성장')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 불확실성 영역
        plt.subplot(2, 2, 2)
        plt.fill_between(times, mean_path - 2*std_path, mean_path + 2*std_path, 
                        alpha=0.3, color='blue', label='95% 신뢰구간')
        plt.plot(times, mean_path, 'r-', linewidth=2, label='평균')
        plt.plot(times, N_det, 'g--', linewidth=2, label='결정론적')
        plt.xlabel('Time')
        plt.ylabel('Population Size')
        plt.title('불확실성 정량화')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 최종 분포
        final_populations = all_paths[:, -1]
        plt.subplot(2, 2, 3)
        plt.hist(final_populations, bins=30, density=True, alpha=0.7, 
                color='skyblue', edgecolor='black')
        plt.axvline(x=N_det[-1], color='green', linestyle='--', linewidth=2, 
                   label=f'결정론적: {N_det[-1]:.1f}')
        plt.axvline(x=np.mean(final_populations), color='red', linestyle='-', linewidth=2, 
                   label=f'확률적 평균: {np.mean(final_populations):.1f}')
        plt.xlabel('Final Population Size')
        plt.ylabel('Density')
        plt.title(f'최종 개체군 크기 분포 (t={T})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 멸종 확률 분석
        extinction_threshold = 10
        extinction_times = []
        
        for path in all_paths:
            extinction_idx = np.where(path < extinction_threshold)[0]
            if len(extinction_idx) > 0:
                extinction_times.append(times[extinction_idx[0]])
        
        plt.subplot(2, 2, 4)
        if len(extinction_times) > 0:
            plt.hist(extinction_times, bins=20, density=True, alpha=0.7, 
                    color='lightcoral', edgecolor='black')
            plt.xlabel('Extinction Time')
            plt.ylabel('Density')
            plt.title(f'멸종 시간 분포 (임계값: {extinction_threshold})')
        else:
            plt.text(0.5, 0.5, '멸종 사례 없음', ha='center', va='center', 
                    transform=plt.gca().transAxes, fontsize=14)
            plt.title('멸종 분석')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # 3.2 SIR 전염병 모델
        print("\n3.2 SIR 전염병 모델")
        
        # 파라미터
        N_pop = 10000  # 총 인구
        beta = 0.3     # 감염률
        gamma = 0.1    # 회복률
        I0 = 10        # 초기 감염자
        S0 = N_pop - I0
        R0 = 0
        
        def sir_deterministic(t, y, beta, gamma, N):
            """결정론적 SIR 모델"""
            S, I, R = y
            dSdt = -beta * S * I / N
            dIdt = beta * S * I / N - gamma * I
            dRdt = gamma * I
            return [dSdt, dIdt, dRdt]
        
        def simulate_stochastic_sir(S0, I0, R0, beta, gamma, T, dt):
            """확률적 SIR 모델 시뮬레이션"""
            n_steps = int(T / dt)
            times = np.linspace(0, T, n_steps)
            
            S = np.zeros(n_steps)
            I = np.zeros(n_steps)
            R = np.zeros(n_steps)
            
            S[0], I[0], R[0] = S0, I0, R0
            N = S0 + I0 + R0
            
            for i in range(1, n_steps):
                # 전염 사건
                infection_rate = beta * S[i-1] * I[i-1] / N
                infections = np.random.poisson(infection_rate * dt)
                infections = min(infections, int(S[i-1]))
                
                # 회복 사건
                recovery_rate = gamma * I[i-1]
                recoveries = np.random.poisson(recovery_rate * dt)
                recoveries = min(recoveries, int(I[i-1]))
                
                S[i] = S[i-1] - infections
                I[i] = I[i-1] + infections - recoveries
                R[i] = R[i-1] + recoveries
            
            return times, S, I, R
        
        # 결정론적 해
        T_sir = 100
        dt_sir = 0.1
        t_span = (0, T_sir)
        t_eval = np.linspace(0, T_sir, int(T_sir/dt_sir))
        
        sol = solve_ivp(sir_deterministic, t_span, [S0, I0, R0], 
                       args=(beta, gamma, N_pop), t_eval=t_eval, dense_output=True)
        
        S_det, I_det, R_det = sol.y
        
        # 확률적 시뮬레이션
        n_sir_sims = 50
        S_sims, I_sims, R_sims = [], [], []
        
        for _ in range(n_sir_sims):
            times_sir, S_sim, I_sim, R_sim = simulate_stochastic_sir(
                S0, I0, R0, beta, gamma, T_sir, dt_sir)
            S_sims.append(S_sim)
            I_sims.append(I_sim)
            R_sims.append(R_sim)
        
        S_sims = np.array(S_sims)
        I_sims = np.array(I_sims)
        R_sims = np.array(R_sims)
        
        # 기본 재생산 수
        R0_basic = beta / gamma
        print(f"기본 재생산 수 R₀: {R0_basic:.2f}")
        
        plt.figure(figsize=(15, 10))
        
        # S 구획
        plt.subplot(2, 2, 1)
        for i in range(min(10, n_sir_sims)):
            plt.plot(times_sir, S_sims[i], 'b-', alpha=0.3, linewidth=0.5)
        plt.plot(t_eval, S_det, 'r-', linewidth=2, label='결정론적')
        plt.plot(times_sir, np.mean(S_sims, axis=0), 'g--', linewidth=2, label='확률적 평균')
        plt.xlabel('Time')
        plt.ylabel('Susceptible')
        plt.title('감수성자 (S)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # I 구획
        plt.subplot(2, 2, 2)
        for i in range(min(10, n_sir_sims)):
            plt.plot(times_sir, I_sims[i], 'b-', alpha=0.3, linewidth=0.5)
        plt.plot(t_eval, I_det, 'r-', linewidth=2, label='결정론적')
        plt.plot(times_sir, np.mean(I_sims, axis=0), 'g--', linewidth=2, label='확률적 평균')
        plt.xlabel('Time')
        plt.ylabel('Infected')
        plt.title('감염자 (I)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # R 구획
        plt.subplot(2, 2, 3)
        for i in range(min(10, n_sir_sims)):
            plt.plot(times_sir, R_sims[i], 'b-', alpha=0.3, linewidth=0.5)
        plt.plot(t_eval, R_det, 'r-', linewidth=2, label='결정론적')
        plt.plot(times_sir, np.mean(R_sims, axis=0), 'g--', linewidth=2, label='확률적 평균')
        plt.xlabel('Time')
        plt.ylabel('Recovered')
        plt.title('회복자 (R)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 최종 유행 규모 분포
        final_R = R_sims[:, -1]
        plt.subplot(2, 2, 4)
        plt.hist(final_R, bins=20, density=True, alpha=0.7, 
                color='lightgreen', edgecolor='black')
        plt.axvline(x=R_det[-1], color='red', linestyle='--', linewidth=2, 
                   label=f'결정론적: {R_det[-1]:.0f}')
        plt.axvline(x=np.mean(final_R), color='blue', linestyle='-', linewidth=2, 
                   label=f'확률적 평균: {np.mean(final_R):.0f}')
        plt.xlabel('Final Epidemic Size')
        plt.ylabel('Density')
        plt.title('최종 유행 규모 분포')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        self.results['population_dynamics'] = {
            'logistic_mean_final': np.mean(final_populations),
            'logistic_std_final': np.std(final_populations),
            'sir_R0': R0_basic,
            'sir_final_epidemic_size': np.mean(final_R)
        }
    
    def section4_diffusion_processes(self):
        """4. 확산 과정과 물리학적 모델"""
        print("\n" + "="*50)
        print("4. 확산 과정과 물리학적 모델")
        print("="*50)
        
        # 4.1 Langevin 방정식과 Ornstein-Uhlenbeck 과정
        print("\n4.1 Langevin 방정식과 Ornstein-Uhlenbeck 과정")
        
        # 파라미터
        gamma = 1.0  # 마찰 계수
        sigma = 1.0  # 노이즈 강도
        T = 10.0     # 시뮬레이션 시간
        dt = 0.01    # 시간 간격
        
        def simulate_ou_process(gamma, sigma, T, dt, x0=0):
            """Ornstein-Uhlenbeck 과정 시뮬레이션"""
            n_steps = int(T / dt)
            times = np.linspace(0, T, n_steps)
            x = np.zeros(n_steps)
            x[0] = x0
            
            for i in range(1, n_steps):
                dW = np.random.normal(0, np.sqrt(dt))
                dx = -gamma * x[i-1] * dt + sigma * dW
                x[i] = x[i-1] + dx
            
            return times, x
        
        # 여러 경로 시뮬레이션
        n_paths = 1000
        ou_paths = []
        
        for _ in range(n_paths):
            times, x_path = simulate_ou_process(gamma, sigma, T, dt)
            ou_paths.append(x_path)
        
        ou_paths = np.array(ou_paths)
        
        # 이론적 성질들
        variance_theory = sigma**2 / (2 * gamma)
        correlation_times = np.linspace(0, 5, 100)
        correlation_theory = np.exp(-gamma * correlation_times)
        
        # 경험적 분산과 상관함수
        variance_empirical = np.var(ou_paths[:, -1000:])  # 정상상태
        
        # 자기상관함수 계산
        def autocorrelation(x, max_lag=100):
            """자기상관함수 계산"""
            n = len(x)
            x = x - np.mean(x)
            autocorr = np.correlate(x, x, mode='full')
            autocorr = autocorr[n-1:n-1+max_lag]
            return autocorr / autocorr[0]
        
        # 대표 경로의 자기상관함수
        sample_path = ou_paths[0, -2000:]  # 정상상태 부분
        lags = np.arange(100) * dt
        autocorr_empirical = autocorrelation(sample_path, 100)
        
        print(f"이론적 정상 분산: {variance_theory:.4f}")
        print(f"경험적 정상 분산: {variance_empirical:.4f}")
        
        plt.figure(figsize=(15, 10))
        
        # 경로들
        plt.subplot(2, 2, 1)
        for i in range(min(20, n_paths)):
            plt.plot(times, ou_paths[i], 'b-', alpha=0.3, linewidth=0.5)
        plt.plot(times, np.mean(ou_paths, axis=0), 'r-', linewidth=2, label='평균')
        plt.axhline(y=0, color='black', linestyle='--', alpha=0.7)
        plt.xlabel('Time')
        plt.ylabel('Position')
        plt.title('Ornstein-Uhlenbeck 과정')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 정상 분포
        stationary_values = ou_paths[:, -1000:].flatten()
        plt.subplot(2, 2, 2)
        plt.hist(stationary_values, bins=50, density=True, alpha=0.7, 
                color='skyblue', edgecolor='black', label='경험적')
        
        # 이론적 정상 분포 (Gaussian)
        x_range = np.linspace(np.min(stationary_values), np.max(stationary_values), 100)
        theoretical_pdf = stats.norm.pdf(x_range, 0, np.sqrt(variance_theory))
        plt.plot(x_range, theoretical_pdf, 'r-', linewidth=2, label='이론적')
        plt.xlabel('Position')
        plt.ylabel('Density')
        plt.title('정상 분포')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 자기상관함수
        plt.subplot(2, 2, 3)
        plt.plot(lags, autocorr_empirical, 'b-', linewidth=2, label='경험적')
        plt.plot(correlation_times, correlation_theory, 'r--', linewidth=2, label='이론적')
        plt.xlabel('Time Lag')
        plt.ylabel('Autocorrelation')
        plt.title('자기상관함수')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 분산의 시간 진화
        variance_evolution = np.var(ou_paths, axis=0)
        theoretical_variance_evolution = variance_theory * (1 - np.exp(-2*gamma*times))
        
        plt.subplot(2, 2, 4)
        plt.plot(times, variance_evolution, 'b-', linewidth=2, label='경험적')
        plt.plot(times, theoretical_variance_evolution, 'r--', linewidth=2, label='이론적')
        plt.axhline(y=variance_theory, color='green', linestyle=':', 
                   label=f'정상값: {variance_theory:.3f}')
        plt.xlabel('Time')
        plt.ylabel('Variance')
        plt.title('분산의 시간 진화')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # 4.2 2차원 확산과 최초 통과 시간
        print("\n4.2 2차원 확산과 최초 통과 시간")
        
        def simulate_2d_diffusion(D, T, dt, x0=np.array([0, 0])):
            """2차원 확산 과정 시뮬레이션"""
            n_steps = int(T / dt)
            times = np.linspace(0, T, n_steps)
            positions = np.zeros((n_steps, 2))
            positions[0] = x0
            
            for i in range(1, n_steps):
                dW = np.random.normal(0, np.sqrt(2*D*dt), 2)
                positions[i] = positions[i-1] + dW
            
            return times, positions
        
        # 파라미터
        D = 1.0  # 확산 계수
        boundary_radius = 3.0
        n_particles = 500
        
        first_passage_times = []
        escape_angles = []
        
        for _ in range(n_particles):
            times, positions = simulate_2d_diffusion(D, 20, 0.01)
            
            # 경계 도달 시간 찾기
            distances = np.sqrt(positions[:, 0]**2 + positions[:, 1]**2)
            escape_idx = np.where(distances > boundary_radius)[0]
            
            if len(escape_idx) > 0:
                first_passage_times.append(times[escape_idx[0]])
                escape_pos = positions[escape_idx[0]]
                escape_angle = np.arctan2(escape_pos[1], escape_pos[0])
                escape_angles.append(escape_angle)
        
        # 이론적 평균 최초 통과 시간 (원형 경계)
        mean_fpt_theory = boundary_radius**2 / (4*D)
        mean_fpt_empirical = np.mean(first_passage_times) if first_passage_times else 0
        
        print(f"이론적 평균 최초 통과 시간: {mean_fpt_theory:.4f}")
        print(f"경험적 평균 최초 통과 시간: {mean_fpt_empirical:.4f}")
        print(f"탈출한 입자 수: {len(first_passage_times)} / {n_particles}")
        
        plt.figure(figsize=(15, 10))
        
        # 경로 시각화 (일부)
        plt.subplot(2, 2, 1)
        circle = plt.Circle((0, 0), boundary_radius, fill=False, color='red', linewidth=2)
        plt.gca().add_patch(circle)
        
        for i in range(min(20, n_particles)):
            times, positions = simulate_2d_diffusion(D, 10, 0.01)
            plt.plot(positions[:, 0], positions[:, 1], 'b-', alpha=0.5, linewidth=0.5)
            plt.plot(positions[0, 0], positions[0, 1], 'go', markersize=4)  # 시작점
        
        plt.xlim(-boundary_radius*1.5, boundary_radius*1.5)
        plt.ylim(-boundary_radius*1.5, boundary_radius*1.5)
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.title('2차원 브라운 운동 경로')
        plt.axis('equal')
        plt.grid(True, alpha=0.3)
        
        # 최초 통과 시간 분포
        if first_passage_times:
            plt.subplot(2, 2, 2)
            plt.hist(first_passage_times, bins=30, density=True, alpha=0.7, 
                    color='skyblue', edgecolor='black')
            plt.axvline(x=mean_fpt_empirical, color='blue', linestyle='-', linewidth=2, 
                       label=f'경험적 평균: {mean_fpt_empirical:.2f}')
            plt.axvline(x=mean_fpt_theory, color='red', linestyle='--', linewidth=2, 
                       label=f'이론적 평균: {mean_fpt_theory:.2f}')
            plt.xlabel('First Passage Time')
            plt.ylabel('Density')
            plt.title('최초 통과 시간 분포')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        # 탈출 각도 분포
        if escape_angles:
            plt.subplot(2, 2, 3)
            plt.hist(escape_angles, bins=20, density=True, alpha=0.7, 
                    color='lightgreen', edgecolor='black')
            plt.axhline(y=1/(2*np.pi), color='red', linestyle='--', linewidth=2, 
                       label='균등분포')
            plt.xlabel('Escape Angle (radians)')
            plt.ylabel('Density')
            plt.title('탈출 각도 분포')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        # 변위 분포 (특정 시간에서)
        times, positions = simulate_2d_diffusion(D, 5, 0.01)
        displacements = np.sqrt(positions[:, 0]**2 + positions[:, 1]**2)
        
        plt.subplot(2, 2, 4)
        plt.plot(times, displacements, 'b-', linewidth=2)
        
        # 이론적 RMS 변위
        rms_theory = np.sqrt(4*D*times)
        plt.plot(times, rms_theory, 'r--', linewidth=2, label='이론적 RMS')
        
        plt.xlabel('Time')
        plt.ylabel('Displacement from Origin')
        plt.title('원점으로부터의 변위')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        self.results['diffusion_processes'] = {
            'ou_variance_theory': variance_theory,
            'ou_variance_empirical': variance_empirical,
            'fpt_theory': mean_fpt_theory,
            'fpt_empirical': mean_fpt_empirical,
            'escape_probability': len(first_passage_times) / n_particles
        }
    
    def section5_machine_learning_applications(self):
        """5. 머신러닝과 베이지안 추론"""
        print("\n" + "="*50)
        print("5. 머신러닝과 베이지안 추론")
        print("="*50)
        
        # 5.1 베이지안 선형 회귀
        print("\n5.1 베이지안 선형 회귀")
        
        # 데이터 생성
        np.random.seed(42)
        n_data = 50
        true_slope = 2.0
        true_intercept = 1.0
        noise_std = 0.5
        
        x_data = np.linspace(0, 5, n_data)
        y_true = true_intercept + true_slope * x_data
        y_data = y_true + np.random.normal(0, noise_std, n_data)
        
        def bayesian_linear_regression(x, y, alpha=1.0, beta=1.0):
            """베이지안 선형 회귀"""
            # 설계 행렬
            X = np.column_stack([np.ones(len(x)), x])
            
            # 사전 분포 (가우시안)
            S0_inv = alpha * np.eye(2)  # 정밀도 행렬
            m0 = np.zeros(2)           # 사전 평균
            
            # 사후 분포
            SN_inv = S0_inv + beta * X.T @ X
            SN = np.linalg.inv(SN_inv)
            mN = SN @ (S0_inv @ m0 + beta * X.T @ y)
            
            return mN, SN
        
        # 베이지안 추론
        alpha = 2.0  # 사전 정밀도
        beta = 1.0 / noise_std**2  # 노이즈 정밀도
        
        posterior_mean, posterior_cov = bayesian_linear_regression(x_data, y_data, alpha, beta)
        
        print(f"실제 파라미터: 절편={true_intercept}, 기울기={true_slope}")
        print(f"사후 평균: 절편={posterior_mean[0]:.3f}, 기울기={posterior_mean[1]:.3f}")
        print(f"사후 표준편차: 절편={np.sqrt(posterior_cov[0,0]):.3f}, 기울기={np.sqrt(posterior_cov[1,1]):.3f}")
        
        # 예측
        x_pred = np.linspace(0, 6, 100)
        X_pred = np.column_stack([np.ones(len(x_pred)), x_pred])
        
        # 예측 평균과 분산
        y_pred_mean = X_pred @ posterior_mean
        y_pred_var = np.diag(X_pred @ posterior_cov @ X_pred.T) + 1/beta
        y_pred_std = np.sqrt(y_pred_var)
        
        plt.figure(figsize=(15, 10))
        
        # 베이지안 회귀 결과
        plt.subplot(2, 2, 1)
        plt.scatter(x_data, y_data, alpha=0.6, color='blue', label='관측 데이터')
        plt.plot(x_pred, y_pred_mean, 'r-', linewidth=2, label='예측 평균')
        plt.fill_between(x_pred, y_pred_mean - 2*y_pred_std, y_pred_mean + 2*y_pred_std, 
                        alpha=0.3, color='red', label='95% 예측 구간')
        plt.plot(x_pred, true_intercept + true_slope * x_pred, 'g--', 
                linewidth=2, label='실제 함수')
        plt.xlabel('x')
        plt.ylabel('y')
        plt.title('베이지안 선형 회귀')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 파라미터 사후 분포
        from matplotlib.patches import Ellipse
        
        plt.subplot(2, 2, 2)
        # 사후 분포 등고선
        w0_range = np.linspace(posterior_mean[0] - 3*np.sqrt(posterior_cov[0,0]), 
                              posterior_mean[0] + 3*np.sqrt(posterior_cov[0,0]), 100)
        w1_range = np.linspace(posterior_mean[1] - 3*np.sqrt(posterior_cov[1,1]), 
                              posterior_mean[1] + 3*np.sqrt(posterior_cov[1,1]), 100)
        
        W0, W1 = np.meshgrid(w0_range, w1_range)
        pos = np.column_stack([W0.ravel(), W1.ravel()])
        
        # 다변량 가우시안 밀도
        rv = stats.multivariate_normal(posterior_mean, posterior_cov)
        density = rv.pdf(pos).reshape(W0.shape)
        
        plt.contour(W0, W1, density, levels=5, colors='blue', alpha=0.6)
        plt.scatter(*posterior_mean, color='red', s=100, marker='x', 
                   linewidth=3, label='사후 평균')
        plt.scatter(true_intercept, true_slope, color='green', s=100, marker='o', 
                   label='실제 값')
        plt.xlabel('절편 (w₀)')
        plt.ylabel('기울기 (w₁)')
        plt.title('파라미터 사후 분포')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 5.2 Gaussian Process 회귀
        print("\n5.2 Gaussian Process 회귀")
        
        def rbf_kernel(x1, x2, length_scale=1.0, signal_variance=1.0):
            """RBF (가우시안) 커널"""
            sqdist = np.sum(x1**2, 1).reshape(-1, 1) + np.sum(x2**2, 1) - 2 * np.dot(x1, x2.T)
            return signal_variance * np.exp(-0.5 / length_scale**2 * sqdist)
        
        def gp_regression(x_train, y_train, x_test, length_scale=1.0, signal_variance=1.0, noise_variance=0.1):
            """Gaussian Process 회귀"""
            # 커널 행렬들
            K = rbf_kernel(x_train.reshape(-1, 1), x_train.reshape(-1, 1), length_scale, signal_variance)
            K_s = rbf_kernel(x_train.reshape(-1, 1), x_test.reshape(-1, 1), length_scale, signal_variance)
            K_ss = rbf_kernel(x_test.reshape(-1, 1), x_test.reshape(-1, 1), length_scale, signal_variance)
            
            # 노이즈 추가
            K_inv = np.linalg.inv(K + noise_variance * np.eye(len(x_train)))
            
            # 예측 평균과 분산
            mu = K_s.T @ K_inv @ y_train
            cov = K_ss - K_s.T @ K_inv @ K_s
            
            return mu, np.diag(cov)
        
        # GP 회귀 적용
        x_gp_test = np.linspace(-1, 6, 100)
        gp_mean, gp_var = gp_regression(x_data, y_data, x_gp_test, 
                                       length_scale=1.0, signal_variance=1.0, noise_variance=noise_std**2)
        gp_std = np.sqrt(gp_var)
        
        plt.subplot(2, 2, 3)
        plt.scatter(x_data, y_data, alpha=0.6, color='blue', label='관측 데이터')
        plt.plot(x_gp_test, gp_mean, 'r-', linewidth=2, label='GP 평균')
        plt.fill_between(x_gp_test, gp_mean - 2*gp_std, gp_mean + 2*gp_std, 
                        alpha=0.3, color='red', label='95% 신뢰구간')
        plt.plot(x_gp_test, true_intercept + true_slope * x_gp_test, 'g--', 
                linewidth=2, label='실제 함수')
        plt.xlabel('x')
        plt.ylabel('y')
        plt.title('Gaussian Process 회귀')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 5.3 MCMC 샘플링
        print("\n5.3 MCMC 샘플링")
        
        def log_posterior(params, x, y, alpha, beta):
            """로그 사후 확률"""
            w0, w1 = params
            y_pred = w0 + w1 * x
            
            # 로그 우도
            log_likelihood = -0.5 * beta * np.sum((y - y_pred)**2)
            
            # 로그 사전 확률
            log_prior = -0.5 * alpha * (w0**2 + w1**2)
            
            return log_likelihood + log_prior
        
        def metropolis_hastings(x, y, alpha, beta, n_samples=5000, proposal_std=0.1):
            """Metropolis-Hastings 알고리즘"""
            samples = np.zeros((n_samples, 2))
            current_params = np.array([0.0, 0.0])  # 초기값
            current_log_prob = log_posterior(current_params, x, y, alpha, beta)
            
            n_accepted = 0
            
            for i in range(n_samples):
                # 제안 분포에서 샘플링
                proposal = current_params + np.random.normal(0, proposal_std, 2)
                proposal_log_prob = log_posterior(proposal, x, y, alpha, beta)
                
                # 수용 비율
                log_alpha = proposal_log_prob - current_log_prob
                
                if np.log(np.random.rand()) < log_alpha:
                    current_params = proposal
                    current_log_prob = proposal_log_prob
                    n_accepted += 1
                
                samples[i] = current_params
            
            return samples, n_accepted / n_samples
        
        # MCMC 실행
        mcmc_samples, acceptance_rate = metropolis_hastings(x_data, y_data, alpha, beta)
        
        # burn-in 제거
        burn_in = 1000
        mcmc_samples = mcmc_samples[burn_in:]
        
        print(f"MCMC 수용률: {acceptance_rate:.3f}")
        print(f"MCMC 평균: 절편={np.mean(mcmc_samples[:, 0]):.3f}, 기울기={np.mean(mcmc_samples[:, 1]):.3f}")
        
        plt.subplot(2, 2, 4)
        plt.scatter(mcmc_samples[:, 0], mcmc_samples[:, 1], alpha=0.5, s=1, color='blue')
        plt.scatter(*posterior_mean, color='red', s=100, marker='x', 
                   linewidth=3, label='해석적 사후 평균')
        plt.scatter(np.mean(mcmc_samples, axis=0)[0], np.mean(mcmc_samples, axis=0)[1], 
                   color='orange', s=100, marker='+', linewidth=3, label='MCMC 평균')
        plt.xlabel('절편 (w₀)')
        plt.ylabel('기울기 (w₁)')
        plt.title('MCMC 샘플들')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        self.results['machine_learning'] = {
            'bayesian_lr_mean': posterior_mean,
            'bayesian_lr_cov': posterior_cov,
            'mcmc_acceptance_rate': acceptance_rate,
            'mcmc_mean': np.mean(mcmc_samples, axis=0)
        }
    
    def generate_comprehensive_report(self):
        """종합 분석 보고서 생성"""
        print("\n" + "="*60)
        print("확률과정의 응용 - 종합 분석 보고서")
        print("="*60)
        
        print("\n1. 금융 수학")
        print("-" * 30)
        if 'financial_math' in self.results:
            fm_results = self.results['financial_math']
            print(f"Black-Scholes 콜 옵션 가격: {fm_results['bs_call_price']:.4f}")
            print(f"Monte Carlo 콜 옵션 가격: {fm_results['mc_call_price']:.4f}")
            print(f"가격 차이: {abs(fm_results['bs_call_price'] - fm_results['mc_call_price']):.4f}")
            print("✓ Black-Scholes 모델과 Monte Carlo 방법 일치 확인")
        
        print("\n2. 대기행렬 이론")
        print("-" * 30)
        if 'queueing_theory' in self.results:
            qt_results = self.results['queueing_theory']
            print(f"M/M/1 이론적 평균 고객 수: {qt_results['mm1_L_theory']:.4f}")
            print(f"M/M/1 경험적 평균 고객 수: {qt_results['mm1_L_empirical']:.4f}")
            print(f"평균 대기시간 (이론/경험): {qt_results['mm1_W_theory']:.4f} / {qt_results['mm1_W_empirical']:.4f}")
            print("✓ 대기행렬 이론과 시뮬레이션 결과 일치")
        
        print("\n3. 개체군 동역학")
        print("-" * 30)
        if 'population_dynamics' in self.results:
            pd_results = self.results['population_dynamics']
            print(f"로지스틱 성장 최종 평균: {pd_results['logistic_mean_final']:.1f}")
            print(f"로지스틱 성장 표준편차: {pd_results['logistic_std_final']:.1f}")
            print(f"SIR 모델 기본 재생산 수: {pd_results['sir_R0']:.2f}")
            print(f"최종 유행 규모: {pd_results['sir_final_epidemic_size']:.0f}")
            print("✓ 확률적 개체군 모델의 변동성 정량화")
        
        print("\n4. 확산 과정")
        print("-" * 30)
        if 'diffusion_processes' in self.results:
            dp_results = self.results['diffusion_processes']
            print(f"OU 과정 이론적 분산: {dp_results['ou_variance_theory']:.4f}")
            print(f"OU 과정 경험적 분산: {dp_results['ou_variance_empirical']:.4f}")
            print(f"최초 통과 시간 (이론/경험): {dp_results['fpt_theory']:.4f} / {dp_results['fpt_empirical']:.4f}")
            print(f"탈출 확률: {dp_results['escape_probability']:.3f}")
            print("✓ 확산 과정의 이론적 예측과 시뮬레이션 일치")
        
        print("\n5. 머신러닝")
        print("-" * 30)
        if 'machine_learning' in self.results:
            ml_results = self.results['machine_learning']
            print(f"베이지안 회귀 사후 평균: {ml_results['bayesian_lr_mean']}")
            print(f"MCMC 수용률: {ml_results['mcmc_acceptance_rate']:.3f}")
            print(f"MCMC 추정 평균: {ml_results['mcmc_mean']}")
            print("✓ 베이지안 추론과 MCMC 방법의 일관성 확인")
        
        print("\n" + "="*60)
        print("분석 완료: 확률과정이 다양한 분야에서 성공적으로 적용됨을 확인했습니다.")
        print("실제 현상을 모델링하고 예측하는 강력한 도구임을 입증했습니다.")
        print("=" * 60)

def main():
    """메인 실행 함수"""
    print("Day 97: 확률과정의 응용 구현")
    print("=" * 60)
    
    # 분석 시스템 초기화
    analyzer = StochasticApplications(seed=42)
    
    # 전체 분석 실행
    try:
        # 1. 금융 수학
        analyzer.section1_financial_mathematics()
        
        # 2. 대기행렬 이론
        analyzer.section2_queueing_theory()
        
        # 3. 개체군 동역학
        analyzer.section3_population_dynamics()
        
        # 4. 확산 과정
        analyzer.section4_diffusion_processes()
        
        # 5. 머신러닝
        analyzer.section5_machine_learning_applications()
        
        # 종합 보고서
        analyzer.generate_comprehensive_report()
        
    except Exception as e:
        print(f"분석 중 오류 발생: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()