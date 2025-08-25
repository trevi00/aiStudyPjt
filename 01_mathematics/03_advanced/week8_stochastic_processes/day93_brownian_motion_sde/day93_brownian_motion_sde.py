"""
Day 93: 브라운 운동과 확률 미분방정식
브라운 운동의 성질, SDE 시뮬레이션, Itô 공식, 금융 응용
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import minimize
import seaborn as sns
from typing import Callable, Tuple
import warnings
warnings.filterwarnings('ignore')

class BrownianMotionSDE:
    """브라운 운동과 SDE 분석 클래스"""
    
    def __init__(self):
        """초기화"""
        self.results = {}
        print("=== Day 93: 브라운 운동과 확률 미분방정식 ===")
        print("브라운 운동의 성질과 SDE 시뮬레이션")
        print("-" * 50)
    
    # 1. 브라운 운동의 기본 성질
    def brownian_motion_properties(self):
        """브라운 운동의 기본 성질 분석"""
        print("\n1. 브라운 운동의 기본 성질")
        print("-" * 40)
        
        # 브라운 운동 시뮬레이션
        T = 1.0  # 최종 시간
        n_steps = 1000
        dt = T / n_steps
        t = np.linspace(0, T, n_steps + 1)
        
        # 여러 경로 생성
        n_paths = 5
        paths = np.zeros((n_paths, n_steps + 1))
        
        print(f"시뮬레이션 설정:")
        print(f"  시간 구간: [0, {T}]")
        print(f"  시간 단계: {n_steps}")
        print(f"  dt = {dt:.4f}")
        print(f"  경로 수: {n_paths}")
        
        for i in range(n_paths):
            # 독립 증분 생성
            dB = np.random.normal(0, np.sqrt(dt), n_steps)
            # 누적합으로 브라운 운동 구성
            paths[i, 1:] = np.cumsum(dB)
        
        # 기본 통계 분석
        print(f"\n기본 통계 (t = {T}):")
        final_values = paths[:, -1]
        print(f"  평균: {np.mean(final_values):.4f} (이론값: 0)")
        print(f"  분산: {np.var(final_values):.4f} (이론값: {T})")
        print(f"  표준편차: {np.std(final_values):.4f} (이론값: {np.sqrt(T):.4f})")
        
        # 경로의 성질 분석
        print(f"\n경로 성질 분석:")
        
        # 1) 연속성 (거의 확실히 연속)
        print("1) 연속성: 거의 확실히 연속 (구성에 의해 보장)")
        
        # 2) 어디서도 미분가능하지 않음 (근사적 확인)
        # 유한차분으로 근사 미분 계산
        for i in range(min(3, n_paths)):
            finite_diff = np.diff(paths[i]) / dt
            print(f"경로 {i+1}: 평균 절대 기울기 = {np.mean(np.abs(finite_diff)):.2f}")
        
        # 3) 이차 변분 = t
        print(f"\n3) 이차 변분 분석:")
        for i in range(min(3, n_paths)):
            increments = np.diff(paths[i])
            quadratic_variation = np.sum(increments**2)
            print(f"경로 {i+1}: 이차변분 = {quadratic_variation:.4f} (이론값: {T})")
        
        # 4) 자기유사성 검증
        print(f"\n4) 자기유사성 검증:")
        # B(ct)/√c 와 B(t)의 분포 비교
        c = 4.0
        scaled_path = paths[0, ::4] / np.sqrt(c)  # 4배 시간 스케일링
        original_path = paths[1, :len(scaled_path)]
        
        # Kolmogorov-Smirnov 검정
        ks_stat, p_value = stats.ks_2samp(scaled_path[1:], original_path[1:])
        print(f"  스케일링된 경로 vs 원래 경로")
        print(f"  KS 통계량: {ks_stat:.4f}")
        print(f"  p-값: {p_value:.4f} (>0.05이면 같은 분포)")
        
        # 5) 공분산 함수 확인
        print(f"\n5) 공분산 함수 확인:")
        # Cov(B(s), B(t)) = min(s, t)
        s_times = [0.25, 0.5, 0.75]
        t_times = [0.5, 0.75, 1.0]
        
        # 많은 경로로 공분산 추정
        n_large = 1000
        large_paths = np.zeros((n_large, n_steps + 1))
        
        for i in range(n_large):
            dB = np.random.normal(0, np.sqrt(dt), n_steps)
            large_paths[i, 1:] = np.cumsum(dB)
        
        print("  s      t      이론값   추정값")
        print("-" * 35)
        for s, t_val in zip(s_times, t_times):
            s_idx = int(s / dt)
            t_idx = int(t_val / dt)
            
            theoretical_cov = min(s, t_val)
            estimated_cov = np.cov(large_paths[:, s_idx], large_paths[:, t_idx])[0, 1]
            
            print(f"{s:5.2f}  {t_val:5.2f}  {theoretical_cov:7.4f}  {estimated_cov:7.4f}")
        
        self.results['brownian_properties'] = {
            'time_grid': t,
            'sample_paths': paths,
            'large_sample_paths': large_paths[:10],  # 처음 10개만 저장
            'final_statistics': {
                'mean': np.mean(final_values),
                'variance': np.var(final_values),
                'std': np.std(final_values)
            },
            'self_similarity_test': {
                'ks_statistic': ks_stat,
                'p_value': p_value
            }
        }
        
        return t, paths, large_paths
    
    # 2. SDE 수치해법 - Euler-Maruyama
    def euler_maruyama_method(self):
        """Euler-Maruyama 방법으로 SDE 해법"""
        print("\n2. SDE 수치해법 - Euler-Maruyama")
        print("-" * 40)
        
        # 예제 1: Ornstein-Uhlenbeck 과정
        # dX = -a*X*dt + sigma*dB
        print("예제 1: Ornstein-Uhlenbeck 과정")
        print("dX = -aX dt + σ dB")
        
        # 매개변수
        a = 2.0      # 회귀 속도
        sigma = 0.5  # 확산 계수
        X0 = 1.0     # 초기값
        T = 2.0      # 최종 시간
        
        print(f"매개변수: a={a}, σ={sigma}, X₀={X0}, T={T}")
        
        # 수치해 (Euler-Maruyama)
        def ou_drift(t, x):
            return -a * x
        
        def ou_diffusion(t, x):
            return sigma
        
        def euler_maruyama_solve(drift_func, diffusion_func, X0, T, n_steps, n_paths=1):
            """Euler-Maruyama 방법"""
            dt = T / n_steps
            t = np.linspace(0, T, n_steps + 1)
            
            if n_paths == 1:
                X = np.zeros(n_steps + 1)
                X[0] = X0
                
                for i in range(n_steps):
                    dW = np.random.normal(0, np.sqrt(dt))
                    X[i+1] = (X[i] + 
                             drift_func(t[i], X[i]) * dt + 
                             diffusion_func(t[i], X[i]) * dW)
                
                return t, X
            else:
                X = np.zeros((n_paths, n_steps + 1))
                X[:, 0] = X0
                
                for i in range(n_steps):
                    dW = np.random.normal(0, np.sqrt(dt), n_paths)
                    X[:, i+1] = (X[:, i] + 
                                drift_func(t[i], X[:, i]) * dt + 
                                diffusion_func(t[i], X[:, i]) * dW)
                
                return t, X
        
        # 다양한 시간 단계로 수렴성 확인
        step_sizes = [100, 500, 1000, 2000]
        
        print(f"\n수렴성 분석:")
        print("Steps   수치해(T)   이론해(T)   오차")
        print("-" * 40)
        
        # 이론해: X(t) = X₀*exp(-at) + σ*∫₀ᵗ exp(-a(t-s)) dB(s)
        # E[X(T)] = X₀*exp(-aT), Var[X(T)] = σ²/(2a)*(1-exp(-2aT))
        theoretical_mean = X0 * np.exp(-a * T)
        theoretical_var = (sigma**2) / (2*a) * (1 - np.exp(-2*a*T))
        
        convergence_results = {}
        
        for n_steps in step_sizes:
            # 여러 경로로 평균 계산
            n_mc = 1000
            final_values = []
            
            for _ in range(n_mc):
                _, X_path = euler_maruyama_solve(ou_drift, ou_diffusion, X0, T, n_steps)
                final_values.append(X_path[-1])
            
            numerical_mean = np.mean(final_values)
            numerical_var = np.var(final_values)
            error = abs(numerical_mean - theoretical_mean)
            
            print(f"{n_steps:4d}   {numerical_mean:8.4f}   {theoretical_mean:8.4f}   {error:.6f}")
            
            convergence_results[n_steps] = {
                'numerical_mean': numerical_mean,
                'numerical_var': numerical_var,
                'error_mean': error,
                'error_var': abs(numerical_var - theoretical_var)
            }
        
        # 예제 2: 기하 브라운 운동 (Black-Scholes)
        print(f"\n예제 2: 기하 브라운 운동")
        print("dS = μS dt + σS dB")
        
        mu = 0.05    # 표류율
        sigma_geo = 0.2  # 변동성
        S0 = 100.0   # 초기 주가
        
        print(f"매개변수: μ={mu}, σ={sigma_geo}, S₀={S0}")
        
        def gbm_drift(t, s):
            return mu * s
        
        def gbm_diffusion(t, s):
            return sigma_geo * s
        
        # 수치해
        t_gbm, S_paths = euler_maruyama_solve(gbm_drift, gbm_diffusion, S0, T, 1000, n_paths=5)
        
        # 이론해: S(t) = S₀ * exp((μ - σ²/2)t + σB(t))
        # 로그 수익률의 분포
        log_returns_numerical = np.log(S_paths[:, -1] / S0)
        theoretical_mean_log = (mu - 0.5 * sigma_geo**2) * T
        theoretical_var_log = sigma_geo**2 * T
        
        print(f"로그 수익률 분석 (t = {T}):")
        print(f"  이론 평균: {theoretical_mean_log:.4f}")
        print(f"  수치 평균: {np.mean(log_returns_numerical):.4f}")
        print(f"  이론 분산: {theoretical_var_log:.4f}")
        print(f"  수치 분산: {np.var(log_returns_numerical):.4f}")
        
        # 예제 3: CIR 과정 (이자율 모델)
        print(f"\n예제 3: CIR 과정 (Cox-Ingersoll-Ross)")
        print("dr = a(b - r) dt + σ√r dB")
        
        a_cir = 3.0    # 회귀 속도
        b_cir = 0.05   # 장기 평균
        sigma_cir = 0.2  # 변동성
        r0 = 0.03      # 초기 이자율
        
        print(f"매개변수: a={a_cir}, b={b_cir}, σ={sigma_cir}, r₀={r0}")
        
        def cir_drift(t, r):
            return a_cir * (b_cir - r)
        
        def cir_diffusion(t, r):
            return sigma_cir * np.sqrt(np.maximum(r, 0))  # 음수 방지
        
        # CIR 과정은 특별한 처리 필요 (Feller 조건)
        feller_condition = 2 * a_cir * b_cir >= sigma_cir**2
        print(f"Feller 조건 (2ab ≥ σ²): {feller_condition}")
        
        if feller_condition:
            print("Feller 조건 만족: 0에 도달하지 않음")
        else:
            print("Feller 조건 불만족: 0에 도달 가능")
        
        # CIR 시뮬레이션 (절단 방법)
        def euler_maruyama_cir(n_steps, n_paths=1):
            dt = T / n_steps
            t = np.linspace(0, T, n_steps + 1)
            
            if n_paths == 1:
                r = np.zeros(n_steps + 1)
                r[0] = r0
                
                for i in range(n_steps):
                    dW = np.random.normal(0, np.sqrt(dt))
                    r[i+1] = (r[i] + 
                             a_cir * (b_cir - r[i]) * dt + 
                             sigma_cir * np.sqrt(max(r[i], 0)) * dW)
                    r[i+1] = max(r[i+1], 0)  # 음수 절단
                
                return t, r
            else:
                r = np.zeros((n_paths, n_steps + 1))
                r[:, 0] = r0
                
                for i in range(n_steps):
                    dW = np.random.normal(0, np.sqrt(dt), n_paths)
                    r[:, i+1] = (r[:, i] + 
                                a_cir * (b_cir - r[:, i]) * dt + 
                                sigma_cir * np.sqrt(np.maximum(r[:, i], 0)) * dW)
                    r[:, i+1] = np.maximum(r[:, i+1], 0)  # 음수 절단
                
                return t, r
        
        t_cir, r_paths = euler_maruyama_cir(1000, n_paths=5)
        
        # 평균 회귀 확인
        long_term_mean = np.mean(r_paths[:, -100:])  # 마지막 구간 평균
        print(f"장기 평균 확인:")
        print(f"  이론값: {b_cir:.4f}")
        print(f"  시뮬레이션: {long_term_mean:.4f}")
        
        self.results['sde_numerical'] = {
            'ou_process': {
                'parameters': (a, sigma, X0),
                'convergence_results': convergence_results,
                'theoretical_moments': (theoretical_mean, theoretical_var)
            },
            'geometric_brownian': {
                'parameters': (mu, sigma_geo, S0),
                'time_grid': t_gbm,
                'sample_paths': S_paths,
                'log_return_analysis': {
                    'theoretical_mean': theoretical_mean_log,
                    'numerical_mean': np.mean(log_returns_numerical),
                    'theoretical_var': theoretical_var_log,
                    'numerical_var': np.var(log_returns_numerical)
                }
            },
            'cir_process': {
                'parameters': (a_cir, b_cir, sigma_cir, r0),
                'feller_condition': feller_condition,
                'time_grid': t_cir,
                'sample_paths': r_paths,
                'long_term_mean': long_term_mean
            }
        }
        
        return convergence_results, S_paths, r_paths
    
    # 3. Itô 공식과 응용
    def ito_formula_applications(self):
        """Itô 공식의 응용 예제들"""
        print("\n3. Itô 공식과 응용")
        print("-" * 40)
        
        # 예제 1: 브라운 운동의 제곱
        print("예제 1: 브라운 운동의 제곱")
        print("Y(t) = B²(t)")
        
        T = 1.0
        n_steps = 1000
        dt = T / n_steps
        n_paths = 1000
        
        # 브라운 운동 시뮬레이션
        B_paths = np.zeros((n_paths, n_steps + 1))
        for i in range(n_paths):
            dB = np.random.normal(0, np.sqrt(dt), n_steps)
            B_paths[i, 1:] = np.cumsum(dB)
        
        # Y(t) = B²(t) 계산
        Y_paths = B_paths**2
        
        # Itô 공식에 의하면: dY = 2B dB + dt
        # 따라서 Y(t) = B²(t) = ∫₀ᵗ 2B(s) dB(s) + t
        
        print("Itô 공식: dY = 2B dB + dt")
        print("따라서 Y(t) = ∫₀ᵗ 2B(s) dB(s) + t")
        
        # 마르팅게일 부분: M(t) = B²(t) - t
        M_paths = Y_paths - np.arange(n_steps + 1) * dt
        
        # 마르팅게일 성질 확인 (기댓값이 0)
        final_M = M_paths[:, -1]
        print(f"\n마르팅게일 M(t) = B²(t) - t:")
        print(f"  E[M(T)] = {np.mean(final_M):.6f} (이론값: 0)")
        print(f"  Var[M(T)] = {np.var(final_M):.4f}")
        
        # 이론적 분산: Var[B²(T) - T] = 2T (T=1일 때 2)
        theoretical_var_M = 2 * T
        print(f"  이론적 분산: {theoretical_var_M:.4f}")
        
        # 예제 2: 기하 브라운 운동에 Itô 공식 적용
        print(f"\n예제 2: 기하 브라운 운동")
        print("S(t) = S₀ exp((μ - σ²/2)t + σB(t))")
        
        S0 = 100
        mu = 0.1
        sigma = 0.3
        
        # 직접 공식 사용
        S_direct = S0 * np.exp((mu - 0.5*sigma**2) * T + sigma * B_paths[:, -1])
        
        # SDE 형태: dS = μS dt + σS dB를 적분
        # 로그 변환: d(log S) = (μ - σ²/2)dt + σ dB
        
        S_sde = np.zeros((n_paths, n_steps + 1))
        S_sde[:, 0] = S0
        
        for i in range(n_steps):
            dB = B_paths[:, i+1] - B_paths[:, i]
            S_sde[:, i+1] = S_sde[:, i] * (1 + mu * dt + sigma * dB)
        
        print(f"최종값 비교 (T = {T}):")
        print(f"  직접 공식 평균: {np.mean(S_direct):.4f}")
        print(f"  SDE 적분 평균: {np.mean(S_sde[:, -1]):.4f}")
        print(f"  이론적 평균: {S0 * np.exp(mu * T):.4f}")
        
        # 오차 분석
        error = np.abs(S_direct - S_sde[:, -1])
        print(f"  평균 절대 오차: {np.mean(error):.4f}")
        
        # 예제 3: 베셀 과정
        print(f"\n예제 3: 베셀 과정")
        print("R(t) = |B(t)| (절댓값 브라운 운동)")
        
        R_paths = np.abs(B_paths)
        
        # Tanaka 공식에 의하면:
        # |B(t)| = ∫₀ᵗ sgn(B(s)) dB(s) + L(t)
        # 여기서 L(t)는 0에서의 국소시간
        
        # 근사적으로 sgn(B(s))를 계산하고 적분
        sign_integral = np.zeros((n_paths, n_steps + 1))
        for i in range(n_steps):
            dB = B_paths[:, i+1] - B_paths[:, i]
            sign_B = np.sign(B_paths[:, i])
            sign_B[sign_B == 0] = 0  # 0일 때는 0으로 설정
            sign_integral[:, i+1] = sign_integral[:, i] + sign_B * dB
        
        # 국소시간 근사: L(t) ≈ |B(t)| - ∫sgn(B(s))dB(s)
        local_time_approx = R_paths[:, -1] - sign_integral[:, -1]
        
        print(f"베셀 과정 분석 (T = {T}):")
        print(f"  평균 절댓값: {np.mean(R_paths[:, -1]):.4f}")
        print(f"  이론값 E[|B(T)|]: {np.sqrt(2*T/np.pi):.4f}")
        print(f"  국소시간 근사 평균: {np.mean(local_time_approx):.4f}")
        
        # 예제 4: 확률적 적분의 이차 변분
        print(f"\n예제 4: 확률적 적분의 이차 변분")
        
        # ∫₀ᵗ B(s) dB(s) = (B²(t) - t)/2
        stochastic_integral = (B_paths**2 - np.arange(n_steps + 1) * dt) / 2
        
        # 이차 변분 계산: [∫B dB, ∫B dB]_t = ∫B²(s) ds
        quadratic_variation_theory = np.zeros((n_paths, n_steps + 1))
        
        for i in range(1, n_steps + 1):
            # 사다리꼴 공식으로 ∫₀ᵗ B²(s) ds 근사
            B_squared_avg = (B_paths[:, i-1]**2 + B_paths[:, i]**2) / 2
            quadratic_variation_theory[:, i] = (quadratic_variation_theory[:, i-1] + 
                                               B_squared_avg * dt)
        
        print(f"확률적 적분 ∫₀ᵀ B(s) dB(s):")
        print(f"  평균: {np.mean(stochastic_integral[:, -1]):.6f} (이론값: 0)")
        print(f"  분산: {np.var(stochastic_integral[:, -1]):.4f}")
        print(f"  이차 변분 평균: {np.mean(quadratic_variation_theory[:, -1]):.4f}")
        
        self.results['ito_applications'] = {
            'squared_brownian': {
                'Y_paths': Y_paths[:5],  # 처음 5개 경로만 저장
                'martingale_paths': M_paths[:5],
                'martingale_mean': np.mean(final_M),
                'martingale_var': np.var(final_M),
                'theoretical_var': theoretical_var_M
            },
            'geometric_brownian': {
                'direct_formula': np.mean(S_direct),
                'sde_integration': np.mean(S_sde[:, -1]),
                'theoretical_mean': S0 * np.exp(mu * T),
                'mean_absolute_error': np.mean(error)
            },
            'bessel_process': {
                'mean_absolute_value': np.mean(R_paths[:, -1]),
                'theoretical_mean': np.sqrt(2*T/np.pi),
                'local_time_approx': np.mean(local_time_approx)
            },
            'stochastic_integral': {
                'integral_mean': np.mean(stochastic_integral[:, -1]),
                'integral_variance': np.var(stochastic_integral[:, -1]),
                'quadratic_variation_mean': np.mean(quadratic_variation_theory[:, -1])
            }
        }
        
        return B_paths, Y_paths, S_direct, R_paths
    
    # 4. Black-Scholes 모델과 옵션 가격 결정
    def black_scholes_option_pricing(self):
        """Black-Scholes 모델을 이용한 옵션 가격 결정"""
        print("\n4. Black-Scholes 옵션 가격 결정")
        print("-" * 40)
        
        # 매개변수 설정
        S0 = 100        # 현재 주가
        K = 105         # 행사가격
        T = 0.25        # 만기 (3개월)
        r = 0.05        # 무위험 이자율
        sigma = 0.2     # 변동성
        
        print(f"Black-Scholes 매개변수:")
        print(f"  현재 주가 S₀ = {S0}")
        print(f"  행사가격 K = {K}")
        print(f"  만기 T = {T} 년")
        print(f"  무위험 이자율 r = {r}")
        print(f"  변동성 σ = {sigma}")
        
        # Black-Scholes 공식
        def black_scholes_call(S, K, T, r, sigma):
            """콜옵션 가격 계산"""
            from scipy.stats import norm
            
            d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
            d2 = d1 - sigma*np.sqrt(T)
            
            call_price = S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
            return call_price, d1, d2
        
        def black_scholes_put(S, K, T, r, sigma):
            """풋옵션 가격 계산"""
            from scipy.stats import norm
            
            d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
            d2 = d1 - sigma*np.sqrt(T)
            
            put_price = K*np.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)
            return put_price, d1, d2
        
        # 이론적 옵션 가격
        call_price, d1, d2 = black_scholes_call(S0, K, T, r, sigma)
        put_price, _, _ = black_scholes_put(S0, K, T, r, sigma)
        
        print(f"\nBlack-Scholes 이론가격:")
        print(f"  d₁ = {d1:.4f}")
        print(f"  d₂ = {d2:.4f}")
        print(f"  콜옵션 가격: {call_price:.4f}")
        print(f"  풋옵션 가격: {put_price:.4f}")
        
        # Put-Call Parity 확인
        parity_check = call_price - put_price - (S0 - K*np.exp(-r*T))
        print(f"  Put-Call Parity 확인: {parity_check:.8f} (≈ 0)")
        
        # 몬테카를로 시뮬레이션으로 검증
        print(f"\n몬테카를로 시뮬레이션 검증:")
        
        n_simulations = 100000
        n_steps = 100
        dt = T / n_steps
        
        # 기하 브라운 운동으로 주가 경로 생성
        final_prices = np.zeros(n_simulations)
        
        for i in range(n_simulations):
            # 효율적 시뮬레이션: 직접 공식 사용
            Z = np.random.normal(0, 1)
            ST = S0 * np.exp((r - 0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
            final_prices[i] = ST
        
        # 페이오프 계산
        call_payoffs = np.maximum(final_prices - K, 0)
        put_payoffs = np.maximum(K - final_prices, 0)
        
        # 할인된 기댓값
        mc_call_price = np.exp(-r*T) * np.mean(call_payoffs)
        mc_put_price = np.exp(-r*T) * np.mean(put_payoffs)
        
        # 표준 오차
        call_se = np.exp(-r*T) * np.std(call_payoffs) / np.sqrt(n_simulations)
        put_se = np.exp(-r*T) * np.std(put_payoffs) / np.sqrt(n_simulations)
        
        print(f"  시뮬레이션 수: {n_simulations:,}")
        print(f"  콜옵션 MC 가격: {mc_call_price:.4f} ± {1.96*call_se:.4f}")
        print(f"  풋옵션 MC 가격: {mc_put_price:.4f} ± {1.96*put_se:.4f}")
        print(f"  콜옵션 오차: {abs(call_price - mc_call_price):.4f}")
        print(f"  풋옵션 오차: {abs(put_price - mc_put_price):.4f}")
        
        # 그리스 계산 (민감도 분석)
        print(f"\n그리스 (Greeks) 계산:")
        
        def calculate_greeks(S, K, T, r, sigma):
            """그리스 계산"""
            from scipy.stats import norm
            
            d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
            d2 = d1 - sigma*np.sqrt(T)
            
            # 델타 (Delta)
            call_delta = norm.cdf(d1)
            put_delta = call_delta - 1
            
            # 감마 (Gamma)
            gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
            
            # 세타 (Theta)
            call_theta = (-(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) 
                         - r * K * np.exp(-r*T) * norm.cdf(d2))
            put_theta = (-(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) 
                        + r * K * np.exp(-r*T) * norm.cdf(-d2))
            
            # 베가 (Vega)
            vega = S * norm.pdf(d1) * np.sqrt(T)
            
            # 로 (Rho)
            call_rho = K * T * np.exp(-r*T) * norm.cdf(d2)
            put_rho = -K * T * np.exp(-r*T) * norm.cdf(-d2)
            
            return {
                'call_delta': call_delta, 'put_delta': put_delta,
                'gamma': gamma, 'call_theta': call_theta, 'put_theta': put_theta,
                'vega': vega, 'call_rho': call_rho, 'put_rho': put_rho
            }
        
        greeks = calculate_greeks(S0, K, T, r, sigma)
        
        print("         콜옵션    풋옵션")
        print("-" * 25)
        print(f"델타:   {greeks['call_delta']:7.4f}  {greeks['put_delta']:7.4f}")
        print(f"감마:   {greeks['gamma']:7.4f}  {greeks['gamma']:7.4f}")
        print(f"세타:   {greeks['call_theta']:7.4f}  {greeks['put_theta']:7.4f}")
        print(f"베가:   {greeks['vega']:7.4f}  {greeks['vega']:7.4f}")
        print(f"로:     {greeks['call_rho']:7.4f}  {greeks['put_rho']:7.4f}")
        
        # 변동성 스마일 분석
        print(f"\n내재 변동성 분석 (간단한 예제):")
        
        # 서로 다른 행사가격에서 시장가격 시뮬레이션 (변동성 스마일)
        strikes = np.array([90, 95, 100, 105, 110, 115])
        market_prices = np.zeros(len(strikes))
        
        # 실제로는 시장에서 관찰되는 가격이지만, 여기서는 다른 변동성으로 시뮬레이션
        vol_smile = [0.25, 0.22, 0.20, 0.22, 0.25, 0.28]  # U자 형태
        
        for i, (strike, vol) in enumerate(zip(strikes, vol_smile)):
            market_prices[i], _, _ = black_scholes_call(S0, strike, T, r, vol)
        
        print("행사가격   시장가격   내재변동성")
        print("-" * 35)
        for i, strike in enumerate(strikes):
            print(f"{strike:6.0f}    {market_prices[i]:7.4f}     {vol_smile[i]:7.2%}")
        
        # 헤징 시뮬레이션 (델타 헤징)
        print(f"\n델타 헤징 시뮬레이션:")
        
        # 짧은 기간의 일일 헤징
        hedge_days = 10
        dt_hedge = T / hedge_days
        
        # 주가 경로 하나 생성
        np.random.seed(42)
        S_path = np.zeros(hedge_days + 1)
        S_path[0] = S0
        
        for i in range(hedge_days):
            dW = np.random.normal(0, np.sqrt(dt_hedge))
            S_path[i+1] = S_path[i] * np.exp((r - 0.5*sigma**2)*dt_hedge + sigma*dW)
        
        # 매일 델타 계산하고 헤징
        portfolio_value = np.zeros(hedge_days + 1)
        delta_hedge = np.zeros(hedge_days + 1)
        
        # 초기 포트폴리오: 숏 콜 + 델타 주식
        initial_call_price, _, _ = black_scholes_call(S_path[0], K, T, r, sigma)
        initial_delta = calculate_greeks(S_path[0], K, T, r, sigma)['call_delta']
        
        portfolio_value[0] = initial_call_price - initial_delta * S_path[0]
        delta_hedge[0] = initial_delta
        
        print(f"초기 포트폴리오 가치: {portfolio_value[0]:.4f}")
        print(f"초기 델타: {delta_hedge[0]:.4f}")
        
        for i in range(1, hedge_days + 1):
            time_to_expiry = T - i * dt_hedge
            
            if time_to_expiry > 0:
                current_call_price, _, _ = black_scholes_call(S_path[i], K, time_to_expiry, r, sigma)
                current_delta = calculate_greeks(S_path[i], K, time_to_expiry, r, sigma)['call_delta']
            else:
                current_call_price = max(S_path[i] - K, 0)
                current_delta = 1 if S_path[i] > K else 0
            
            # 포트폴리오 가치 업데이트 (이자 반영)
            portfolio_value[i] = (portfolio_value[i-1] * np.exp(r * dt_hedge) 
                                 + (delta_hedge[i-1] - current_delta) * S_path[i])
            
            delta_hedge[i] = current_delta
        
        # 최종 헤징 오차
        final_option_value = max(S_path[-1] - K, 0)
        final_portfolio_value = portfolio_value[-1] + delta_hedge[-1] * S_path[-1]
        hedge_error = abs(final_portfolio_value + initial_call_price - final_option_value)
        
        print(f"최종 주가: {S_path[-1]:.2f}")
        print(f"최종 옵션 가치: {final_option_value:.4f}")
        print(f"헤징 오차: {hedge_error:.4f}")
        
        self.results['black_scholes'] = {
            'parameters': {'S0': S0, 'K': K, 'T': T, 'r': r, 'sigma': sigma},
            'theoretical_prices': {
                'call_price': call_price,
                'put_price': put_price,
                'd1': d1, 'd2': d2
            },
            'monte_carlo_prices': {
                'call_price': mc_call_price,
                'put_price': mc_put_price,
                'call_se': call_se,
                'put_se': put_se
            },
            'greeks': greeks,
            'volatility_smile': {
                'strikes': strikes,
                'market_prices': market_prices,
                'implied_vols': vol_smile
            },
            'delta_hedge': {
                'stock_path': S_path,
                'portfolio_values': portfolio_value,
                'delta_values': delta_hedge,
                'hedge_error': hedge_error
            }
        }
        
        return call_price, mc_call_price, greeks, S_path
    
    # 5. 고급 SDE 주제
    def advanced_sde_topics(self):
        """고급 SDE 주제들"""
        print("\n5. 고급 SDE 주제")
        print("-" * 40)
        
        # 주제 1: Milstein 방법
        print("주제 1: Milstein 방법 (고차 수치해법)")
        
        # Milstein 방법: 더 정확한 SDE 수치해
        def milstein_method(drift_func, diffusion_func, diffusion_derivative, 
                          X0, T, n_steps, n_paths=1):
            """Milstein 방법"""
            dt = T / n_steps
            t = np.linspace(0, T, n_steps + 1)
            
            if n_paths == 1:
                X = np.zeros(n_steps + 1)
                X[0] = X0
                
                for i in range(n_steps):
                    dW = np.random.normal(0, np.sqrt(dt))
                    
                    # Milstein 항
                    milstein_term = 0.5 * diffusion_func(t[i], X[i]) * \
                                   diffusion_derivative(t[i], X[i]) * \
                                   (dW**2 - dt)
                    
                    X[i+1] = (X[i] + 
                             drift_func(t[i], X[i]) * dt + 
                             diffusion_func(t[i], X[i]) * dW + 
                             milstein_term)
                
                return t, X
            else:
                X = np.zeros((n_paths, n_steps + 1))
                X[:, 0] = X0
                
                for i in range(n_steps):
                    dW = np.random.normal(0, np.sqrt(dt), n_paths)
                    
                    milstein_term = 0.5 * diffusion_func(t[i], X[:, i]) * \
                                   diffusion_derivative(t[i], X[:, i]) * \
                                   (dW**2 - dt)
                    
                    X[:, i+1] = (X[:, i] + 
                                drift_func(t[i], X[:, i]) * dt + 
                                diffusion_func(t[i], X[:, i]) * dW + 
                                milstein_term)
                
                return t, X
        
        # 예제: 기하 브라운 운동에 Milstein 적용
        # dS = μS dt + σS dB
        # σ'(S) = σ (상수가 아닌 σS의 S에 대한 미분)
        
        def gbm_drift(t, s):
            return 0.1 * s
        
        def gbm_diffusion(t, s):
            return 0.3 * s
        
        def gbm_diffusion_derivative(t, s):
            return 0.3  # d(σS)/dS = σ
        
        S0 = 100
        T = 1.0
        
        # Euler-Maruyama vs Milstein 비교
        print("기하 브라운 운동: Euler-Maruyama vs Milstein")
        
        step_sizes = [50, 100, 200, 500]
        n_test = 1000
        
        print("Steps   EM 오차    Milstein 오차")
        print("-" * 35)
        
        milstein_results = {}
        
        for n_steps in step_sizes:
            em_errors = []
            milstein_errors = []
            
            for _ in range(n_test):
                # 이론해
                np.random.seed()
                dW_total = np.random.normal(0, np.sqrt(T))
                S_exact = S0 * np.exp((0.1 - 0.5*0.3**2)*T + 0.3*dW_total)
                
                # Euler-Maruyama
                np.random.seed(hash(str(_)) % 2**32)
                _, S_em = self.euler_maruyama_solve_simple(gbm_drift, gbm_diffusion, S0, T, n_steps)
                
                # Milstein
                np.random.seed(hash(str(_)) % 2**32)
                _, S_milstein = milstein_method(gbm_drift, gbm_diffusion, gbm_diffusion_derivative, S0, T, n_steps)
                
                em_errors.append(abs(S_em[-1] - S_exact))
                milstein_errors.append(abs(S_milstein[-1] - S_exact))
            
            mean_em_error = np.mean(em_errors)
            mean_milstein_error = np.mean(milstein_errors)
            
            print(f"{n_steps:4d}    {mean_em_error:6.4f}     {mean_milstein_error:6.4f}")
            
            milstein_results[n_steps] = {
                'em_error': mean_em_error,
                'milstein_error': mean_milstein_error
            }
        
        # 주제 2: 다차원 SDE
        print(f"\n주제 2: 다차원 SDE (상관 브라운 운동)")
        
        # 2차원 Ornstein-Uhlenbeck 과정
        # dX = -AX dt + Σ dB
        # 여기서 A는 2x2 행렬, Σ는 2x2 확산 행렬
        
        A = np.array([[1, 0.5], [0.3, 2]])  # 드리프트 행렬
        Sigma = np.array([[0.2, 0.1], [0.1, 0.3]])  # 확산 행렬
        X0 = np.array([1, -0.5])  # 초기값
        
        print("2차원 Ornstein-Uhlenbeck:")
        print("dX = -AX dt + Σ dB")
        print(f"A = \n{A}")
        print(f"Σ = \n{Sigma}")
        print(f"X₀ = {X0}")
        
        def multivariate_ou_simulation(A, Sigma, X0, T, n_steps):
            """다변량 OU 과정 시뮬레이션"""
            dt = T / n_steps
            d = len(X0)
            
            X = np.zeros((n_steps + 1, d))
            X[0] = X0
            
            for i in range(n_steps):
                dW = np.random.multivariate_normal(np.zeros(d), dt * np.eye(d))
                X[i+1] = X[i] - A @ X[i] * dt + Sigma @ dW
            
            return X
        
        # 시뮬레이션 실행
        n_paths_2d = 1000
        final_values_2d = np.zeros((n_paths_2d, 2))
        
        for i in range(n_paths_2d):
            X_path = multivariate_ou_simulation(A, Sigma, X0, T, 500)
            final_values_2d[i] = X_path[-1]
        
        # 통계 분석
        mean_final = np.mean(final_values_2d, axis=0)
        cov_final = np.cov(final_values_2d.T)
        
        print(f"\n시뮬레이션 결과 (T = {T}):")
        print(f"평균: {mean_final}")
        print(f"공분산 행렬:\n{cov_final}")
        
        # 이론적 결과와 비교 (가능한 경우)
        # 정상상태: 평균은 0으로 수렴
        print(f"정상상태로의 수렴 확인:")
        print(f"평균의 크기: {np.linalg.norm(mean_final):.6f}")
        
        # 주제 3: Jump Diffusion (점프 확산)
        print(f"\n주제 3: Jump Diffusion 과정")
        print("dS = μS dt + σS dB + S dJ")
        print("여기서 J는 복합 포아송 과정")
        
        # Merton Jump Diffusion 모델
        mu = 0.1       # 드리프트
        sigma = 0.2    # 확산 계수  
        lambda_jump = 0.5  # 점프 강도
        mu_j = -0.05   # 점프 크기 평균
        sigma_j = 0.1  # 점프 크기 표준편차
        
        print(f"매개변수:")
        print(f"  μ = {mu}, σ = {sigma}")
        print(f"  λ = {lambda_jump} (점프/년)")
        print(f"  점프 크기 ~ N({mu_j}, {sigma_j}²)")
        
        def jump_diffusion_simulation(S0, mu, sigma, lambda_jump, mu_j, sigma_j, T, n_steps):
            """점프-확산 과정 시뮬레이션"""
            dt = T / n_steps
            S = np.zeros(n_steps + 1)
            S[0] = S0
            
            for i in range(n_steps):
                # 확산 부분
                dW = np.random.normal(0, np.sqrt(dt))
                
                # 점프 부분
                n_jumps = np.random.poisson(lambda_jump * dt)
                if n_jumps > 0:
                    jump_sizes = np.random.normal(mu_j, sigma_j, n_jumps)
                    total_jump = np.sum(np.exp(jump_sizes) - 1)
                else:
                    total_jump = 0
                
                # 업데이트
                S[i+1] = S[i] * (1 + mu * dt + sigma * dW + total_jump)
                S[i+1] = max(S[i+1], 0)  # 음수 방지
            
            return S
        
        # 점프-확산 vs 순수 확산 비교
        n_comparison = 1000
        S0 = 100
        
        jump_diffusion_finals = []
        pure_diffusion_finals = []
        
        for _ in range(n_comparison):
            # 점프-확산
            S_jump = jump_diffusion_simulation(S0, mu, sigma, lambda_jump, mu_j, sigma_j, T, 252)
            jump_diffusion_finals.append(S_jump[-1])
            
            # 순수 확산 (점프 없음)
            S_pure = jump_diffusion_simulation(S0, mu, sigma, 0, 0, 0, T, 252)
            pure_diffusion_finals.append(S_pure[-1])
        
        print(f"\n시뮬레이션 비교 (T = {T}, {n_comparison} 경로):")
        print("                점프-확산    순수 확산")
        print("-" * 45)
        print(f"평균:           {np.mean(jump_diffusion_finals):8.2f}    {np.mean(pure_diffusion_finals):8.2f}")
        print(f"표준편차:       {np.std(jump_diffusion_finals):8.2f}    {np.std(pure_diffusion_finals):8.2f}")
        print(f"왜도:           {stats.skew(jump_diffusion_finals):8.4f}    {stats.skew(pure_diffusion_finals):8.4f}")
        print(f"첨도:           {stats.kurtosis(jump_diffusion_finals):8.4f}    {stats.kurtosis(pure_diffusion_finals):8.4f}")
        
        # 극단값 분석
        percentiles = [1, 5, 95, 99]
        print(f"\n백분위수:")
        print("백분위   점프-확산   순수 확산")
        print("-" * 35)
        for p in percentiles:
            jump_percentile = np.percentile(jump_diffusion_finals, p)
            pure_percentile = np.percentile(pure_diffusion_finals, p)
            print(f"{p:3d}%     {jump_percentile:8.2f}   {pure_percentile:8.2f}")
        
        self.results['advanced_sde'] = {
            'milstein_comparison': milstein_results,
            'multivariate_ou': {
                'drift_matrix': A,
                'diffusion_matrix': Sigma,
                'final_mean': mean_final,
                'final_covariance': cov_final
            },
            'jump_diffusion': {
                'parameters': {
                    'mu': mu, 'sigma': sigma, 'lambda': lambda_jump,
                    'mu_j': mu_j, 'sigma_j': sigma_j
                },
                'jump_diffusion_stats': {
                    'mean': np.mean(jump_diffusion_finals),
                    'std': np.std(jump_diffusion_finals),
                    'skew': stats.skew(jump_diffusion_finals),
                    'kurtosis': stats.kurtosis(jump_diffusion_finals)
                },
                'pure_diffusion_stats': {
                    'mean': np.mean(pure_diffusion_finals),
                    'std': np.std(pure_diffusion_finals),
                    'skew': stats.skew(pure_diffusion_finals),
                    'kurtosis': stats.kurtosis(pure_diffusion_finals)
                }
            }
        }
        
        return milstein_results, final_values_2d, jump_diffusion_finals
    
    def euler_maruyama_solve_simple(self, drift_func, diffusion_func, X0, T, n_steps):
        """간단한 Euler-Maruyama 해법"""
        dt = T / n_steps
        t = np.linspace(0, T, n_steps + 1)
        X = np.zeros(n_steps + 1)
        X[0] = X0
        
        for i in range(n_steps):
            dW = np.random.normal(0, np.sqrt(dt))
            X[i+1] = X[i] + drift_func(t[i], X[i]) * dt + diffusion_func(t[i], X[i]) * dW
        
        return t, X


def demonstrate_brownian_motion_sde():
    """브라운 운동과 SDE 데모 실행"""
    print("Day 93: 브라운 운동과 확률 미분방정식 분석 시작...")
    
    bmSDE = BrownianMotionSDE()
    
    # 1. 브라운 운동의 기본 성질
    t, paths, large_paths = bmSDE.brownian_motion_properties()
    
    # 2. SDE 수치해법
    convergence_results, S_paths, r_paths = bmSDE.euler_maruyama_method()
    
    # 3. Itô 공식과 응용
    B_paths, Y_paths, S_direct, R_paths = bmSDE.ito_formula_applications()
    
    # 4. Black-Scholes 옵션 가격 결정
    call_price, mc_call_price, greeks, hedge_path = bmSDE.black_scholes_option_pricing()
    
    # 5. 고급 SDE 주제
    milstein_results, mv_ou_final, jump_finals = bmSDE.advanced_sde_topics()
    
    return bmSDE


def create_brownian_sde_visualizations():
    """브라운 운동과 SDE 시각화"""
    bmSDE = demonstrate_brownian_motion_sde()
    
    fig, axes = plt.subplots(4, 3, figsize=(18, 20))
    fig.suptitle('Day 93: 브라운 운동과 확률 미분방정식', fontsize=16, fontweight='bold')
    
    # 1. 브라운 운동 경로들
    if 'brownian_properties' in bmSDE.results:
        t = bmSDE.results['brownian_properties']['time_grid']
        paths = bmSDE.results['brownian_properties']['sample_paths']
        
        for i in range(len(paths)):
            axes[0,0].plot(t, paths[i], alpha=0.7, linewidth=1)
        
        axes[0,0].set_xlabel('시간 t')
        axes[0,0].set_ylabel('B(t)')
        axes[0,0].set_title('브라운 운동 경로들')
        axes[0,0].grid(True, alpha=0.3)
        axes[0,0].axhline(0, color='black', linestyle='-', alpha=0.3)
    
    # 2. 브라운 운동의 최종값 분포
    if 'brownian_properties' in bmSDE.results:
        large_paths = bmSDE.results['brownian_properties']['large_sample_paths']
        final_values = large_paths[:, -1]
        
        axes[0,1].hist(final_values, bins=30, density=True, alpha=0.7, color='skyblue')
        
        # 이론적 분포 N(0, T)
        T = t[-1]
        x_theory = np.linspace(final_values.min(), final_values.max(), 100)
        y_theory = (1/np.sqrt(2*np.pi*T)) * np.exp(-0.5 * x_theory**2 / T)
        axes[0,1].plot(x_theory, y_theory, 'r-', linewidth=2, label='이론적 N(0,T)')
        
        axes[0,1].set_xlabel('B(T)')
        axes[0,1].set_ylabel('밀도')
        axes[0,1].set_title(f'브라운 운동 최종값 분포 (T={T})')
        axes[0,1].legend()
        axes[0,1].grid(True, alpha=0.3)
    
    # 3. SDE 수렴성 분석
    if 'sde_numerical' in bmSDE.results:
        conv_results = bmSDE.results['sde_numerical']['ou_process']['convergence_results']
        
        step_sizes = list(conv_results.keys())
        errors = [conv_results[s]['error_mean'] for s in step_sizes]
        
        axes[0,2].loglog(step_sizes, errors, 'ro-', linewidth=2, markersize=6)
        axes[0,2].set_xlabel('Time Steps')
        axes[0,2].set_ylabel('Mean Error (log scale)')
        axes[0,2].set_title('Euler-Maruyama 수렴성')
        axes[0,2].grid(True, alpha=0.3)
        
        # 이론적 수렴율 표시
        theoretical_slope = np.array(step_sizes)**(-0.5) * errors[-1] * (step_sizes[-1]**0.5)
        axes[0,2].loglog(step_sizes, theoretical_slope, 'k--', alpha=0.5, label='O(dt^{1/2})')
        axes[0,2].legend()
    
    # 4. 기하 브라운 운동
    if 'sde_numerical' in bmSDE.results:
        gbm_data = bmSDE.results['sde_numerical']['geometric_brownian']
        S_paths = gbm_data['sample_paths']
        t_gbm = gbm_data['time_grid']
        
        for i in range(len(S_paths)):
            axes[1,0].plot(t_gbm, S_paths[i], alpha=0.7, linewidth=1)
        
        axes[1,0].set_xlabel('시간 t')
        axes[1,0].set_ylabel('주가 S(t)')
        axes[1,0].set_title('기하 브라운 운동 (주가 모델)')
        axes[1,0].grid(True, alpha=0.3)
    
    # 5. CIR 과정
    if 'sde_numerical' in bmSDE.results:
        cir_data = bmSDE.results['sde_numerical']['cir_process']
        r_paths = cir_data['sample_paths']
        t_cir = cir_data['time_grid']
        
        for i in range(len(r_paths)):
            axes[1,1].plot(t_cir, r_paths[i], alpha=0.7, linewidth=1)
        
        # 장기 평균 표시
        b_cir = cir_data['parameters'][1]
        axes[1,1].axhline(b_cir, color='red', linestyle='--', alpha=0.7, label=f'장기평균 b={b_cir}')
        
        axes[1,1].set_xlabel('시간 t')
        axes[1,1].set_ylabel('이자율 r(t)')
        axes[1,1].set_title('CIR 과정 (이자율 모델)')
        axes[1,1].legend()
        axes[1,1].grid(True, alpha=0.3)
    
    # 6. Itô 공식: B²(t) vs t
    if 'ito_applications' in bmSDE.results:
        Y_paths = bmSDE.results['ito_applications']['squared_brownian']['Y_paths']
        
        # 처음 몇 개 경로만 표시
        for i in range(min(3, len(Y_paths))):
            axes[1,2].plot(t, Y_paths[i], alpha=0.7, linewidth=1, label=f'B²(t) 경로 {i+1}')
        
        axes[1,2].plot(t, t, 'r--', linewidth=2, alpha=0.7, label='y = t')
        axes[1,2].set_xlabel('시간 t')
        axes[1,2].set_ylabel('값')
        axes[1,2].set_title('B²(t) vs t (Itô 공식)')
        axes[1,2].legend()
        axes[1,2].grid(True, alpha=0.3)
    
    # 7. Black-Scholes 그리스
    if 'black_scholes' in bmSDE.results:
        greeks = bmSDE.results['black_scholes']['greeks']
        
        greek_names = ['Delta', 'Gamma', 'Theta', 'Vega', 'Rho']
        call_values = [greeks['call_delta'], greeks['gamma'], greeks['call_theta'], greeks['vega'], greeks['call_rho']]
        put_values = [greeks['put_delta'], greeks['gamma'], greeks['put_theta'], greeks['vega'], greeks['put_rho']]
        
        x = np.arange(len(greek_names))
        width = 0.35
        
        axes[2,0].bar(x - width/2, call_values, width, label='콜옵션', alpha=0.7)
        axes[2,0].bar(x + width/2, put_values, width, label='풋옵션', alpha=0.7)
        
        axes[2,0].set_xlabel('Greeks')
        axes[2,0].set_ylabel('값')
        axes[2,0].set_title('Black-Scholes Greeks')
        axes[2,0].set_xticks(x)
        axes[2,0].set_xticklabels(greek_names, rotation=45)
        axes[2,0].legend()
        axes[2,0].grid(True, alpha=0.3)
    
    # 8. 델타 헤징
    if 'black_scholes' in bmSDE.results:
        hedge_data = bmSDE.results['black_scholes']['delta_hedge']
        S_hedge = hedge_data['stock_path']
        portfolio = hedge_data['portfolio_values']
        delta_values = hedge_data['delta_values']
        
        # 주가와 포트폴리오 가치
        days = np.arange(len(S_hedge))
        
        ax_hedge = axes[2,1]
        ax_delta = ax_hedge.twinx()
        
        line1 = ax_hedge.plot(days, S_hedge, 'b-', linewidth=2, label='주가')
        line2 = ax_hedge.plot(days, portfolio, 'g-', linewidth=2, label='포트폴리오 가치')
        line3 = ax_delta.plot(days, delta_values, 'r--', alpha=0.7, label='델타')
        
        ax_hedge.set_xlabel('일수')
        ax_hedge.set_ylabel('주가 / 포트폴리오 가치', color='b')
        ax_delta.set_ylabel('델타', color='r')
        ax_hedge.set_title('델타 헤징 시뮬레이션')
        
        # 범례 결합
        lines = line1 + line2 + line3
        labels = [l.get_label() for l in lines]
        ax_hedge.legend(lines, labels, loc='upper left')
        ax_hedge.grid(True, alpha=0.3)
    
    # 9. 변동성 스마일
    if 'black_scholes' in bmSDE.results:
        smile_data = bmSDE.results['black_scholes']['volatility_smile']
        strikes = smile_data['strikes']
        implied_vols = smile_data['implied_vols']
        
        axes[2,2].plot(strikes, implied_vols, 'bo-', linewidth=2, markersize=6)
        axes[2,2].set_xlabel('행사가격')
        axes[2,2].set_ylabel('내재 변동성')
        axes[2,2].set_title('변동성 스마일')
        axes[2,2].grid(True, alpha=0.3)
    
    # 10. Milstein vs Euler-Maruyama
    if 'advanced_sde' in bmSDE.results:
        milstein_data = bmSDE.results['advanced_sde']['milstein_comparison']
        
        step_sizes = list(milstein_data.keys())
        em_errors = [milstein_data[s]['em_error'] for s in step_sizes]
        milstein_errors = [milstein_data[s]['milstein_error'] for s in step_sizes]
        
        axes[3,0].loglog(step_sizes, em_errors, 'ro-', label='Euler-Maruyama', linewidth=2)
        axes[3,0].loglog(step_sizes, milstein_errors, 'bs-', label='Milstein', linewidth=2)
        axes[3,0].set_xlabel('Time Steps')
        axes[3,0].set_ylabel('Mean Absolute Error')
        axes[3,0].set_title('수치 방법 비교')
        axes[3,0].legend()
        axes[3,0].grid(True, alpha=0.3)
    
    # 11. 2차원 OU 과정 최종값
    if 'advanced_sde' in bmSDE.results:
        mv_final = bmSDE.results['advanced_sde']['multivariate_ou']['final_mean']
        
        # 산점도는 실제 데이터가 필요하므로, 평균만 표시
        axes[3,1].scatter([0], [0], s=100, c='red', marker='x', label='이론적 평균 (0,0)')
        axes[3,1].scatter(mv_final[0], mv_final[1], s=100, c='blue', marker='o', label='시뮬레이션 평균')
        axes[3,1].set_xlabel('X₁')
        axes[3,1].set_ylabel('X₂')
        axes[3,1].set_title('2차원 OU 과정 최종값')
        axes[3,1].legend()
        axes[3,1].grid(True, alpha=0.3)
        axes[3,1].set_aspect('equal')
    
    # 12. 점프 확산 vs 순수 확산 분포 비교
    if 'advanced_sde' in bmSDE.results:
        jump_stats = bmSDE.results['advanced_sde']['jump_diffusion']['jump_diffusion_stats']
        pure_stats = bmSDE.results['advanced_sde']['jump_diffusion']['pure_diffusion_stats']
        
        stats_names = ['Mean', 'Std', 'Skew', 'Kurtosis']
        jump_values = [jump_stats['mean'], jump_stats['std'], jump_stats['skew'], jump_stats['kurtosis']]
        pure_values = [pure_stats['mean'], pure_stats['std'], pure_stats['skew'], pure_stats['kurtosis']]
        
        x = np.arange(len(stats_names))
        width = 0.35
        
        axes[3,2].bar(x - width/2, jump_values, width, label='점프-확산', alpha=0.7)
        axes[3,2].bar(x + width/2, pure_values, width, label='순수 확산', alpha=0.7)
        
        axes[3,2].set_xlabel('통계량')
        axes[3,2].set_ylabel('값')
        axes[3,2].set_title('점프-확산 vs 순수 확산')
        axes[3,2].set_xticks(x)
        axes[3,2].set_xticklabels(stats_names, rotation=45)
        axes[3,2].legend()
        axes[3,2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return bmSDE


if __name__ == "__main__":
    # 데모 실행
    demonstrate_brownian_motion_sde()
    
    # 종합 시각화
    create_brownian_sde_visualizations()