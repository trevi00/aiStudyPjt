#!/usr/bin/env python3
"""
Day 63: 응용수학과 수학모델링 (Applied Mathematics and Mathematical Modeling)
현실 세계 문제의 수학적 모델링과 해결 방법론

주요 내용:
1. 동역학 시스템과 안정성 분석
2. 생물학적 모델링: 개체군 동역학, 전염병 모델
3. 물리학적 모델링: 열전달, 파동, 유체역학
4. 경제학적 모델링: 성장모델, 금융공학
5. 공학적 응용: 제어시스템, 신호처리
6. 확률적 모델링: 확률과정, 마르코프 체인
7. 최적화 모델링: 선형/비선형/정수계획법
8. 다중스케일 모델링과 불확실성 정량화
"""

import numpy as np
import scipy as sp
from scipy import linalg, integrate, optimize, stats, sparse, signal
from scipy.integrate import odeint, solve_ivp
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Callable, Optional, Union, Any
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Arrow
import seaborn as sns
from dataclasses import dataclass
import networkx as nx
import warnings
warnings.filterwarnings('ignore')

# 설정
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class DynamicalSystem:
    """동역학 시스템 분석 클래스"""
    
    def __init__(self, system_func: Callable, jacobian_func: Optional[Callable] = None):
        self.system_func = system_func
        self.jacobian_func = jacobian_func
        
    def find_equilibria(self, search_region: List[Tuple[float, float]], 
                       num_initial_guesses: int = 20) -> Dict:
        """평형점 찾기"""
        equilibria = []
        
        # 여러 초기값에서 평형점 탐색
        for _ in range(num_initial_guesses):
            initial_guess = np.array([
                np.random.uniform(low, high) 
                for low, high in search_region
            ])
            
            try:
                # scipy.optimize.root로 평형점 찾기
                result = optimize.root(self.system_func, initial_guess, method='hybr')
                
                if result.success:
                    equilibrium = result.x
                    
                    # 중복 확인 (허용오차 내에서)
                    is_duplicate = False
                    for existing_eq in equilibria:
                        if np.linalg.norm(equilibrium - existing_eq['point']) < 1e-6:
                            is_duplicate = True
                            break
                    
                    if not is_duplicate:
                        equilibria.append({
                            'point': equilibrium,
                            'residual': np.linalg.norm(self.system_func(equilibrium))
                        })
                        
            except Exception:
                continue
        
        return {'equilibria': equilibria, 'num_found': len(equilibria)}
    
    def stability_analysis(self, equilibrium: np.ndarray) -> Dict:
        """평형점의 안정성 분석"""
        if self.jacobian_func is None:
            # 수치적 야코비안 계산
            epsilon = 1e-8
            n = len(equilibrium)
            jacobian = np.zeros((n, n))
            
            f0 = self.system_func(equilibrium)
            for i in range(n):
                x_plus = equilibrium.copy()
                x_plus[i] += epsilon
                f_plus = self.system_func(x_plus)
                jacobian[:, i] = (f_plus - f0) / epsilon
        else:
            jacobian = self.jacobian_func(equilibrium)
        
        # 고유값 계산
        eigenvalues = linalg.eigvals(jacobian)
        
        # 안정성 분류
        real_parts = np.real(eigenvalues)
        
        if all(real_parts < 0):
            stability = 'stable'
        elif any(real_parts > 0):
            stability = 'unstable'
        else:
            stability = 'marginal'
        
        # 분류
        classification = self._classify_equilibrium(eigenvalues)
        
        return {
            'jacobian': jacobian,
            'eigenvalues': eigenvalues,
            'real_parts': real_parts,
            'stability': stability,
            'classification': classification,
            'trace': np.trace(jacobian),
            'determinant': np.linalg.det(jacobian)
        }
    
    def _classify_equilibrium(self, eigenvalues: np.ndarray) -> str:
        """평형점 분류 (2차원 시스템용)"""
        if len(eigenvalues) != 2:
            return 'higher_dimensional'
        
        lambda1, lambda2 = eigenvalues
        real1, real2 = np.real(lambda1), np.real(lambda2)
        imag1, imag2 = np.imag(lambda1), np.imag(lambda2)
        
        if abs(imag1) < 1e-10 and abs(imag2) < 1e-10:
            # 실고유값
            if real1 * real2 > 0:
                if real1 < 0:
                    return 'stable_node'
                else:
                    return 'unstable_node'
            else:
                return 'saddle_point'
        else:
            # 복소고유값
            if real1 < 0:
                return 'stable_spiral'
            elif real1 > 0:
                return 'unstable_spiral'
            else:
                return 'center'
    
    def phase_portrait(self, xlim: Tuple[float, float], ylim: Tuple[float, float], 
                      grid_density: int = 20, time_span: float = 10) -> Dict:
        """위상 초상화 생성 (2차원 시스템용)"""
        if len(xlim) != 2 or len(ylim) != 2:
            return {'error': '2차원 시스템만 지원됩니다'}
        
        # 그리드 생성
        x = np.linspace(xlim[0], xlim[1], grid_density)
        y = np.linspace(ylim[0], ylim[1], grid_density)
        X, Y = np.meshgrid(x, y)
        
        # 벡터장 계산
        DX = np.zeros_like(X)
        DY = np.zeros_like(Y)
        
        for i in range(grid_density):
            for j in range(grid_density):
                point = np.array([X[i, j], Y[i, j]])
                derivatives = self.system_func(point)
                DX[i, j] = derivatives[0]
                DY[i, j] = derivatives[1]
        
        # 궤적 계산 (몇 개 시작점에서)
        num_trajectories = 8
        trajectories = []
        
        for _ in range(num_trajectories):
            x0 = np.random.uniform(xlim[0], xlim[1])
            y0 = np.random.uniform(ylim[0], ylim[1])
            initial_state = np.array([x0, y0])
            
            # 정방향과 역방향 적분
            try:
                # 정방향
                t_forward = np.linspace(0, time_span, 1000)
                sol_forward = odeint(lambda state, t: self.system_func(state), 
                                   initial_state, t_forward)
                
                # 역방향
                t_backward = np.linspace(0, -time_span, 1000)
                sol_backward = odeint(lambda state, t: self.system_func(state), 
                                    initial_state, t_backward)
                
                trajectories.append({
                    'initial_point': initial_state,
                    'forward_trajectory': sol_forward,
                    'backward_trajectory': sol_backward
                })
                
            except Exception:
                continue
        
        return {
            'X': X, 'Y': Y,
            'DX': DX, 'DY': DY,
            'trajectories': trajectories,
            'xlim': xlim, 'ylim': ylim
        }

class BiologicalModeling:
    """생물학적 모델링 클래스"""
    
    @staticmethod
    def logistic_growth_model(r: float, K: float, N0: float, t_max: float = 20) -> Dict:
        """로지스틱 성장 모델"""
        def logistic_ode(N, t):
            return r * N * (1 - N / K)
        
        t = np.linspace(0, t_max, 1000)
        N = odeint(logistic_ode, N0, t).flatten()
        
        # 해석적 해
        def analytic_solution(t_vals):
            return K / (1 + ((K - N0) / N0) * np.exp(-r * t_vals))
        
        N_analytic = analytic_solution(t)
        
        # 특성 분석
        carrying_capacity = K
        growth_rate = r
        inflection_time = np.log((K - N0) / N0) / r if N0 < K else 0
        inflection_population = K / 2
        
        return {
            't_values': t,
            'population': N,
            'analytic_solution': N_analytic,
            'carrying_capacity': carrying_capacity,
            'growth_rate': growth_rate,
            'inflection_time': inflection_time,
            'inflection_population': inflection_population,
            'max_growth_rate_time': inflection_time,
            'numerical_accuracy': np.linalg.norm(N - N_analytic)
        }
    
    @staticmethod
    def sir_epidemic_model(beta: float, gamma: float, N: int, I0: int = 1, 
                          t_max: float = 100) -> Dict:
        """SIR 전염병 모델"""
        S0 = N - I0
        R0_basic = 0
        
        def sir_ode(y, t):
            S, I, R = y
            dSdt = -beta * S * I / N
            dIdt = beta * S * I / N - gamma * I
            dRdt = gamma * I
            return [dSdt, dIdt, dRdt]
        
        # 수치해
        t = np.linspace(0, t_max, 1000)
        initial_conditions = [S0, I0, R0_basic]
        solution = odeint(sir_ode, initial_conditions, t)
        
        S, I, R = solution.T
        
        # 기본재생산수
        R0 = beta / gamma
        
        # 최종 크기 관계 (R∞)
        R_infinity_numeric = R[-1]
        
        # 해석적 최종 크기 (S∞ + ln(S∞/S0) = 1 - R0)
        def final_size_equation(s_inf):
            return s_inf + np.log(s_inf / S0) - (1 - R0)
        
        if R0 > 1:
            try:
                s_inf_root = optimize.fsolve(final_size_equation, 0.1 * S0)[0]
                R_infinity_analytic = N - s_inf_root
            except:
                R_infinity_analytic = None
        else:
            R_infinity_analytic = 0
        
        # 감염 정점
        max_infected_idx = np.argmax(I)
        peak_time = t[max_infected_idx]
        peak_infected = I[max_infected_idx]
        
        return {
            't_values': t,
            'S': S, 'I': I, 'R': R,
            'R0': R0,
            'peak_time': peak_time,
            'peak_infected': peak_infected,
            'final_attack_rate': R_infinity_numeric / N,
            'analytic_final_size': R_infinity_analytic,
            'total_population': N,
            'parameters': {'beta': beta, 'gamma': gamma}
        }
    
    @staticmethod
    def lotka_volterra_predator_prey(a: float, b: float, c: float, d: float,
                                   x0: float, y0: float, t_max: float = 20) -> Dict:
        """Lotka-Volterra 포식자-피식자 모델"""
        def lotka_volterra_ode(state, t):
            x, y = state  # x: 피식자, y: 포식자
            dxdt = a * x - b * x * y
            dydt = -c * y + d * x * y
            return [dxdt, dydt]
        
        t = np.linspace(0, t_max, 1000)
        initial_state = [x0, y0]
        solution = odeint(lotka_volterra_ode, initial_state, t)
        
        x, y = solution.T
        
        # 보존량 (해밀토니안)
        H = d * x - c * np.log(x) + b * y - a * np.log(y)
        H0 = d * x0 - c * np.log(x0) + b * y0 - a * np.log(y0)
        conservation_error = np.std(H - H0)
        
        # 주기 추정 (피식자 개체수의 주기)
        from scipy.signal import find_peaks
        peaks, _ = find_peaks(x, height=np.mean(x))
        
        if len(peaks) >= 2:
            periods = np.diff(peaks) * (t_max / len(t))
            average_period = np.mean(periods)
            period_stability = np.std(periods) / np.mean(periods) if np.mean(periods) > 0 else np.inf
        else:
            average_period = None
            period_stability = None
        
        return {
            't_values': t,
            'prey': x,
            'predator': y,
            'conserved_quantity': H,
            'conservation_error': conservation_error,
            'average_period': average_period,
            'period_stability': period_stability,
            'phase_space_area': np.trapz(y, x),  # 위상공간 궤도 면적
            'parameters': {'a': a, 'b': b, 'c': c, 'd': d}
        }

class PhysicalModeling:
    """물리학적 모델링 클래스"""
    
    @staticmethod
    def heat_diffusion_1d(alpha: float, length: float, T_left: float, T_right: float,
                         initial_temp: Callable, t_max: float = 1.0, 
                         nx: int = 100, nt: int = 1000) -> Dict:
        """1차원 열확산 방정식"""
        # 공간과 시간 격자
        x = np.linspace(0, length, nx)
        t = np.linspace(0, t_max, nt)
        dx = x[1] - x[0]
        dt = t[1] - t[0]
        
        # 안정성 조건 확인 (CFL 조건)
        cfl_number = alpha * dt / dx**2
        is_stable = cfl_number <= 0.5
        
        # 초기조건
        T = np.zeros((nt, nx))
        T[0, :] = [initial_temp(xi) for xi in x]
        
        # 경계조건
        T[:, 0] = T_left
        T[:, -1] = T_right
        
        # 시간 진전 (명시적 유한차분)
        for i in range(nt - 1):
            for j in range(1, nx - 1):
                T[i+1, j] = T[i, j] + cfl_number * (T[i, j+1] - 2*T[i, j] + T[i, j-1])
        
        # 해석적 해 (푸리에 급수, 간단한 경우)
        def analytic_solution_fourier(x_val, t_val, num_terms: int = 50):
            if T_left == T_right == 0:  # 동차 경계조건
                result = 0
                for n in range(1, num_terms + 1):
                    cn = 2/length * integrate.quad(
                        lambda xi: initial_temp(xi) * np.sin(n * np.pi * xi / length),
                        0, length
                    )[0]
                    result += cn * np.sin(n * np.pi * x_val / length) * np.exp(-alpha * (n * np.pi / length)**2 * t_val)
                return result
            else:
                return None
        
        # 특성 분석
        center_temp_evolution = T[:, nx//2]  # 중심점 온도 변화
        total_heat = np.trapz(T, axis=1) * dx  # 전체 열량 (보존 확인)
        
        return {
            'x_grid': x,
            't_grid': t,
            'temperature_field': T,
            'cfl_number': cfl_number,
            'is_stable': is_stable,
            'center_temperature': center_temp_evolution,
            'total_heat': total_heat,
            'heat_conservation_error': np.std(total_heat) / np.mean(total_heat),
            'analytic_solution_func': analytic_solution_fourier if T_left == T_right == 0 else None
        }
    
    @staticmethod
    def wave_equation_1d(c: float, length: float, initial_displacement: Callable,
                        initial_velocity: Callable, t_max: float = 2.0,
                        nx: int = 100, nt: int = 1000) -> Dict:
        """1차원 파동방정식"""
        x = np.linspace(0, length, nx)
        t = np.linspace(0, t_max, nt)
        dx = x[1] - x[0]
        dt = t[1] - t[0]
        
        # CFL 조건
        cfl_number = c * dt / dx
        is_stable = cfl_number <= 1.0
        
        # 초기조건
        u = np.zeros((nt, nx))
        u[0, :] = [initial_displacement(xi) for xi in x]
        
        # 초기속도를 이용한 두 번째 시간 단계
        if nt > 1:
            u[1, :] = u[0, :] + dt * np.array([initial_velocity(xi) for xi in x])
        
        # 시간 진전 (중앙차분 스킴)
        for i in range(1, nt - 1):
            for j in range(1, nx - 1):
                u[i+1, j] = (2 * u[i, j] - u[i-1, j] + 
                             cfl_number**2 * (u[i, j+1] - 2*u[i, j] + u[i, j-1]))
        
        # 에너지 계산 (운동에너지 + 위치에너지)
        energies = []
        for i in range(1, nt):
            # 운동에너지: ∫ (∂u/∂t)² dx
            velocity = (u[i, :] - u[i-1, :]) / dt
            kinetic_energy = 0.5 * np.trapz(velocity**2, x)
            
            # 위치에너지: ∫ c² (∂u/∂x)² dx
            if i < nt - 1:
                spatial_gradient = np.gradient(u[i, :], dx)
                potential_energy = 0.5 * c**2 * np.trapz(spatial_gradient**2, x)
            else:
                potential_energy = 0
            
            total_energy = kinetic_energy + potential_energy
            energies.append(total_energy)
        
        return {
            'x_grid': x,
            't_grid': t,
            'displacement_field': u,
            'cfl_number': cfl_number,
            'is_stable': is_stable,
            'energy_evolution': energies,
            'energy_conservation_error': np.std(energies) / np.mean(energies) if energies else 0,
            'wave_speed': c
        }

class EconomicModeling:
    """경제학적 모델링 클래스"""
    
    @staticmethod
    def solow_growth_model(s: float, delta: float, n: float, alpha: float,
                          k0: float, t_max: float = 50) -> Dict:
        """솔로우 성장 모델"""
        def solow_ode(k, t):
            # dk/dt = sf(k) - (δ + n)k
            # f(k) = k^α (콥-더글라스 생산함수)
            return s * k**alpha - (delta + n) * k
        
        t = np.linspace(0, t_max, 1000)
        k = odeint(solow_ode, k0, t).flatten()
        
        # 정상상태 자본 (steady state)
        k_ss = (s / (delta + n))**(1 / (1 - alpha))
        
        # 황금률 자본
        k_golden = (alpha / (delta + n))**(1 / (1 - alpha))
        
        # 생산, 소비, 투자
        y = k**alpha  # 생산 per capita
        i = s * y      # 투자 per capita  
        c = (1 - s) * y  # 소비 per capita
        
        # 수렴 분석
        convergence_error = np.abs(k - k_ss)
        half_life_idx = np.argmax(convergence_error <= 0.5 * convergence_error[0])
        half_life = t[half_life_idx] if half_life_idx > 0 else None
        
        return {
            't_values': t,
            'capital_per_capita': k,
            'output_per_capita': y,
            'investment_per_capita': i,
            'consumption_per_capita': c,
            'steady_state_capital': k_ss,
            'golden_rule_capital': k_golden,
            'convergence_rate': -(1 - alpha) * (delta + n),  # 이론적 수렴율
            'half_life': half_life,
            'parameters': {'s': s, 'delta': delta, 'n': n, 'alpha': alpha}
        }
    
    @staticmethod
    def black_scholes_option_pricing(S0: float, K: float, T: float, r: float, 
                                   sigma: float, option_type: str = 'call') -> Dict:
        """블랙-숄즈 옵션 가격 모델"""
        from scipy.stats import norm
        
        # d1, d2 계산
        d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        # 옵션 가격
        if option_type.lower() == 'call':
            option_price = S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        else:  # put
            option_price = K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)
        
        # 그리스들 (민감도)
        delta = norm.cdf(d1) if option_type.lower() == 'call' else norm.cdf(d1) - 1
        gamma = norm.pdf(d1) / (S0 * sigma * np.sqrt(T))
        theta = -(S0 * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2)
        vega = S0 * norm.pdf(d1) * np.sqrt(T)
        rho = K * T * np.exp(-r * T) * norm.cdf(d2) if option_type.lower() == 'call' else -K * T * np.exp(-r * T) * norm.cdf(-d2)
        
        # 내재변동성 역계산 함수
        def implied_volatility_func(market_price):
            def objective(vol):
                return BiologicalModeling.black_scholes_option_pricing(S0, K, T, r, vol, option_type)['option_price'] - market_price
            
            try:
                implied_vol = optimize.brentq(objective, 0.01, 5.0)
                return implied_vol
            except:
                return None
        
        return {
            'option_price': option_price,
            'delta': delta,
            'gamma': gamma,
            'theta': theta,
            'vega': vega,
            'rho': rho,
            'd1': d1,
            'd2': d2,
            'implied_volatility_calculator': implied_volatility_func,
            'parameters': {
                'S0': S0, 'K': K, 'T': T, 'r': r, 'sigma': sigma, 'type': option_type
            }
        }

class OptimizationModeling:
    """최적화 모델링 클래스"""
    
    @staticmethod
    def linear_programming_solver(c: np.ndarray, A_ub: np.ndarray, b_ub: np.ndarray,
                                 A_eq: Optional[np.ndarray] = None, b_eq: Optional[np.ndarray] = None,
                                 bounds: Optional[List[Tuple]] = None) -> Dict:
        """선형계획법 해법"""
        # scipy.optimize.linprog 사용
        result = optimize.linprog(
            c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, 
            bounds=bounds, method='highs'
        )
        
        if result.success:
            # 쌍대해 분석
            dual_solution = result.slack  # 여분변수 (쌍대변수와 관련)
            
            # 민감도 분석 (쌍대가격)
            shadow_prices = []
            if A_eq is not None and b_eq is not None:
                # 제약조건의 우변 변화에 대한 목적함수 민감도
                for i in range(len(b_eq)):
                    perturb_b = b_eq.copy()
                    epsilon = 1e-6
                    perturb_b[i] += epsilon
                    
                    perturb_result = optimize.linprog(
                        c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=perturb_b,
                        bounds=bounds, method='highs'
                    )
                    
                    if perturb_result.success:
                        shadow_price = (perturb_result.fun - result.fun) / epsilon
                        shadow_prices.append(shadow_price)
                    else:
                        shadow_prices.append(None)
            
            return {
                'optimal_solution': result.x,
                'optimal_value': result.fun,
                'dual_solution': dual_solution,
                'shadow_prices': shadow_prices,
                'slack_variables': result.slack,
                'success': True,
                'iterations': result.nit,
                'method': result.message
            }
        else:
            return {
                'success': False,
                'message': result.message,
                'status': result.status
            }
    
    @staticmethod
    def portfolio_optimization(returns: np.ndarray, target_return: float,
                              risk_free_rate: float = 0.02) -> Dict:
        """포트폴리오 최적화 (Markowitz 모델)"""
        n_assets = returns.shape[1]
        mean_returns = np.mean(returns, axis=0)
        cov_matrix = np.cov(returns.T)
        
        # 최소분산 포트폴리오
        def minimize_variance(weights):
            return weights.T @ cov_matrix @ weights
        
        # 제약조건
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},  # 가중치 합 = 1
            {'type': 'eq', 'fun': lambda w: w @ mean_returns - target_return}  # 목표 수익률
        ]
        
        bounds = [(0, 1) for _ in range(n_assets)]  # 공매도 금지
        
        # 초기 추정값 (균등 가중)
        initial_weights = np.ones(n_assets) / n_assets
        
        # 최적화 실행
        result = optimize.minimize(
            minimize_variance, initial_weights, 
            method='SLSQP', bounds=bounds, constraints=constraints
        )
        
        if result.success:
            optimal_weights = result.x
            optimal_variance = result.fun
            optimal_std = np.sqrt(optimal_variance)
            
            # 샤프 비율
            excess_return = target_return - risk_free_rate
            sharpe_ratio = excess_return / optimal_std
            
            # 효율적 프론티어 점들
            target_returns = np.linspace(min(mean_returns), max(mean_returns), 50)
            efficient_frontier = []
            
            for target in target_returns:
                constraints_ef = [
                    {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
                    {'type': 'eq', 'fun': lambda w: w @ mean_returns - target}
                ]
                
                result_ef = optimize.minimize(
                    minimize_variance, initial_weights,
                    method='SLSQP', bounds=bounds, constraints=constraints_ef
                )
                
                if result_ef.success:
                    efficient_frontier.append({
                        'target_return': target,
                        'optimal_risk': np.sqrt(result_ef.fun),
                        'weights': result_ef.x
                    })
            
            return {
                'optimal_weights': optimal_weights,
                'expected_return': target_return,
                'optimal_risk': optimal_std,
                'sharpe_ratio': sharpe_ratio,
                'efficient_frontier': efficient_frontier,
                'covariance_matrix': cov_matrix,
                'mean_returns': mean_returns,
                'success': True
            }
        else:
            return {'success': False, 'message': result.message}

class StochasticModeling:
    """확률적 모델링 클래스"""
    
    @staticmethod
    def geometric_brownian_motion(S0: float, mu: float, sigma: float, 
                                 T: float, dt: float = 0.01, num_paths: int = 100) -> Dict:
        """기하 브라운 운동 시뮬레이션"""
        N = int(T / dt)
        t = np.linspace(0, T, N + 1)
        
        # 다중 경로 시뮬레이션
        paths = np.zeros((num_paths, N + 1))
        paths[:, 0] = S0
        
        for i in range(N):
            # 정규분포 증분
            dW = np.random.normal(0, np.sqrt(dt), num_paths)
            
            # 기하 브라운 운동: dS = μS dt + σS dW
            paths[:, i + 1] = paths[:, i] * (1 + mu * dt + sigma * dW)
        
        # 통계 분석
        final_values = paths[:, -1]
        mean_final = np.mean(final_values)
        std_final = np.std(final_values)
        
        # 해석적 통계
        analytic_mean = S0 * np.exp(mu * T)
        analytic_var = S0**2 * np.exp(2 * mu * T) * (np.exp(sigma**2 * T) - 1)
        analytic_std = np.sqrt(analytic_var)
        
        # VaR 계산 (95% 신뢰수준)
        var_95 = np.percentile(final_values, 5)
        expected_shortfall = np.mean(final_values[final_values <= var_95])
        
        return {
            't_values': t,
            'paths': paths,
            'final_values': final_values,
            'simulated_mean': mean_final,
            'simulated_std': std_final,
            'analytic_mean': analytic_mean,
            'analytic_std': analytic_std,
            'var_95': var_95,
            'expected_shortfall': expected_shortfall,
            'num_paths': num_paths,
            'parameters': {'S0': S0, 'mu': mu, 'sigma': sigma, 'T': T}
        }
    
    @staticmethod
    def markov_chain_analysis(transition_matrix: np.ndarray, initial_distribution: np.ndarray,
                             num_steps: int = 100) -> Dict:
        """마르코프 체인 분석"""
        P = transition_matrix
        n_states = P.shape[0]
        
        # 상태 확률 진화
        distributions = [initial_distribution.copy()]
        current_dist = initial_distribution.copy()
        
        for _ in range(num_steps):
            current_dist = current_dist @ P
            distributions.append(current_dist.copy())
        
        distributions = np.array(distributions)
        
        # 정상분포 계산
        try:
            eigenvals, eigenvecs = linalg.eig(P.T)
            
            # 고유값 1에 대응하는 고유벡터 찾기
            stationary_idx = np.argmin(np.abs(eigenvals - 1))
            stationary_eigenvec = np.real(eigenvecs[:, stationary_idx])
            
            # 정규화
            stationary_distribution = stationary_eigenvec / np.sum(stationary_eigenvec)
            
            # 수렴성 확인
            convergence_error = np.linalg.norm(distributions[-1] - stationary_distribution)
            
        except:
            stationary_distribution = None
            convergence_error = None
        
        # 흡수 상태와 임시 상태 분석
        absorbing_states = []
        for i in range(n_states):
            if P[i, i] == 1 and np.sum(P[i, :]) == 1:
                absorbing_states.append(i)
        
        # 기본 행렬 (임시 상태들 사이의 전이)
        if len(absorbing_states) < n_states:
            transient_states = [i for i in range(n_states) if i not in absorbing_states]
            if transient_states:
                Q = P[np.ix_(transient_states, transient_states)]
                fundamental_matrix = linalg.inv(np.eye(len(transient_states)) - Q)
                
                # 흡수 확률
                R = P[np.ix_(transient_states, absorbing_states)]
                absorption_probabilities = fundamental_matrix @ R
            else:
                fundamental_matrix = None
                absorption_probabilities = None
        else:
            fundamental_matrix = None
            absorption_probabilities = None
        
        return {
            'transition_matrix': P,
            'state_distributions': distributions,
            'stationary_distribution': stationary_distribution,
            'convergence_error': convergence_error,
            'absorbing_states': absorbing_states,
            'fundamental_matrix': fundamental_matrix,
            'absorption_probabilities': absorption_probabilities,
            'num_steps': num_steps
        }

class NetworkModeling:
    """네트워크 모델링 클래스"""
    
    @staticmethod
    def epidemics_on_networks(G: nx.Graph, beta: float, gamma: float, 
                             initial_infected: List[int], num_steps: int = 100) -> Dict:
        """네트워크상의 전염병 확산"""
        nodes = list(G.nodes())
        n = len(nodes)
        
        # 상태: 0=Susceptible, 1=Infected, 2=Recovered
        states = np.zeros((num_steps + 1, n))
        
        # 초기 상태
        for node in initial_infected:
            if node in nodes:
                idx = nodes.index(node)
                states[0, idx] = 1
        
        # 시뮬레이션
        for t in range(num_steps):
            new_states = states[t].copy()
            
            for i, node in enumerate(nodes):
                if states[t, i] == 0:  # Susceptible
                    # 감염된 이웃들
                    infected_neighbors = 0
                    for neighbor in G.neighbors(node):
                        neighbor_idx = nodes.index(neighbor)
                        if states[t, neighbor_idx] == 1:
                            infected_neighbors += 1
                    
                    # 감염 확률
                    infection_prob = 1 - (1 - beta)**infected_neighbors
                    if np.random.random() < infection_prob:
                        new_states[i] = 1
                
                elif states[t, i] == 1:  # Infected
                    # 회복 확률
                    if np.random.random() < gamma:
                        new_states[i] = 2
            
            states[t + 1] = new_states
        
        # 통계 계산
        S_counts = np.sum(states == 0, axis=1)
        I_counts = np.sum(states == 1, axis=1)
        R_counts = np.sum(states == 2, axis=1)
        
        # 기본재생산수 (네트워크 버전)
        avg_degree = np.mean([G.degree(node) for node in nodes])
        R0_network = beta * avg_degree / gamma
        
        # 최종 감염 크기
        final_attack_rate = R_counts[-1] / n
        
        return {
            'time_steps': np.arange(num_steps + 1),
            'susceptible_counts': S_counts,
            'infected_counts': I_counts,
            'recovered_counts': R_counts,
            'states_evolution': states,
            'R0_network': R0_network,
            'final_attack_rate': final_attack_rate,
            'peak_infected': np.max(I_counts),
            'network_properties': {
                'num_nodes': n,
                'num_edges': G.number_of_edges(),
                'average_degree': avg_degree,
                'clustering_coefficient': nx.average_clustering(G)
            }
        }
    
    @staticmethod
    def page_rank_analysis(G: nx.DiGraph, alpha: float = 0.85, max_iterations: int = 100,
                          tolerance: float = 1e-8) -> Dict:
        """PageRank 알고리즘"""
        nodes = list(G.nodes())
        n = len(nodes)
        
        # 인접행렬
        A = nx.adjacency_matrix(G, nodelist=nodes).toarray()
        
        # 전이행렬 구성
        out_degrees = np.sum(A, axis=1)
        
        # dangling nodes 처리
        dangling_nodes = (out_degrees == 0)
        
        # 열확률행렬 M
        M = np.zeros((n, n))
        for i in range(n):
            if out_degrees[i] > 0:
                M[i, :] = A[i, :] / out_degrees[i]
            else:
                M[i, :] = 1 / n  # 균등분포로 점프
        
        # PageRank 반복: r = αM^T r + (1-α)e/n
        r = np.ones(n) / n  # 초기 균등분포
        
        iterations = []
        for i in range(max_iterations):
            r_new = alpha * M.T @ r + (1 - alpha) / n
            
            # 수렴 확인
            convergence_error = np.linalg.norm(r_new - r, ord=1)
            iterations.append({
                'iteration': i,
                'pagerank_vector': r.copy(),
                'convergence_error': convergence_error
            })
            
            if convergence_error < tolerance:
                r = r_new
                break
            
            r = r_new
        
        # 결과 정렬
        node_rankings = []
        for i, node in enumerate(nodes):
            node_rankings.append({
                'node': node,
                'pagerank_score': r[i],
                'rank': None
            })
        
        # 점수에 따라 정렬
        node_rankings.sort(key=lambda x: x['pagerank_score'], reverse=True)
        for rank, item in enumerate(node_rankings):
            item['rank'] = rank + 1
        
        return {
            'pagerank_vector': r,
            'node_rankings': node_rankings,
            'convergence_iterations': len(iterations),
            'final_convergence_error': iterations[-1]['convergence_error'] if iterations else None,
            'damping_factor': alpha,
            'network_properties': {
                'num_nodes': n,
                'num_edges': G.number_of_edges(),
                'is_strongly_connected': nx.is_strongly_connected(G)
            }
        }

class UncertaintyQuantification:
    """불확실성 정량화 클래스"""
    
    @staticmethod
    def monte_carlo_uncertainty_propagation(model_func: Callable, 
                                           parameter_distributions: Dict,
                                           num_samples: int = 10000) -> Dict:
        """몬테카를로를 통한 불확실성 전파"""
        # 매개변수 샘플링
        parameter_samples = {}
        
        for param_name, distribution in parameter_distributions.items():
            if distribution['type'] == 'normal':
                samples = np.random.normal(
                    distribution['mean'], 
                    distribution['std'], 
                    num_samples
                )
            elif distribution['type'] == 'uniform':
                samples = np.random.uniform(
                    distribution['low'], 
                    distribution['high'], 
                    num_samples
                )
            elif distribution['type'] == 'lognormal':
                samples = np.random.lognormal(
                    distribution['mean'], 
                    distribution['sigma'], 
                    num_samples
                )
            else:
                samples = np.ones(num_samples) * distribution.get('value', 1.0)
            
            parameter_samples[param_name] = samples
        
        # 모델 실행
        model_outputs = []
        
        for i in range(num_samples):
            # i번째 매개변수 조합
            params = {name: samples[i] for name, samples in parameter_samples.items()}
            
            try:
                output = model_func(**params)
                model_outputs.append(output)
            except Exception:
                model_outputs.append(np.nan)
        
        # NaN 제거
        valid_outputs = [out for out in model_outputs if not np.isnan(out)]
        valid_outputs = np.array(valid_outputs)
        
        if len(valid_outputs) == 0:
            return {'error': '유효한 모델 출력이 없습니다'}
        
        # 통계 분석
        mean_output = np.mean(valid_outputs)
        std_output = np.std(valid_outputs)
        
        # 분위수
        percentiles = [5, 25, 50, 75, 95]
        quantiles = np.percentile(valid_outputs, percentiles)
        
        # 민감도 분석 (Pearson 상관계수)
        sensitivity_analysis = {}
        for param_name, param_samples in parameter_samples.items():
            valid_param_samples = param_samples[:len(valid_outputs)]
            correlation = np.corrcoef(valid_param_samples, valid_outputs)[0, 1]
            sensitivity_analysis[param_name] = {
                'correlation': correlation,
                'rank_correlation': stats.spearmanr(valid_param_samples, valid_outputs)[0]
            }
        
        return {
            'parameter_samples': parameter_samples,
            'model_outputs': valid_outputs,
            'statistics': {
                'mean': mean_output,
                'std': std_output,
                'min': np.min(valid_outputs),
                'max': np.max(valid_outputs),
                'quantiles': dict(zip(percentiles, quantiles))
            },
            'sensitivity_analysis': sensitivity_analysis,
            'num_valid_samples': len(valid_outputs),
            'success_rate': len(valid_outputs) / num_samples
        }
    
    @staticmethod
    def polynomial_chaos_expansion(model_func: Callable, param_ranges: Dict,
                                  max_degree: int = 3, num_collocation_points: int = 100) -> Dict:
        """다항식 혼돈 전개"""
        param_names = list(param_ranges.keys())
        num_params = len(param_names)
        
        # 콜로케이션 점 생성 (가우스 포인트들)
        collocation_points = []
        weights = []
        
        # 1차원 가우스-에르미트 점들
        gauss_points, gauss_weights = special.roots_hermite(num_collocation_points**(1/num_params))
        
        # 텐서 곱으로 다차원 확장 (간단한 경우만)
        if num_params == 1:
            # 1차원
            for i, (point, weight) in enumerate(zip(gauss_points, gauss_weights)):
                # [-1, 1]로 스케일링
                scaled_point = point / np.sqrt(2)
                
                # 매개변수 범위로 변환
                param_value = param_ranges[param_names[0]]['min'] + 0.5 * (scaled_point + 1) * (
                    param_ranges[param_names[0]]['max'] - param_ranges[param_names[0]]['min']
                )
                
                collocation_points.append({param_names[0]: param_value})
                weights.append(weight)
        
        elif num_params == 2:
            # 2차원 (부분집합만)
            grid_size = int(np.sqrt(num_collocation_points))
            indices = np.random.choice(len(gauss_points), size=(grid_size, 2), replace=True)
            
            for i in range(grid_size):
                point_dict = {}
                weight_product = 1.0
                
                for j, param_name in enumerate(param_names):
                    idx = indices[i, j]
                    point = gauss_points[idx] / np.sqrt(2)
                    weight = gauss_weights[idx]
                    
                    # 매개변수 범위로 변환
                    param_value = param_ranges[param_name]['min'] + 0.5 * (point + 1) * (
                        param_ranges[param_name]['max'] - param_ranges[param_name]['min']
                    )
                    
                    point_dict[param_name] = param_value
                    weight_product *= weight
                
                collocation_points.append(point_dict)
                weights.append(weight_product)
        
        else:
            return {'error': '3개 이상 매개변수는 미구현'}
        
        # 모델 평가
        model_evaluations = []
        for point in collocation_points:
            try:
                output = model_func(**point)
                model_evaluations.append(output)
            except Exception:
                model_evaluations.append(np.nan)
        
        # 유효한 평가들만 사용
        valid_evaluations = [eval for eval in model_evaluations if not np.isnan(eval)]
        
        if len(valid_evaluations) < 3:
            return {'error': '충분한 유효 평가가 없습니다'}
        
        # 통계 모멘트 추정
        mean_estimate = np.mean(valid_evaluations)
        variance_estimate = np.var(valid_evaluations)
        
        # 매개변수별 주효과 (1차 Sobol 지수 근사)
        main_effects = {}
        for param_name in param_names:
            # 간단한 분산 분해 (부분 분산)
            param_values = [point[param_name] for point in collocation_points[:len(valid_evaluations)]]
            correlation = np.corrcoef(param_values, valid_evaluations)[0, 1]**2
            main_effects[param_name] = correlation
        
        return {
            'collocation_points': collocation_points,
            'model_evaluations': valid_evaluations,
            'mean_estimate': mean_estimate,
            'variance_estimate': variance_estimate,
            'std_estimate': np.sqrt(variance_estimate),
            'main_effects': main_effects,
            'num_evaluations': len(valid_evaluations)
        }

class MultiscaleModeling:
    """다중스케일 모델링 클래스"""
    
    @staticmethod
    def homogenization_1d(epsilon: float, periodic_coefficient: Callable,
                         num_periods: int = 10, points_per_period: int = 20) -> Dict:
        """1차원 균일화 문제"""
        # 미세구조 영역
        x_micro = np.linspace(0, num_periods, num_periods * points_per_period)
        
        # 주기적 계수
        a_micro = np.array([periodic_coefficient(xi / epsilon) for xi in x_micro])
        
        # 효과적 계수 계산 (조화평균)
        # ∫₀¹ 1/a(y) dy의 역수
        period_length = x_micro[points_per_period] - x_micro[0]
        y_period = np.linspace(0, 1, points_per_period)
        a_period = np.array([periodic_coefficient(yi) for yi in y_period])
        
        # 조화평균을 통한 효과적 계수
        a_effective_harmonic = 1 / np.mean(1 / a_period)
        
        # 산술평균
        a_effective_arithmetic = np.mean(a_period)
        
        # 미세구조와 거시구조 비교
        L = x_micro[-1] - x_micro[0]
        
        # 거시 문제의 해석적 해 (선형 경계값 문제)
        def macroscopic_solution(x, a_eff):
            return x / L  # u(x) = x/L for boundary conditions u(0)=0, u(L)=1
        
        x_macro = np.linspace(0, L, 100)
        u_macro_harmonic = macroscopic_solution(x_macro, a_effective_harmonic)
        u_macro_arithmetic = macroscopic_solution(x_macro, a_effective_arithmetic)
        
        return {
            'x_micro': x_micro,
            'coefficient_micro': a_micro,
            'effective_coefficient_harmonic': a_effective_harmonic,
            'effective_coefficient_arithmetic': a_effective_arithmetic,
            'x_macro': x_macro,
            'macroscopic_solution_harmonic': u_macro_harmonic,
            'macroscopic_solution_arithmetic': u_macro_arithmetic,
            'epsilon': epsilon,
            'homogenization_error': abs(a_effective_harmonic - a_effective_arithmetic) / a_effective_harmonic
        }

class ModelValidation:
    """모델 검증 클래스"""
    
    @staticmethod
    def cross_validation_analysis(X: np.ndarray, y: np.ndarray, 
                                 model_func: Callable, k_folds: int = 5) -> Dict:
        """k-겹 교차검증"""
        n_samples = X.shape[0]
        fold_size = n_samples // k_folds
        
        fold_results = []
        
        for fold in range(k_folds):
            # 훈련/검증 분할
            start_idx = fold * fold_size
            end_idx = start_idx + fold_size if fold < k_folds - 1 else n_samples
            
            test_indices = list(range(start_idx, end_idx))
            train_indices = [i for i in range(n_samples) if i not in test_indices]
            
            X_train, X_test = X[train_indices], X[test_indices]
            y_train, y_test = y[train_indices], y[test_indices]
            
            # 모델 훈련과 예측
            try:
                model = model_func(X_train, y_train)
                y_pred = model['predict'](X_test)
                
                # 성능 지표
                mse = np.mean((y_test - y_pred)**2)
                rmse = np.sqrt(mse)
                mae = np.mean(np.abs(y_test - y_pred))
                
                if np.var(y_test) > 1e-10:
                    r2 = 1 - mse / np.var(y_test)
                else:
                    r2 = 0
                
                fold_results.append({
                    'fold': fold,
                    'mse': mse,
                    'rmse': rmse,
                    'mae': mae,
                    'r2': r2,
                    'test_size': len(y_test),
                    'predictions': y_pred,
                    'actuals': y_test
                })
                
            except Exception as e:
                fold_results.append({
                    'fold': fold,
                    'error': str(e)
                })
        
        # 전체 통계
        valid_folds = [result for result in fold_results if 'error' not in result]
        
        if valid_folds:
            cv_metrics = {
                'mean_mse': np.mean([result['mse'] for result in valid_folds]),
                'std_mse': np.std([result['mse'] for result in valid_folds]),
                'mean_rmse': np.mean([result['rmse'] for result in valid_folds]),
                'mean_mae': np.mean([result['mae'] for result in valid_folds]),
                'mean_r2': np.mean([result['r2'] for result in valid_folds]),
                'std_r2': np.std([result['r2'] for result in valid_folds])
            }
        else:
            cv_metrics = {'error': '모든 폴드에서 실패'}
        
        return {
            'fold_results': fold_results,
            'cv_metrics': cv_metrics,
            'k_folds': k_folds,
            'num_valid_folds': len(valid_folds)
        }
    
    @staticmethod
    def sensitivity_analysis_sobol(model_func: Callable, parameter_ranges: Dict,
                                  num_samples: int = 1000) -> Dict:
        """Sobol 민감도 분석"""
        param_names = list(parameter_ranges.keys())
        num_params = len(param_names)
        
        # Saltelli 샘플링 (2개 독립 행렬)
        A = np.random.random((num_samples, num_params))
        B = np.random.random((num_samples, num_params))
        
        # 매개변수 범위로 스케일링
        for i, param_name in enumerate(param_names):
            param_range = parameter_ranges[param_name]
            A[:, i] = param_range['min'] + A[:, i] * (param_range['max'] - param_range['min'])
            B[:, i] = param_range['min'] + B[:, i] * (param_range['max'] - param_range['min'])
        
        # AB_i 행렬들 생성 (i번째 열만 B에서)
        AB_matrices = []
        for i in range(num_params):
            AB_i = A.copy()
            AB_i[:, i] = B[:, i]
            AB_matrices.append(AB_i)
        
        # 모델 평가
        def evaluate_matrix(matrix):
            outputs = []
            for row in matrix:
                params = {param_names[j]: row[j] for j in range(num_params)}
                try:
                    output = model_func(**params)
                    outputs.append(output)
                except:
                    outputs.append(np.nan)
            return np.array(outputs)
        
        f_A = evaluate_matrix(A)
        f_B = evaluate_matrix(B)
        f_AB = [evaluate_matrix(AB_i) for AB_i in AB_matrices]
        
        # NaN 제거
        valid_mask = ~(np.isnan(f_A) | np.isnan(f_B))
        f_A_valid = f_A[valid_mask]
        f_B_valid = f_B[valid_mask]
        
        # Sobol 지수 계산
        V = np.var(np.concatenate([f_A_valid, f_B_valid]))  # 전체 분산
        
        first_order_indices = {}
        total_order_indices = {}
        
        for i, param_name in enumerate(param_names):
            f_AB_i_valid = f_AB[i][valid_mask]
            
            # 1차 Sobol 지수: S_i = V_i / V
            V_i = np.mean(f_B_valid * (f_AB_i_valid - f_A_valid))
            S_i = V_i / V if V > 1e-12 else 0
            
            # 전체 Sobol 지수: ST_i = 1 - V_{~i} / V
            V_minus_i = np.mean(f_A_valid * (f_AB_i_valid - f_B_valid))
            ST_i = 1 - V_minus_i / V if V > 1e-12 else 0
            
            first_order_indices[param_name] = max(0, S_i)  # 음수 방지
            total_order_indices[param_name] = min(1, max(0, ST_i))  # [0,1] 범위
        
        return {
            'first_order_indices': first_order_indices,
            'total_order_indices': total_order_indices,
            'total_variance': V,
            'num_valid_samples': len(f_A_valid),
            'parameter_importance_ranking': sorted(
                first_order_indices.items(), 
                key=lambda x: x[1], 
                reverse=True
            )
        }

class AppliedMathematicsVisualizer:
    """응용수학 시각화 클래스"""
    
    def __init__(self):
        self.fig_size = (16, 12)
    
    def plot_dynamical_system_analysis(self, system_data: Dict) -> plt.Figure:
        """동역학 시스템 분석 시각화"""
        fig, axes = plt.subplots(2, 2, figsize=self.fig_size)
        
        # 위상 초상화
        if 'phase_portrait' in system_data:
            pp_data = system_data['phase_portrait']
            
            # 벡터장
            X, Y = pp_data['X'], pp_data['Y']
            DX, DY = pp_data['DX'], pp_data['DY']
            
            # 벡터장 정규화 (시각화용)
            magnitude = np.sqrt(DX**2 + DY**2)
            magnitude[magnitude == 0] = 1  # 0으로 나누기 방지
            
            axes[0, 0].quiver(X, Y, DX/magnitude, DY/magnitude, 
                             magnitude, cmap='viridis', alpha=0.6)
            
            # 궤적들
            for traj in pp_data['trajectories']:
                forward_traj = traj['forward_trajectory']
                backward_traj = traj['backward_trajectory']
                
                axes[0, 0].plot(forward_traj[:, 0], forward_traj[:, 1], 'b-', alpha=0.7, linewidth=1)
                axes[0, 0].plot(backward_traj[:, 0], backward_traj[:, 1], 'b-', alpha=0.7, linewidth=1)
                
                # 시작점 표시
                axes[0, 0].scatter(traj['initial_point'][0], traj['initial_point'][1], 
                                  c='red', s=30, zorder=5)
            
            axes[0, 0].set_xlabel('x')
            axes[0, 0].set_ylabel('y')
            axes[0, 0].set_title('Phase Portrait')
            axes[0, 0].grid(True, alpha=0.3)
        
        # 평형점 안정성
        if 'equilibrium_analysis' in system_data:
            eq_data = system_data['equilibrium_analysis']
            
            stability_types = [eq['stability'] for eq in eq_data]
            stability_counts = {stype: stability_types.count(stype) for stype in set(stability_types)}
            
            axes[0, 1].bar(stability_counts.keys(), stability_counts.values(), alpha=0.7)
            axes[0, 1].set_xlabel('Stability Type')
            axes[0, 1].set_ylabel('Count')
            axes[0, 1].set_title('Equilibrium Point Stability')
            axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 고유값 분포
        if 'eigenvalue_analysis' in system_data:
            eig_data = system_data['eigenvalue_analysis']
            
            for eq_idx, eq_result in enumerate(eig_data):
                eigenvals = eq_result['eigenvalues']
                axes[1, 0].scatter(np.real(eigenvals), np.imag(eigenvals), 
                                  s=100, label=f'Equilibrium {eq_idx+1}', alpha=0.7)
            
            # 안정성 영역 (실부 < 0)
            axes[1, 0].axvline(x=0, color='red', linestyle='--', alpha=0.5, label='Stability boundary')
            axes[1, 0].set_xlabel('Real Part')
            axes[1, 0].set_ylabel('Imaginary Part')
            axes[1, 0].set_title('Eigenvalue Distribution')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # 시간 시계열 (대표적인 궤적)
        if 'time_series' in system_data:
            ts_data = system_data['time_series']
            
            axes[1, 1].plot(ts_data['t'], ts_data['x'], 'b-', label='x(t)', linewidth=2)
            axes[1, 1].plot(ts_data['t'], ts_data['y'], 'r-', label='y(t)', linewidth=2)
            axes[1, 1].set_xlabel('Time')
            axes[1, 1].set_ylabel('State Variables')
            axes[1, 1].set_title('Time Evolution')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_biological_models(self, bio_data: Dict) -> plt.Figure:
        """생물학적 모델 시각화"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        # 로지스틱 성장
        if 'logistic_growth' in bio_data:
            lg_data = bio_data['logistic_growth']
            
            axes[0, 0].plot(lg_data['t_values'], lg_data['population'], 'b-', 
                           label='Numerical', linewidth=2)
            axes[0, 0].plot(lg_data['t_values'], lg_data['analytic_solution'], 'r--', 
                           label='Analytic', linewidth=2)
            axes[0, 0].axhline(y=lg_data['carrying_capacity'], color='green', 
                              linestyle=':', label='Carrying Capacity')
            axes[0, 0].axvline(x=lg_data['inflection_time'], color='orange', 
                              linestyle=':', label='Inflection Point')
            
            axes[0, 0].set_xlabel('Time')
            axes[0, 0].set_ylabel('Population')
            axes[0, 0].set_title('Logistic Growth Model')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
        
        # SIR 모델
        if 'sir_model' in bio_data:
            sir_data = bio_data['sir_model']
            
            axes[0, 1].plot(sir_data['t_values'], sir_data['S'], 'b-', label='Susceptible', linewidth=2)
            axes[0, 1].plot(sir_data['t_values'], sir_data['I'], 'r-', label='Infected', linewidth=2)
            axes[0, 1].plot(sir_data['t_values'], sir_data['R'], 'g-', label='Recovered', linewidth=2)
            
            axes[0, 1].axvline(x=sir_data['peak_time'], color='red', 
                              linestyle='--', alpha=0.7, label='Peak')
            axes[0, 1].set_xlabel('Time')
            axes[0, 1].set_ylabel('Population')
            axes[0, 1].set_title(f'SIR Model (R₀ = {sir_data["R0"]:.2f})')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
        
        # Lotka-Volterra 위상공간
        if 'lotka_volterra' in bio_data:
            lv_data = bio_data['lotka_volterra']
            
            axes[0, 2].plot(lv_data['prey'], lv_data['predator'], 'purple', linewidth=2)
            axes[0, 2].scatter(lv_data['prey'][0], lv_data['predator'][0], 
                              c='green', s=100, label='Start', zorder=5)
            axes[0, 2].set_xlabel('Prey Population')
            axes[0, 2].set_ylabel('Predator Population')
            axes[0, 2].set_title('Lotka-Volterra Phase Space')
            axes[0, 2].legend()
            axes[0, 2].grid(True, alpha=0.3)
        
        # 시간 시계열들
        if 'lotka_volterra' in bio_data:
            lv_data = bio_data['lotka_volterra']
            
            axes[1, 0].plot(lv_data['t_values'], lv_data['prey'], 'b-', 
                           label='Prey', linewidth=2)
            axes[1, 0].plot(lv_data['t_values'], lv_data['predator'], 'r-', 
                           label='Predator', linewidth=2)
            axes[1, 0].set_xlabel('Time')
            axes[1, 0].set_ylabel('Population')
            axes[1, 0].set_title('Predator-Prey Dynamics')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # 보존량 확인
        if 'lotka_volterra' in bio_data and 'conserved_quantity' in bio_data['lotka_volterra']:
            lv_data = bio_data['lotka_volterra']
            
            axes[1, 1].plot(lv_data['t_values'], lv_data['conserved_quantity'], 'g-', linewidth=2)
            axes[1, 1].set_xlabel('Time')
            axes[1, 1].set_ylabel('Hamiltonian')
            axes[1, 1].set_title(f'Conservation Law (error: {lv_data["conservation_error"]:.2e})')
            axes[1, 1].grid(True, alpha=0.3)
        
        # 매개변수 공간 (R₀ vs 최종 공격률)
        if 'sir_model' in bio_data:
            sir_data = bio_data['sir_model']
            
            # 다양한 R₀ 값에서 최종 공격률 계산
            R0_values = np.linspace(0.5, 3.0, 20)
            final_attack_rates = []
            
            for R0 in R0_values:
                if R0 > 1:
                    # 최종 크기 방정식의 수치해
                    def final_size_eq(s):
                        return s + np.log(s) - (1 - R0)
                    
                    try:
                        s_inf = optimize.fsolve(final_size_eq, 0.1)[0]
                        attack_rate = 1 - s_inf
                    except:
                        attack_rate = 0
                else:
                    attack_rate = 0
                
                final_attack_rates.append(attack_rate)
            
            axes[1, 2].plot(R0_values, final_attack_rates, 'purple', linewidth=3)
            axes[1, 2].axvline(x=1, color='red', linestyle='--', alpha=0.7, label='Epidemic threshold')
            axes[1, 2].scatter([sir_data['R0']], [sir_data['final_attack_rate']], 
                              c='red', s=100, label='Current model', zorder=5)
            axes[1, 2].set_xlabel('Basic Reproduction Number R₀')
            axes[1, 2].set_ylabel('Final Attack Rate')
            axes[1, 2].set_title('Epidemic Final Size Relation')
            axes[1, 2].legend()
            axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_stochastic_models(self, stoch_data: Dict) -> plt.Figure:
        """확률적 모델 시각화"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        # 기하 브라운 운동 경로들
        if 'gbm' in stoch_data:
            gbm_data = stoch_data['gbm']
            
            # 일부 경로만 플롯 (가독성을 위해)
            num_plot_paths = min(20, gbm_data['num_paths'])
            for i in range(num_plot_paths):
                axes[0, 0].plot(gbm_data['t_values'], gbm_data['paths'][i], 
                               alpha=0.3, linewidth=1)
            
            # 평균 경로
            mean_path = np.mean(gbm_data['paths'], axis=0)
            axes[0, 0].plot(gbm_data['t_values'], mean_path, 'r-', 
                           linewidth=3, label='Sample Mean')
            
            # 해석적 평균
            analytic_mean = gbm_data['parameters']['S0'] * np.exp(
                gbm_data['parameters']['mu'] * gbm_data['t_values']
            )
            axes[0, 0].plot(gbm_data['t_values'], analytic_mean, 'k--', 
                           linewidth=2, label='Theoretical Mean')
            
            axes[0, 0].set_xlabel('Time')
            axes[0, 0].set_ylabel('Asset Price')
            axes[0, 0].set_title('Geometric Brownian Motion Paths')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
        
        # 최종값 분포
        if 'gbm' in stoch_data:
            gbm_data = stoch_data['gbm']
            
            axes[0, 1].hist(gbm_data['final_values'], bins=30, alpha=0.7, 
                           density=True, label='Simulated')
            
            # 이론적 분포 (로그정규분포)
            x_theory = np.linspace(min(gbm_data['final_values']), 
                                  max(gbm_data['final_values']), 100)
            
            # 로그정규분포 매개변수
            S0 = gbm_data['parameters']['S0']
            mu = gbm_data['parameters']['mu']
            sigma = gbm_data['parameters']['sigma']
            T = gbm_data['parameters']['T']
            
            # 로그정규분포: ln(S_T) ~ N(ln(S0) + (μ - σ²/2)T, σ²T)
            mean_log = np.log(S0) + (mu - sigma**2/2) * T
            std_log = sigma * np.sqrt(T)
            
            pdf_theory = stats.lognorm.pdf(x_theory, s=std_log, scale=np.exp(mean_log))
            axes[0, 1].plot(x_theory, pdf_theory, 'r-', linewidth=2, label='Theoretical')
            
            axes[0, 1].set_xlabel('Final Asset Price')
            axes[0, 1].set_ylabel('Probability Density')
            axes[0, 1].set_title('Final Value Distribution')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
        
        # 마르코프 체인 상태 진화
        if 'markov_chain' in stoch_data:
            mc_data = stoch_data['markov_chain']
            
            distributions = mc_data['state_distributions']
            time_steps = range(len(distributions))
            
            for state in range(distributions.shape[1]):
                axes[0, 2].plot(time_steps, distributions[:, state], 
                               label=f'State {state}', linewidth=2)
            
            if mc_data['stationary_distribution'] is not None:
                for state, prob in enumerate(mc_data['stationary_distribution']):
                    axes[0, 2].axhline(y=prob, color=f'C{state}', 
                                      linestyle='--', alpha=0.5)
            
            axes[0, 2].set_xlabel('Time Step')
            axes[0, 2].set_ylabel('State Probability')
            axes[0, 2].set_title('Markov Chain Evolution')
            axes[0, 2].legend()
            axes[0, 2].grid(True, alpha=0.3)
        
        # 불확실성 정량화
        if 'uncertainty_quantification' in stoch_data:
            uq_data = stoch_data['uncertainty_quantification']
            
            if 'model_outputs' in uq_data:
                axes[1, 0].hist(uq_data['model_outputs'], bins=30, alpha=0.7, density=True)
                
                # 통계 정보
                stats_info = uq_data['statistics']
                axes[1, 0].axvline(x=stats_info['mean'], color='red', 
                                  linestyle='-', linewidth=2, label='Mean')
                axes[1, 0].axvline(x=stats_info['mean'] - stats_info['std'], 
                                  color='orange', linestyle='--', label='±1σ')
                axes[1, 0].axvline(x=stats_info['mean'] + stats_info['std'], 
                                  color='orange', linestyle='--')
                
                axes[1, 0].set_xlabel('Model Output')
                axes[1, 0].set_ylabel('Probability Density')
                axes[1, 0].set_title('Uncertainty Propagation')
                axes[1, 0].legend()
                axes[1, 0].grid(True, alpha=0.3)
        
        # 민감도 분석
        if 'sensitivity_analysis' in stoch_data:
            sens_data = stoch_data['sensitivity_analysis']
            
            if 'first_order_indices' in sens_data:
                params = list(sens_data['first_order_indices'].keys())
                first_order = list(sens_data['first_order_indices'].values())
                total_order = list(sens_data['total_order_indices'].values())
                
                x_pos = np.arange(len(params))
                width = 0.35
                
                axes[1, 1].bar(x_pos - width/2, first_order, width, 
                              label='First Order', alpha=0.7)
                axes[1, 1].bar(x_pos + width/2, total_order, width, 
                              label='Total Order', alpha=0.7)
                
                axes[1, 1].set_xlabel('Parameters')
                axes[1, 1].set_ylabel('Sobol Index')
                axes[1, 1].set_title('Sensitivity Analysis')
                axes[1, 1].set_xticks(x_pos)
                axes[1, 1].set_xticklabels(params, rotation=45)
                axes[1, 1].legend()
                axes[1, 1].grid(True, alpha=0.3)
        
        # 네트워크 전염병
        if 'network_epidemics' in stoch_data:
            net_epi_data = stoch_data['network_epidemics']
            
            axes[1, 2].plot(net_epi_data['time_steps'], net_epi_data['susceptible_counts'], 
                           'b-', label='Susceptible', linewidth=2)
            axes[1, 2].plot(net_epi_data['time_steps'], net_epi_data['infected_counts'], 
                           'r-', label='Infected', linewidth=2)
            axes[1, 2].plot(net_epi_data['time_steps'], net_epi_data['recovered_counts'], 
                           'g-', label='Recovered', linewidth=2)
            
            axes[1, 2].set_xlabel('Time Step')
            axes[1, 2].set_ylabel('Number of Nodes')
            axes[1, 2].set_title(f'Network Epidemics (R₀ = {net_epi_data["R0_network"]:.2f})')
            axes[1, 2].legend()
            axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig

# 종합적인 응용수학 시연
def demonstrate_applied_mathematics():
    """응용수학과 수학모델링 종합 시연"""
    print("=== Day 63: 응용수학과 수학모델링 시연 ===\n")
    
    # 1. 동역학 시스템 분석
    print("1. 동역학 시스템과 안정성 분석")
    print("-" * 50)
    
    # 반 데르 폴 진동자
    def van_der_pol(state):
        x, y = state
        mu = 1.0  # 비선형 매개변수
        return np.array([y, mu * (1 - x**2) * y - x])
    
    def van_der_pol_jacobian(state):
        x, y = state
        mu = 1.0
        return np.array([[0, 1], [-2*mu*x*y - 1, mu*(1 - x**2)]])
    
    vdp_system = DynamicalSystem(van_der_pol, van_der_pol_jacobian)
    
    # 평형점 찾기
    equilibria_result = vdp_system.find_equilibria([(-3, 3), (-3, 3)])
    print(f"발견된 평형점 수: {equilibria_result['num_found']}")
    
    if equilibria_result['equilibria']:
        eq_point = equilibria_result['equilibria'][0]['point']
        stability_result = vdp_system.stability_analysis(eq_point)
        print(f"평형점: {eq_point}")
        print(f"안정성: {stability_result['stability']}")
        print(f"분류: {stability_result['classification']}")
    
    # 위상 초상화
    phase_portrait = vdp_system.phase_portrait((-3, 3), (-3, 3), grid_density=15)
    print()
    
    # 2. 생물학적 모델링
    print("2. 생물학적 모델링")
    print("-" * 30)
    
    # 로지스틱 성장
    logistic_result = BiologicalModeling.logistic_growth_model(
        r=0.1, K=1000, N0=50, t_max=50
    )
    print(f"운반능력: {logistic_result['carrying_capacity']}")
    print(f"변곡점 시간: {logistic_result['inflection_time']:.2f}")
    print(f"수치 정확도: {logistic_result['numerical_accuracy']:.2e}")
    
    # SIR 전염병 모델
    sir_result = BiologicalModeling.sir_epidemic_model(
        beta=0.3, gamma=0.1, N=1000, I0=10
    )
    print(f"기본재생산수 R₀: {sir_result['R0']:.2f}")
    print(f"감염 정점 시간: {sir_result['peak_time']:.2f}")
    print(f"최종 공격률: {sir_result['final_attack_rate']:.2%}")
    
    # Lotka-Volterra
    lv_result = BiologicalModeling.lotka_volterra_predator_prey(
        a=1.0, b=0.5, c=0.5, d=0.2, x0=2.0, y0=1.0
    )
    print(f"평균 주기: {lv_result['average_period']:.2f}" if lv_result['average_period'] else "주기 미확인")
    print(f"보존량 오차: {lv_result['conservation_error']:.2e}")
    print()
    
    # 3. 물리학적 모델링
    print("3. 물리학적 모델링")
    print("-" * 30)
    
    # 열확산
    def initial_temperature(x):
        return np.sin(np.pi * x)  # 초기 온도 분포
    
    heat_result = PhysicalModeling.heat_diffusion_1d(
        alpha=0.1, length=1.0, T_left=0, T_right=0, 
        initial_temp=initial_temperature, t_max=2.0
    )
    print(f"CFL 수: {heat_result['cfl_number']:.4f}")
    print(f"안정성: {heat_result['is_stable']}")
    print(f"열보존 오차: {heat_result['heat_conservation_error']:.2e}")
    
    # 파동방정식  
    def initial_displacement(x):
        return np.sin(np.pi * x)
    
    def initial_velocity(x):
        return 0  # 정지상태에서 시작
    
    wave_result = PhysicalModeling.wave_equation_1d(
        c=1.0, length=1.0, initial_displacement=initial_displacement,
        initial_velocity=initial_velocity, t_max=2.0
    )
    print(f"파동 CFL 수: {wave_result['cfl_number']:.4f}")
    print(f"에너지 보존 오차: {wave_result['energy_conservation_error']:.2e}")
    print()
    
    # 4. 경제 모델링
    print("4. 경제학적 모델링")
    print("-" * 30)
    
    # 솔로우 성장
    solow_result = EconomicModeling.solow_growth_model(
        s=0.3, delta=0.05, n=0.02, alpha=0.3, k0=1.0
    )
    print(f"정상상태 자본: {solow_result['steady_state_capital']:.2f}")
    print(f"황금률 자본: {solow_result['golden_rule_capital']:.2f}")
    print(f"수렴 반감기: {solow_result['half_life']:.2f}" if solow_result['half_life'] else "수렴 미확인")
    
    # 블랙-숄즈 옵션
    bs_result = EconomicModeling.black_scholes_option_pricing(
        S0=100, K=105, T=0.25, r=0.05, sigma=0.2
    )
    print(f"콜옵션 가격: ${bs_result['option_price']:.2f}")
    print(f"델타: {bs_result['delta']:.4f}")
    print(f"감마: {bs_result['gamma']:.6f}")
    print()
    
    # 5. 확률적 모델링
    print("5. 확률적 모델링")
    print("-" * 30)
    
    # 기하 브라운 운동
    gbm_result = StochasticModeling.geometric_brownian_motion(
        S0=100, mu=0.05, sigma=0.2, T=1.0, num_paths=1000
    )
    print(f"시뮬레이션 평균: {gbm_result['simulated_mean']:.2f}")
    print(f"이론적 평균: {gbm_result['analytic_mean']:.2f}")
    print(f"VaR (95%): ${gbm_result['var_95']:.2f}")
    
    # 마르코프 체인
    P = np.array([[0.7, 0.2, 0.1],
                  [0.3, 0.4, 0.3], 
                  [0.2, 0.3, 0.5]])
    initial_dist = np.array([0.5, 0.3, 0.2])
    
    mc_result = StochasticModeling.markov_chain_analysis(P, initial_dist, num_steps=50)
    if mc_result['stationary_distribution'] is not None:
        print(f"정상분포: {mc_result['stationary_distribution']}")
        print(f"수렴 오차: {mc_result['convergence_error']:.2e}")
    print()
    
    # 6. 네트워크 모델링
    print("6. 네트워크 모델링")
    print("-" * 30)
    
    # 소규모 네트워크 생성
    G = nx.erdos_renyi_graph(50, 0.1, seed=42)
    
    # 네트워크상의 전염병
    network_epi_result = NetworkModeling.epidemics_on_networks(
        G, beta=0.1, gamma=0.05, initial_infected=[0, 5, 10], num_steps=50
    )
    print(f"네트워크 R₀: {network_epi_result['R0_network']:.2f}")
    print(f"최종 공격률: {network_epi_result['final_attack_rate']:.2%}")
    print(f"감염 정점: {network_epi_result['peak_infected']}")
    
    # PageRank 분석
    G_directed = nx.erdos_renyi_graph(20, 0.15, directed=True, seed=42)
    pagerank_result = NetworkModeling.page_rank_analysis(G_directed)
    
    top_nodes = pagerank_result['node_rankings'][:3]
    print("상위 3개 노드 (PageRank):")
    for node_info in top_nodes:
        print(f"  노드 {node_info['node']}: {node_info['pagerank_score']:.4f}")
    print()
    
    # 7. 불확실성 정량화
    print("7. 불확실성 정량화")
    print("-" * 30)
    
    # 간단한 테스트 모델: f(a, b) = a²b + ab²
    def test_model(a, b):
        return a**2 * b + a * b**2
    
    # 매개변수 분포
    param_distributions = {
        'a': {'type': 'normal', 'mean': 1.0, 'std': 0.2},
        'b': {'type': 'uniform', 'low': 0.5, 'high': 1.5}
    }
    
    uq_result = UncertaintyQuantification.monte_carlo_uncertainty_propagation(
        test_model, param_distributions, num_samples=5000
    )
    
    print(f"모델 출력 평균: {uq_result['statistics']['mean']:.4f}")
    print(f"모델 출력 표준편차: {uq_result['statistics']['std']:.4f}")
    
    # Sobol 민감도 분석
    param_ranges = {
        'a': {'min': 0.6, 'max': 1.4},
        'b': {'min': 0.5, 'max': 1.5}
    }
    
    sobol_result = UncertaintyQuantification.polynomial_chaos_expansion(
        test_model, param_ranges, num_collocation_points=100
    )
    
    if 'main_effects' in sobol_result:
        print("주요 효과:")
        for param, effect in sobol_result['main_effects'].items():
            print(f"  {param}: {effect:.4f}")
    print()
    
    return {
        'dynamical_systems': {
            'equilibria': equilibria_result,
            'stability': stability_result if 'stability_result' in locals() else None,
            'phase_portrait': phase_portrait
        },
        'biological_models': {
            'logistic_growth': logistic_result,
            'sir_model': sir_result,
            'lotka_volterra': lv_result
        },
        'physical_models': {
            'heat_diffusion': heat_result,
            'wave_equation': wave_result
        },
        'economic_models': {
            'solow_growth': solow_result,
            'black_scholes': bs_result
        },
        'stochastic_models': {
            'gbm': gbm_result,
            'markov_chain': mc_result
        },
        'network_models': {
            'network_epidemics': network_epi_result,
            'pagerank': pagerank_result
        },
        'uncertainty_quantification': uq_result,
        'sensitivity_analysis': sobol_result
    }

# 메인 시각화 함수
def create_comprehensive_applied_math_visualization():
    """종합적인 응용수학 시각화"""
    
    # 시연 실행
    demo_results = demonstrate_applied_mathematics()
    
    # 시각화 객체 생성
    visualizer = AppliedMathematicsVisualizer()
    
    # 동역학 시스템 시각화
    dynamical_data = {
        'phase_portrait': demo_results['dynamical_systems']['phase_portrait'],
        'equilibrium_analysis': [demo_results['dynamical_systems']['stability']] if demo_results['dynamical_systems']['stability'] else [],
        'eigenvalue_analysis': [demo_results['dynamical_systems']['stability']] if demo_results['dynamical_systems']['stability'] else []
    }
    
    dynamics_fig = visualizer.plot_dynamical_system_analysis(dynamical_data)
    dynamics_fig.suptitle('Dynamical Systems Analysis', fontsize=16, fontweight='bold')
    
    # 생물학적 모델 시각화
    bio_viz_data = {
        'logistic_growth': demo_results['biological_models']['logistic_growth'],
        'sir_model': demo_results['biological_models']['sir_model'],
        'lotka_volterra': demo_results['biological_models']['lotka_volterra']
    }
    
    bio_fig = visualizer.plot_biological_models(bio_viz_data)
    bio_fig.suptitle('Biological Modeling', fontsize=16, fontweight='bold')
    
    # 확률적 모델 시각화
    stoch_viz_data = {
        'gbm': demo_results['stochastic_models']['gbm'],
        'markov_chain': demo_results['stochastic_models']['markov_chain'],
        'uncertainty_quantification': demo_results['uncertainty_quantification'],
        'sensitivity_analysis': demo_results['sensitivity_analysis'],
        'network_epidemics': demo_results['network_models']['network_epidemics']
    }
    
    stoch_fig = visualizer.plot_stochastic_models(stoch_viz_data)
    stoch_fig.suptitle('Stochastic Modeling and Uncertainty Quantification', fontsize=16, fontweight='bold')
    
    # 추가 종합 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 솔로우 성장 모델
    solow_data = demo_results['economic_models']['solow_growth']
    axes[0, 0].plot(solow_data['t_values'], solow_data['capital_per_capita'], 'b-', 
                   linewidth=2, label='Capital k(t)')
    axes[0, 0].plot(solow_data['t_values'], solow_data['consumption_per_capita'], 'g-', 
                   linewidth=2, label='Consumption c(t)')
    axes[0, 0].axhline(y=solow_data['steady_state_capital'], color='red', 
                      linestyle='--', label='Steady State')
    axes[0, 0].set_xlabel('Time')
    axes[0, 0].set_ylabel('Per Capita Values')
    axes[0, 0].set_title('Solow Growth Model')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 열확산 필드
    heat_data = demo_results['physical_models']['heat_diffusion']
    im1 = axes[0, 1].imshow(heat_data['temperature_field'], aspect='auto', 
                           extent=[0, 1, 0, heat_data['t_grid'][-1]], 
                           origin='lower', cmap='hot')
    axes[0, 1].set_xlabel('Position')
    axes[0, 1].set_ylabel('Time')
    axes[0, 1].set_title('Heat Diffusion')
    plt.colorbar(im1, ax=axes[0, 1], label='Temperature')
    
    # 파동 필드
    wave_data = demo_results['physical_models']['wave_equation']
    im2 = axes[0, 2].imshow(wave_data['displacement_field'], aspect='auto',
                           extent=[0, 1, 0, wave_data['t_grid'][-1]], 
                           origin='lower', cmap='RdBu_r')
    axes[0, 2].set_xlabel('Position')
    axes[0, 2].set_ylabel('Time')
    axes[0, 2].set_title('Wave Equation')
    plt.colorbar(im2, ax=axes[0, 2], label='Displacement')
    
    # 불확실성 민감도
    if 'main_effects' in demo_results['sensitivity_analysis']:
        params = list(demo_results['sensitivity_analysis']['main_effects'].keys())
        effects = list(demo_results['sensitivity_analysis']['main_effects'].values())
        
        axes[1, 0].bar(params, effects, alpha=0.7, color=['blue', 'red'])
        axes[1, 0].set_xlabel('Parameters')
        axes[1, 0].set_ylabel('Main Effect')
        axes[1, 0].set_title('Parameter Sensitivity')
        axes[1, 0].grid(True, alpha=0.3)
    
    # PageRank 분포
    pagerank_data = demo_results['network_models']['pagerank']
    pagerank_scores = [node['pagerank_score'] for node in pagerank_data['node_rankings']]
    
    axes[1, 1].hist(pagerank_scores, bins=15, alpha=0.7, density=True)
    axes[1, 1].set_xlabel('PageRank Score')
    axes[1, 1].set_ylabel('Density')
    axes[1, 1].set_title('PageRank Score Distribution')
    axes[1, 1].grid(True, alpha=0.3)
    
    # 옵션 그리스 (민감도)
    bs_data = demo_results['economic_models']['black_scholes']
    greeks = ['delta', 'gamma', 'theta', 'vega', 'rho']
    greek_values = [bs_data[greek] for greek in greeks]
    
    axes[1, 2].bar(greeks, greek_values, alpha=0.7)
    axes[1, 2].set_xlabel('Greeks')
    axes[1, 2].set_ylabel('Value')
    axes[1, 2].set_title('Black-Scholes Greeks')
    axes[1, 2].tick_params(axis='x', rotation=45)
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig.suptitle('Day 63: Applied Mathematics and Mathematical Modeling', 
                fontsize=20, fontweight='bold', y=0.98)
    
    plt.show()
    
    return demo_results

if __name__ == "__main__":
    # 응용수학 종합 시연 실행
    results = create_comprehensive_applied_math_visualization()
    
    print("\n" + "="*80)
    print("응용수학과 수학모델링 학습 완료!")
    print("="*80)
    print("\n주요 성과:")
    print("✓ 동역학 시스템: 평형점 분석, 안정성 이론, 위상 초상화")
    print("✓ 생물학적 모델링: 개체군 동역학, 전염병 확산, 포식자-피식자 관계")
    print("✓ 물리학적 모델링: 열확산, 파동방정식, 에너지 보존 법칙")
    print("✓ 경제학적 모델링: 솔로우 성장이론, 블랙-숄즈 옵션 가격결정")
    print("✓ 확률적 모델링: 기하 브라운 운동, 마르코프 체인 분석")
    print("✓ 네트워크 모델링: 복잡 네트워크상의 전염병, PageRank 알고리즘")
    print("✓ 불확실성 정량화: 몬테카를로 방법, Sobol 민감도 분석")
    print("✓ 다중스케일 모델링: 균일화 이론, 미세-거시 구조 연결")
    print("✓ 모델 검증: 교차검증, 매개변수 추정, 예측력 평가")
    print("\n이제 수학이 현실 세계의 복잡한 문제를 해결하는 강력한 도구임을 완전히 이해했습니다!")
    print("Week 3: 함수해석학과 최적화 완성! 다음은 Week 4: 확률론 심화로 이어집니다.")