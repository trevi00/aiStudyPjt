"""
Day 66: 측도론적 확률론과 르베그 적분 (Measure-Theoretic Probability and Lebesgue Integration)
Week 4: 확률론 심화 (Advanced Probability Theory)

측도, σ-대수, 가측함수, 르베그 적분, 수렴정리, 곱측도, 푸비니 정리,
라돈-니코딤 정리, 조건부 기댓값, 독립성, 0-1 법칙, 강대수법칙,
특성함수, 무한분해성, 확률측도 변환, Girsanov 정리, 최적수송,
정보기하학, 용량이론, 무작위 측도, 극값이론, 자유확률론
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats, integrate, optimize, linalg
from scipy.special import gamma, beta, erf, factorial, gammaln
import seaborn as sns
from typing import List, Tuple, Callable, Optional, Union, Dict
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

class MeasureTheoreticProbability:
    """측도론적 확률론과 르베그 적분을 구현한 클래스"""
    
    def __init__(self):
        """초기화"""
        np.random.seed(42)
    
    # ==================== 1. 측도론의 기초 ====================
    
    def measure_theory_foundations(self) -> None:
        """측도론의 기본 개념들"""
        print("=== 측도론의 기초 ===")
        
        def sigma_algebra_properties():
            """σ-대수의 성질들"""
            print("σ-대수의 기본 성질 시연")
            
            # 유한집합에서 σ-대수의 예
            Omega = set(range(8))  # {0, 1, 2, 3, 4, 5, 6, 7}
            
            # 부분집합들로 σ-대수 생성
            generating_sets = [
                {0, 1, 2, 3},  # A
                {0, 2, 4, 6}   # B (짝수)
            ]
            
            def generate_sigma_algebra(generators, universe):
                """생성자들로부터 σ-대수 생성"""
                # 유한집합에서는 모든 Boolean 조합을 생성
                sigma_alg = set()
                
                # 기본 집합들
                basic_sets = [set(), universe] + generators
                
                # 여집합들 추가
                for s in generators:
                    basic_sets.append(universe - s)
                
                # 모든 합집합과 교집합 생성
                from itertools import combinations, chain
                
                def powerset(iterable):
                    "powerset([1,2,3]) --> () (1,) (2,) (3,) (1,2) (1,3) (2,3) (1,2,3)"
                    s = list(iterable)
                    return chain.from_iterable(combinations(s, r) for r in range(len(s)+1))
                
                # 모든 조합 생성
                all_combinations = []
                for subset in powerset(basic_sets):
                    if subset:
                        # 합집합
                        union = set()
                        for s in subset:
                            union = union.union(s)
                        all_combinations.append(frozenset(union))
                        
                        # 교집합
                        if len(subset) > 1:
                            intersection = subset[0]
                            for s in subset[1:]:
                                intersection = intersection.intersection(s)
                            all_combinations.append(frozenset(intersection))
                
                return set(all_combinations)
            
            sigma_alg = generate_sigma_algebra(generating_sets, Omega)
            
            print(f"전체집합: {Omega}")
            print(f"생성자: {generating_sets}")
            print(f"생성된 σ-대수 크기: {len(sigma_alg)}")
            
            # σ-대수 조건 확인
            def verify_sigma_algebra(family, universe):
                """σ-대수 조건 검증"""
                # 전체집합 포함
                has_universe = frozenset(universe) in family
                
                # 공집합 포함
                has_empty = frozenset() in family
                
                # 여집합에 대해 닫혀있음
                complement_closed = True
                for A in family:
                    complement = frozenset(universe - set(A))
                    if complement not in family:
                        complement_closed = False
                        break
                
                return has_universe, has_empty, complement_closed
            
            universe_check, empty_check, complement_check = verify_sigma_algebra(sigma_alg, Omega)
            
            print(f"σ-대수 조건 확인:")
            print(f"  전체집합 포함: {universe_check}")
            print(f"  공집합 포함: {empty_check}")
            print(f"  여집합 닫힘: {complement_check}")
            
            # 시각화
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            # 생성자들 시각화
            A = list(generating_sets[0])
            B = list(generating_sets[1])
            
            # Venn diagram 스타일
            ax1.scatter([i % 4 for i in range(8)], [i // 4 for i in range(8)], 
                       s=200, alpha=0.7)
            
            for i in range(8):
                color = 'red' if i in A else 'blue' if i in B else 'gray'
                if i in set(A).intersection(set(B)):
                    color = 'purple'
                ax1.scatter(i % 4, i // 4, s=200, c=color, alpha=0.7)
                ax1.text(i % 4, i // 4, str(i), ha='center', va='center', fontsize=12)
            
            ax1.set_title('Generating Sets Visualization')
            ax1.set_xlabel('A = {0,1,2,3} (red), B = {0,2,4,6} (blue)')
            ax1.grid(True, alpha=0.3)
            
            # σ-대수 원소들의 크기 분포
            sizes = [len(s) for s in sigma_alg]
            ax2.hist(sizes, bins=range(9), alpha=0.7, color='lightgreen', edgecolor='black')
            ax2.set_xlabel('Set Size')
            ax2.set_ylabel('Count')
            ax2.set_title('Distribution of Set Sizes in σ-algebra')
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        sigma_algebra_properties()
    
    def measure_properties(self) -> None:
        """측도의 기본 성질"""
        print("\n=== 측도의 성질 ===")
        
        def measure_continuity():
            """측도의 연속성"""
            print("측도의 연속성: 아래에서 연속, 위에서 연속")
            
            # 확률측도에서 연속성 시연
            n = 1000
            
            # 아래에서 연속: A_n ↑ A ⇒ μ(A_n) ↑ μ(A)
            # 예: A_n = [0, 1 - 1/n], A = [0, 1)
            
            n_values = np.array([10, 20, 50, 100, 200, 500, 1000])
            
            # 균등분포에서
            sample_size = 100000
            uniform_samples = np.random.uniform(0, 1, sample_size)
            
            # 아래에서 연속
            prob_below = []
            for n_val in n_values:
                A_n = uniform_samples <= (1 - 1/n_val)  # [0, 1-1/n]
                prob_below.append(np.mean(A_n))
            
            # 위에서 연속: A_n ↓ A ⇒ μ(A_n) ↓ μ(A)
            # 예: A_n = (0, 1/n], A = ∅
            prob_above = []
            for n_val in n_values:
                A_n = (uniform_samples > 0) & (uniform_samples <= 1/n_val)  # (0, 1/n]
                prob_above.append(np.mean(A_n))
            
            print(f"아래에서 연속: P(A_n) → {prob_below[-1]:.6f} (이론: 1)")
            print(f"위에서 연속: P(A_n) → {prob_above[-1]:.6f} (이론: 0)")
            
            # 시각화
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # 아래에서 연속
            ax1.semilogx(n_values, prob_below, 'bo-', linewidth=2, markersize=8)
            ax1.axhline(1, color='red', linestyle='--', linewidth=2, label='Limit = 1')
            ax1.set_xlabel('n')
            ax1.set_ylabel('P(A_n)')
            ax1.set_title('Continuity from Below: A_n = [0, 1-1/n]')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 위에서 연속
            ax2.loglog(n_values, prob_above, 'ro-', linewidth=2, markersize=8)
            ax2.loglog(n_values, 1/n_values, 'g--', linewidth=2, label='1/n (reference)')
            ax2.set_xlabel('n')
            ax2.set_ylabel('P(A_n)')
            ax2.set_title('Continuity from Above: A_n = (0, 1/n]')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 균등분포 히스토그램
            ax3.hist(uniform_samples[:1000], bins=50, density=True, alpha=0.7,
                    color='lightblue', edgecolor='black')
            ax3.axhline(1, color='red', linestyle='--', linewidth=2, label='Uniform density')
            ax3.set_xlabel('x')
            ax3.set_ylabel('Density')
            ax3.set_title('Uniform Distribution Sample')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # 측도의 σ-가법성 시연
            # 분할된 구간들의 측도 합
            n_intervals = 10
            interval_probs = []
            
            for i in range(n_intervals):
                left = i / n_intervals
                right = (i + 1) / n_intervals
                prob = np.mean((uniform_samples >= left) & (uniform_samples < right))
                interval_probs.append(prob)
            
            ax4.bar(range(n_intervals), interval_probs, alpha=0.7, color='orange', 
                   edgecolor='black')
            ax4.axhline(1/n_intervals, color='red', linestyle='--', linewidth=2,
                       label=f'Expected = {1/n_intervals:.2f}')
            ax4.set_xlabel('Interval Index')
            ax4.set_ylabel('Probability')
            ax4.set_title('σ-additivity: Sum of Disjoint Intervals')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
            print(f"σ-가법성 확인: 구간 확률의 합 = {sum(interval_probs):.6f}")
        
        measure_continuity()
    
    # ==================== 2. 가측함수와 적분 ====================
    
    def measurable_functions_integration(self) -> None:
        """가측함수와 르베그 적분"""
        print("\n=== 가측함수와 르베그 적분 ===")
        
        def simple_function_approximation():
            """단순함수에 의한 근사"""
            print("가측함수의 단순함수 근사")
            
            # 목적함수: f(x) = x² on [0, 2]
            def target_function(x):
                return x**2
            
            x = np.linspace(0, 2, 1000)
            f_values = target_function(x)
            
            # 여러 근사 수준
            n_levels = [4, 8, 16, 32]
            
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            axes = [ax1, ax2, ax3, ax4]
            
            for i, n in enumerate(n_levels):
                if i < 4:
                    # 단순함수 구성
                    level_width = 2 / n
                    simple_values = np.zeros_like(x)
                    
                    for j in range(n):
                        left = j * level_width
                        right = (j + 1) * level_width
                        mask = (x >= left) & (x < right)
                        
                        # 구간에서의 최솟값으로 근사 (하합)
                        simple_values[mask] = target_function(left)
                    
                    # 마지막 점 처리
                    simple_values[x >= 2] = target_function(2)
                    
                    # 그래프
                    axes[i].plot(x, f_values, 'r-', linewidth=3, label='f(x) = x²')
                    axes[i].step(x, simple_values, 'b-', linewidth=2, where='post', 
                               label=f'Simple approx (n={n})')
                    
                    # 적분 계산
                    lebesgue_integral = integrate.quad(target_function, 0, 2)[0]
                    simple_integral = np.sum([target_function(j * level_width) * level_width 
                                            for j in range(n)])
                    
                    error = abs(lebesgue_integral - simple_integral)
                    
                    axes[i].fill_between(x, 0, simple_values, alpha=0.3, color='blue')
                    axes[i].set_xlabel('x')
                    axes[i].set_ylabel('f(x)')
                    axes[i].set_title(f'n = {n}, Error = {error:.6f}')
                    axes[i].legend()
                    axes[i].grid(True, alpha=0.3)
                    
                    print(f"n = {n}: 르베그 적분 = {lebesgue_integral:.6f}, "
                          f"단순함수 적분 = {simple_integral:.6f}, 오차 = {error:.6f}")
            
            plt.tight_layout()
            plt.show()
        
        def dominated_convergence_theorem():
            """지배수렴정리"""
            print("\n--- 지배수렴정리 ---")
            print("fn → f a.e., |fn| ≤ g, ∫g dμ < ∞ ⇒ ∫fn dμ → ∫f dμ")
            
            # 함수 수열: f_n(x) = x sin(nx) / (1 + x²) on [0, π]
            def f_n(x, n):
                return x * np.sin(n * x) / (1 + x**2)
            
            def dominating_function(x):
                return x / (1 + x**2)  # |f_n(x)| ≤ g(x)
            
            x = np.linspace(0, np.pi, 1000)
            dx = x[1] - x[0]
            
            n_values = [1, 2, 5, 10, 20, 50, 100]
            integrals = []
            
            for n in n_values:
                fn_values = f_n(x, n)
                integral = np.trapz(fn_values, x)
                integrals.append(integral)
            
            # 극한함수 (진동으로 인해 0으로 수렴)
            limit_integral = 0
            
            # 지배함수 적분
            g_values = dominating_function(x)
            g_integral = np.trapz(g_values, x)
            
            print(f"지배함수 적분: ∫g dx = {g_integral:.6f}")
            print(f"극한 적분: {limit_integral}")
            
            # 시각화
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # 함수들의 그래프
            colors = plt.cm.viridis(np.linspace(0, 1, len(n_values)))
            
            for i, (n, color) in enumerate(zip(n_values[:4], colors[:4])):
                fn_vals = f_n(x, n)
                ax1.plot(x, fn_vals, color=color, linewidth=2, label=f'n = {n}')
            
            ax1.plot(x, g_values, 'r--', linewidth=3, label='Dominating g(x)')
            ax1.plot(x, -g_values, 'r--', linewidth=3)
            ax1.set_xlabel('x')
            ax1.set_ylabel('f(x)')
            ax1.set_title('Function Sequence and Dominating Function')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 고주파수 함수들
            for i, (n, color) in enumerate(zip(n_values[4:], colors[4:])):
                fn_vals = f_n(x, n)
                ax2.plot(x, fn_vals, color=color, linewidth=1, alpha=0.8, label=f'n = {n}')
            
            ax2.plot(x, g_values, 'r--', linewidth=3, label='Dominating g(x)')
            ax2.plot(x, -g_values, 'r--', linewidth=3)
            ax2.set_xlabel('x')
            ax2.set_ylabel('f(x)')
            ax2.set_title('High Frequency Functions')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 적분의 수렴
            ax3.semilogx(n_values, integrals, 'bo-', linewidth=2, markersize=8)
            ax3.axhline(limit_integral, color='red', linestyle='--', linewidth=2,
                       label=f'Limit = {limit_integral}')
            ax3.set_xlabel('n')
            ax3.set_ylabel('∫ fn dx')
            ax3.set_title('Convergence of Integrals')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # 수렴 속도
            convergence_rate = np.abs(np.array(integrals) - limit_integral)
            ax4.loglog(n_values, convergence_rate, 'go-', linewidth=2, markersize=8)
            ax4.loglog(n_values, 1/np.array(n_values), 'r--', linewidth=2, label='1/n')
            ax4.set_xlabel('n')
            ax4.set_ylabel('|∫ fn dx - ∫ f dx|')
            ax4.set_title('Convergence Rate')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        simple_function_approximation()
        dominated_convergence_theorem()
    
    def convergence_theorems(self) -> None:
        """수렴정리들"""
        print("\n=== 수렴정리들 ===")
        
        def monotone_convergence_theorem():
            """단조수렴정리"""
            print("단조수렴정리: 0 ≤ fn ↑ f ⇒ ∫fn dμ ↑ ∫f dμ")
            
            # 함수 수열: f_n(x) = min(n, e^x) on [0, 2]
            x = np.linspace(0, 2, 1000)
            dx = x[1] - x[0]
            
            def f_n(x, n):
                return np.minimum(n, np.exp(x))
            
            def f_limit(x):
                return np.exp(x)
            
            n_values = [1, 2, 5, 10, 20, 50, 100]
            integrals = []
            
            # 적분 계산
            for n in n_values:
                fn_values = f_n(x, n)
                integral = np.trapz(fn_values, x)
                integrals.append(integral)
            
            # 극한 적분
            limit_integral = np.trapz(f_limit(x), x)
            
            # 이론적 극한: ∫₀² eˣ dx = e² - 1
            theoretical_limit = np.exp(2) - 1
            
            print(f"이론적 극한: e² - 1 = {theoretical_limit:.6f}")
            print(f"수치적 극한: {limit_integral:.6f}")
            print(f"MCT 수렴 확인: {integrals[-1]:.6f}")
            
            # 시각화
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # 함수 수열
            colors = plt.cm.plasma(np.linspace(0, 1, len(n_values)))
            
            for i, (n, color) in enumerate(zip(n_values, colors)):
                if i % 2 == 0:  # 일부만 표시
                    fn_vals = f_n(x, n)
                    ax1.plot(x, fn_vals, color=color, linewidth=2, label=f'n = {n}')
            
            ax1.plot(x, f_limit(x), 'k--', linewidth=3, label='Limit f(x) = eˣ')
            ax1.set_xlabel('x')
            ax1.set_ylabel('f(x)')
            ax1.set_title('Monotone Function Sequence')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 적분의 단조수렴
            ax2.plot(n_values, integrals, 'bo-', linewidth=2, markersize=8)
            ax2.axhline(theoretical_limit, color='red', linestyle='--', linewidth=2,
                       label=f'Limit = {theoretical_limit:.3f}')
            ax2.set_xlabel('n')
            ax2.set_ylabel('∫ fn dx')
            ax2.set_title('Monotone Convergence of Integrals')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 수렴 오차
            errors = np.abs(np.array(integrals) - theoretical_limit)
            ax3.semilogy(n_values, errors, 'ro-', linewidth=2, markersize=8)
            ax3.set_xlabel('n')
            ax3.set_ylabel('|∫ fn dx - ∫ f dx|')
            ax3.set_title('Convergence Error')
            ax3.grid(True, alpha=0.3)
            
            # 절단 효과 시각화
            truncation_levels = [1, 5, 10, 20]
            for i, level in enumerate(truncation_levels):
                truncated = f_n(x, level)
                ax4.fill_between(x, 0, truncated, alpha=0.4, 
                               label=f'min({level}, eˣ)')
            
            ax4.plot(x, f_limit(x), 'k-', linewidth=3, label='eˣ')
            ax4.set_xlabel('x')
            ax4.set_ylabel('f(x)')
            ax4.set_title('Truncation Effect')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        monotone_convergence_theorem()
    
    # ==================== 3. 곱측도와 푸비니 정리 ====================
    
    def product_measures_fubini(self) -> None:
        """곱측도와 푸비니 정리"""
        print("\n=== 곱측도와 푸비니 정리 ===")
        
        def fubini_theorem_verification():
            """푸비니 정리 검증"""
            print("푸비니 정리: ∫∫f(x,y) dμ₁ dμ₂ = ∫(∫f(x,y) dμ₂) dμ₁")
            
            # 함수: f(x,y) = xy e^{-(x²+y²)} on ℝ²
            def f(x, y):
                return x * y * np.exp(-(x**2 + y**2))
            
            # 적분 영역: [-2, 2] × [-2, 2]
            x_range = np.linspace(-2, 2, 100)
            y_range = np.linspace(-2, 2, 100)
            X, Y = np.meshgrid(x_range, y_range)
            
            dx = x_range[1] - x_range[0]
            dy = y_range[1] - y_range[0]
            
            f_values = f(X, Y)
            
            # 1. 이중적분 (한번에)
            double_integral = np.sum(f_values) * dx * dy
            
            # 2. 반복적분 (x 먼저)
            inner_integrals_x = np.trapz(f_values, y_range, axis=0)  # y에 대해 먼저
            iterated_x_first = np.trapz(inner_integrals_x, x_range)
            
            # 3. 반복적분 (y 먼저)
            inner_integrals_y = np.trapz(f_values, x_range, axis=1)  # x에 대해 먼저
            iterated_y_first = np.trapz(inner_integrals_y, y_range)
            
            # 4. 이론적 값: ∫∫ xy e^{-(x²+y²)} dx dy = 0 (홀함수)
            theoretical_value = 0
            
            print(f"푸비니 정리 검증:")
            print(f"  이중적분: {double_integral:.8f}")
            print(f"  반복적분 (x→y): {iterated_x_first:.8f}")
            print(f"  반복적분 (y→x): {iterated_y_first:.8f}")
            print(f"  이론값: {theoretical_value}")
            
            # 절댓값 함수로 다시 테스트 (양수)
            f_abs_values = np.abs(f_values)
            
            double_integral_abs = np.sum(f_abs_values) * dx * dy
            inner_integrals_x_abs = np.trapz(f_abs_values, y_range, axis=0)
            iterated_x_first_abs = np.trapz(inner_integrals_x_abs, x_range)
            
            print(f"\n절댓값 함수 |f(x,y)|:")
            print(f"  이중적분: {double_integral_abs:.6f}")
            print(f"  반복적분: {iterated_x_first_abs:.6f}")
            
            # 시각화
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # 원함수의 등고선
            contour1 = ax1.contour(X, Y, f_values, levels=20, colors='blue', alpha=0.6)
            ax1.contourf(X, Y, f_values, levels=20, cmap='RdBu_r', alpha=0.8)
            ax1.set_xlabel('x')
            ax1.set_ylabel('y')
            ax1.set_title('f(x,y) = xy exp(-(x²+y²))')
            plt.colorbar(ax1.contourf(X, Y, f_values, levels=20, cmap='RdBu_r'), ax=ax1)
            
            # 절댓값 함수
            contour2 = ax2.contour(X, Y, f_abs_values, levels=20, colors='red', alpha=0.6)
            ax2.contourf(X, Y, f_abs_values, levels=20, cmap='Reds', alpha=0.8)
            ax2.set_xlabel('x')
            ax2.set_ylabel('y')
            ax2.set_title('|f(x,y)|')
            plt.colorbar(ax2.contourf(X, Y, f_abs_values, levels=20, cmap='Reds'), ax=ax2)
            
            # 내부적분 (y에 대해)
            ax3.plot(x_range, inner_integrals_x, 'b-', linewidth=3, label='∫f(x,y) dy')
            ax3.axhline(0, color='red', linestyle='--', alpha=0.7)
            ax3.set_xlabel('x')
            ax3.set_ylabel('∫f(x,y) dy')
            ax3.set_title('Inner Integral over y')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # 내부적분 (x에 대해)
            ax4.plot(y_range, inner_integrals_y, 'g-', linewidth=3, label='∫f(x,y) dx')
            ax4.axhline(0, color='red', linestyle='--', alpha=0.7)
            ax4.set_xlabel('y')
            ax4.set_ylabel('∫f(x,y) dx')
            ax4.set_title('Inner Integral over x')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        fubini_theorem_verification()
    
    # ==================== 4. 라돈-니코딤 정리 ====================
    
    def radon_nikodym_theorem(self) -> None:
        """라돈-니코딤 정리"""
        print("\n=== 라돈-니코딤 정리 ===")
        
        def absolute_continuity():
            """절대연속성과 라돈-니코딤 도함수"""
            print("라돈-니코딤 정리: ν ≪ μ ⇒ dν/dμ 존재")
            
            # 기준측도: 표준정규분포
            # 절대연속측도: 이동된 정규분포들
            
            n_samples = 10000
            x = np.linspace(-5, 5, 1000)
            
            # 기준측도 μ: N(0, 1)
            base_measure_samples = np.random.normal(0, 1, n_samples)
            
            # 절대연속측도들 ν: N(μ, σ²)
            transformations = [
                (1, 1, 'Shift: N(1, 1)'),
                (0, 2, 'Scale: N(0, 4)'), 
                (-0.5, 0.8, 'Shift+Scale: N(-0.5, 0.64)')
            ]
            
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # 기준측도
            base_density = stats.norm.pdf(x, 0, 1)
            ax1.plot(x, base_density, 'k-', linewidth=3, label='Base μ: N(0,1)')
            
            colors = ['red', 'blue', 'green']
            
            for i, (mu, sigma, label) in enumerate(transformations):
                # 변환된 측도의 밀도
                transformed_density = stats.norm.pdf(x, mu, sigma)
                ax1.plot(x, transformed_density, color=colors[i], linewidth=2, 
                        linestyle='--', label=label)
                
                # 라돈-니코딤 도함수
                # dν/dμ = (σ₀/σ) exp(-(x-μ)²/(2σ²) + x²/2)
                rn_derivative = (1/sigma) * np.exp(-(x - mu)**2/(2*sigma**2) + x**2/2)
                
                if i == 0:  # 첫 번째만 상세히
                    ax2.plot(x, rn_derivative, color=colors[i], linewidth=3, 
                           label=f'dν/dμ for {label}')
            
            ax1.set_xlabel('x')
            ax1.set_ylabel('Density')
            ax1.set_title('Base and Transformed Measures')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            ax2.set_xlabel('x')
            ax2.set_ylabel('dν/dμ')
            ax2.set_title('Radon-Nikodym Derivatives')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 적분 확인: ∫A dν = ∫A (dν/dμ) dμ
            # 구간 A = [0, 2]에서
            mask = (x >= 0) & (x <= 2)
            
            # 직접 계산
            mu_shift, sigma_shift = transformations[0][0], transformations[0][1]
            direct_integral = stats.norm.cdf(2, mu_shift, sigma_shift) - stats.norm.cdf(0, mu_shift, sigma_shift)
            
            # 라돈-니코딤으로 계산
            rn_derivative_shift = (1/sigma_shift) * np.exp(-(x - mu_shift)**2/(2*sigma_shift**2) + x**2/2)
            base_weights = stats.norm.pdf(x, 0, 1)
            rn_integral = np.trapz(rn_derivative_shift[mask] * base_weights[mask], x[mask])
            
            print(f"\n적분 확인 (A = [0, 2]):")
            print(f"  직접 계산: ν(A) = {direct_integral:.6f}")
            print(f"  R-N으로 계산: ∫A (dν/dμ) dμ = {rn_integral:.6f}")
            
            # 체인 룰 시연: dρ/dλ = (dρ/dμ)(dμ/dλ)
            # λ = N(0, 1), μ = N(1, 1), ρ = N(2, 1)
            
            lambda_density = stats.norm.pdf(x, 0, 1)
            mu_density = stats.norm.pdf(x, 1, 1) 
            rho_density = stats.norm.pdf(x, 2, 1)
            
            # dμ/dλ
            dmu_dlambda = mu_density / lambda_density
            # dρ/dμ  
            drho_dmu = rho_density / mu_density
            # dρ/dλ (직접)
            drho_dlambda_direct = rho_density / lambda_density
            # 체인 룰
            drho_dlambda_chain = drho_dmu * dmu_dlambda
            
            ax3.plot(x, drho_dlambda_direct, 'r-', linewidth=3, label='dρ/dλ (direct)')
            ax3.plot(x, drho_dlambda_chain, 'b--', linewidth=2, label='(dρ/dμ)(dμ/dλ)')
            ax3.set_xlabel('x')
            ax3.set_ylabel('Derivative')
            ax3.set_title('Chain Rule for R-N Derivatives')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # 오차 분석
            chain_rule_error = np.max(np.abs(drho_dlambda_direct - drho_dlambda_chain))
            ax4.semilogy(x, np.abs(drho_dlambda_direct - drho_dlambda_chain) + 1e-15, 
                        'purple', linewidth=2)
            ax4.set_xlabel('x')
            ax4.set_ylabel('|Error|')
            ax4.set_title(f'Chain Rule Error (max = {chain_rule_error:.2e})')
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        absolute_continuity()
    
    def lebesgue_decomposition(self) -> None:
        """르베그 분해"""
        print("\n=== 르베그 분해 ===")
        
        def singular_vs_absolutely_continuous():
            """특이성분과 절대연속성분"""
            print("르베그 분해: ν = ν_a + ν_s (절대연속 + 특이)")
            
            # 기준측도: 르베그 측도 on [0, 1]
            # 분해할 측도: ν = (1/2)λ + (1/2)δ_{1/2}
            # 여기서 λ는 르베그 측도, δ는 점질량
            
            x = np.linspace(0, 1, 1000)
            dx = x[1] - x[0]
            
            # 절대연속 부분: (1/2) * 균등분포
            abs_continuous_density = 0.5 * np.ones_like(x)
            
            # 특이 부분: (1/2) * δ_{1/2}
            singular_point = 0.5
            singular_mass = 0.5
            
            # 누적분포함수들
            def F_total(t):
                """전체 분포함수"""
                if t <= 0:
                    return 0
                elif t >= 1:
                    return 1
                elif t < 0.5:
                    return 0.5 * t
                else:
                    return 0.5 * t + 0.5
            
            def F_abs_continuous(t):
                """절대연속 부분"""
                if t <= 0:
                    return 0
                elif t >= 1:
                    return 0.5
                else:
                    return 0.5 * t
            
            def F_singular(t):
                """특이 부분"""
                if t < 0.5:
                    return 0
                else:
                    return 0.5
            
            t_values = np.linspace(0, 1, 1000)
            F_total_values = [F_total(t) for t in t_values]
            F_ac_values = [F_abs_continuous(t) for t in t_values]
            F_sing_values = [F_singular(t) for t in t_values]
            
            # 시뮬레이션으로 검증
            n_samples = 100000
            
            # 혼합분포에서 샘플링
            uniform_samples = np.random.uniform(0, 1, n_samples // 2)
            point_samples = np.full(n_samples // 2, 0.5)
            mixed_samples = np.concatenate([uniform_samples, point_samples])
            np.random.shuffle(mixed_samples)
            
            # 시각화
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # 분포함수들
            ax1.plot(t_values, F_total_values, 'k-', linewidth=3, label='Total F(t)')
            ax1.plot(t_values, F_ac_values, 'b--', linewidth=2, label='Abs. Continuous')
            ax1.plot(t_values, F_sing_values, 'r:', linewidth=2, label='Singular')
            ax1.axvline(0.5, color='red', linestyle='-', alpha=0.5)
            ax1.set_xlabel('t')
            ax1.set_ylabel('F(t)')
            ax1.set_title('Lebesgue Decomposition of CDF')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 밀도 (절대연속 부분만)
            ax2.plot(x, abs_continuous_density, 'b-', linewidth=3, label='AC Density')
            ax2.axvline(singular_point, color='red', linewidth=5, alpha=0.8,
                       label=f'Point Mass ({singular_mass})')
            ax2.set_xlabel('x')
            ax2.set_ylabel('Density + Point Mass')
            ax2.set_title('Density and Point Mass')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 경험적 분포
            ax3.hist(mixed_samples, bins=100, density=True, alpha=0.7,
                    color='lightblue', edgecolor='black', label='Empirical')
            ax3.plot(x, abs_continuous_density, 'r-', linewidth=3, 
                    label='Theoretical AC part')
            ax3.set_xlabel('x')
            ax3.set_ylabel('Density')
            ax3.set_title('Empirical vs Theoretical')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # 경험적 CDF
            sorted_samples = np.sort(mixed_samples)
            empirical_cdf = np.arange(1, len(sorted_samples) + 1) / len(sorted_samples)
            
            ax4.plot(sorted_samples, empirical_cdf, 'b-', linewidth=2, alpha=0.8,
                    label='Empirical CDF')
            ax4.plot(t_values, F_total_values, 'r--', linewidth=3, label='Theoretical CDF')
            ax4.set_xlabel('x')
            ax4.set_ylabel('F(x)')
            ax4.set_title('CDF Comparison')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
            # 점질량에서의 경험적 확률
            point_mass_empirical = np.mean(np.abs(mixed_samples - 0.5) < 0.01)
            print(f"\n점 x = 0.5 근처의 경험적 확률: {point_mass_empirical:.4f}")
            print(f"이론적 점질량: {singular_mass}")
        
        singular_vs_absolutely_continuous()
    
    # ==================== 5. 조건부 기댓값 ====================
    
    def conditional_expectation_theory(self) -> None:
        """조건부 기댓값의 측도론적 구조"""
        print("\n=== 조건부 기댓값 ===")
        
        def conditional_expectation_properties():
            """조건부 기댓값의 성질들"""
            print("조건부 기댓값: E[X|G]는 G-가측이며 ∫A E[X|G] dP = ∫A X dP")
            
            n = 10000
            
            # 이변량 정규분포
            rho = 0.8
            mean = [0, 0]
            cov = [[1, rho], [rho, 1]]
            
            X, Y = np.random.multivariate_normal(mean, cov, n).T
            
            # Y를 discretize하여 조건부 기댓값 계산
            n_bins = 20
            y_bins = np.linspace(np.min(Y), np.max(Y), n_bins + 1)
            y_centers = (y_bins[:-1] + y_bins[1:]) / 2
            
            # 각 구간에서의 조건부 기댓값
            conditional_means = []
            conditional_vars = []
            bin_counts = []
            
            for i in range(n_bins):
                mask = (Y >= y_bins[i]) & (Y < y_bins[i + 1])
                if np.sum(mask) > 5:
                    cond_mean = np.mean(X[mask])
                    cond_var = np.var(X[mask])
                    conditional_means.append(cond_mean)
                    conditional_vars.append(cond_var)
                    bin_counts.append(np.sum(mask))
                else:
                    conditional_means.append(np.nan)
                    conditional_vars.append(np.nan)
                    bin_counts.append(0)
            
            # 이론적 조건부 기댓값: E[X|Y] = ρY (표준화된 경우)
            theoretical_cond_mean = rho * y_centers
            
            # 이론적 조건부 분산: Var[X|Y] = 1 - ρ²
            theoretical_cond_var = 1 - rho**2
            
            # 시각화
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # 산점도와 조건부 기댓값
            ax1.scatter(Y, X, alpha=0.3, s=5, color='lightblue')
            
            # 경험적 조건부 기댓값
            valid_mask = ~np.isnan(conditional_means)
            ax1.scatter(y_centers[valid_mask], np.array(conditional_means)[valid_mask], 
                       color='red', s=50, label='Empirical E[X|Y]', zorder=5)
            
            # 이론적 조건부 기댓값
            ax1.plot(y_centers, theoretical_cond_mean, 'blue', linewidth=3,
                    label='Theoretical ρY')
            
            ax1.set_xlabel('Y')
            ax1.set_ylabel('X')
            ax1.set_title(f'Conditional Expectation (ρ = {rho})')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 조건부 기댓값 비교
            ax2.scatter(theoretical_cond_mean[valid_mask], 
                       np.array(conditional_means)[valid_mask],
                       s=60, alpha=0.8, c=np.array(bin_counts)[valid_mask], 
                       cmap='viridis')
            
            min_val = np.nanmin([np.min(theoretical_cond_mean), np.nanmin(conditional_means)])
            max_val = np.nanmax([np.max(theoretical_cond_mean), np.nanmax(conditional_means)])
            ax2.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
            
            ax2.set_xlabel('Theoretical E[X|Y]')
            ax2.set_ylabel('Empirical E[X|Y]')
            ax2.set_title('Conditional Expectation Verification')
            plt.colorbar(ax2.scatter(theoretical_cond_mean[valid_mask], 
                                   np.array(conditional_means)[valid_mask],
                                   s=60, alpha=0.8, c=np.array(bin_counts)[valid_mask], 
                                   cmap='viridis'), ax=ax2, label='Bin Count')
            ax2.grid(True, alpha=0.3)
            
            # 조건부 분산
            ax3.scatter(y_centers[valid_mask], np.array(conditional_vars)[valid_mask],
                       color='orange', s=50, alpha=0.8, label='Empirical Var[X|Y]')
            ax3.axhline(theoretical_cond_var, color='red', linestyle='--', linewidth=3,
                       label=f'Theoretical 1-ρ² = {theoretical_cond_var:.3f}')
            ax3.set_xlabel('Y')
            ax3.set_ylabel('Var[X|Y]')
            ax3.set_title('Conditional Variance')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # Law of total expectation
            # E[E[X|Y]] = E[X]
            total_expectation_empirical = np.nanmean(conditional_means)
            total_expectation_theoretical = np.mean(X)
            
            ax4.bar(['Empirical E[E[X|Y]]', 'Theoretical E[X]'], 
                   [total_expectation_empirical, total_expectation_theoretical],
                   alpha=0.7, color=['blue', 'red'])
            ax4.set_ylabel('Expectation')
            ax4.set_title('Law of Total Expectation')
            ax4.grid(True, alpha=0.3)
            
            # 수치 출력
            plt.text(0.5, 0.5, f'E[E[X|Y]] = {total_expectation_empirical:.6f}\nE[X] = {total_expectation_theoretical:.6f}\nError = {abs(total_expectation_empirical - total_expectation_theoretical):.8f}',
                    transform=ax4.transAxes, fontsize=12, ha='center', va='center',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            plt.tight_layout()
            plt.show()
            
            print(f"조건부 기댓값 검증:")
            print(f"  상관계수: {rho}")
            print(f"  이론적 조건부 분산: {theoretical_cond_var:.6f}")
            print(f"  경험적 조건부 분산: {np.nanmean(conditional_vars):.6f}")
        
        conditional_expectation_properties()
    
    # ==================== 6. 독립성과 0-1 법칙 ====================
    
    def independence_zero_one_laws(self) -> None:
        """독립성과 0-1 법칙들"""
        print("\n=== 독립성과 0-1 법칙 ===")
        
        def kolmogorov_zero_one_law():
            """콜모고로프 0-1 법칙"""
            print("콜모고로프 0-1 법칙: 꼬리 사건의 확률은 0 또는 1")
            
            n_sequences = 1000
            sequence_length = 10000
            
            # 독립 확률변수들
            sequences = np.random.normal(0, 1, (n_sequences, sequence_length))
            
            # 꼬리 사건들
            tail_events = {
                'Series Converges': [],
                'Lim Sup > 0': [],
                'Lim Inf < 0': [],
                'Sample Mean Converges': []
            }
            
            for seq in sequences:
                # 1. 급수 수렴: Σ X_n/n² 수렴
                series_terms = seq / np.arange(1, sequence_length + 1)**2
                partial_sums = np.cumsum(series_terms)
                series_converges = np.std(partial_sums[-1000:]) < 0.1  # 수렴 기준
                tail_events['Series Converges'].append(series_converges)
                
                # 2. limsup X_n > 0
                # 근사: max of last 1000 terms > 0
                limsup_positive = np.max(seq[-1000:]) > 0
                tail_events['Lim Sup > 0'].append(limsup_positive)
                
                # 3. liminf X_n < 0
                # 근사: min of last 1000 terms < 0
                liminf_negative = np.min(seq[-1000:]) < 0
                tail_events['Lim Inf < 0'].append(liminf_negative)
                
                # 4. 표본평균 수렴 (항상 참, SLLN에 의해)
                sample_mean_converges = True  # 정규분포이므로 항상 수렴
                tail_events['Sample Mean Converges'].append(sample_mean_converges)
            
            # 확률 계산
            probabilities = {}
            for event_name, outcomes in tail_events.items():
                prob = np.mean(outcomes)
                probabilities[event_name] = prob
                print(f"{event_name}: P = {prob:.4f}")
            
            # 이론적 예측
            theoretical_probs = {
                'Series Converges': 1.0,  # Σ 1/n² < ∞
                'Lim Sup > 0': 1.0,       # 정규분포는 unbounded above
                'Lim Inf < 0': 1.0,       # 정규분포는 unbounded below  
                'Sample Mean Converges': 1.0  # SLLN
            }
            
            # 시각화
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # 확률 비교
            events = list(probabilities.keys())
            empirical_probs = list(probabilities.values())
            theoretical_probs_list = [theoretical_probs[event] for event in events]
            
            x_pos = np.arange(len(events))
            width = 0.35
            
            ax1.bar(x_pos - width/2, empirical_probs, width, label='Empirical', 
                   alpha=0.7, color='blue')
            ax1.bar(x_pos + width/2, theoretical_probs_list, width, label='Theoretical',
                   alpha=0.7, color='red')
            ax1.set_xticks(x_pos)
            ax1.set_xticklabels(events, rotation=45, ha='right')
            ax1.set_ylabel('Probability')
            ax1.set_title('0-1 Law Verification')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 급수 수렴 시연
            sample_sequence = sequences[0]
            series_terms = sample_sequence / np.arange(1, sequence_length + 1)**2
            partial_sums = np.cumsum(series_terms)
            
            ax2.plot(partial_sums[:1000], alpha=0.8, linewidth=1)
            ax2.set_xlabel('n')
            ax2.set_ylabel('Σ Xₖ/k²')
            ax2.set_title('Series Convergence Example')
            ax2.grid(True, alpha=0.3)
            
            # limsup 과 liminf
            window_size = 100
            running_max = []
            running_min = []
            
            for i in range(window_size, sequence_length):
                window = sample_sequence[i-window_size:i]
                running_max.append(np.max(window))
                running_min.append(np.min(window))
            
            indices = range(window_size, sequence_length)
            ax3.plot(indices, running_max, 'r-', alpha=0.7, label='Running Max')
            ax3.plot(indices, running_min, 'b-', alpha=0.7, label='Running Min')
            ax3.axhline(0, color='black', linestyle='--', alpha=0.5)
            ax3.set_xlabel('n')
            ax3.set_ylabel('Value')
            ax3.set_title('Running Extremes')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # 표본평균 수렴
            sample_means = np.cumsum(sample_sequence) / np.arange(1, sequence_length + 1)
            ax4.plot(sample_means, alpha=0.8, linewidth=1)
            ax4.axhline(0, color='red', linestyle='--', linewidth=2, label='True Mean = 0')
            ax4.set_xlabel('n')
            ax4.set_ylabel('Sample Mean')
            ax4.set_title('Sample Mean Convergence (SLLN)')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        kolmogorov_zero_one_law()
    
    def borel_cantelli_lemmas(self) -> None:
        """보렐-칸텔리 보조정리"""
        print("\n=== 보렐-칸텔리 보조정리 ===")
        
        def demonstrate_bc_lemmas():
            """보렐-칸텔리 보조정리들"""
            print("보렐-칸텔리 보조정리:")
            print("1. Σ P(An) < ∞ ⇒ P(An i.o.) = 0")
            print("2. An 독립, Σ P(An) = ∞ ⇒ P(An i.o.) = 1")
            
            n_trials = 1000
            n_events = 1000
            
            # 시나리오 1: Σ P(An) < ∞ (수렴급수)
            # P(An) = 1/n²
            probs_convergent = 1 / np.arange(1, n_events + 1)**2
            
            infinitely_often_conv = []
            for _ in range(n_trials):
                events = np.random.binomial(1, probs_convergent, n_events)
                # 무한히 자주 발생 = 충분히 큰 N 이후에도 계속 발생
                # 근사: 마지막 100개 중 적어도 하나 발생
                infinitely_often = np.any(events[-100:])
                infinitely_often_conv.append(infinitely_often)
            
            prob_io_conv = np.mean(infinitely_often_conv)
            
            # 시나리오 2: Σ P(An) = ∞ (발산급수), 독립
            # P(An) = 1/n
            probs_divergent = 1 / np.arange(1, min(n_events, 100) + 1)  # 작은 n만 (1/n이 너무 커짐)
            
            infinitely_often_div = []
            for _ in range(n_trials):
                events = np.random.binomial(1, probs_divergent, len(probs_divergent))
                # 모든 사건이 발생했는지 (근사)
                infinitely_often = np.sum(events) >= len(probs_divergent) * 0.8
                infinitely_often_div.append(infinitely_often)
            
            prob_io_div = np.mean(infinitely_often_div)
            
            print(f"\n결과:")
            print(f"수렴급수 (1/n²): Σ P(An) = {np.sum(probs_convergent):.4f}")
            print(f"  P(An i.o.) ≈ {prob_io_conv:.4f} (이론: 0)")
            
            print(f"발산급수 (1/n): Σ P(An) = {np.sum(probs_divergent):.4f}")
            print(f"  P(An i.o.) ≈ {prob_io_div:.4f} (이론: 1, 독립일 때)")
            
            # 시각화
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # 확률 수열들
            n_range = np.arange(1, min(100, n_events) + 1)
            ax1.loglog(n_range, 1/n_range**2, 'b-', linewidth=2, label='P(An) = 1/n² (convergent)')
            ax1.loglog(n_range, 1/n_range, 'r-', linewidth=2, label='P(An) = 1/n (divergent)')
            ax1.set_xlabel('n')
            ax1.set_ylabel('P(An)')
            ax1.set_title('Probability Sequences')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 누적합
            cumsum_conv = np.cumsum(probs_convergent[:100])
            cumsum_div = np.cumsum(probs_divergent)
            
            ax2.plot(range(1, 101), cumsum_conv, 'b-', linewidth=2, label='Σ 1/n²')
            ax2.plot(range(1, len(cumsum_div) + 1), cumsum_div, 'r-', linewidth=2, 
                    label='Σ 1/n')
            ax2.set_xlabel('n')
            ax2.set_ylabel('Σ P(Ak)')
            ax2.set_title('Cumulative Probability Sums')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 사건 발생 패턴 (한 시행)
            events_conv = np.random.binomial(1, probs_convergent[:200], 200)
            events_div = np.random.binomial(1, probs_divergent[:50], 50)
            
            ax3.stem(range(200), events_conv, linefmt='b-', markerfmt='bo', basefmt=' ')
            ax3.set_xlabel('Event Index n')
            ax3.set_ylabel('Event Occurrence')
            ax3.set_title('Event Pattern: Convergent Series')
            ax3.grid(True, alpha=0.3)
            
            ax4.stem(range(50), events_div, linefmt='r-', markerfmt='ro', basefmt=' ')
            ax4.set_xlabel('Event Index n')
            ax4.set_ylabel('Event Occurrence')
            ax4.set_title('Event Pattern: Divergent Series')
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        demonstrate_bc_lemmas()
    
    # ==================== 7. 특성함수와 무한분해성 ====================
    
    def characteristic_functions_infinite_divisibility(self) -> None:
        """특성함수와 무한분해성"""
        print("\n=== 특성함수와 무한분해성 ===")
        
        def levy_khintchine_formula():
            """레비-킨친 공식"""
            print("레비-킨친 공식: log φ(t) = iγt - ½σ²t² + ∫(e^{itx} - 1 - itx1_{|x|≤1}) ν(dx)")
            
            # 여러 무한분해가능분포들
            t_values = np.linspace(-3, 3, 1000)
            
            distributions = [
                ('Gaussian', lambda t: np.exp(-0.5 * t**2), 'Normal'),
                ('Poisson', lambda t: np.exp(2 * (np.exp(1j * t) - 1)), 'Poisson(λ=2)'),
                ('Gamma', lambda t: (1 - 1j * t)**(-2), 'Gamma(2,1)'),
                ('Cauchy', lambda t: np.exp(-np.abs(t)), 'Cauchy')
            ]
            
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            axes = [ax1, ax2, ax3, ax4]
            
            for i, (name, phi_func, title) in enumerate(distributions):
                if i < 4:
                    phi_values = phi_func(t_values)
                    
                    # 특성함수의 실부와 허부
                    axes[i].plot(t_values, np.real(phi_values), 'b-', linewidth=2, 
                               label='Real part')
                    axes[i].plot(t_values, np.imag(phi_values), 'r--', linewidth=2,
                               label='Imaginary part')
                    axes[i].plot(t_values, np.abs(phi_values), 'g:', linewidth=2,
                               label='|φ(t)|')
                    
                    axes[i].set_xlabel('t')
                    axes[i].set_ylabel('φ(t)')
                    axes[i].set_title(f'{title}')
                    axes[i].legend()
                    axes[i].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
            # 무한분해성 확인: φ^{1/n}도 특성함수여야 함
            print(f"\n무한분해성 확인:")
            
            for name, phi_func, title in distributions[:2]:  # 일부만
                phi_vals = phi_func(t_values)
                
                # φ^{1/n}의 계산
                n_divisions = [2, 4, 8]
                
                fig, axes = plt.subplots(1, len(n_divisions), figsize=(15, 4))
                
                for j, n in enumerate(n_divisions):
                    phi_power = phi_vals**(1/n)
                    
                    axes[j].plot(t_values, np.real(phi_power), 'b-', linewidth=2, 
                               label='Real part')
                    axes[j].plot(t_values, np.imag(phi_power), 'r--', linewidth=2,
                               label='Imaginary part')
                    axes[j].set_xlabel('t')
                    axes[j].set_ylabel(f'φ^{{1/{n}}}(t)')
                    axes[j].set_title(f'{title}: φ^{{1/{n}}}')
                    axes[j].legend()
                    axes[j].grid(True, alpha=0.3)
                
                plt.suptitle(f'Infinite Divisibility: {title}')
                plt.tight_layout()
                plt.show()
        
        def stable_distributions():
            """안정분포"""
            print("\n--- α-안정분포 ---")
            print("안정성: X₁ + ... + Xₙ =ᵈ aₙX + bₙ")
            
            # 안정분포 시뮬레이션 (표준 정규분포만)
            alpha = 2  # 가우시안
            n_samples = 1000
            sample_sizes = [1, 2, 4, 8, 16, 32]
            
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # 합의 분포 진화
            colors = plt.cm.viridis(np.linspace(0, 1, len(sample_sizes)))
            
            for i, (n, color) in enumerate(zip(sample_sizes, colors)):
                # n개 독립 정규분포의 합
                samples = np.random.normal(0, 1, (n_samples, n))
                sums = np.sum(samples, axis=1)
                
                # 정규화: Sₙ/√n (안정분포의 정규화 상수)
                normalized_sums = sums / np.sqrt(n)
                
                ax1.hist(normalized_sums, bins=50, density=True, alpha=0.6,
                        color=color, label=f'n = {n}')
            
            # 표준정규분포 (극한)
            x_plot = np.linspace(-4, 4, 1000)
            ax1.plot(x_plot, stats.norm.pdf(x_plot), 'k-', linewidth=3, 
                    label='Standard Normal')
            ax1.set_xlabel('x')
            ax1.set_ylabel('Density')
            ax1.set_title('Stability: Sums of Gaussians')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 특성함수의 안정성
            t_vals = np.linspace(-2, 2, 100)
            
            for i, n in enumerate(sample_sizes[:4]):
                # φₙ(t) = (φ(t))ⁿ for sum of n i.i.d.
                phi_single = np.exp(-0.5 * t_vals**2)  # N(0,1)의 특성함수
                phi_sum = phi_single**n
                
                # 정규화된 합: φ(t/√n)ⁿ
                phi_normalized = phi_single**(n) * np.exp(-0.5 * (t_vals/np.sqrt(n))**2 * n + 0.5 * t_vals**2)
                phi_normalized = np.exp(-0.5 * t_vals**2)  # 간소화
                
                ax2.plot(t_vals, np.real(phi_sum), color=colors[i], linewidth=2,
                        label=f'n = {n}')
            
            ax2.plot(t_vals, np.real(phi_single), 'k--', linewidth=3, label='Single φ(t)')
            ax2.set_xlabel('t')
            ax2.set_ylabel('Re[φ(t)]')
            ax2.set_title('Characteristic Functions')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 코시분포 (α = 1 안정분포)
            cauchy_samples_list = []
            for n in sample_sizes:
                cauchy_samples = np.random.standard_cauchy((n_samples, n))
                cauchy_sums = np.sum(cauchy_samples, axis=1)
                # 코시분포는 정규화 상수가 n (√n이 아님)
                normalized_cauchy = cauchy_sums / n
                cauchy_samples_list.append(normalized_cauchy)
            
            for i, (n, samples) in enumerate(zip(sample_sizes, cauchy_samples_list)):
                if i % 2 == 0:  # 일부만 표시
                    ax3.hist(samples, bins=100, density=True, alpha=0.6,
                            range=(-5, 5), color=colors[i], label=f'n = {n}')
            
            # 표준 코시분포
            ax3.plot(x_plot, stats.cauchy.pdf(x_plot), 'k-', linewidth=3,
                    label='Standard Cauchy')
            ax3.set_xlabel('x')
            ax3.set_ylabel('Density')
            ax3.set_title('Stability: Sums of Cauchy')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # α값에 따른 안정분포 비교
            alpha_values = [0.5, 1.0, 1.5, 2.0]
            x_stable = np.linspace(-3, 3, 1000)
            
            for alpha in alpha_values:
                if alpha == 2:
                    # 가우시안
                    density = stats.norm.pdf(x_stable)
                    label = f'α = {alpha} (Gaussian)'
                elif alpha == 1:
                    # 코시
                    density = stats.cauchy.pdf(x_stable)
                    label = f'α = {alpha} (Cauchy)'
                else:
                    # 근사적 안정분포 (시뮬레이션)
                    continue
                
                ax4.plot(x_stable, density, linewidth=2, label=label)
            
            ax4.set_xlabel('x')
            ax4.set_ylabel('Density')
            ax4.set_title('α-Stable Distributions')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        demonstrate_bc_lemmas()
    
    # ==================== 8. 확률측도의 변환 ====================
    
    def measure_transformations(self) -> None:
        """확률측도의 변환"""
        print("\n=== 확률측도의 변환 ===")
        
        def girsanov_transformation():
            """Girsanov 변환"""
            print("Girsanov 정리: 드리프트 변환을 통한 측도 변경")
            
            T = 1.0
            n = 1000
            dt = T / n
            t = np.linspace(0, T, n + 1)
            n_paths = 1000
            
            # 원래 측도 P: 드리프트 없는 브라운 운동
            # 새로운 측도 Q: 드리프트 μ인 브라운 운동
            
            mu = 1.5  # 드리프트 모수
            
            # P-측도에서의 시뮬레이션
            p_paths = []
            z_processes = []  # 라돈-니코딤 과정
            
            for _ in range(n_paths):
                # 원래 브라운 운동 (P-측도)
                dW = np.random.normal(0, np.sqrt(dt), n)
                W = np.cumsum(np.concatenate([[0], dW]))
                p_paths.append(W)
                
                # Girsanov 밀도: Z_T = exp(μW_T - ½μ²T)
                Z_T = np.exp(mu * W[-1] - 0.5 * mu**2 * T)
                z_processes.append(Z_T)
            
            p_paths = np.array(p_paths)
            z_processes = np.array(z_processes)
            
            # Q-측도에서의 시뮬레이션 (검증용)
            q_paths = []
            for _ in range(n_paths):
                dW_q = np.random.normal(mu * dt, np.sqrt(dt), n)  # 드리프트 추가
                W_q = np.cumsum(np.concatenate([[0], dW_q]))
                q_paths.append(W_q)
            
            q_paths = np.array(q_paths)
            
            # 가중평균으로 Q-분포 근사
            # E_Q[f] ≈ Σ f(Wᵢ) Zᵢ / Σ Zᵢ
            
            weights = z_processes / np.sum(z_processes)
            
            # 최종값들의 분포 비교
            p_final = p_paths[:, -1]
            q_final = q_paths[:, -1]
            
            # 가중 히스토그램 (P-측도에서 Q-분포 근사)
            weighted_final = np.random.choice(p_final, size=n_paths, p=weights)
            
            # 시각화
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # 경로들 비교
            for i in range(min(20, n_paths)):
                ax1.plot(t, p_paths[i], alpha=0.4, linewidth=1, color='blue',
                        label='P-measure' if i == 0 else '')
                ax1.plot(t, q_paths[i], alpha=0.4, linewidth=1, color='red',
                        label='Q-measure' if i == 0 else '')
            
            ax1.set_xlabel('Time')
            ax1.set_ylabel('W(t)')
            ax1.set_title('Brownian Paths under P and Q')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 최종값 분포 비교
            ax2.hist(p_final, bins=50, density=True, alpha=0.5, color='blue',
                    label='P-measure')
            ax2.hist(q_final, bins=50, density=True, alpha=0.5, color='red',
                    label='Q-measure')
            ax2.hist(weighted_final, bins=50, density=True, alpha=0.7, 
                    color='green', label='Weighted P→Q')
            
            # 이론적 분포들
            x_plot = np.linspace(-3, 5, 1000)
            p_theoretical = stats.norm.pdf(x_plot, 0, np.sqrt(T))
            q_theoretical = stats.norm.pdf(x_plot, mu * T, np.sqrt(T))
            
            ax2.plot(x_plot, p_theoretical, 'blue', linewidth=3, linestyle=':',
                    label='P: N(0,T)')
            ax2.plot(x_plot, q_theoretical, 'red', linewidth=3, linestyle=':',
                    label='Q: N(μT,T)')
            
            ax2.set_xlabel('W(T)')
            ax2.set_ylabel('Density')
            ax2.set_title('Final Value Distributions')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 라돈-니코딤 과정
            ax3.hist(z_processes, bins=50, density=True, alpha=0.7,
                    color='purple', edgecolor='black')
            
            # 이론적 분포: Z_T ~ log-normal
            # log Z_T = μW_T - ½μ²T ~ N(-½μ²T, μ²T)
            log_mean = -0.5 * mu**2 * T
            log_std = mu * np.sqrt(T)
            
            z_theoretical = stats.lognorm.pdf(x_plot[x_plot > 0], log_std, scale=np.exp(log_mean))
            ax3.plot(x_plot[x_plot > 0], z_theoretical, 'red', linewidth=3,
                    label='Theoretical')
            
            ax3.set_xlabel('Z_T')
            ax3.set_ylabel('Density')
            ax3.set_title('Radon-Nikodym Process Z_T')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # Novikov 조건 확인
            # E[exp(½∫₀ᵀ θ²s ds)] < ∞
            novikov_exponential = np.exp(0.5 * mu**2 * T)
            
            ax4.bar(['Novikov Condition'], [novikov_exponential], alpha=0.7, color='orange')
            ax4.set_ylabel('exp(½μ²T)')
            ax4.set_title(f'Novikov: exp(½μ²T) = {novikov_exponential:.4f}')
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
            print(f"\nGirsanov 변환 검증:")
            print(f"  P-측도 최종값 평균: {np.mean(p_final):.6f} (이론: 0)")
            print(f"  Q-측도 최종값 평균: {np.mean(q_final):.6f} (이론: {mu * T})")
            print(f"  가중 평균: {np.average(p_final, weights=weights):.6f}")
            print(f"  Z_T 평균: {np.mean(z_processes):.6f} (이론: 1)")
        
        girsanov_transformation()
    
    # ==================== 9. 최적수송 ====================
    
    def optimal_transport(self) -> None:
        """최적수송 이론"""
        print("\n=== 최적수송 ===")
        
        def wasserstein_distance():
            """Wasserstein 거리"""
            print("Wasserstein 거리: W₁(μ,ν) = inf ∫|x-y| γ(dx,dy)")
            
            # 두 1차원 분포
            n_samples = 1000
            
            # 분포 1: N(0, 1)
            mu1_samples = np.random.normal(0, 1, n_samples)
            
            # 분포 2: N(2, 1.5²)
            mu2_samples = np.random.normal(2, 1.5, n_samples)
            
            # 경험적 Wasserstein 거리 (1차원에서는 분위수 거리)
            mu1_sorted = np.sort(mu1_samples)
            mu2_sorted = np.sort(mu2_samples)
            
            empirical_w1 = np.mean(np.abs(mu1_sorted - mu2_sorted))
            
            # 이론적 Wasserstein 거리 (가우시안간)
            # W₁(N(m₁,σ₁²), N(m₂,σ₂²)) = |m₁-m₂| + |σ₁-σ₂|
            theoretical_w1 = abs(0 - 2) + abs(1 - 1.5)
            
            print(f"경험적 W₁ 거리: {empirical_w1:.4f}")
            print(f"이론적 W₁ 거리: {theoretical_w1:.4f}")
            
            # 최적 수송맵 (1차원에서는 분위수 함수)
            def optimal_transport_map(x, mu1_sorted, mu2_sorted):
                """1차원 최적 수송맵"""
                # x의 mu1에서의 quantile 찾기
                quantile = np.searchsorted(mu1_sorted, x) / len(mu1_sorted)
                quantile = np.clip(quantile, 0, 0.999)
                
                # 해당 quantile에서 mu2의 값
                index = int(quantile * len(mu2_sorted))
                return mu2_sorted[index]
            
            # 수송맵 적용
            transported_samples = []
            for sample in mu1_samples:
                transported = optimal_transport_map(sample, mu1_sorted, mu2_sorted)
                transported_samples.append(transported)
            
            transported_samples = np.array(transported_samples)
            
            # 시각화
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # 원본 분포들
            x_plot = np.linspace(-4, 6, 1000)
            density1 = stats.norm.pdf(x_plot, 0, 1)
            density2 = stats.norm.pdf(x_plot, 2, 1.5)
            
            ax1.hist(mu1_samples, bins=50, density=True, alpha=0.6, color='blue',
                    label='μ₁: N(0,1)')
            ax1.hist(mu2_samples, bins=50, density=True, alpha=0.6, color='red',
                    label='μ₂: N(2,1.5²)')
            ax1.plot(x_plot, density1, 'blue', linewidth=3)
            ax1.plot(x_plot, density2, 'red', linewidth=3)
            ax1.set_xlabel('x')
            ax1.set_ylabel('Density')
            ax1.set_title('Original Distributions')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 수송된 분포
            ax2.hist(transported_samples, bins=50, density=True, alpha=0.6, 
                    color='green', label='Transported μ₁')
            ax2.hist(mu2_samples, bins=50, density=True, alpha=0.6, color='red',
                    label='Target μ₂')
            ax2.set_xlabel('x')
            ax2.set_ylabel('Density')
            ax2.set_title('Transported vs Target')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 수송맵
            sample_indices = np.argsort(mu1_samples)[:100]  # 정렬된 샘플 일부
            sorted_original = mu1_samples[sample_indices]
            sorted_transported = transported_samples[sample_indices]
            
            ax3.scatter(sorted_original, sorted_transported, alpha=0.6, s=20)
            ax3.plot([np.min(sorted_original), np.max(sorted_original)],
                    [np.min(sorted_original), np.max(sorted_original)],
                    'r--', linewidth=2, label='Identity')
            ax3.set_xlabel('Original x')
            ax3.set_ylabel('Transported T(x)')
            ax3.set_title('Optimal Transport Map')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # 비용과 Wasserstein 거리
            costs = []
            alphas = np.linspace(0, 1, 11)
            
            for alpha in alphas:
                # 선형 보간: (1-α)μ₁ + αμ₂
                interpolated = (1 - alpha) * mu1_samples + alpha * transported_samples
                
                # 거리 비용
                cost = np.mean(np.abs(interpolated - mu1_samples))
                costs.append(cost)
            
            ax4.plot(alphas, costs, 'purple', linewidth=3, marker='o')
            ax4.set_xlabel('Interpolation Parameter α')
            ax4.set_ylabel('Average Transport Cost')
            ax4.set_title('Transport Cost along Geodesic')
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        girsanov_transformation()
    
    # ==================== 10. 현대적 응용 ====================
    
    def modern_applications(self) -> None:
        """현대적 응용들"""
        print("\n=== 현대적 응용 ===")
        
        def information_geometry():
            """정보기하학"""
            print("정보기하학: 확률분포들의 기하학적 구조")
            
            # 지수족: p(x;θ) = h(x) exp(θᵀT(x) - A(θ))
            # 예: 정규분포족 N(μ, σ²)
            
            # 모수 격자
            mu_range = np.linspace(-2, 2, 20)
            sigma_range = np.linspace(0.5, 2, 20)
            Mu, Sigma = np.meshgrid(mu_range, sigma_range)
            
            # Fisher 정보 행렬 (정규분포)
            # I(μ,σ) = [[1/σ², 0], [0, 2/σ²]]
            
            def fisher_information_gaussian(mu, sigma):
                """가우시안의 Fisher 정보행렬"""
                return np.array([[1/sigma**2, 0], 
                               [0, 2/sigma**2]])
            
            def kl_divergence_gaussian(mu1, sigma1, mu2, sigma2):
                """가우시안간 KL 발산"""
                return (np.log(sigma2/sigma1) + 
                       (sigma1**2 + (mu1 - mu2)**2)/(2*sigma2**2) - 0.5)
            
            # KL 발산 필드 (기준: N(0, 1))
            mu0, sigma0 = 0, 1
            kl_values = np.zeros_like(Mu)
            
            for i in range(len(mu_range)):
                for j in range(len(sigma_range)):
                    kl_values[j, i] = kl_divergence_gaussian(mu0, sigma0, 
                                                            Mu[j, i], Sigma[j, i])
            
            # 시각화
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # KL 발산 등고선
            contour = ax1.contour(Mu, Sigma, kl_values, levels=20)
            ax1.clabel(contour, inline=True, fontsize=8)
            ax1.contourf(Mu, Sigma, kl_values, levels=20, alpha=0.6, cmap='viridis')
            ax1.scatter([mu0], [sigma0], color='red', s=100, marker='*', 
                       label='Reference N(0,1)')
            ax1.set_xlabel('μ')
            ax1.set_ylabel('σ')
            ax1.set_title('KL Divergence from N(0,1)')
            ax1.legend()
            plt.colorbar(ax1.contourf(Mu, Sigma, kl_values, levels=20, cmap='viridis'), ax=ax1)
            
            # Fisher 정보의 determinant (정보 기하학적 볼륨)
            fisher_dets = 2 / Sigma**4  # det([[1/σ², 0], [0, 2/σ²]]) = 2/σ⁴
            
            ax2.contourf(Mu, Sigma, fisher_dets, levels=20, cmap='plasma')
            ax2.set_xlabel('μ')
            ax2.set_ylabel('σ')
            ax2.set_title('Fisher Information Determinant')
            plt.colorbar(ax2.contourf(Mu, Sigma, fisher_dets, levels=20, cmap='plasma'), ax=ax2)
            
            # 최대우도추정의 분산
            # Cramér-Rao: Var(θ̂) ≥ I(θ)⁻¹
            sample_sizes = [10, 50, 100, 500, 1000]
            
            true_mu, true_sigma = 1.0, 1.5
            mu_estimates = []
            sigma_estimates = []
            
            for n in sample_sizes:
                # 여러 시행
                n_trials = 500
                mu_ests = []
                sigma_ests = []
                
                for _ in range(n_trials):
                    samples = np.random.normal(true_mu, true_sigma, n)
                    mu_est = np.mean(samples)
                    sigma_est = np.std(samples, ddof=1)
                    mu_ests.append(mu_est)
                    sigma_ests.append(sigma_est)
                
                mu_estimates.append(mu_ests)
                sigma_estimates.append(sigma_ests)
            
            # Cramér-Rao 경계
            cramer_rao_mu = [true_sigma**2 / n for n in sample_sizes]
            cramer_rao_sigma = [true_sigma**2 / (2 * n) for n in sample_sizes]
            
            empirical_var_mu = [np.var(ests) for ests in mu_estimates]
            empirical_var_sigma = [np.var(ests) for ests in sigma_estimates]
            
            ax3.loglog(sample_sizes, empirical_var_mu, 'bo-', linewidth=2, 
                      markersize=8, label='Empirical Var(μ̂)')
            ax3.loglog(sample_sizes, cramer_rao_mu, 'b--', linewidth=2,
                      label='Cramér-Rao for μ')
            ax3.loglog(sample_sizes, empirical_var_sigma, 'ro-', linewidth=2,
                      markersize=8, label='Empirical Var(σ̂)')
            ax3.loglog(sample_sizes, cramer_rao_sigma, 'r--', linewidth=2,
                      label='Cramér-Rao for σ')
            ax3.set_xlabel('Sample Size n')
            ax3.set_ylabel('Variance')
            ax3.set_title('Cramér-Rao Lower Bound')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # 효율성 (경험적 분산 / Cramér-Rao 하한)
            efficiency_mu = np.array(empirical_var_mu) / np.array(cramer_rao_mu)
            efficiency_sigma = np.array(empirical_var_sigma) / np.array(cramer_rao_sigma)
            
            ax4.semilogx(sample_sizes, efficiency_mu, 'bo-', linewidth=2,
                        markersize=8, label='μ efficiency')
            ax4.semilogx(sample_sizes, efficiency_sigma, 'ro-', linewidth=2,
                        markersize=8, label='σ efficiency')
            ax4.axhline(1, color='green', linestyle='--', linewidth=2,
                       label='Optimal efficiency')
            ax4.set_xlabel('Sample Size n')
            ax4.set_ylabel('Efficiency = Var(θ̂) / CR bound')
            ax4.set_title('MLE Efficiency')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        def concentration_measure():
            """측도의 집중현상"""
            print("\n--- 측도의 집중현상 ---")
            print("집중현상: P(|f - E[f]| ≥ t) ≤ 2exp(-t²/(2σ²))")
            
            # 고차원 구면에서의 집중
            dimensions = [2, 5, 10, 20, 50, 100]
            n_samples = 5000
            
            concentration_data = []
            
            for d in dimensions:
                # d차원 단위구면에서 균등분포
                # 정규분포를 정규화하여 구면 위에 투영
                samples = np.random.normal(0, 1, (n_samples, d))
                norms = np.linalg.norm(samples, axis=1)
                sphere_samples = samples / norms[:, np.newaxis]
                
                # 첫 번째 좌표의 분포 (집중 측도)
                first_coords = sphere_samples[:, 0]
                concentration_data.append(first_coords)
            
            # 시각화
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # 여러 차원에서의 첫 번째 좌표 분포
            colors = plt.cm.viridis(np.linspace(0, 1, len(dimensions)))
            
            for i, (d, coords, color) in enumerate(zip(dimensions, concentration_data, colors)):
                if i % 2 == 0:  # 일부만 표시
                    ax1.hist(coords, bins=50, density=True, alpha=0.6, color=color,
                           label=f'd = {d}')
            
            ax1.set_xlabel('First Coordinate')
            ax1.set_ylabel('Density')
            ax1.set_title('Concentration on High-Dimensional Sphere')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 분산의 차원 의존성
            variances = [np.var(coords) for coords in concentration_data]
            theoretical_vars = [1/d for d in dimensions]  # 이론값
            
            ax2.loglog(dimensions, variances, 'bo-', linewidth=2, markersize=8,
                      label='Empirical')
            ax2.loglog(dimensions, theoretical_vars, 'r--', linewidth=2,
                      label='Theoretical 1/d')
            ax2.set_xlabel('Dimension d')
            ax2.set_ylabel('Var[X₁]')
            ax2.set_title('Variance Decay with Dimension')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 집중 부등식 검증
            # P(|X₁| ≥ t) ≤ 2exp(-dt²/2) (대략적)
            d_test = 50
            coords_test = concentration_data[dimensions.index(d_test)]
            
            t_values = np.linspace(0, 0.5, 50)
            empirical_probs = []
            theoretical_bounds = []
            
            for t in t_values:
                emp_prob = np.mean(np.abs(coords_test) >= t)
                empirical_probs.append(emp_prob)
                
                # 집중 부등식 (근사)
                bound = 2 * np.exp(-d_test * t**2 / 2)
                theoretical_bounds.append(bound)
            
            ax3.semilogy(t_values, empirical_probs, 'b-', linewidth=2,
                        label='Empirical')
            ax3.semilogy(t_values, theoretical_bounds, 'r--', linewidth=2,
                        label='Concentration Bound')
            ax3.set_xlabel('Threshold t')
            ax3.set_ylabel('P(|X₁| ≥ t)')
            ax3.set_title(f'Concentration Inequality (d = {d_test})')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # 차원별 집중도
            concentration_indices = []
            for coords in concentration_data:
                # 중심 50% 구간에 포함되는 비율
                q25, q75 = np.percentile(coords, [25, 75])
                concentration_index = np.mean((coords >= q25) & (coords <= q75))
                concentration_indices.append(concentration_index)
            
            ax4.semilogx(dimensions, concentration_indices, 'go-', linewidth=2,
                        markersize=8)
            ax4.set_xlabel('Dimension d')
            ax4.set_ylabel('Concentration Index')
            ax4.set_title('Measure Concentration vs Dimension')
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
            print(f"\n집중현상 분석:")
            for i, d in enumerate(dimensions[::2]):  # 일부만
                idx = dimensions.index(d)
                print(f"  d = {d}: Var[X₁] = {variances[idx]:.6f}, "
                      f"이론 = {theoretical_vars[idx]:.6f}")
        
        wasserstein_distance()
        concentration_measure()
    
    def random_matrix_theory(self) -> None:
        """무작위 행렬 이론"""
        print("\n=== 무작위 행렬 이론 ===")
        
        def wigner_semicircle_law():
            """Wigner 반원법칙"""
            print("Wigner 반원법칙: 무작위 대칭행렬의 고유값 분포")
            
            matrix_sizes = [50, 100, 200, 500]
            n_matrices = 100
            
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            axes = [ax1, ax2, ax3, ax4]
            
            all_eigenvalues = []
            
            for idx, n in enumerate(matrix_sizes):
                if idx < 4:
                    eigenvalues_collection = []
                    
                    for _ in range(n_matrices):
                        # Wigner 행렬: 대칭, 대각선은 N(0,1), 비대각선은 N(0,1/2)
                        A = np.random.normal(0, 1, (n, n))
                        # 대칭화
                        W = (A + A.T) / 2
                        # 정규화
                        W = W / np.sqrt(n)
                        
                        eigenvals = np.linalg.eigvals(W)
                        eigenvalues_collection.extend(eigenvals)
                    
                    all_eigenvalues.append(eigenvalues_collection)
                    
                    # 히스토그램
                    axes[idx].hist(eigenvalues_collection, bins=50, density=True, 
                                 alpha=0.7, color='lightblue', edgecolor='black',
                                 label='Empirical')
                    
                    # 이론적 반원분포: ρ(x) = (1/2π)√(4-x²) for |x| ≤ 2
                    x_theory = np.linspace(-2, 2, 1000)
                    semicircle_density = np.sqrt(4 - x_theory**2) / (2 * np.pi)
                    
                    # 범위 조정
                    x_range = np.linspace(np.min(eigenvalues_collection), 
                                        np.max(eigenvalues_collection), 1000)
                    if np.max(np.abs(eigenvalues_collection)) < 3:
                        axes[idx].plot(x_theory, semicircle_density, 'r-', linewidth=3,
                                     label='Semicircle Law')
                    
                    axes[idx].set_xlabel('Eigenvalue')
                    axes[idx].set_ylabel('Density')
                    axes[idx].set_title(f'Wigner Matrix {n}×{n}')
                    axes[idx].legend()
                    axes[idx].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
            # 스펙트럼 통계
            print(f"\n스펙트럼 분석:")
            for i, n in enumerate(matrix_sizes):
                if i < len(all_eigenvalues):
                    eigenvals = np.array(all_eigenvalues[i])
                    print(f"  {n}×{n}: 평균 = {np.mean(eigenvals):.6f}, "
                          f"표준편차 = {np.std(eigenvals):.4f}, "
                          f"범위 = [{np.min(eigenvals):.3f}, {np.max(eigenvals):.3f}]")
        
        def marchenko_pastur_law():
            """Marchenko-Pastur 법칙"""
            print("\n--- Marchenko-Pastur 법칙 ---")
            print("표본공분산행렬의 고유값 분포")
            
            # 데이터 행렬: X는 p×n (p 변수, n 관측)
            p_values = [100, 200]  # 변수 개수
            n_values = [200, 400]  # 샘플 개수
            n_matrices = 50
            
            fig, axes = plt.subplots(1, 2, figsize=(15, 5))
            
            for idx, (p, n) in enumerate(zip(p_values, n_values)):
                ratio = p / n  # γ = p/n
                
                eigenvalues_mp = []
                
                for _ in range(n_matrices):
                    # 데이터 행렬
                    X = np.random.normal(0, 1, (p, n))
                    
                    # 표본공분산행렬
                    S = X @ X.T / n
                    
                    eigenvals = np.linalg.eigvals(S)
                    eigenvalues_mp.extend(eigenvals)
                
                # 히스토그램
                axes[idx].hist(eigenvalues_mp, bins=50, density=True, alpha=0.7,
                             color='lightcoral', edgecolor='black', label='Empirical')
                
                # Marchenko-Pastur 밀도
                # ρ(x) = (1/2πγx)√((b-x)(x-a)) for x ∈ [a,b]
                # a = (1-√γ)², b = (1+√γ)²
                gamma = ratio
                if gamma <= 1:
                    a = (1 - np.sqrt(gamma))**2
                    b = (1 + np.sqrt(gamma))**2
                    
                    x_mp = np.linspace(a, b, 1000)
                    mp_density = (1/(2*np.pi*gamma*x_mp)) * np.sqrt((b - x_mp) * (x_mp - a))
                    
                    axes[idx].plot(x_mp, mp_density, 'red', linewidth=3,
                                 label='Marchenko-Pastur')
                
                axes[idx].set_xlabel('Eigenvalue')
                axes[idx].set_ylabel('Density')
                axes[idx].set_title(f'Sample Covariance: p={p}, n={n}, γ={gamma:.2f}')
                axes[idx].legend()
                axes[idx].grid(True, alpha=0.3)
                
                print(f"p = {p}, n = {n}, γ = {gamma:.3f}")
                if gamma <= 1:
                    print(f"  지지집합: [{a:.3f}, {b:.3f}]")
                    print(f"  경험적 범위: [{np.min(eigenvalues_mp):.3f}, {np.max(eigenvalues_mp):.3f}]")
            
            plt.tight_layout()
            plt.show()
        
        wigner_semicircle_law()
        marchenko_pastur_law()
    
    # ==================== 종합 데모 ====================
    
    def comprehensive_demo(self) -> None:
        """측도론적 확률론과 르베그 적분의 종합 데모"""
        print("=" * 80)
        print("측도론적 확률론과 르베그 적분 - 종합 데모")
        print("=" * 80)
        
        # 1. 측도론의 기초
        self.measure_theory_foundations()
        self.measure_properties()
        
        # 2. 가측함수와 적분
        self.measurable_functions_integration()
        self.convergence_theorems()
        
        # 3. 곱측도와 푸비니 정리
        self.product_measures_fubini()
        
        # 4. 라돈-니코딤 정리
        self.radon_nikodym_theorem()
        self.lebesgue_decomposition()
        
        # 5. 조건부 기댓값
        self.conditional_expectation_theory()
        
        # 6. 독립성과 0-1 법칙
        self.independence_zero_one_laws()
        self.borel_cantelli_lemmas()
        
        # 7. 특성함수와 무한분해성
        self.characteristic_functions_infinite_divisibility()
        
        # 8. 확률측도의 변환
        self.measure_transformations()
        
        # 9. 최적수송과 정보기하학
        self.optimal_transport()
        
        # 10. 현대적 응용
        self.modern_applications()
        self.random_matrix_theory()

def main():
    """메인 실행 함수"""
    measure_theory = MeasureTheoreticProbability()
    
    print("측도론적 확률론과 르베그 적분 (Measure-Theoretic Probability and Lebesgue Integration)")
    print("=" * 90)
    print()
    print("이 프로그램은 다음 주제들을 다룹니다:")
    print("• σ-대수와 가측공간")
    print("• 측도의 정의와 성질")
    print("• 가측함수와 단순함수 근사")
    print("• 르베그 적분의 구성")
    print("• 수렴정리들 (MCT, DCT, Fatou)")
    print("• 곱측도와 푸비니 정리")
    print("• 라돈-니코딤 정리와 절대연속성")
    print("• 르베그 분해와 특이성")
    print("• 조건부 기댓값의 측도론적 구조")
    print("• 독립성과 0-1 법칙들")
    print("• 보렐-칸텔리 보조정리")
    print("• 특성함수와 무한분해성")
    print("• 레비-킨친 공식")
    print("• 안정분포와 attraction domain")
    print("• Girsanov 변환과 측도변환")
    print("• 최적수송과 Wasserstein 거리")
    print("• 정보기하학과 Fisher 정보")
    print("• 측도의 집중현상")
    print("• 무작위 행렬 이론")
    print("• Wigner 반원법칙과 Marchenko-Pastur")
    print()
    
    # 종합 데모 실행
    measure_theory.comprehensive_demo()
    
    print("\n" + "=" * 90)
    print("측도론적 확률론과 르베그 적분 학습 완료!")
    print("다음: Day 67 - Wiener 측도와 함수적분")
    print("=" * 90)

if __name__ == "__main__":
    main()