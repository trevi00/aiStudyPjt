"""
Day 87: 콤팩트 작용소의 스펙트럼 이론
콤팩트 작용소의 성질과 스펙트럼 구조를 구현하고 시각화
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import svd, eigh, norm
from scipy.sparse import diags
from scipy.integrate import quad, dblquad
from scipy.special import legendre
import warnings
warnings.filterwarnings('ignore')

class CompactOperators:
    """콤팩트 작용소 스펙트럼 이론 클래스"""
    
    def __init__(self):
        """초기화"""
        self.results = {}
        print("=== 콤팩트 작용소의 스펙트럼 이론 ===")
        print("Riesz-Schauder 정리와 특이값 분해")
        print("-" * 50)
    
    # 1. 적분작용소의 이산화와 스펙트럼
    def integral_operator_discretization(self, n=50):
        """적분작용소의 이산화와 스펙트럼 분석"""
        print("\n1. 적분작용소의 이산화와 스펙트럼")
        print("-" * 40)
        
        # 구간 [0, 1]을 n개 점으로 이산화
        x = np.linspace(0, 1, n)
        dx = 1 / (n - 1)
        
        # 여러 종류의 커널 함수들
        kernels = {
            'degenerate': lambda x, y: x * y,  # 퇴화 커널
            'symmetric': lambda x, y: np.exp(-(x-y)**2),  # 대칭 커널
            'volterra': lambda x, y: 1.0 if x >= y else 0.0,  # 볼테라 형
            'hilbert_schmidt': lambda x, y: np.sin(np.pi * x) * np.cos(np.pi * y)
        }
        
        kernel_results = {}
        
        for name, kernel_func in kernels.items():
            print(f"\n{name.upper()} 커널:")
            
            # 커널 행렬 구성
            K = np.zeros((n, n))
            for i in range(n):
                for j in range(n):
                    K[i, j] = kernel_func(x[i], x[j]) * dx
            
            # 고유값 분해 (대칭인 경우)
            if name in ['degenerate', 'symmetric']:
                eigenvals, eigenvecs = eigh(K)
                # 내림차순 정렬
                idx = np.argsort(np.abs(eigenvals))[::-1]
                eigenvals = eigenvals[idx]
                eigenvecs = eigenvecs[:, idx]
                
                # 0이 아닌 고유값들
                nonzero_eigenvals = eigenvals[np.abs(eigenvals) > 1e-10]
                
                print(f"  총 고유값 개수: {len(eigenvals)}")
                print(f"  0이 아닌 고유값 개수: {len(nonzero_eigenvals)}")
                print(f"  최대 고유값: {eigenvals[0]:.6f}")
                print(f"  고유값 감소율: {eigenvals[:5]}")
                
                # 퇴화 커널의 경우 이론적 검증
                if name == 'degenerate':
                    # k(x,y) = xy 커널의 경우, 계수 1인 고유값 하나만 0이 아님
                    theoretical_eigenval = dx * np.sum(x**2)  # ∫₀¹ x² dx = 1/3에 근사
                    print(f"  이론적 최대 고유값: {theoretical_eigenval:.6f}")
            
            # 특이값 분해
            U, s, Vt = svd(K)
            singular_values = s[s > 1e-10]
            
            print(f"  특이값 개수: {len(singular_values)}")
            print(f"  최대 특이값: {singular_values[0]:.6f}")
            print(f"  특이값 감소: {singular_values[:5]}")
            
            kernel_results[name] = {
                'kernel_matrix': K,
                'eigenvalues': eigenvals if name in ['degenerate', 'symmetric'] else None,
                'eigenvectors': eigenvecs if name in ['degenerate', 'symmetric'] else None,
                'singular_values': singular_values,
                'grid': x
            }
        
        self.results['integral_operators'] = kernel_results
        return kernel_results
    
    # 2. Hilbert-Schmidt 작용소 분석
    def hilbert_schmidt_analysis(self, n=40):
        """Hilbert-Schmidt 작용소의 분석"""
        print("\n2. Hilbert-Schmidt 작용소 분석")
        print("-" * 40)
        
        # 2D 그리드
        x = np.linspace(-1, 1, n)
        y = np.linspace(-1, 1, n)
        X, Y = np.meshgrid(x, y)
        dx = x[1] - x[0]
        dy = y[1] - y[0]
        
        # 여러 Hilbert-Schmidt 커널들
        kernels_2d = {
            'gaussian': lambda x, y: np.exp(-(x**2 + y**2)),
            'polynomial': lambda x, y: (1 + x*y)**2,
            'trigonometric': lambda x, y: np.sin(np.pi*x) * np.cos(np.pi*y),
            'exponential': lambda x, y: np.exp(-np.abs(x-y))
        }
        
        hs_results = {}
        
        for name, kernel_func in kernels_2d.items():
            print(f"\n{name.upper()} 커널:")
            
            # 커널 행렬
            K = kernel_func(X, Y) * dx * dy
            
            # Hilbert-Schmidt 노름 계산
            hs_norm_squared = np.sum(K**2) * dx * dy
            hs_norm = np.sqrt(hs_norm_squared)
            
            # 작용소 노름 (최대 특이값)
            U, s, Vt = svd(K)
            operator_norm = s[0]
            
            # 특이값들
            significant_sv = s[s > 1e-10]
            
            print(f"  Hilbert-Schmidt 노름: {hs_norm:.6f}")
            print(f"  작용소 노름: {operator_norm:.6f}")
            print(f"  비율 (HS/Op): {hs_norm/operator_norm:.2f}")
            print(f"  유효 특이값 개수: {len(significant_sv)}")
            
            # 특이값 감소율 분석
            if len(significant_sv) > 5:
                decay_rates = [significant_sv[i]/significant_sv[i+1] 
                             for i in range(min(5, len(significant_sv)-1))]
                print(f"  특이값 감소율: {decay_rates}")
            
            hs_results[name] = {
                'kernel_matrix': K,
                'hs_norm': hs_norm,
                'operator_norm': operator_norm,
                'singular_values': significant_sv,
                'X': X, 'Y': Y
            }
        
        self.results['hilbert_schmidt'] = hs_results
        return hs_results
    
    # 3. 특이값 분해 (SVD) 시연
    def svd_demonstration(self):
        """특이값 분해의 기하학적 해석"""
        print("\n3. 특이값 분해 (SVD) 시연")
        print("-" * 40)
        
        # 간단한 2x3 행렬 예시
        A = np.array([[3, 2, 1],
                     [1, 1, 2]])
        
        print("원래 행렬 A:")
        print(A)
        
        # SVD 분해
        U, s, Vt = svd(A)
        
        print(f"\nU (왼쪽 특이벡터들):\n{U}")
        print(f"특이값들: {s}")
        print(f"V^T (오른쪽 특이벡터들):\n{Vt}")
        
        # 재구성 확인
        A_reconstructed = U @ np.diag(s) @ Vt
        reconstruction_error = np.linalg.norm(A - A_reconstructed, 'fro')
        print(f"\n재구성 오차: {reconstruction_error:.2e}")
        
        # 저계수 근사
        print("\n저계수 근사:")
        for k in range(1, len(s)+1):
            A_k = U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]
            error_k = np.linalg.norm(A - A_k, 'fro')
            relative_error = error_k / np.linalg.norm(A, 'fro')
            print(f"  계수 {k}: 절대 오차 = {error_k:.4f}, 상대 오차 = {relative_error:.4f}")
        
        # 더 복잡한 예시: 랜덤 행렬
        m, n = 20, 15
        A_random = np.random.randn(m, n)
        U_r, s_r, Vt_r = svd(A_random)
        
        # 특이값 감소 분석
        cumulative_energy = np.cumsum(s_r**2) / np.sum(s_r**2)
        
        print(f"\n랜덤 행렬 ({m}×{n}):")
        print(f"특이값 개수: {len(s_r)}")
        print(f"최대 특이값: {s_r[0]:.4f}")
        print(f"최소 특이값: {s_r[-1]:.4f}")
        print(f"조건수: {s_r[0]/s_r[-1]:.2f}")
        
        # 90% 에너지를 포함하는 계수 찾기
        rank_90 = np.argmax(cumulative_energy >= 0.9) + 1
        print(f"90% 에너지 포함 계수: {rank_90}")
        
        self.results['svd_demo'] = {
            'simple_matrix': A,
            'U': U, 's': s, 'Vt': Vt,
            'random_matrix': A_random,
            'random_singular_values': s_r,
            'cumulative_energy': cumulative_energy,
            'rank_90': rank_90
        }
        
        return s_r, cumulative_energy
    
    # 4. Fredholm 적분방정식 시뮬레이션
    def fredholm_equation_simulation(self, n=30):
        """Fredholm 적분방정식의 수치해법"""
        print("\n4. Fredholm 적분방정식 시뮬레이션")
        print("-" * 40)
        
        # 구간 [0, 1]에서 이산화
        x = np.linspace(0, 1, n)
        dx = 1 / (n - 1)
        
        # 커널 함수: k(x,y) = exp(-|x-y|)
        def kernel(x, y):
            return np.exp(-np.abs(x - y))
        
        # 커널 행렬 구성
        K = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                K[i, j] = kernel(x[i], x[j]) * dx
        
        # 제2종 Fredholm 방정식: f - λKf = g
        lambda_values = [0.5, 1.0, 1.5, 2.0]
        
        # 우변 함수 g(x) = x(1-x)
        g = x * (1 - x)
        
        fredholm_results = {}
        
        for lam in lambda_values:
            print(f"\nλ = {lam}:")
            
            # (I - λK) 시스템
            system_matrix = np.eye(n) - lam * K
            
            # 조건수 확인
            cond_num = np.linalg.cond(system_matrix)
            print(f"  조건수: {cond_num:.2f}")
            
            try:
                if cond_num < 1e12:  # 수치적으로 안정한 경우
                    # 해 계산
                    f_solution = np.linalg.solve(system_matrix, g)
                    
                    # 해의 검증
                    residual = system_matrix @ f_solution - g
                    residual_norm = np.linalg.norm(residual)
                    
                    print(f"  해를 찾았음")
                    print(f"  잔차 노름: {residual_norm:.2e}")
                    print(f"  해의 노름: {np.linalg.norm(f_solution):.4f}")
                    
                    fredholm_results[lam] = {
                        'solution': f_solution,
                        'residual_norm': residual_norm,
                        'solvable': True
                    }
                else:
                    print(f"  특이에 가까움 (조건수가 큼)")
                    fredholm_results[lam] = {'solvable': False}
                    
            except np.linalg.LinAlgError:
                print(f"  해가 없음 (특이 시스템)")
                fredholm_results[lam] = {'solvable': False}
        
        # K의 고유값들 확인 (1/λ가 고유값에 가까울 때 문제 발생)
        eigenvals_K = np.linalg.eigvals(K)
        print(f"\n커널 K의 고유값들 (절댓값 기준 상위 5개):")
        eigenvals_sorted = sorted(eigenvals_K, key=abs, reverse=True)
        for i, ev in enumerate(eigenvals_sorted[:5]):
            print(f"  λ_{i+1} = {ev:.6f} (역수: {1/ev:.6f})")
        
        self.results['fredholm'] = {
            'kernel_matrix': K,
            'grid': x,
            'rhs': g,
            'solutions': fredholm_results,
            'kernel_eigenvalues': eigenvals_K
        }
        
        return fredholm_results
    
    # 5. Mercer 정리 시뮬레이션
    def mercer_theorem_simulation(self, n=40):
        """Mercer 정리의 시뮬레이션 (양정 커널)"""
        print("\n5. Mercer 정리 시뮬레이션")
        print("-" * 40)
        
        x = np.linspace(-1, 1, n)
        dx = x[1] - x[0]
        
        # 양정 대칭 커널: k(x,y) = exp(-α|x-y|²)
        alpha = 2.0
        
        def positive_kernel(x, y):
            return np.exp(-alpha * (x - y)**2)
        
        # 커널 행렬
        K = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                K[i, j] = positive_kernel(x[i], x[j]) * dx
        
        # 고유값 분해 (대칭이므로 eigh 사용)
        eigenvals, eigenvecs = eigh(K)
        
        # 양의 고유값들만 선택 (내림차순)
        positive_indices = eigenvals > 1e-10
        pos_eigenvals = eigenvals[positive_indices][::-1]  # 내림차순
        pos_eigenvecs = eigenvecs[:, positive_indices][:, ::-1]
        
        print(f"양정 커널 분석 (α = {alpha}):")
        print(f"  양의 고유값 개수: {len(pos_eigenvals)}")
        print(f"  최대 고유값: {pos_eigenvals[0]:.6f}")
        print(f"  고유값 합: {np.sum(pos_eigenvals):.6f}")
        print(f"  trace(K): {np.trace(K):.6f}")
        
        # Mercer 전개: k(x,y) = Σ λₙ φₙ(x) φₙ(y)
        # 첫 몇 개 항으로 근사
        n_terms_list = [1, 3, 5, 10, min(15, len(pos_eigenvals))]
        
        print(f"\nMercer 전개 근사 오차:")
        for n_terms in n_terms_list:
            if n_terms <= len(pos_eigenvals):
                # 근사 커널 재구성
                K_approx = np.zeros_like(K)
                for k in range(n_terms):
                    phi_k = pos_eigenvecs[:, k].reshape(-1, 1)
                    K_approx += pos_eigenvals[k] * (phi_k @ phi_k.T)
                
                # 근사 오차
                error = np.linalg.norm(K - K_approx, 'fro')
                relative_error = error / np.linalg.norm(K, 'fro')
                
                print(f"  {n_terms:2d}항: 절대 오차 = {error:.4f}, 상대 오차 = {relative_error:.4f}")
        
        # 고유함수들의 직교성 확인
        orthogonality_matrix = pos_eigenvecs.T @ pos_eigenvecs * dx
        orthogonality_error = np.linalg.norm(orthogonality_matrix - np.eye(len(pos_eigenvals)), 'fro')
        print(f"\n고유함수 직교성 오차: {orthogonality_error:.2e}")
        
        self.results['mercer'] = {
            'kernel_matrix': K,
            'positive_eigenvalues': pos_eigenvals,
            'positive_eigenvectors': pos_eigenvecs,
            'grid': x,
            'alpha': alpha,
            'approximation_errors': {}
        }
        
        return pos_eigenvals, pos_eigenvecs
    
    # 6. 콤팩트 작용소의 스펙트럼 구조 분석
    def compact_spectrum_structure(self, n=60):
        """콤팩트 작용소의 스펙트럼 구조 분석"""
        print("\n6. 콤팩트 작용소의 스펙트럼 구조")
        print("-" * 40)
        
        x = np.linspace(0, 1, n)
        dx = 1 / (n - 1)
        
        # 다양한 콤팩트 작용소들
        operators = {
            'volterra': lambda i, j: dx if x[i] >= x[j] else 0.0,
            'green': lambda i, j: min(x[i], x[j]) * (1 - max(x[i], x[j])),
            'smooth_kernel': lambda i, j: np.sin(np.pi * x[i]) * np.sin(np.pi * x[j])
        }
        
        spectrum_results = {}
        
        for name, kernel_func in operators.items():
            print(f"\n{name.upper()} 작용소:")
            
            # 작용소 행렬 구성
            T = np.zeros((n, n))
            for i in range(n):
                for j in range(n):
                    T[i, j] = kernel_func(i, j)
            
            # 고유값 계산
            eigenvals = np.linalg.eigvals(T)
            eigenvals_abs = np.abs(eigenvals)
            eigenvals_sorted = np.sort(eigenvals_abs)[::-1]  # 내림차순
            
            # 0이 아닌 고유값들
            nonzero_eigenvals = eigenvals_sorted[eigenvals_sorted > 1e-10]
            
            print(f"  전체 고유값 개수: {len(eigenvals)}")
            print(f"  0이 아닌 고유값 개수: {len(nonzero_eigenvals)}")
            print(f"  최대 고유값: {nonzero_eigenvals[0]:.6f}")
            
            if len(nonzero_eigenvals) > 1:
                print(f"  고유값들 (상위 10개): {nonzero_eigenvals[:10]}")
                
                # 고유값 감소율 분석
                if len(nonzero_eigenvals) > 5:
                    decay_analysis = []
                    for i in range(min(5, len(nonzero_eigenvals)-1)):
                        ratio = nonzero_eigenvals[i] / nonzero_eigenvals[i+1]
                        decay_analysis.append(ratio)
                    print(f"  연속 고유값 비율: {decay_analysis}")
                
                # 고유값들이 0으로 수렴하는지 확인
                tail_eigenvals = nonzero_eigenvals[-10:] if len(nonzero_eigenvals) >= 10 else nonzero_eigenvals[-5:]
                print(f"  꼬리 고유값들: {tail_eigenvals}")
            
            # 작용소의 노름과 스펙트럼 반지름
            operator_norm = np.linalg.norm(T, 2)
            spectral_radius = nonzero_eigenvals[0] if len(nonzero_eigenvals) > 0 else 0
            
            print(f"  작용소 노름: {operator_norm:.6f}")
            print(f"  스펙트럼 반지름: {spectral_radius:.6f}")
            
            spectrum_results[name] = {
                'operator_matrix': T,
                'eigenvalues': eigenvals,
                'nonzero_eigenvalues': nonzero_eigenvals,
                'operator_norm': operator_norm,
                'spectral_radius': spectral_radius
            }
        
        self.results['spectrum_structure'] = spectrum_results
        return spectrum_results
    
    # 7. 고유값 붕괴 시뮬레이션
    def eigenvalue_decay_analysis(self):
        """다양한 콤팩트 작용소의 고유값 감소 분석"""
        print("\n7. 고유값 감소 패턴 분석")
        print("-" * 40)
        
        n = 50
        x = np.linspace(0, 1, n)
        dx = 1 / (n - 1)
        
        # 다양한 감소 패턴을 가진 커널들
        decay_kernels = {
            'exponential': lambda x, y: np.exp(-10 * np.abs(x - y)),
            'polynomial': lambda x, y: (1 + (x - y)**2)**(-3),
            'gaussian': lambda x, y: np.exp(-50 * (x - y)**2),
            'oscillatory': lambda x, y: np.exp(-5 * np.abs(x - y)) * np.cos(10 * np.pi * (x - y))
        }
        
        decay_results = {}
        
        for name, kernel_func in decay_kernels.items():
            print(f"\n{name.upper()} 커널의 고유값 감소:")
            
            # 커널 행렬
            K = np.zeros((n, n))
            for i in range(n):
                for j in range(n):
                    K[i, j] = kernel_func(x[i], x[j]) * dx
            
            # 고유값 계산 (대칭이라 가정)
            eigenvals = np.linalg.eigvalsh(K)
            eigenvals_abs = np.abs(eigenvals)
            eigenvals_sorted = np.sort(eigenvals_abs)[::-1]
            
            nonzero_eigs = eigenvals_sorted[eigenvals_sorted > 1e-12]
            
            if len(nonzero_eigs) > 10:
                # 지수적 감소 피팅 시도: λₙ ≈ C·e^(-αn)
                indices = np.arange(1, len(nonzero_eigs) + 1)
                log_eigs = np.log(nonzero_eigs)
                
                # 선형 회귀
                coeffs = np.polyfit(indices, log_eigs, 1)
                alpha_fitted = -coeffs[0]  # 감소 지수
                C_fitted = np.exp(coeffs[1])  # 상수
                
                print(f"  지수적 감소 피팅: λₙ ≈ {C_fitted:.4f} × e^(-{alpha_fitted:.4f}n)")
                
                # 멱법칙 감소 피팅 시도: λₙ ≈ C·n^(-α)
                log_indices = np.log(indices)
                coeffs_power = np.polyfit(log_indices, log_eigs, 1)
                alpha_power = -coeffs_power[0]
                C_power = np.exp(coeffs_power[1])
                
                print(f"  멱법칙 감소 피팅: λₙ ≈ {C_power:.4f} × n^(-{alpha_power:.4f})")
                
                # 어느 피팅이 더 좋은지 평가
                exp_fit = C_fitted * np.exp(-alpha_fitted * indices)
                power_fit = C_power * (indices)**(-alpha_power)
                
                exp_error = np.mean((nonzero_eigs - exp_fit)**2)
                power_error = np.mean((nonzero_eigs - power_fit)**2)
                
                better_fit = "지수적" if exp_error < power_error else "멱법칙"
                print(f"  더 적합한 모델: {better_fit}")
                print(f"  지수적 MSE: {exp_error:.2e}, 멱법칙 MSE: {power_error:.2e}")
                
                decay_results[name] = {
                    'eigenvalues': nonzero_eigs,
                    'exponential_params': (C_fitted, alpha_fitted),
                    'power_params': (C_power, alpha_power),
                    'better_fit': better_fit
                }
            
            print(f"  처음 10개 고유값: {nonzero_eigs[:10]}")
        
        self.results['decay_analysis'] = decay_results
        return decay_results

def demonstrate_compact_operators():
    """콤팩트 작용소 데모"""
    print("콤팩트 작용소의 스펙트럼 이론 데모 시작...")
    
    co = CompactOperators()
    
    # 1. 적분작용소의 이산화
    integral_results = co.integral_operator_discretization(n=40)
    
    # 2. Hilbert-Schmidt 분석
    hs_results = co.hilbert_schmidt_analysis(n=30)
    
    # 3. SVD 시연
    singular_vals, energy = co.svd_demonstration()
    
    # 4. Fredholm 방정식
    fredholm_results = co.fredholm_equation_simulation(n=25)
    
    # 5. Mercer 정리
    pos_eigs, pos_eigvecs = co.mercer_theorem_simulation(n=35)
    
    # 6. 스펙트럼 구조
    spectrum_results = co.compact_spectrum_structure(n=45)
    
    # 7. 감소 분석
    decay_results = co.eigenvalue_decay_analysis()
    
    return co

def create_visualizations():
    """콤팩트 작용소 시각화"""
    co = demonstrate_compact_operators()
    
    fig, axes = plt.subplots(3, 3, figsize=(20, 16))
    fig.suptitle('콤팩트 작용소의 스펙트럼 이론', fontsize=16, fontweight='bold')
    
    # 1. 적분작용소의 고유값
    if 'integral_operators' in co.results:
        integral_data = co.results['integral_operators']
        
        for i, (name, data) in enumerate(integral_data.items()):
            if i < 2 and data['eigenvalues'] is not None:  # 처음 2개만
                evals = data['eigenvalues']
                nonzero_evals = evals[np.abs(evals) > 1e-10]
                
                row, col = 0, i
                axes[row, col].semilogy(range(1, len(nonzero_evals)+1), np.abs(nonzero_evals), 
                                       'o-', alpha=0.7)
                axes[row, col].set_xlabel('고유값 순서')
                axes[row, col].set_ylabel('|고유값|')
                axes[row, col].set_title(f'{name} 커널 고유값')
                axes[row, col].grid(True, alpha=0.3)
    
    # 2. SVD 에너지 분포
    if 'svd_demo' in co.results:
        svd_data = co.results['svd_demo']
        energy = svd_data['cumulative_energy']
        
        axes[0, 2].plot(range(1, len(energy)+1), energy, 'b-', alpha=0.8, linewidth=2)
        axes[0, 2].axhline(0.9, color='red', linestyle='--', alpha=0.7, label='90%')
        axes[0, 2].axvline(svd_data['rank_90'], color='red', linestyle='--', alpha=0.7)
        axes[0, 2].set_xlabel('특이값 순서')
        axes[0, 2].set_ylabel('누적 에너지')
        axes[0, 2].set_title('SVD 에너지 분포')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
    
    # 3. Fredholm 방정식 해
    if 'fredholm' in co.results:
        fred_data = co.results['fredholm']
        x = fred_data['grid']
        g = fred_data['rhs']
        
        axes[1, 0].plot(x, g, 'k--', alpha=0.8, linewidth=2, label='우변 g(x)')
        
        colors = ['blue', 'red', 'green', 'orange']
        for i, (lam, result) in enumerate(fred_data['solutions'].items()):
            if result['solvable'] and i < len(colors):
                solution = result['solution']
                axes[1, 0].plot(x, solution, color=colors[i], alpha=0.7, 
                               label=f'해 (λ={lam})')
        
        axes[1, 0].set_xlabel('x')
        axes[1, 0].set_ylabel('함수값')
        axes[1, 0].set_title('Fredholm 방정식 해')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Mercer 정리 고유함수
    if 'mercer' in co.results:
        mercer_data = co.results['mercer']
        x = mercer_data['grid']
        eigvecs = mercer_data['positive_eigenvectors']
        
        for i in range(min(3, eigvecs.shape[1])):
            axes[1, 1].plot(x, eigvecs[:, i], alpha=0.8, 
                           label=f'φ_{i+1}(x)')
        
        axes[1, 1].set_xlabel('x')
        axes[1, 1].set_ylabel('고유함수값')
        axes[1, 1].set_title('Mercer 정리 고유함수')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    
    # 5. 스펙트럼 구조 비교
    if 'spectrum_structure' in co.results:
        spec_data = co.results['spectrum_structure']
        
        for i, (name, data) in enumerate(spec_data.items()):
            nonzero_eigs = data['nonzero_eigenvalues']
            if len(nonzero_eigs) > 0:
                axes[1, 2].semilogy(range(1, len(nonzero_eigs)+1), nonzero_eigs, 
                                   'o-', alpha=0.7, label=name)
        
        axes[1, 2].set_xlabel('고유값 순서')
        axes[1, 2].set_ylabel('|고유값|')
        axes[1, 2].set_title('스펙트럼 구조 비교')
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)
    
    # 6. Hilbert-Schmidt 노름 비교
    if 'hilbert_schmidt' in co.results:
        hs_data = co.results['hilbert_schmidt']
        
        names = list(hs_data.keys())
        hs_norms = [hs_data[name]['hs_norm'] for name in names]
        op_norms = [hs_data[name]['operator_norm'] for name in names]
        
        x_pos = np.arange(len(names))
        width = 0.35
        
        axes[2, 0].bar(x_pos - width/2, hs_norms, width, alpha=0.7, 
                      label='Hilbert-Schmidt')
        axes[2, 0].bar(x_pos + width/2, op_norms, width, alpha=0.7, 
                      label='작용소 노름')
        axes[2, 0].set_xlabel('커널 종류')
        axes[2, 0].set_ylabel('노름')
        axes[2, 0].set_title('노름 비교')
        axes[2, 0].set_xticks(x_pos)
        axes[2, 0].set_xticklabels(names, rotation=45)
        axes[2, 0].legend()
        axes[2, 0].grid(True, alpha=0.3, axis='y')
    
    # 7. 고유값 감소 패턴
    if 'decay_analysis' in co.results:
        decay_data = co.results['decay_analysis']
        
        colors = ['blue', 'red', 'green', 'orange']
        for i, (name, data) in enumerate(decay_data.items()):
            if i < len(colors):
                eigs = data['eigenvalues'][:15]  # 처음 15개만
                axes[2, 1].semilogy(range(1, len(eigs)+1), eigs, 
                                   'o-', color=colors[i], alpha=0.7, label=name)
        
        axes[2, 1].set_xlabel('고유값 순서')
        axes[2, 1].set_ylabel('고유값')
        axes[2, 1].set_title('고유값 감소 패턴')
        axes[2, 1].legend()
        axes[2, 1].grid(True, alpha=0.3)
    
    # 8. 커널 시각화 (2D 히트맵)
    if 'hilbert_schmidt' in co.results:
        hs_data = co.results['hilbert_schmidt']
        # 첫 번째 커널의 히트맵
        first_kernel = list(hs_data.keys())[0]
        K = hs_data[first_kernel]['kernel_matrix']
        
        im = axes[2, 2].imshow(K, cmap='viridis', aspect='auto')
        axes[2, 2].set_xlabel('y 인덱스')
        axes[2, 2].set_ylabel('x 인덱스')
        axes[2, 2].set_title(f'{first_kernel} 커널 히트맵')
        plt.colorbar(im, ax=axes[2, 2])
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # 데모 실행
    demonstrate_compact_operators()
    
    # 시각화
    create_visualizations()
    
    print("\n" + "="*80)
    print("콤팩트 작용소의 스펙트럼 이론 학습이 완료되었습니다!")
    print("="*80)