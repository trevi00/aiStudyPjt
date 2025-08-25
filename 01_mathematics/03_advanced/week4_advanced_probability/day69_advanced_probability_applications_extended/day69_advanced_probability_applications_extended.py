"""
Day 69: 확률론 고급 응용 확장 (Advanced Probability Applications Extended)
고급 수학 과정 - Week 4, Day 69

현대 과학과 기술 분야에서의 확률론 고급 응용을 구현합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats, integrate, optimize, linalg
from scipy.special import gamma, factorial, erf
import seaborn as sns
from typing import Callable, List, Tuple, Union, Optional, Dict
from dataclasses import dataclass
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
import warnings
warnings.filterwarnings('ignore')


class ComputationalBiology:
    """계산 생물학의 확률론적 방법"""
    
    def __init__(self, seed: int = 42):
        np.random.seed(seed)
        
    def protein_folding_simulation(self, chain_length: int = 50, 
                                  temperature: float = 1.0, n_steps: int = 10000) -> dict:
        """단백질 접힘의 확률론적 시뮬레이션"""
        
        # 아미노산 위치 (2D 격자 모델)
        positions = np.zeros((chain_length, 2))
        
        # 초기 구조 (선형)
        positions[:, 0] = np.arange(chain_length)
        
        # 에너지 함수 (단순화: 인접하지 않은 아미노산 간 접촉)
        def calculate_energy(pos):
            energy = 0
            for i in range(chain_length):
                for j in range(i+2, chain_length):  # 인접하지 않은 잔기들
                    distance = np.linalg.norm(pos[i] - pos[j])
                    if distance < 1.5:  # 접촉 거리
                        energy -= 1  # 유리한 접촉
            return energy
        
        # 몬테카를로 시뮬레이션
        current_energy = calculate_energy(positions)
        energy_history = [current_energy]
        accepted_moves = 0
        
        for step in range(n_steps):
            # 무작위 잔기 선택 (첫 번째와 마지막 제외)
            residue_idx = np.random.randint(1, chain_length - 1)
            
            # 새로운 위치 제안 (작은 변화)
            new_positions = positions.copy()
            new_positions[residue_idx] += np.random.normal(0, 0.5, 2)
            
            # 체인 연결성 유지 확인 (단순화)
            valid_move = True
            for i in range(chain_length - 1):
                if np.linalg.norm(new_positions[i+1] - new_positions[i]) > 2.0:
                    valid_move = False
                    break
            
            if valid_move:
                new_energy = calculate_energy(new_positions)
                delta_energy = new_energy - current_energy
                
                # 메트로폴리스 기준
                if delta_energy <= 0 or np.random.random() < np.exp(-delta_energy / temperature):
                    positions = new_positions
                    current_energy = new_energy
                    accepted_moves += 1
                    
            energy_history.append(current_energy)
        
        # 접힘 시간 추정 (에너지가 안정화되는 시점)
        folding_time = self._estimate_folding_time(energy_history)
        
        return {
            'final_positions': positions,
            'energy_history': energy_history,
            'final_energy': current_energy,
            'acceptance_rate': accepted_moves / n_steps,
            'folding_time': folding_time,
            'native_contacts': -current_energy,  # 음의 에너지가 접촉 수
            'radius_of_gyration': self._calculate_radius_of_gyration(positions)
        }
    
    def _estimate_folding_time(self, energy_history: List[float]) -> int:
        """접힘 시간 추정"""
        energies = np.array(energy_history)
        # 에너지가 평균값 주변에서 안정화되는 시점
        window_size = 1000
        if len(energies) < window_size:
            return len(energies)
            
        moving_std = []
        for i in range(window_size, len(energies)):
            window_std = np.std(energies[i-window_size:i])
            moving_std.append(window_std)
        
        # 표준편차가 임계값 이하로 떨어지는 첫 시점
        threshold = 0.5
        for i, std_val in enumerate(moving_std):
            if std_val < threshold:
                return i + window_size
        
        return len(energies)
    
    def _calculate_radius_of_gyration(self, positions: np.ndarray) -> float:
        """회전반경 계산"""
        center_of_mass = np.mean(positions, axis=0)
        distances_squared = np.sum((positions - center_of_mass)**2, axis=1)
        return np.sqrt(np.mean(distances_squared))
    
    def phylogenetic_tree_simulation(self, n_species: int = 10, 
                                   evolution_time: float = 1.0) -> dict:
        """계통발생수의 확률론적 시뮬레이션"""
        
        # 킹맨의 결합과정 (Kingman's coalescent)
        coalescent_times = []
        current_lineages = n_species
        current_time = 0
        
        while current_lineages > 1:
            # 결합 속도: k(k-1)/2
            rate = current_lineages * (current_lineages - 1) / 2
            
            # 다음 결합까지의 시간 (지수분포)
            waiting_time = np.random.exponential(1 / rate)
            current_time += waiting_time
            
            coalescent_times.append(current_time)
            current_lineages -= 1
        
        # DNA 서열 진화 시뮬레이션
        sequence_length = 100
        mutation_rate = 0.1
        
        # 공통조상 서열
        ancestral_sequence = np.random.choice([0, 1, 2, 3], sequence_length)  # A, T, G, C
        
        # 각 종의 서열 (단순화된 진화)
        species_sequences = []
        for i in range(n_species):
            sequence = ancestral_sequence.copy()
            n_mutations = np.random.poisson(mutation_rate * evolution_time * sequence_length)
            
            for _ in range(n_mutations):
                pos = np.random.randint(sequence_length)
                sequence[pos] = np.random.choice([0, 1, 2, 3])
            
            species_sequences.append(sequence)
        
        # 유전적 거리 행렬
        distance_matrix = np.zeros((n_species, n_species))
        for i in range(n_species):
            for j in range(i+1, n_species):
                diff = np.sum(species_sequences[i] != species_sequences[j])
                distance = diff / sequence_length
                distance_matrix[i, j] = distance_matrix[j, i] = distance
        
        return {
            'coalescent_times': coalescent_times,
            'species_sequences': species_sequences,
            'distance_matrix': distance_matrix,
            'tree_height': max(coalescent_times) if coalescent_times else 0,
            'n_species': n_species,
            'total_branch_length': sum(coalescent_times)
        }
    
    def genome_wide_association_study(self, n_individuals: int = 1000, 
                                    n_snps: int = 1000, effect_size: float = 0.1) -> dict:
        """유전체 연관분석 (GWAS) 시뮬레이션"""
        
        # SNP 데이터 생성 (이항분포)
        minor_allele_freq = np.random.beta(1, 5, n_snps)  # MAF ~ Beta(1,5)
        
        # 유전자형 행렬 (0, 1, 2 copies of minor allele)
        genotypes = np.zeros((n_individuals, n_snps))
        for i in range(n_snps):
            genotypes[:, i] = np.random.binomial(2, minor_allele_freq[i], n_individuals)
        
        # 진짜 연관 SNP들 (소수)
        n_causal = 10
        causal_snps = np.random.choice(n_snps, n_causal, replace=False)
        true_effects = np.random.normal(0, effect_size, n_causal)
        
        # 표현형 생성
        genetic_effect = np.sum(genotypes[:, causal_snps] * true_effects, axis=1)
        environmental_effect = np.random.normal(0, 1, n_individuals)
        phenotype = genetic_effect + environmental_effect
        
        # 연관분석 (각 SNP에 대한 선형회귀)
        p_values = []
        effect_estimates = []
        
        for j in range(n_snps):
            # 선형회귀: phenotype ~ genotype
            X = np.column_stack([np.ones(n_individuals), genotypes[:, j]])
            try:
                beta = np.linalg.solve(X.T @ X, X.T @ phenotype)
                residuals = phenotype - X @ beta
                mse = np.sum(residuals**2) / (n_individuals - 2)
                se_beta = np.sqrt(mse * np.linalg.inv(X.T @ X)[1, 1])
                t_stat = beta[1] / se_beta
                p_value = 2 * (1 - stats.t.cdf(abs(t_stat), n_individuals - 2))
                
                p_values.append(p_value)
                effect_estimates.append(beta[1])
            except:
                p_values.append(1.0)
                effect_estimates.append(0.0)
        
        p_values = np.array(p_values)
        effect_estimates = np.array(effect_estimates)
        
        # 다중검정 보정 (Bonferroni)
        bonferroni_threshold = 0.05 / n_snps
        significant_snps = np.where(p_values < bonferroni_threshold)[0]
        
        # FDR 제어 (Benjamini-Hochberg)
        fdr_threshold = self._benjamini_hochberg_fdr(p_values, 0.05)
        
        return {
            'genotypes': genotypes,
            'phenotype': phenotype,
            'p_values': p_values,
            'effect_estimates': effect_estimates,
            'causal_snps': causal_snps,
            'true_effects': true_effects,
            'significant_snps': significant_snps,
            'bonferroni_threshold': bonferroni_threshold,
            'fdr_threshold': fdr_threshold,
            'heritability': np.var(genetic_effect) / np.var(phenotype)
        }
    
    def _benjamini_hochberg_fdr(self, p_values: np.ndarray, alpha: float = 0.05) -> float:
        """Benjamini-Hochberg FDR 제어"""
        sorted_indices = np.argsort(p_values)
        sorted_p = p_values[sorted_indices]
        m = len(p_values)
        
        for i in range(m-1, -1, -1):
            if sorted_p[i] <= (i+1) * alpha / m:
                return sorted_p[i]
        
        return 0.0


class ClimateScience:
    """기후 과학의 확률론적 모델링"""
    
    def weather_stochastic_model(self, T: float = 365.0, dt: float = 1.0) -> dict:
        """날씨의 확률과정 모델"""
        n_steps = int(T / dt)
        t = np.linspace(0, T, n_steps + 1)
        
        # 온도 모델: mean-reverting process with seasonal cycle
        T_mean_base = 15.0  # 기준 온도 (°C)
        seasonal_amplitude = 10.0
        reversion_rate = 0.1
        volatility = 2.0
        
        # 계절 주기
        T_mean = T_mean_base + seasonal_amplitude * np.sin(2 * np.pi * t / 365.0)
        
        # 확률적 온도 과정
        temperature = np.zeros(n_steps + 1)
        temperature[0] = T_mean[0] + np.random.normal(0, volatility)
        
        for i in range(n_steps):
            # 평균회귀 + 확률항
            drift = reversion_rate * (T_mean[i] - temperature[i]) * dt
            diffusion = volatility * np.random.normal(0, np.sqrt(dt))
            
            # 극한 기상 현상 (점프)
            if np.random.random() < 0.01:  # 1% 확률로 극한 현상
                jump = np.random.normal(0, 5) * np.random.choice([-1, 1])
            else:
                jump = 0
                
            temperature[i+1] = temperature[i] + drift + diffusion + jump
        
        # 강수량 모델 (복합 푸아송 과정)
        precipitation = np.zeros(n_steps + 1)
        rain_rate = 0.3  # 하루 평균 강수 확률
        
        for i in range(n_steps):
            if np.random.random() < rain_rate:
                # 감마분포를 따르는 강수량
                rain_amount = np.random.gamma(2, 2)  # 평균 4mm
                precipitation[i+1] = rain_amount
        
        # 극값 분석
        extreme_temps = temperature[temperature > np.percentile(temperature, 95)]
        extreme_precipitation = precipitation[precipitation > 0]
        
        return {
            'time': t,
            'temperature': temperature,
            'precipitation': precipitation,
            'mean_temperature': T_mean,
            'extreme_temperatures': extreme_temps,
            'extreme_precipitation': extreme_precipitation,
            'temperature_volatility': np.std(temperature),
            'annual_precipitation': np.sum(precipitation),
            'heat_wave_days': np.sum(temperature > T_mean + 2 * volatility)
        }
    
    def extreme_value_analysis(self, data: np.ndarray, block_size: int = 365) -> dict:
        """극값 이론을 이용한 분석"""
        
        # 블록 최댓값 방법 (GEV 분포)
        n_blocks = len(data) // block_size
        block_maxima = []
        
        for i in range(n_blocks):
            block_data = data[i*block_size:(i+1)*block_size]
            if len(block_data) > 0:
                block_maxima.append(np.max(block_data))
        
        block_maxima = np.array(block_maxima)
        
        # GEV 분포 매개변수 추정 (모멘트 방법)
        sample_mean = np.mean(block_maxima)
        sample_var = np.var(block_maxima)
        sample_skew = stats.skew(block_maxima)
        
        # 단순화된 매개변수 추정
        if abs(sample_skew) < 0.1:  # 거의 대칭
            xi = 0  # Gumbel
            beta = np.sqrt(6 * sample_var) / np.pi
            mu = sample_mean - 0.5772 * beta  # 오일러 상수
        else:
            xi = sample_skew / 3  # 근사
            beta = xi * sample_var / (gamma(1 - xi) - gamma(1 - 2*xi))
            mu = sample_mean - beta * (gamma(1 - xi) - 1) / xi
        
        # 복귀주기 계산
        return_periods = [10, 50, 100, 500]
        return_levels = []
        
        for T in return_periods:
            if xi != 0:
                level = mu - (beta/xi) * (1 - (-np.log(1 - 1/T))**(-xi))
            else:
                level = mu - beta * np.log(-np.log(1 - 1/T))
            return_levels.append(level)
        
        return {
            'block_maxima': block_maxima,
            'gev_parameters': {'mu': mu, 'beta': beta, 'xi': xi},
            'return_periods': return_periods,
            'return_levels': return_levels,
            'distribution_type': 'Gumbel' if abs(xi) < 0.1 else ('Frechet' if xi > 0 else 'Weibull')
        }
    
    def climate_ensemble_prediction(self, n_models: int = 20, n_scenarios: int = 4) -> dict:
        """기후 앙상블 예측"""
        
        # 미래 시나리오 (RCP scenarios)
        scenarios = ['RCP2.6', 'RCP4.5', 'RCP6.0', 'RCP8.5']
        co2_concentrations = [400, 500, 600, 800]  # ppm
        
        # 기후 민감도 분포 (온실가스 배증에 대한 온도 상승)
        climate_sensitivity = np.random.gamma(2, 1.5, n_models)  # 평균 3°C
        
        # 각 모델과 시나리오별 예측
        predictions = {}
        uncertainty_ranges = {}
        
        for i, scenario in enumerate(scenarios):
            co2_level = co2_concentrations[i]
            co2_change = co2_level / 400  # 현재 대비 배수
            
            # 각 모델의 온도 변화 예측
            temp_changes = []
            for sensitivity in climate_sensitivity:
                # 로그-선형 관계
                temp_change = sensitivity * np.log2(co2_change)
                
                # 자연 변동성 추가
                natural_variability = np.random.normal(0, 0.3)
                total_change = temp_change + natural_variability
                
                temp_changes.append(total_change)
            
            temp_changes = np.array(temp_changes)
            
            predictions[scenario] = {
                'mean_change': np.mean(temp_changes),
                'std_change': np.std(temp_changes),
                'percentiles': np.percentile(temp_changes, [5, 25, 50, 75, 95]),
                'individual_predictions': temp_changes
            }
            
            uncertainty_ranges[scenario] = {
                'lower_bound': np.percentile(temp_changes, 5),
                'upper_bound': np.percentile(temp_changes, 95),
                'confidence_width': np.percentile(temp_changes, 95) - np.percentile(temp_changes, 5)
            }
        
        return {
            'scenarios': scenarios,
            'predictions': predictions,
            'uncertainty_ranges': uncertainty_ranges,
            'model_climate_sensitivity': climate_sensitivity,
            'ensemble_size': n_models
        }


class QuantumTechnology:
    """양자 기술의 확률론적 분석"""
    
    def quantum_error_model(self, n_qubits: int = 5, gate_error_rate: float = 0.01,
                           measurement_error_rate: float = 0.02) -> dict:
        """양자 오류의 확률론적 모델"""
        
        # 파울리 오류 모델
        pauli_errors = ['I', 'X', 'Y', 'Z']
        error_probs = [1 - 3*gate_error_rate, gate_error_rate, gate_error_rate, gate_error_rate]
        
        # 양자 회로 시뮬레이션 (단순화)
        circuit_depth = 10
        total_errors = 0
        error_locations = []
        
        for layer in range(circuit_depth):
            for qubit in range(n_qubits):
                # 게이트 오류 발생 여부
                if np.random.random() < gate_error_rate:
                    error_type = np.random.choice(pauli_errors[1:], p=[1/3, 1/3, 1/3])
                    total_errors += 1
                    error_locations.append((layer, qubit, error_type))
        
        # 측정 오류
        measurement_errors = 0
        for qubit in range(n_qubits):
            if np.random.random() < measurement_error_rate:
                measurement_errors += 1
        
        # 논리적 오류율 추정 (오류 정정 부호)
        # [[5,1,3]] 양자 오류 정정 부호 가정
        def logical_error_rate(physical_error_rate, code_distance):
            # 임계값 이하에서의 근사
            threshold = 0.1
            if physical_error_rate < threshold:
                return (physical_error_rate / threshold)**(code_distance + 1) / 2
            else:
                return 0.5  # 임계값 초과시 랜덤
        
        logical_error = logical_error_rate(gate_error_rate, 3)
        
        return {
            'total_gate_errors': total_errors,
            'measurement_errors': measurement_errors,
            'error_locations': error_locations,
            'physical_error_rate': gate_error_rate,
            'logical_error_rate': logical_error,
            'circuit_depth': circuit_depth,
            'error_correction_threshold': 0.1,
            'fidelity': 1 - total_errors / (n_qubits * circuit_depth)
        }
    
    def quantum_sensing_optimization(self, n_particles: int = 100, 
                                   interaction_strength: float = 0.1) -> dict:
        """양자 센싱의 확률론적 최적화"""
        
        # 양자 센서 (스핀 앙상블)
        def quantum_fisher_information(N, theta, interaction):
            # 단순화된 양자 피셔 정보
            # 이상적인 경우: F_Q = N
            # 상호작용이 있는 경우의 보정
            interaction_factor = 1 + interaction * np.sqrt(N)
            return N * interaction_factor
        
        # 매개변수 공간 탐색
        theta_range = np.linspace(0, 2*np.pi, 100)
        fisher_info = []
        
        for theta in theta_range:
            F_Q = quantum_fisher_information(n_particles, theta, interaction_strength)
            fisher_info.append(F_Q)
        
        fisher_info = np.array(fisher_info)
        
        # 최적 동작점
        optimal_idx = np.argmax(fisher_info)
        optimal_theta = theta_range[optimal_idx]
        max_fisher_info = fisher_info[optimal_idx]
        
        # 양자 크래머-라오 하한
        measurement_shots = 1000
        quantum_cramer_rao_bound = 1 / (measurement_shots * max_fisher_info)
        
        # 고전적 센싱과 비교
        classical_fisher_info = n_particles  # 고전적 한계
        quantum_advantage = max_fisher_info / classical_fisher_info
        
        # 센서 노이즈 모델
        def add_decoherence(ideal_sensitivity, decoherence_time, measurement_time):
            # 지수적 감쇄
            return ideal_sensitivity * np.exp(-measurement_time / decoherence_time)
        
        decoherence_time = 1.0  # 임의 단위
        measurement_time = 0.1
        realistic_sensitivity = add_decoherence(
            1/np.sqrt(quantum_cramer_rao_bound), 
            decoherence_time, 
            measurement_time
        )
        
        return {
            'optimal_theta': optimal_theta,
            'max_fisher_information': max_fisher_info,
            'quantum_cramer_rao_bound': quantum_cramer_rao_bound,
            'quantum_advantage_factor': quantum_advantage,
            'realistic_sensitivity': realistic_sensitivity,
            'n_particles': n_particles,
            'theta_range': theta_range,
            'fisher_information_curve': fisher_info
        }


class MaterialsScience:
    """소재과학의 확률론적 접근"""
    
    def crystal_nucleation_kinetics(self, temperature: float = 300, 
                                   supersaturation: float = 1.5, 
                                   simulation_time: float = 1000) -> dict:
        """결정 핵생성 동역학"""
        
        # 고전적 핵생성 이론 매개변수
        k_B = 1.38e-23  # 볼츠만 상수 (단위계 정규화)
        gamma = 0.1  # 표면 에너지 (임의 단위)
        v_mol = 1.0  # 몰 부피
        
        # 임계 핵생성 에너지
        def critical_energy(T, S):
            return 16 * np.pi * gamma**3 * v_mol**2 / (3 * (k_B * T * np.log(S))**2)
        
        # 핵생성 속도
        def nucleation_rate(T, S):
            Delta_G_star = critical_energy(T, S)
            A = 1e15  # 빈도 인자
            return A * np.exp(-Delta_G_star / (k_B * T))
        
        # 시간 진화 시뮬레이션
        dt = 1.0
        n_steps = int(simulation_time / dt)
        
        nuclei_count = []
        crystal_sizes = []
        current_nuclei = 0
        
        J = nucleation_rate(temperature, supersaturation)
        
        for t in range(n_steps):
            # 새로운 핵 생성 (푸아송 과정)
            new_nuclei = np.random.poisson(J * dt)
            current_nuclei += new_nuclei
            
            # 각 핵에 새로운 크기 할당 (성장)
            if new_nuclei > 0:
                initial_sizes = np.random.exponential(0.1, new_nuclei)
                crystal_sizes.extend(initial_sizes)
            
            # 기존 결정의 성장
            growth_rate = 0.01 * supersaturation
            for i in range(len(crystal_sizes)):
                crystal_sizes[i] += growth_rate * dt + np.random.normal(0, 0.001)
            
            nuclei_count.append(current_nuclei)
        
        # 최종 크기 분포
        crystal_sizes = np.array(crystal_sizes)
        
        # Avrami 방정식 피팅
        time_array = np.arange(n_steps) * dt
        if len(nuclei_count) > 10:
            # 변환율 계산 (단순화)
            max_nuclei = max(nuclei_count) if nuclei_count else 1
            transformation_fraction = np.array(nuclei_count) / max_nuclei
            
            # Avrami 지수 추정
            try:
                valid_indices = transformation_fraction > 0.01
                if np.sum(valid_indices) > 5:
                    ln_ln_term = np.log(-np.log(1 - transformation_fraction[valid_indices] + 1e-10))
                    ln_time = np.log(time_array[valid_indices] + 1)
                    avrami_fit = np.polyfit(ln_time, ln_ln_term, 1)
                    avrami_exponent = avrami_fit[0]
                else:
                    avrami_exponent = 1.0
            except:
                avrami_exponent = 1.0
        else:
            avrami_exponent = 1.0
            transformation_fraction = np.array(nuclei_count)
        
        return {
            'nucleation_rate': J,
            'critical_energy': critical_energy(temperature, supersaturation),
            'nuclei_count_history': nuclei_count,
            'crystal_sizes': crystal_sizes,
            'mean_crystal_size': np.mean(crystal_sizes) if len(crystal_sizes) > 0 else 0,
            'size_distribution_std': np.std(crystal_sizes) if len(crystal_sizes) > 0 else 0,
            'avrami_exponent': avrami_exponent,
            'final_nuclei_count': current_nuclei,
            'transformation_fraction': transformation_fraction
        }
    
    def material_strength_statistics(self, n_samples: int = 1000, 
                                   material_type: str = 'ceramic') -> dict:
        """재료 강도의 확률적 모델링"""
        
        if material_type == 'ceramic':
            # 와이불 분포 (취성 재료)
            shape_param = 10  # m (와이불 모듈러스)
            scale_param = 100  # σ₀ (특성 강도, MPa)
            
            # 와이불 분포에서 샘플링
            strengths = np.random.weibull(shape_param, n_samples) * scale_param
            
            # 생존 함수
            def survival_function(stress):
                return np.exp(-(stress / scale_param)**shape_param)
            
        elif material_type == 'metal':
            # 정규분포 (연성 재료)
            mean_strength = 200  # MPa
            std_strength = 20    # MPa
            
            strengths = np.random.normal(mean_strength, std_strength, n_samples)
            strengths = np.clip(strengths, 0, None)  # 음수 제거
            
            def survival_function(stress):
                return 1 - stats.norm.cdf(stress, mean_strength, std_strength)
        
        else:  # composite
            # 혼합 분포
            frac_matrix = 0.7
            matrix_strength = np.random.normal(50, 10, int(n_samples * frac_matrix))
            fiber_strength = np.random.weibull(5, int(n_samples * (1 - frac_matrix))) * 300
            
            strengths = np.concatenate([matrix_strength, fiber_strength])
            np.random.shuffle(strengths)
            
            def survival_function(stress):
                # 근사적 생존함수
                empirical_survival = np.mean(strengths > stress)
                return empirical_survival
        
        # 통계적 분석
        mean_strength = np.mean(strengths)
        std_strength = np.std(strengths)
        cv = std_strength / mean_strength  # 변동계수
        
        # 설계 강도 (안전율 고려)
        reliability = 0.99  # 99% 신뢰도
        design_strength = np.percentile(strengths, (1 - reliability) * 100)
        
        # 피로 수명 모델 (간단한 S-N 곡선)
        def fatigue_life(stress_amplitude, endurance_limit=0.5):
            if stress_amplitude < endurance_limit * mean_strength:
                return np.inf  # 무한 수명
            else:
                # 바스쿠인 관계
                C = 1e12
                m = 3
                return C / (stress_amplitude**m)
        
        # 다양한 응력 수준에서의 피로 수명
        stress_levels = np.linspace(0.3, 0.9, 10) * mean_strength
        fatigue_lives = [fatigue_life(s) for s in stress_levels]
        
        return {
            'strengths': strengths,
            'mean_strength': mean_strength,
            'std_strength': std_strength,
            'coefficient_of_variation': cv,
            'design_strength': design_strength,
            'survival_function': survival_function,
            'material_type': material_type,
            'stress_levels': stress_levels,
            'fatigue_lives': fatigue_lives,
            'reliability_level': reliability
        }


class ArtificialIntelligence:
    """인공지능의 확률론적 기초"""
    
    def bayesian_deep_learning(self, X_train: np.ndarray, y_train: np.ndarray,
                             X_test: np.ndarray, n_samples: int = 100) -> dict:
        """베이즈 딥러닝 시뮬레이션"""
        
        # 단순한 베이즈 신경망 (1층)
        n_features = X_train.shape[1]
        n_hidden = 10
        
        # 가중치의 사전분포 (정규분포)
        prior_std = 0.1
        
        def sample_weights():
            W1 = np.random.normal(0, prior_std, (n_features, n_hidden))
            b1 = np.random.normal(0, prior_std, n_hidden)
            W2 = np.random.normal(0, prior_std, (n_hidden, 1))
            b2 = np.random.normal(0, prior_std, 1)
            return {'W1': W1, 'b1': b1, 'W2': W2, 'b2': b2}
        
        def forward_pass(X, weights):
            z1 = X @ weights['W1'] + weights['b1']
            a1 = np.tanh(z1)  # 활성화 함수
            z2 = a1 @ weights['W2'] + weights['b2']
            return z2.flatten()
        
        def log_likelihood(weights, X, y, noise_std=0.1):
            predictions = forward_pass(X, weights)
            residuals = y - predictions
            return -0.5 * np.sum((residuals / noise_std)**2) - \
                   len(y) * np.log(noise_std * np.sqrt(2 * np.pi))
        
        def log_prior(weights):
            prior_logp = 0
            for key, value in weights.items():
                prior_logp += -0.5 * np.sum((value / prior_std)**2)
            return prior_logp
        
        # MCMC 샘플링 (단순한 메트로폴리스)
        current_weights = sample_weights()
        current_logp = log_likelihood(current_weights, X_train, y_train) + log_prior(current_weights)
        
        weight_samples = []
        accepted = 0
        
        for i in range(n_samples * 10):  # 번인 고려
            # 제안 상태
            proposal_weights = {}
            step_size = 0.01
            
            for key, value in current_weights.items():
                proposal_weights[key] = value + np.random.normal(0, step_size, value.shape)
            
            proposal_logp = log_likelihood(proposal_weights, X_train, y_train) + log_prior(proposal_weights)
            
            # 수용-거부
            alpha = min(1, np.exp(proposal_logp - current_logp))
            if np.random.random() < alpha:
                current_weights = proposal_weights
                current_logp = proposal_logp
                accepted += 1
            
            # 번인 후 샘플 저장
            if i >= n_samples * 5 and i % 5 == 0:  # 씨닝
                weight_samples.append(current_weights.copy())
        
        # 예측 분포
        predictions = []
        for weights in weight_samples:
            pred = forward_pass(X_test, weights)
            predictions.append(pred)
        
        predictions = np.array(predictions)
        
        # 예측 통계
        pred_mean = np.mean(predictions, axis=0)
        pred_std = np.std(predictions, axis=0)
        pred_quantiles = np.percentile(predictions, [5, 25, 50, 75, 95], axis=0)
        
        return {
            'weight_samples': weight_samples,
            'prediction_mean': pred_mean,
            'prediction_std': pred_std,
            'prediction_quantiles': pred_quantiles,
            'acceptance_rate': accepted / (n_samples * 10),
            'uncertainty_bounds': (pred_mean - 2*pred_std, pred_mean + 2*pred_std),
            'epistemic_uncertainty': np.mean(pred_std),  # 모델 불확실성
            'n_posterior_samples': len(weight_samples)
        }
    
    def reinforcement_learning_uncertainty(self, n_states: int = 10, n_actions: int = 3,
                                         n_episodes: int = 1000) -> dict:
        """강화학습에서의 불확실성 정량화"""
        
        # 환경 설정 (단순한 격자 세계)
        # 상태: 0부터 n_states-1, 목표: 마지막 상태
        goal_state = n_states - 1
        
        # 참 환경 (알려지지 않음)
        true_rewards = np.random.normal(0, 1, n_states)
        true_rewards[goal_state] = 10  # 목표 상태 높은 보상
        
        # 전이 확률 (결정론적, 단순화)
        def transition(state, action):
            if action == 0:  # 왼쪽
                return max(0, state - 1)
            elif action == 1:  # 오른쪽
                return min(n_states - 1, state + 1)
            else:  # 정지
                return state
        
        # Q-learning with uncertainty
        # 베이즈 Q-learning (단순화된 버전)
        alpha = 0.1  # 학습률
        gamma = 0.9  # 할인인자
        epsilon = 0.1  # 탐험률
        
        # Q-값의 평균과 분산 유지
        Q_mean = np.zeros((n_states, n_actions))
        Q_var = np.ones((n_states, n_actions))  # 초기 불확실성
        visit_counts = np.zeros((n_states, n_actions))
        
        episode_returns = []
        uncertainty_history = []
        
        for episode in range(n_episodes):
            state = 0  # 시작 상태
            episode_return = 0
            
            while state != goal_state:
                # 행동 선택 (epsilon-greedy + 불확실성 고려)
                if np.random.random() < epsilon:
                    action = np.random.randint(n_actions)
                else:
                    # UCB-like 선택: 평균 + 불확실성 보너스
                    uncertainty_bonus = np.sqrt(Q_var[state] / (visit_counts[state] + 1))
                    Q_ucb = Q_mean[state] + uncertainty_bonus
                    action = np.argmax(Q_ucb)
                
                # 환경 상호작용
                next_state = transition(state, action)
                reward = true_rewards[state] + np.random.normal(0, 0.1)  # 노이즈 추가
                
                # Q-값 업데이트 (베이즈 업데이트)
                visit_counts[state, action] += 1
                
                # TD 오차
                if next_state == goal_state:
                    td_target = reward
                else:
                    td_target = reward + gamma * np.max(Q_mean[next_state])
                
                td_error = td_target - Q_mean[state, action]
                
                # 평균 업데이트
                Q_mean[state, action] += alpha * td_error
                
                # 분산 업데이트 (단순화)
                Q_var[state, action] = (1 - alpha) * Q_var[state, action] + \
                                      alpha * td_error**2
                
                episode_return += reward
                state = next_state
                
                if state == goal_state:
                    break
            
            episode_returns.append(episode_return)
            uncertainty_history.append(np.mean(Q_var))
        
        # 정책 추출
        policy = np.argmax(Q_mean, axis=1)
        
        # 가치함수 불확실성
        value_uncertainty = np.max(Q_var, axis=1)
        
        return {
            'Q_mean': Q_mean,
            'Q_variance': Q_var,
            'policy': policy,
            'episode_returns': episode_returns,
            'uncertainty_history': uncertainty_history,
            'value_uncertainty': value_uncertainty,
            'final_mean_return': np.mean(episode_returns[-100:]),
            'learning_convergence': len(episode_returns),
            'exploration_effectiveness': np.std(episode_returns[:100]) / np.std(episode_returns[-100:])
        }


def demonstrate_extended_applications():
    """확장된 확률론적 응용의 종합 데모"""
    print("=== 확률론 고급 응용 확장 데모 ===\n")
    
    # 1. 계산 생물학
    cb = ComputationalBiology()
    
    print("1. 단백질 접힘 시뮬레이션")
    protein_result = cb.protein_folding_simulation(chain_length=30, temperature=1.0, n_steps=5000)
    print(f"최종 에너지: {protein_result['final_energy']:.2f}")
    print(f"네이티브 접촉 수: {protein_result['native_contacts']}")
    print(f"회전반경: {protein_result['radius_of_gyration']:.4f}")
    print(f"접힘 시간: {protein_result['folding_time']} 스텝")
    
    print("\n2. 계통발생학")
    phylo_result = cb.phylogenetic_tree_simulation(n_species=8, evolution_time=2.0)
    print(f"트리 높이: {phylo_result['tree_height']:.4f}")
    print(f"총 가지 길이: {phylo_result['total_branch_length']:.4f}")
    print(f"평균 유전적 거리: {np.mean(phylo_result['distance_matrix']):.4f}")
    
    print("\n3. GWAS 분석")
    gwas_result = cb.genome_wide_association_study(n_individuals=500, n_snps=500, effect_size=0.2)
    print(f"유전성: {gwas_result['heritability']:.4f}")
    print(f"유의한 SNP 수: {len(gwas_result['significant_snps'])}")
    print(f"FDR 임계값: {gwas_result['fdr_threshold']:.6f}")
    
    # 2. 기후 과학
    cs = ClimateScience()
    
    print("\n4. 날씨 확률과정")
    weather_result = cs.weather_stochastic_model(T=365, dt=1.0)
    print(f"연평균 온도: {np.mean(weather_result['temperature']):.2f}°C")
    print(f"온도 변동성: {weather_result['temperature_volatility']:.2f}°C")
    print(f"연간 강수량: {weather_result['annual_precipitation']:.1f}mm")
    print(f"폭염 일수: {weather_result['heat_wave_days']}")
    
    print("\n5. 극값 분석")
    extreme_result = cs.extreme_value_analysis(weather_result['temperature'], block_size=30)
    print(f"GEV 분포 타입: {extreme_result['distribution_type']}")
    print(f"100년 복귀수준: {extreme_result['return_levels'][2]:.2f}°C")
    
    print("\n6. 기후 앙상블 예측")
    ensemble_result = cs.climate_ensemble_prediction(n_models=15, n_scenarios=4)
    for scenario, pred in ensemble_result['predictions'].items():
        print(f"{scenario}: {pred['mean_change']:.2f} ± {pred['std_change']:.2f}°C")
    
    # 3. 양자 기술
    qt = QuantumTechnology()
    
    print("\n7. 양자 오류 모델")
    error_result = qt.quantum_error_model(n_qubits=5, gate_error_rate=0.005)
    print(f"총 게이트 오류: {error_result['total_gate_errors']}")
    print(f"논리적 오류율: {error_result['logical_error_rate']:.6f}")
    print(f"회로 충실도: {error_result['fidelity']:.4f}")
    
    print("\n8. 양자 센싱")
    sensing_result = qt.quantum_sensing_optimization(n_particles=50, interaction_strength=0.05)
    print(f"양자 우위 인자: {sensing_result['quantum_advantage_factor']:.2f}")
    print(f"최적 위상: {sensing_result['optimal_theta']:.4f}")
    print(f"현실적 민감도: {sensing_result['realistic_sensitivity']:.4f}")
    
    # 4. 소재과학
    ms = MaterialsScience()
    
    print("\n9. 결정 핵생성")
    nucleation_result = ms.crystal_nucleation_kinetics(temperature=350, supersaturation=2.0)
    print(f"핵생성 속도: {nucleation_result['nucleation_rate']:.2e}")
    print(f"최종 핵 개수: {nucleation_result['final_nuclei_count']}")
    print(f"평균 결정 크기: {nucleation_result['mean_crystal_size']:.4f}")
    print(f"Avrami 지수: {nucleation_result['avrami_exponent']:.2f}")
    
    print("\n10. 재료 강도 통계")
    strength_result = ms.material_strength_statistics(n_samples=500, material_type='ceramic')
    print(f"평균 강도: {strength_result['mean_strength']:.1f} MPa")
    print(f"변동계수: {strength_result['coefficient_of_variation']:.4f}")
    print(f"설계 강도: {strength_result['design_strength']:.1f} MPa")
    
    # 5. 인공지능
    ai = ArtificialIntelligence()
    
    print("\n11. 베이즈 딥러닝")
    # 예시 데이터 생성
    np.random.seed(42)
    X_train = np.random.randn(50, 3)
    y_train = 2*X_train[:, 0] - X_train[:, 1] + 0.5*X_train[:, 2] + np.random.normal(0, 0.1, 50)
    X_test = np.random.randn(20, 3)
    
    bdl_result = ai.bayesian_deep_learning(X_train, y_train, X_test, n_samples=50)
    print(f"수용률: {bdl_result['acceptance_rate']:.3f}")
    print(f"인식적 불확실성: {bdl_result['epistemic_uncertainty']:.4f}")
    print(f"사후 샘플 수: {bdl_result['n_posterior_samples']}")
    
    print("\n12. 강화학습 불확실성")
    rl_result = ai.reinforcement_learning_uncertainty(n_states=8, n_actions=3, n_episodes=500)
    print(f"최종 평균 리턴: {rl_result['final_mean_return']:.2f}")
    print(f"학습 수렴성: {rl_result['learning_convergence']} 에피소드")
    print(f"탐험 효과성: {rl_result['exploration_effectiveness']:.2f}")
    
    return {
        'computational_biology': {
            'protein_folding': protein_result,
            'phylogenetics': phylo_result,
            'gwas': gwas_result
        },
        'climate_science': {
            'weather_model': weather_result,
            'extreme_analysis': extreme_result,
            'ensemble_prediction': ensemble_result
        },
        'quantum_technology': {
            'error_model': error_result,
            'quantum_sensing': sensing_result
        },
        'materials_science': {
            'nucleation': nucleation_result,
            'strength_statistics': strength_result
        },
        'artificial_intelligence': {
            'bayesian_deep_learning': bdl_result,
            'reinforcement_learning': rl_result
        }
    }


def visualization_extended_applications():
    """확장된 응용 분야의 시각화"""
    fig, axes = plt.subplots(4, 3, figsize=(20, 16))
    
    # 1. 단백질 접힘 에너지
    cb = ComputationalBiology()
    protein_sim = cb.protein_folding_simulation(chain_length=40, n_steps=8000)
    
    axes[0, 0].plot(protein_sim['energy_history'])
    axes[0, 0].axvline(x=protein_sim['folding_time'], color='r', linestyle='--', 
                       label=f'접힘시간: {protein_sim["folding_time"]}')
    axes[0, 0].set_title('단백질 접힘 에너지 진화')
    axes[0, 0].set_xlabel('Monte Carlo 스텝')
    axes[0, 0].set_ylabel('에너지')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # 2. GWAS 맨하탄 플롯
    gwas_sim = cb.genome_wide_association_study(n_individuals=800, n_snps=1000)
    
    axes[0, 1].scatter(range(len(gwas_sim['p_values'])), -np.log10(gwas_sim['p_values']), 
                       s=2, alpha=0.7)
    axes[0, 1].axhline(y=-np.log10(gwas_sim['bonferroni_threshold']), color='r', 
                       linestyle='--', label='Bonferroni 임계값')
    axes[0, 1].scatter(gwas_sim['causal_snps'], 
                       -np.log10(gwas_sim['p_values'][gwas_sim['causal_snps']]), 
                       color='red', s=20, label='진짜 연관 SNPs')
    axes[0, 1].set_title('GWAS 맨하탄 플롯')
    axes[0, 1].set_xlabel('SNP 위치')
    axes[0, 1].set_ylabel('-log₁₀(p-value)')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # 3. 기후 온도 시계열
    cs = ClimateScience()
    weather_sim = cs.weather_stochastic_model(T=365*2, dt=1.0)  # 2년
    
    axes[0, 2].plot(weather_sim['time'], weather_sim['temperature'], 'b-', alpha=0.7, label='관측 온도')
    axes[0, 2].plot(weather_sim['time'], weather_sim['mean_temperature'], 'r-', label='계절 평균')
    axes[0, 2].fill_between(weather_sim['time'], 
                           weather_sim['mean_temperature'] - 2*weather_sim['temperature_volatility'],
                           weather_sim['mean_temperature'] + 2*weather_sim['temperature_volatility'],
                           alpha=0.3, label='±2σ 범위')
    axes[0, 2].set_title('기후 온도 확률과정')
    axes[0, 2].set_xlabel('일수')
    axes[0, 2].set_ylabel('온도 (°C)')
    axes[0, 2].legend()
    axes[0, 2].grid(True)
    
    # 4. 극값 분석
    extreme_analysis = cs.extreme_value_analysis(weather_sim['temperature'])
    
    axes[1, 0].hist(extreme_analysis['block_maxima'], bins=20, density=True, alpha=0.7)
    x_range = np.linspace(np.min(extreme_analysis['block_maxima']), 
                         np.max(extreme_analysis['block_maxima']), 100)
    # GEV 분포 플롯 (단순화)
    axes[1, 0].set_title(f'극값 분포 ({extreme_analysis["distribution_type"]})')
    axes[1, 0].set_xlabel('블록 최댓값')
    axes[1, 0].set_ylabel('밀도')
    axes[1, 0].grid(True)
    
    # 5. 기후 앙상블 예측
    ensemble_pred = cs.climate_ensemble_prediction(n_models=25)
    scenarios = list(ensemble_pred['predictions'].keys())
    means = [ensemble_pred['predictions'][s]['mean_change'] for s in scenarios]
    stds = [ensemble_pred['predictions'][s]['std_change'] for s in scenarios]
    
    axes[1, 1].errorbar(range(len(scenarios)), means, yerr=stds, fmt='o-', capsize=5)
    axes[1, 1].set_xticks(range(len(scenarios)))
    axes[1, 1].set_xticklabels(scenarios)
    axes[1, 1].set_title('기후 시나리오별 온도 변화')
    axes[1, 1].set_ylabel('온도 변화 (°C)')
    axes[1, 1].grid(True)
    
    # 6. 양자 오류 모델
    qt = QuantumTechnology()
    error_rates = np.logspace(-4, -1, 20)
    logical_errors = []
    
    for rate in error_rates:
        # 단순화된 임계값 스케일링
        if rate < 0.01:
            logical_error = (rate / 0.01)**3 / 2
        else:
            logical_error = 0.5
        logical_errors.append(logical_error)
    
    axes[1, 2].loglog(error_rates, logical_errors, 'b-', label='논리적 오류율')
    axes[1, 2].axvline(x=0.01, color='r', linestyle='--', label='임계값')
    axes[1, 2].set_title('양자 오류 정정 임계값')
    axes[1, 2].set_xlabel('물리적 오류율')
    axes[1, 2].set_ylabel('논리적 오류율')
    axes[1, 2].legend()
    axes[1, 2].grid(True)
    
    # 7. 양자 센싱 최적화
    sensing_sim = qt.quantum_sensing_optimization(n_particles=80)
    
    axes[2, 0].plot(sensing_sim['theta_range'], sensing_sim['fisher_information_curve'])
    axes[2, 0].axvline(x=sensing_sim['optimal_theta'], color='r', linestyle='--', 
                       label=f'최적점: {sensing_sim["optimal_theta"]:.2f}')
    axes[2, 0].set_title('양자 피셔 정보')
    axes[2, 0].set_xlabel('위상 θ')
    axes[2, 0].set_ylabel('피셔 정보')
    axes[2, 0].legend()
    axes[2, 0].grid(True)
    
    # 8. 결정 핵생성 동역학
    ms = MaterialsScience()
    nucleation_sim = ms.crystal_nucleation_kinetics(temperature=320, supersaturation=1.8, 
                                                   simulation_time=2000)
    
    axes[2, 1].plot(nucleation_sim['nuclei_count_history'])
    axes[2, 1].set_title('결정 핵생성 동역학')
    axes[2, 1].set_xlabel('시간')
    axes[2, 1].set_ylabel('핵 개수')
    axes[2, 1].grid(True)
    
    # 9. 재료 강도 분포
    strength_ceramic = ms.material_strength_statistics(material_type='ceramic')
    strength_metal = ms.material_strength_statistics(material_type='metal')
    
    axes[2, 2].hist(strength_ceramic['strengths'], bins=30, alpha=0.6, 
                    label='세라믹 (와이불)', density=True)
    axes[2, 2].hist(strength_metal['strengths'], bins=30, alpha=0.6, 
                    label='금속 (정규)', density=True)
    axes[2, 2].set_title('재료 강도 분포')
    axes[2, 2].set_xlabel('강도 (MPa)')
    axes[2, 2].set_ylabel('확률밀도')
    axes[2, 2].legend()
    axes[2, 2].grid(True)
    
    # 10. 베이즈 딥러닝 불확실성
    ai = ArtificialIntelligence()
    
    # 예시 데이터
    np.random.seed(42)
    X_train = np.random.randn(40, 2)
    y_train = 3*X_train[:, 0] - 2*X_train[:, 1] + np.random.normal(0, 0.2, 40)
    X_test = np.random.randn(30, 2)
    
    bdl_sim = ai.bayesian_deep_learning(X_train, y_train, X_test, n_samples=40)
    
    test_indices = range(len(bdl_sim['prediction_mean']))
    axes[3, 0].errorbar(test_indices, bdl_sim['prediction_mean'], 
                        yerr=bdl_sim['prediction_std'], fmt='o-', capsize=3)
    axes[3, 0].fill_between(test_indices, 
                           bdl_sim['uncertainty_bounds'][0], 
                           bdl_sim['uncertainty_bounds'][1], 
                           alpha=0.3, label='불확실성 구간')
    axes[3, 0].set_title('베이즈 딥러닝 예측')
    axes[3, 0].set_xlabel('테스트 샘플')
    axes[3, 0].set_ylabel('예측값')
    axes[3, 0].legend()
    axes[3, 0].grid(True)
    
    # 11. 강화학습 불확실성
    rl_sim = ai.reinforcement_learning_uncertainty(n_states=10, n_episodes=800)
    
    # 이동평균으로 학습 곡선 평활화
    window_size = 50
    smoothed_returns = []
    for i in range(len(rl_sim['episode_returns'])):
        start_idx = max(0, i - window_size + 1)
        smoothed_returns.append(np.mean(rl_sim['episode_returns'][start_idx:i+1]))
    
    axes[3, 1].plot(rl_sim['episode_returns'], alpha=0.3, label='에피소드 리턴')
    axes[3, 1].plot(smoothed_returns, label='이동평균', linewidth=2)
    axes[3, 1].set_title('강화학습 성능')
    axes[3, 1].set_xlabel('에피소드')
    axes[3, 1].set_ylabel('리턴')
    axes[3, 1].legend()
    axes[3, 1].grid(True)
    
    # 12. 불확실성 진화
    axes[3, 2].plot(rl_sim['uncertainty_history'])
    axes[3, 2].set_title('Q-값 불확실성 진화')
    axes[3, 2].set_xlabel('에피소드')
    axes[3, 2].set_ylabel('평균 불확실성')
    axes[3, 2].grid(True)
    
    plt.tight_layout()
    plt.savefig('day69_extended_applications_visualization.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return "시각화 완료: day69_extended_applications_visualization.png"


if __name__ == "__main__":
    print("Day 69: 확률론 고급 응용 확장")
    print("="*60)
    
    # 종합 데모 실행
    results = demonstrate_extended_applications()
    
    print("\n=== 확장 응용 분야 요약 ===")
    print("✓ 계산 생물학: 단백질 접힘, 계통발생학, GWAS")
    print("✓ 기후 과학: 날씨 모델링, 극값 분석, 앙상블 예측")
    print("✓ 양자 기술: 오류 모델, 양자 센싱 최적화")
    print("✓ 소재 과학: 결정 핵생성, 강도 통계")
    print("✓ 인공지능: 베이즈 딥러닝, 강화학습 불확실성")
    
    # 시각화 생성
    visualization_result = visualization_extended_applications()
    print(f"\n{visualization_result}")
    
    print("\n=== 확률론의 미래 전망 ===")
    print("• 학제간 융합 연구의 핵심 도구")
    print("• 불확실성 하의 과학적 의사결정")
    print("• AI와 양자기술의 확률론적 기초")
    print("• 복잡계 이해와 예측의 수학적 언어")
    print("• 데이터 과학과 머신러닝의 이론적 토대")
    
    print("\n다음: Day 70 - Week 4 확률론 종합 및 Week 5 전환")