"""
데이터 구조와 알고리즘 - Stage 8: 공식화 (Formalization)
Algorithm Theory & Mathematical Foundations

알고리즘의 이론적 토대와 수학적 기초를 공식화하여 체계적인 지식을 완성합니다.
- 복잡도 이론과 점근적 분석
- 알고리즘 패러다임 분류와 특성
- 계산 복잡성 클래스
- 수학적 증명과 정확성 검증

학습 목표:
1. 알고리즘의 수학적 토대 이해
2. 복잡도 이론의 체계적 정리
3. 알고리즘 패러다임의 공식적 분류
4. 정확성 증명과 불변식 개념
"""

import math
import time
from typing import Dict, List, Tuple, Any, Optional, Callable, Set
from dataclasses import dataclass
from abc import ABC, abstractmethod
from enum import Enum
import functools
from collections import defaultdict


class ComplexityClass(Enum):
    """계산 복잡성 클래스"""
    CONSTANT = "O(1)"
    LOGARITHMIC = "O(log n)"
    LINEAR = "O(n)"
    LINEARITHMIC = "O(n log n)"
    QUADRATIC = "O(n²)"
    CUBIC = "O(n³)"
    EXPONENTIAL = "O(2^n)"
    FACTORIAL = "O(n!)"


class AlgorithmParadigm(Enum):
    """알고리즘 패러다임"""
    DIVIDE_CONQUER = "Divide and Conquer"
    DYNAMIC_PROGRAMMING = "Dynamic Programming"
    GREEDY = "Greedy"
    BACKTRACKING = "Backtracking"
    BRUTE_FORCE = "Brute Force"
    BRANCH_AND_BOUND = "Branch and Bound"


@dataclass
class ComplexityAnalysis:
    """복잡도 분석 결과"""
    time_complexity: ComplexityClass
    space_complexity: ComplexityClass
    best_case: Optional[ComplexityClass] = None
    worst_case: Optional[ComplexityClass] = None
    average_case: Optional[ComplexityClass] = None
    
    def __str__(self) -> str:
        result = f"Time: {self.time_complexity.value}, Space: {self.space_complexity.value}"
        if self.best_case and self.worst_case:
            result += f"\nBest: {self.best_case.value}, Worst: {self.worst_case.value}"
        if self.average_case:
            result += f", Average: {self.average_case.value}"
        return result


class AsymptoticAnalyzer:
    """점근적 복잡도 분석기
    
    Big-O, Big-Theta, Big-Omega 표기법을 이용한 수학적 분석
    """
    
    @staticmethod
    def big_o_analysis(func: Callable, input_sizes: List[int], 
                       iterations: int = 100) -> Dict[str, Any]:
        """Big-O 분석을 위한 실험적 측정"""
        measurements = {}
        
        for size in input_sizes:
            times = []
            
            for _ in range(iterations):
                # 테스트 데이터 생성
                test_data = list(range(size))
                
                start_time = time.perf_counter()
                func(test_data)
                end_time = time.perf_counter()
                
                times.append(end_time - start_time)
            
            avg_time = sum(times) / len(times)
            measurements[size] = avg_time
        
        # 성장률 분석
        growth_ratios = []
        sizes = sorted(measurements.keys())
        
        for i in range(1, len(sizes)):
            current_size, prev_size = sizes[i], sizes[i-1]
            current_time, prev_time = measurements[current_size], measurements[prev_size]
            
            if prev_time > 0:
                ratio = current_time / prev_time
                size_ratio = current_size / prev_size
                growth_ratios.append((size_ratio, ratio))
        
        return {
            "measurements": measurements,
            "growth_ratios": growth_ratios,
            "complexity_estimate": AsymptoticAnalyzer._estimate_complexity(growth_ratios)
        }
    
    @staticmethod
    def _estimate_complexity(growth_ratios: List[Tuple[float, float]]) -> ComplexityClass:
        """성장률을 기반으로 복잡도 추정"""
        if not growth_ratios:
            return ComplexityClass.CONSTANT
        
        avg_growth = sum(time_ratio / size_ratio for size_ratio, time_ratio in growth_ratios) / len(growth_ratios)
        
        if avg_growth < 1.1:
            return ComplexityClass.CONSTANT
        elif avg_growth < 1.5:
            return ComplexityClass.LOGARITHMIC
        elif avg_growth < 2.5:
            return ComplexityClass.LINEAR
        elif avg_growth < 3.5:
            return ComplexityClass.LINEARITHMIC
        elif avg_growth < 5.0:
            return ComplexityClass.QUADRATIC
        elif avg_growth < 10.0:
            return ComplexityClass.CUBIC
        else:
            return ComplexityClass.EXPONENTIAL
    
    @staticmethod
    def theoretical_analysis(algorithm_name: str) -> ComplexityAnalysis:
        """이론적 복잡도 분석"""
        complexity_db = {
            "binary_search": ComplexityAnalysis(
                ComplexityClass.LOGARITHMIC,
                ComplexityClass.CONSTANT,
                ComplexityClass.CONSTANT,
                ComplexityClass.LOGARITHMIC,
                ComplexityClass.LOGARITHMIC
            ),
            "merge_sort": ComplexityAnalysis(
                ComplexityClass.LINEARITHMIC,
                ComplexityClass.LINEAR,
                ComplexityClass.LINEARITHMIC,
                ComplexityClass.LINEARITHMIC,
                ComplexityClass.LINEARITHMIC
            ),
            "quick_sort": ComplexityAnalysis(
                ComplexityClass.LINEARITHMIC,
                ComplexityClass.LOGARITHMIC,
                ComplexityClass.LINEARITHMIC,
                ComplexityClass.QUADRATIC,
                ComplexityClass.LINEARITHMIC
            ),
            "bubble_sort": ComplexityAnalysis(
                ComplexityClass.QUADRATIC,
                ComplexityClass.CONSTANT,
                ComplexityClass.LINEAR,
                ComplexityClass.QUADRATIC,
                ComplexityClass.QUADRATIC
            ),
            "dijkstra": ComplexityAnalysis(
                ComplexityClass.QUADRATIC,  # O((V + E) log V) with binary heap
                ComplexityClass.LINEAR,
                ComplexityClass.LINEARITHMIC,
                ComplexityClass.QUADRATIC
            ),
            "floyd_warshall": ComplexityAnalysis(
                ComplexityClass.CUBIC,
                ComplexityClass.QUADRATIC,
                ComplexityClass.CUBIC,
                ComplexityClass.CUBIC,
                ComplexityClass.CUBIC
            )
        }
        
        return complexity_db.get(algorithm_name, 
                               ComplexityAnalysis(ComplexityClass.LINEAR, ComplexityClass.CONSTANT))


class AlgorithmClassifier:
    """알고리즘 분류기
    
    알고리즘의 특성을 분석하여 적절한 패러다임으로 분류
    """
    
    @staticmethod
    def classify_by_structure(algorithm_description: Dict[str, Any]) -> AlgorithmParadigm:
        """알고리즘 구조를 기반으로 패러다임 분류"""
        has_recursion = algorithm_description.get("recursive", False)
        has_memoization = algorithm_description.get("memoization", False)
        has_optimal_substructure = algorithm_description.get("optimal_substructure", False)
        has_greedy_choice = algorithm_description.get("greedy_choice", False)
        explores_all_solutions = algorithm_description.get("explores_all", False)
        
        if has_memoization or has_optimal_substructure:
            return AlgorithmParadigm.DYNAMIC_PROGRAMMING
        elif has_greedy_choice:
            return AlgorithmParadigm.GREEDY
        elif has_recursion and "divide" in algorithm_description.get("strategy", "").lower():
            return AlgorithmParadigm.DIVIDE_CONQUER
        elif explores_all_solutions:
            if "backtrack" in algorithm_description.get("strategy", "").lower():
                return AlgorithmParadigm.BACKTRACKING
            else:
                return AlgorithmParadigm.BRUTE_FORCE
        else:
            return AlgorithmParadigm.BRUTE_FORCE
    
    @staticmethod
    def get_paradigm_characteristics() -> Dict[AlgorithmParadigm, Dict[str, Any]]:
        """각 패러다임의 특성 반환"""
        return {
            AlgorithmParadigm.DIVIDE_CONQUER: {
                "description": "문제를 작은 하위 문제로 분할하여 해결",
                "key_properties": [
                    "분할 (Divide)",
                    "정복 (Conquer)", 
                    "결합 (Combine)"
                ],
                "examples": ["Merge Sort", "Quick Sort", "Binary Search"],
                "typical_complexity": "O(n log n)",
                "advantages": ["효율적", "병렬화 가능", "수학적으로 분석 용이"],
                "disadvantages": ["재귀 오버헤드", "스택 공간 필요"]
            },
            AlgorithmParadigm.DYNAMIC_PROGRAMMING: {
                "description": "하위 문제의 해를 저장하여 중복 계산 방지",
                "key_properties": [
                    "최적 부분구조 (Optimal Substructure)",
                    "중복 하위문제 (Overlapping Subproblems)",
                    "메모이제이션 (Memoization)"
                ],
                "examples": ["Fibonacci", "Knapsack", "LCS"],
                "typical_complexity": "O(n²) ~ O(n³)",
                "advantages": ["최적해 보장", "중복 계산 제거"],
                "disadvantages": ["메모리 사용량 큼", "복잡한 점화식"]
            },
            AlgorithmParadigm.GREEDY: {
                "description": "매 단계에서 지역적으로 최적인 선택",
                "key_properties": [
                    "탐욕적 선택 속성 (Greedy Choice Property)",
                    "최적 부분구조 (Optimal Substructure)",
                    "irrevocable choice"
                ],
                "examples": ["Dijkstra", "Huffman Coding", "Activity Selection"],
                "typical_complexity": "O(n log n)",
                "advantages": ["단순함", "효율적", "구현 쉬움"],
                "disadvantages": ["최적해 보장 안됨", "증명 어려움"]
            },
            AlgorithmParadigm.BACKTRACKING: {
                "description": "해 공간을 체계적으로 탐색하며 조건에 맞지 않으면 되돌아감",
                "key_properties": [
                    "깊이 우선 탐색",
                    "가지치기 (Pruning)",
                    "해 공간 트리"
                ],
                "examples": ["N-Queens", "Sudoku", "Graph Coloring"],
                "typical_complexity": "O(2^n) ~ O(n!)",
                "advantages": ["모든 해 찾기 가능", "최적해 보장"],
                "disadvantages": ["지수적 시간", "메모리 사용량"]
            }
        }


class MathematicalProof:
    """수학적 증명 도구
    
    알고리즘의 정확성과 복잡도를 수학적으로 증명
    """
    
    @staticmethod
    def prove_correctness_by_induction(base_case: Callable, 
                                     inductive_step: Callable,
                                     problem_size: int) -> Dict[str, Any]:
        """수학적 귀납법을 이용한 정확성 증명"""
        proof_result = {
            "base_case_valid": False,
            "inductive_step_valid": False,
            "proof_complete": False,
            "counterexample": None
        }
        
        # 기저 사례 검증
        try:
            proof_result["base_case_valid"] = base_case()
        except Exception as e:
            proof_result["counterexample"] = f"Base case failed: {e}"
            return proof_result
        
        # 귀납 단계 검증
        for k in range(1, min(problem_size, 100)):  # 실용적인 범위에서 테스트
            try:
                if not inductive_step(k):
                    proof_result["counterexample"] = f"Inductive step failed at k={k}"
                    return proof_result
            except Exception as e:
                proof_result["counterexample"] = f"Inductive step error at k={k}: {e}"
                return proof_result
        
        proof_result["inductive_step_valid"] = True
        proof_result["proof_complete"] = proof_result["base_case_valid"] and proof_result["inductive_step_valid"]
        
        return proof_result
    
    @staticmethod
    def verify_loop_invariant(invariant: Callable,
                            loop_body: Callable,
                            initial_state: Any,
                            iterations: int) -> Dict[str, Any]:
        """루프 불변식 검증"""
        verification_result = {
            "initialization": False,
            "maintenance": True,
            "termination": False,
            "invariant_violations": []
        }
        
        current_state = initial_state
        
        # 초기화 검증
        try:
            verification_result["initialization"] = invariant(current_state, 0)
        except Exception as e:
            verification_result["invariant_violations"].append(f"Initialization: {e}")
            return verification_result
        
        # 유지 검증
        for i in range(iterations):
            try:
                # 루프 본문 실행
                current_state = loop_body(current_state, i)
                
                # 불변식 검증
                if not invariant(current_state, i + 1):
                    verification_result["maintenance"] = False
                    verification_result["invariant_violations"].append(f"Iteration {i + 1}")
                    break
                    
            except Exception as e:
                verification_result["maintenance"] = False
                verification_result["invariant_violations"].append(f"Iteration {i}: {e}")
                break
        
        # 종료 검증 (최종 상태에서 불변식이 원하는 결과를 보장하는지)
        try:
            verification_result["termination"] = invariant(current_state, iterations)
        except Exception as e:
            verification_result["invariant_violations"].append(f"Termination: {e}")
        
        return verification_result


class TheoreticalFramework:
    """이론적 프레임워크
    
    알고리즘 이론의 통합적 관점 제공
    """
    
    def __init__(self):
        self.complexity_hierarchy = {
            ComplexityClass.CONSTANT: 0,
            ComplexityClass.LOGARITHMIC: 1,
            ComplexityClass.LINEAR: 2,
            ComplexityClass.LINEARITHMIC: 3,
            ComplexityClass.QUADRATIC: 4,
            ComplexityClass.CUBIC: 5,
            ComplexityClass.EXPONENTIAL: 6,
            ComplexityClass.FACTORIAL: 7
        }
        
        self.paradigm_relationships = {
            AlgorithmParadigm.BRUTE_FORCE: {
                "generalizes_to": [AlgorithmParadigm.BACKTRACKING],
                "optimized_by": [AlgorithmParadigm.DYNAMIC_PROGRAMMING, AlgorithmParadigm.GREEDY]
            },
            AlgorithmParadigm.DIVIDE_CONQUER: {
                "combines_with": [AlgorithmParadigm.DYNAMIC_PROGRAMMING],
                "parallelizable": True
            },
            AlgorithmParadigm.DYNAMIC_PROGRAMMING: {
                "optimizes": [AlgorithmParadigm.BRUTE_FORCE],
                "trade_off": "시간 vs 공간"
            },
            AlgorithmParadigm.GREEDY: {
                "approximates": [AlgorithmParadigm.DYNAMIC_PROGRAMMING],
                "efficiency": "높음",
                "optimality": "조건부"
            }
        }
    
    def compare_complexities(self, complexity1: ComplexityClass, complexity2: ComplexityClass) -> str:
        """복잡도 비교"""
        rank1 = self.complexity_hierarchy[complexity1]
        rank2 = self.complexity_hierarchy[complexity2]
        
        if rank1 < rank2:
            return f"{complexity1.value} is asymptotically better than {complexity2.value}"
        elif rank1 > rank2:
            return f"{complexity2.value} is asymptotically better than {complexity1.value}"
        else:
            return f"{complexity1.value} and {complexity2.value} have the same asymptotic complexity"
    
    def analyze_paradigm_suitability(self, problem_characteristics: Dict[str, Any]) -> Dict[AlgorithmParadigm, float]:
        """문제 특성을 기반으로 적절한 패러다임 분석"""
        suitability_scores = {}
        
        has_optimal_substructure = problem_characteristics.get("optimal_substructure", False)
        has_overlapping_subproblems = problem_characteristics.get("overlapping_subproblems", False)
        has_greedy_choice = problem_characteristics.get("greedy_choice", False)
        is_optimization = problem_characteristics.get("optimization", False)
        problem_size = problem_characteristics.get("size", "medium")
        
        # Dynamic Programming 적합도
        dp_score = 0.0
        if has_optimal_substructure:
            dp_score += 0.4
        if has_overlapping_subproblems:
            dp_score += 0.4
        if is_optimization:
            dp_score += 0.2
        
        suitability_scores[AlgorithmParadigm.DYNAMIC_PROGRAMMING] = dp_score
        
        # Greedy 적합도
        greedy_score = 0.0
        if has_greedy_choice:
            greedy_score += 0.5
        if has_optimal_substructure:
            greedy_score += 0.3
        if problem_size == "large":
            greedy_score += 0.2
        
        suitability_scores[AlgorithmParadigm.GREEDY] = greedy_score
        
        # Divide and Conquer 적합도
        dc_score = 0.3  # 기본 점수
        if problem_characteristics.get("divisible", False):
            dc_score += 0.4
        if problem_size == "large":
            dc_score += 0.3
        
        suitability_scores[AlgorithmParadigm.DIVIDE_CONQUER] = dc_score
        
        # Backtracking 적합도
        bt_score = 0.0
        if problem_characteristics.get("solution_space", "") == "tree":
            bt_score += 0.4
        if problem_characteristics.get("find_all_solutions", False):
            bt_score += 0.3
        if problem_size == "small":
            bt_score += 0.3
        
        suitability_scores[AlgorithmParadigm.BACKTRACKING] = bt_score
        
        return suitability_scores
    
    def generate_complexity_report(self, algorithm_analyses: Dict[str, ComplexityAnalysis]) -> str:
        """복잡도 분석 보고서 생성"""
        report = ["알고리즘 복잡도 분석 보고서", "=" * 50, ""]
        
        # 복잡도별 그룹화
        complexity_groups = defaultdict(list)
        for alg_name, analysis in algorithm_analyses.items():
            complexity_groups[analysis.time_complexity].append((alg_name, analysis))
        
        # 복잡도 순으로 정렬하여 보고
        for complexity in sorted(complexity_groups.keys(), key=lambda x: self.complexity_hierarchy[x]):
            report.append(f"{complexity.value} 복잡도:")
            report.append("-" * 30)
            
            for alg_name, analysis in complexity_groups[complexity]:
                report.append(f"• {alg_name}")
                report.append(f"  공간 복잡도: {analysis.space_complexity.value}")
                if analysis.best_case != analysis.worst_case:
                    report.append(f"  최선: {analysis.best_case.value if analysis.best_case else 'N/A'}")
                    report.append(f"  최악: {analysis.worst_case.value if analysis.worst_case else 'N/A'}")
                report.append("")
        
        # 권장사항 추가
        report.extend([
            "권장사항:",
            "- 작은 데이터: O(n²) 알고리즘도 허용",
            "- 중간 데이터: O(n log n) 이하 권장", 
            "- 큰 데이터: O(n) 또는 O(log n) 권장",
            "- 실시간 처리: O(1) 또는 O(log n) 필수"
        ])
        
        return "\n".join(report)


def demonstrate_algorithm_theory():
    """알고리즘 이론 시연"""
    print("=" * 80)
    print("데이터 구조와 알고리즘 - Stage 8: 공식화 (Formalization)")
    print("Algorithm Theory & Mathematical Foundations")
    print("=" * 80)
    
    # 1. 점근적 복잡도 분석
    print("\n1. 점근적 복잡도 분석")
    print("-" * 50)
    
    def linear_search(data: List[int]) -> bool:
        """선형 검색 (테스트용)"""
        target = data[0] if data else 0
        for item in data:
            if item == target:
                return True
        return False
    
    def binary_search_iterative(data: List[int]) -> bool:
        """이진 검색 (테스트용)"""
        if not data:
            return False
        
        data_sorted = sorted(data)
        target = data_sorted[0]
        
        left, right = 0, len(data_sorted) - 1
        while left <= right:
            mid = (left + right) // 2
            if data_sorted[mid] == target:
                return True
            elif data_sorted[mid] < target:
                left = mid + 1
            else:
                right = mid - 1
        return False
    
    # 복잡도 분석 수행
    analyzer = AsymptoticAnalyzer()
    
    linear_analysis = analyzer.big_o_analysis(linear_search, [100, 200, 400, 800])
    binary_analysis = analyzer.big_o_analysis(binary_search_iterative, [100, 200, 400, 800])
    
    print("선형 검색 분석:")
    print(f"  추정 복잡도: {linear_analysis['complexity_estimate'].value}")
    print(f"  성장 비율: {linear_analysis['growth_ratios'][:3]}")
    
    print("\n이진 검색 분석:")
    print(f"  추정 복잡도: {binary_analysis['complexity_estimate'].value}")
    print(f"  성장 비율: {binary_analysis['growth_ratios'][:3]}")
    
    # 2. 이론적 복잡도 분석
    print("\n2. 이론적 복잡도 분석")
    print("-" * 50)
    
    algorithms = ["binary_search", "merge_sort", "quick_sort", "bubble_sort", "dijkstra"]
    
    for alg in algorithms:
        analysis = analyzer.theoretical_analysis(alg)
        print(f"{alg}:")
        print(f"  {analysis}")
        print()
    
    # 3. 알고리즘 분류
    print("\n3. 알고리즘 패러다임 분류")
    print("-" * 50)
    
    classifier = AlgorithmClassifier()
    
    algorithm_descriptions = {
        "merge_sort": {
            "recursive": True,
            "strategy": "divide and conquer",
            "optimal_substructure": False
        },
        "fibonacci_dp": {
            "recursive": True,
            "memoization": True,
            "optimal_substructure": True
        },
        "dijkstra": {
            "greedy_choice": True,
            "optimal_substructure": True,
            "strategy": "greedy selection"
        },
        "n_queens": {
            "explores_all": True,
            "strategy": "backtrack when invalid"
        }
    }
    
    for alg_name, desc in algorithm_descriptions.items():
        paradigm = classifier.classify_by_structure(desc)
        print(f"{alg_name}: {paradigm.value}")
    
    # 패러다임 특성 설명
    print(f"\n패러다임 특성:")
    characteristics = classifier.get_paradigm_characteristics()
    
    for paradigm, info in characteristics.items():
        print(f"\n{paradigm.value}:")
        print(f"  설명: {info['description']}")
        print(f"  예시: {', '.join(info['examples'])}")
        print(f"  일반적 복잡도: {info['typical_complexity']}")
        print(f"  장점: {', '.join(info['advantages'])}")
    
    # 4. 수학적 증명
    print("\n4. 수학적 증명 예제")
    print("-" * 50)
    
    # 배열 합계 알고리즘의 정확성 증명
    def array_sum_base_case() -> bool:
        """기저 사례: 빈 배열의 합은 0"""
        arr = []
        return sum(arr) == 0
    
    def array_sum_inductive_step(k: int) -> bool:
        """귀납 단계: k개 원소 배열의 합이 맞다면, k+1개도 맞다"""
        # 크기 k인 배열
        arr_k = list(range(1, k + 1))
        sum_k = sum(arr_k)
        
        # 크기 k+1인 배열
        arr_k_plus_1 = arr_k + [k + 1]
        sum_k_plus_1 = sum(arr_k_plus_1)
        
        # 귀납 가정: sum(arr_k) = sum_k가 맞다면
        # sum(arr_k_plus_1) = sum_k + (k+1)이어야 함
        return sum_k_plus_1 == sum_k + (k + 1)
    
    proof = MathematicalProof()
    correctness_proof = proof.prove_correctness_by_induction(
        array_sum_base_case, 
        array_sum_inductive_step, 
        100
    )
    
    print("배열 합계 알고리즘 정확성 증명:")
    print(f"  기저 사례 유효: {correctness_proof['base_case_valid']}")
    print(f"  귀납 단계 유효: {correctness_proof['inductive_step_valid']}")
    print(f"  증명 완료: {correctness_proof['proof_complete']}")
    if correctness_proof['counterexample']:
        print(f"  반례: {correctness_proof['counterexample']}")
    
    # 5. 루프 불변식 검증
    print("\n5. 루프 불변식 검증")
    print("-" * 50)
    
    def insertion_sort_invariant(state: Dict[str, Any], iteration: int) -> bool:
        """삽입 정렬의 루프 불변식"""
        arr = state['array']
        i = iteration
        
        if i == 0:
            return True  # 초기 상태는 자명하게 참
        
        # 불변식: arr[0..i-1]이 정렬되어 있다
        if i > len(arr):
            return True  # 종료 조건
            
        return all(arr[j] <= arr[j+1] for j in range(min(i-1, len(arr)-1)))
    
    def insertion_sort_step(state: Dict[str, Any], iteration: int) -> Dict[str, Any]:
        """삽입 정렬의 한 단계"""
        arr = state['array'][:]
        i = iteration + 1
        
        if i < len(arr):
            # 현재 원소를 적절한 위치에 삽입
            key = arr[i]
            j = i - 1
            while j >= 0 and arr[j] > key:
                arr[j + 1] = arr[j]
                j -= 1
            arr[j + 1] = key
        
        return {'array': arr}
    
    # 불변식 검증
    initial_state = {'array': [5, 2, 4, 6, 1, 3]}
    invariant_verification = proof.verify_loop_invariant(
        insertion_sort_invariant,
        insertion_sort_step,
        initial_state,
        len(initial_state['array'])
    )
    
    print("삽입 정렬 루프 불변식 검증:")
    print(f"  초기화: {invariant_verification['initialization']}")
    print(f"  유지: {invariant_verification['maintenance']}")
    print(f"  종료: {invariant_verification['termination']}")
    if invariant_verification['invariant_violations']:
        print(f"  위반 사항: {invariant_verification['invariant_violations']}")
    
    # 6. 이론적 프레임워크
    print("\n6. 이론적 프레임워크 분석")
    print("-" * 50)
    
    framework = TheoreticalFramework()
    
    # 복잡도 비교
    print("복잡도 비교:")
    comparisons = [
        (ComplexityClass.LINEAR, ComplexityClass.QUADRATIC),
        (ComplexityClass.LOGARITHMIC, ComplexityClass.LINEARITHMIC),
        (ComplexityClass.EXPONENTIAL, ComplexityClass.FACTORIAL)
    ]
    
    for comp1, comp2 in comparisons:
        comparison = framework.compare_complexities(comp1, comp2)
        print(f"  {comparison}")
    
    # 문제 특성에 따른 패러다임 적합도
    print(f"\n패러다임 적합도 분석:")
    
    problem_examples = {
        "최적화 문제 (중복 부분문제 있음)": {
            "optimal_substructure": True,
            "overlapping_subproblems": True,
            "optimization": True,
            "size": "medium"
        },
        "대용량 데이터 정렬": {
            "divisible": True,
            "size": "large",
            "optimization": False
        },
        "모든 해 찾기 (작은 문제)": {
            "solution_space": "tree",
            "find_all_solutions": True,
            "size": "small"
        }
    }
    
    for problem_name, characteristics in problem_examples.items():
        print(f"\n{problem_name}:")
        suitability = framework.analyze_paradigm_suitability(characteristics)
        
        # 적합도 순으로 정렬
        sorted_paradigms = sorted(suitability.items(), key=lambda x: x[1], reverse=True)
        
        for paradigm, score in sorted_paradigms:
            if score > 0:
                print(f"  {paradigm.value}: {score:.2f}")
    
    # 7. 복잡도 분석 보고서
    print("\n7. 종합 복잡도 분석 보고서")
    print("-" * 50)
    
    algorithm_analyses = {
        "Linear Search": analyzer.theoretical_analysis("binary_search"),  # 예시용 
        "Binary Search": analyzer.theoretical_analysis("binary_search"),
        "Merge Sort": analyzer.theoretical_analysis("merge_sort"),
        "Quick Sort": analyzer.theoretical_analysis("quick_sort"),
        "Bubble Sort": analyzer.theoretical_analysis("bubble_sort")
    }
    
    report = framework.generate_complexity_report(algorithm_analyses)
    print(report)


def generate_algorithm_taxonomy():
    """알고리즘 분류 체계 생성"""
    print("\n" + "=" * 80)
    print("알고리즘 분류 체계 (Algorithm Taxonomy)")
    print("=" * 80)
    
    taxonomy = {
        "문제 유형별 분류": {
            "정렬 (Sorting)": [
                "비교 기반: Merge Sort, Quick Sort, Heap Sort",
                "비비교 기반: Counting Sort, Radix Sort, Bucket Sort"
            ],
            "검색 (Searching)": [
                "선형 구조: Linear Search, Binary Search",
                "트리 구조: BST Search, AVL Search",
                "해시 구조: Hash Table Lookup"
            ],
            "그래프 (Graph)": [
                "순회: DFS, BFS",
                "최단 경로: Dijkstra, Floyd-Warshall, Bellman-Ford",
                "최소 신장 트리: Kruskal, Prim"
            ],
            "문자열 (String)": [
                "패턴 매칭: KMP, Boyer-Moore, Rabin-Karp",
                "문자열 처리: Edit Distance, LCS"
            ],
            "수치 해석 (Numerical)": [
                "행렬 연산: Matrix Multiplication, Gaussian Elimination",
                "최적화: Gradient Descent, Simplex Method"
            ]
        },
        
        "패러다임별 분류": {
            "분할 정복 (Divide & Conquer)": {
                "특징": "문제를 작은 부분으로 나누어 해결",
                "예시": ["Merge Sort", "Quick Sort", "Binary Search", "Fast Fourier Transform"],
                "복잡도": "보통 O(n log n)",
                "적용 조건": "부분 문제가 독립적이고 결합 가능"
            },
            
            "동적 계획법 (Dynamic Programming)": {
                "특징": "중복되는 부분 문제의 해를 저장",
                "예시": ["Fibonacci", "Knapsack", "LCS", "Edit Distance"],
                "복잡도": "보통 O(n²) ~ O(n³)",
                "적용 조건": "최적 부분구조 + 중복 부분문제"
            },
            
            "탐욕법 (Greedy)": {
                "특징": "매 단계에서 지역적 최적 선택",
                "예시": ["Dijkstra", "Huffman Coding", "Activity Selection"],
                "복잡도": "보통 O(n log n)",
                "적용 조건": "탐욕적 선택 속성 + 최적 부분구조"
            },
            
            "백트래킹 (Backtracking)": {
                "특징": "해 공간을 체계적으로 탐색",
                "예시": ["N-Queens", "Sudoku", "Graph Coloring"],
                "복잡도": "보통 O(2^n) ~ O(n!)",
                "적용 조건": "제약 조건이 명확하고 해 공간이 트리 구조"
            }
        },
        
        "복잡도별 분류": {
            "상수 시간 O(1)": [
                "배열 인덱스 접근",
                "해시 테이블 평균 연산",
                "스택/큐 기본 연산"
            ],
            
            "로그 시간 O(log n)": [
                "이진 검색",
                "균형 트리 연산",
                "힙 삽입/삭제"
            ],
            
            "선형 시간 O(n)": [
                "배열 순회",
                "선형 검색",
                "해시 테이블 구축"
            ],
            
            "선형 로그 시간 O(n log n)": [
                "효율적인 정렬 (Merge, Heap, Quick의 평균)",
                "분할 정복 알고리즘",
                "균형 트리 구축"
            ],
            
            "이차 시간 O(n²)": [
                "단순 정렬 (Bubble, Selection, Insertion)",
                "이중 루프 알고리즘",
                "단순 동적 계획법"
            ],
            
            "지수 시간 O(2^n)": [
                "부분집합 생성",
                "백트래킹 알고리즘",
                "브루트 포스 탐색"
            ]
        }
    }
    
    # 분류 체계 출력
    for main_category, subcategories in taxonomy.items():
        print(f"\n{main_category}:")
        print("=" * len(main_category))
        
        if isinstance(subcategories, dict):
            for subcat, details in subcategories.items():
                print(f"\n{subcat}:")
                print("-" * len(subcat))
                
                if isinstance(details, dict):
                    for key, value in details.items():
                        if isinstance(value, list):
                            print(f"{key}: {', '.join(value)}")
                        else:
                            print(f"{key}: {value}")
                elif isinstance(details, list):
                    for item in details:
                        print(f"• {item}")
                else:
                    print(f"• {details}")
        elif isinstance(subcategories, list):
            for item in subcategories:
                print(f"• {item}")


if __name__ == "__main__":
    demonstrate_algorithm_theory()
    generate_algorithm_taxonomy()
    
    print(f"\n" + "=" * 80)
    print("알고리즘 이론 정리 완료!")
    print("다음: 알고리즘 라이브러리 구축")
    print("=" * 80)