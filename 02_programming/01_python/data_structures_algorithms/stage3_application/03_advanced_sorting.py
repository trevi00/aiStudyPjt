"""
데이터 구조와 알고리즘 3단계: 응용 (Application)
Week 1-3 - 고급 정렬 알고리즘

학습 목표:
1. 분할 정복 기반 정렬 (퀵소트, 머지소트)
2. 힙 기반 정렬 (힙소트)
3. 정렬 알고리즘 성능 분석과 비교
4. 하이브리드 정렬과 최적화 기법
"""

import time
import random
import copy
from typing import List, Callable, Tuple, Any
import heapq
from collections import deque


class AdvancedSortingAnalyzer:
    """고급 정렬 알고리즘 분석 클래스"""
    
    def __init__(self):
        self.examples_run = []
        self.comparison_count = 0
        self.swap_count = 0
    
    def reset_counters(self):
        """카운터 초기화"""
        self.comparison_count = 0
        self.swap_count = 0
    
    def merge_sort_concepts(self):
        """머지소트 개념과 구현"""
        print("=== 머지소트 (Merge Sort) ===")
        print()
        print("🔄 머지소트의 원리:")
        print("- 분할 정복(Divide and Conquer) 전략")
        print("- 배열을 반으로 나누어 각각 정렬")
        print("- 정렬된 두 배열을 병합")
        print("- 안정 정렬, 항상 O(n log n) 시간복잡도")
        print()
        
        # 머지소트 과정 시연
        arr = [38, 27, 43, 3, 9, 82, 10]
        print(f"🎯 머지소트 과정 시연:")
        print(f"초기 배열: {arr}")
        print()
        
        self.merge_sort_verbose(arr.copy())
        
        print("📊 머지소트 특성:")
        print("- 시간복잡도: O(n log n) - 모든 경우 동일")
        print("- 공간복잡도: O(n) - 병합을 위한 추가 배열 필요")
        print("- 안정성: 안정 정렬")
        print("- 적응성: 비적응적 (입력에 관계없이 동일한 성능)")
        print("- 병렬화: 매우 용이")
        print()
        
        self.examples_run.append("merge_sort_concepts")
    
    def merge_sort_verbose(self, arr: List[int], depth: int = 0):
        """머지소트 상세 과정 출력"""
        indent = "  " * depth
        print(f"{indent}분할: {arr}")
        
        if len(arr) <= 1:
            print(f"{indent}기저 사례: {arr}")
            return arr
        
        mid = len(arr) // 2
        left = arr[:mid]
        right = arr[mid:]
        
        print(f"{indent}왼쪽 절반: {left}")
        print(f"{indent}오른쪽 절반: {right}")
        
        # 재귀적으로 정렬
        left_sorted = self.merge_sort_verbose(left, depth + 1)
        right_sorted = self.merge_sort_verbose(right, depth + 1)
        
        # 병합
        merged = self.merge_arrays(left_sorted, right_sorted)
        print(f"{indent}병합 결과: {merged}")
        
        return merged
    
    def merge_arrays(self, left: List[int], right: List[int]) -> List[int]:
        """두 정렬된 배열 병합"""
        result = []
        i = j = 0
        
        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                result.append(left[i])
                i += 1
            else:
                result.append(right[j])
                j += 1
        
        # 남은 원소들 추가
        result.extend(left[i:])
        result.extend(right[j:])
        
        return result
    
    def quick_sort_concepts(self):
        """퀵소트 개념과 구현"""
        print("=== 퀵소트 (Quick Sort) ===")
        print()
        print("⚡ 퀵소트의 원리:")
        print("- 분할 정복 전략")
        print("- 피벗(pivot) 선택 후 분할")
        print("- 피벗보다 작은/큰 원소들로 분할")
        print("- 각 부분을 재귀적으로 정렬")
        print("- 제자리 정렬, 평균 O(n log n)")
        print()
        
        # 퀵소트 과정 시연
        arr = [10, 80, 30, 90, 40, 50, 70]
        print(f"🎯 퀵소트 과정 시연:")
        print(f"초기 배열: {arr}")
        print()
        
        sorted_arr = self.quick_sort_verbose(arr.copy())
        print(f"최종 결과: {sorted_arr}")
        
        print("\n📊 퀵소트 특성:")
        print("- 시간복잡도: O(n log n) 평균, O(n²) 최악")
        print("- 공간복잡도: O(log n) - 재귀 호출 스택")
        print("- 안정성: 불안정 정렬")
        print("- 적응성: 부분적으로 적응적")
        print("- 실용성: 매우 높음 (캐시 효율성)")
        print()
        
        # 피벗 선택 전략 비교
        print("🎯 피벗 선택 전략:")
        strategies = [
            ("첫 번째 원소", "구현 간단, 이미 정렬된 경우 최악"),
            ("마지막 원소", "구현 간단, 역순 정렬된 경우 최악"),
            ("중간값", "좋은 성능, 계산 오버헤드"),
            ("랜덤", "평균적으로 좋은 성능"),
            ("3개 중 중앙값", "실용적인 절충안")
        ]
        
        for strategy, description in strategies:
            print(f"  • {strategy:12}: {description}")
        
        print()
        self.examples_run.append("quick_sort_concepts")
    
    def quick_sort_verbose(self, arr: List[int], low: int = 0, high: int = None, depth: int = 0) -> List[int]:
        """퀵소트 상세 과정 출력"""
        if high is None:
            high = len(arr) - 1
        
        indent = "  " * depth
        
        if low < high:
            print(f"{indent}정렬 구간: {arr[low:high+1]} (인덱스 {low}~{high})")
            
            # 파티션
            pivot_index = self.partition_verbose(arr, low, high, depth)
            pivot_value = arr[pivot_index]
            
            print(f"{indent}피벗: {pivot_value} (인덱스 {pivot_index})")
            print(f"{indent}분할 후: {arr[low:high+1]}")
            print(f"{indent}왼쪽 부분: {arr[low:pivot_index] if low < pivot_index else '없음'}")
            print(f"{indent}오른쪽 부분: {arr[pivot_index+1:high+1] if pivot_index < high else '없음'}")
            print()
            
            # 재귀 호출
            self.quick_sort_verbose(arr, low, pivot_index - 1, depth + 1)
            self.quick_sort_verbose(arr, pivot_index + 1, high, depth + 1)
        
        return arr
    
    def partition_verbose(self, arr: List[int], low: int, high: int, depth: int) -> int:
        """파티션 과정 상세 출력"""
        pivot = arr[high]  # 마지막 원소를 피벗으로 선택
        i = low - 1
        
        indent = "  " * depth
        print(f"{indent}  파티션 시작, 피벗: {pivot}")
        
        for j in range(low, high):
            if arr[j] <= pivot:
                i += 1
                if i != j:
                    arr[i], arr[j] = arr[j], arr[i]
                    print(f"{indent}    교환: {arr[j]} ↔ {arr[i]} → {arr[low:high+1]}")
        
        # 피벗을 올바른 위치로 이동
        arr[i + 1], arr[high] = arr[high], arr[i + 1]
        print(f"{indent}  피벗 배치: {arr[low:high+1]}")
        
        return i + 1
    
    def heap_sort_concepts(self):
        """힙소트 개념과 구현"""
        print("=== 힙소트 (Heap Sort) ===")
        print()
        print("🏗️ 힙소트의 원리:")
        print("- 힙(Heap) 자료구조 사용")
        print("- 최대 힙으로 배열을 재구성")
        print("- 루트(최댓값)를 배열 끝으로 이동")
        print("- 힙 크기를 줄이고 다시 힙화")
        print("- 제자리 정렬, 항상 O(n log n)")
        print()
        
        print("📚 힙의 특성:")
        print("- 완전 이진 트리")
        print("- 최대 힙: 부모 ≥ 자식")
        print("- 최소 힙: 부모 ≤ 자식")
        print("- 배열로 구현 가능")
        print("- 인덱스 관계: parent = (i-1)//2, left = 2*i+1, right = 2*i+2")
        print()
        
        # 힙소트 과정 시연
        arr = [4, 10, 3, 5, 1]
        print(f"🎯 힙소트 과정 시연:")
        print(f"초기 배열: {arr}")
        print()
        
        self.heap_sort_verbose(arr.copy())
        
        print("📊 힙소트 특성:")
        print("- 시간복잡도: O(n log n) - 모든 경우 동일")
        print("- 공간복잡도: O(1) - 제자리 정렬")
        print("- 안정성: 불안정 정렬")
        print("- 적응성: 비적응적")
        print("- 실용성: 최악의 경우 성능 보장")
        print()
        
        self.examples_run.append("heap_sort_concepts")
    
    def heap_sort_verbose(self, arr: List[int]):
        """힙소트 상세 과정 출력"""
        n = len(arr)
        
        print("1단계: 힙 구성 (Heapify)")
        # 힙 구성
        for i in range(n // 2 - 1, -1, -1):
            print(f"  {i}번 노드에서 힙화 시작: {arr}")
            self.heapify_verbose(arr, n, i, "    ")
        
        print(f"힙 구성 완료: {arr}")
        print()
        
        print("2단계: 정렬 과정")
        # 정렬
        for i in range(n - 1, 0, -1):
            # 루트(최댓값)를 현재 위치로 이동
            arr[0], arr[i] = arr[i], arr[0]
            print(f"  최댓값 {arr[i]} 추출: {arr}")
            
            # 힙 크기를 줄이고 다시 힙화
            self.heapify_verbose(arr, i, 0, "    ")
            print(f"  힙화 완료: {arr[:i]} | 정렬된 부분: {arr[i:]}")
            print()
    
    def heapify_verbose(self, arr: List[int], n: int, i: int, indent: str = ""):
        """힙화 과정 상세 출력"""
        largest = i
        left = 2 * i + 1
        right = 2 * i + 2
        
        print(f"{indent}노드 {i}({arr[i]}) 힙화")
        
        # 왼쪽 자식과 비교
        if left < n and arr[left] > arr[largest]:
            print(f"{indent}  왼쪽 자식 {left}({arr[left]}) > 현재({arr[largest]})")
            largest = left
        
        # 오른쪽 자식과 비교
        if right < n and arr[right] > arr[largest]:
            print(f"{indent}  오른쪽 자식 {right}({arr[right]}) > 현재({arr[largest]})")
            largest = right
        
        # 교환이 필요한 경우
        if largest != i:
            print(f"{indent}  교환: {arr[i]} ↔ {arr[largest]}")
            arr[i], arr[largest] = arr[largest], arr[i]
            print(f"{indent}  결과: {arr}")
            
            # 재귀적으로 하위 트리 힙화
            self.heapify_verbose(arr, n, largest, indent + "  ")
        else:
            print(f"{indent}  교환 불필요")
    
    def performance_analysis(self):
        """고급 정렬 알고리즘 성능 분석"""
        print("=== 고급 정렬 알고리즘 성능 분석 ===")
        print()
        
        # 정렬 알고리즘들
        algorithms = {
            "머지소트": self.merge_sort,
            "퀵소트": self.quick_sort,
            "힙소트": self.heap_sort,
            "Python 내장": sorted
        }
        
        # 다양한 데이터 패턴으로 테스트
        test_cases = {
            "랜덤 데이터": lambda size: [random.randint(1, 1000) for _ in range(size)],
            "정렬된 데이터": lambda size: list(range(size)),
            "역순 데이터": lambda size: list(range(size, 0, -1)),
            "부분 정렬": lambda size: self.create_partially_sorted(size, 0.8),
            "중복 많음": lambda size: [random.randint(1, 10) for _ in range(size)]
        }
        
        sizes = [1000, 5000, 10000]
        
        for size in sizes:
            print(f"📊 데이터 크기: {size:,}")
            print(f"{'패턴':12} | {'머지소트':>8} | {'퀵소트':>8} | {'힙소트':>8} | {'내장':>8}")
            print("-" * 55)
            
            for pattern_name, pattern_func in test_cases.items():
                times = {}
                
                for alg_name, alg_func in algorithms.items():
                    data = pattern_func(size)
                    data_copy = data.copy()
                    
                    start_time = time.time()
                    if alg_name == "Python 내장":
                        _ = alg_func(data_copy)
                    else:
                        alg_func(data_copy)
                    end_time = time.time()
                    
                    times[alg_name] = (end_time - start_time) * 1000
                
                print(f"{pattern_name:12} | {times['머지소트']:7.2f} | {times['퀵소트']:7.2f} | "
                      f"{times['힙소트']:7.2f} | {times['Python 내장']:7.2f}")
            
            print()
        
        print("💡 성능 특성 요약:")
        characteristics = [
            ("머지소트", "안정적 O(n log n), 추가 메모리 필요, 병렬화 용이"),
            ("퀵소트", "평균 빠름, 캐시 효율적, 최악의 경우 O(n²)"),
            ("힙소트", "최악의 경우도 O(n log n), 제자리 정렬, 불안정"),
            ("Python 내장", "Timsort - 하이브리드, 매우 최적화됨")
        ]
        
        for name, desc in characteristics:
            print(f"  • {name:12}: {desc}")
        
        print()
        self.examples_run.append("performance_analysis")
    
    def create_partially_sorted(self, size: int, sorted_ratio: float) -> List[int]:
        """부분 정렬된 데이터 생성"""
        arr = list(range(size))
        
        # 일부만 섞기
        num_swaps = int(size * (1 - sorted_ratio))
        for _ in range(num_swaps):
            i = random.randint(0, size - 1)
            j = random.randint(0, size - 1)
            arr[i], arr[j] = arr[j], arr[i]
        
        return arr
    
    def merge_sort(self, arr: List[int]) -> None:
        """머지소트 구현"""
        if len(arr) <= 1:
            return
        
        mid = len(arr) // 2
        left = arr[:mid]
        right = arr[mid:]
        
        self.merge_sort(left)
        self.merge_sort(right)
        
        # 병합
        i = j = k = 0
        
        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                arr[k] = left[i]
                i += 1
            else:
                arr[k] = right[j]
                j += 1
            k += 1
        
        while i < len(left):
            arr[k] = left[i]
            i += 1
            k += 1
        
        while j < len(right):
            arr[k] = right[j]
            j += 1
            k += 1
    
    def quick_sort(self, arr: List[int]) -> None:
        """퀵소트 구현"""
        self._quick_sort_helper(arr, 0, len(arr) - 1)
    
    def _quick_sort_helper(self, arr: List[int], low: int, high: int):
        """퀵소트 헬퍼 함수"""
        if low < high:
            pi = self._partition(arr, low, high)
            self._quick_sort_helper(arr, low, pi - 1)
            self._quick_sort_helper(arr, pi + 1, high)
    
    def _partition(self, arr: List[int], low: int, high: int) -> int:
        """퀵소트 파티션"""
        # 중앙값을 피벗으로 선택 (최적화)
        mid = (low + high) // 2
        if arr[mid] < arr[low]:
            arr[low], arr[mid] = arr[mid], arr[low]
        if arr[high] < arr[low]:
            arr[low], arr[high] = arr[high], arr[low]
        if arr[high] < arr[mid]:
            arr[mid], arr[high] = arr[high], arr[mid]
        
        pivot = arr[high]
        i = low - 1
        
        for j in range(low, high):
            if arr[j] <= pivot:
                i += 1
                arr[i], arr[j] = arr[j], arr[i]
        
        arr[i + 1], arr[high] = arr[high], arr[i + 1]
        return i + 1
    
    def heap_sort(self, arr: List[int]) -> None:
        """힙소트 구현"""
        n = len(arr)
        
        # 힙 구성
        for i in range(n // 2 - 1, -1, -1):
            self._heapify(arr, n, i)
        
        # 정렬
        for i in range(n - 1, 0, -1):
            arr[0], arr[i] = arr[i], arr[0]
            self._heapify(arr, i, 0)
    
    def _heapify(self, arr: List[int], n: int, i: int):
        """힙화"""
        largest = i
        left = 2 * i + 1
        right = 2 * i + 2
        
        if left < n and arr[left] > arr[largest]:
            largest = left
        
        if right < n and arr[right] > arr[largest]:
            largest = right
        
        if largest != i:
            arr[i], arr[largest] = arr[largest], arr[i]
            self._heapify(arr, n, largest)
    
    def hybrid_sorting_demo(self):
        """하이브리드 정렬 기법"""
        print("=== 하이브리드 정렬 기법 ===")
        print()
        print("🔄 하이브리드 정렬의 아이디어:")
        print("- 여러 정렬 알고리즘의 장점 결합")
        print("- 데이터 크기나 특성에 따라 알고리즘 선택")
        print("- 실용적인 성능 최적화")
        print()
        
        print("📝 주요 하이브리드 정렬:")
        
        hybrid_sorts = [
            ("Introsort", [
                "퀵소트 + 힙소트 + 삽입소트",
                "재귀 깊이 제한으로 최악의 경우 방지",
                "C++ STL sort() 함수에서 사용",
                "작은 배열에 삽입소트 적용"
            ]),
            
            ("Timsort", [
                "머지소트 + 삽입소트 + 갈로핑 모드",
                "실제 데이터의 패턴 활용",
                "Python과 Java의 기본 정렬",
                "안정 정렬 유지"
            ]),
            
            ("Smoothsort", [
                "힙소트의 적응적 버전",
                "부분 정렬된 데이터에서 O(n) 성능",
                "복잡한 구현"
            ])
        ]
        
        for name, features in hybrid_sorts:
            print(f"📌 {name}:")
            for feature in features:
                print(f"   • {feature}")
            print()
        
        # 간단한 하이브리드 정렬 구현
        print("🚀 간단한 하이브리드 정렬 구현:")
        print("(퀵소트 + 삽입소트)")
        
        arr = [64, 34, 25, 12, 22, 11, 90, 5, 77, 30]
        print(f"원본 배열: {arr}")
        
        hybrid_arr = arr.copy()
        self.hybrid_quick_insertion_sort(hybrid_arr)
        print(f"하이브리드 정렬 결과: {hybrid_arr}")
        
        print()
        print("💡 하이브리드 정렬의 장점:")
        print("- 다양한 입력에 대해 안정적인 성능")
        print("- 실제 데이터의 특성 활용")
        print("- 알고리즘의 약점 보완")
        print("- 실용적인 최적화 가능")
        
        print()
        self.examples_run.append("hybrid_sorting_demo")
    
    def hybrid_quick_insertion_sort(self, arr: List[int], threshold: int = 10):
        """하이브리드 정렬: 퀵소트 + 삽입소트"""
        self._hybrid_sort_helper(arr, 0, len(arr) - 1, threshold)
    
    def _hybrid_sort_helper(self, arr: List[int], low: int, high: int, threshold: int):
        """하이브리드 정렬 헬퍼"""
        if high - low + 1 <= threshold:
            # 작은 배열에는 삽입소트 사용
            self._insertion_sort_range(arr, low, high)
        elif low < high:
            # 큰 배열에는 퀵소트 사용
            pi = self._partition(arr, low, high)
            self._hybrid_sort_helper(arr, low, pi - 1, threshold)
            self._hybrid_sort_helper(arr, pi + 1, high, threshold)
    
    def _insertion_sort_range(self, arr: List[int], low: int, high: int):
        """특정 범위에 삽입소트 적용"""
        for i in range(low + 1, high + 1):
            key = arr[i]
            j = i - 1
            while j >= low and arr[j] > key:
                arr[j + 1] = arr[j]
                j -= 1
            arr[j + 1] = key
    
    def external_sorting_demo(self):
        """외부 정렬 개념"""
        print("=== 외부 정렬 (External Sorting) ===")
        print()
        print("💾 외부 정렬이란?")
        print("- 메모리보다 큰 데이터를 정렬")
        print("- 디스크나 외부 저장장치 사용")
        print("- 블록 단위로 데이터 처리")
        print("- 머지소트의 확장된 형태")
        print()
        
        print("🔄 외부 머지소트 과정:")
        steps = [
            "1단계: 런(Run) 생성",
            "   - 메모리에 들어갈 만큼 데이터 읽기",
            "   - 내부 정렬 수행",
            "   - 정렬된 런을 디스크에 저장",
            "",
            "2단계: 런 병합",
            "   - K-way 머지 수행",
            "   - 각 런에서 일부씩 읽어서 병합",
            "   - 결과를 새로운 런으로 저장",
            "   - 하나의 런이 남을 때까지 반복"
        ]
        
        for step in steps:
            print(f"  {step}")
        
        print()
        
        # 간단한 외부 정렬 시뮬레이션
        print("🚀 외부 정렬 시뮬레이션:")
        large_data = list(range(1000, 0, -1))  # 역순으로 큰 데이터
        memory_size = 100  # 메모리 제한
        
        runs = self.create_sorted_runs(large_data, memory_size)
        print(f"생성된 런 개수: {len(runs)}")
        print(f"각 런 크기: {[len(run) for run in runs]}")
        
        # K-way 머지 시뮬레이션
        merged_result = self.k_way_merge(runs)
        print(f"병합 결과 (처음 20개): {merged_result[:20]}")
        print(f"정렬 검증: {'성공' if merged_result == sorted(large_data) else '실패'}")
        
        print()
        print("💡 외부 정렬의 응용:")
        print("- 대용량 데이터베이스 정렬")
        print("- 로그 파일 분석")
        print("- 빅데이터 처리")
        print("- 분산 시스템에서의 정렬")
        
        print()
        self.examples_run.append("external_sorting_demo")
    
    def create_sorted_runs(self, data: List[int], memory_size: int) -> List[List[int]]:
        """정렬된 런 생성"""
        runs = []
        
        for i in range(0, len(data), memory_size):
            chunk = data[i:i + memory_size]
            chunk.sort()  # 메모리 내에서 정렬
            runs.append(chunk)
        
        return runs
    
    def k_way_merge(self, runs: List[List[int]]) -> List[int]:
        """K-way 머지"""
        import heapq
        
        result = []
        heap = []
        
        # 각 런의 첫 번째 원소를 힙에 추가
        for i, run in enumerate(runs):
            if run:
                heapq.heappush(heap, (run[0], i, 0))  # (값, 런 인덱스, 런 내 인덱스)
        
        while heap:
            value, run_idx, element_idx = heapq.heappop(heap)
            result.append(value)
            
            # 해당 런의 다음 원소 추가
            if element_idx + 1 < len(runs[run_idx]):
                next_value = runs[run_idx][element_idx + 1]
                heapq.heappush(heap, (next_value, run_idx, element_idx + 1))
        
        return result
    
    def sorting_stability_demo(self):
        """정렬 안정성 상세 분석"""
        print("=== 정렬 안정성 상세 분석 ===")
        print()
        
        # 테스트용 데이터 (같은 점수를 가진 학생들)
        class Student:
            def __init__(self, name: str, score: int, id: int):
                self.name = name
                self.score = score
                self.id = id
            
            def __str__(self):
                return f"{self.name}({self.score})"
            
            def __repr__(self):
                return str(self)
        
        students = [
            Student("Alice", 85, 1),
            Student("Bob", 90, 2),
            Student("Charlie", 85, 3),
            Student("David", 90, 4),
            Student("Eve", 85, 5),
            Student("Frank", 95, 6)
        ]
        
        print(f"원본 순서: {students}")
        print()
        
        # 다양한 정렬로 안정성 테스트
        sorting_tests = [
            ("머지소트 (안정)", lambda arr: self.merge_sort_students(arr.copy())),
            ("퀵소트 (불안정)", lambda arr: self.quick_sort_students(arr.copy())),
            ("힙소트 (불안정)", lambda arr: self.heap_sort_students(arr.copy())),
            ("파이썬 내장 (안정)", lambda arr: sorted(arr, key=lambda s: s.score))
        ]
        
        for name, sort_func in sorting_tests:
            result = sort_func(students)
            print(f"{name}: {result}")
            
            # 안정성 검사
            stable = self.check_stability(students, result)
            print(f"  안정성: {'✓ 안정' if stable else '✗ 불안정'}")
            print()
        
        print("🔍 안정성 중요성:")
        print("- 복합 키 정렬에서 중요")
        print("- 이전 정렬 결과 유지")
        print("- 사용자 경험 일관성")
        print("- 데이터베이스 ORDER BY")
        
        print()
        self.examples_run.append("sorting_stability_demo")
    
    def merge_sort_students(self, arr: List[Any]) -> List[Any]:
        """학생 배열 머지소트"""
        if len(arr) <= 1:
            return arr
        
        mid = len(arr) // 2
        left = self.merge_sort_students(arr[:mid])
        right = self.merge_sort_students(arr[mid:])
        
        return self.merge_students(left, right)
    
    def merge_students(self, left: List[Any], right: List[Any]) -> List[Any]:
        """학생 배열 병합"""
        result = []
        i = j = 0
        
        while i < len(left) and j < len(right):
            if left[i].score <= right[j].score:  # 안정성을 위해 <=
                result.append(left[i])
                i += 1
            else:
                result.append(right[j])
                j += 1
        
        result.extend(left[i:])
        result.extend(right[j:])
        return result
    
    def quick_sort_students(self, arr: List[Any]) -> List[Any]:
        """학생 배열 퀵소트 (불안정)"""
        if len(arr) <= 1:
            return arr
        
        pivot = arr[len(arr) // 2]
        left = [x for x in arr if x.score < pivot.score]
        middle = [x for x in arr if x.score == pivot.score]
        right = [x for x in arr if x.score > pivot.score]
        
        return (self.quick_sort_students(left) + 
                middle + 
                self.quick_sort_students(right))
    
    def heap_sort_students(self, arr: List[Any]) -> List[Any]:
        """학생 배열 힙소트 (불안정)"""
        import heapq
        
        # 최소 힙 사용 (점수 기준)
        heap = [(student.score, student) for student in arr]
        heapq.heapify(heap)
        
        result = []
        while heap:
            score, student = heapq.heappop(heap)
            result.append(student)
        
        return result
    
    def check_stability(self, original: List[Any], sorted_arr: List[Any]) -> bool:
        """정렬 안정성 검사"""
        # 같은 점수를 가진 학생들의 상대적 순서 확인
        score_groups = {}
        
        # 원본에서 같은 점수 그룹별로 순서 기록
        for student in original:
            if student.score not in score_groups:
                score_groups[student.score] = []
            score_groups[student.score].append(student.id)
        
        # 정렬 결과에서 같은 점수 그룹의 순서 확인
        for score, original_order in score_groups.items():
            if len(original_order) > 1:
                sorted_order = [s.id for s in sorted_arr if s.score == score]
                if sorted_order != original_order:
                    return False
        
        return True
    
    def run_all_examples(self):
        """모든 예시 실행"""
        print("🚀 데이터 구조와 알고리즘 3단계: 응용 - 고급 정렬 알고리즘")
        print("=" * 65)
        
        self.merge_sort_concepts()
        self.quick_sort_concepts()
        self.heap_sort_concepts()
        self.performance_analysis()
        self.hybrid_sorting_demo()
        self.external_sorting_demo()
        self.sorting_stability_demo()
        
        print("=" * 65)
        print(f"완료된 예시들: {', '.join(self.examples_run)}")
        print("🎉 고급 정렬 알고리즘 학습을 완료했습니다!")
        print()
        print("⚡ 학습 요약:")
        print("- 머지소트: 안정, O(n log n), 분할정복, 병렬화 용이")
        print("- 퀵소트: 빠름, 제자리, 평균 O(n log n), 최악 O(n²)")
        print("- 힙소트: 최악 보장, 제자리, O(n log n), 불안정")
        print("- 하이브리드: 실용적 최적화, 다양한 상황 대응")
        print()
        print("🚀 다음 학습 내용:")
        print("- 그래프 기초와 탐색 알고리즘 (DFS, BFS)")


if __name__ == "__main__":
    # 메인 실행부
    analyzer = AdvancedSortingAnalyzer()
    analyzer.run_all_examples()
    
    print("\n🎯 실습 과제:")
    print("1. Timsort의 핵심 기법 구현")
    print("2. 병렬 머지소트 구현")
    print("3. 기수 정렬(Radix Sort) 구현")
    print("4. 정렬 알고리즘 시각화 도구 제작")