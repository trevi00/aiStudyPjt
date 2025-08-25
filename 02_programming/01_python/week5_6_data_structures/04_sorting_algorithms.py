"""
Python Week 5-6: 데이터 구조와 알고리즘 - 정렬 알고리즘

정렬은 데이터를 특정 순서로 배열하는 기본적이면서도 중요한 알고리즘입니다.
다양한 정렬 알고리즘의 원리, 구현, 성능 특성을 학습합니다.

주요 학습 내용:
1. 기본 정렬 알고리즘 (버블, 선택, 삽입)
2. 효율적인 정렬 알고리즘 (병합, 퀵, 힙)
3. 특수 정렬 알고리즘 (계수, 기수, 버킷)
4. Python 내장 정렬과 비교
5. 정렬 알고리즘 성능 분석
6. 실무 활용 예제
"""

import time
import random
import heapq
from typing import List, Callable, Tuple, Any, Optional
from dataclasses import dataclass
from abc import ABC, abstractmethod
import matplotlib.pyplot as plt
import numpy as np


# =============================================================================
# 정렬 알고리즘 기본 인터페이스
# =============================================================================

class SortingAlgorithm(ABC):
    """정렬 알고리즘 추상 클래스"""
    
    def __init__(self, name: str):
        self.name = name
        self.comparisons = 0
        self.swaps = 0
    
    @abstractmethod
    def sort(self, arr: List[Any]) -> List[Any]:
        """정렬 메서드"""
        pass
    
    def reset_counters(self):
        """카운터 초기화"""
        self.comparisons = 0
        self.swaps = 0
    
    def compare(self, a: Any, b: Any) -> bool:
        """비교 연산 (카운터 포함)"""
        self.comparisons += 1
        return a <= b
    
    def swap(self, arr: List[Any], i: int, j: int):
        """교환 연산 (카운터 포함)"""
        self.swaps += 1
        arr[i], arr[j] = arr[j], arr[i]
    
    def get_stats(self) -> dict:
        """정렬 통계 반환"""
        return {
            'algorithm': self.name,
            'comparisons': self.comparisons,
            'swaps': self.swaps
        }


# =============================================================================
# 1. 기본 정렬 알고리즘 (O(n²) 시간 복잡도)
# =============================================================================

class BubbleSort(SortingAlgorithm):
    """버블 정렬 - 인접한 원소들을 비교하여 정렬"""
    
    def __init__(self):
        super().__init__("Bubble Sort")
    
    def sort(self, arr: List[Any]) -> List[Any]:
        """버블 정렬 구현"""
        self.reset_counters()
        result = arr.copy()
        n = len(result)
        
        for i in range(n):
            # 최적화: 이미 정렬된 경우 조기 종료
            swapped = False
            
            for j in range(0, n - i - 1):
                if not self.compare(result[j], result[j + 1]):
                    self.swap(result, j, j + 1)
                    swapped = True
            
            # 교환이 없었다면 정렬 완료
            if not swapped:
                break
        
        return result


class SelectionSort(SortingAlgorithm):
    """선택 정렬 - 최솟값을 찾아 앞으로 이동"""
    
    def __init__(self):
        super().__init__("Selection Sort")
    
    def sort(self, arr: List[Any]) -> List[Any]:
        """선택 정렬 구현"""
        self.reset_counters()
        result = arr.copy()
        n = len(result)
        
        for i in range(n):
            # 최솟값의 인덱스 찾기
            min_idx = i
            for j in range(i + 1, n):
                if self.compare(result[j], result[min_idx]):
                    min_idx = j
            
            # 최솟값을 현재 위치로 이동
            if min_idx != i:
                self.swap(result, i, min_idx)
        
        return result


class InsertionSort(SortingAlgorithm):
    """삽입 정렬 - 정렬된 부분에 새 원소를 적절한 위치에 삽입"""
    
    def __init__(self):
        super().__init__("Insertion Sort")
    
    def sort(self, arr: List[Any]) -> List[Any]:
        """삽입 정렬 구현"""
        self.reset_counters()
        result = arr.copy()
        
        for i in range(1, len(result)):
            key = result[i]
            j = i - 1
            
            # key보다 큰 원소들을 한 칸씩 뒤로 이동
            while j >= 0 and not self.compare(result[j], key):
                self.comparisons += 1
                result[j + 1] = result[j]
                j -= 1
            
            result[j + 1] = key
        
        return result


# =============================================================================
# 2. 효율적인 정렬 알고리즘 (O(n log n) 시간 복잡도)
# =============================================================================

class MergeSort(SortingAlgorithm):
    """병합 정렬 - 분할 정복 방식"""
    
    def __init__(self):
        super().__init__("Merge Sort")
    
    def sort(self, arr: List[Any]) -> List[Any]:
        """병합 정렬 구현"""
        self.reset_counters()
        result = arr.copy()
        self._merge_sort(result, 0, len(result) - 1)
        return result
    
    def _merge_sort(self, arr: List[Any], left: int, right: int):
        """재귀적 병합 정렬"""
        if left < right:
            mid = (left + right) // 2
            
            # 왼쪽과 오른쪽 절반을 재귀적으로 정렬
            self._merge_sort(arr, left, mid)
            self._merge_sort(arr, mid + 1, right)
            
            # 정렬된 두 절반을 병합
            self._merge(arr, left, mid, right)
    
    def _merge(self, arr: List[Any], left: int, mid: int, right: int):
        """두 정렬된 배열을 병합"""
        # 임시 배열 생성
        left_arr = arr[left:mid + 1]
        right_arr = arr[mid + 1:right + 1]
        
        i = j = 0
        k = left
        
        # 두 배열을 비교하여 병합
        while i < len(left_arr) and j < len(right_arr):
            if self.compare(left_arr[i], right_arr[j]):
                arr[k] = left_arr[i]
                i += 1
            else:
                arr[k] = right_arr[j]
                j += 1
            k += 1
        
        # 남은 원소들 복사
        while i < len(left_arr):
            arr[k] = left_arr[i]
            i += 1
            k += 1
        
        while j < len(right_arr):
            arr[k] = right_arr[j]
            j += 1
            k += 1


class QuickSort(SortingAlgorithm):
    """퀵 정렬 - 분할 정복 방식"""
    
    def __init__(self):
        super().__init__("Quick Sort")
    
    def sort(self, arr: List[Any]) -> List[Any]:
        """퀵 정렬 구현"""
        self.reset_counters()
        result = arr.copy()
        self._quick_sort(result, 0, len(result) - 1)
        return result
    
    def _quick_sort(self, arr: List[Any], low: int, high: int):
        """재귀적 퀵 정렬"""
        if low < high:
            # 파티션 수행
            pi = self._partition(arr, low, high)
            
            # 피벗을 기준으로 양쪽을 재귀적으로 정렬
            self._quick_sort(arr, low, pi - 1)
            self._quick_sort(arr, pi + 1, high)
    
    def _partition(self, arr: List[Any], low: int, high: int) -> int:
        """배열을 피벗을 기준으로 분할"""
        # 마지막 원소를 피벗으로 선택
        pivot = arr[high]
        i = low - 1  # 작은 원소들의 인덱스
        
        for j in range(low, high):
            # 현재 원소가 피벗보다 작거나 같으면
            if self.compare(arr[j], pivot):
                i += 1
                self.swap(arr, i, j)
        
        # 피벗을 올바른 위치에 배치
        self.swap(arr, i + 1, high)
        return i + 1


class HeapSort(SortingAlgorithm):
    """힙 정렬 - 힙 자료구조 이용"""
    
    def __init__(self):
        super().__init__("Heap Sort")
    
    def sort(self, arr: List[Any]) -> List[Any]:
        """힙 정렬 구현"""
        self.reset_counters()
        result = arr.copy()
        n = len(result)
        
        # 최대 힙 구성
        for i in range(n // 2 - 1, -1, -1):
            self._heapify(result, n, i)
        
        # 힙에서 하나씩 원소를 추출
        for i in range(n - 1, 0, -1):
            # 현재 루트(최댓값)를 마지막으로 이동
            self.swap(result, 0, i)
            
            # 힙 크기를 줄이고 힙 속성 복원
            self._heapify(result, i, 0)
        
        return result
    
    def _heapify(self, arr: List[Any], n: int, i: int):
        """최대 힙 속성 유지"""
        largest = i
        left = 2 * i + 1
        right = 2 * i + 2
        
        # 왼쪽 자식이 루트보다 크면
        if left < n and not self.compare(arr[left], arr[largest]):
            largest = left
        
        # 오른쪽 자식이 지금까지의 최댓값보다 크면
        if right < n and not self.compare(arr[right], arr[largest]):
            largest = right
        
        # 최댓값이 루트가 아니면
        if largest != i:
            self.swap(arr, i, largest)
            
            # 재귀적으로 힙 속성 복원
            self._heapify(arr, n, largest)


# =============================================================================
# 3. 특수 정렬 알고리즘
# =============================================================================

class CountingSort:
    """계수 정렬 - 정수 배열에 특화된 선형 시간 정렬"""
    
    def __init__(self):
        self.name = "Counting Sort"
    
    def sort(self, arr: List[int], max_val: Optional[int] = None) -> List[int]:
        """계수 정렬 구현"""
        if not arr:
            return []
        
        if max_val is None:
            max_val = max(arr)
        
        min_val = min(arr)
        range_val = max_val - min_val + 1
        
        # 계수 배열 초기화
        count = [0] * range_val
        
        # 각 원소의 개수 계산
        for num in arr:
            count[num - min_val] += 1
        
        # 누적 합 계산
        for i in range(1, range_val):
            count[i] += count[i - 1]
        
        # 결과 배열 구성
        result = [0] * len(arr)
        for i in range(len(arr) - 1, -1, -1):
            result[count[arr[i] - min_val] - 1] = arr[i]
            count[arr[i] - min_val] -= 1
        
        return result


class RadixSort:
    """기수 정렬 - 자릿수별로 정렬"""
    
    def __init__(self):
        self.name = "Radix Sort"
    
    def sort(self, arr: List[int]) -> List[int]:
        """기수 정렬 구현"""
        if not arr:
            return []
        
        max_val = max(arr)
        exp = 1
        
        result = arr.copy()
        
        # 각 자릿수에 대해 계수 정렬 수행
        while max_val // exp > 0:
            result = self._counting_sort_by_digit(result, exp)
            exp *= 10
        
        return result
    
    def _counting_sort_by_digit(self, arr: List[int], exp: int) -> List[int]:
        """특정 자릿수에 대한 계수 정렬"""
        n = len(arr)
        result = [0] * n
        count = [0] * 10
        
        # 해당 자릿수의 빈도 계산
        for num in arr:
            digit = (num // exp) % 10
            count[digit] += 1
        
        # 누적 합 계산
        for i in range(1, 10):
            count[i] += count[i - 1]
        
        # 결과 배열 구성 (안정 정렬을 위해 뒤에서부터)
        for i in range(n - 1, -1, -1):
            digit = (arr[i] // exp) % 10
            result[count[digit] - 1] = arr[i]
            count[digit] -= 1
        
        return result


class BucketSort:
    """버킷 정렬 - 구간별로 나누어 정렬"""
    
    def __init__(self):
        self.name = "Bucket Sort"
    
    def sort(self, arr: List[float], bucket_count: int = 10) -> List[float]:
        """버킷 정렬 구현 (0-1 범위의 실수)"""
        if not arr:
            return []
        
        # 버킷 초기화
        buckets = [[] for _ in range(bucket_count)]
        
        # 각 원소를 적절한 버킷에 분배
        for num in arr:
            bucket_index = int(num * bucket_count)
            if bucket_index == bucket_count:
                bucket_index -= 1
            buckets[bucket_index].append(num)
        
        # 각 버킷을 개별적으로 정렬
        for bucket in buckets:
            bucket.sort()  # 내장 정렬 사용
        
        # 버킷들을 연결하여 결과 생성
        result = []
        for bucket in buckets:
            result.extend(bucket)
        
        return result


# =============================================================================
# 4. 하이브리드 정렬 알고리즘
# =============================================================================

class TimSort:
    """Tim 정렬 - Python의 내장 정렬 알고리즘 기반"""
    
    def __init__(self):
        self.name = "Tim Sort (Python built-in)"
        self.MIN_MERGE = 32
    
    def sort(self, arr: List[Any]) -> List[Any]:
        """Tim 정렬 구현 (단순화된 버전)"""
        if len(arr) <= 1:
            return arr.copy()
        
        result = arr.copy()
        self._tim_sort(result)
        return result
    
    def _tim_sort(self, arr: List[Any]):
        """Tim 정렬 메인 로직"""
        n = len(arr)
        
        # 작은 부분들을 삽입 정렬로 정렬
        for start in range(0, n, self.MIN_MERGE):
            end = min(start + self.MIN_MERGE - 1, n - 1)
            self._insertion_sort(arr, start, end)
        
        # 병합 크기를 2배씩 증가시키며 병합
        size = self.MIN_MERGE
        while size < n:
            for start in range(0, n, size * 2):
                mid = start + size - 1
                end = min(start + size * 2 - 1, n - 1)
                
                if mid < end:
                    self._merge(arr, start, mid, end)
            
            size *= 2
    
    def _insertion_sort(self, arr: List[Any], left: int, right: int):
        """부분 배열에 대한 삽입 정렬"""
        for i in range(left + 1, right + 1):
            key = arr[i]
            j = i - 1
            
            while j >= left and arr[j] > key:
                arr[j + 1] = arr[j]
                j -= 1
            
            arr[j + 1] = key
    
    def _merge(self, arr: List[Any], left: int, mid: int, right: int):
        """병합 함수"""
        left_arr = arr[left:mid + 1]
        right_arr = arr[mid + 1:right + 1]
        
        i = j = 0
        k = left
        
        while i < len(left_arr) and j < len(right_arr):
            if left_arr[i] <= right_arr[j]:
                arr[k] = left_arr[i]
                i += 1
            else:
                arr[k] = right_arr[j]
                j += 1
            k += 1
        
        while i < len(left_arr):
            arr[k] = left_arr[i]
            i += 1
            k += 1
        
        while j < len(right_arr):
            arr[k] = right_arr[j]
            j += 1
            k += 1


# =============================================================================
# 5. 성능 분석 및 벤치마크
# =============================================================================

@dataclass
class BenchmarkResult:
    """벤치마크 결과"""
    algorithm: str
    data_size: int
    execution_time: float
    comparisons: int
    swaps: int
    memory_usage: str


class SortingBenchmark:
    """정렬 알고리즘 벤치마크"""
    
    def __init__(self):
        self.algorithms = [
            BubbleSort(),
            SelectionSort(),
            InsertionSort(),
            MergeSort(),
            QuickSort(),
            HeapSort()
        ]
        self.special_algorithms = {
            'counting': CountingSort(),
            'radix': RadixSort(),
            'bucket': BucketSort(),
            'timsort': TimSort()
        }
    
    def generate_test_data(self, size: int, data_type: str = 'random') -> List[int]:
        """테스트 데이터 생성"""
        if data_type == 'random':
            return [random.randint(1, 1000) for _ in range(size)]
        elif data_type == 'sorted':
            return list(range(1, size + 1))
        elif data_type == 'reverse':
            return list(range(size, 0, -1))
        elif data_type == 'nearly_sorted':
            arr = list(range(1, size + 1))
            # 10% 정도의 원소를 무작위로 섞음
            for _ in range(size // 10):
                i, j = random.randint(0, size-1), random.randint(0, size-1)
                arr[i], arr[j] = arr[j], arr[i]
            return arr
        elif data_type == 'duplicates':
            return [random.randint(1, size // 10) for _ in range(size)]
        else:
            return [random.randint(1, 1000) for _ in range(size)]
    
    def benchmark_algorithm(self, algorithm: SortingAlgorithm, data: List[int]) -> BenchmarkResult:
        """단일 알고리즘 벤치마크"""
        start_time = time.time()
        sorted_data = algorithm.sort(data)
        execution_time = time.time() - start_time
        
        stats = algorithm.get_stats()
        
        return BenchmarkResult(
            algorithm=algorithm.name,
            data_size=len(data),
            execution_time=execution_time,
            comparisons=stats['comparisons'],
            swaps=stats['swaps'],
            memory_usage="O(n)" if algorithm.name in ["Merge Sort"] else "O(1)"
        )
    
    def run_comprehensive_benchmark(self, sizes: List[int] = None, data_types: List[str] = None):
        """종합 벤치마크 실행"""
        if sizes is None:
            sizes = [100, 500, 1000, 2000]
        
        if data_types is None:
            data_types = ['random', 'sorted', 'reverse', 'nearly_sorted']
        
        results = []
        
        print("정렬 알고리즘 성능 벤치마크")
        print("=" * 80)
        
        for data_type in data_types:
            print(f"\n데이터 타입: {data_type}")
            print("-" * 50)
            
            for size in sizes:
                print(f"\n데이터 크기: {size:,}")
                data = self.generate_test_data(size, data_type)
                
                # 일반 정렬 알고리즘 테스트
                for algorithm in self.algorithms:
                    if size > 1000 and algorithm.name in ["Bubble Sort", "Selection Sort"]:
                        continue  # 큰 데이터에서는 O(n²) 알고리즘 건너뛰기
                    
                    result = self.benchmark_algorithm(algorithm, data)
                    results.append(result)
                    
                    print(f"  {algorithm.name:15}: {result.execution_time:.4f}s, "
                          f"비교: {result.comparisons:,}, 교환: {result.swaps:,}")
                
                # Python 내장 정렬
                start_time = time.time()
                sorted(data)
                builtin_time = time.time() - start_time
                print(f"  {'Python sorted':15}: {builtin_time:.4f}s")
        
        return results
    
    def compare_time_complexity(self):
        """시간 복잡도 시각적 비교"""
        sizes = [100, 200, 500, 1000, 2000]
        algorithms_to_test = [BubbleSort(), InsertionSort(), MergeSort(), QuickSort()]
        
        results = {algo.name: [] for algo in algorithms_to_test}
        
        for size in sizes:
            data = self.generate_test_data(size, 'random')
            
            for algorithm in algorithms_to_test:
                if size > 1000 and algorithm.name in ["Bubble Sort"]:
                    results[algorithm.name].append(None)
                    continue
                
                start_time = time.time()
                algorithm.sort(data)
                execution_time = time.time() - start_time
                results[algorithm.name].append(execution_time)
        
        # 결과 출력
        print("\n시간 복잡도 비교")
        print("=" * 60)
        print(f"{'크기':>8} {'Bubble':>10} {'Insertion':>12} {'Merge':>10} {'Quick':>10}")
        print("-" * 60)
        
        for i, size in enumerate(sizes):
            row = f"{size:>8}"
            for algo_name in results:
                time_val = results[algo_name][i]
                if time_val is not None:
                    row += f"{time_val:>10.4f}"
                else:
                    row += f"{'---':>10}"
            print(row)


# =============================================================================
# 6. 실무 활용 예제
# =============================================================================

@dataclass
class Student:
    """학생 정보"""
    name: str
    score: int
    age: int
    
    def __str__(self):
        return f"{self.name}({self.score}점, {self.age}세)"


@dataclass
class Product:
    """상품 정보"""
    name: str
    price: float
    rating: float
    sales: int
    
    def __str__(self):
        return f"{self.name}: ${self.price:.2f}, ★{self.rating}, 판매량:{self.sales}"


class PracticalSortingExamples:
    """실무 정렬 활용 예제"""
    
    @staticmethod
    def sort_students_multi_criteria():
        """다중 조건 학생 정렬"""
        students = [
            Student("김철수", 85, 20),
            Student("이영희", 92, 19),
            Student("박민수", 78, 21),
            Student("정수진", 92, 20),
            Student("최준호", 85, 19)
        ]
        
        print("다중 조건 정렬 예제 - 학생 정보")
        print("=" * 50)
        
        print("원본 데이터:")
        for student in students:
            print(f"  {student}")
        
        # 1. 점수 내림차순
        by_score = sorted(students, key=lambda s: s.score, reverse=True)
        print("\n점수 내림차순:")
        for student in by_score:
            print(f"  {student}")
        
        # 2. 점수 내림차순, 같으면 나이 오름차순
        by_score_age = sorted(students, key=lambda s: (-s.score, s.age))
        print("\n점수 내림차순, 나이 오름차순:")
        for student in by_score_age:
            print(f"  {student}")
        
        # 3. 이름 알파벳 순
        by_name = sorted(students, key=lambda s: s.name)
        print("\n이름 알파벳 순:")
        for student in by_name:
            print(f"  {student}")
    
    @staticmethod
    def sort_products_by_preference():
        """상품 선호도별 정렬"""
        products = [
            Product("노트북A", 1200.00, 4.5, 150),
            Product("노트북B", 800.00, 4.2, 300),
            Product("노트북C", 1500.00, 4.8, 80),
            Product("노트북D", 600.00, 3.9, 200),
            Product("노트북E", 1000.00, 4.6, 120)
        ]
        
        print("\n상품 정렬 예제")
        print("=" * 50)
        
        print("원본 상품 목록:")
        for product in products:
            print(f"  {product}")
        
        # 가격 낮은 순
        by_price = sorted(products, key=lambda p: p.price)
        print("\n가격 낮은 순:")
        for product in by_price:
            print(f"  {product}")
        
        # 평점 높은 순
        by_rating = sorted(products, key=lambda p: p.rating, reverse=True)
        print("\n평점 높은 순:")
        for product in by_rating:
            print(f"  {product}")
        
        # 판매량 많은 순
        by_sales = sorted(products, key=lambda p: p.sales, reverse=True)
        print("\n판매량 많은 순:")
        for product in by_sales:
            print(f"  {product}")
        
        # 복합 점수 (평점 * 0.4 + 정규화된 판매량 * 0.6)
        max_sales = max(p.sales for p in products)
        by_composite = sorted(products, 
                            key=lambda p: p.rating * 0.4 + (p.sales / max_sales) * 0.6 * 5,
                            reverse=True)
        print("\n복합 점수 순 (평점 40% + 판매량 60%):")
        for product in by_composite:
            composite_score = product.rating * 0.4 + (product.sales / max_sales) * 0.6 * 5
            print(f"  {product} (점수: {composite_score:.2f})")
    
    @staticmethod
    def external_merge_sort_simulation():
        """외부 정렬 시뮬레이션 (큰 파일 정렬)"""
        print("\n외부 정렬 시뮬레이션")
        print("=" * 50)
        
        # 큰 데이터 시뮬레이션
        large_data = [random.randint(1, 10000) for _ in range(1000)]
        chunk_size = 100
        
        print(f"큰 데이터 크기: {len(large_data):,}")
        print(f"청크 크기: {chunk_size}")
        
        # 1. 데이터를 청크로 나누어 정렬
        sorted_chunks = []
        for i in range(0, len(large_data), chunk_size):
            chunk = large_data[i:i + chunk_size]
            sorted_chunk = sorted(chunk)
            sorted_chunks.append(sorted_chunk)
            print(f"청크 {len(sorted_chunks)} 정렬 완료 (크기: {len(sorted_chunk)})")
        
        # 2. 정렬된 청크들을 병합
        print(f"\n{len(sorted_chunks)}개 청크를 병합 중...")
        result = []
        
        # 각 청크의 현재 인덱스
        indices = [0] * len(sorted_chunks)
        
        while any(idx < len(chunk) for idx, chunk in zip(indices, sorted_chunks)):
            # 각 청크의 현재 최솟값 중에서 전체 최솟값 찾기
            min_val = float('inf')
            min_chunk_idx = -1
            
            for i, (chunk, idx) in enumerate(zip(sorted_chunks, indices)):
                if idx < len(chunk) and chunk[idx] < min_val:
                    min_val = chunk[idx]
                    min_chunk_idx = i
            
            # 최솟값을 결과에 추가하고 해당 청크의 인덱스 증가
            if min_chunk_idx != -1:
                result.append(min_val)
                indices[min_chunk_idx] += 1
        
        print(f"병합 완료! 결과 크기: {len(result):,}")
        print(f"정렬 확인: {result == sorted(large_data)}")
        print(f"처음 10개: {result[:10]}")
        print(f"마지막 10개: {result[-10:]}")
    
    @staticmethod
    def adaptive_sorting_demo():
        """적응형 정렬 데모"""
        print("\n적응형 정렬 데모")
        print("=" * 50)
        
        def adaptive_sort(arr: List[int]) -> List[int]:
            """데이터 특성에 따른 적응형 정렬"""
            n = len(arr)
            
            if n <= 1:
                return arr.copy()
            elif n <= 50:
                # 작은 배열: 삽입 정렬
                print(f"크기 {n}: 삽입 정렬 사용")
                return InsertionSort().sort(arr)
            elif max(arr) - min(arr) <= n * 2:
                # 범위가 작은 정수: 계수 정렬
                print(f"크기 {n}, 범위 {max(arr) - min(arr)}: 계수 정렬 사용")
                return CountingSort().sort(arr)
            else:
                # 일반적인 경우: 퀵 정렬
                print(f"크기 {n}: 퀵 정렬 사용")
                return QuickSort().sort(arr)
        
        # 다양한 데이터로 테스트
        test_cases = [
            ([3, 1, 4, 1, 5], "작은 배열"),
            (list(range(100, 0, -1)), "큰 배열, 역순"),
            ([1, 1, 2, 2, 3, 3, 4, 4, 5, 5] * 10, "작은 범위 정수"),
            ([random.randint(1, 1000000) for _ in range(500)], "큰 범위 임의 배열")
        ]
        
        for data, description in test_cases:
            print(f"\n{description}:")
            start_time = time.time()
            result = adaptive_sort(data)
            end_time = time.time()
            
            is_sorted = all(result[i] <= result[i+1] for i in range(len(result)-1))
            print(f"  정렬 시간: {end_time - start_time:.4f}초")
            print(f"  정렬 성공: {is_sorted}")


# =============================================================================
# 메인 실행 함수
# =============================================================================

def demonstrate_basic_sorts():
    """기본 정렬 알고리즘 시연"""
    print("기본 정렬 알고리즘 시연")
    print("=" * 60)
    
    test_data = [64, 34, 25, 12, 22, 11, 90]
    print(f"원본 데이터: {test_data}")
    
    algorithms = [BubbleSort(), SelectionSort(), InsertionSort()]
    
    for algorithm in algorithms:
        sorted_data = algorithm.sort(test_data)
        stats = algorithm.get_stats()
        
        print(f"\n{algorithm.name}:")
        print(f"  결과: {sorted_data}")
        print(f"  비교: {stats['comparisons']:3d}회, 교환: {stats['swaps']:3d}회")


def demonstrate_advanced_sorts():
    """고급 정렬 알고리즘 시연"""
    print("\n고급 정렬 알고리즘 시연")
    print("=" * 60)
    
    test_data = [64, 34, 25, 12, 22, 11, 90, 5, 77, 30]
    print(f"원본 데이터: {test_data}")
    
    algorithms = [MergeSort(), QuickSort(), HeapSort()]
    
    for algorithm in algorithms:
        sorted_data = algorithm.sort(test_data)
        stats = algorithm.get_stats()
        
        print(f"\n{algorithm.name}:")
        print(f"  결과: {sorted_data}")
        print(f"  비교: {stats['comparisons']:3d}회, 교환: {stats['swaps']:3d}회")


def demonstrate_special_sorts():
    """특수 정렬 알고리즘 시연"""
    print("\n특수 정렬 알고리즘 시연")
    print("=" * 60)
    
    # 계수 정렬
    int_data = [4, 2, 2, 8, 3, 3, 1]
    counting_sort = CountingSort()
    result = counting_sort.sort(int_data)
    print(f"계수 정렬:")
    print(f"  입력: {int_data}")
    print(f"  결과: {result}")
    
    # 기수 정렬
    large_int_data = [170, 45, 75, 90, 2, 802, 24, 66]
    radix_sort = RadixSort()
    result = radix_sort.sort(large_int_data)
    print(f"\n기수 정렬:")
    print(f"  입력: {large_int_data}")
    print(f"  결과: {result}")
    
    # 버킷 정렬
    float_data = [0.897, 0.565, 0.656, 0.1234, 0.665, 0.3434]
    bucket_sort = BucketSort()
    result = bucket_sort.sort(float_data)
    print(f"\n버킷 정렬:")
    print(f"  입력: {float_data}")
    print(f"  결과: {result}")


def run_performance_analysis():
    """성능 분석 실행"""
    print("\n성능 분석")
    print("=" * 60)
    
    benchmark = SortingBenchmark()
    
    # 작은 데이터셋으로 빠른 벤치마크
    sizes = [100, 500, 1000]
    data_types = ['random', 'sorted']
    
    benchmark.run_comprehensive_benchmark(sizes, data_types)
    
    # 시간 복잡도 비교
    benchmark.compare_time_complexity()


if __name__ == "__main__":
    demonstrate_basic_sorts()
    demonstrate_advanced_sorts()
    demonstrate_special_sorts()
    
    # 실무 활용 예제
    print("\n" + "=" * 60)
    print("실무 활용 예제")
    print("=" * 60)
    
    PracticalSortingExamples.sort_students_multi_criteria()
    PracticalSortingExamples.sort_products_by_preference()
    PracticalSortingExamples.external_merge_sort_simulation()
    PracticalSortingExamples.adaptive_sorting_demo()
    
    # 성능 분석 (시간이 걸릴 수 있으므로 선택적 실행)
    run_analysis = input("\n성능 분석을 실행하시겠습니까? (y/n): ").lower().strip()
    if run_analysis == 'y':
        run_performance_analysis()