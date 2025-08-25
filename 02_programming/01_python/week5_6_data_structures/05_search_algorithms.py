"""
Python Week 5-6: 데이터 구조와 알고리즘 - 탐색 알고리즘

탐색(검색)은 데이터 집합에서 특정 값을 찾는 기본적인 연산입니다.
다양한 탐색 알고리즘의 원리, 구현, 성능 특성과 최적화 기법을 학습합니다.

주요 학습 내용:
1. 선형 탐색 (Linear Search)
2. 이진 탐색 (Binary Search)
3. 보간 탐색 (Interpolation Search)
4. 지수 탐색 (Exponential Search)
5. 해시 테이블 기반 탐색
6. 트리 기반 탐색
7. 고급 탐색 기법 및 최적화
8. 실무 활용 예제
"""

import time
import random
import math
from typing import List, Optional, Any, Callable, Tuple, Dict, Set
from dataclasses import dataclass
from abc import ABC, abstractmethod
from collections import defaultdict
import bisect


# =============================================================================
# 탐색 알고리즘 기본 인터페이스
# =============================================================================

class SearchAlgorithm(ABC):
    """탐색 알고리즘 추상 클래스"""
    
    def __init__(self, name: str):
        self.name = name
        self.comparisons = 0
    
    @abstractmethod
    def search(self, arr: List[Any], target: Any) -> int:
        """탐색 메서드 (-1: 찾지 못함, 그 외: 인덱스)"""
        pass
    
    def reset_counter(self):
        """비교 횟수 초기화"""
        self.comparisons = 0
    
    def compare(self, a: Any, b: Any) -> int:
        """비교 연산 (카운터 포함)"""
        self.comparisons += 1
        if a < b:
            return -1
        elif a > b:
            return 1
        else:
            return 0
    
    def get_stats(self) -> dict:
        """탐색 통계 반환"""
        return {
            'algorithm': self.name,
            'comparisons': self.comparisons
        }


# =============================================================================
# 1. 선형 탐색 (Linear Search)
# 처음부터 끝까지 순차적으로 탐색
# =============================================================================

class LinearSearch(SearchAlgorithm):
    """선형 탐색"""
    
    def __init__(self):
        super().__init__("Linear Search")
    
    def search(self, arr: List[Any], target: Any) -> int:
        """선형 탐색 구현"""
        self.reset_counter()
        
        for i in range(len(arr)):
            if self.compare(arr[i], target) == 0:
                return i
        
        return -1
    
    def search_all_occurrences(self, arr: List[Any], target: Any) -> List[int]:
        """모든 출현 위치 찾기"""
        self.reset_counter()
        positions = []
        
        for i in range(len(arr)):
            if self.compare(arr[i], target) == 0:
                positions.append(i)
        
        return positions
    
    def search_with_sentinel(self, arr: List[Any], target: Any) -> int:
        """센티넬을 이용한 선형 탐색 (최적화)"""
        self.reset_counter()
        
        if not arr:
            return -1
        
        # 마지막 원소를 백업하고 센티넬 배치
        last = arr[-1]
        arr[-1] = target
        
        i = 0
        while self.compare(arr[i], target) != 0:
            i += 1
        
        # 원래 값 복원
        arr[-1] = last
        
        # 센티넬 위치에서 찾았다면 실제로는 없는 것
        if i == len(arr) - 1 and self.compare(last, target) != 0:
            return -1
        
        return i


class LinearSearchVariants:
    """선형 탐색 변형들"""
    
    @staticmethod
    def jump_search(arr: List[int], target: int) -> int:
        """점프 탐색 (√n 단위로 점프)"""
        n = len(arr)
        step = int(math.sqrt(n))
        prev = 0
        
        # 점프하면서 대략적인 위치 찾기
        while arr[min(step, n) - 1] < target:
            prev = step
            step += int(math.sqrt(n))
            if prev >= n:
                return -1
        
        # 해당 블록에서 선형 탐색
        while arr[prev] < target:
            prev += 1
            if prev == min(step, n):
                return -1
        
        if arr[prev] == target:
            return prev
        
        return -1
    
    @staticmethod
    def fibonacci_search(arr: List[int], target: int) -> int:
        """피보나치 탐색"""
        n = len(arr)
        
        # 피보나치 수열 생성
        fib_m2 = 0  # (m-2)번째 피보나치 수
        fib_m1 = 1  # (m-1)번째 피보나치 수
        fib_m = fib_m2 + fib_m1  # m번째 피보나치 수
        
        # n보다 크거나 같은 가장 작은 피보나치 수 찾기
        while fib_m < n:
            fib_m2 = fib_m1
            fib_m1 = fib_m
            fib_m = fib_m2 + fib_m1
        
        offset = -1
        
        while fib_m > 1:
            # 유효한 인덱스인지 확인
            i = min(offset + fib_m2, n - 1)
            
            if arr[i] < target:
                fib_m = fib_m1
                fib_m1 = fib_m2
                fib_m2 = fib_m - fib_m1
                offset = i
            elif arr[i] > target:
                fib_m = fib_m2
                fib_m1 = fib_m1 - fib_m2
                fib_m2 = fib_m - fib_m1
            else:
                return i
        
        # 마지막 원소 확인
        if fib_m1 and offset + 1 < n and arr[offset + 1] == target:
            return offset + 1
        
        return -1


# =============================================================================
# 2. 이진 탐색 (Binary Search)
# 정렬된 배열에서 중간값과 비교하여 범위를 반으로 줄여가며 탐색
# =============================================================================

class BinarySearch(SearchAlgorithm):
    """이진 탐색"""
    
    def __init__(self):
        super().__init__("Binary Search")
    
    def search(self, arr: List[Any], target: Any) -> int:
        """이진 탐색 구현 (반복문)"""
        self.reset_counter()
        left, right = 0, len(arr) - 1
        
        while left <= right:
            mid = (left + right) // 2
            comparison = self.compare(arr[mid], target)
            
            if comparison == 0:
                return mid
            elif comparison < 0:
                left = mid + 1
            else:
                right = mid - 1
        
        return -1
    
    def search_recursive(self, arr: List[Any], target: Any, left: int = 0, right: int = None) -> int:
        """이진 탐색 구현 (재귀)"""
        if right is None:
            right = len(arr) - 1
            self.reset_counter()
        
        if left > right:
            return -1
        
        mid = (left + right) // 2
        comparison = self.compare(arr[mid], target)
        
        if comparison == 0:
            return mid
        elif comparison < 0:
            return self.search_recursive(arr, target, mid + 1, right)
        else:
            return self.search_recursive(arr, target, left, mid - 1)
    
    def find_first_occurrence(self, arr: List[Any], target: Any) -> int:
        """첫 번째 출현 위치 찾기"""
        self.reset_counter()
        left, right = 0, len(arr) - 1
        result = -1
        
        while left <= right:
            mid = (left + right) // 2
            comparison = self.compare(arr[mid], target)
            
            if comparison == 0:
                result = mid
                right = mid - 1  # 더 왼쪽에서 찾기
            elif comparison < 0:
                left = mid + 1
            else:
                right = mid - 1
        
        return result
    
    def find_last_occurrence(self, arr: List[Any], target: Any) -> int:
        """마지막 출현 위치 찾기"""
        self.reset_counter()
        left, right = 0, len(arr) - 1
        result = -1
        
        while left <= right:
            mid = (left + right) // 2
            comparison = self.compare(arr[mid], target)
            
            if comparison == 0:
                result = mid
                left = mid + 1  # 더 오른쪽에서 찾기
            elif comparison < 0:
                left = mid + 1
            else:
                right = mid - 1
        
        return result
    
    def count_occurrences(self, arr: List[Any], target: Any) -> int:
        """출현 횟수 계산"""
        first = self.find_first_occurrence(arr, target)
        if first == -1:
            return 0
        
        last = self.find_last_occurrence(arr, target)
        return last - first + 1
    
    def find_insertion_point(self, arr: List[Any], target: Any) -> int:
        """삽입 위치 찾기 (lower_bound)"""
        self.reset_counter()
        left, right = 0, len(arr)
        
        while left < right:
            mid = (left + right) // 2
            if self.compare(arr[mid], target) < 0:
                left = mid + 1
            else:
                right = mid
        
        return left


class BinarySearchVariants:
    """이진 탐색 변형들"""
    
    @staticmethod
    def search_in_rotated_array(arr: List[int], target: int) -> int:
        """회전된 정렬 배열에서 탐색"""
        left, right = 0, len(arr) - 1
        
        while left <= right:
            mid = (left + right) // 2
            
            if arr[mid] == target:
                return mid
            
            # 왼쪽 절반이 정렬되어 있는 경우
            if arr[left] <= arr[mid]:
                if arr[left] <= target < arr[mid]:
                    right = mid - 1
                else:
                    left = mid + 1
            # 오른쪽 절반이 정렬되어 있는 경우
            else:
                if arr[mid] < target <= arr[right]:
                    left = mid + 1
                else:
                    right = mid - 1
        
        return -1
    
    @staticmethod
    def find_peak_element(arr: List[int]) -> int:
        """피크 원소 찾기 (인접한 원소보다 큰 원소)"""
        left, right = 0, len(arr) - 1
        
        while left < right:
            mid = (left + right) // 2
            
            if arr[mid] > arr[mid + 1]:
                right = mid
            else:
                left = mid + 1
        
        return left
    
    @staticmethod
    def find_minimum_in_rotated_array(arr: List[int]) -> int:
        """회전된 정렬 배열에서 최솟값 찾기"""
        left, right = 0, len(arr) - 1
        
        while left < right:
            mid = (left + right) // 2
            
            if arr[mid] > arr[right]:
                left = mid + 1
            else:
                right = mid
        
        return left
    
    @staticmethod
    def search_in_2d_matrix(matrix: List[List[int]], target: int) -> bool:
        """2D 정렬 행렬에서 탐색"""
        if not matrix or not matrix[0]:
            return False
        
        m, n = len(matrix), len(matrix[0])
        left, right = 0, m * n - 1
        
        while left <= right:
            mid = (left + right) // 2
            mid_value = matrix[mid // n][mid % n]
            
            if mid_value == target:
                return True
            elif mid_value < target:
                left = mid + 1
            else:
                right = mid - 1
        
        return False


# =============================================================================
# 3. 보간 탐색 (Interpolation Search)
# 균등하게 분포된 데이터에서 값의 위치를 추정하여 탐색
# =============================================================================

class InterpolationSearch(SearchAlgorithm):
    """보간 탐색"""
    
    def __init__(self):
        super().__init__("Interpolation Search")
    
    def search(self, arr: List[int], target: int) -> int:
        """보간 탐색 구현 (정수 배열만 지원)"""
        self.reset_counter()
        left, right = 0, len(arr) - 1
        
        while left <= right and target >= arr[left] and target <= arr[right]:
            # 배열의 모든 값이 같은 경우
            if arr[left] == arr[right]:
                self.comparisons += 1
                if arr[left] == target:
                    return left
                break
            
            # 보간 공식으로 위치 추정
            pos = left + int(((target - arr[left]) / (arr[right] - arr[left])) * (right - left))
            
            # 위치가 범위를 벗어나지 않도록 조정
            pos = max(left, min(pos, right))
            
            self.comparisons += 1
            if arr[pos] == target:
                return pos
            elif arr[pos] < target:
                left = pos + 1
            else:
                right = pos - 1
        
        return -1


# =============================================================================
# 4. 지수 탐색 (Exponential Search)
# 무한한 크기의 배열이나 크기를 모르는 배열에서 탐색
# =============================================================================

class ExponentialSearch(SearchAlgorithm):
    """지수 탐색"""
    
    def __init__(self):
        super().__init__("Exponential Search")
    
    def search(self, arr: List[Any], target: Any) -> int:
        """지수 탐색 구현"""
        self.reset_counter()
        
        if not arr:
            return -1
        
        # 첫 번째 원소 확인
        if self.compare(arr[0], target) == 0:
            return 0
        
        # 2의 거듭제곱으로 범위 확장
        bound = 1
        while bound < len(arr) and self.compare(arr[bound], target) < 0:
            bound *= 2
        
        # 찾은 범위에서 이진 탐색 수행
        return self._binary_search_range(arr, target, bound // 2, min(bound, len(arr) - 1))
    
    def _binary_search_range(self, arr: List[Any], target: Any, left: int, right: int) -> int:
        """특정 범위에서 이진 탐색"""
        while left <= right:
            mid = (left + right) // 2
            comparison = self.compare(arr[mid], target)
            
            if comparison == 0:
                return mid
            elif comparison < 0:
                left = mid + 1
            else:
                right = mid - 1
        
        return -1


# =============================================================================
# 5. 해시 테이블 기반 탐색
# =============================================================================

class HashTable:
    """해시 테이블 구현"""
    
    def __init__(self, capacity: int = 10):
        self.capacity = capacity
        self.size = 0
        self.buckets = [[] for _ in range(capacity)]
    
    def _hash(self, key: Any) -> int:
        """해시 함수"""
        return hash(key) % self.capacity
    
    def insert(self, key: Any, value: Any):
        """키-값 쌍 삽입"""
        index = self._hash(key)
        bucket = self.buckets[index]
        
        # 기존 키가 있으면 값 업데이트
        for i, (k, v) in enumerate(bucket):
            if k == key:
                bucket[i] = (key, value)
                return
        
        # 새 키 추가
        bucket.append((key, value))
        self.size += 1
        
        # 로드 팩터가 0.75를 초과하면 리해싱
        if self.size > self.capacity * 0.75:
            self._rehash()
    
    def search(self, key: Any) -> Optional[Any]:
        """키로 값 검색"""
        index = self._hash(key)
        bucket = self.buckets[index]
        
        for k, v in bucket:
            if k == key:
                return v
        
        return None
    
    def delete(self, key: Any) -> bool:
        """키 삭제"""
        index = self._hash(key)
        bucket = self.buckets[index]
        
        for i, (k, v) in enumerate(bucket):
            if k == key:
                del bucket[i]
                self.size -= 1
                return True
        
        return False
    
    def _rehash(self):
        """해시 테이블 크기 확장"""
        old_buckets = self.buckets
        self.capacity *= 2
        self.size = 0
        self.buckets = [[] for _ in range(self.capacity)]
        
        for bucket in old_buckets:
            for key, value in bucket:
                self.insert(key, value)
    
    def get_load_factor(self) -> float:
        """로드 팩터 반환"""
        return self.size / self.capacity if self.capacity > 0 else 0
    
    def display_statistics(self):
        """해시 테이블 통계 출력"""
        non_empty_buckets = sum(1 for bucket in self.buckets if bucket)
        max_bucket_size = max(len(bucket) for bucket in self.buckets) if self.buckets else 0
        avg_bucket_size = self.size / non_empty_buckets if non_empty_buckets > 0 else 0
        
        print(f"해시 테이블 통계:")
        print(f"  전체 용량: {self.capacity}")
        print(f"  저장된 항목: {self.size}")
        print(f"  로드 팩터: {self.get_load_factor():.2f}")
        print(f"  사용된 버킷: {non_empty_buckets}/{self.capacity}")
        print(f"  최대 버킷 크기: {max_bucket_size}")
        print(f"  평균 버킷 크기: {avg_bucket_size:.2f}")


# =============================================================================
# 6. 트리 기반 탐색
# =============================================================================

class BinarySearchTree:
    """이진 탐색 트리"""
    
    class Node:
        def __init__(self, key: Any, value: Any = None):
            self.key = key
            self.value = value if value is not None else key
            self.left = None
            self.right = None
    
    def __init__(self):
        self.root = None
        self.size = 0
    
    def insert(self, key: Any, value: Any = None):
        """키-값 쌍 삽입"""
        self.root = self._insert_recursive(self.root, key, value)
        self.size += 1
    
    def _insert_recursive(self, node: Optional['Node'], key: Any, value: Any):
        if not node:
            return self.Node(key, value)
        
        if key < node.key:
            node.left = self._insert_recursive(node.left, key, value)
        elif key > node.key:
            node.right = self._insert_recursive(node.right, key, value)
        else:
            node.value = value if value is not None else key
        
        return node
    
    def search(self, key: Any) -> Optional[Any]:
        """키로 값 검색"""
        node = self._search_recursive(self.root, key)
        return node.value if node else None
    
    def _search_recursive(self, node: Optional['Node'], key: Any) -> Optional['Node']:
        if not node or key == node.key:
            return node
        
        if key < node.key:
            return self._search_recursive(node.left, key)
        else:
            return self._search_recursive(node.right, key)
    
    def find_min(self) -> Optional[Any]:
        """최솟값 찾기"""
        if not self.root:
            return None
        
        current = self.root
        while current.left:
            current = current.left
        
        return current.key
    
    def find_max(self) -> Optional[Any]:
        """최댓값 찾기"""
        if not self.root:
            return None
        
        current = self.root
        while current.right:
            current = current.right
        
        return current.key
    
    def find_predecessor(self, key: Any) -> Optional[Any]:
        """전임자 찾기"""
        predecessor = None
        current = self.root
        
        while current:
            if key > current.key:
                predecessor = current.key
                current = current.right
            else:
                current = current.left
        
        return predecessor
    
    def find_successor(self, key: Any) -> Optional[Any]:
        """후임자 찾기"""
        successor = None
        current = self.root
        
        while current:
            if key < current.key:
                successor = current.key
                current = current.left
            else:
                current = current.right
        
        return successor
    
    def range_search(self, min_key: Any, max_key: Any) -> List[Any]:
        """범위 탐색"""
        result = []
        self._range_search_recursive(self.root, min_key, max_key, result)
        return result
    
    def _range_search_recursive(self, node: Optional['Node'], min_key: Any, max_key: Any, result: List[Any]):
        if not node:
            return
        
        if min_key <= node.key <= max_key:
            result.append(node.key)
        
        if node.key > min_key:
            self._range_search_recursive(node.left, min_key, max_key, result)
        
        if node.key < max_key:
            self._range_search_recursive(node.right, min_key, max_key, result)


# =============================================================================
# 7. 고급 탐색 기법
# =============================================================================

class AdvancedSearchTechniques:
    """고급 탐색 기법들"""
    
    @staticmethod
    def ternary_search(arr: List[float], target: float) -> int:
        """삼진 탐색 (단봉 함수에서 최댓값 찾기)"""
        left, right = 0, len(arr) - 1
        
        while right - left > 2:
            mid1 = left + (right - left) // 3
            mid2 = right - (right - left) // 3
            
            if arr[mid1] < arr[mid2]:
                left = mid1
            else:
                right = mid2
        
        # 남은 구간에서 최댓값 찾기
        max_idx = left
        for i in range(left + 1, right + 1):
            if arr[i] > arr[max_idx]:
                max_idx = i
        
        return max_idx
    
    @staticmethod
    def golden_section_search(func: Callable[[float], float], left: float, right: float, tolerance: float = 1e-5) -> float:
        """황금비 탐색 (단봉 함수의 최댓값 찾기)"""
        phi = (1 + math.sqrt(5)) / 2  # 황금비
        resphi = 2 - phi
        
        # 초기 점들 설정
        x1 = left + resphi * (right - left)
        x2 = right - resphi * (right - left)
        f1, f2 = func(x1), func(x2)
        
        while abs(right - left) > tolerance:
            if f1 > f2:
                right = x2
                x2 = x1
                f2 = f1
                x1 = left + resphi * (right - left)
                f1 = func(x1)
            else:
                left = x1
                x1 = x2
                f1 = f2
                x2 = right - resphi * (right - left)
                f2 = func(x2)
        
        return (left + right) / 2
    
    @staticmethod
    def boyer_moore_search(text: str, pattern: str) -> List[int]:
        """Boyer-Moore 문자열 탐색"""
        def build_bad_char_table(pattern: str) -> Dict[str, int]:
            """나쁜 문자 테이블 구성"""
            table = {}
            for i in range(len(pattern)):
                table[pattern[i]] = i
            return table
        
        if len(pattern) > len(text):
            return []
        
        bad_char = build_bad_char_table(pattern)
        matches = []
        shift = 0
        
        while shift <= len(text) - len(pattern):
            j = len(pattern) - 1
            
            # 뒤에서부터 비교
            while j >= 0 and pattern[j] == text[shift + j]:
                j -= 1
            
            if j < 0:
                # 패턴 발견
                matches.append(shift)
                shift += len(pattern) - bad_char.get(text[shift + len(pattern)], -1) - 1 if shift + len(pattern) < len(text) else 1
            else:
                # 불일치 발생
                shift += max(1, j - bad_char.get(text[shift + j], -1))
        
        return matches
    
    @staticmethod
    def kmp_search(text: str, pattern: str) -> List[int]:
        """KMP 문자열 탐색"""
        def build_failure_function(pattern: str) -> List[int]:
            """실패 함수 구성"""
            m = len(pattern)
            failure = [0] * m
            j = 0
            
            for i in range(1, m):
                while j > 0 and pattern[i] != pattern[j]:
                    j = failure[j - 1]
                
                if pattern[i] == pattern[j]:
                    j += 1
                
                failure[i] = j
            
            return failure
        
        if len(pattern) > len(text):
            return []
        
        failure = build_failure_function(pattern)
        matches = []
        j = 0
        
        for i in range(len(text)):
            while j > 0 and text[i] != pattern[j]:
                j = failure[j - 1]
            
            if text[i] == pattern[j]:
                j += 1
            
            if j == len(pattern):
                matches.append(i - len(pattern) + 1)
                j = failure[j - 1]
        
        return matches


# =============================================================================
# 8. 성능 분석 및 벤치마크
# =============================================================================

@dataclass
class SearchBenchmarkResult:
    """탐색 벤치마크 결과"""
    algorithm: str
    data_size: int
    target_found: bool
    execution_time: float
    comparisons: int


class SearchBenchmark:
    """탐색 알고리즘 벤치마크"""
    
    def __init__(self):
        self.algorithms = [
            LinearSearch(),
            BinarySearch(),
            InterpolationSearch(),
            ExponentialSearch()
        ]
    
    def generate_test_data(self, size: int, data_type: str = 'sorted') -> List[int]:
        """테스트 데이터 생성"""
        if data_type == 'sorted':
            return list(range(1, size + 1))
        elif data_type == 'random_sorted':
            data = [random.randint(1, size * 2) for _ in range(size)]
            return sorted(data)
        elif data_type == 'uniform':
            return [i * 10 for i in range(1, size + 1)]
        else:
            return list(range(1, size + 1))
    
    def benchmark_algorithm(self, algorithm: SearchAlgorithm, data: List[int], target: int) -> SearchBenchmarkResult:
        """단일 알고리즘 벤치마크"""
        start_time = time.time()
        result = algorithm.search(data, target)
        execution_time = time.time() - start_time
        
        stats = algorithm.get_stats()
        
        return SearchBenchmarkResult(
            algorithm=algorithm.name,
            data_size=len(data),
            target_found=result != -1,
            execution_time=execution_time,
            comparisons=stats['comparisons']
        )
    
    def run_comprehensive_benchmark(self, sizes: List[int] = None):
        """종합 벤치마크 실행"""
        if sizes is None:
            sizes = [1000, 5000, 10000, 50000]
        
        print("탐색 알고리즘 성능 벤치마크")
        print("=" * 80)
        
        for size in sizes:
            print(f"\n데이터 크기: {size:,}")
            print("-" * 50)
            
            # 정렬된 데이터 생성
            data = self.generate_test_data(size, 'sorted')
            
            # 존재하는 타겟과 존재하지 않는 타겟 테스트
            targets = [
                (data[size // 4], "25% 위치"),
                (data[size // 2], "50% 위치"),
                (data[3 * size // 4], "75% 위치"),
                (size + 100, "존재하지 않음")
            ]
            
            for target, desc in targets:
                print(f"\n타겟: {target} ({desc})")
                
                for algorithm in self.algorithms:
                    # 보간 탐색은 정수 배열만 지원
                    if algorithm.name == "Interpolation Search" and not all(isinstance(x, int) for x in data):
                        continue
                    
                    result = self.benchmark_algorithm(algorithm, data, target)
                    
                    print(f"  {algorithm.name:20}: {result.execution_time:.6f}s, "
                          f"비교: {result.comparisons:4d}회, "
                          f"발견: {'예' if result.target_found else '아니오'}")
    
    def compare_best_worst_case(self):
        """최선/최악의 경우 비교"""
        print("\n최선/최악 케이스 비교")
        print("=" * 60)
        
        size = 10000
        data = list(range(1, size + 1))
        
        test_cases = [
            (1, "첫 번째 원소 (최선)"),
            (size, "마지막 원소 (최악)"),
            (size // 2, "중간 원소"),
            (size + 1, "존재하지 않음")
        ]
        
        algorithms = [LinearSearch(), BinarySearch()]
        
        for target, desc in test_cases:
            print(f"\n타겟: {target} ({desc})")
            
            for algorithm in algorithms:
                result = self.benchmark_algorithm(algorithm, data, target)
                print(f"  {algorithm.name:15}: 비교 {result.comparisons:4d}회")


# =============================================================================
# 9. 실무 활용 예제
# =============================================================================

@dataclass
class Employee:
    """직원 정보"""
    id: int
    name: str
    department: str
    salary: int
    
    def __str__(self):
        return f"{self.name} (ID: {self.id}, {self.department}, ${self.salary:,})"


class EmployeeDatabase:
    """직원 데이터베이스 (다양한 탐색 기법 활용)"""
    
    def __init__(self):
        self.employees: List[Employee] = []
        self.id_hash = HashTable()
        self.name_index = BinarySearchTree()
        self.salary_sorted: List[Employee] = []
    
    def add_employee(self, employee: Employee):
        """직원 추가"""
        self.employees.append(employee)
        self.id_hash.insert(employee.id, employee)
        self.name_index.insert(employee.name, employee)
        
        # 급여 순 정렬 배열 업데이트
        self.salary_sorted = sorted(self.employees, key=lambda e: e.salary)
    
    def find_by_id(self, emp_id: int) -> Optional[Employee]:
        """ID로 직원 찾기 (해시 테이블 사용 - O(1))"""
        return self.id_hash.search(emp_id)
    
    def find_by_name(self, name: str) -> Optional[Employee]:
        """이름으로 직원 찾기 (BST 사용 - O(log n))"""
        return self.name_index.search(name)
    
    def find_by_salary_range(self, min_salary: int, max_salary: int) -> List[Employee]:
        """급여 범위로 직원 찾기 (이진 탐색 사용)"""
        # 최소 급여 이상인 첫 번째 위치 찾기
        left_idx = self._find_salary_bound(min_salary, True)
        # 최대 급여 이하인 마지막 위치 찾기
        right_idx = self._find_salary_bound(max_salary, False)
        
        if left_idx == -1 or right_idx == -1 or left_idx > right_idx:
            return []
        
        return self.salary_sorted[left_idx:right_idx + 1]
    
    def _find_salary_bound(self, target_salary: int, is_lower_bound: bool) -> int:
        """급여 경계 찾기"""
        left, right = 0, len(self.salary_sorted) - 1
        result = -1
        
        while left <= right:
            mid = (left + right) // 2
            
            if is_lower_bound:
                if self.salary_sorted[mid].salary >= target_salary:
                    result = mid
                    right = mid - 1
                else:
                    left = mid + 1
            else:
                if self.salary_sorted[mid].salary <= target_salary:
                    result = mid
                    left = mid + 1
                else:
                    right = mid - 1
        
        return result
    
    def find_by_department(self, department: str) -> List[Employee]:
        """부서로 직원 찾기 (선형 탐색)"""
        return [emp for emp in self.employees if emp.department == department]
    
    def get_top_earners(self, n: int) -> List[Employee]:
        """상위 n명의 고소득자"""
        return self.salary_sorted[-n:] if n <= len(self.salary_sorted) else self.salary_sorted[:]
    
    def display_statistics(self):
        """데이터베이스 통계"""
        print(f"총 직원 수: {len(self.employees)}")
        print(f"부서별 직원 수:")
        
        dept_count = defaultdict(int)
        for emp in self.employees:
            dept_count[emp.department] += 1
        
        for dept, count in sorted(dept_count.items()):
            print(f"  {dept}: {count}명")
        
        if self.salary_sorted:
            print(f"급여 범위: ${self.salary_sorted[0].salary:,} ~ ${self.salary_sorted[-1].salary:,}")
        
        print("\n해시 테이블 통계:")
        self.id_hash.display_statistics()


class AutoCompleteSystem:
    """자동완성 시스템 (트라이 구조 활용)"""
    
    class TrieNode:
        def __init__(self):
            self.children = {}
            self.is_end_of_word = False
            self.frequency = 0
    
    def __init__(self):
        self.root = self.TrieNode()
    
    def insert(self, word: str, frequency: int = 1):
        """단어 삽입"""
        current = self.root
        
        for char in word.lower():
            if char not in current.children:
                current.children[char] = self.TrieNode()
            current = current.children[char]
        
        current.is_end_of_word = True
        current.frequency = frequency
    
    def search(self, word: str) -> bool:
        """단어 존재 여부 확인"""
        current = self.root
        
        for char in word.lower():
            if char not in current.children:
                return False
            current = current.children[char]
        
        return current.is_end_of_word
    
    def get_suggestions(self, prefix: str, max_suggestions: int = 5) -> List[Tuple[str, int]]:
        """접두사 기반 제안"""
        current = self.root
        
        # 접두사까지 탐색
        for char in prefix.lower():
            if char not in current.children:
                return []
            current = current.children[char]
        
        # 접두사 이후의 모든 단어 수집
        suggestions = []
        self._collect_words(current, prefix.lower(), suggestions)
        
        # 빈도순으로 정렬하여 상위 제안 반환
        suggestions.sort(key=lambda x: x[1], reverse=True)
        return suggestions[:max_suggestions]
    
    def _collect_words(self, node: 'TrieNode', current_word: str, suggestions: List[Tuple[str, int]]):
        """현재 노드부터 모든 단어 수집"""
        if node.is_end_of_word:
            suggestions.append((current_word, node.frequency))
        
        for char, child_node in node.children.items():
            self._collect_words(child_node, current_word + char, suggestions)


# =============================================================================
# 메인 실행 함수들
# =============================================================================

def demonstrate_linear_searches():
    """선형 탐색 시연"""
    print("선형 탐색 알고리즘 시연")
    print("=" * 60)
    
    test_data = [3, 7, 2, 9, 1, 5, 8, 4, 6]
    print(f"테스트 데이터: {test_data}")
    
    linear_search = LinearSearch()
    
    # 기본 선형 탐색
    target = 5
    result = linear_search.search(test_data, target)
    stats = linear_search.get_stats()
    print(f"\n기본 선형 탐색 (타겟: {target}):")
    print(f"  결과: 인덱스 {result}, 비교 횟수: {stats['comparisons']}")
    
    # 모든 출현 위치 찾기
    dup_data = [1, 3, 5, 3, 7, 3, 9]
    target = 3
    positions = linear_search.search_all_occurrences(dup_data, target)
    print(f"\n모든 출현 위치 찾기 (데이터: {dup_data}, 타겟: {target}):")
    print(f"  위치들: {positions}")
    
    # 점프 탐색
    sorted_data = list(range(1, 21))
    target = 15
    result = LinearSearchVariants.jump_search(sorted_data, target)
    print(f"\n점프 탐색 (정렬된 데이터, 타겟: {target}):")
    print(f"  결과: 인덱스 {result}")


def demonstrate_binary_searches():
    """이진 탐색 시연"""
    print("\n이진 탐색 알고리즘 시연")
    print("=" * 60)
    
    sorted_data = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19]
    print(f"정렬된 데이터: {sorted_data}")
    
    binary_search = BinarySearch()
    
    # 기본 이진 탐색
    target = 11
    result = binary_search.search(sorted_data, target)
    stats = binary_search.get_stats()
    print(f"\n기본 이진 탐색 (타겟: {target}):")
    print(f"  결과: 인덱스 {result}, 비교 횟수: {stats['comparisons']}")
    
    # 중복값이 있는 배열에서 첫 번째/마지막 출현 위치
    dup_sorted = [1, 2, 2, 2, 3, 4, 4, 5]
    target = 2
    first = binary_search.find_first_occurrence(dup_sorted, target)
    last = binary_search.find_last_occurrence(dup_sorted, target)
    count = binary_search.count_occurrences(dup_sorted, target)
    
    print(f"\n중복값 처리 (데이터: {dup_sorted}, 타겟: {target}):")
    print(f"  첫 번째 위치: {first}")
    print(f"  마지막 위치: {last}")
    print(f"  출현 횟수: {count}")
    
    # 이진 탐색 변형들
    print(f"\n이진 탐색 변형들:")
    
    # 회전된 배열
    rotated = [4, 5, 6, 7, 0, 1, 2]
    target = 0
    result = BinarySearchVariants.search_in_rotated_array(rotated, target)
    print(f"  회전된 배열 탐색 ({rotated}, 타겟: {target}): 인덱스 {result}")
    
    # 피크 원소
    peak_array = [1, 3, 8, 12, 4, 2]
    peak_idx = BinarySearchVariants.find_peak_element(peak_array)
    print(f"  피크 원소 찾기 ({peak_array}): 인덱스 {peak_idx}, 값 {peak_array[peak_idx]}")


def demonstrate_advanced_searches():
    """고급 탐색 기법 시연"""
    print("\n고급 탐색 기법 시연")
    print("=" * 60)
    
    # 보간 탐색
    uniform_data = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    interpolation_search = InterpolationSearch()
    target = 70
    result = interpolation_search.search(uniform_data, target)
    stats = interpolation_search.get_stats()
    print(f"보간 탐색 (균등 분포 데이터: {uniform_data}):")
    print(f"  타겟 {target}: 인덱스 {result}, 비교 횟수: {stats['comparisons']}")
    
    # 지수 탐색
    large_sorted = list(range(1, 1001))
    exponential_search = ExponentialSearch()
    target = 512
    result = exponential_search.search(large_sorted, target)
    stats = exponential_search.get_stats()
    print(f"\n지수 탐색 (큰 정렬 배열, 타겟: {target}):")
    print(f"  결과: 인덱스 {result}, 비교 횟수: {stats['comparisons']}")
    
    # 문자열 탐색
    text = "ABABDABACDABABCABCABCABCABC"
    pattern = "ABABCAB"
    
    kmp_matches = AdvancedSearchTechniques.kmp_search(text, pattern)
    bm_matches = AdvancedSearchTechniques.boyer_moore_search(text, pattern)
    
    print(f"\n문자열 탐색:")
    print(f"  텍스트: {text}")
    print(f"  패턴: {pattern}")
    print(f"  KMP 결과: {kmp_matches}")
    print(f"  Boyer-Moore 결과: {bm_matches}")


def demonstrate_hash_table():
    """해시 테이블 시연"""
    print("\n해시 테이블 시연")
    print("=" * 60)
    
    hash_table = HashTable(10)
    
    # 데이터 삽입
    data = [("apple", 5), ("banana", 3), ("orange", 8), ("grape", 2), ("kiwi", 7)]
    
    for key, value in data:
        hash_table.insert(key, value)
    
    print("데이터 삽입 후:")
    hash_table.display_statistics()
    
    # 검색
    print(f"\n검색 결과:")
    for key, _ in data:
        result = hash_table.search(key)
        print(f"  '{key}': {result}")
    
    # 존재하지 않는 키 검색
    result = hash_table.search("mango")
    print(f"  'mango': {result}")


def demonstrate_employee_database():
    """직원 데이터베이스 시연"""
    print("\n직원 데이터베이스 시연")
    print("=" * 60)
    
    db = EmployeeDatabase()
    
    # 직원 데이터 생성
    employees = [
        Employee(1001, "김철수", "개발", 75000),
        Employee(1002, "이영희", "마케팅", 65000),
        Employee(1003, "박민수", "개발", 80000),
        Employee(1004, "정수진", "인사", 70000),
        Employee(1005, "최준호", "개발", 90000),
        Employee(1006, "한미래", "마케팅", 68000),
        Employee(1007, "장보람", "인사", 72000),
    ]
    
    for emp in employees:
        db.add_employee(emp)
    
    print("직원 데이터베이스 생성 완료")
    db.display_statistics()
    
    # 다양한 탐색 시연
    print(f"\nID로 검색 (1003): {db.find_by_id(1003)}")
    print(f"이름으로 검색 ('이영희'): {db.find_by_name('이영희')}")
    
    print(f"\n급여 범위 검색 ($70,000 - $80,000):")
    salary_range = db.find_by_salary_range(70000, 80000)
    for emp in salary_range:
        print(f"  {emp}")
    
    print(f"\n부서별 검색 ('개발'):")
    dev_employees = db.find_by_department('개발')
    for emp in dev_employees:
        print(f"  {emp}")
    
    print(f"\n상위 3명 고소득자:")
    top_earners = db.get_top_earners(3)
    for emp in top_earners:
        print(f"  {emp}")


def demonstrate_autocomplete():
    """자동완성 시스템 시연"""
    print("\n자동완성 시스템 시연")
    print("=" * 60)
    
    autocomplete = AutoCompleteSystem()
    
    # 단어 및 빈도 데이터
    words_data = [
        ("python", 1000), ("programming", 800), ("program", 600),
        ("project", 400), ("problem", 350), ("process", 300),
        ("product", 250), ("progress", 200), ("provide", 150)
    ]
    
    for word, frequency in words_data:
        autocomplete.insert(word, frequency)
    
    # 자동완성 테스트
    test_prefixes = ["pro", "prog", "py", "pr"]
    
    for prefix in test_prefixes:
        suggestions = autocomplete.get_suggestions(prefix)
        print(f"\n'{prefix}' 자동완성 제안:")
        for word, freq in suggestions:
            print(f"  {word} (빈도: {freq})")


def run_search_benchmarks():
    """탐색 성능 벤치마크 실행"""
    print("\n탐색 성능 벤치마크")
    print("=" * 60)
    
    benchmark = SearchBenchmark()
    
    # 작은 데이터셋으로 빠른 벤치마크
    sizes = [1000, 5000, 10000]
    benchmark.run_comprehensive_benchmark(sizes)
    
    # 최선/최악 케이스 비교
    benchmark.compare_best_worst_case()


if __name__ == "__main__":
    demonstrate_linear_searches()
    demonstrate_binary_searches()
    demonstrate_advanced_searches()
    demonstrate_hash_table()
    demonstrate_employee_database()
    demonstrate_autocomplete()
    
    # 성능 벤치마크 (선택적 실행)
    run_benchmark = input("\n성능 벤치마크를 실행하시겠습니까? (y/n): ").lower().strip()
    if run_benchmark == 'y':
        run_search_benchmarks()