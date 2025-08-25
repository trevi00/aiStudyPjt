"""
데이터 구조와 알고리즘 - Stage 8: 공식화 (Formalization)
Comprehensive Algorithm Library

지금까지 학습한 모든 알고리즘과 데이터 구조를 체계적으로 정리한 종합 라이브러리입니다.
- 표준 인터페이스와 API 설계
- 성능 측정과 벤치마킹 도구
- 문서화와 사용 예제
- 확장 가능한 아키텍처

학습 목표:
1. 재사용 가능한 알고리즘 라이브러리 구축
2. 표준 인터페이스와 설계 패턴 적용
3. 성능 측정과 최적화 도구 개발
4. 완전한 문서화와 테스트 케이스
"""

import time
import functools
from typing import Any, List, Dict, Tuple, Optional, Callable, Iterator, Generic, TypeVar
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
import heapq
import random
import math
from collections import defaultdict, deque


T = TypeVar('T')
K = TypeVar('K')
V = TypeVar('V')


class AlgorithmMetrics:
    """알고리즘 성능 메트릭"""
    
    def __init__(self):
        self.execution_time = 0.0
        self.memory_usage = 0
        self.comparisons = 0
        self.swaps = 0
        self.iterations = 0
    
    def __str__(self) -> str:
        return (f"Time: {self.execution_time:.6f}s, "
                f"Comparisons: {self.comparisons}, "
                f"Swaps: {self.swaps}, "
                f"Iterations: {self.iterations}")


def performance_monitor(func: Callable) -> Callable:
    """성능 모니터링 데코레이터"""
    
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()
        
        execution_time = end_time - start_time
        
        # 결과가 메트릭을 포함하는 경우 업데이트
        if hasattr(result, 'metrics'):
            result.metrics.execution_time = execution_time
        
        return result
    
    return wrapper


class SortingAlgorithm(ABC):
    """정렬 알고리즘 추상 기본 클래스"""
    
    def __init__(self):
        self.metrics = AlgorithmMetrics()
    
    @abstractmethod
    def sort(self, data: List[T]) -> List[T]:
        """정렬 수행"""
        pass
    
    def _compare(self, a: T, b: T) -> bool:
        """비교 연산 (메트릭 추적)"""
        self.metrics.comparisons += 1
        return a <= b
    
    def _swap(self, data: List[T], i: int, j: int) -> None:
        """교환 연산 (메트릭 추적)"""
        self.metrics.swaps += 1
        data[i], data[j] = data[j], data[i]


class MergeSort(SortingAlgorithm):
    """합병 정렬"""
    
    @performance_monitor
    def sort(self, data: List[T]) -> List[T]:
        """합병 정렬 수행"""
        if len(data) <= 1:
            return data.copy()
        
        return self._merge_sort(data.copy())
    
    def _merge_sort(self, data: List[T]) -> List[T]:
        """재귀적 합병 정렬"""
        if len(data) <= 1:
            return data
        
        self.metrics.iterations += 1
        mid = len(data) // 2
        left = self._merge_sort(data[:mid])
        right = self._merge_sort(data[mid:])
        
        return self._merge(left, right)
    
    def _merge(self, left: List[T], right: List[T]) -> List[T]:
        """두 정렬된 리스트 병합"""
        result = []
        i = j = 0
        
        while i < len(left) and j < len(right):
            if self._compare(left[i], right[j]):
                result.append(left[i])
                i += 1
            else:
                result.append(right[j])
                j += 1
        
        result.extend(left[i:])
        result.extend(right[j:])
        return result


class QuickSort(SortingAlgorithm):
    """퀵 정렬"""
    
    def __init__(self, pivot_strategy: str = "median_of_three"):
        super().__init__()
        self.pivot_strategy = pivot_strategy
    
    @performance_monitor
    def sort(self, data: List[T]) -> List[T]:
        """퀵 정렬 수행"""
        data_copy = data.copy()
        self._quick_sort(data_copy, 0, len(data_copy) - 1)
        return data_copy
    
    def _quick_sort(self, data: List[T], low: int, high: int) -> None:
        """재귀적 퀵 정렬"""
        if low < high:
            self.metrics.iterations += 1
            pivot_index = self._partition(data, low, high)
            self._quick_sort(data, low, pivot_index - 1)
            self._quick_sort(data, pivot_index + 1, high)
    
    def _partition(self, data: List[T], low: int, high: int) -> int:
        """분할 함수"""
        pivot_index = self._select_pivot(data, low, high)
        self._swap(data, pivot_index, high)
        pivot = data[high]
        
        i = low - 1
        for j in range(low, high):
            if self._compare(data[j], pivot):
                i += 1
                self._swap(data, i, j)
        
        self._swap(data, i + 1, high)
        return i + 1
    
    def _select_pivot(self, data: List[T], low: int, high: int) -> int:
        """피벗 선택 전략"""
        if self.pivot_strategy == "first":
            return low
        elif self.pivot_strategy == "last":
            return high
        elif self.pivot_strategy == "random":
            return random.randint(low, high)
        else:  # median_of_three
            mid = (low + high) // 2
            candidates = [(data[low], low), (data[mid], mid), (data[high], high)]
            candidates.sort()
            return candidates[1][1]


class HeapSort(SortingAlgorithm):
    """힙 정렬"""
    
    @performance_monitor
    def sort(self, data: List[T]) -> List[T]:
        """힙 정렬 수행"""
        data_copy = data.copy()
        n = len(data_copy)
        
        # 최대 힙 구성
        for i in range(n // 2 - 1, -1, -1):
            self._heapify(data_copy, n, i)
        
        # 힙에서 원소를 하나씩 제거하여 정렬
        for i in range(n - 1, 0, -1):
            self._swap(data_copy, 0, i)
            self._heapify(data_copy, i, 0)
        
        return data_copy
    
    def _heapify(self, data: List[T], n: int, i: int) -> None:
        """힙 속성 유지"""
        self.metrics.iterations += 1
        largest = i
        left = 2 * i + 1
        right = 2 * i + 2
        
        if left < n and not self._compare(data[left], data[largest]):
            largest = left
        
        if right < n and not self._compare(data[right], data[largest]):
            largest = right
        
        if largest != i:
            self._swap(data, i, largest)
            self._heapify(data, n, largest)


class SearchingAlgorithm(ABC):
    """검색 알고리즘 추상 기본 클래스"""
    
    def __init__(self):
        self.metrics = AlgorithmMetrics()
    
    @abstractmethod
    def search(self, data: List[T], target: T) -> Optional[int]:
        """검색 수행"""
        pass


class LinearSearch(SearchingAlgorithm):
    """선형 검색"""
    
    @performance_monitor
    def search(self, data: List[T], target: T) -> Optional[int]:
        """선형 검색 수행"""
        for i, item in enumerate(data):
            self.metrics.iterations += 1
            self.metrics.comparisons += 1
            if item == target:
                return i
        return None


class BinarySearch(SearchingAlgorithm):
    """이진 검색"""
    
    @performance_monitor
    def search(self, data: List[T], target: T) -> Optional[int]:
        """이진 검색 수행 (정렬된 데이터 필요)"""
        left, right = 0, len(data) - 1
        
        while left <= right:
            self.metrics.iterations += 1
            mid = (left + right) // 2
            
            self.metrics.comparisons += 1
            if data[mid] == target:
                return mid
            elif data[mid] < target:
                left = mid + 1
            else:
                right = mid - 1
        
        return None


class DataStructure(ABC, Generic[T]):
    """데이터 구조 추상 기본 클래스"""
    
    @abstractmethod
    def size(self) -> int:
        """크기 반환"""
        pass
    
    @abstractmethod
    def is_empty(self) -> bool:
        """비어있는지 확인"""
        pass


class Stack(DataStructure[T]):
    """스택 구현"""
    
    def __init__(self):
        self._items: List[T] = []
    
    def push(self, item: T) -> None:
        """원소 추가"""
        self._items.append(item)
    
    def pop(self) -> Optional[T]:
        """원소 제거 및 반환"""
        if self.is_empty():
            return None
        return self._items.pop()
    
    def peek(self) -> Optional[T]:
        """최상위 원소 조회"""
        if self.is_empty():
            return None
        return self._items[-1]
    
    def size(self) -> int:
        return len(self._items)
    
    def is_empty(self) -> bool:
        return len(self._items) == 0


class Queue(DataStructure[T]):
    """큐 구현"""
    
    def __init__(self):
        self._items: deque = deque()
    
    def enqueue(self, item: T) -> None:
        """원소 추가"""
        self._items.append(item)
    
    def dequeue(self) -> Optional[T]:
        """원소 제거 및 반환"""
        if self.is_empty():
            return None
        return self._items.popleft()
    
    def front(self) -> Optional[T]:
        """첫 번째 원소 조회"""
        if self.is_empty():
            return None
        return self._items[0]
    
    def size(self) -> int:
        return len(self._items)
    
    def is_empty(self) -> bool:
        return len(self._items) == 0


class PriorityQueue(DataStructure[T]):
    """우선순위 큐 구현 (최소 힙)"""
    
    def __init__(self):
        self._heap: List[T] = []
    
    def insert(self, item: T) -> None:
        """원소 삽입"""
        heapq.heappush(self._heap, item)
    
    def extract_min(self) -> Optional[T]:
        """최소값 제거 및 반환"""
        if self.is_empty():
            return None
        return heapq.heappop(self._heap)
    
    def peek_min(self) -> Optional[T]:
        """최소값 조회"""
        if self.is_empty():
            return None
        return self._heap[0]
    
    def size(self) -> int:
        return len(self._heap)
    
    def is_empty(self) -> bool:
        return len(self._heap) == 0


class HashTable(Generic[K, V]):
    """해시 테이블 구현"""
    
    def __init__(self, initial_capacity: int = 16):
        self.capacity = initial_capacity
        self.size_count = 0
        self.buckets = [[] for _ in range(self.capacity)]
        self.load_factor_threshold = 0.75
    
    def _hash(self, key: K) -> int:
        """해시 함수"""
        return hash(key) % self.capacity
    
    def put(self, key: K, value: V) -> None:
        """키-값 쌍 저장"""
        if self.size_count / self.capacity >= self.load_factor_threshold:
            self._resize()
        
        bucket_index = self._hash(key)
        bucket = self.buckets[bucket_index]
        
        # 기존 키 업데이트
        for i, (k, v) in enumerate(bucket):
            if k == key:
                bucket[i] = (key, value)
                return
        
        # 새 키 추가
        bucket.append((key, value))
        self.size_count += 1
    
    def get(self, key: K) -> Optional[V]:
        """값 조회"""
        bucket_index = self._hash(key)
        bucket = self.buckets[bucket_index]
        
        for k, v in bucket:
            if k == key:
                return v
        return None
    
    def remove(self, key: K) -> bool:
        """키 제거"""
        bucket_index = self._hash(key)
        bucket = self.buckets[bucket_index]
        
        for i, (k, v) in enumerate(bucket):
            if k == key:
                del bucket[i]
                self.size_count -= 1
                return True
        return False
    
    def _resize(self) -> None:
        """해시 테이블 크기 조정"""
        old_buckets = self.buckets
        self.capacity *= 2
        self.size_count = 0
        self.buckets = [[] for _ in range(self.capacity)]
        
        for bucket in old_buckets:
            for key, value in bucket:
                self.put(key, value)
    
    def size(self) -> int:
        return self.size_count
    
    def is_empty(self) -> bool:
        return self.size_count == 0


class BinarySearchTree(Generic[T]):
    """이진 검색 트리"""
    
    class Node:
        def __init__(self, data: T):
            self.data = data
            self.left: Optional['BinarySearchTree.Node'] = None
            self.right: Optional['BinarySearchTree.Node'] = None
    
    def __init__(self):
        self.root: Optional[self.Node] = None
        self._size = 0
    
    def insert(self, data: T) -> None:
        """노드 삽입"""
        self.root = self._insert_recursive(self.root, data)
    
    def _insert_recursive(self, node: Optional[Node], data: T) -> Node:
        """재귀적 삽입"""
        if node is None:
            self._size += 1
            return self.Node(data)
        
        if data < node.data:
            node.left = self._insert_recursive(node.left, data)
        elif data > node.data:
            node.right = self._insert_recursive(node.right, data)
        # 중복값은 무시
        
        return node
    
    def search(self, data: T) -> bool:
        """노드 검색"""
        return self._search_recursive(self.root, data)
    
    def _search_recursive(self, node: Optional[Node], data: T) -> bool:
        """재귀적 검색"""
        if node is None:
            return False
        
        if data == node.data:
            return True
        elif data < node.data:
            return self._search_recursive(node.left, data)
        else:
            return self._search_recursive(node.right, data)
    
    def inorder_traversal(self) -> List[T]:
        """중위 순회"""
        result = []
        self._inorder_recursive(self.root, result)
        return result
    
    def _inorder_recursive(self, node: Optional[Node], result: List[T]) -> None:
        """재귀적 중위 순회"""
        if node is not None:
            self._inorder_recursive(node.left, result)
            result.append(node.data)
            self._inorder_recursive(node.right, result)
    
    def size(self) -> int:
        return self._size
    
    def is_empty(self) -> bool:
        return self._size == 0


class Graph:
    """그래프 구현 (인접 리스트)"""
    
    def __init__(self, directed: bool = False):
        self.directed = directed
        self.vertices = set()
        self.adjacency_list = defaultdict(list)
    
    def add_vertex(self, vertex: T) -> None:
        """정점 추가"""
        self.vertices.add(vertex)
    
    def add_edge(self, from_vertex: T, to_vertex: T, weight: float = 1.0) -> None:
        """간선 추가"""
        self.add_vertex(from_vertex)
        self.add_vertex(to_vertex)
        
        self.adjacency_list[from_vertex].append((to_vertex, weight))
        
        if not self.directed:
            self.adjacency_list[to_vertex].append((from_vertex, weight))
    
    def get_neighbors(self, vertex: T) -> List[Tuple[T, float]]:
        """인접 정점 반환"""
        return self.adjacency_list[vertex]
    
    def dfs(self, start_vertex: T) -> List[T]:
        """깊이 우선 탐색"""
        visited = set()
        result = []
        
        def dfs_recursive(vertex: T):
            visited.add(vertex)
            result.append(vertex)
            
            for neighbor, _ in self.get_neighbors(vertex):
                if neighbor not in visited:
                    dfs_recursive(neighbor)
        
        dfs_recursive(start_vertex)
        return result
    
    def bfs(self, start_vertex: T) -> List[T]:
        """너비 우선 탐색"""
        visited = set()
        result = []
        queue = deque([start_vertex])
        visited.add(start_vertex)
        
        while queue:
            vertex = queue.popleft()
            result.append(vertex)
            
            for neighbor, _ in self.get_neighbors(vertex):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        
        return result
    
    def dijkstra(self, start_vertex: T) -> Dict[T, float]:
        """다익스트라 최단 경로 알고리즘"""
        distances = {vertex: float('infinity') for vertex in self.vertices}
        distances[start_vertex] = 0
        
        pq = [(0, start_vertex)]
        visited = set()
        
        while pq:
            current_distance, current_vertex = heapq.heappop(pq)
            
            if current_vertex in visited:
                continue
            
            visited.add(current_vertex)
            
            for neighbor, weight in self.get_neighbors(current_vertex):
                distance = current_distance + weight
                
                if distance < distances[neighbor]:
                    distances[neighbor] = distance
                    heapq.heappush(pq, (distance, neighbor))
        
        return distances


class AlgorithmBenchmark:
    """알고리즘 벤치마크 도구"""
    
    @staticmethod
    def compare_sorting_algorithms(data_sizes: List[int], 
                                 algorithms: Dict[str, SortingAlgorithm]) -> Dict[str, Any]:
        """정렬 알고리즘 성능 비교"""
        results = {}
        
        for size in data_sizes:
            # 테스트 데이터 생성 (랜덤)
            test_data = [random.randint(1, 1000) for _ in range(size)]
            
            size_results = {}
            
            for name, algorithm in algorithms.items():
                # 새로운 인스턴스 생성 (메트릭 초기화)
                alg_instance = algorithm.__class__()
                
                # 정렬 수행
                sorted_data = alg_instance.sort(test_data)
                
                # 정확성 검증
                is_correct = sorted_data == sorted(test_data)
                
                size_results[name] = {
                    'metrics': alg_instance.metrics,
                    'correct': is_correct
                }
            
            results[size] = size_results
        
        return results
    
    @staticmethod
    def compare_searching_algorithms(data_sizes: List[int],
                                   algorithms: Dict[str, SearchingAlgorithm]) -> Dict[str, Any]:
        """검색 알고리즘 성능 비교"""
        results = {}
        
        for size in data_sizes:
            # 정렬된 테스트 데이터 생성
            test_data = sorted([random.randint(1, 1000) for _ in range(size)])
            target = test_data[size // 2] if test_data else 0  # 중간값 검색
            
            size_results = {}
            
            for name, algorithm in algorithms.items():
                alg_instance = algorithm.__class__()
                
                # 검색 수행
                result_index = alg_instance.search(test_data, target)
                
                # 정확성 검증
                is_correct = (result_index is not None and 
                            test_data[result_index] == target)
                
                size_results[name] = {
                    'metrics': alg_instance.metrics,
                    'correct': is_correct,
                    'found_index': result_index
                }
            
            results[size] = size_results
        
        return results


def demonstrate_algorithm_library():
    """알고리즘 라이브러리 시연"""
    print("=" * 80)
    print("종합 알고리즘 라이브러리")
    print("=" * 80)
    
    # 1. 정렬 알고리즘 비교
    print("\n1. 정렬 알고리즘 성능 비교")
    print("-" * 50)
    
    sorting_algorithms = {
        "Merge Sort": MergeSort(),
        "Quick Sort": QuickSort(),
        "Heap Sort": HeapSort()
    }
    
    benchmark = AlgorithmBenchmark()
    sorting_results = benchmark.compare_sorting_algorithms([1000, 5000], sorting_algorithms)
    
    for size, algorithms in sorting_results.items():
        print(f"\n데이터 크기: {size:,}")
        for alg_name, result in algorithms.items():
            metrics = result['metrics']
            correct = "OK" if result['correct'] else "NG"
            print(f"  {alg_name:12}: {metrics} - {correct}")
    
    # 2. 검색 알고리즘 비교
    print("\n2. 검색 알고리즘 성능 비교")
    print("-" * 50)
    
    searching_algorithms = {
        "Linear Search": LinearSearch(),
        "Binary Search": BinarySearch()
    }
    
    searching_results = benchmark.compare_searching_algorithms([1000, 10000], searching_algorithms)
    
    for size, algorithms in searching_results.items():
        print(f"\n데이터 크기: {size:,}")
        for alg_name, result in algorithms.items():
            metrics = result['metrics']
            correct = "OK" if result['correct'] else "NG"
            found_idx = result['found_index']
            print(f"  {alg_name:13}: {metrics} - {correct} (index: {found_idx})")
    
    # 3. 데이터 구조 사용 예제
    print("\n3. 데이터 구조 사용 예제")
    print("-" * 50)
    
    # 스택 예제
    stack = Stack[int]()
    for i in range(5):
        stack.push(i)
    
    print(f"스택 크기: {stack.size()}")
    print("스택에서 pop:", end=" ")
    while not stack.is_empty():
        print(stack.pop(), end=" ")
    print()
    
    # 큐 예제
    queue = Queue[str]()
    for item in ["first", "second", "third"]:
        queue.enqueue(item)
    
    print(f"큐 크기: {queue.size()}")
    print("큐에서 dequeue:", end=" ")
    while not queue.is_empty():
        print(queue.dequeue(), end=" ")
    print()
    
    # 우선순위 큐 예제
    pq = PriorityQueue[int]()
    for priority in [3, 1, 4, 1, 5]:
        pq.insert(priority)
    
    print("우선순위 큐 (오름차순):", end=" ")
    while not pq.is_empty():
        print(pq.extract_min(), end=" ")
    print()
    
    # 해시 테이블 예제
    hash_table = HashTable[str, int]()
    items = [("apple", 5), ("banana", 3), ("cherry", 8), ("date", 2)]
    
    for key, value in items:
        hash_table.put(key, value)
    
    print(f"해시 테이블 크기: {hash_table.size()}")
    for key, _ in items:
        value = hash_table.get(key)
        print(f"  {key}: {value}")
    
    # 4. 이진 검색 트리 예제
    print("\n4. 이진 검색 트리")
    print("-" * 50)
    
    bst = BinarySearchTree[int]()
    values = [50, 30, 70, 20, 40, 60, 80]
    
    for value in values:
        bst.insert(value)
    
    print(f"BST 크기: {bst.size()}")
    print(f"중위 순회: {bst.inorder_traversal()}")
    
    search_values = [40, 90]
    for value in search_values:
        found = bst.search(value)
        print(f"{value} 검색: {'찾음' if found else '없음'}")
    
    # 5. 그래프 알고리즘 예제
    print("\n5. 그래프 알고리즘")
    print("-" * 50)
    
    graph = Graph[str]()
    
    # 그래프 구성
    edges = [
        ("A", "B", 4), ("A", "C", 2),
        ("B", "C", 1), ("B", "D", 5),
        ("C", "D", 8), ("C", "E", 10),
        ("D", "E", 2)
    ]
    
    for from_v, to_v, weight in edges:
        graph.add_edge(from_v, to_v, weight)
    
    print(f"정점 수: {len(graph.vertices)}")
    print(f"DFS (A 시작): {graph.dfs('A')}")
    print(f"BFS (A 시작): {graph.bfs('A')}")
    
    # 다익스트라 최단 경로
    distances = graph.dijkstra('A')
    print("다익스트라 최단 경로 (A에서):")
    for vertex, distance in sorted(distances.items()):
        print(f"  A -> {vertex}: {distance}")


def generate_performance_report():
    """성능 분석 보고서 생성"""
    print("\n" + "=" * 80)
    print("성능 분석 보고서")
    print("=" * 80)
    
    # 다양한 크기의 데이터로 종합 테스트
    data_sizes = [100, 1000, 5000]
    
    # 정렬 알고리즘 성능 분석
    sorting_algorithms = {
        "Merge Sort": MergeSort(),
        "Quick Sort (Median-of-3)": QuickSort("median_of_three"),
        "Quick Sort (Random)": QuickSort("random"),
        "Heap Sort": HeapSort()
    }
    
    benchmark = AlgorithmBenchmark()
    
    print("\n정렬 알고리즘 성능 분석:")
    print("=" * 60)
    
    sorting_results = benchmark.compare_sorting_algorithms(data_sizes, sorting_algorithms)
    
    # 결과 정리
    algorithm_performance = defaultdict(list)
    
    for size, algorithms in sorting_results.items():
        print(f"\n데이터 크기: {size:,}")
        print("-" * 40)
        
        for alg_name, result in algorithms.items():
            metrics = result['metrics']
            performance_score = metrics.execution_time * 1000  # ms 단위
            
            algorithm_performance[alg_name].append((size, performance_score))
            
            print(f"{alg_name:20}: {performance_score:8.3f}ms "
                  f"({metrics.comparisons:,} 비교, {metrics.swaps:,} 교환)")
    
    # 효율성 순위
    print(f"\n효율성 순위 (평균 실행 시간 기준):")
    print("-" * 40)
    
    avg_times = {}
    for alg_name, performances in algorithm_performance.items():
        avg_time = sum(p[1] for p in performances) / len(performances)
        avg_times[alg_name] = avg_time
    
    ranked_algorithms = sorted(avg_times.items(), key=lambda x: x[1])
    
    for i, (alg_name, avg_time) in enumerate(ranked_algorithms, 1):
        print(f"{i:2}. {alg_name:20}: {avg_time:8.3f}ms (평균)")
    
    # 검색 알고리즘 분석
    print(f"\n검색 알고리즘 성능 분석:")
    print("=" * 60)
    
    searching_algorithms = {
        "Linear Search": LinearSearch(),
        "Binary Search": BinarySearch()
    }
    
    searching_results = benchmark.compare_searching_algorithms([1000, 10000, 50000], searching_algorithms)
    
    for size, algorithms in searching_results.items():
        print(f"\n데이터 크기: {size:,}")
        print("-" * 40)
        
        for alg_name, result in algorithms.items():
            metrics = result['metrics']
            performance_score = metrics.execution_time * 1000000  # μs 단위
            
            print(f"{alg_name:15}: {performance_score:8.3f}μs "
                  f"({metrics.comparisons:,} 비교, {metrics.iterations:,} 반복)")
    
    # 권장사항
    print(f"\n권장사항 및 결론:")
    print("=" * 60)
    print("정렬 알고리즘:")
    print("• 일반적인 용도: Merge Sort (안정적, 최악의 경우도 O(n log n))")
    print("• 메모리 효율성 중시: Heap Sort (제자리 정렬)")
    print("• 평균 성능 중시: Quick Sort with Median-of-3")
    print("• 작은 데이터: Insertion Sort (단순함)")
    print()
    print("검색 알고리즘:")
    print("• 정렬된 데이터: Binary Search (O(log n))")
    print("• 정렬되지 않은 데이터: Linear Search (O(n))")
    print("• 대용량 데이터: Hash Table (평균 O(1))")
    print()
    print("데이터 구조 선택:")
    print("• LIFO 패턴: Stack")
    print("• FIFO 패턴: Queue")
    print("• 우선순위 기반: Priority Queue (Heap)")
    print("• 빠른 검색: Hash Table")
    print("• 정렬된 순회: Binary Search Tree")


if __name__ == "__main__":
    demonstrate_algorithm_library()
    generate_performance_report()
    
    print(f"\n" + "=" * 80)
    print("종합 알고리즘 라이브러리 완성!")
    print("Stage 8: 공식화 (Formalization) 완료!")
    print("=" * 80)