"""
데이터 구조와 알고리즘 - Stage 7: 고도화 (Sophistication)
High-Performance Algorithms & Parallel Processing (Simplified Version)

고성능 알고리즘과 병렬 처리 기법의 간소화된 버전
"""

import threading
import time
import random
import math
from typing import List, Tuple, Dict, Any, Optional
from collections import defaultdict
import heapq


class SimpleParallelSort:
    """간단한 병렬 정렬"""
    
    def __init__(self, max_workers: int = 4):
        self.max_workers = max_workers
    
    def merge_sort(self, arr: List[Any]) -> List[Any]:
        """합병 정렬"""
        if len(arr) <= 1:
            return arr
        
        mid = len(arr) // 2
        left = self.merge_sort(arr[:mid])
        right = self.merge_sort(arr[mid:])
        
        return self._merge(left, right)
    
    def _merge(self, left: List[Any], right: List[Any]) -> List[Any]:
        """병합"""
        result = []
        i = j = 0
        
        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                result.append(left[i])
                i += 1
            else:
                result.append(right[j])
                j += 1
        
        result.extend(left[i:])
        result.extend(right[j:])
        return result


class CacheOptimizedArray:
    """캐시 최적화 배열"""
    
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.data = [0.0] * capacity
        self.size = 0
        self.access_count = 0
    
    def append(self, value: float) -> bool:
        if self.size >= self.capacity:
            return False
        self.data[self.size] = value
        self.size += 1
        return True
    
    def get(self, index: int) -> Optional[float]:
        self.access_count += 1
        if 0 <= index < self.size:
            return self.data[index]
        return None
    
    def sequential_sum(self) -> float:
        """순차 합계 (캐시 친화적)"""
        return sum(self.data[:self.size])
    
    def random_sum(self, indices: List[int]) -> float:
        """랜덤 접근 합계"""
        total = 0.0
        for idx in indices:
            value = self.get(idx)
            if value is not None:
                total += value
        return total


class ThreadSafeCounter:
    """스레드 안전 카운터"""
    
    def __init__(self):
        self._value = 0
        self._lock = threading.Lock()
    
    def increment(self) -> None:
        with self._lock:
            self._value += 1
    
    def get_value(self) -> int:
        with self._lock:
            return self._value


class WorkerPool:
    """간단한 워커 풀"""
    
    def __init__(self, num_workers: int = 4):
        self.num_workers = num_workers
        self.tasks = []
        self.results = []
    
    def add_task(self, func, *args):
        """작업 추가"""
        self.tasks.append((func, args))
    
    def execute_all(self) -> List[Any]:
        """모든 작업 실행"""
        results = []
        
        def worker_func(task_list, result_list, start_idx, end_idx):
            local_results = []
            for i in range(start_idx, end_idx):
                func, args = task_list[i]
                result = func(*args)
                local_results.append(result)
            result_list.extend(local_results)
        
        # 작업을 워커들에게 분배
        tasks_per_worker = len(self.tasks) // self.num_workers
        threads = []
        
        for i in range(self.num_workers):
            start = i * tasks_per_worker
            end = len(self.tasks) if i == self.num_workers - 1 else (i + 1) * tasks_per_worker
            
            if start < len(self.tasks):
                thread = threading.Thread(
                    target=worker_func, 
                    args=(self.tasks, results, start, end)
                )
                thread.start()
                threads.append(thread)
        
        # 모든 스레드 완료 대기
        for thread in threads:
            thread.join()
        
        return results


def demonstrate_high_performance_algorithms_simple():
    """간소화된 고성능 알고리즘 시연"""
    print("=" * 80)
    print("고성능 알고리즘과 병렬 처리 (간소화 버전)")
    print("=" * 80)
    
    # 1. 정렬 알고리즘 비교
    print("\n1. 정렬 알고리즘 성능 비교")
    print("-" * 50)
    
    test_sizes = [1000, 5000, 10000]
    
    for size in test_sizes:
        data = [random.randint(1, 1000) for _ in range(size)]
        
        # Python 기본 정렬
        start_time = time.perf_counter()
        sorted_data = sorted(data.copy())
        python_time = time.perf_counter() - start_time
        
        # 합병 정렬
        sorter = SimpleParallelSort()
        start_time = time.perf_counter()
        merge_sorted = sorter.merge_sort(data.copy())
        merge_time = time.perf_counter() - start_time
        
        print(f"\n데이터 크기: {size:,}")
        print(f"  Python sorted: {python_time:.4f}초")
        print(f"  Merge sort:    {merge_time:.4f}초")
        print(f"  정렬 정확성:    {'OK' if merge_sorted == sorted_data else 'NG'}")
    
    # 2. 캐시 최적화
    print("\n2. 캐시 최적화 효과")
    print("-" * 50)
    
    cache_array = CacheOptimizedArray(50000)
    
    # 데이터 채우기
    for i in range(30000):
        cache_array.append(float(i))
    
    # 순차 접근
    start_time = time.perf_counter()
    sequential_sum = cache_array.sequential_sum()
    sequential_time = time.perf_counter() - start_time
    
    # 랜덤 접근
    random_indices = [random.randint(0, cache_array.size - 1) for _ in range(5000)]
    start_time = time.perf_counter()
    random_sum = cache_array.random_sum(random_indices)
    random_time = time.perf_counter() - start_time
    
    print(f"배열 크기: {cache_array.size:,}")
    print(f"순차 접근: {sequential_time:.4f}초 (합계: {sequential_sum:,.0f})")
    print(f"랜덤 접근: {random_time:.4f}초 (합계: {random_sum:,.0f})")
    print(f"속도 차이:  {random_time/sequential_time:.1f}배 느림")
    
    # 3. 스레드 안전성
    print("\n3. 스레드 안전 데이터 구조")
    print("-" * 50)
    
    counter = ThreadSafeCounter()
    
    def increment_task():
        for _ in range(1000):
            counter.increment()
    
    # 여러 스레드에서 동시에 카운터 증가
    threads = []
    num_threads = 10
    
    start_time = time.perf_counter()
    for _ in range(num_threads):
        thread = threading.Thread(target=increment_task)
        thread.start()
        threads.append(thread)
    
    for thread in threads:
        thread.join()
    
    end_time = time.perf_counter()
    
    expected_value = num_threads * 1000
    actual_value = counter.get_value()
    
    print(f"스레드 수: {num_threads}")
    print(f"스레드당 증가 횟수: 1,000")
    print(f"예상 값: {expected_value:,}")
    print(f"실제 값: {actual_value:,}")
    print(f"정확성: {'OK' if actual_value == expected_value else 'NG'}")
    print(f"실행 시간: {end_time - start_time:.4f}초")
    
    # 4. 워커 풀
    print("\n4. 워커 풀 병렬 처리")
    print("-" * 50)
    
    def cpu_intensive_task(n: int) -> int:
        """CPU 집약적 작업 (소수 개수 세기)"""
        count = 0
        for i in range(2, n + 1):
            is_prime = True
            for j in range(2, int(i ** 0.5) + 1):
                if i % j == 0:
                    is_prime = False
                    break
            if is_prime:
                count += 1
        return count
    
    worker_pool = WorkerPool(num_workers=4)
    
    # 작업 추가
    task_ranges = [1000, 2000, 3000, 4000, 5000]
    for n in task_ranges:
        worker_pool.add_task(cpu_intensive_task, n)
    
    # 병렬 실행
    start_time = time.perf_counter()
    results = worker_pool.execute_all()
    parallel_time = time.perf_counter() - start_time
    
    # 순차 실행 비교
    start_time = time.perf_counter()
    sequential_results = []
    for n in task_ranges:
        result = cpu_intensive_task(n)
        sequential_results.append(result)
    sequential_time = time.perf_counter() - start_time
    
    print(f"작업 수: {len(task_ranges)}")
    print(f"워커 수: {worker_pool.num_workers}")
    print(f"병렬 실행: {parallel_time:.4f}초")
    print(f"순차 실행: {sequential_time:.4f}초")
    print(f"가속비:   {sequential_time/parallel_time:.2f}x")
    print(f"결과 일치: {'OK' if sorted(results) == sorted(sequential_results) else 'NG'}")
    
    # 5. 메모리 접근 패턴 최적화
    print("\n5. 메모리 접근 패턴 최적화")
    print("-" * 50)
    
    # 2차원 배열 접근 패턴 비교
    matrix_size = 500
    matrix = [[random.random() for _ in range(matrix_size)] for _ in range(matrix_size)]
    
    # 행 우선 접근 (캐시 친화적)
    start_time = time.perf_counter()
    row_major_sum = 0.0
    for i in range(matrix_size):
        for j in range(matrix_size):
            row_major_sum += matrix[i][j]
    row_major_time = time.perf_counter() - start_time
    
    # 열 우선 접근 (캐시 비친화적)
    start_time = time.perf_counter()
    col_major_sum = 0.0
    for j in range(matrix_size):
        for i in range(matrix_size):
            col_major_sum += matrix[i][j]
    col_major_time = time.perf_counter() - start_time
    
    print(f"행렬 크기: {matrix_size}x{matrix_size}")
    print(f"행 우선 접근: {row_major_time:.4f}초 (합계: {row_major_sum:.2f})")
    print(f"열 우선 접근: {col_major_time:.4f}초 (합계: {col_major_sum:.2f})")
    print(f"성능 차이:    {col_major_time/row_major_time:.2f}x")
    print(f"합계 일치:    {'OK' if abs(row_major_sum - col_major_sum) < 1e-10 else 'NG'}")


def run_performance_benchmark_simple():
    """간소화된 성능 벤치마크"""
    print("\n" + "=" * 80)
    print("성능 벤치마크 (간소화)")
    print("=" * 80)
    
    # 1. 알고리즘 복잡도 실험
    print("\n1. 알고리즘 복잡도 분석")
    print("-" * 40)
    
    data_sizes = [1000, 2000, 4000, 8000]
    
    for size in data_sizes:
        data = [random.randint(1, size) for _ in range(size)]
        
        # O(n log n) - 정렬
        start_time = time.perf_counter()
        sorted(data)
        sort_time = time.perf_counter() - start_time
        
        # O(n) - 선형 검색
        target = random.choice(data)
        start_time = time.perf_counter()
        found = target in data
        search_time = time.perf_counter() - start_time
        
        # O(n²) - 버블 정렬 (작은 크기만)
        if size <= 2000:
            bubble_data = data.copy()
            start_time = time.perf_counter()
            for i in range(len(bubble_data)):
                for j in range(len(bubble_data) - 1 - i):
                    if bubble_data[j] > bubble_data[j + 1]:
                        bubble_data[j], bubble_data[j + 1] = bubble_data[j + 1], bubble_data[j]
            bubble_time = time.perf_counter() - start_time
        else:
            bubble_time = float('inf')
        
        print(f"\n크기 {size:,}:")
        print(f"  정렬 O(n log n): {sort_time:.6f}초")
        print(f"  검색 O(n):      {search_time:.6f}초")
        if bubble_time != float('inf'):
            print(f"  버블 O(n²):     {bubble_time:.6f}초")
        else:
            print(f"  버블 O(n²):     생략 (너무 느림)")
    
    # 2. 메모리 할당 패턴
    print("\n2. 메모리 할당 패턴 비교")
    print("-" * 40)
    
    # 리스트 확장 vs 사전 할당
    sizes = [10000, 50000, 100000]
    
    for size in sizes:
        # 동적 확장
        start_time = time.perf_counter()
        dynamic_list = []
        for i in range(size):
            dynamic_list.append(i)
        dynamic_time = time.perf_counter() - start_time
        
        # 사전 할당
        start_time = time.perf_counter()
        preallocated_list = [0] * size
        for i in range(size):
            preallocated_list[i] = i
        preallocated_time = time.perf_counter() - start_time
        
        print(f"\n크기 {size:,}:")
        print(f"  동적 확장:  {dynamic_time:.6f}초")
        print(f"  사전 할당:  {preallocated_time:.6f}초")
        print(f"  성능 향상:  {dynamic_time/preallocated_time:.2f}x")
    
    # 3. 함수 호출 오버헤드
    print("\n3. 함수 호출 오버헤드")
    print("-" * 40)
    
    def simple_function(x):
        return x * 2
    
    iterations = 1000000
    
    # 함수 호출
    start_time = time.perf_counter()
    for i in range(iterations):
        result = simple_function(i)
    function_time = time.perf_counter() - start_time
    
    # 인라인 연산
    start_time = time.perf_counter()
    for i in range(iterations):
        result = i * 2
    inline_time = time.perf_counter() - start_time
    
    print(f"반복 횟수: {iterations:,}")
    print(f"함수 호출: {function_time:.6f}초")
    print(f"인라인:   {inline_time:.6f}초")
    print(f"오버헤드: {function_time/inline_time:.2f}x")
    
    print(f"\n" + "=" * 80)
    print("Stage 7: 고도화 (Sophistication) 완료!")
    print("다음: Stage 8 - 공식화 (Formalization)")
    print("=" * 80)


if __name__ == "__main__":
    demonstrate_high_performance_algorithms_simple()
    run_performance_benchmark_simple()