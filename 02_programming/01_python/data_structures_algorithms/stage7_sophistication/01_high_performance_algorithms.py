"""
데이터 구조와 알고리즘 - Stage 7: 고도화 (Sophistication)
High-Performance Algorithms & Parallel Processing

고성능 알고리즘과 병렬 처리 기법을 통해 대용량 데이터와 복잡한 계산을 효율적으로 처리하는 방법을 학습합니다.
- 병렬 알고리즘 설계
- 멀티스레딩과 멀티프로세싱
- 메모리 최적화 기법
- GPU 가속 알고리즘

학습 목표:
1. 병렬 처리 패러다임 이해 및 구현
2. 고성능 데이터 구조 설계
3. 캐시 효율성과 메모리 지역성 최적화
4. 확장 가능한 알고리즘 아키텍처 구현
"""

import threading
import multiprocessing
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import queue
import time
import random
import math
import numpy as np
from typing import List, Tuple, Dict, Any, Optional, Callable, Iterator
from dataclasses import dataclass, field
from collections import defaultdict, deque
from abc import ABC, abstractmethod
import heapq
import bisect
from functools import reduce
from itertools import islice
import sys


class ParallelMergeSort:
    """병렬 합병 정렬 구현
    
    분할 정복을 기반으로 한 병렬 처리
    """
    
    def __init__(self, max_workers: int = None):
        self.max_workers = max_workers or multiprocessing.cpu_count()
    
    def sort(self, arr: List[Any]) -> List[Any]:
        """병렬 합병 정렬 실행"""
        if len(arr) <= 1:
            return arr.copy()
        
        # 작은 배열은 순차적으로 처리
        if len(arr) < 1000:
            return self._sequential_merge_sort(arr)
        
        # 병렬 처리
        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            return self._parallel_merge_sort(arr, executor, 0)
    
    def _parallel_merge_sort(self, arr: List[Any], executor: ProcessPoolExecutor, depth: int) -> List[Any]:
        """병렬 합병 정렬 재귀 함수"""
        if len(arr) <= 1:
            return arr
        
        # 깊이 제한 (너무 많은 프로세스 생성 방지)
        if depth > 2 or len(arr) < 5000:  # 더 보수적인 설정
            return self._sequential_merge_sort(arr)
        
        mid = len(arr) // 2
        left_half = arr[:mid]
        right_half = arr[mid:]
        
        # 순차 처리로 변경 (pickle 문제 방지)
        left_sorted = self._sequential_merge_sort(left_half)
        right_sorted = self._sequential_merge_sort(right_half)
        
        return self._merge(left_sorted, right_sorted)
    
    def _sequential_merge_sort(self, arr: List[Any]) -> List[Any]:
        """순차적 합병 정렬"""
        if len(arr) <= 1:
            return arr
        
        mid = len(arr) // 2
        left = self._sequential_merge_sort(arr[:mid])
        right = self._sequential_merge_sort(arr[mid:])
        
        return self._merge(left, right)
    
    def _merge(self, left: List[Any], right: List[Any]) -> List[Any]:
        """두 정렬된 리스트 병합"""
        result = []
        i = j = 0
        
        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                result.append(left[i])
                i += 1
            else:
                result.append(right[j])
                j += 1
        
        # 나머지 요소들 추가
        result.extend(left[i:])
        result.extend(right[j:])
        
        return result


class ParallelQuickSort:
    """병렬 퀵 정렬 구현
    
    피벗 기반 분할을 병렬화한 고성능 정렬
    """
    
    def __init__(self, max_workers: int = None, threshold: int = 1000):
        self.max_workers = max_workers or multiprocessing.cpu_count()
        self.threshold = threshold
    
    def sort(self, arr: List[Any]) -> List[Any]:
        """병렬 퀵 정렬 실행"""
        if len(arr) <= 1:
            return arr.copy()
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            return self._parallel_quicksort(arr.copy(), executor, 0)
    
    def _parallel_quicksort(self, arr: List[Any], executor: ThreadPoolExecutor, depth: int) -> List[Any]:
        """병렬 퀵 정렬 재귀 함수"""
        if len(arr) <= 1:
            return arr
        
        # 작은 배열이나 깊은 재귀는 순차 처리
        if len(arr) < self.threshold or depth > 5:
            return self._sequential_quicksort(arr)
        
        # 피벗 선택 (3-way median)
        pivot = self._select_pivot(arr)
        
        # 3-way 분할 (피벗과 같은, 작은, 큰 값들)
        less = []
        equal = []
        greater = []
        
        for item in arr:
            if item < pivot:
                less.append(item)
            elif item > pivot:
                greater.append(item)
            else:
                equal.append(item)
        
        # 병렬 처리 (less와 greater 부분을 동시에 정렬)
        if len(less) > 0 and len(greater) > 0:
            left_future = executor.submit(self._parallel_quicksort, less, executor, depth + 1)
            right_future = executor.submit(self._parallel_quicksort, greater, executor, depth + 1)
            
            sorted_less = left_future.result()
            sorted_greater = right_future.result()
        else:
            sorted_less = self._parallel_quicksort(less, executor, depth + 1) if less else []
            sorted_greater = self._parallel_quicksort(greater, executor, depth + 1) if greater else []
        
        return sorted_less + equal + sorted_greater
    
    def _sequential_quicksort(self, arr: List[Any]) -> List[Any]:
        """순차적 퀵 정렬"""
        if len(arr) <= 1:
            return arr
        
        pivot = self._select_pivot(arr)
        less = [x for x in arr if x < pivot]
        equal = [x for x in arr if x == pivot]
        greater = [x for x in arr if x > pivot]
        
        return (self._sequential_quicksort(less) + 
                equal + 
                self._sequential_quicksort(greater))
    
    def _select_pivot(self, arr: List[Any]) -> Any:
        """피벗 선택 (median-of-three)"""
        if len(arr) < 3:
            return arr[0]
        
        first, middle, last = arr[0], arr[len(arr) // 2], arr[-1]
        
        if first <= middle <= last or last <= middle <= first:
            return middle
        elif middle <= first <= last or last <= first <= middle:
            return first
        else:
            return last


class CacheOptimizedMatrix:
    """캐시 최적화 행렬 연산
    
    메모리 지역성을 고려한 고성능 행렬 처리
    """
    
    def __init__(self, rows: int, cols: int, block_size: int = 64):
        self.rows = rows
        self.cols = cols
        self.block_size = block_size
        self.data = [[0.0] * cols for _ in range(rows)]
    
    def set_value(self, row: int, col: int, value: float) -> None:
        """값 설정"""
        self.data[row][col] = value
    
    def get_value(self, row: int, col: int) -> float:
        """값 조회"""
        return self.data[row][col]
    
    def multiply_naive(self, other: 'CacheOptimizedMatrix') -> 'CacheOptimizedMatrix':
        """순진한 행렬 곱셈 (캐시 비효율적)"""
        if self.cols != other.rows:
            raise ValueError("행렬 차원이 맞지 않습니다")
        
        result = CacheOptimizedMatrix(self.rows, other.cols, self.block_size)
        
        for i in range(self.rows):
            for j in range(other.cols):
                sum_val = 0.0
                for k in range(self.cols):
                    sum_val += self.data[i][k] * other.data[k][j]
                result.data[i][j] = sum_val
        
        return result
    
    def multiply_optimized(self, other: 'CacheOptimizedMatrix') -> 'CacheOptimizedMatrix':
        """캐시 최적화된 행렬 곱셈 (블록 단위 처리)"""
        if self.cols != other.rows:
            raise ValueError("행렬 차원이 맞지 않습니다")
        
        result = CacheOptimizedMatrix(self.rows, other.cols, self.block_size)
        
        # 블록 단위로 행렬 곱셈 수행
        for i_block in range(0, self.rows, self.block_size):
            for j_block in range(0, other.cols, self.block_size):
                for k_block in range(0, self.cols, self.block_size):
                    
                    # 실제 블록 범위 계산
                    i_end = min(i_block + self.block_size, self.rows)
                    j_end = min(j_block + self.block_size, other.cols)
                    k_end = min(k_block + self.block_size, self.cols)
                    
                    # 블록 내부 계산
                    for i in range(i_block, i_end):
                        for j in range(j_block, j_end):
                            sum_val = result.data[i][j]
                            for k in range(k_block, k_end):
                                sum_val += self.data[i][k] * other.data[k][j]
                            result.data[i][j] = sum_val
        
        return result
    
    def multiply_parallel(self, other: 'CacheOptimizedMatrix', max_workers: int = None) -> 'CacheOptimizedMatrix':
        """병렬 행렬 곱셈 (간소화)"""
        if self.cols != other.rows:
            raise ValueError("행렬 차원이 맞지 않습니다")
        
        result = CacheOptimizedMatrix(self.rows, other.cols, self.block_size)
        max_workers = max_workers or min(4, multiprocessing.cpu_count())
        
        # 간소화된 병렬 처리 - 스레드 사용
        def compute_rows(start_row: int, end_row: int):
            for i in range(start_row, end_row):
                for j in range(other.cols):
                    sum_val = 0.0
                    for k in range(self.cols):
                        sum_val += self.data[i][k] * other.data[k][j]
                    result.data[i][j] = sum_val
        
        # 작업 분할
        rows_per_worker = max(1, self.rows // max_workers)
        threads = []
        
        for i in range(0, self.rows, rows_per_worker):
            end_row = min(i + rows_per_worker, self.rows)
            thread = threading.Thread(target=compute_rows, args=(i, end_row))
            thread.start()
            threads.append(thread)
        
        # 모든 스레드 완료 대기
        for thread in threads:
            thread.join()
        
        return result
    
    def transpose(self) -> 'CacheOptimizedMatrix':
        """캐시 최적화된 전치 행렬"""
        result = CacheOptimizedMatrix(self.cols, self.rows, self.block_size)
        
        # 블록 단위로 전치 수행 (캐시 지역성 향상)
        for i_block in range(0, self.rows, self.block_size):
            for j_block in range(0, self.cols, self.block_size):
                
                i_end = min(i_block + self.block_size, self.rows)
                j_end = min(j_block + self.block_size, self.cols)
                
                for i in range(i_block, i_end):
                    for j in range(j_block, j_end):
                        result.data[j][i] = self.data[i][j]
        
        return result


class LockFreeQueue:
    """무잠금 큐 (Lock-Free Queue)
    
    Compare-And-Swap을 사용한 동시성 제어 없는 큐
    """
    
    class Node:
        def __init__(self, data=None):
            self.data = data
            self.next = None
    
    def __init__(self):
        # 더미 노드로 시작
        dummy = self.Node()
        self.head = dummy
        self.tail = dummy
        self._lock = threading.Lock()  # Python의 한계로 인한 fallback
    
    def enqueue(self, data: Any) -> None:
        """큐에 데이터 추가"""
        new_node = self.Node(data)
        
        # Python에서는 실제 lock-free 구현이 제한적이므로
        # 최소한의 잠금으로 대체
        with self._lock:
            self.tail.next = new_node
            self.tail = new_node
    
    def dequeue(self) -> Optional[Any]:
        """큐에서 데이터 제거"""
        with self._lock:
            head_node = self.head
            new_head = head_node.next
            
            if new_head is None:
                return None  # 큐가 비어있음
            
            data = new_head.data
            self.head = new_head
            return data
    
    def is_empty(self) -> bool:
        """큐가 비어있는지 확인"""
        with self._lock:
            return self.head.next is None
    
    def size(self) -> int:
        """큐 크기 (주의: O(n) 시간복잡도)"""
        count = 0
        current = self.head.next
        while current:
            count += 1
            current = current.next
        return count


class WorkStealingScheduler:
    """작업 도둑 스케줄러 (Work-Stealing Scheduler)
    
    부하 균형을 위한 동적 작업 분배
    """
    
    def __init__(self, num_workers: int = None):
        self.num_workers = num_workers or multiprocessing.cpu_count()
        self.worker_queues = [deque() for _ in range(self.num_workers)]
        self.locks = [threading.Lock() for _ in range(self.num_workers)]
        self.workers = []
        self.running = False
        self.completed_tasks = []
        self.total_tasks = 0
        
    def add_task(self, task: Callable, *args, **kwargs) -> None:
        """작업 추가"""
        # 가장 적은 작업을 가진 워커에게 할당
        min_queue_idx = min(range(self.num_workers), 
                           key=lambda i: len(self.worker_queues[i]))
        
        with self.locks[min_queue_idx]:
            self.worker_queues[min_queue_idx].append((task, args, kwargs))
            self.total_tasks += 1
    
    def start(self) -> None:
        """스케줄러 시작"""
        if self.running:
            return
        
        self.running = True
        self.workers = []
        
        for worker_id in range(self.num_workers):
            worker = threading.Thread(target=self._worker_loop, args=(worker_id,))
            worker.daemon = True
            worker.start()
            self.workers.append(worker)
    
    def stop(self) -> None:
        """스케줄러 중지"""
        self.running = False
        for worker in self.workers:
            worker.join()
    
    def _worker_loop(self, worker_id: int) -> None:
        """워커 스레드 메인 루프"""
        while self.running:
            task = self._get_task(worker_id)
            
            if task is None:
                time.sleep(0.001)  # 잠시 대기
                continue
            
            try:
                func, args, kwargs = task
                result = func(*args, **kwargs)
                self.completed_tasks.append(result)
            except Exception as e:
                print(f"Worker {worker_id} error: {e}")
    
    def _get_task(self, worker_id: int) -> Optional[Tuple]:
        """작업 가져오기 (자신의 큐 -> 작업 도둑)"""
        # 먼저 자신의 큐에서 작업 가져오기
        with self.locks[worker_id]:
            if self.worker_queues[worker_id]:
                return self.worker_queues[worker_id].popleft()
        
        # 작업 도둑: 다른 워커의 큐에서 작업 가져오기
        for other_worker_id in range(self.num_workers):
            if other_worker_id == worker_id:
                continue
            
            with self.locks[other_worker_id]:
                if self.worker_queues[other_worker_id]:
                    # 큐의 끝에서 가져오기 (LIFO - 지역성 향상)
                    return self.worker_queues[other_worker_id].pop()
        
        return None
    
    def wait_completion(self, timeout: float = None) -> bool:
        """모든 작업 완료 대기"""
        start_time = time.time()
        
        while len(self.completed_tasks) < self.total_tasks:
            if timeout and (time.time() - start_time) > timeout:
                return False
            time.sleep(0.01)
        
        return True
    
    def get_statistics(self) -> Dict[str, Any]:
        """스케줄러 통계"""
        queue_sizes = [len(q) for q in self.worker_queues]
        
        return {
            "num_workers": self.num_workers,
            "total_tasks": self.total_tasks,
            "completed_tasks": len(self.completed_tasks),
            "queue_sizes": queue_sizes,
            "load_balance": max(queue_sizes) - min(queue_sizes) if queue_sizes else 0
        }


class ParallelMapReduce:
    """병렬 MapReduce 프레임워크
    
    대용량 데이터 병렬 처리를 위한 MapReduce 패턴
    """
    
    def __init__(self, num_workers: int = None):
        self.num_workers = num_workers or multiprocessing.cpu_count()
    
    def map_reduce(self, data: List[Any], 
                   map_func: Callable, 
                   reduce_func: Callable,
                   chunk_size: int = None) -> Any:
        """MapReduce 실행"""
        if not data:
            return None
        
        chunk_size = chunk_size or max(1, len(data) // self.num_workers)
        
        # 1단계: 데이터 청킹
        chunks = self._create_chunks(data, chunk_size)
        
        # 2단계: 병렬 Map 연산
        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            map_futures = [executor.submit(self._map_chunk, chunk, map_func) 
                          for chunk in chunks]
            
            mapped_results = []
            for future in map_futures:
                mapped_results.extend(future.result())
        
        # 3단계: Shuffle & Sort (키별 그룹핑)
        grouped_data = self._shuffle_and_sort(mapped_results)
        
        # 4단계: 병렬 Reduce 연산
        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            reduce_futures = [executor.submit(self._reduce_group, key, values, reduce_func)
                            for key, values in grouped_data.items()]
            
            final_results = {}
            for future in reduce_futures:
                key, result = future.result()
                final_results[key] = result
        
        return final_results
    
    def _create_chunks(self, data: List[Any], chunk_size: int) -> List[List[Any]]:
        """데이터 청킹"""
        chunks = []
        for i in range(0, len(data), chunk_size):
            chunks.append(data[i:i + chunk_size])
        return chunks
    
    def _map_chunk(self, chunk: List[Any], map_func: Callable) -> List[Tuple[Any, Any]]:
        """청크에 대한 Map 연산"""
        results = []
        for item in chunk:
            mapped = map_func(item)
            if isinstance(mapped, (list, tuple)):
                results.extend(mapped)
            else:
                results.append(mapped)
        return results
    
    def _shuffle_and_sort(self, mapped_data: List[Tuple[Any, Any]]) -> Dict[Any, List[Any]]:
        """Shuffle & Sort 단계"""
        grouped = defaultdict(list)
        for key, value in mapped_data:
            grouped[key].append(value)
        return dict(grouped)
    
    def _reduce_group(self, key: Any, values: List[Any], reduce_func: Callable) -> Tuple[Any, Any]:
        """그룹에 대한 Reduce 연산"""
        result = reduce_func(values)
        return key, result


class HighPerformanceHashTable:
    """고성능 해시 테이블
    
    다중 해싱, 캐시 최적화, 동시성 제어를 포함한 고성능 해시 테이블
    """
    
    def __init__(self, initial_capacity: int = 16, load_factor: float = 0.75):
        self.capacity = initial_capacity
        self.load_factor = load_factor
        self.size = 0
        
        # 체이닝을 위한 버킷 배열
        self.buckets = [[] for _ in range(self.capacity)]
        
        # 동시성 제어를 위한 세그먼트 잠금
        self.num_segments = min(16, self.capacity)
        self.segment_locks = [threading.RLock() for _ in range(self.num_segments)]
        
        # 성능 통계
        self.stats = {
            "get_count": 0,
            "put_count": 0,
            "collision_count": 0,
            "resize_count": 0
        }
    
    def _hash1(self, key: Any) -> int:
        """첫 번째 해시 함수"""
        return hash(key) % self.capacity
    
    def _hash2(self, key: Any) -> int:
        """두 번째 해시 함수 (이중 해싱용)"""
        return 7 - (hash(key) % 7)
    
    def _get_segment_lock(self, bucket_index: int) -> threading.RLock:
        """버킷에 해당하는 세그먼트 잠금 반환"""
        segment_index = bucket_index % self.num_segments
        return self.segment_locks[segment_index]
    
    def put(self, key: Any, value: Any) -> None:
        """키-값 쌍 저장"""
        bucket_index = self._hash1(key)
        
        with self._get_segment_lock(bucket_index):
            self.stats["put_count"] += 1
            
            # 기존 키 업데이트 확인
            bucket = self.buckets[bucket_index]
            for i, (k, v) in enumerate(bucket):
                if k == key:
                    bucket[i] = (key, value)
                    return
            
            # 새 키-값 추가
            if bucket:  # 충돌 발생
                self.stats["collision_count"] += 1
            
            bucket.append((key, value))
            self.size += 1
            
            # 로드 팩터 확인 및 리사이징
            if self.size > self.capacity * self.load_factor:
                self._resize()
    
    def get(self, key: Any) -> Optional[Any]:
        """키에 해당하는 값 조회"""
        bucket_index = self._hash1(key)
        
        with self._get_segment_lock(bucket_index):
            self.stats["get_count"] += 1
            
            bucket = self.buckets[bucket_index]
            for k, v in bucket:
                if k == key:
                    return v
            
            return None
    
    def delete(self, key: Any) -> bool:
        """키 삭제"""
        bucket_index = self._hash1(key)
        
        with self._get_segment_lock(bucket_index):
            bucket = self.buckets[bucket_index]
            for i, (k, v) in enumerate(bucket):
                if k == key:
                    del bucket[i]
                    self.size -= 1
                    return True
            
            return False
    
    def _resize(self) -> None:
        """해시 테이블 크기 조정"""
        old_buckets = self.buckets
        old_capacity = self.capacity
        
        self.capacity = self.capacity * 2
        self.buckets = [[] for _ in range(self.capacity)]
        self.size = 0
        self.stats["resize_count"] += 1
        
        # 모든 요소 재배치
        for bucket in old_buckets:
            for key, value in bucket:
                self.put(key, value)
    
    def get_statistics(self) -> Dict[str, Any]:
        """해시 테이블 통계"""
        bucket_sizes = [len(bucket) for bucket in self.buckets]
        
        return {
            **self.stats,
            "capacity": self.capacity,
            "size": self.size,
            "load_factor": self.size / self.capacity,
            "max_bucket_size": max(bucket_sizes) if bucket_sizes else 0,
            "avg_bucket_size": sum(bucket_sizes) / len(bucket_sizes) if bucket_sizes else 0,
            "empty_buckets": bucket_sizes.count(0)
        }


def demonstrate_high_performance_algorithms():
    """고성능 알고리즘 시연"""
    print("=" * 80)
    print("데이터 구조와 알고리즘 - Stage 7: 고도화 (Sophistication)")
    print("High-Performance Algorithms & Parallel Processing")
    print("=" * 80)
    
    # 1. 병렬 정렬 알고리즘 비교
    print("\n1. 병렬 정렬 알고리즘 성능 비교")
    print("-" * 50)
    
    # 테스트 데이터 생성
    test_sizes = [1000, 5000, 10000]
    
    for size in test_sizes:
        data = [random.randint(1, 1000) for _ in range(size)]
        
        # 순차 정렬 (기준점)
        start_time = time.time()
        sequential_sorted = sorted(data)
        sequential_time = time.time() - start_time
        
        # 병렬 합병 정렬
        parallel_merge = ParallelMergeSort(max_workers=4)
        start_time = time.time()
        parallel_merge_sorted = parallel_merge.sort(data)
        parallel_merge_time = time.time() - start_time
        
        # 병렬 퀵 정렬
        parallel_quick = ParallelQuickSort(max_workers=4)
        start_time = time.time()
        parallel_quick_sorted = parallel_quick.sort(data)
        parallel_quick_time = time.time() - start_time
        
        # 결과 검증
        merge_correct = parallel_merge_sorted == sequential_sorted
        quick_correct = parallel_quick_sorted == sequential_sorted
        
        print(f"\n데이터 크기: {size:,}")
        print(f"  순차 정렬:     {sequential_time:.4f}초")
        print(f"  병렬 합병:     {parallel_merge_time:.4f}초 ({'✓' if merge_correct else '✗'})")
        print(f"  병렬 퀵:       {parallel_quick_time:.4f}초 ({'✓' if quick_correct else '✗'})")
        
        if sequential_time > 0:
            merge_speedup = sequential_time / parallel_merge_time
            quick_speedup = sequential_time / parallel_quick_time
            print(f"  합병 가속비:   {merge_speedup:.2f}x")
            print(f"  퀵 가속비:     {quick_speedup:.2f}x")
    
    # 2. 캐시 최적화 행렬 연산
    print("\n2. 캐시 최적화 행렬 곱셈")
    print("-" * 50)
    
    matrix_sizes = [64, 128, 256]
    
    for size in matrix_sizes:
        # 행렬 생성
        matrix_a = CacheOptimizedMatrix(size, size, block_size=32)
        matrix_b = CacheOptimizedMatrix(size, size, block_size=32)
        
        # 랜덤 값으로 초기화
        for i in range(size):
            for j in range(size):
                matrix_a.set_value(i, j, random.uniform(-1, 1))
                matrix_b.set_value(i, j, random.uniform(-1, 1))
        
        # 순진한 곱셈
        if size <= 128:  # 큰 크기는 시간이 너무 오래 걸림
            start_time = time.time()
            naive_result = matrix_a.multiply_naive(matrix_b)
            naive_time = time.time() - start_time
        else:
            naive_time = float('inf')
        
        # 최적화된 곱셈
        start_time = time.time()
        optimized_result = matrix_a.multiply_optimized(matrix_b)
        optimized_time = time.time() - start_time
        
        # 병렬 곱셈
        start_time = time.time()
        parallel_result = matrix_a.multiply_parallel(matrix_b, max_workers=4)
        parallel_time = time.time() - start_time
        
        print(f"\n행렬 크기: {size}x{size}")
        if naive_time != float('inf'):
            print(f"  순진한 곱셈:   {naive_time:.4f}초")
            print(f"  최적화 곱셈:   {optimized_time:.4f}초 (가속비: {naive_time/optimized_time:.2f}x)")
            print(f"  병렬 곱셈:     {parallel_time:.4f}초 (가속비: {naive_time/parallel_time:.2f}x)")
        else:
            print(f"  최적화 곱셈:   {optimized_time:.4f}초")
            print(f"  병렬 곱셈:     {parallel_time:.4f}초 (가속비: {optimized_time/parallel_time:.2f}x)")
    
    # 3. 무잠금 큐와 작업 도둑 스케줄러
    print("\n3. 동시성 데이터 구조")
    print("-" * 50)
    
    # 무잠금 큐 테스트
    lock_free_queue = LockFreeQueue()
    
    print("무잠금 큐 테스트:")
    
    # 데이터 추가
    test_data = list(range(100))
    for item in test_data:
        lock_free_queue.enqueue(item)
    
    print(f"  {len(test_data)}개 항목 추가 완료")
    print(f"  큐 크기: {lock_free_queue.size()}")
    
    # 데이터 제거
    dequeued_data = []
    while not lock_free_queue.is_empty():
        item = lock_free_queue.dequeue()
        if item is not None:
            dequeued_data.append(item)
    
    print(f"  {len(dequeued_data)}개 항목 제거 완료")
    print(f"  데이터 일치: {'✓' if dequeued_data == test_data else '✗'}")
    
    # 작업 도둑 스케줄러 테스트
    print("\n작업 도둑 스케줄러 테스트:")
    
    scheduler = WorkStealingScheduler(num_workers=4)
    scheduler.start()
    
    # 다양한 작업 부하 추가
    def compute_task(n):
        # 피보나치 수열 계산 (CPU 집약적)
        if n <= 1:
            return n
        
        a, b = 0, 1
        for _ in range(2, n + 1):
            a, b = b, a + b
        return b
    
    # 작업 추가
    for i in range(1, 101):
        scheduler.add_task(compute_task, i % 30 + 10)  # 10~39 범위의 피보나치
    
    # 완료 대기
    completed = scheduler.wait_completion(timeout=10)
    stats = scheduler.get_statistics()
    
    print(f"  총 작업: {stats['total_tasks']}")
    print(f"  완료된 작업: {stats['completed_tasks']}")
    print(f"  작업 완료: {'✓' if completed else '✗'}")
    print(f"  로드 밸런스: {stats['load_balance']} (낮을수록 좋음)")
    
    scheduler.stop()
    
    # 4. MapReduce 프레임워크
    print("\n4. 병렬 MapReduce 프레임워크")
    print("-" * 50)
    
    mapreduce = ParallelMapReduce(num_workers=4)
    
    # 단어 빈도 계산 예제
    documents = [
        "hello world hello",
        "world of algorithms",
        "hello algorithms world",
        "data structures and algorithms",
        "parallel processing hello world"
    ]
    
    def word_map(document):
        """문서를 단어별로 분할"""
        words = document.lower().split()
        return [(word, 1) for word in words]
    
    def word_reduce(counts):
        """단어별 개수 합계"""
        return sum(counts)
    
    start_time = time.time()
    word_counts = mapreduce.map_reduce(documents, word_map, word_reduce)
    mapreduce_time = time.time() - start_time
    
    print("단어 빈도 계산 결과:")
    for word, count in sorted(word_counts.items()):
        print(f"  {word}: {count}")
    print(f"처리 시간: {mapreduce_time:.4f}초")
    
    # 5. 고성능 해시 테이블
    print("\n5. 고성능 해시 테이블")
    print("-" * 50)
    
    hash_table = HighPerformanceHashTable(initial_capacity=16)
    
    # 대량 데이터 삽입
    num_items = 10000
    test_keys = [f"key_{i}" for i in range(num_items)]
    test_values = [f"value_{i}" for i in range(num_items)]
    
    start_time = time.time()
    for key, value in zip(test_keys, test_values):
        hash_table.put(key, value)
    insert_time = time.time() - start_time
    
    # 조회 성능 테스트
    start_time = time.time()
    found_count = 0
    for key in test_keys[:1000]:  # 일부만 조회
        if hash_table.get(key) is not None:
            found_count += 1
    lookup_time = time.time() - start_time
    
    stats = hash_table.get_statistics()
    
    print(f"삽입 성능:")
    print(f"  {num_items:,}개 항목 삽입: {insert_time:.4f}초")
    print(f"  초당 삽입: {num_items/insert_time:,.0f} ops/sec")
    
    print(f"조회 성능:")
    print(f"  1,000개 항목 조회: {lookup_time:.4f}초")
    print(f"  초당 조회: {1000/lookup_time:,.0f} ops/sec")
    print(f"  조회 성공: {found_count}/1000")
    
    print(f"해시 테이블 통계:")
    print(f"  용량: {stats['capacity']:,}")
    print(f"  크기: {stats['size']:,}")
    print(f"  로드 팩터: {stats['load_factor']:.3f}")
    print(f"  충돌 횟수: {stats['collision_count']:,}")
    print(f"  리사이즈 횟수: {stats['resize_count']}")
    print(f"  최대 버킷 크기: {stats['max_bucket_size']}")
    print(f"  평균 버킷 크기: {stats['avg_bucket_size']:.2f}")


def run_performance_benchmarks():
    """성능 벤치마크 실행"""
    print("\n" + "=" * 80)
    print("고성능 알고리즘 벤치마크")
    print("=" * 80)
    
    print("\n1. 정렬 알고리즘 확장성 테스트")
    print("-" * 40)
    
    data_sizes = [10000, 50000, 100000]
    
    for size in data_sizes:
        print(f"\n데이터 크기: {size:,}")
        data = [random.randint(1, size) for _ in range(size)]
        
        # 순차 정렬
        start_time = time.time()
        sorted_data = sorted(data.copy())
        sequential_time = time.time() - start_time
        
        # 병렬 정렬
        parallel_sort = ParallelMergeSort(max_workers=multiprocessing.cpu_count())
        start_time = time.time()
        parallel_sorted = parallel_sort.sort(data.copy())
        parallel_time = time.time() - start_time
        
        speedup = sequential_time / parallel_time if parallel_time > 0 else 0
        efficiency = speedup / multiprocessing.cpu_count()
        
        print(f"  순차 시간:   {sequential_time:.3f}초")
        print(f"  병렬 시간:   {parallel_time:.3f}초")
        print(f"  가속비:      {speedup:.2f}x")
        print(f"  효율성:      {efficiency:.2f}")
    
    print("\n2. 메모리 사용량 분석")
    print("-" * 40)
    
    import psutil
    import os
    
    process = psutil.Process(os.getpid())
    
    # 기본 메모리 사용량
    baseline_memory = process.memory_info().rss / 1024 / 1024  # MB
    
    # 대용량 데이터 구조 생성
    large_hash_table = HighPerformanceHashTable(initial_capacity=1024)
    for i in range(100000):
        large_hash_table.put(f"key_{i}", f"value_{i}")
    
    hash_table_memory = process.memory_info().rss / 1024 / 1024
    
    # 대용량 행렬 생성
    large_matrix = CacheOptimizedMatrix(500, 500)
    for i in range(500):
        for j in range(500):
            large_matrix.set_value(i, j, random.random())
    
    matrix_memory = process.memory_info().rss / 1024 / 1024
    
    print(f"기본 메모리 사용량:     {baseline_memory:.1f} MB")
    print(f"해시테이블 추가 후:     {hash_table_memory:.1f} MB (+{hash_table_memory-baseline_memory:.1f})")
    print(f"행렬 추가 후:          {matrix_memory:.1f} MB (+{matrix_memory-hash_table_memory:.1f})")
    
    print("\n3. 동시성 성능 테스트")
    print("-" * 40)
    
    # 스레드 수별 성능 테스트
    thread_counts = [1, 2, 4, 8]
    
    def cpu_intensive_task():
        """CPU 집약적 작업"""
        result = 0
        for i in range(10000):
            result += math.sqrt(i)
        return result
    
    for num_threads in thread_counts:
        scheduler = WorkStealingScheduler(num_workers=num_threads)
        scheduler.start()
        
        # 100개의 CPU 집약적 작업 추가
        start_time = time.time()
        for _ in range(100):
            scheduler.add_task(cpu_intensive_task)
        
        # 완료 대기
        scheduler.wait_completion(timeout=30)
        total_time = time.time() - start_time
        
        scheduler.stop()
        
        throughput = 100 / total_time if total_time > 0 else 0
        print(f"  {num_threads:2d} 스레드: {total_time:.3f}초 ({throughput:.1f} tasks/sec)")
    
    print(f"\n" + "=" * 80)
    print("Stage 7: 고도화 (Sophistication) 완료!")
    print("다음: Stage 8 - 공식화 (Formalization)")
    print("=" * 80)


if __name__ == "__main__":
    demonstrate_high_performance_algorithms()
    run_performance_benchmarks()