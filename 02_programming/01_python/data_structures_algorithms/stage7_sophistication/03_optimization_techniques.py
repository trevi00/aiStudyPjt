"""
데이터 구조와 알고리즘 - Stage 7: 고도화 (Sophistication)
Advanced Optimization Techniques & Performance Engineering

고급 최적화 기법과 성능 엔지니어링을 통해 알고리즘의 극한 성능을 달성하는 방법을 학습합니다.
- 메모리 지역성 최적화
- 브랜치 예측 최적화
- SIMD와 벡터화
- 프로파일링과 성능 분석

학습 목표:
1. 하드웨어 친화적 알고리즘 설계
2. 메모리 계층구조 활용 최적화
3. CPU 파이프라인 최적화 기법
4. 성능 측정과 병목점 분석
"""

import time
import random
import math
import statistics
import threading
import multiprocessing
from typing import List, Tuple, Dict, Any, Optional, Callable, Iterator
from dataclasses import dataclass, field
from collections import defaultdict, deque
from abc import ABC, abstractmethod
import heapq
import bisect
import array
import struct
import mmap
import os
import sys
import gc
from functools import lru_cache, wraps
import cProfile
import pstats
import io


class MemoryPool:
    """메모리 풀
    
    빈번한 할당/해제를 피하기 위한 메모리 풀 관리
    """
    
    def __init__(self, block_size: int, initial_blocks: int = 10):
        self.block_size = block_size
        self.free_blocks = deque()
        self.allocated_blocks = set()
        self.total_allocated = 0
        
        # 초기 블록들 할당
        for _ in range(initial_blocks):
            block = bytearray(block_size)
            self.free_blocks.append(block)
    
    def allocate(self) -> bytearray:
        """메모리 블록 할당"""
        if self.free_blocks:
            block = self.free_blocks.popleft()
        else:
            # 새 블록 생성
            block = bytearray(self.block_size)
            self.total_allocated += 1
        
        self.allocated_blocks.add(id(block))
        return block
    
    def deallocate(self, block: bytearray) -> None:
        """메모리 블록 해제"""
        block_id = id(block)
        if block_id in self.allocated_blocks:
            self.allocated_blocks.remove(block_id)
            # 블록 초기화
            for i in range(len(block)):
                block[i] = 0
            self.free_blocks.append(block)
    
    def get_stats(self) -> Dict[str, Any]:
        """메모리 풀 통계"""
        return {
            "block_size": self.block_size,
            "free_blocks": len(self.free_blocks),
            "allocated_blocks": len(self.allocated_blocks),
            "total_allocated": self.total_allocated,
            "memory_usage_mb": (self.total_allocated * self.block_size) / (1024 * 1024)
        }


class CacheOptimizedArray:
    """캐시 최적화 배열
    
    메모리 지역성을 고려한 데이터 구조
    """
    
    def __init__(self, capacity: int, element_size: int = 8):
        self.capacity = capacity
        self.element_size = element_size
        self.size = 0
        
        # 연속된 메모리 블록 할당
        self.data = bytearray(capacity * element_size)
        
        # 캐시 라인 크기 (보통 64바이트)
        self.cache_line_size = 64
        self.elements_per_cache_line = self.cache_line_size // element_size
        
        # 성능 통계
        self.access_count = 0
        self.cache_misses = 0  # 추정값
    
    def append(self, value: float) -> bool:
        """요소 추가"""
        if self.size >= self.capacity:
            return False
        
        # 8바이트 double로 저장
        struct.pack_into('d', self.data, self.size * self.element_size, value)
        self.size += 1
        return True
    
    def get(self, index: int) -> Optional[float]:
        """요소 조회"""
        if 0 <= index < self.size:
            self.access_count += 1
            return struct.unpack_from('d', self.data, index * self.element_size)[0]
        return None
    
    def set(self, index: int, value: float) -> bool:
        """요소 설정"""
        if 0 <= index < self.size:
            struct.pack_into('d', self.data, index * self.element_size, value)
            return True
        return False
    
    def sequential_sum(self) -> float:
        """순차 합계 (캐시 친화적)"""
        total = 0.0
        for i in range(self.size):
            total += self.get(i)
        return total
    
    def random_sum(self, indices: List[int]) -> float:
        """랜덤 접근 합계 (캐시 비효율적)"""
        total = 0.0
        for index in indices:
            value = self.get(index)
            if value is not None:
                total += value
                self.cache_misses += 1  # 랜덤 접근은 대부분 캐시 미스
        return total
    
    def blocked_operation(self, operation: Callable[[float], float]) -> None:
        """블록 단위 연산 (캐시 효율성 향상)"""
        block_size = self.elements_per_cache_line
        
        for start in range(0, self.size, block_size):
            end = min(start + block_size, self.size)
            
            # 블록 내 모든 요소에 연산 적용
            for i in range(start, end):
                current_value = self.get(i)
                if current_value is not None:
                    new_value = operation(current_value)
                    self.set(i, new_value)
    
    def prefetch_friendly_search(self, target: float) -> Optional[int]:
        """프리페치 친화적 검색"""
        # 순차 검색이지만 프리페치를 고려한 구현
        for i in range(self.size):
            # 미래 접근을 위한 힌트 (실제로는 컴파일러 최적화에 의존)
            if i + 1 < self.size:
                # 다음 요소를 미리 로드하도록 힌트
                pass
            
            value = self.get(i)
            if value is not None and abs(value - target) < 1e-9:
                return i
        
        return None
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """성능 통계"""
        cache_hit_rate = 1.0 - (self.cache_misses / max(1, self.access_count))
        
        return {
            "size": self.size,
            "capacity": self.capacity,
            "access_count": self.access_count,
            "estimated_cache_misses": self.cache_misses,
            "estimated_cache_hit_rate": cache_hit_rate,
            "elements_per_cache_line": self.elements_per_cache_line,
            "memory_usage_kb": len(self.data) / 1024
        }


class BranchOptimizedSort:
    """브랜치 예측 최적화 정렬
    
    브랜치 미스예측을 줄이는 정렬 알고리즘들
    """
    
    @staticmethod
    def branchless_max(a: int, b: int) -> int:
        """브랜치 없는 최대값 계산"""
        # a > b ? a : b 를 브랜치 없이 구현
        diff = a - b
        sign = (diff >> 31) & 1  # 음수면 1, 양수면 0
        return a - sign * diff
    
    @staticmethod
    def branchless_min(a: int, b: int) -> int:
        """브랜치 없는 최소값 계산"""
        diff = a - b
        sign = (diff >> 31) & 1
        return b + sign * diff
    
    @staticmethod
    def counting_sort_optimized(arr: List[int], max_val: int) -> List[int]:
        """최적화된 계수 정렬 (브랜치 최소화)"""
        counts = [0] * (max_val + 1)
        
        # 계수 단계
        for num in arr:
            counts[num] += 1
        
        # 결과 배열 구성 (브랜치 최소화)
        result = []
        for value in range(max_val + 1):
            # extend를 사용하여 브랜치 줄이기
            result.extend([value] * counts[value])
        
        return result
    
    @staticmethod
    def radix_sort_optimized(arr: List[int]) -> List[int]:
        """최적화된 기수 정렬"""
        if not arr:
            return arr
        
        # 최대값 찾기
        max_val = max(arr)
        
        # 자릿수별 정렬
        exp = 1
        while max_val // exp > 0:
            arr = BranchOptimizedSort._counting_sort_by_digit(arr, exp)
            exp *= 10
        
        return arr
    
    @staticmethod
    def _counting_sort_by_digit(arr: List[int], exp: int) -> List[int]:
        """특정 자릿수로 계수 정렬"""
        counts = [0] * 10
        output = [0] * len(arr)
        
        # 계수 세기
        for num in arr:
            digit = (num // exp) % 10
            counts[digit] += 1
        
        # 누적 계수
        for i in range(1, 10):
            counts[i] += counts[i - 1]
        
        # 결과 배열 구성
        for i in range(len(arr) - 1, -1, -1):
            digit = (arr[i] // exp) % 10
            output[counts[digit] - 1] = arr[i]
            counts[digit] -= 1
        
        return output
    
    @staticmethod
    def branch_free_partition(arr: List[int], low: int, high: int) -> int:
        """브랜치 프리 분할 (퀵정렬용)"""
        pivot = arr[high]
        i = low - 1
        
        for j in range(low, high):
            # 브랜치를 줄인 분할
            condition = arr[j] <= pivot
            i += condition  # True는 1, False는 0
            
            if condition:
                arr[i], arr[j] = arr[j], arr[i]
        
        arr[i + 1], arr[high] = arr[high], arr[i + 1]
        return i + 1


class VectorizedOperations:
    """벡터화 연산
    
    SIMD 스타일의 벡터화된 연산들
    """
    
    @staticmethod
    def vector_add(a: List[float], b: List[float]) -> List[float]:
        """벡터 덧셈"""
        if len(a) != len(b):
            raise ValueError("벡터 크기가 다릅니다")
        
        # NumPy가 있다면 더 효율적이지만, 순수 Python으로 구현
        result = []
        
        # 4개씩 묶어서 처리 (SIMD 스타일)
        i = 0
        while i + 4 <= len(a):
            # 4개 요소를 동시에 처리
            result.extend([
                a[i] + b[i],
                a[i+1] + b[i+1],
                a[i+2] + b[i+2],
                a[i+3] + b[i+3]
            ])
            i += 4
        
        # 나머지 요소들
        while i < len(a):
            result.append(a[i] + b[i])
            i += 1
        
        return result
    
    @staticmethod
    def vector_multiply(a: List[float], b: List[float]) -> List[float]:
        """벡터 요소별 곱셈"""
        if len(a) != len(b):
            raise ValueError("벡터 크기가 다릅니다")
        
        result = []
        
        # 4개씩 묶어서 처리
        i = 0
        while i + 4 <= len(a):
            result.extend([
                a[i] * b[i],
                a[i+1] * b[i+1],
                a[i+2] * b[i+2],
                a[i+3] * b[i+3]
            ])
            i += 4
        
        # 나머지 요소들
        while i < len(a):
            result.append(a[i] * b[i])
            i += 1
        
        return result
    
    @staticmethod
    def dot_product_optimized(a: List[float], b: List[float]) -> float:
        """최적화된 내적 계산"""
        if len(a) != len(b):
            raise ValueError("벡터 크기가 다릅니다")
        
        result = 0.0
        
        # 언롤링으로 루프 오버헤드 감소
        i = 0
        while i + 4 <= len(a):
            result += (a[i] * b[i] + 
                      a[i+1] * b[i+1] + 
                      a[i+2] * b[i+2] + 
                      a[i+3] * b[i+3])
            i += 4
        
        # 나머지 요소들
        while i < len(a):
            result += a[i] * b[i]
            i += 1
        
        return result
    
    @staticmethod
    def matrix_multiply_blocked(a: List[List[float]], b: List[List[float]], 
                               block_size: int = 64) -> List[List[float]]:
        """블록 단위 행렬 곱셈"""
        n = len(a)
        if n != len(b) or n != len(a[0]) or n != len(b[0]):
            raise ValueError("정사각 행렬이어야 합니다")
        
        result = [[0.0] * n for _ in range(n)]
        
        # 블록 단위로 계산
        for i_block in range(0, n, block_size):
            for j_block in range(0, n, block_size):
                for k_block in range(0, n, block_size):
                    
                    # 블록 경계 계산
                    i_end = min(i_block + block_size, n)
                    j_end = min(j_block + block_size, n)
                    k_end = min(k_block + block_size, n)
                    
                    # 블록 내부 계산
                    for i in range(i_block, i_end):
                        for j in range(j_block, j_end):
                            for k in range(k_block, k_end):
                                result[i][j] += a[i][k] * b[k][j]
        
        return result
    
    @staticmethod
    def parallel_sum(data: List[float], num_threads: int = None) -> float:
        """병렬 합계 계산"""
        if not data:
            return 0.0
        
        num_threads = num_threads or multiprocessing.cpu_count()
        chunk_size = len(data) // num_threads
        
        if chunk_size == 0:
            return sum(data)
        
        def sum_chunk(start_idx: int, end_idx: int) -> float:
            return sum(data[start_idx:end_idx])
        
        # 병렬 실행
        with multiprocessing.Pool(num_threads) as pool:
            futures = []
            for i in range(num_threads):
                start = i * chunk_size
                end = len(data) if i == num_threads - 1 else (i + 1) * chunk_size
                future = pool.apply_async(sum_chunk, (start, end))
                futures.append(future)
            
            # 결과 수집
            partial_sums = [future.get() for future in futures]
        
        return sum(partial_sums)


class PerformanceProfiler:
    """성능 프로파일러
    
    알고리즘의 성능을 측정하고 분석
    """
    
    def __init__(self):
        self.profiles = {}
        self.current_profile = None
    
    def start_profile(self, name: str) -> None:
        """프로파일링 시작"""
        self.current_profile = name
        self.profiles[name] = {
            "start_time": time.perf_counter(),
            "memory_start": self._get_memory_usage(),
            "cpu_profile": cProfile.Profile()
        }
        self.profiles[name]["cpu_profile"].enable()
    
    def stop_profile(self, name: str = None) -> Dict[str, Any]:
        """프로파일링 중지"""
        if name is None:
            name = self.current_profile
        
        if name not in self.profiles:
            return {}
        
        profile_data = self.profiles[name]
        profile_data["cpu_profile"].disable()
        
        # 시간 측정
        end_time = time.perf_counter()
        execution_time = end_time - profile_data["start_time"]
        
        # 메모리 측정
        memory_end = self._get_memory_usage()
        memory_delta = memory_end - profile_data["memory_start"]
        
        # CPU 프로파일 분석
        s = io.StringIO()
        stats = pstats.Stats(profile_data["cpu_profile"], stream=s)
        stats.sort_stats('cumulative')
        stats.print_stats(10)
        cpu_profile_text = s.getvalue()
        
        result = {
            "execution_time": execution_time,
            "memory_delta_mb": memory_delta,
            "cpu_profile": cpu_profile_text
        }
        
        return result
    
    def _get_memory_usage(self) -> float:
        """현재 메모리 사용량 (MB)"""
        try:
            import psutil
            import os
            process = psutil.Process(os.getpid())
            return process.memory_info().rss / 1024 / 1024
        except ImportError:
            return 0.0
    
    def profile_function(self, func: Callable, *args, **kwargs) -> Tuple[Any, Dict[str, Any]]:
        """함수 프로파일링"""
        profile_name = f"{func.__name__}_{int(time.time() * 1000)}"
        
        self.start_profile(profile_name)
        try:
            result = func(*args, **kwargs)
            return result, self.stop_profile(profile_name)
        except Exception as e:
            self.stop_profile(profile_name)
            raise e
    
    def benchmark_comparison(self, functions: Dict[str, Callable], 
                           test_data: Any, iterations: int = 100) -> Dict[str, Any]:
        """여러 함수 성능 비교"""
        results = {}
        
        for name, func in functions.items():
            times = []
            
            for _ in range(iterations):
                start_time = time.perf_counter()
                try:
                    func(test_data)
                    end_time = time.perf_counter()
                    times.append(end_time - start_time)
                except Exception as e:
                    print(f"Error in {name}: {e}")
                    break
            
            if times:
                results[name] = {
                    "mean_time": statistics.mean(times),
                    "median_time": statistics.median(times),
                    "std_dev": statistics.stdev(times) if len(times) > 1 else 0,
                    "min_time": min(times),
                    "max_time": max(times),
                    "iterations": len(times)
                }
        
        return results


class AdaptiveDataStructure:
    """적응적 데이터 구조
    
    사용 패턴에 따라 내부 구조를 동적으로 최적화
    """
    
    def __init__(self, initial_capacity: int = 16):
        self.data = []
        self.access_pattern = defaultdict(int)  # index -> access_count
        self.operation_count = 0
        self.reorganization_threshold = 1000
        
        # 다양한 내부 표현
        self.use_dict = False  # 스파스한 접근 패턴일 때
        self.dict_data = {}
        
        # 성능 통계
        self.stats = {
            "sequential_accesses": 0,
            "random_accesses": 0,
            "reorganizations": 0
        }
    
    def append(self, value: Any) -> None:
        """요소 추가"""
        if self.use_dict:
            self.dict_data[len(self.dict_data)] = value
        else:
            self.data.append(value)
        
        self.operation_count += 1
        self._check_reorganization()
    
    def get(self, index: int) -> Optional[Any]:
        """요소 조회"""
        self.access_pattern[index] += 1
        self.operation_count += 1
        
        # 접근 패턴 분석
        if index > 0:
            if abs(index - self._last_access_index) <= 2:
                self.stats["sequential_accesses"] += 1
            else:
                self.stats["random_accesses"] += 1
        
        self._last_access_index = index
        
        try:
            if self.use_dict:
                return self.dict_data.get(index)
            else:
                return self.data[index] if 0 <= index < len(self.data) else None
        except IndexError:
            return None
        
        self._check_reorganization()
    
    def set(self, index: int, value: Any) -> None:
        """요소 설정"""
        self.access_pattern[index] += 1
        self.operation_count += 1
        
        if self.use_dict:
            self.dict_data[index] = value
        else:
            if 0 <= index < len(self.data):
                self.data[index] = value
            elif index >= len(self.data):
                # 배열 확장
                self.data.extend([None] * (index - len(self.data) + 1))
                self.data[index] = value
        
        self._check_reorganization()
    
    def _check_reorganization(self) -> None:
        """재구성 필요성 체크"""
        if self.operation_count % self.reorganization_threshold == 0:
            self._analyze_and_reorganize()
    
    def _analyze_and_reorganize(self) -> None:
        """접근 패턴 분석 및 재구성"""
        if not self.access_pattern:
            return
        
        total_accesses = sum(self.access_pattern.values())
        accessed_indices = set(self.access_pattern.keys())
        
        # 전체 크기 대비 접근된 인덱스 비율
        max_index = max(accessed_indices) if accessed_indices else 0
        sparsity_ratio = len(accessed_indices) / max(1, max_index + 1)
        
        # 순차 접근 비율
        sequential_ratio = (self.stats["sequential_accesses"] / 
                           max(1, self.stats["sequential_accesses"] + self.stats["random_accesses"]))
        
        # 재구성 결정
        should_use_dict = sparsity_ratio < 0.3  # 30% 미만 밀도
        
        if should_use_dict != self.use_dict:
            self._reorganize_structure(should_use_dict)
            self.stats["reorganizations"] += 1
    
    def _reorganize_structure(self, use_dict: bool) -> None:
        """내부 구조 재구성"""
        if use_dict and not self.use_dict:
            # 배열 -> 딕셔너리
            self.dict_data = {i: value for i, value in enumerate(self.data) if value is not None}
            self.data = []
            self.use_dict = True
        
        elif not use_dict and self.use_dict:
            # 딕셔너리 -> 배열
            if self.dict_data:
                max_index = max(self.dict_data.keys())
                self.data = [None] * (max_index + 1)
                for index, value in self.dict_data.items():
                    self.data[index] = value
            else:
                self.data = []
            
            self.dict_data = {}
            self.use_dict = False
    
    def get_optimization_stats(self) -> Dict[str, Any]:
        """최적화 통계"""
        return {
            "current_structure": "dict" if self.use_dict else "array",
            "operation_count": self.operation_count,
            "unique_indices_accessed": len(self.access_pattern),
            "sequential_access_ratio": (self.stats["sequential_accesses"] / 
                                      max(1, self.stats["sequential_accesses"] + self.stats["random_accesses"])),
            "reorganizations": self.stats["reorganizations"],
            **self.stats
        }


def demonstrate_optimization_techniques():
    """최적화 기법 시연"""
    print("=" * 80)
    print("고급 최적화 기법과 성능 엔지니어링")
    print("=" * 80)
    
    # 1. 메모리 풀 시연
    print("\n1. 메모리 풀 최적화")
    print("-" * 50)
    
    memory_pool = MemoryPool(block_size=1024, initial_blocks=5)
    
    # 메모리 할당/해제 테스트
    allocated_blocks = []
    for i in range(10):
        block = memory_pool.allocate()
        allocated_blocks.append(block)
        # 블록에 데이터 쓰기
        for j in range(min(100, len(block))):
            block[j] = j % 256
    
    stats = memory_pool.get_stats()
    print(f"할당 후 상태:")
    print(f"  할당된 블록: {stats['allocated_blocks']}")
    print(f"  여유 블록: {stats['free_blocks']}")
    print(f"  메모리 사용량: {stats['memory_usage_mb']:.2f}MB")
    
    # 메모리 해제
    for block in allocated_blocks[:5]:
        memory_pool.deallocate(block)
    
    stats = memory_pool.get_stats()
    print(f"\n해제 후 상태:")
    print(f"  할당된 블록: {stats['allocated_blocks']}")
    print(f"  여유 블록: {stats['free_blocks']}")
    
    # 2. 캐시 최적화 배열
    print("\n2. 캐시 최적화 데이터 구조")
    print("-" * 50)
    
    cache_array = CacheOptimizedArray(capacity=10000, element_size=8)
    
    # 데이터 채우기
    for i in range(5000):
        cache_array.append(float(i))
    
    # 순차 접근 vs 랜덤 접근 성능 비교
    start_time = time.perf_counter()
    sequential_sum = cache_array.sequential_sum()
    sequential_time = time.perf_counter() - start_time
    
    # 랜덤 인덱스 생성
    random_indices = [random.randint(0, cache_array.size - 1) for _ in range(1000)]
    
    start_time = time.perf_counter()
    random_sum = cache_array.random_sum(random_indices)
    random_time = time.perf_counter() - start_time
    
    stats = cache_array.get_performance_stats()
    
    print(f"배열 크기: {stats['size']:,}")
    print(f"순차 접근 합계: {sequential_sum:,.0f} ({sequential_time:.4f}초)")
    print(f"랜덤 접근 합계: {random_sum:,.0f} ({random_time:.4f}초)")
    print(f"순차/랜덤 시간 비율: {random_time/sequential_time:.1f}x")
    print(f"추정 캐시 히트율: {stats['estimated_cache_hit_rate']:.1%}")
    
    # 블록 단위 연산 테스트
    start_time = time.perf_counter()
    cache_array.blocked_operation(lambda x: x * 2)  # 모든 요소에 2 곱하기
    blocked_time = time.perf_counter() - start_time
    
    print(f"블록 단위 연산 시간: {blocked_time:.4f}초")
    
    # 3. 브랜치 최적화 정렬
    print("\n3. 브랜치 최적화 정렬")
    print("-" * 50)
    
    # 테스트 데이터
    test_data = [random.randint(0, 1000) for _ in range(10000)]
    
    # 일반 정렬 vs 브랜치 최적화 정렬
    profiler = PerformanceProfiler()
    
    # 기본 정렬
    data_copy1 = test_data.copy()
    result1, profile1 = profiler.profile_function(sorted, data_copy1)
    
    # 계수 정렬 (브랜치 최적화)
    data_copy2 = test_data.copy()
    result2, profile2 = profiler.profile_function(
        BranchOptimizedSort.counting_sort_optimized, data_copy2, 1000
    )
    
    # 기수 정렬 (브랜치 최적화)
    data_copy3 = test_data.copy()
    result3, profile3 = profiler.profile_function(
        BranchOptimizedSort.radix_sort_optimized, data_copy3
    )
    
    print(f"정렬 결과 검증:")
    print(f"  기본 정렬: {'✓' if result1 == sorted(test_data) else '✗'}")
    print(f"  계수 정렬: {'✓' if result2 == sorted(test_data) else '✗'}")
    print(f"  기수 정렬: {'✓' if result3 == sorted(test_data) else '✗'}")
    
    print(f"\n실행 시간:")
    print(f"  기본 정렬: {profile1['execution_time']:.4f}초")
    print(f"  계수 정렬: {profile2['execution_time']:.4f}초")
    print(f"  기수 정렬: {profile3['execution_time']:.4f}초")
    
    # 4. 벡터화 연산
    print("\n4. 벡터화 연산")
    print("-" * 50)
    
    # 큰 벡터 생성
    vector_size = 100000
    vec_a = [random.uniform(-1, 1) for _ in range(vector_size)]
    vec_b = [random.uniform(-1, 1) for _ in range(vector_size)]
    
    # 일반적인 방법
    start_time = time.perf_counter()
    simple_result = [a + b for a, b in zip(vec_a, vec_b)]
    simple_time = time.perf_counter() - start_time
    
    # 벡터화된 방법
    start_time = time.perf_counter()
    vectorized_result = VectorizedOperations.vector_add(vec_a, vec_b)
    vectorized_time = time.perf_counter() - start_time
    
    # 내적 계산 비교
    start_time = time.perf_counter()
    simple_dot = sum(a * b for a, b in zip(vec_a, vec_b))
    simple_dot_time = time.perf_counter() - start_time
    
    start_time = time.perf_counter()
    optimized_dot = VectorizedOperations.dot_product_optimized(vec_a, vec_b)
    optimized_dot_time = time.perf_counter() - start_time
    
    print(f"벡터 크기: {vector_size:,}")
    print(f"벡터 덧셈:")
    print(f"  일반 방법: {simple_time:.4f}초")
    print(f"  벡터화: {vectorized_time:.4f}초 (가속비: {simple_time/vectorized_time:.1f}x)")
    
    print(f"내적 계산:")
    print(f"  일반 방법: {simple_dot:.6f} ({simple_dot_time:.4f}초)")
    print(f"  최적화: {optimized_dot:.6f} ({optimized_dot_time:.4f}초)")
    print(f"  가속비: {simple_dot_time/optimized_dot_time:.1f}x")
    
    # 5. 적응적 데이터 구조
    print("\n5. 적응적 데이터 구조")
    print("-" * 50)
    
    adaptive_ds = AdaptiveDataStructure()
    
    # 처음에는 순차적 접근 패턴
    print("순차 접근 패턴:")
    for i in range(100):
        adaptive_ds.append(f"data_{i}")
    
    for i in range(50):
        _ = adaptive_ds.get(i)
    
    stats1 = adaptive_ds.get_optimization_stats()
    print(f"  현재 구조: {stats1['current_structure']}")
    print(f"  순차 접근 비율: {stats1['sequential_access_ratio']:.1%}")
    
    # 이제 스파스한 접근 패턴
    print("\n스파스 접근 패턴:")
    sparse_indices = [1000, 5000, 10000, 50000]
    for idx in sparse_indices:
        adaptive_ds.set(idx, f"sparse_{idx}")
        _ = adaptive_ds.get(idx)
    
    # 재구성 트리거를 위해 많은 연산 수행
    for _ in range(1000):
        idx = random.choice(sparse_indices)
        _ = adaptive_ds.get(idx)
    
    stats2 = adaptive_ds.get_optimization_stats()
    print(f"  현재 구조: {stats2['current_structure']}")
    print(f"  재구성 횟수: {stats2['reorganizations']}")
    print(f"  고유 인덱스: {stats2['unique_indices_accessed']}")


def run_comprehensive_benchmark():
    """종합 성능 벤치마크"""
    print("\n" + "=" * 80)
    print("종합 성능 벤치마크")
    print("=" * 80)
    
    profiler = PerformanceProfiler()
    
    # 1. 정렬 알고리즘 비교
    print("\n1. 정렬 알고리즘 성능 비교")
    print("-" * 40)
    
    data_sizes = [1000, 10000, 100000]
    
    for size in data_sizes:
        test_data = [random.randint(0, size) for _ in range(size)]
        
        sort_functions = {
            "Python sorted": lambda data: sorted(data),
            "Counting Sort": lambda data: BranchOptimizedSort.counting_sort_optimized(data, size),
            "Radix Sort": lambda data: BranchOptimizedSort.radix_sort_optimized(data)
        }
        
        results = profiler.benchmark_comparison(sort_functions, test_data, iterations=5)
        
        print(f"\n데이터 크기: {size:,}")
        for name, stats in results.items():
            print(f"  {name:15s}: {stats['mean_time']:.4f}초 (±{stats['std_dev']:.4f})")
    
    # 2. 메모리 접근 패턴 비교
    print("\n2. 메모리 접근 패턴 성능")
    print("-" * 40)
    
    cache_array = CacheOptimizedArray(100000)
    for i in range(50000):
        cache_array.append(float(i))
    
    def sequential_access():
        total = 0.0
        for i in range(cache_array.size):
            total += cache_array.get(i)
        return total
    
    def random_access():
        indices = [random.randint(0, cache_array.size - 1) for _ in range(cache_array.size)]
        total = 0.0
        for idx in indices:
            total += cache_array.get(idx)
        return total
    
    def strided_access():
        total = 0.0
        stride = 7  # 소수를 사용하여 캐시 미스 증가
        for i in range(0, cache_array.size, stride):
            total += cache_array.get(i)
        return total
    
    access_patterns = {
        "Sequential": sequential_access,
        "Random": random_access,
        "Strided": strided_access
    }
    
    pattern_results = profiler.benchmark_comparison(access_patterns, None, iterations=3)
    
    for name, stats in pattern_results.items():
        print(f"  {name:12s}: {stats['mean_time']:.4f}초")
    
    # 3. 벡터화 연산 성능
    print("\n3. 벡터화 연산 성능")
    print("-" * 40)
    
    vector_sizes = [10000, 100000, 1000000]
    
    for size in vector_sizes:
        vec_a = [random.uniform(-1, 1) for _ in range(size)]
        vec_b = [random.uniform(-1, 1) for _ in range(size)]
        
        vector_functions = {
            "Simple Add": lambda data: [data[0][i] + data[1][i] for i in range(len(data[0]))],
            "Vectorized Add": lambda data: VectorizedOperations.vector_add(data[0], data[1]),
            "Simple Dot": lambda data: sum(data[0][i] * data[1][i] for i in range(len(data[0]))),
            "Optimized Dot": lambda data: VectorizedOperations.dot_product_optimized(data[0], data[1])
        }
        
        vector_results = profiler.benchmark_comparison(vector_functions, (vec_a, vec_b), iterations=3)
        
        print(f"\n벡터 크기: {size:,}")
        for name, stats in vector_results.items():
            print(f"  {name:15s}: {stats['mean_time']:.4f}초")
    
    # 4. 적응적 구조 효율성
    print("\n4. 적응적 데이터 구조 효율성")
    print("-" * 40)
    
    # 다양한 접근 패턴에서 성능 테스트
    access_patterns = [
        ("Dense Sequential", lambda ds, size: [ds.get(i) for i in range(size)]),
        ("Sparse Random", lambda ds, size: [ds.get(random.randint(0, size*10)) for _ in range(size//10)]),
        ("Clustered", lambda ds, size: [ds.get(i) for i in range(0, size, 10)] + 
                                       [ds.get(i) for i in range(size*5, size*5 + size//10)])
    ]
    
    for pattern_name, access_func in access_patterns:
        adaptive_ds = AdaptiveDataStructure()
        
        # 데이터 추가
        for i in range(1000):
            adaptive_ds.append(f"data_{i}")
        
        # 접근 패턴 실행
        start_time = time.perf_counter()
        access_func(adaptive_ds, 1000)
        access_time = time.perf_counter() - start_time
        
        stats = adaptive_ds.get_optimization_stats()
        
        print(f"  {pattern_name:15s}:")
        print(f"    시간: {access_time:.4f}초")
        print(f"    구조: {stats['current_structure']}")
        print(f"    재구성: {stats['reorganizations']}회")
    
    print(f"\n" + "=" * 80)
    print("Stage 7: 고도화 (Sophistication) 완료!")
    print("다음: Stage 8 - 공식화 (Formalization)")
    print("=" * 80)


if __name__ == "__main__":
    demonstrate_optimization_techniques()
    run_comprehensive_benchmark()