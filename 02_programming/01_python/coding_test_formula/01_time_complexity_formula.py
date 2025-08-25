"""
코딩테스트 공식집 - 1. 시간복잡도 빠른 판단법
Time Complexity Quick Reference for Coding Tests
"""

import time
import random
from typing import List, Callable, Tuple


class TimeComplexityFormula:
    """시간복잡도 판단 공식과 예제"""
    
    @staticmethod
    def analyze_input_size(n: int, time_limit: float = 1.0) -> str:
        """
        입력 크기에 따른 허용 가능한 시간복잡도 판단
        
        Args:
            n: 입력 크기
            time_limit: 시간 제한 (초)
        
        Returns:
            허용 가능한 시간복잡도
        """
        # 1초 = 약 10^8 연산 기준
        operations_limit = time_limit * 10**8
        
        if n <= 10:
            return "O(N!) 가능 - 완전탐색, 순열"
        elif n <= 20:
            return "O(2^N) 가능 - 비트마스크, 부분집합"
        elif n <= 100:
            return "O(N^4) 가능"
        elif n <= 500:
            return "O(N^3) 가능 - 3중 반복문"
        elif n <= 5000:
            return "O(N^2) 가능 - 2중 반복문"
        elif n <= 100000:
            return "O(N log N) 가능 - 정렬, 분할정복"
        elif n <= 1000000:
            return "O(N) 가능 - 선형 탐색"
        else:
            return "O(log N) 또는 O(1) 필요 - 이진탐색, 해시"
    
    @staticmethod
    def calculate_operations(n: int, complexity: str) -> int:
        """
        시간복잡도별 연산 횟수 계산
        
        Args:
            n: 입력 크기
            complexity: 시간복잡도 표기
        
        Returns:
            예상 연산 횟수
        """
        complexity_map = {
            "O(1)": 1,
            "O(log N)": int(n.bit_length()),  # log2(n)
            "O(N)": n,
            "O(N log N)": n * int(n.bit_length()),
            "O(N^2)": n * n,
            "O(N^3)": n * n * n,
            "O(2^N)": 2 ** min(n, 20),  # 방지용 제한
            "O(N!)": 1  # 계산 생략
        }
        
        return complexity_map.get(complexity, n)
    
    @staticmethod
    def estimate_runtime(n: int, complexity: str) -> str:
        """
        예상 실행 시간 계산
        
        Args:
            n: 입력 크기
            complexity: 시간복잡도
        
        Returns:
            예상 실행 시간
        """
        operations = TimeComplexityFormula.calculate_operations(n, complexity)
        seconds = operations / 10**8  # 1초 = 10^8 연산
        
        if seconds < 0.001:
            return f"{seconds*1000000:.2f} 마이크로초"
        elif seconds < 1:
            return f"{seconds*1000:.2f} 밀리초"
        elif seconds < 60:
            return f"{seconds:.2f} 초"
        elif seconds < 3600:
            return f"{seconds/60:.2f} 분"
        else:
            return f"{seconds/3600:.2f} 시간"


class ComplexityExamples:
    """시간복잡도별 실제 코드 예제"""
    
    @staticmethod
    def o_1_example(arr: List[int]) -> int:
        """O(1) - 상수 시간"""
        if not arr:
            return -1
        return arr[0]  # 인덱스 접근
    
    @staticmethod
    def o_logn_example(arr: List[int], target: int) -> int:
        """O(log N) - 이진 탐색"""
        left, right = 0, len(arr) - 1
        
        while left <= right:
            mid = (left + right) // 2
            if arr[mid] == target:
                return mid
            elif arr[mid] < target:
                left = mid + 1
            else:
                right = mid - 1
        return -1
    
    @staticmethod
    def o_n_example(arr: List[int]) -> int:
        """O(N) - 선형 탐색"""
        max_val = float('-inf')
        for num in arr:
            max_val = max(max_val, num)
        return max_val
    
    @staticmethod
    def o_nlogn_example(arr: List[int]) -> List[int]:
        """O(N log N) - 정렬"""
        return sorted(arr)
    
    @staticmethod
    def o_n2_example(arr: List[int]) -> int:
        """O(N^2) - 2중 반복문"""
        count = 0
        n = len(arr)
        for i in range(n):
            for j in range(i + 1, n):
                if arr[i] > arr[j]:
                    count += 1
        return count
    
    @staticmethod
    def o_n3_example(arr: List[int]) -> int:
        """O(N^3) - 3중 반복문"""
        n = len(arr)
        count = 0
        for i in range(n):
            for j in range(i + 1, n):
                for k in range(j + 1, n):
                    if arr[i] + arr[j] > arr[k]:
                        count += 1
        return count
    
    @staticmethod
    def o_2n_example(arr: List[int]) -> List[List[int]]:
        """O(2^N) - 모든 부분집합"""
        n = len(arr)
        result = []
        
        for mask in range(1 << n):  # 2^n
            subset = []
            for i in range(n):
                if mask & (1 << i):
                    subset.append(arr[i])
            result.append(subset)
        
        return result


class ComplexityPractice:
    """시간복잡도 연습 문제"""
    
    @staticmethod
    def analyze_code_complexity() -> None:
        """코드 시간복잡도 분석 연습"""
        
        print("=" * 60)
        print("시간복잡도 분석 연습")
        print("=" * 60)
        
        # 예제 1
        print("\n예제 1:")
        print("""
for i in range(n):
    for j in range(n):
        print(i, j)
        """)
        print("답: O(N^2) - 2중 반복문")
        
        # 예제 2
        print("\n예제 2:")
        print("""
for i in range(n):
    for j in range(i, n):
        print(i, j)
        """)
        print("답: O(N^2) - N + (N-1) + ... + 1 = N(N+1)/2")
        
        # 예제 3
        print("\n예제 3:")
        print("""
i = n
while i > 0:
    print(i)
    i = i // 2
        """)
        print("답: O(log N) - 매번 절반으로 감소")
        
        # 예제 4
        print("\n예제 4:")
        print("""
for i in range(n):
    j = 1
    while j < n:
        print(i, j)
        j = j * 2
        """)
        print("답: O(N log N) - N번 반복 × log N번 반복")
        
        # 예제 5
        print("\n예제 5:")
        print("""
def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)
        """)
        print("답: O(2^N) - 각 호출이 2개의 재귀 호출")


def benchmark_complexities():
    """시간복잡도별 실제 실행 시간 벤치마크"""
    
    print("\n" + "=" * 60)
    print("시간복잡도별 실행 시간 비교")
    print("=" * 60)
    
    sizes = [10, 100, 1000, 10000]
    examples = ComplexityExamples()
    
    for n in sizes:
        arr = list(range(n))
        random.shuffle(arr)
        
        print(f"\n입력 크기 N = {n:,}")
        print("-" * 40)
        
        # O(1)
        start = time.perf_counter()
        examples.o_1_example(arr)
        elapsed = time.perf_counter() - start
        print(f"O(1):      {elapsed*1000:.6f} ms")
        
        # O(log N)
        sorted_arr = sorted(arr)
        start = time.perf_counter()
        examples.o_logn_example(sorted_arr, n//2)
        elapsed = time.perf_counter() - start
        print(f"O(log N):  {elapsed*1000:.6f} ms")
        
        # O(N)
        start = time.perf_counter()
        examples.o_n_example(arr)
        elapsed = time.perf_counter() - start
        print(f"O(N):      {elapsed*1000:.6f} ms")
        
        # O(N log N)
        if n <= 10000:
            start = time.perf_counter()
            examples.o_nlogn_example(arr)
            elapsed = time.perf_counter() - start
            print(f"O(N log N): {elapsed*1000:.6f} ms")
        
        # O(N^2)
        if n <= 1000:
            start = time.perf_counter()
            examples.o_n2_example(arr[:min(n, 100)])
            elapsed = time.perf_counter() - start
            print(f"O(N^2):    {elapsed*1000:.6f} ms (N=100)")
        
        # O(2^N)
        if n <= 20:
            start = time.perf_counter()
            examples.o_2n_example(arr[:min(n, 10)])
            elapsed = time.perf_counter() - start
            print(f"O(2^N):    {elapsed*1000:.6f} ms (N=10)")


def demonstrate_time_complexity_formula():
    """시간복잡도 공식 시연"""
    
    print("=" * 80)
    print("코딩테스트 시간복잡도 빠른 판단 공식")
    print("=" * 80)
    
    formula = TimeComplexityFormula()
    
    # 1. 입력 크기별 허용 복잡도
    print("\n1. 입력 크기별 허용 시간복잡도 (1초 기준)")
    print("-" * 60)
    
    test_sizes = [10, 20, 100, 500, 5000, 100000, 1000000, 10000000]
    for n in test_sizes:
        allowed = formula.analyze_input_size(n)
        print(f"N = {n:>10,}: {allowed}")
    
    # 2. 예상 실행 시간 계산
    print("\n2. 시간복잡도별 예상 실행 시간")
    print("-" * 60)
    
    n = 1000000
    complexities = ["O(1)", "O(log N)", "O(N)", "O(N log N)", "O(N^2)"]
    
    print(f"입력 크기 N = {n:,}")
    for complexity in complexities:
        runtime = formula.estimate_runtime(n, complexity)
        operations = formula.calculate_operations(n, complexity)
        print(f"{complexity:10}: {operations:>15,} 연산 → {runtime}")
    
    # 3. 실전 팁
    print("\n3. 코딩테스트 시간복잡도 실전 팁")
    print("-" * 60)
    print("""
    ✅ 파이썬 기준 1초 = 약 10^8 연산
    ✅ PyPy3 사용시 2-10배 빠름
    ✅ 입력 크기 확인이 최우선
    ✅ 시간 제한이 2초면 연산 횟수 2배 허용
    ✅ 메모리 제한도 함께 고려 (공간복잡도)
    """)
    
    # 4. 복잡도 분석 연습
    ComplexityPractice.analyze_code_complexity()
    
    # 5. 벤치마크
    benchmark_complexities()


if __name__ == "__main__":
    demonstrate_time_complexity_formula()