"""
코딩테스트 공식집 - 3. 정렬 알고리즘 선택 공식
Sorting Algorithm Selection Formula for Coding Tests
"""

import time
import random
import heapq
from typing import List, Any, Tuple
from collections import Counter


class SortingFormula:
    """정렬 알고리즘 선택 공식"""
    
    @staticmethod
    def select_sorting_algorithm(n: int, constraints: dict) -> str:
        """
        상황에 따른 최적 정렬 알고리즘 선택
        
        Args:
            n: 데이터 크기
            constraints: 제약 조건 (stable, memory, range 등)
        
        Returns:
            추천 정렬 알고리즘
        """
        if constraints.get("nearly_sorted", False):
            return "삽입 정렬 - O(N) best case"
        
        if constraints.get("k_smallest", 0) > 0:
            k = constraints["k_smallest"]
            return f"부분 정렬 - heapq.nsmallest({k}) - O(N log K)"
        
        if constraints.get("integer_range"):
            range_size = constraints["integer_range"]
            if range_size < n:
                return f"계수 정렬 - O(N + {range_size})"
        
        if constraints.get("stable", False):
            return "병합 정렬 - O(N log N) 안정 정렬"
        
        if constraints.get("memory_limited", False):
            return "힙 정렬 - O(N log N) in-place"
        
        return "팀소트 (Python sorted) - O(N log N)"
    
    @staticmethod
    def get_sorting_complexity() -> dict:
        """정렬 알고리즘별 시간/공간 복잡도"""
        return {
            "버블 정렬": {
                "시간(최선)": "O(N)",
                "시간(평균)": "O(N²)",
                "시간(최악)": "O(N²)",
                "공간": "O(1)",
                "안정성": "안정",
                "특징": "구현 간단, 실전 X"
            },
            "삽입 정렬": {
                "시간(최선)": "O(N)",
                "시간(평균)": "O(N²)",
                "시간(최악)": "O(N²)",
                "공간": "O(1)",
                "안정성": "안정",
                "특징": "거의 정렬된 데이터에 최적"
            },
            "선택 정렬": {
                "시간(최선)": "O(N²)",
                "시간(평균)": "O(N²)",
                "시간(최악)": "O(N²)",
                "공간": "O(1)",
                "안정성": "불안정",
                "특징": "메모리 효율적"
            },
            "퀵 정렬": {
                "시간(최선)": "O(N log N)",
                "시간(평균)": "O(N log N)",
                "시간(최악)": "O(N²)",
                "공간": "O(log N)",
                "안정성": "불안정",
                "특징": "평균적으로 가장 빠름"
            },
            "병합 정렬": {
                "시간(최선)": "O(N log N)",
                "시간(평균)": "O(N log N)",
                "시간(최악)": "O(N log N)",
                "공간": "O(N)",
                "안정성": "안정",
                "특징": "안정적인 성능"
            },
            "힙 정렬": {
                "시간(최선)": "O(N log N)",
                "시간(평균)": "O(N log N)",
                "시간(최악)": "O(N log N)",
                "공간": "O(1)",
                "안정성": "불안정",
                "특징": "메모리 효율적"
            },
            "계수 정렬": {
                "시간(최선)": "O(N + K)",
                "시간(평균)": "O(N + K)",
                "시간(최악)": "O(N + K)",
                "공간": "O(K)",
                "안정성": "안정",
                "특징": "정수 범위 제한 시 최적"
            },
            "기수 정렬": {
                "시간(최선)": "O(d × N)",
                "시간(평균)": "O(d × N)",
                "시간(최악)": "O(d × N)",
                "공간": "O(N + K)",
                "안정성": "안정",
                "특징": "자릿수 기반 정렬"
            },
            "팀소트": {
                "시간(최선)": "O(N)",
                "시간(평균)": "O(N log N)",
                "시간(최악)": "O(N log N)",
                "공간": "O(N)",
                "안정성": "안정",
                "특징": "Python 기본 정렬"
            }
        }


class SortingImplementations:
    """정렬 알고리즘 구현"""
    
    @staticmethod
    def bubble_sort(arr: List[int]) -> List[int]:
        """버블 정렬 - O(N²)"""
        arr = arr.copy()
        n = len(arr)
        
        for i in range(n):
            swapped = False
            for j in range(n - 1 - i):
                if arr[j] > arr[j + 1]:
                    arr[j], arr[j + 1] = arr[j + 1], arr[j]
                    swapped = True
            if not swapped:  # 최적화: 교환 없으면 종료
                break
        
        return arr
    
    @staticmethod
    def insertion_sort(arr: List[int]) -> List[int]:
        """삽입 정렬 - O(N²), 거의 정렬된 경우 O(N)"""
        arr = arr.copy()
        
        for i in range(1, len(arr)):
            key = arr[i]
            j = i - 1
            
            while j >= 0 and arr[j] > key:
                arr[j + 1] = arr[j]
                j -= 1
            
            arr[j + 1] = key
        
        return arr
    
    @staticmethod
    def selection_sort(arr: List[int]) -> List[int]:
        """선택 정렬 - O(N²)"""
        arr = arr.copy()
        n = len(arr)
        
        for i in range(n):
            min_idx = i
            for j in range(i + 1, n):
                if arr[j] < arr[min_idx]:
                    min_idx = j
            
            arr[i], arr[min_idx] = arr[min_idx], arr[i]
        
        return arr
    
    @staticmethod
    def quick_sort(arr: List[int]) -> List[int]:
        """퀵 정렬 - O(N log N) 평균"""
        if len(arr) <= 1:
            return arr
        
        pivot = arr[len(arr) // 2]
        left = [x for x in arr if x < pivot]
        middle = [x for x in arr if x == pivot]
        right = [x for x in arr if x > pivot]
        
        return SortingImplementations.quick_sort(left) + middle + SortingImplementations.quick_sort(right)
    
    @staticmethod
    def merge_sort(arr: List[int]) -> List[int]:
        """병합 정렬 - O(N log N) 안정"""
        if len(arr) <= 1:
            return arr
        
        mid = len(arr) // 2
        left = SortingImplementations.merge_sort(arr[:mid])
        right = SortingImplementations.merge_sort(arr[mid:])
        
        return SortingImplementations._merge(left, right)
    
    @staticmethod
    def _merge(left: List[int], right: List[int]) -> List[int]:
        """병합 과정"""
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
    
    @staticmethod
    def heap_sort(arr: List[int]) -> List[int]:
        """힙 정렬 - O(N log N) in-place"""
        arr = arr.copy()
        heapq.heapify(arr)
        return [heapq.heappop(arr) for _ in range(len(arr))]
    
    @staticmethod
    def counting_sort(arr: List[int], max_val: int = None) -> List[int]:
        """계수 정렬 - O(N + K)"""
        if not arr:
            return []
        
        if max_val is None:
            max_val = max(arr)
        min_val = min(arr)
        
        # 음수 처리를 위한 오프셋
        range_size = max_val - min_val + 1
        count = [0] * range_size
        
        # 카운팅
        for num in arr:
            count[num - min_val] += 1
        
        # 재구성
        result = []
        for i, cnt in enumerate(count):
            result.extend([i + min_val] * cnt)
        
        return result
    
    @staticmethod
    def radix_sort(arr: List[int]) -> List[int]:
        """기수 정렬 - O(d × N)"""
        if not arr:
            return []
        
        # 양수만 처리 (음수는 별도 처리 필요)
        arr = arr.copy()
        max_num = max(arr)
        exp = 1
        
        while max_num // exp > 0:
            arr = SortingImplementations._counting_sort_by_digit(arr, exp)
            exp *= 10
        
        return arr
    
    @staticmethod
    def _counting_sort_by_digit(arr: List[int], exp: int) -> List[int]:
        """특정 자릿수 기준 계수 정렬"""
        n = len(arr)
        output = [0] * n
        count = [0] * 10
        
        for num in arr:
            index = (num // exp) % 10
            count[index] += 1
        
        for i in range(1, 10):
            count[i] += count[i - 1]
        
        for i in range(n - 1, -1, -1):
            index = (arr[i] // exp) % 10
            output[count[index] - 1] = arr[i]
            count[index] -= 1
        
        return output


class SpecialSortingPatterns:
    """특수 정렬 패턴"""
    
    @staticmethod
    def k_smallest_elements(arr: List[int], k: int) -> List[int]:
        """K개의 최소값 찾기"""
        print(f"\n📊 K개 최소값 찾기 (K={k})")
        print("-" * 40)
        
        # 방법 1: 전체 정렬 - O(N log N)
        method1 = sorted(arr)[:k]
        
        # 방법 2: 힙 사용 - O(N log K)
        method2 = heapq.nsmallest(k, arr)
        
        # 방법 3: 퀵셀렉트 - O(N) 평균
        # (구현 복잡도 때문에 생략)
        
        print(f"원본 배열: {arr[:10]}...")
        print(f"방법1 (정렬): {method1}")
        print(f"방법2 (힙):   {method2}")
        
        return method2
    
    @staticmethod
    def custom_sort_example():
        """커스텀 정렬 예제"""
        print("\n🎯 커스텀 정렬 예제")
        print("-" * 40)
        
        # 1. 다중 키 정렬
        students = [
            ("Alice", 85, 20),
            ("Bob", 85, 22),
            ("Charlie", 90, 21),
            ("David", 85, 19)
        ]
        
        # 점수 내림차순, 나이 오름차순
        sorted_students = sorted(students, key=lambda x: (-x[1], x[2]))
        print("학생 정렬 (점수↓, 나이↑):")
        for name, score, age in sorted_students:
            print(f"  {name}: 점수={score}, 나이={age}")
        
        # 2. 문자열 커스텀 정렬
        words = ["abc", "ab", "a", "abcd", "abd"]
        
        # 길이순, 사전순
        sorted_words = sorted(words, key=lambda x: (len(x), x))
        print(f"\n단어 정렬 (길이, 사전): {sorted_words}")
        
        # 3. 절대값 정렬
        numbers = [-4, -2, 0, 1, 3, -5]
        sorted_abs = sorted(numbers, key=abs)
        print(f"\n절대값 정렬: {sorted_abs}")
        
        return sorted_students
    
    @staticmethod
    def nearly_sorted_optimization():
        """거의 정렬된 데이터 최적화"""
        print("\n🔄 거의 정렬된 데이터 처리")
        print("-" * 40)
        
        # 거의 정렬된 배열 생성
        n = 1000
        arr = list(range(n))
        
        # 일부만 섞기
        for _ in range(10):
            i, j = random.randint(0, n-1), random.randint(0, n-1)
            arr[i], arr[j] = arr[j], arr[i]
        
        # 삽입 정렬 vs 퀵 정렬 비교
        start = time.perf_counter()
        sorted1 = SortingImplementations.insertion_sort(arr[:100])
        insertion_time = time.perf_counter() - start
        
        start = time.perf_counter()
        sorted2 = SortingImplementations.quick_sort(arr[:100])
        quick_time = time.perf_counter() - start
        
        print(f"삽입 정렬: {insertion_time*1000:.4f} ms")
        print(f"퀵 정렬:   {quick_time*1000:.4f} ms")
        print(f"삽입 정렬이 {quick_time/insertion_time:.2f}배 빠름")
    
    @staticmethod
    def stable_sort_example():
        """안정 정렬 예제"""
        print("\n🔒 안정 정렬 중요성")
        print("-" * 40)
        
        # (값, 원래 순서) 튜플
        data = [(3, 'a'), (1, 'b'), (3, 'c'), (2, 'd'), (3, 'e')]
        
        # 안정 정렬 (병합 정렬)
        stable_sorted = sorted(data, key=lambda x: x[0])
        
        print("원본: ", data)
        print("안정: ", stable_sorted)
        print("주목: 값이 3인 원소들의 순서 유지 (a→c→e)")
        
        return stable_sorted


def benchmark_sorting_algorithms():
    """정렬 알고리즘 성능 벤치마크"""
    print("\n" + "=" * 60)
    print("정렬 알고리즘 성능 비교")
    print("=" * 60)
    
    sizes = [100, 500, 1000]
    impl = SortingImplementations()
    
    for n in sizes:
        print(f"\n데이터 크기: N = {n}")
        print("-" * 40)
        
        # 랜덤 데이터
        arr = [random.randint(1, 1000) for _ in range(n)]
        
        algorithms = [
            ("Python sorted", sorted),
            ("퀵 정렬", impl.quick_sort),
            ("병합 정렬", impl.merge_sort),
            ("힙 정렬", impl.heap_sort),
        ]
        
        if n <= 100:
            algorithms.extend([
                ("삽입 정렬", impl.insertion_sort),
                ("버블 정렬", impl.bubble_sort),
            ])
        
        if max(arr) < 10000:
            algorithms.append(("계수 정렬", impl.counting_sort))
        
        for name, func in algorithms:
            start = time.perf_counter()
            result = func(arr.copy())
            elapsed = time.perf_counter() - start
            
            print(f"{name:12}: {elapsed*1000:.4f} ms")


def demonstrate_sorting_formula():
    """정렬 알고리즘 선택 공식 시연"""
    
    print("=" * 80)
    print("코딩테스트 정렬 알고리즘 선택 공식")
    print("=" * 80)
    
    formula = SortingFormula()
    
    # 1. 정렬 알고리즘 복잡도
    print("\n1. 정렬 알고리즘별 복잡도")
    print("-" * 60)
    
    complexities = formula.get_sorting_complexity()
    for algo, info in complexities.items():
        print(f"\n{algo}:")
        for key, value in info.items():
            print(f"  {key:10}: {value}")
    
    # 2. 상황별 알고리즘 선택
    print("\n2. 상황별 최적 정렬 알고리즘")
    print("-" * 60)
    
    scenarios = [
        (10000, {"nearly_sorted": True}, "거의 정렬된 데이터"),
        (100000, {"k_smallest": 10}, "상위 K개만 필요"),
        (10000, {"integer_range": 100}, "정수 범위 제한"),
        (50000, {"stable": True}, "안정 정렬 필요"),
        (100000, {"memory_limited": True}, "메모리 제한"),
        (100000, {}, "일반적인 경우")
    ]
    
    for n, constraints, description in scenarios:
        recommendation = formula.select_sorting_algorithm(n, constraints)
        print(f"{description:20} → {recommendation}")
    
    # 3. 정렬 구현 예제
    print("\n3. 주요 정렬 알고리즘 구현")
    print("-" * 60)
    
    arr = [64, 34, 25, 12, 22, 11, 90]
    print(f"원본 배열: {arr}")
    
    impl = SortingImplementations()
    print(f"버블 정렬: {impl.bubble_sort(arr)}")
    print(f"삽입 정렬: {impl.insertion_sort(arr)}")
    print(f"퀵 정렬:   {impl.quick_sort(arr)}")
    print(f"병합 정렬: {impl.merge_sort(arr)}")
    print(f"힙 정렬:   {impl.heap_sort(arr)}")
    print(f"계수 정렬: {impl.counting_sort(arr)}")
    
    # 4. 특수 정렬 패턴
    print("\n4. 특수 정렬 패턴")
    print("-" * 60)
    
    patterns = SpecialSortingPatterns()
    
    # K개 최소값
    arr = [random.randint(1, 100) for _ in range(20)]
    patterns.k_smallest_elements(arr, 5)
    
    # 커스텀 정렬
    patterns.custom_sort_example()
    
    # 거의 정렬된 데이터
    patterns.nearly_sorted_optimization()
    
    # 안정 정렬
    patterns.stable_sort_example()
    
    # 5. 성능 벤치마크
    benchmark_sorting_algorithms()
    
    # 6. 실전 팁
    print("\n5. 정렬 알고리즘 실전 팁")
    print("-" * 60)
    print("""
    ✅ 기본: sorted() 또는 sort() 사용
    ✅ 부분 정렬: heapq.nlargest/nsmallest
    ✅ 커스텀 정렬: key 파라미터 활용
    ✅ 다중 키: tuple로 우선순위 지정
    ✅ 역순: reverse=True 또는 음수 변환
    ✅ 안정성 필요: sorted() 사용 (팀소트)
    ✅ 정수 범위 작으면 계수 정렬 고려
    """)


if __name__ == "__main__":
    demonstrate_sorting_formula()