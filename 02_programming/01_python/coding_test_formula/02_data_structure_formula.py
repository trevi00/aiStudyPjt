"""
코딩테스트 공식집 - 2. 자료구조 선택 공식
Data Structure Selection Formula for Coding Tests
"""

import time
from collections import deque, defaultdict, OrderedDict, Counter
import heapq
from typing import List, Any, Dict, Set, Tuple
import random


class DataStructureFormula:
    """자료구조 선택 공식과 시간복잡도"""
    
    @staticmethod
    def get_operation_complexity() -> Dict[str, Dict[str, str]]:
        """자료구조별 연산 시간복잡도 정리"""
        return {
            "List": {
                "접근": "O(1)",
                "검색": "O(N)",
                "삽입(끝)": "O(1)",
                "삽입(중간)": "O(N)",
                "삭제(끝)": "O(1)",
                "삭제(중간)": "O(N)",
                "용도": "순차 데이터, 인덱스 접근"
            },
            "Deque": {
                "접근": "O(N)",
                "검색": "O(N)",
                "삽입(양끝)": "O(1)",
                "삽입(중간)": "O(N)",
                "삭제(양끝)": "O(1)",
                "삭제(중간)": "O(N)",
                "용도": "큐, 스택, 양방향 작업"
            },
            "Set": {
                "접근": "-",
                "검색": "O(1)",
                "삽입": "O(1)",
                "삭제": "O(1)",
                "용도": "중복 제거, 빠른 존재 확인"
            },
            "Dict": {
                "접근": "O(1)",
                "검색": "O(1)",
                "삽입": "O(1)",
                "삭제": "O(1)",
                "용도": "키-값 매핑, 빠른 조회"
            },
            "Heap": {
                "최소값": "O(1)",
                "삽입": "O(log N)",
                "삭제": "O(log N)",
                "용도": "우선순위 큐, 정렬"
            }
        }
    
    @staticmethod
    def recommend_structure(requirement: str) -> str:
        """요구사항에 따른 자료구조 추천"""
        recommendations = {
            "빠른 양끝 삽입/삭제": "deque",
            "빠른 검색": "set 또는 dict",
            "키-값 저장": "dict",
            "중복 제거": "set",
            "우선순위 관리": "heapq",
            "순서 유지 + 빠른 검색": "OrderedDict",
            "빈도 계산": "Counter",
            "스택": "list 또는 deque",
            "큐": "deque",
            "인덱스 접근": "list"
        }
        return recommendations.get(requirement, "list (기본)")


class DataStructureExamples:
    """자료구조별 실제 사용 예제"""
    
    @staticmethod
    def list_example():
        """리스트 활용 예제"""
        print("\n📋 List 활용")
        print("-" * 40)
        
        # 기본 연산
        arr = []
        arr.append(1)  # O(1)
        arr.extend([2, 3, 4])  # O(K)
        arr.insert(2, 10)  # O(N)
        arr.pop()  # O(1)
        arr.remove(10)  # O(N)
        
        print(f"리스트: {arr}")
        print(f"인덱스 접근 arr[0]: {arr[0]}")  # O(1)
        print(f"슬라이싱 arr[1:3]: {arr[1:3]}")  # O(K)
        
        # 리스트 컴프리헨션
        squares = [x**2 for x in range(5)]
        print(f"제곱수: {squares}")
        
        return arr
    
    @staticmethod
    def deque_example():
        """덱 활용 예제"""
        print("\n🔄 Deque 활용")
        print("-" * 40)
        
        dq = deque([1, 2, 3])
        
        # 양끝 연산 O(1)
        dq.appendleft(0)  # 왼쪽 삽입
        dq.append(4)      # 오른쪽 삽입
        print(f"덱: {list(dq)}")
        
        left = dq.popleft()   # 왼쪽 제거
        right = dq.pop()      # 오른쪽 제거
        print(f"popleft: {left}, pop: {right}")
        print(f"남은 덱: {list(dq)}")
        
        # 회전
        dq.rotate(1)  # 오른쪽 회전
        print(f"rotate(1): {list(dq)}")
        
        return dq
    
    @staticmethod
    def set_example():
        """셋 활용 예제"""
        print("\n🎯 Set 활용")
        print("-" * 40)
        
        # 중복 제거
        numbers = [1, 2, 2, 3, 3, 3, 4]
        unique = set(numbers)
        print(f"중복 제거: {unique}")
        
        # 집합 연산
        set1 = {1, 2, 3, 4}
        set2 = {3, 4, 5, 6}
        
        print(f"교집합: {set1 & set2}")
        print(f"합집합: {set1 | set2}")
        print(f"차집합: {set1 - set2}")
        print(f"대칭차: {set1 ^ set2}")
        
        # O(1) 멤버십 테스트
        print(f"3 in set1: {3 in set1}")
        
        return unique
    
    @staticmethod
    def dict_example():
        """딕셔너리 활용 예제"""
        print("\n📚 Dict 활용")
        print("-" * 40)
        
        # 기본 사용
        freq = {}
        words = ["apple", "banana", "apple", "cherry", "banana", "apple"]
        
        for word in words:
            freq[word] = freq.get(word, 0) + 1
        
        print(f"빈도수: {freq}")
        
        # defaultdict 활용
        dd = defaultdict(list)
        pairs = [("fruit", "apple"), ("fruit", "banana"), ("color", "red")]
        
        for key, value in pairs:
            dd[key].append(value)
        
        print(f"defaultdict: {dict(dd)}")
        
        # Counter 활용
        counter = Counter(words)
        print(f"Counter: {counter}")
        print(f"가장 흔한 2개: {counter.most_common(2)}")
        
        return freq
    
    @staticmethod
    def heap_example():
        """힙 활용 예제"""
        print("\n🏔️ Heap 활용")
        print("-" * 40)
        
        # 최소 힙
        min_heap = []
        numbers = [3, 1, 4, 1, 5, 9, 2, 6]
        
        for num in numbers:
            heapq.heappush(min_heap, num)  # O(log N)
        
        print(f"힙 구조: {min_heap}")
        
        # 최소값 추출
        smallest = heapq.heappop(min_heap)  # O(log N)
        print(f"최소값: {smallest}")
        print(f"남은 힙: {min_heap}")
        
        # 최대 힙 (음수 변환)
        max_heap = []
        for num in numbers:
            heapq.heappush(max_heap, -num)
        
        largest = -heapq.heappop(max_heap)
        print(f"최대값: {largest}")
        
        # nlargest, nsmallest
        print(f"상위 3개: {heapq.nlargest(3, numbers)}")
        print(f"하위 3개: {heapq.nsmallest(3, numbers)}")
        
        return min_heap


class ProblemPatterns:
    """문제 유형별 자료구조 선택 패턴"""
    
    @staticmethod
    def sliding_window_pattern():
        """슬라이딩 윈도우 패턴"""
        print("\n🪟 슬라이딩 윈도우 패턴")
        print("-" * 40)
        
        def max_sum_subarray(arr: List[int], k: int) -> int:
            """크기 k인 부분배열의 최대 합"""
            if len(arr) < k:
                return 0
            
            # 첫 윈도우
            window_sum = sum(arr[:k])
            max_sum = window_sum
            
            # 슬라이딩
            for i in range(k, len(arr)):
                window_sum = window_sum - arr[i-k] + arr[i]
                max_sum = max(max_sum, window_sum)
            
            return max_sum
        
        arr = [1, 4, 2, 10, 23, 3, 1, 0, 20]
        k = 4
        result = max_sum_subarray(arr, k)
        print(f"배열: {arr}")
        print(f"크기 {k}인 부분배열 최대 합: {result}")
        
        # deque를 활용한 슬라이딩 윈도우
        def sliding_window_maximum(nums: List[int], k: int) -> List[int]:
            """슬라이딩 윈도우 최대값"""
            dq = deque()
            result = []
            
            for i, num in enumerate(nums):
                # 윈도우 벗어난 인덱스 제거
                while dq and dq[0] <= i - k:
                    dq.popleft()
                
                # 현재값보다 작은 값들 제거
                while dq and nums[dq[-1]] < num:
                    dq.pop()
                
                dq.append(i)
                
                if i >= k - 1:
                    result.append(nums[dq[0]])
            
            return result
        
        nums = [1, 3, -1, -3, 5, 3, 6, 7]
        k = 3
        result = sliding_window_maximum(nums, k)
        print(f"\n슬라이딩 윈도우 최대값:")
        print(f"배열: {nums}, k={k}")
        print(f"결과: {result}")
    
    @staticmethod
    def two_pointer_pattern():
        """투 포인터 패턴"""
        print("\n👆 투 포인터 패턴")
        print("-" * 40)
        
        def two_sum_sorted(arr: List[int], target: int) -> Tuple[int, int]:
            """정렬된 배열에서 합이 target인 두 수 찾기"""
            left, right = 0, len(arr) - 1
            
            while left < right:
                current_sum = arr[left] + arr[right]
                if current_sum == target:
                    return (left, right)
                elif current_sum < target:
                    left += 1
                else:
                    right -= 1
            
            return (-1, -1)
        
        arr = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        target = 10
        result = two_sum_sorted(arr, target)
        print(f"배열: {arr}")
        print(f"합이 {target}인 인덱스: {result}")
        if result != (-1, -1):
            print(f"값: {arr[result[0]]} + {arr[result[1]]} = {target}")
    
    @staticmethod
    def monotonic_stack_pattern():
        """단조 스택 패턴"""
        print("\n📊 단조 스택 패턴")
        print("-" * 40)
        
        def next_greater_element(arr: List[int]) -> List[int]:
            """각 원소의 다음 큰 원소 찾기"""
            n = len(arr)
            result = [-1] * n
            stack = []  # 인덱스 저장
            
            for i in range(n):
                while stack and arr[stack[-1]] < arr[i]:
                    idx = stack.pop()
                    result[idx] = arr[i]
                stack.append(i)
            
            return result
        
        arr = [2, 1, 2, 4, 3]
        result = next_greater_element(arr)
        print(f"배열: {arr}")
        print(f"다음 큰 원소: {result}")
        
        for i, (val, next_val) in enumerate(zip(arr, result)):
            print(f"  {val} → {next_val}")


def benchmark_data_structures():
    """자료구조 성능 벤치마크"""
    print("\n" + "=" * 60)
    print("자료구조 성능 비교")
    print("=" * 60)
    
    n = 10000
    
    # 1. 삽입 성능 비교
    print("\n1. 삽입 성능 (N=10,000)")
    print("-" * 40)
    
    # List append
    start = time.perf_counter()
    lst = []
    for i in range(n):
        lst.append(i)
    list_time = time.perf_counter() - start
    
    # Deque append
    start = time.perf_counter()
    dq = deque()
    for i in range(n):
        dq.append(i)
    deque_time = time.perf_counter() - start
    
    # Set add
    start = time.perf_counter()
    st = set()
    for i in range(n):
        st.add(i)
    set_time = time.perf_counter() - start
    
    print(f"List append:  {list_time*1000:.2f} ms")
    print(f"Deque append: {deque_time*1000:.2f} ms")
    print(f"Set add:      {set_time*1000:.2f} ms")
    
    # 2. 검색 성능 비교
    print("\n2. 검색 성능 (N=10,000)")
    print("-" * 40)
    
    search_items = random.sample(range(n), 100)
    
    # List search
    start = time.perf_counter()
    for item in search_items:
        _ = item in lst
    list_search = time.perf_counter() - start
    
    # Set search
    start = time.perf_counter()
    for item in search_items:
        _ = item in st
    set_search = time.perf_counter() - start
    
    print(f"List in:  {list_search*1000:.4f} ms")
    print(f"Set in:   {set_search*1000:.4f} ms")
    print(f"속도 차이: {list_search/set_search:.1f}배")
    
    # 3. 양끝 삽입/삭제 비교
    print("\n3. 양끝 작업 성능")
    print("-" * 40)
    
    # List
    lst = list(range(1000))
    start = time.perf_counter()
    for _ in range(100):
        lst.insert(0, 0)  # 앞에 삽입
    list_front = time.perf_counter() - start
    
    # Deque
    dq = deque(range(1000))
    start = time.perf_counter()
    for _ in range(100):
        dq.appendleft(0)  # 앞에 삽입
    deque_front = time.perf_counter() - start
    
    print(f"List insert(0):   {list_front*1000:.4f} ms")
    print(f"Deque appendleft: {deque_front*1000:.4f} ms")
    print(f"속도 차이: {list_front/deque_front:.1f}배")


def demonstrate_data_structure_formula():
    """자료구조 선택 공식 시연"""
    
    print("=" * 80)
    print("코딩테스트 자료구조 선택 공식")
    print("=" * 80)
    
    formula = DataStructureFormula()
    
    # 1. 자료구조별 시간복잡도
    print("\n1. 자료구조별 연산 시간복잡도")
    print("-" * 60)
    
    complexities = formula.get_operation_complexity()
    for structure, ops in complexities.items():
        print(f"\n{structure}:")
        for op, complexity in ops.items():
            print(f"  {op:12}: {complexity}")
    
    # 2. 요구사항별 추천
    print("\n2. 요구사항별 자료구조 추천")
    print("-" * 60)
    
    requirements = [
        "빠른 양끝 삽입/삭제",
        "빠른 검색",
        "키-값 저장",
        "중복 제거",
        "우선순위 관리",
        "스택",
        "큐"
    ]
    
    for req in requirements:
        recommendation = formula.recommend_structure(req)
        print(f"{req:20} → {recommendation}")
    
    # 3. 실제 사용 예제
    print("\n3. 자료구조 실제 사용 예제")
    print("-" * 60)
    
    examples = DataStructureExamples()
    examples.list_example()
    examples.deque_example()
    examples.set_example()
    examples.dict_example()
    examples.heap_example()
    
    # 4. 문제 패턴별 활용
    print("\n4. 문제 패턴별 자료구조 활용")
    print("-" * 60)
    
    patterns = ProblemPatterns()
    patterns.sliding_window_pattern()
    patterns.two_pointer_pattern()
    patterns.monotonic_stack_pattern()
    
    # 5. 성능 벤치마크
    benchmark_data_structures()
    
    # 6. 실전 팁
    print("\n5. 자료구조 선택 실전 팁")
    print("-" * 60)
    print("""
    ✅ 검색이 많으면 set/dict 사용
    ✅ 양끝 작업이 많으면 deque 사용
    ✅ 정렬 유지가 필요하면 heapq 사용
    ✅ 빈도 계산은 Counter 사용
    ✅ 기본값이 필요하면 defaultdict 사용
    ✅ 파이썬의 list는 동적 배열 (vector)
    ✅ 메모리가 중요하면 generator 고려
    """)


if __name__ == "__main__":
    demonstrate_data_structure_formula()