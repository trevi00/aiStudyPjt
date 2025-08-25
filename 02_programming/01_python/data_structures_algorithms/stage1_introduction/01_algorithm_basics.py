"""
데이터 구조와 알고리즘 1단계: 입문 (Introduction)
Week 1 - 알고리즘 기초와 시간복잡도 이해

학습 목표:
1. 알고리즘의 정의와 중요성 이해
2. 시간복잡도와 공간복잡도 기본 개념
3. Big-O 표기법 입문
4. 파이썬 내장 자료구조 복습
"""

import time
import sys
from typing import List, Any


class AlgorithmBasics:
    """알고리즘 기초 개념을 학습하기 위한 클래스"""
    
    def __init__(self):
        self.examples_run = []
    
    def what_is_algorithm(self):
        """알고리즘의 정의와 특성"""
        print("=== 알고리즘이란? ===")
        print("1. 정의: 문제를 해결하기 위한 명확하고 체계적인 절차")
        print("2. 특성:")
        print("   - 입력(Input): 0개 이상의 입력값")
        print("   - 출력(Output): 1개 이상의 출력값")
        print("   - 명확성(Definiteness): 각 단계가 명확히 정의됨")
        print("   - 유한성(Finiteness): 유한한 단계 후 종료")
        print("   - 효율성(Effectiveness): 실행 가능한 연산들로 구성")
        print()
        
        # 간단한 알고리즘 예시: 최댓값 찾기
        numbers = [3, 1, 4, 1, 5, 9, 2, 6, 5]
        print(f"예시 - 리스트에서 최댓값 찾기: {numbers}")
        max_value = self.find_maximum(numbers)
        print(f"최댓값: {max_value}")
        print()
        
        self.examples_run.append("what_is_algorithm")
    
    def find_maximum(self, numbers: List[int]) -> int:
        """리스트에서 최댓값을 찾는 알고리즘"""
        if not numbers:
            return None
        
        max_val = numbers[0]  # 첫 번째 원소를 최댓값으로 가정
        
        for num in numbers[1:]:  # 나머지 원소들과 비교
            if num > max_val:
                max_val = num
        
        return max_val
    
    def time_complexity_intro(self):
        """시간복잡도 기초 개념"""
        print("=== 시간복잡도 (Time Complexity) ===")
        print("정의: 알고리즘의 실행 시간이 입력 크기에 따라 어떻게 변하는지")
        print("측정 방법: 기본 연산의 실행 횟수를 센다")
        print()
        
        # 실제 시간 측정 예시
        sizes = [100, 1000, 10000]
        
        for size in sizes:
            test_list = list(range(size))
            
            # 선형 탐색 시간 측정
            start_time = time.time()
            self.linear_search(test_list, size - 1)  # 마지막 원소 탐색
            end_time = time.time()
            
            print(f"크기 {size:5d}: {(end_time - start_time) * 1000:.4f} ms")
        
        print()
        self.examples_run.append("time_complexity_intro")
    
    def linear_search(self, arr: List[int], target: int) -> int:
        """선형 탐색 알고리즘 - O(n) 시간복잡도"""
        for i in range(len(arr)):
            if arr[i] == target:
                return i
        return -1
    
    def space_complexity_intro(self):
        """공간복잡도 기초 개념"""
        print("=== 공간복잡도 (Space Complexity) ===")
        print("정의: 알고리즘이 실행되는 동안 사용하는 메모리 공간의 양")
        print("구성 요소:")
        print("1. 고정 공간: 코드 저장, 단순 변수, 고정 크기 구성 요소")
        print("2. 가변 공간: 동적 할당되는 공간, 재귀 호출 스택 등")
        print()
        
        # 공간복잡도 예시
        n = 5
        
        # O(1) 공간복잡도 - 상수 공간
        result1 = self.constant_space_example(n)
        print(f"상수 공간 알고리즘 결과: {result1}")
        
        # O(n) 공간복잡도 - 선형 공간
        result2 = self.linear_space_example(n)
        print(f"선형 공간 알고리즘 결과: {result2}")
        
        print()
        self.examples_run.append("space_complexity_intro")
    
    def constant_space_example(self, n: int) -> int:
        """O(1) 공간복잡도 예시 - 팩토리얼 계산 (반복)"""
        result = 1
        for i in range(1, n + 1):
            result *= i
        return result
    
    def linear_space_example(self, n: int) -> List[int]:
        """O(n) 공간복잡도 예시 - 피보나치 수열 저장"""
        if n <= 0:
            return []
        elif n == 1:
            return [1]
        
        fib_sequence = [1, 1]
        for i in range(2, n):
            fib_sequence.append(fib_sequence[i-1] + fib_sequence[i-2])
        
        return fib_sequence
    
    def big_o_notation(self):
        """Big-O 표기법 입문"""
        print("=== Big-O 표기법 ===")
        print("정의: 알고리즘의 성능을 수학적으로 표현하는 방법")
        print("특징: 최악의 경우 성능을 나타내며, 입력 크기가 클 때의 동작을 중시")
        print()
        
        print("주요 Big-O 표기법 (성능 순서):")
        complexities = [
            ("O(1)", "상수 시간", "배열 인덱스 접근"),
            ("O(log n)", "로그 시간", "이진 탐색"),
            ("O(n)", "선형 시간", "배열 순회"),
            ("O(n log n)", "선형로그 시간", "효율적인 정렬"),
            ("O(n²)", "제곱 시간", "중첩 반복문"),
            ("O(2ⁿ)", "지수 시간", "부분집합 생성"),
            ("O(n!)", "팩토리얼 시간", "순열 생성")
        ]
        
        for notation, description, example in complexities:
            print(f"{notation:12} - {description:12} - 예: {example}")
        
        print()
        
        # 실제 복잡도 비교 예시
        self.demonstrate_complexities()
        
        self.examples_run.append("big_o_notation")
    
    def demonstrate_complexities(self):
        """다양한 시간복잡도 실증"""
        print("=== 시간복잡도 실증 ===")
        n = 1000
        arr = list(range(n))
        
        # O(1) - 상수 시간
        start = time.time()
        value = arr[500]  # 직접 접근
        end = time.time()
        print(f"O(1) - 배열 접근: {(end - start) * 1000000:.2f} μs")
        
        # O(log n) - 로그 시간 (이진 탐색)
        start = time.time()
        self.binary_search(arr, 500)
        end = time.time()
        print(f"O(log n) - 이진 탐색: {(end - start) * 1000000:.2f} μs")
        
        # O(n) - 선형 시간
        start = time.time()
        self.linear_search(arr, 500)
        end = time.time()
        print(f"O(n) - 선형 탐색: {(end - start) * 1000000:.2f} μs")
        
        # O(n²) - 제곱 시간 (작은 배열로 테스트)
        small_arr = list(range(100))
        start = time.time()
        self.bubble_sort(small_arr.copy())
        end = time.time()
        print(f"O(n²) - 버블 정렬: {(end - start) * 1000:.2f} ms")
        
        print()
    
    def binary_search(self, arr: List[int], target: int) -> int:
        """이진 탐색 - O(log n) 시간복잡도"""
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
    
    def bubble_sort(self, arr: List[int]) -> List[int]:
        """버블 정렬 - O(n²) 시간복잡도"""
        n = len(arr)
        for i in range(n):
            for j in range(0, n - i - 1):
                if arr[j] > arr[j + 1]:
                    arr[j], arr[j + 1] = arr[j + 1], arr[j]
        return arr
    
    def python_built_in_review(self):
        """파이썬 내장 자료구조 복습"""
        print("=== 파이썬 내장 자료구조 복습 ===")
        
        # 1. 리스트 (List)
        print("1. 리스트 (List):")
        my_list = [1, 2, 3, 4, 5]
        print(f"   생성: {my_list}")
        print(f"   접근: my_list[0] = {my_list[0]}")
        print(f"   수정: my_list[0] = 10")
        my_list[0] = 10
        print(f"   결과: {my_list}")
        print(f"   추가: append(6) = {my_list + [6] if my_list.append(6) is None else my_list}")
        print()
        
        # 2. 튜플 (Tuple)
        print("2. 튜플 (Tuple):")
        my_tuple = (1, 2, 3, 4, 5)
        print(f"   생성: {my_tuple}")
        print(f"   접근: my_tuple[0] = {my_tuple[0]}")
        print("   특징: 불변(immutable)")
        print()
        
        # 3. 딕셔너리 (Dictionary)
        print("3. 딕셔너리 (Dictionary):")
        my_dict = {"name": "Alice", "age": 25, "city": "Seoul"}
        print(f"   생성: {my_dict}")
        print(f"   접근: my_dict['name'] = {my_dict['name']}")
        print(f"   수정: my_dict['age'] = 26")
        my_dict['age'] = 26
        print(f"   결과: {my_dict}")
        print()
        
        # 4. 집합 (Set)
        print("4. 집합 (Set):")
        my_set = {1, 2, 3, 4, 5, 5}  # 중복 제거
        print(f"   생성: {my_set}")
        print(f"   특징: 중복 없음, 순서 없음")
        print(f"   합집합: {my_set | {6, 7}}")
        print(f"   교집합: {my_set & {3, 4, 6, 7}}")
        print()
        
        # 시간복잡도 비교
        print("=== 자료구조별 시간복잡도 ===")
        complexities = [
            ("자료구조", "접근", "탐색", "삽입", "삭제"),
            ("List", "O(1)", "O(n)", "O(1)", "O(n)"),
            ("Tuple", "O(1)", "O(n)", "N/A", "N/A"),
            ("Dict", "O(1)", "O(1)", "O(1)", "O(1)"),
            ("Set", "N/A", "O(1)", "O(1)", "O(1)")
        ]
        
        for row in complexities:
            print(f"{row[0]:10} | {row[1]:6} | {row[2]:6} | {row[3]:6} | {row[4]:6}")
        
        print()
        self.examples_run.append("python_built_in_review")
    
    def practical_examples(self):
        """실제 문제 해결 예시"""
        print("=== 실제 문제 해결 예시 ===")
        
        # 문제 1: 두 수의 합
        print("문제 1: 배열에서 두 수의 합이 target이 되는 인덱스 찾기")
        nums = [2, 7, 11, 15]
        target = 9
        result = self.two_sum(nums, target)
        print(f"입력: {nums}, target: {target}")
        print(f"출력: {result}")
        print(f"검증: {nums[result[0]]} + {nums[result[1]]} = {nums[result[0]] + nums[result[1]]}")
        print()
        
        # 문제 2: 문자열 뒤집기
        print("문제 2: 문자열 뒤집기")
        text = "hello world"
        reversed_text = self.reverse_string(text)
        print(f"입력: '{text}'")
        print(f"출력: '{reversed_text}'")
        print()
        
        # 문제 3: 팩토리얼 계산 (반복 vs 재귀)
        print("문제 3: 팩토리얼 계산 비교")
        n = 5
        iter_result = self.factorial_iterative(n)
        recur_result = self.factorial_recursive(n)
        print(f"입력: {n}")
        print(f"반복법: {iter_result}")
        print(f"재귀법: {recur_result}")
        print()
        
        self.examples_run.append("practical_examples")
    
    def two_sum(self, nums: List[int], target: int) -> List[int]:
        """두 수의 합 문제 - O(n) 해시맵 솔루션"""
        seen = {}
        for i, num in enumerate(nums):
            complement = target - num
            if complement in seen:
                return [seen[complement], i]
            seen[num] = i
        return []
    
    def reverse_string(self, s: str) -> str:
        """문자열 뒤집기 - 여러 방법"""
        # 방법 1: 슬라이싱 (파이썬스럽고 효율적)
        return s[::-1]
    
    def factorial_iterative(self, n: int) -> int:
        """팩토리얼 - 반복적 구현"""
        result = 1
        for i in range(1, n + 1):
            result *= i
        return result
    
    def factorial_recursive(self, n: int) -> int:
        """팩토리얼 - 재귀적 구현"""
        if n <= 1:
            return 1
        return n * self.factorial_recursive(n - 1)
    
    def run_all_examples(self):
        """모든 예시 실행"""
        print("🌱 데이터 구조와 알고리즘 1단계: 입문")
        print("=" * 50)
        
        self.what_is_algorithm()
        self.time_complexity_intro()
        self.space_complexity_intro()
        self.big_o_notation()
        self.python_built_in_review()
        self.practical_examples()
        
        print("=" * 50)
        print(f"완료된 예시들: {', '.join(self.examples_run)}")
        print("🎉 1단계 입문 과정을 완료했습니다!")
        print("다음 단계: 2단계 기초 - 기본 자료구조와 정렬 알고리즘")


# 실습용 테스트 함수들
def test_algorithm_performance():
    """알고리즘 성능 테스트"""
    print("\n=== 성능 테스트 ===")
    
    # 데이터 크기별 성능 비교
    sizes = [100, 1000, 10000]
    
    for size in sizes:
        data = list(range(size, 0, -1))  # 역순 정렬된 데이터
        
        print(f"\n데이터 크기: {size}")
        
        # 선형 탐색
        start = time.time()
        linear_search_time = 0
        for _ in range(10):  # 10번 반복 측정
            start = time.time()
            target = size // 2
            for i, val in enumerate(data):
                if val == target:
                    break
            linear_search_time += time.time() - start
        
        print(f"선형 탐색 평균: {linear_search_time * 100:.4f} ms")


if __name__ == "__main__":
    # 메인 실행부
    algorithm_basics = AlgorithmBasics()
    algorithm_basics.run_all_examples()
    
    # 성능 테스트 실행
    test_algorithm_performance()
    
    print("\n🚀 다음 단계를 위한 준비:")
    print("1. 시간복잡도 분석 연습하기")
    print("2. 다양한 알고리즘 구현해보기")
    print("3. 성능 측정 및 비교하기")
    print("4. 2단계 기초 과정으로 진행 준비")