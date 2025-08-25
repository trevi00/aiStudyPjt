"""
데이터 구조와 알고리즘 2단계: 기초 (Basics)
Week 1-2 - 기본 자료구조: 배열과 리스트

학습 목표:
1. 배열과 리스트의 차이점과 특성 이해
2. 동적 배열의 구현 원리
3. 리스트 연산의 시간복잡도 분석
4. 실제 문제 해결에 리스트 활용
"""

import time
import sys
from typing import List, Any, Optional, Generic, TypeVar

T = TypeVar('T')


class DynamicArray(Generic[T]):
    """동적 배열 구현 클래스"""
    
    def __init__(self, initial_capacity: int = 10):
        self._capacity = initial_capacity
        self._size = 0
        self._data = [None] * self._capacity
    
    def __len__(self) -> int:
        """배열의 크기 반환"""
        return self._size
    
    def __getitem__(self, index: int) -> T:
        """인덱스로 요소 접근"""
        if not 0 <= index < self._size:
            raise IndexError("Index out of range")
        return self._data[index]
    
    def __setitem__(self, index: int, value: T) -> None:
        """인덱스로 요소 설정"""
        if not 0 <= index < self._size:
            raise IndexError("Index out of range")
        self._data[index] = value
    
    def append(self, value: T) -> None:
        """배열 끝에 요소 추가 - O(1) amortized"""
        if self._size >= self._capacity:
            self._resize(2 * self._capacity)
        
        self._data[self._size] = value
        self._size += 1
    
    def insert(self, index: int, value: T) -> None:
        """특정 위치에 요소 삽입 - O(n)"""
        if not 0 <= index <= self._size:
            raise IndexError("Index out of range")
        
        if self._size >= self._capacity:
            self._resize(2 * self._capacity)
        
        # 요소들을 오른쪽으로 이동
        for i in range(self._size, index, -1):
            self._data[i] = self._data[i - 1]
        
        self._data[index] = value
        self._size += 1
    
    def remove(self, value: T) -> bool:
        """값으로 요소 제거 - O(n)"""
        for i in range(self._size):
            if self._data[i] == value:
                self.pop(i)
                return True
        return False
    
    def pop(self, index: int = -1) -> T:
        """특정 위치의 요소 제거 및 반환 - O(n) 또는 O(1)"""
        if self._size == 0:
            raise IndexError("Pop from empty array")
        
        if index == -1:
            index = self._size - 1
        
        if not 0 <= index < self._size:
            raise IndexError("Index out of range")
        
        value = self._data[index]
        
        # 요소들을 왼쪽으로 이동
        for i in range(index, self._size - 1):
            self._data[i] = self._data[i + 1]
        
        self._size -= 1
        
        # 공간 절약을 위한 축소
        if self._size < self._capacity // 4:
            self._resize(max(10, self._capacity // 2))
        
        return value
    
    def _resize(self, new_capacity: int) -> None:
        """배열 크기 조정 - O(n)"""
        old_data = self._data
        self._capacity = new_capacity
        self._data = [None] * self._capacity
        
        for i in range(self._size):
            self._data[i] = old_data[i]
    
    def __str__(self) -> str:
        """문자열 표현"""
        elements = [str(self._data[i]) for i in range(self._size)]
        return f"[{', '.join(elements)}]"
    
    def get_capacity(self) -> int:
        """현재 용량 반환"""
        return self._capacity


class ArrayListAnalyzer:
    """배열과 리스트 분석 클래스"""
    
    def __init__(self):
        self.examples_run = []
    
    def array_vs_list_concept(self):
        """배열과 리스트의 개념적 차이"""
        print("=== 배열 vs 리스트 ===")
        print()
        
        print("📋 배열 (Array):")
        print("- 정의: 동일한 타입의 요소들이 메모리에 연속적으로 저장된 자료구조")
        print("- 특징: 고정 크기, 타입 제한, 메모리 효율성")
        print("- 접근: 인덱스를 통한 직접 접근 O(1)")
        print("- 예시: int arr[100]; // C 스타일 정적 배열")
        print()
        
        print("📋 리스트 (List):")
        print("- 정의: 요소들의 순서가 있는 컬렉션")
        print("- 특징: 동적 크기, 타입 자유, 유연성")
        print("- 구현: 동적 배열, 연결 리스트 등")
        print("- 예시: Python list, Java ArrayList")
        print()
        
        # 파이썬 리스트 내부 구조 설명
        print("🐍 파이썬 리스트의 내부 구조:")
        print("- 동적 배열(Dynamic Array)로 구현")
        print("- 객체 참조(reference)의 배열")
        print("- 필요시 자동으로 크기 조정")
        print()
        
        self.demonstrate_memory_layout()
        self.examples_run.append("array_vs_list_concept")
    
    def demonstrate_memory_layout(self):
        """메모리 레이아웃 시연"""
        print("=== 메모리 레이아웃 시연 ===")
        
        # 정수 리스트
        int_list = [1, 2, 3, 4, 5]
        print(f"정수 리스트: {int_list}")
        print(f"각 요소의 메모리 주소:")
        for i, val in enumerate(int_list):
            print(f"  index {i}: id={id(val):,}")
        print()
        
        # 혼합 타입 리스트
        mixed_list = [1, "hello", [1, 2], 3.14]
        print(f"혼합 리스트: {mixed_list}")
        print(f"각 요소의 타입과 주소:")
        for i, val in enumerate(mixed_list):
            print(f"  index {i}: {type(val).__name__}, id={id(val):,}")
        print()
        
        # 시스템 정보
        print(f"시스템 정보:")
        print(f"- 정수 캐싱 범위: -5 ~ 256 (CPython 기준)")
        print(f"- 포인터 크기: {sys.getsizeof(None)} bytes")
        print()
    
    def time_complexity_analysis(self):
        """시간복잡도 상세 분석"""
        print("=== 시간복잡도 상세 분석 ===")
        
        operations = [
            ("접근 (Access)", "arr[i]", "O(1)", "인덱스 계산으로 직접 접근"),
            ("탐색 (Search)", "x in arr", "O(n)", "선형 탐색 필요"),
            ("삽입 (Insert)", "arr.insert(i, x)", "O(n)", "요소들 이동 필요"),
            ("삭제 (Delete)", "arr.pop(i)", "O(n)", "요소들 이동 필요"),
            ("끝에 추가", "arr.append(x)", "O(1)*", "amortized, 가끔 O(n)"),
            ("끝에서 제거", "arr.pop()", "O(1)", "마지막 요소 제거"),
        ]
        
        print(f"{'연산':15} | {'코드':20} | {'복잡도':8} | {'설명':20}")
        print("-" * 70)
        
        for op_name, code, complexity, description in operations:
            print(f"{op_name:15} | {code:20} | {complexity:8} | {description}")
        
        print()
        print("* amortized: 평균적으로는 O(1)이지만, 가끔 resize로 인해 O(n)")
        print()
        
        self.demonstrate_time_complexity()
        self.examples_run.append("time_complexity_analysis")
    
    def demonstrate_time_complexity(self):
        """실제 시간복잡도 측정"""
        print("=== 시간복잡도 실측 ===")
        
        sizes = [1000, 5000, 10000]
        
        for size in sizes:
            test_list = list(range(size))
            
            print(f"\n데이터 크기: {size:,}")
            
            # 1. 접근 시간 (O(1))
            start = time.time()
            for _ in range(1000):
                _ = test_list[size // 2]
            access_time = time.time() - start
            print(f"  접근 (1000회): {access_time * 1000:.4f} ms")
            
            # 2. 선형 탐색 (O(n))
            start = time.time()
            target = size - 1  # 최악의 경우
            _ = test_list.index(target)
            search_time = time.time() - start
            print(f"  탐색 (최악):   {search_time * 1000:.4f} ms")
            
            # 3. 중간 삽입 (O(n))
            temp_list = test_list.copy()
            start = time.time()
            temp_list.insert(size // 2, -1)
            insert_time = time.time() - start
            print(f"  중간 삽입:     {insert_time * 1000:.4f} ms")
            
            # 4. 끝에 추가 (O(1))
            temp_list = test_list.copy()
            start = time.time()
            for _ in range(100):
                temp_list.append(-1)
            append_time = time.time() - start
            print(f"  끝에 추가(100): {append_time * 1000:.4f} ms")
    
    def dynamic_array_demo(self):
        """동적 배열 구현 시연"""
        print("=== 동적 배열 구현 시연 ===")
        
        # 커스텀 동적 배열 사용
        arr = DynamicArray[int](initial_capacity=4)
        print(f"초기 상태: {arr}, 용량: {arr.get_capacity()}")
        
        # 요소 추가
        print("\n📈 요소 추가 과정:")
        for i in range(10):
            arr.append(i * 2)
            print(f"append({i * 2:2d}): {arr}, 크기: {len(arr)}, 용량: {arr.get_capacity()}")
            
            # 용량 증가 시점 표시
            if len(arr) in [4, 8]:
                print("    ↳ 🔄 용량 증가 발생!")
        
        print(f"\n최종 상태: {arr}")
        print(f"크기: {len(arr)}, 용량: {arr.get_capacity()}")
        
        # 중간 삽입
        print(f"\n📍 중간 삽입:")
        print(f"삽입 전: {arr}")
        arr.insert(5, 99)
        print(f"insert(5, 99): {arr}")
        
        # 요소 제거
        print(f"\n🗑️ 요소 제거:")
        removed = arr.pop(5)
        print(f"pop(5) → {removed}: {arr}")
        
        removed = arr.remove(14)
        print(f"remove(14) → {removed}: {arr}")
        
        self.examples_run.append("dynamic_array_demo")
    
    def practical_problems(self):
        """실제 문제 해결"""
        print("=== 실제 문제 해결 ===")
        
        # 문제 1: 두 정렬된 배열 병합
        print("문제 1: 두 정렬된 배열 병합")
        arr1 = [1, 3, 5, 7, 9]
        arr2 = [2, 4, 6, 8, 10]
        merged = self.merge_sorted_arrays(arr1, arr2)
        print(f"배열1: {arr1}")
        print(f"배열2: {arr2}")
        print(f"병합:  {merged}")
        print()
        
        # 문제 2: 배열에서 중복 제거
        print("문제 2: 정렬된 배열에서 중복 제거")
        arr_with_duplicates = [1, 1, 2, 2, 3, 4, 4, 5]
        unique_length = self.remove_duplicates(arr_with_duplicates)
        print(f"원본:     {[1, 1, 2, 2, 3, 4, 4, 5]}")
        print(f"중복제거: {arr_with_duplicates[:unique_length]}")
        print(f"새 길이: {unique_length}")
        print()
        
        # 문제 3: 배열 회전
        print("문제 3: 배열 회전")
        arr_to_rotate = [1, 2, 3, 4, 5, 6, 7]
        k = 3
        print(f"원본:        {[1, 2, 3, 4, 5, 6, 7]}")
        self.rotate_array(arr_to_rotate, k)
        print(f"{k}칸 오른쪽:   {arr_to_rotate}")
        print()
        
        # 문제 4: 최대 부분 배열 합
        print("문제 4: 최대 부분 배열 합 (Kadane's Algorithm)")
        arr_for_max_sum = [-2, 1, -3, 4, -1, 2, 1, -5, 4]
        max_sum = self.max_subarray_sum(arr_for_max_sum)
        print(f"배열: {arr_for_max_sum}")
        print(f"최대 부분 배열 합: {max_sum}")
        print("설명: [4, -1, 2, 1] 부분이 최대합 6을 가짐")
        print()
        
        self.examples_run.append("practical_problems")
    
    def merge_sorted_arrays(self, arr1: List[int], arr2: List[int]) -> List[int]:
        """두 정렬된 배열 병합 - O(n + m)"""
        result = []
        i = j = 0
        
        while i < len(arr1) and j < len(arr2):
            if arr1[i] <= arr2[j]:
                result.append(arr1[i])
                i += 1
            else:
                result.append(arr2[j])
                j += 1
        
        # 남은 요소들 추가
        result.extend(arr1[i:])
        result.extend(arr2[j:])
        
        return result
    
    def remove_duplicates(self, arr: List[int]) -> int:
        """정렬된 배열에서 중복 제거 - O(n)"""
        if not arr:
            return 0
        
        write_index = 1
        
        for read_index in range(1, len(arr)):
            if arr[read_index] != arr[read_index - 1]:
                arr[write_index] = arr[read_index]
                write_index += 1
        
        return write_index
    
    def rotate_array(self, arr: List[int], k: int) -> None:
        """배열을 k칸 오른쪽으로 회전 - O(n)"""
        if not arr or k == 0:
            return
        
        n = len(arr)
        k = k % n  # k가 n보다 큰 경우 처리
        
        # 배열 뒤집기 기법 사용
        self.reverse_array(arr, 0, n - 1)      # 전체 뒤집기
        self.reverse_array(arr, 0, k - 1)      # 앞 k개 뒤집기
        self.reverse_array(arr, k, n - 1)      # 뒤 n-k개 뒤집기
    
    def reverse_array(self, arr: List[int], start: int, end: int) -> None:
        """배열의 일부분 뒤집기"""
        while start < end:
            arr[start], arr[end] = arr[end], arr[start]
            start += 1
            end -= 1
    
    def max_subarray_sum(self, arr: List[int]) -> int:
        """최대 부분 배열 합 - Kadane's Algorithm O(n)"""
        if not arr:
            return 0
        
        max_sum = current_sum = arr[0]
        
        for num in arr[1:]:
            current_sum = max(num, current_sum + num)
            max_sum = max(max_sum, current_sum)
        
        return max_sum
    
    def memory_efficiency_demo(self):
        """메모리 효율성 시연"""
        print("=== 메모리 효율성 시연 ===")
        
        # 다양한 크기의 리스트 메모리 사용량
        sizes = [10, 100, 1000, 10000]
        
        for size in sizes:
            # 정수 리스트
            int_list = list(range(size))
            int_memory = sys.getsizeof(int_list)
            
            # 문자열 리스트
            str_list = [f"item_{i}" for i in range(size)]
            str_memory = sys.getsizeof(str_list)
            
            print(f"크기 {size:5d}: 정수 리스트 {int_memory:6d}bytes, "
                  f"문자열 리스트 {str_memory:6d}bytes")
        
        print()
        print("📊 메모리 효율성 팁:")
        print("1. 가능하면 적절한 초기 크기로 리스트 생성")
        print("2. 불필요한 요소는 즉시 제거")
        print("3. 대용량 데이터는 제너레이터 고려")
        print("4. 숫자 데이터는 array 모듈 고려")
        print()
        
        # array 모듈과 비교
        try:
            import array
            
            # 파이썬 리스트
            py_list = list(range(1000))
            py_memory = sys.getsizeof(py_list)
            
            # array 모듈
            int_array = array.array('i', range(1000))
            array_memory = sys.getsizeof(int_array)
            
            print(f"메모리 비교 (1000개 정수):")
            print(f"  Python list: {py_memory:,} bytes")
            print(f"  array.array: {array_memory:,} bytes")
            print(f"  절약률: {(1 - array_memory/py_memory)*100:.1f}%")
            
        except ImportError:
            print("array 모듈을 사용할 수 없습니다.")
        
        print()
        self.examples_run.append("memory_efficiency_demo")
    
    def run_all_examples(self):
        """모든 예시 실행"""
        print("🔨 데이터 구조와 알고리즘 2단계: 기초 - 배열과 리스트")
        print("=" * 60)
        
        self.array_vs_list_concept()
        self.time_complexity_analysis()
        self.dynamic_array_demo()
        self.practical_problems()
        self.memory_efficiency_demo()
        
        print("=" * 60)
        print(f"완료된 예시들: {', '.join(self.examples_run)}")
        print("🎉 배열과 리스트 학습을 완료했습니다!")
        print()
        print("🚀 다음 학습 내용:")
        print("- 스택과 큐")
        print("- 연결 리스트")
        print("- 기본 정렬 알고리즘")


def benchmark_operations():
    """배열 연산 벤치마크"""
    print("\n=== 배열 연산 벤치마크 ===")
    
    sizes = [1000, 10000, 100000]
    
    for size in sizes:
        print(f"\n📊 크기: {size:,}")
        
        # 리스트 생성
        start = time.time()
        test_list = list(range(size))
        creation_time = time.time() - start
        print(f"  생성 시간:   {creation_time * 1000:.2f} ms")
        
        # 복사
        start = time.time()
        copied_list = test_list.copy()
        copy_time = time.time() - start
        print(f"  복사 시간:   {copy_time * 1000:.2f} ms")
        
        # 정렬
        import random
        random_list = test_list.copy()
        random.shuffle(random_list)
        start = time.time()
        random_list.sort()
        sort_time = time.time() - start
        print(f"  정렬 시간:   {sort_time * 1000:.2f} ms")


if __name__ == "__main__":
    # 메인 실행부
    analyzer = ArrayListAnalyzer()
    analyzer.run_all_examples()
    
    # 벤치마크 실행
    benchmark_operations()
    
    print("\n🎯 실습 과제:")
    print("1. 동적 배열 클래스에 슬라이싱 기능 추가")
    print("2. 순환 버퍼(Circular Buffer) 구현")
    print("3. 2D 배열 클래스 구현")
    print("4. 성능 비교: list vs array.array vs numpy.array")