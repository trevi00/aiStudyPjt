"""
데이터 구조와 알고리즘 2단계: 기초 (Basics)
Week 1-2 - 기본 정렬 알고리즘

학습 목표:
1. 기본 정렬 알고리즘의 원리와 구현 (버블, 삽입, 선택)
2. 각 알고리즘의 시간/공간 복잡도 분석
3. 안정성과 적응성 개념 이해
4. 실제 성능 비교와 최적화
"""

import time
import random
import copy
from typing import List, Callable, Tuple, Any
import matplotlib.pyplot as plt


class BasicSortingAnalyzer:
    """기본 정렬 알고리즘 분석 클래스"""
    
    def __init__(self):
        self.examples_run = []
        self.sorting_stats = {}
    
    def sorting_concepts(self):
        """정렬의 기본 개념"""
        print("=== 정렬 알고리즘의 기본 개념 ===")
        print()
        print("📋 정렬의 정의:")
        print("- 주어진 데이터를 특정 순서(오름차순/내림차순)로 재배열")
        print("- 데이터 검색, 처리 효율성 향상")
        print("- 알고리즘의 기초이자 핵심 연산")
        print()
        
        print("📊 정렬 알고리즘 분류:")
        print()
        
        classifications = [
            ("기준", "내부 정렬", "외부 정렬"),
            ("메모리", "메모리 내에서 정렬", "디스크 등 외부 저장장치 사용"),
            ("", "", ""),
            ("기준", "비교 기반", "비교 비기반"),
            ("방법", "원소 간 비교", "특별한 성질 이용"),
            ("예시", "버블, 선택, 삽입", "계수, 기수, 버킷"),
            ("", "", ""),
            ("기준", "안정 정렬", "불안정 정렬"),
            ("특성", "동일값 순서 유지", "동일값 순서 변경 가능"),
            ("예시", "버블, 삽입, 병합", "선택, 퀵, 힙"),
            ("", "", ""),
            ("기준", "적응적", "비적응적"),
            ("특성", "입력에 따라 성능 변화", "항상 같은 성능"),
            ("예시", "삽입 정렬", "선택 정렬")
        ]
        
        for row in classifications:
            if row[0]:  # 빈 행이 아닌 경우
                print(f"{row[0]:6} | {row[1]:15} | {row[2]:20}")
            else:
                print("-" * 45)
        
        print()
        self.examples_run.append("sorting_concepts")
    
    def bubble_sort_analysis(self):
        """버블 정렬 분석"""
        print("=== 버블 정렬 (Bubble Sort) ===")
        print()
        print("🫧 버블 정렬의 원리:")
        print("- 인접한 두 원소를 비교하여 교환")
        print("- 큰 값이 배열 끝으로 '거품처럼' 올라감")
        print("- 각 패스마다 가장 큰 값이 올바른 위치에 정착")
        print()
        
        # 단계별 실행 시연
        arr = [64, 34, 25, 12, 22, 11, 90]
        print(f"🔄 버블 정렬 과정 시연:")
        print(f"초기 배열: {arr}")
        print()
        
        self.bubble_sort_verbose(arr.copy())
        
        print("📊 버블 정렬 특성:")
        print("- 시간복잡도: O(n²) - 최선/평균/최악 모두 동일")
        print("- 공간복잡도: O(1) - 제자리 정렬")
        print("- 안정성: 안정 정렬")
        print("- 적응성: 최적화 시 적응적 (조기 종료 가능)")
        print()
        
        # 최적화된 버전
        print("🚀 최적화된 버블 정렬:")
        arr_optimized = [64, 34, 25, 12, 22, 11, 90]
        print(f"초기 배열: {arr_optimized}")
        
        comparisons, swaps = self.bubble_sort_optimized(arr_optimized)
        print(f"최종 배열: {arr_optimized}")
        print(f"비교 횟수: {comparisons}, 교환 횟수: {swaps}")
        print()
        
        self.examples_run.append("bubble_sort_analysis")
    
    def bubble_sort_verbose(self, arr: List[int]) -> None:
        """버블 정렬 상세 과정 출력"""
        n = len(arr)
        
        for i in range(n):
            print(f"패스 {i+1}:")
            swapped = False
            
            for j in range(0, n - i - 1):
                print(f"  비교: arr[{j}]({arr[j]}) vs arr[{j+1}]({arr[j+1]})", end="")
                
                if arr[j] > arr[j + 1]:
                    arr[j], arr[j + 1] = arr[j + 1], arr[j]
                    swapped = True
                    print(f" → 교환!")
                else:
                    print(f" → 유지")
                
                print(f"    현재: {arr}")
            
            print(f"패스 {i+1} 완료: {arr}")
            
            if not swapped:
                print("교환이 발생하지 않아 정렬 완료!")
                break
            print()
    
    def bubble_sort_optimized(self, arr: List[int]) -> Tuple[int, int]:
        """최적화된 버블 정렬"""
        n = len(arr)
        comparisons = swaps = 0
        
        for i in range(n):
            swapped = False
            
            for j in range(0, n - i - 1):
                comparisons += 1
                
                if arr[j] > arr[j + 1]:
                    arr[j], arr[j + 1] = arr[j + 1], arr[j]
                    swaps += 1
                    swapped = True
            
            if not swapped:  # 조기 종료 최적화
                break
        
        return comparisons, swaps
    
    def selection_sort_analysis(self):
        """선택 정렬 분석"""
        print("=== 선택 정렬 (Selection Sort) ===")
        print()
        print("🎯 선택 정렬의 원리:")
        print("- 정렬되지 않은 부분에서 최솟값을 찾아 맨 앞과 교환")
        print("- 각 패스마다 올바른 위치에 하나씩 배치")
        print("- 교환 횟수가 적어 메모리 쓰기가 비싼 환경에 유리")
        print()
        
        # 단계별 실행 시연
        arr = [64, 25, 12, 22, 11]
        print(f"🔄 선택 정렬 과정 시연:")
        print(f"초기 배열: {arr}")
        print()
        
        self.selection_sort_verbose(arr.copy())
        
        print("📊 선택 정렬 특성:")
        print("- 시간복잡도: O(n²) - 항상 일정")
        print("- 공간복잡도: O(1) - 제자리 정렬")
        print("- 안정성: 불안정 정렬")
        print("- 적응성: 비적응적 (입력에 관계없이 동일한 성능)")
        print("- 교환 횟수: 최대 n-1번 (매우 적음)")
        print()
        
        self.examples_run.append("selection_sort_analysis")
    
    def selection_sort_verbose(self, arr: List[int]) -> None:
        """선택 정렬 상세 과정 출력"""
        n = len(arr)
        
        for i in range(n):
            min_idx = i
            print(f"패스 {i+1}: 위치 {i}에 들어갈 최솟값 찾기")
            print(f"  정렬된 부분: {arr[:i]} | 정렬할 부분: {arr[i:]}")
            
            # 최솟값 찾기
            for j in range(i + 1, n):
                print(f"    비교: arr[{min_idx}]({arr[min_idx]}) vs arr[{j}]({arr[j]})", end="")
                if arr[j] < arr[min_idx]:
                    min_idx = j
                    print(f" → 새로운 최솟값!")
                else:
                    print(f" → 유지")
            
            # 교환
            if min_idx != i:
                print(f"  교환: arr[{i}]({arr[i]}) ↔ arr[{min_idx}]({arr[min_idx]})")
                arr[i], arr[min_idx] = arr[min_idx], arr[i]
            else:
                print(f"  교환 불필요: arr[{i}]({arr[i]})가 이미 최솟값")
            
            print(f"  결과: {arr}")
            print()
    
    def insertion_sort_analysis(self):
        """삽입 정렬 분석"""
        print("=== 삽입 정렬 (Insertion Sort) ===")
        print()
        print("📝 삽입 정렬의 원리:")
        print("- 정렬된 부분에 새 원소를 올바른 위치에 삽입")
        print("- 카드 게임에서 패를 정리하는 방식과 유사")
        print("- 거의 정렬된 데이터에 대해 매우 효율적")
        print()
        
        # 단계별 실행 시연
        arr = [5, 2, 4, 6, 1, 3]
        print(f"🔄 삽입 정렬 과정 시연:")
        print(f"초기 배열: {arr}")
        print()
        
        self.insertion_sort_verbose(arr.copy())
        
        print("📊 삽입 정렬 특성:")
        print("- 시간복잡도: O(n²) 최악, O(n) 최선")
        print("- 공간복잡도: O(1) - 제자리 정렬")
        print("- 안정성: 안정 정렬")
        print("- 적응성: 적응적 (부분 정렬된 데이터에 효율적)")
        print("- 온라인 알고리즘: 실시간 데이터 처리 가능")
        print()
        
        # 다양한 입력에 대한 성능 시연
        print("🚀 다양한 입력에 대한 성능:")
        test_cases = [
            ("정렬된 데이터", list(range(1, 11))),
            ("역순 데이터", list(range(10, 0, -1))),
            ("거의 정렬", [1, 2, 3, 5, 4, 6, 7, 8, 10, 9]),
            ("랜덤 데이터", [7, 3, 9, 1, 5, 8, 2, 6, 4])
        ]
        
        for desc, data in test_cases:
            comparisons, shifts = self.insertion_sort_with_stats(data.copy())
            print(f"  {desc:12}: 비교 {comparisons:2d}회, 이동 {shifts:2d}회")
        
        print()
        self.examples_run.append("insertion_sort_analysis")
    
    def insertion_sort_verbose(self, arr: List[int]) -> None:
        """삽입 정렬 상세 과정 출력"""
        n = len(arr)
        
        for i in range(1, n):
            key = arr[i]
            j = i - 1
            
            print(f"단계 {i}: key = {key} 삽입")
            print(f"  정렬된 부분: {arr[:i]} | 삽입할 값: {key} | 나머지: {arr[i+1:]}")
            
            # 삽입 위치 찾기
            original_j = j
            while j >= 0 and arr[j] > key:
                print(f"    {arr[j]} > {key} → 오른쪽으로 이동")
                arr[j + 1] = arr[j]
                j -= 1
            
            arr[j + 1] = key
            
            if j == original_j:
                print(f"    {key}는 이미 올바른 위치에 있음")
            else:
                print(f"    {key}를 위치 {j+1}에 삽입")
            
            print(f"  결과: {arr}")
            print()
    
    def insertion_sort_with_stats(self, arr: List[int]) -> Tuple[int, int]:
        """통계를 포함한 삽입 정렬"""
        n = len(arr)
        comparisons = shifts = 0
        
        for i in range(1, n):
            key = arr[i]
            j = i - 1
            
            while j >= 0 and arr[j] > key:
                comparisons += 1
                arr[j + 1] = arr[j]
                shifts += 1
                j -= 1
            
            if j >= 0:  # 마지막 비교
                comparisons += 1
            
            arr[j + 1] = key
        
        return comparisons, shifts
    
    def performance_comparison(self):
        """성능 비교"""
        print("=== 기본 정렬 알고리즘 성능 비교 ===")
        print()
        
        # 정렬 함수들
        sorting_algorithms = {
            "버블 정렬": self.bubble_sort,
            "선택 정렬": self.selection_sort,
            "삽입 정렬": self.insertion_sort,
            "파이썬 내장": sorted
        }
        
        # 다양한 데이터 크기로 테스트
        sizes = [100, 500, 1000, 2000]
        
        print("📊 랜덤 데이터 성능 비교:")
        print(f"{'크기':>6} | {'버블':>8} | {'선택':>8} | {'삽입':>8} | {'내장':>8}")
        print("-" * 50)
        
        for size in sizes:
            random_data = [random.randint(1, 1000) for _ in range(size)]
            
            times = {}
            for name, func in sorting_algorithms.items():
                data_copy = random_data.copy()
                
                start_time = time.time()
                if name == "파이썬 내장":
                    _ = func(data_copy)
                else:
                    func(data_copy)
                end_time = time.time()
                
                times[name] = (end_time - start_time) * 1000  # ms로 변환
            
            print(f"{size:6d} | {times['버블 정렬']:7.2f} | {times['선택 정렬']:7.2f} | "
                  f"{times['삽입 정렬']:7.2f} | {times['파이썬 내장']:7.2f}")
        
        print("\n🎯 특수한 경우 성능 비교:")
        
        # 특수한 케이스들
        special_cases = {
            "정렬된 데이터 (1000개)": list(range(1000)),
            "역순 데이터 (1000개)": list(range(1000, 0, -1)),
            "거의 정렬 (1000개)": self.create_nearly_sorted(1000, 0.95),
            "중복 많음 (1000개)": [random.randint(1, 10) for _ in range(1000)]
        }
        
        for case_name, data in special_cases.items():
            print(f"\n{case_name}:")
            print(f"{'알고리즘':12} | {'시간(ms)':>10}")
            print("-" * 25)
            
            for name, func in list(sorting_algorithms.items())[:-1]:  # 내장 제외
                data_copy = data.copy()
                start_time = time.time()
                func(data_copy)
                end_time = time.time()
                
                time_ms = (end_time - start_time) * 1000
                print(f"{name:12} | {time_ms:10.3f}")
        
        print()
        self.examples_run.append("performance_comparison")
    
    def create_nearly_sorted(self, size: int, sorted_ratio: float) -> List[int]:
        """거의 정렬된 데이터 생성"""
        arr = list(range(size))
        
        # 일부 요소를 랜덤하게 섞기
        num_swaps = int(size * (1 - sorted_ratio))
        for _ in range(num_swaps):
            i = random.randint(0, size - 1)
            j = random.randint(0, size - 1)
            arr[i], arr[j] = arr[j], arr[i]
        
        return arr
    
    def bubble_sort(self, arr: List[int]) -> None:
        """버블 정렬 구현"""
        n = len(arr)
        for i in range(n):
            swapped = False
            for j in range(0, n - i - 1):
                if arr[j] > arr[j + 1]:
                    arr[j], arr[j + 1] = arr[j + 1], arr[j]
                    swapped = True
            if not swapped:
                break
    
    def selection_sort(self, arr: List[int]) -> None:
        """선택 정렬 구현"""
        n = len(arr)
        for i in range(n):
            min_idx = i
            for j in range(i + 1, n):
                if arr[j] < arr[min_idx]:
                    min_idx = j
            arr[i], arr[min_idx] = arr[min_idx], arr[i]
    
    def insertion_sort(self, arr: List[int]) -> None:
        """삽입 정렬 구현"""
        for i in range(1, len(arr)):
            key = arr[i]
            j = i - 1
            while j >= 0 and arr[j] > key:
                arr[j + 1] = arr[j]
                j -= 1
            arr[j + 1] = key
    
    def stability_demonstration(self):
        """정렬 안정성 시연"""
        print("=== 정렬 알고리즘의 안정성 ===")
        print()
        print("📝 안정성이란?")
        print("- 동일한 값을 가진 원소들의 상대적 순서가 정렬 후에도 유지")
        print("- 복합 키 정렬에서 중요한 특성")
        print()
        
        # 안정성 테스트용 클래스
        class Student:
            def __init__(self, name: str, score: int, id: int):
                self.name = name
                self.score = score
                self.id = id  # 원래 순서를 추적하기 위한 ID
            
            def __str__(self):
                return f"{self.name}({self.score})"
            
            def __repr__(self):
                return str(self)
        
        # 테스트 데이터 (같은 점수를 가진 학생들)
        students = [
            Student("Alice", 85, 1),
            Student("Bob", 90, 2),
            Student("Charlie", 85, 3),  # Alice와 같은 점수
            Student("David", 90, 4),    # Bob과 같은 점수
            Student("Eve", 85, 5)       # Alice, Charlie와 같은 점수
        ]
        
        print(f"원본 순서: {students}")
        
        # 안정 정렬 (삽입 정렬) 테스트
        students_stable = copy.deepcopy(students)
        self.insertion_sort_students(students_stable)
        print(f"삽입 정렬:  {students_stable}")
        
        # 불안정 정렬 (선택 정렬) 테스트  
        students_unstable = copy.deepcopy(students)
        self.selection_sort_students(students_unstable)
        print(f"선택 정렬:  {students_unstable}")
        
        print("\n분석:")
        print("- 점수 85인 학생들: Alice(1) → Charlie(3) → Eve(5)")
        print("- 점수 90인 학생들: Bob(2) → David(4)")
        
        # 원래 순서 확인
        def check_stability(sorted_students, original_students):
            same_score_groups = {}
            
            # 같은 점수끼리 그룹화
            for student in original_students:
                if student.score not in same_score_groups:
                    same_score_groups[student.score] = []
                same_score_groups[student.score].append(student.id)
            
            # 정렬된 결과에서 각 그룹의 순서 확인
            is_stable = True
            for score, original_order in same_score_groups.items():
                if len(original_order) > 1:
                    sorted_order = [s.id for s in sorted_students if s.score == score]
                    if sorted_order != original_order:
                        is_stable = False
                        print(f"  점수 {score}: 원래 순서 {original_order} → 정렬 후 {sorted_order}")
            
            return is_stable
        
        print(f"삽입 정렬 안정성: {'안정' if check_stability(students_stable, students) else '불안정'}")
        print(f"선택 정렬 안정성: {'안정' if check_stability(students_unstable, students) else '불안정'}")
        
        print()
        self.examples_run.append("stability_demonstration")
    
    def insertion_sort_students(self, students: List[Any]) -> None:
        """학생 리스트 삽입 정렬 (점수 기준)"""
        for i in range(1, len(students)):
            key = students[i]
            j = i - 1
            while j >= 0 and students[j].score > key.score:
                students[j + 1] = students[j]
                j -= 1
            students[j + 1] = key
    
    def selection_sort_students(self, students: List[Any]) -> None:
        """학생 리스트 선택 정렬 (점수 기준)"""
        n = len(students)
        for i in range(n):
            min_idx = i
            for j in range(i + 1, n):
                if students[j].score < students[min_idx].score:
                    min_idx = j
            students[i], students[min_idx] = students[min_idx], students[i]
    
    def practical_applications(self):
        """실제 응용 예시"""
        print("=== 기본 정렬의 실제 응용 ===")
        print()
        
        print("🎯 각 정렬의 적합한 사용 사례:")
        print()
        
        applications = [
            ("버블 정렬", [
                "교육 목적 (알고리즘 학습)",
                "매우 작은 데이터셋 (n < 10)",
                "거의 정렬된 데이터 (최적화된 버전)",
                "메모리가 극도로 제한된 환경"
            ]),
            
            ("선택 정렬", [
                "메모리 쓰기가 매우 비싼 환경",
                "교환 횟수를 최소화해야 하는 경우",
                "작은 데이터셋",
                "메모리가 제한된 임베디드 시스템"
            ]),
            
            ("삽입 정렬", [
                "실시간 데이터 처리 (온라인 알고리즘)",
                "거의 정렬된 데이터",
                "작은 데이터셋 또는 부분 정렬",
                "다른 고급 알고리즘의 기본 케이스",
                "적응적 정렬이 필요한 경우"
            ])
        ]
        
        for sort_name, use_cases in applications:
            print(f"📌 {sort_name}:")
            for use_case in use_cases:
                print(f"   • {use_case}")
            print()
        
        # 실제 예시: 온라인 삽입 정렬
        print("🚀 실제 예시: 실시간 데이터 스트림 정렬")
        print("(새로운 데이터가 계속 들어오는 상황에서 삽입 정렬 사용)")
        print()
        
        sorted_stream = []
        incoming_data = [5, 2, 8, 1, 9, 3]
        
        for i, new_data in enumerate(incoming_data):
            print(f"단계 {i+1}: 새 데이터 {new_data} 도착")
            print(f"  현재 정렬된 스트림: {sorted_stream}")
            
            # 삽입 정렬 방식으로 올바른 위치에 삽입
            pos = 0
            while pos < len(sorted_stream) and sorted_stream[pos] < new_data:
                pos += 1
            
            sorted_stream.insert(pos, new_data)
            print(f"  위치 {pos}에 삽입: {sorted_stream}")
            print()
        
        print("💡 장점: 새 데이터가 올 때마다 전체를 다시 정렬할 필요 없음")
        print()
        
        self.examples_run.append("practical_applications")
    
    def optimization_techniques(self):
        """최적화 기법"""
        print("=== 기본 정렬 알고리즘 최적화 기법 ===")
        print()
        
        print("🚀 버블 정렬 최적화:")
        print("1. 조기 종료: 교환이 발생하지 않으면 정렬 완료")
        print("2. 범위 축소: 각 패스마다 확인 범위 감소")
        print("3. 칵테일 정렬: 양방향으로 버블링")
        print()
        
        # 칵테일 정렬 시연
        print("🍸 칵테일 정렬 (양방향 버블 정렬) 시연:")
        arr = [5, 1, 4, 2, 8, 0, 2]
        print(f"초기 배열: {arr}")
        
        cocktail_arr = arr.copy()
        self.cocktail_sort(cocktail_arr)
        print(f"칵테일 정렬 결과: {cocktail_arr}")
        print()
        
        print("🎯 삽입 정렬 최적화:")
        print("1. 이진 삽입 정렬: 삽입 위치를 이진 탐색으로 찾기")
        print("2. 셸 정렬: 간격을 두고 삽입 정렬 수행")
        print()
        
        # 이진 삽입 정렬 시연
        print("🔍 이진 삽입 정렬 시연:")
        arr_binary = [5, 2, 4, 6, 1, 3]
        print(f"초기 배열: {arr_binary}")
        
        comparisons_normal = self.insertion_sort_with_comparisons(arr.copy())
        comparisons_binary = self.binary_insertion_sort(arr_binary)
        
        print(f"일반 삽입 정렬 비교 횟수: {comparisons_normal}")
        print(f"이진 삽입 정렬 비교 횟수: {comparisons_binary}")
        print(f"비교 횟수 감소: {comparisons_normal - comparisons_binary}회")
        print()
        
        self.examples_run.append("optimization_techniques")
    
    def cocktail_sort(self, arr: List[int]) -> None:
        """칵테일 정렬 (양방향 버블 정렬)"""
        n = len(arr)
        start = 0
        end = n - 1
        swapped = True
        
        while swapped:
            swapped = False
            
            # 왼쪽에서 오른쪽으로
            for i in range(start, end):
                if arr[i] > arr[i + 1]:
                    arr[i], arr[i + 1] = arr[i + 1], arr[i]
                    swapped = True
            
            if not swapped:
                break
            
            end -= 1
            swapped = False
            
            # 오른쪽에서 왼쪽으로
            for i in range(end - 1, start - 1, -1):
                if arr[i] > arr[i + 1]:
                    arr[i], arr[i + 1] = arr[i + 1], arr[i]
                    swapped = True
            
            start += 1
    
    def binary_insertion_sort(self, arr: List[int]) -> int:
        """이진 삽입 정렬"""
        comparisons = 0
        
        for i in range(1, len(arr)):
            key = arr[i]
            
            # 이진 탐색으로 삽입 위치 찾기
            left, right = 0, i
            while left < right:
                mid = (left + right) // 2
                comparisons += 1
                
                if arr[mid] > key:
                    right = mid
                else:
                    left = mid + 1
            
            # 요소들을 오른쪽으로 이동
            for j in range(i, left, -1):
                arr[j] = arr[j - 1]
            
            arr[left] = key
        
        return comparisons
    
    def insertion_sort_with_comparisons(self, arr: List[int]) -> int:
        """비교 횟수를 세는 삽입 정렬"""
        comparisons = 0
        
        for i in range(1, len(arr)):
            key = arr[i]
            j = i - 1
            
            while j >= 0:
                comparisons += 1
                if arr[j] > key:
                    arr[j + 1] = arr[j]
                    j -= 1
                else:
                    break
            
            arr[j + 1] = key
        
        return comparisons
    
    def run_all_examples(self):
        """모든 예시 실행"""
        print("🔨 데이터 구조와 알고리즘 2단계: 기초 - 기본 정렬 알고리즘")
        print("=" * 65)
        
        self.sorting_concepts()
        self.bubble_sort_analysis()
        self.selection_sort_analysis()
        self.insertion_sort_analysis()
        self.stability_demonstration()
        self.performance_comparison()
        self.practical_applications()
        self.optimization_techniques()
        
        print("=" * 65)
        print(f"완료된 예시들: {', '.join(self.examples_run)}")
        print("🎉 기본 정렬 알고리즘 학습을 완료했습니다!")
        print()
        print("📊 학습 요약:")
        print("- 버블 정렬: 단순하지만 비효율적, 교육용")
        print("- 선택 정렬: 교환 횟수 최소화, 비적응적")  
        print("- 삽입 정렬: 적응적, 온라인 알고리즘 가능")
        print()
        print("🚀 다음 학습 내용:")
        print("- 3단계 응용: 고급 정렬 (퀵, 머지, 힙 정렬)")
        print("- 트리 구조와 그래프 알고리즘")


def create_sorting_visualization():
    """정렬 알고리즘 시각화 (간단한 텍스트 기반)"""
    print("\n=== 정렬 과정 시각화 ===")
    
    def visualize_array(arr, highlight_indices=None):
        """배열을 막대 그래프 형태로 출력"""
        if highlight_indices is None:
            highlight_indices = []
        
        max_val = max(arr) if arr else 0
        
        # 각 값을 막대로 표현
        for i, val in enumerate(arr):
            bar = '█' * (val * 20 // max_val) if max_val > 0 else ''
            marker = '*' if i in highlight_indices else ' '
            print(f"{val:2d} |{bar:<20}| {marker}")
        print()


if __name__ == "__main__":
    # 메인 실행부
    analyzer = BasicSortingAnalyzer()
    analyzer.run_all_examples()
    
    # 시각화 예시
    create_sorting_visualization()
    
    print("🎯 실습 과제:")
    print("1. 셸 정렬(Shell Sort) 구현")
    print("2. 정렬 알고리즘 애니메이션 구현")
    print("3. 다양한 데이터 패턴에 대한 성능 분석")
    print("4. 하이브리드 정렬 알고리즘 설계")