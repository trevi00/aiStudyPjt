"""
Python Week 5-6: 데이터 구조와 알고리즘 - 기본 데이터 구조

데이터 구조는 데이터를 효율적으로 저장하고 조작하기 위한 방법입니다.
Python의 내장 데이터 구조와 그들의 특성, 사용법, 시간 복잡도를 학습합니다.

주요 학습 내용:
1. 리스트(List) - 순서가 있는 변경 가능한 컬렉션
2. 튜플(Tuple) - 순서가 있는 변경 불가능한 컬렉션
3. 딕셔너리(Dictionary) - 키-값 쌍의 변경 가능한 컬렉션
4. 세트(Set) - 중복 없는 변경 가능한 컬렉션
5. 각 데이터 구조의 시간 복잡도 분석
6. 실무 활용 예제
"""

import time
import random
from typing import List, Tuple, Dict, Set, Any, Optional
from collections import defaultdict, Counter, deque
import bisect
from dataclasses import dataclass


# =============================================================================
# 1. 리스트(List) - 동적 배열
# 순서가 있고, 변경 가능하며, 중복을 허용하는 컬렉션
# =============================================================================

class ListOperations:
    """리스트 연산과 활용법"""
    
    @staticmethod
    def basic_operations():
        """기본 리스트 연산"""
        print("=== 리스트 기본 연산 ===")
        
        # 리스트 생성
        numbers = [1, 2, 3, 4, 5]
        fruits = ['사과', '바나나', '오렌지']
        mixed = [1, 'hello', 3.14, True]
        
        print(f"숫자 리스트: {numbers}")
        print(f"과일 리스트: {fruits}")
        print(f"혼합 리스트: {mixed}")
        
        # 인덱싱과 슬라이싱
        print(f"\n첫 번째 과일: {fruits[0]}")
        print(f"마지막 과일: {fruits[-1]}")
        print(f"처음 두 과일: {fruits[:2]}")
        print(f"뒤에서 두 개: {fruits[-2:]}")
        
        # 리스트 수정
        fruits.append('포도')
        print(f"포도 추가 후: {fruits}")
        
        fruits.insert(1, '딸기')
        print(f"딸기 삽입 후: {fruits}")
        
        removed = fruits.pop()
        print(f"마지막 항목 제거: {removed}, 남은 과일: {fruits}")
        
        if '바나나' in fruits:
            fruits.remove('바나나')
            print(f"바나나 제거 후: {fruits}")
    
    @staticmethod
    def list_comprehensions():
        """리스트 컴프리헨션"""
        print("\n=== 리스트 컴프리헨션 ===")
        
        # 기본 형태
        squares = [x**2 for x in range(1, 6)]
        print(f"제곱수: {squares}")
        
        # 조건 필터링
        even_squares = [x**2 for x in range(1, 11) if x % 2 == 0]
        print(f"짝수 제곱: {even_squares}")
        
        # 문자열 처리
        words = ['hello', 'world', 'python', 'programming']
        upper_words = [word.upper() for word in words if len(word) > 5]
        print(f"5글자 초과 대문자: {upper_words}")
        
        # 중첩 리스트 평탄화
        matrix = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
        flattened = [num for row in matrix for num in row]
        print(f"평탄화된 행렬: {flattened}")
        
        # 조건부 표현식
        numbers = range(-5, 6)
        abs_or_zero = [x if x >= 0 else -x for x in numbers]
        print(f"절댓값: {abs_or_zero}")
    
    @staticmethod
    def performance_analysis():
        """리스트 성능 분석"""
        print("\n=== 리스트 성능 분석 ===")
        
        # 다양한 크기의 리스트로 성능 측정
        sizes = [1000, 10000, 100000]
        
        for size in sizes:
            data = list(range(size))
            
            # 끝에 추가 (O(1) 평균)
            start = time.time()
            for i in range(1000):
                data.append(i)
            append_time = time.time() - start
            
            # 처음에 삽입 (O(n))
            start = time.time()
            for i in range(100):  # 적은 횟수로 테스트
                data.insert(0, i)
            insert_time = time.time() - start
            
            # 검색 (O(n))
            start = time.time()
            for i in range(1000):
                size//2 in data
            search_time = time.time() - start
            
            print(f"크기 {size:,}: append={append_time:.4f}s, insert={insert_time:.4f}s, search={search_time:.4f}s")
    
    @staticmethod
    def advanced_techniques():
        """고급 리스트 기법"""
        print("\n=== 고급 리스트 기법 ===")
        
        # 리스트 연산
        list1 = [1, 2, 3]
        list2 = [4, 5, 6]
        
        print(f"연결: {list1 + list2}")
        print(f"반복: {list1 * 3}")
        print(f"확장: {list1}"); list1.extend(list2); print(f"확장 후: {list1}")
        
        # 정렬
        numbers = [64, 34, 25, 12, 22, 11, 90]
        print(f"원본: {numbers}")
        print(f"오름차순: {sorted(numbers)}")
        print(f"내림차순: {sorted(numbers, reverse=True)}")
        
        # 커스텀 정렬
        words = ['banana', 'pie', 'Washington', 'book']
        print(f"길이순 정렬: {sorted(words, key=len)}")
        print(f"대소문자 무시: {sorted(words, key=str.lower)}")
        
        # 리스트 역순
        numbers.reverse()
        print(f"역순: {numbers}")
        
        # enumerate와 zip 활용
        fruits = ['사과', '바나나', '오렌지']
        prices = [1000, 500, 800]
        
        print("인덱스와 함께:")
        for i, fruit in enumerate(fruits):
            print(f"  {i}: {fruit}")
        
        print("두 리스트 조합:")
        for fruit, price in zip(fruits, prices):
            print(f"  {fruit}: {price}원")


# =============================================================================
# 2. 튜플(Tuple) - 불변 시퀀스
# 순서가 있고, 변경 불가능하며, 중복을 허용하는 컬렉션
# =============================================================================

class TupleOperations:
    """튜플 연산과 활용법"""
    
    @staticmethod
    def basic_operations():
        """기본 튜플 연산"""
        print("\n=== 튜플 기본 연산 ===")
        
        # 튜플 생성
        coordinates = (10, 20)
        rgb_color = (255, 128, 0)
        single_tuple = (42,)  # 단일 요소 튜플은 쉼표 필요
        empty_tuple = ()
        
        print(f"좌표: {coordinates}")
        print(f"RGB 색상: {rgb_color}")
        print(f"단일 튜플: {single_tuple}")
        print(f"빈 튜플: {empty_tuple}")
        
        # 인덱싱과 슬라이싱 (리스트와 동일)
        print(f"X 좌표: {coordinates[0]}")
        print(f"Y 좌표: {coordinates[1]}")
        print(f"Red 값: {rgb_color[0]}")
        
        # 튜플 언패킹
        x, y = coordinates
        r, g, b = rgb_color
        print(f"언패킹된 좌표: x={x}, y={y}")
        print(f"언패킹된 색상: r={r}, g={g}, b={b}")
        
        # 확장 언패킹
        numbers = (1, 2, 3, 4, 5)
        first, *middle, last = numbers
        print(f"첫째: {first}, 중간: {middle}, 마지막: {last}")
    
    @staticmethod
    def tuple_as_keys():
        """튜플을 딕셔너리 키로 사용"""
        print("\n=== 튜플을 키로 사용 ===")
        
        # 좌표를 키로 하는 게임 맵
        game_map = {
            (0, 0): '시작점',
            (1, 0): '적',
            (2, 0): '보물',
            (0, 1): '벽',
            (1, 1): '함정',
            (2, 1): '출구'
        }
        
        print("게임 맵:")
        for position, content in game_map.items():
            print(f"  {position}: {content}")
        
        # 다차원 좌표
        chess_board = {}
        for row in range(8):
            for col in range(8):
                piece = '♟' if row == 1 or row == 6 else '·'
                chess_board[(row, col)] = piece
        
        print(f"\n체스판 일부: {chess_board[(0, 0)]}, {chess_board[(1, 1)]}")
    
    @staticmethod
    def named_tuples():
        """네임드 튜플 활용"""
        print("\n=== 네임드 튜플 ===")
        
        from collections import namedtuple
        
        # 점 정의
        Point = namedtuple('Point', ['x', 'y'])
        p1 = Point(10, 20)
        p2 = Point(x=30, y=40)
        
        print(f"점 1: {p1}")
        print(f"점 2: {p2}")
        print(f"점 1의 x 좌표: {p1.x}")
        
        # 학생 정보
        Student = namedtuple('Student', ['name', 'age', 'grade'])
        students = [
            Student('김철수', 20, 'A'),
            Student('이영희', 19, 'B'),
            Student('박민수', 21, 'A')
        ]
        
        print("\n학생 정보:")
        for student in students:
            print(f"  {student.name} ({student.age}세): {student.grade}학점")
        
        # 네임드 튜플 메서드
        print(f"\n필드명: {Student._fields}")
        new_student = student._replace(age=22)
        print(f"나이 변경: {new_student}")
        
        # 딕셔너리로 변환
        student_dict = student._asdict()
        print(f"딕셔너리로: {student_dict}")


# =============================================================================
# 3. 딕셔너리(Dictionary) - 해시 테이블
# 키-값 쌍으로 이루어진 변경 가능한 컬렉션
# =============================================================================

class DictionaryOperations:
    """딕셔너리 연산과 활용법"""
    
    @staticmethod
    def basic_operations():
        """기본 딕셔너리 연산"""
        print("\n=== 딕셔너리 기본 연산 ===")
        
        # 딕셔너리 생성
        student = {
            'name': '김철수',
            'age': 20,
            'grade': 'A',
            'subjects': ['수학', '영어', '과학']
        }
        
        print(f"학생 정보: {student}")
        
        # 값 접근과 수정
        print(f"이름: {student['name']}")
        print(f"나이: {student.get('age', '정보 없음')}")
        
        student['age'] = 21
        student['email'] = 'student@example.com'
        print(f"수정 후: {student}")
        
        # 키, 값, 항목 순회
        print("\n키 목록:", list(student.keys()))
        print("값 목록:", list(student.values()))
        
        print("\n모든 항목:")
        for key, value in student.items():
            print(f"  {key}: {value}")
        
        # 딕셔너리 메서드
        age = student.pop('age', None)
        print(f"제거된 나이: {age}")
        
        last_item = student.popitem()
        print(f"마지막 항목: {last_item}")
    
    @staticmethod
    def dict_comprehensions():
        """딕셔너리 컴프리헨션"""
        print("\n=== 딕셔너리 컴프리헨션 ===")
        
        # 기본 형태
        squares = {x: x**2 for x in range(1, 6)}
        print(f"제곱 딕셔너리: {squares}")
        
        # 조건 필터링
        even_squares = {x: x**2 for x in range(1, 11) if x % 2 == 0}
        print(f"짝수 제곱: {even_squares}")
        
        # 리스트에서 딕셔너리 생성
        words = ['apple', 'banana', 'cherry']
        word_lengths = {word: len(word) for word in words}
        print(f"단어 길이: {word_lengths}")
        
        # 두 리스트로 딕셔너리 생성
        keys = ['a', 'b', 'c']
        values = [1, 2, 3]
        combined = {k: v for k, v in zip(keys, values)}
        print(f"조합된 딕셔너리: {combined}")
        
        # 조건부 값
        numbers = range(1, 6)
        categorized = {x: 'even' if x % 2 == 0 else 'odd' for x in numbers}
        print(f"분류: {categorized}")
    
    @staticmethod
    def advanced_techniques():
        """고급 딕셔너리 기법"""
        print("\n=== 고급 딕셔너리 기법 ===")
        
        # defaultdict 사용
        from collections import defaultdict
        
        # 그룹화
        students = [
            {'name': '김철수', 'grade': 'A'},
            {'name': '이영희', 'grade': 'B'},
            {'name': '박민수', 'grade': 'A'},
            {'name': '정수진', 'grade': 'B'}
        ]
        
        grade_groups = defaultdict(list)
        for student in students:
            grade_groups[student['grade']].append(student['name'])
        
        print("성적별 그룹:")
        for grade, names in grade_groups.items():
            print(f"  {grade}학점: {names}")
        
        # Counter 사용
        from collections import Counter
        
        text = "hello world"
        char_count = Counter(text)
        print(f"\n문자 빈도: {char_count}")
        print(f"가장 많은 문자: {char_count.most_common(3)}")
        
        # 딕셔너리 병합 (Python 3.9+)
        dict1 = {'a': 1, 'b': 2}
        dict2 = {'c': 3, 'd': 4}
        dict3 = {'b': 5, 'e': 6}
        
        # ** 연산자 사용
        merged = {**dict1, **dict2, **dict3}
        print(f"\n병합된 딕셔너리: {merged}")
        
        # update 메서드
        result = dict1.copy()
        result.update(dict2)
        result.update(dict3)
        print(f"update로 병합: {result}")
    
    @staticmethod
    def performance_analysis():
        """딕셔너리 성능 분석"""
        print("\n=== 딕셔너리 성능 분석 ===")
        
        sizes = [1000, 10000, 100000]
        
        for size in sizes:
            # 딕셔너리 생성
            data_dict = {i: f"value_{i}" for i in range(size)}
            data_list = [(i, f"value_{i}") for i in range(size)]
            
            # 딕셔너리 검색 (O(1) 평균)
            start = time.time()
            for i in range(1000):
                key = random.randint(0, size-1)
                value = data_dict.get(key)
            dict_search_time = time.time() - start
            
            # 리스트 검색 (O(n))
            start = time.time()
            for i in range(1000):
                key = random.randint(0, size-1)
                for k, v in data_list:
                    if k == key:
                        value = v
                        break
            list_search_time = time.time() - start
            
            speedup = list_search_time / dict_search_time if dict_search_time > 0 else 0
            print(f"크기 {size:,}: 딕셔너리={dict_search_time:.4f}s, 리스트={list_search_time:.4f}s, 속도향상={speedup:.1f}x")


# =============================================================================
# 4. 세트(Set) - 집합
# 중복 없는 요소들의 변경 가능한 컬렉션
# =============================================================================

class SetOperations:
    """세트 연산과 활용법"""
    
    @staticmethod
    def basic_operations():
        """기본 세트 연산"""
        print("\n=== 세트 기본 연산 ===")
        
        # 세트 생성
        fruits = {'사과', '바나나', '오렌지', '사과'}  # 중복 제거됨
        numbers = set([1, 2, 3, 2, 1])  # 리스트에서 세트 생성
        empty_set = set()  # 빈 세트
        
        print(f"과일 세트: {fruits}")
        print(f"숫자 세트: {numbers}")
        print(f"빈 세트: {empty_set}")
        
        # 요소 추가/제거
        fruits.add('포도')
        print(f"포도 추가: {fruits}")
        
        fruits.discard('바나나')  # 없어도 에러 없음
        print(f"바나나 제거: {fruits}")
        
        # fruits.remove('키위')  # 없으면 KeyError
        
        # 세트 연산
        set1 = {1, 2, 3, 4}
        set2 = {3, 4, 5, 6}
        
        print(f"\n세트1: {set1}")
        print(f"세트2: {set2}")
        print(f"합집합: {set1 | set2}")
        print(f"교집합: {set1 & set2}")
        print(f"차집합: {set1 - set2}")
        print(f"대칭차집합: {set1 ^ set2}")
        
        # 포함 관계
        subset = {1, 2}
        print(f"\n{subset}가 {set1}의 부분집합인가? {subset.issubset(set1)}")
        print(f"{set1}가 {subset}의 상위집합인가? {set1.issuperset(subset)}")
    
    @staticmethod
    def practical_applications():
        """세트의 실용적 활용"""
        print("\n=== 세트 실용 활용 ===")
        
        # 중복 제거
        data = [1, 2, 2, 3, 3, 3, 4, 4, 4, 4]
        unique_data = list(set(data))
        print(f"중복 제거: {data} → {unique_data}")
        
        # 공통 관심사 찾기
        alice_interests = {'영화', '음악', '독서', '여행', '요리'}
        bob_interests = {'영화', '게임', '독서', '운동', '프로그래밍'}
        
        common = alice_interests & bob_interests
        alice_only = alice_interests - bob_interests
        bob_only = bob_interests - alice_interests
        
        print(f"\nAlice 관심사: {alice_interests}")
        print(f"Bob 관심사: {bob_interests}")
        print(f"공통 관심사: {common}")
        print(f"Alice만의 관심사: {alice_only}")
        print(f"Bob만의 관심사: {bob_only}")
        
        # 빠른 멤버십 테스트
        large_set = set(range(100000))
        large_list = list(range(100000))
        
        test_value = 99999
        
        # 세트에서 검색 (O(1))
        start = time.time()
        for _ in range(1000):
            test_value in large_set
        set_time = time.time() - start
        
        # 리스트에서 검색 (O(n))
        start = time.time()
        for _ in range(1000):
            test_value in large_list
        list_time = time.time() - start
        
        speedup = list_time / set_time if set_time > 0 else 0
        print(f"\n멤버십 테스트 (1000회):")
        print(f"세트: {set_time:.4f}s, 리스트: {list_time:.4f}s, 속도향상: {speedup:.1f}x")
    
    @staticmethod
    def set_comprehensions():
        """세트 컴프리헨션"""
        print("\n=== 세트 컴프리헨션 ===")
        
        # 기본 형태
        squares = {x**2 for x in range(1, 6)}
        print(f"제곱수 세트: {squares}")
        
        # 조건 필터링
        vowels = {char.lower() for char in "Hello World" if char.lower() in 'aeiou'}
        print(f"모음 세트: {vowels}")
        
        # 단어에서 유니크한 문자
        text = "programming"
        unique_chars = {char for char in text}
        print(f"'{text}'의 유니크 문자: {unique_chars}")


# =============================================================================
# 5. 데이터 구조 비교 및 선택 가이드
# =============================================================================

class DataStructureComparison:
    """데이터 구조 비교 및 선택 가이드"""
    
    @staticmethod
    def time_complexity_summary():
        """시간 복잡도 요약"""
        print("\n=== 시간 복잡도 요약 ===")
        
        complexity_table = """
        연산        │ List  │ Tuple │ Dict  │ Set
        ──────────┼───────┼───────┼───────┼──────
        접근(인덱스) │ O(1)  │ O(1)  │  -    │  -
        검색        │ O(n)  │ O(n)  │ O(1)  │ O(1)
        삽입(끝)    │ O(1)  │  -    │ O(1)  │ O(1)
        삽입(중간)  │ O(n)  │  -    │ O(1)  │ O(1)
        삭제        │ O(n)  │  -    │ O(1)  │ O(1)
        정렬        │O(nlogn)│  -   │  -    │  -
        """
        print(complexity_table)
    
    @staticmethod
    def when_to_use():
        """언제 어떤 데이터 구조를 사용할지"""
        print("\n=== 데이터 구조 선택 가이드 ===")
        
        guidelines = {
            "List": [
                "순서가 중요한 경우",
                "인덱스로 접근해야 하는 경우",
                "중간에 삽입/삭제가 필요한 경우",
                "정렬이 필요한 경우"
            ],
            "Tuple": [
                "불변 데이터가 필요한 경우",
                "딕셔너리의 키로 사용할 경우",
                "좌표, RGB 값 등 구조화된 데이터",
                "함수에서 여러 값을 반환할 경우"
            ],
            "Dictionary": [
                "키-값 매핑이 필요한 경우",
                "빠른 검색이 중요한 경우",
                "데이터 그룹화가 필요한 경우",
                "캐시 구현이 필요한 경우"
            ],
            "Set": [
                "중복 제거가 필요한 경우",
                "집합 연산이 필요한 경우",
                "빠른 멤버십 테스트가 필요한 경우",
                "고유한 요소만 저장하려는 경우"
            ]
        }
        
        for structure, use_cases in guidelines.items():
            print(f"\n{structure} 사용 시기:")
            for case in use_cases:
                print(f"  • {case}")
    
    @staticmethod
    def memory_usage_demo():
        """메모리 사용량 비교"""
        print("\n=== 메모리 사용량 비교 ===")
        
        import sys
        
        # 같은 데이터를 다른 구조로 저장
        data_range = range(1000)
        
        data_list = list(data_range)
        data_tuple = tuple(data_range)
        data_set = set(data_range)
        data_dict = {i: i for i in data_range}
        
        print(f"List (1000개 정수):  {sys.getsizeof(data_list):,} bytes")
        print(f"Tuple (1000개 정수): {sys.getsizeof(data_tuple):,} bytes")
        print(f"Set (1000개 정수):   {sys.getsizeof(data_set):,} bytes")
        print(f"Dict (1000개 쌍):    {sys.getsizeof(data_dict):,} bytes")


# =============================================================================
# 실습 예제 및 종합 활용
# =============================================================================

@dataclass
class StudentGrade:
    """학생 성적 데이터 클래스"""
    name: str
    subjects: Dict[str, int]
    
    def average(self) -> float:
        return sum(self.subjects.values()) / len(self.subjects) if self.subjects else 0
    
    def get_grade_letter(self) -> str:
        avg = self.average()
        if avg >= 90: return 'A'
        elif avg >= 80: return 'B'
        elif avg >= 70: return 'C'
        elif avg >= 60: return 'D'
        else: return 'F'


class StudentManagementSystem:
    """학생 관리 시스템 - 모든 데이터 구조 활용"""
    
    def __init__(self):
        self.students: List[StudentGrade] = []
        self.subject_stats: Dict[str, List[int]] = defaultdict(list)
        self.grade_distribution: Dict[str, int] = defaultdict(int)
        self.all_subjects: Set[str] = set()
    
    def add_student(self, name: str, subjects: Dict[str, int]):
        """학생 추가"""
        student = StudentGrade(name, subjects)
        self.students.append(student)
        
        # 통계 업데이트
        for subject, score in subjects.items():
            self.subject_stats[subject].append(score)
            self.all_subjects.add(subject)
        
        grade_letter = student.get_grade_letter()
        self.grade_distribution[grade_letter] += 1
    
    def get_top_students(self, n: int = 3) -> List[Tuple[str, float]]:
        """상위 n명 학생"""
        student_averages = [(s.name, s.average()) for s in self.students]
        return sorted(student_averages, key=lambda x: x[1], reverse=True)[:n]
    
    def get_subject_statistics(self, subject: str) -> Dict[str, float]:
        """과목별 통계"""
        if subject not in self.subject_stats:
            return {}
        
        scores = self.subject_stats[subject]
        return {
            'average': sum(scores) / len(scores),
            'max': max(scores),
            'min': min(scores),
            'count': len(scores)
        }
    
    def find_students_by_grade(self, grade_letter: str) -> List[str]:
        """특정 등급의 학생들"""
        return [s.name for s in self.students if s.get_grade_letter() == grade_letter]
    
    def get_common_subjects(self) -> Set[str]:
        """모든 학생이 수강하는 공통 과목"""
        if not self.students:
            return set()
        
        common = set(self.students[0].subjects.keys())
        for student in self.students[1:]:
            common &= set(student.subjects.keys())
        
        return common
    
    def generate_report(self) -> str:
        """종합 보고서 생성"""
        report = []
        report.append("=== 학생 관리 시스템 보고서 ===")
        report.append(f"총 학생 수: {len(self.students)}")
        report.append(f"전체 과목: {sorted(self.all_subjects)}")
        
        report.append("\n성적 분포:")
        for grade in sorted(self.grade_distribution.keys()):
            count = self.grade_distribution[grade]
            report.append(f"  {grade}: {count}명")
        
        report.append("\n상위 3명:")
        for i, (name, avg) in enumerate(self.get_top_students(3), 1):
            report.append(f"  {i}. {name}: {avg:.1f}")
        
        report.append("\n공통 과목:")
        common_subjects = self.get_common_subjects()
        if common_subjects:
            report.append(f"  {sorted(common_subjects)}")
        else:
            report.append("  없음")
        
        return '\n'.join(report)


def demonstrate_data_structures():
    """모든 데이터 구조 시연"""
    print("=" * 60)
    print("Python 기본 데이터 구조 학습")
    print("=" * 60)
    
    # 각 데이터 구조별 기본 연산 시연
    ListOperations.basic_operations()
    ListOperations.list_comprehensions()
    ListOperations.advanced_techniques()
    
    TupleOperations.basic_operations()
    TupleOperations.tuple_as_keys()
    TupleOperations.named_tuples()
    
    DictionaryOperations.basic_operations()
    DictionaryOperations.dict_comprehensions()
    DictionaryOperations.advanced_techniques()
    
    SetOperations.basic_operations()
    SetOperations.practical_applications()
    SetOperations.set_comprehensions()
    
    # 비교 및 선택 가이드
    DataStructureComparison.time_complexity_summary()
    DataStructureComparison.when_to_use()
    DataStructureComparison.memory_usage_demo()


def practical_example():
    """실용적 예제 - 학생 관리 시스템"""
    print("\n" + "=" * 60)
    print("실용적 예제: 학생 관리 시스템")
    print("=" * 60)
    
    # 시스템 생성
    sms = StudentManagementSystem()
    
    # 학생 데이터 추가
    students_data = [
        ("김철수", {"수학": 85, "영어": 92, "과학": 78, "국어": 88}),
        ("이영희", {"수학": 95, "영어": 87, "과학": 91, "국어": 93}),
        ("박민수", {"수학": 76, "영어": 83, "과학": 85, "국어": 79}),
        ("정수진", {"수학": 88, "영어": 95, "과학": 82, "국어": 90}),
        ("최준호", {"수학": 72, "영어": 78, "과학": 75, "사회": 85})
    ]
    
    for name, subjects in students_data:
        sms.add_student(name, subjects)
    
    # 보고서 출력
    print(sms.generate_report())
    
    # 과목별 통계
    print("\n과목별 통계:")
    for subject in sorted(sms.all_subjects):
        stats = sms.get_subject_statistics(subject)
        print(f"  {subject}: 평균 {stats['average']:.1f}, 최고 {stats['max']}, 최저 {stats['min']}")


if __name__ == "__main__":
    demonstrate_data_structures()
    practical_example()
    
    # 성능 분석 (시간이 오래 걸릴 수 있으므로 마지막에)
    print("\n" + "=" * 60)
    print("성능 분석")
    print("=" * 60)
    ListOperations.performance_analysis()
    DictionaryOperations.performance_analysis()