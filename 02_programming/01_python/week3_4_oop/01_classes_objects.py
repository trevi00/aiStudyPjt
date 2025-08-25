"""
Python 객체지향 프로그래밍 1: 클래스와 객체 (Classes and Objects)

이 모듈에서는 Python의 객체지향 프로그래밍 기초를 학습합니다.
- 클래스 정의와 객체 생성
- 인스턴스 변수와 메서드
- 클래스 변수와 메서드
- 정적 메서드와 특수 메서드
- 프로퍼티와 접근 제어
"""

from datetime import datetime
from typing import List, Optional, ClassVar
import math

# ============================================================================
# 1. 클래스 기초 (Class Basics)
# ============================================================================

print("=" * 50)
print("1. 클래스 기초 (Class Basics)")
print("=" * 50)

class Person:
    """기본적인 사람 클래스"""
    
    def __init__(self, name: str, age: int):
        """생성자 메서드"""
        self.name = name  # 인스턴스 변수
        self.age = age
        self.created_at = datetime.now()
    
    def introduce(self):
        """자기소개 메서드"""
        return f"안녕하세요, 저는 {self.name}이고 {self.age}세입니다."
    
    def have_birthday(self):
        """생일 메서드"""
        self.age += 1
        return f"{self.name}님의 생일을 축하합니다! 이제 {self.age}세입니다."
    
    def get_age_group(self):
        """연령대 반환"""
        if self.age < 20:
            return "청소년"
        elif self.age < 60:
            return "성인"
        else:
            return "시니어"

# 객체 생성 및 사용
print("=== 기본 클래스 사용 ===")
person1 = Person("김파이썬", 25)
person2 = Person("이자바", 30)

print(person1.introduce())
print(person2.introduce())
print(f"{person1.name}의 연령대: {person1.get_age_group()}")
print(person1.have_birthday())

# ============================================================================
# 2. 클래스 변수와 인스턴스 변수 (Class vs Instance Variables)
# ============================================================================

print("\n" + "=" * 50)
print("2. 클래스 변수와 인스턴스 변수")
print("=" * 50)

class Student:
    """학생 클래스 - 클래스 변수와 인스턴스 변수 예제"""
    
    # 클래스 변수 (모든 인스턴스가 공유)
    school_name = "파이썬 대학교"
    total_students = 0
    grade_standards = {"A": 90, "B": 80, "C": 70, "D": 60}
    
    def __init__(self, name: str, student_id: str, major: str):
        # 인스턴스 변수 (각 인스턴스마다 고유)
        self.name = name
        self.student_id = student_id
        self.major = major
        self.grades = {}
        self.gpa = 0.0
        
        # 클래스 변수 증가
        Student.total_students += 1
    
    def add_grade(self, subject: str, score: int):
        """성적 추가"""
        if 0 <= score <= 100:
            self.grades[subject] = score
            self._calculate_gpa()
        else:
            raise ValueError("점수는 0-100 사이여야 합니다")
    
    def _calculate_gpa(self):
        """GPA 계산 (private 메서드)"""
        if not self.grades:
            self.gpa = 0.0
            return
        
        grade_points = {"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0, "F": 0.0}
        total_points = 0
        
        for score in self.grades.values():
            if score >= self.grade_standards["A"]:
                total_points += grade_points["A"]
            elif score >= self.grade_standards["B"]:
                total_points += grade_points["B"]
            elif score >= self.grade_standards["C"]:
                total_points += grade_points["C"]
            elif score >= self.grade_standards["D"]:
                total_points += grade_points["D"]
            else:
                total_points += grade_points["F"]
        
        self.gpa = total_points / len(self.grades)
    
    def get_grade_letter(self, subject: str) -> str:
        """과목별 등급 반환"""
        if subject not in self.grades:
            return "없음"
        
        score = self.grades[subject]
        for grade, min_score in self.grade_standards.items():
            if score >= min_score:
                return grade
        return "F"
    
    def get_student_info(self) -> str:
        """학생 정보 반환"""
        return f"""
=== 학생 정보 ===
학교: {self.school_name}
이름: {self.name}
학번: {self.student_id}
전공: {self.major}
GPA: {self.gpa:.2f}
수강 과목 수: {len(self.grades)}
        """.strip()
    
    @classmethod
    def get_school_info(cls):
        """학교 정보 반환 (클래스 메서드)"""
        return f"{cls.school_name}에 총 {cls.total_students}명의 학생이 있습니다."
    
    @classmethod
    def change_school_name(cls, new_name: str):
        """학교 이름 변경 (클래스 메서드)"""
        old_name = cls.school_name
        cls.school_name = new_name
        return f"학교 이름이 '{old_name}'에서 '{new_name}'으로 변경되었습니다."

# 학생 객체 생성 및 사용
print("=== 학생 클래스 사용 ===")
student1 = Student("김코딩", "2023001", "컴퓨터공학")
student2 = Student("이알고", "2023002", "소프트웨어학")
student3 = Student("박데이터", "2023003", "데이터사이언스")

# 성적 추가
student1.add_grade("Python", 95)
student1.add_grade("알고리즘", 88)
student1.add_grade("데이터구조", 92)

student2.add_grade("Python", 82)
student2.add_grade("웹개발", 90)

print(student1.get_student_info())
print(f"\nPython 과목 등급: {student1.get_grade_letter('Python')}")
print(Student.get_school_info())

# ============================================================================
# 3. 정적 메서드 (Static Methods)
# ============================================================================

print("\n" + "=" * 50)
print("3. 정적 메서드 (Static Methods)")
print("=" * 50)

class MathUtils:
    """수학 유틸리티 클래스"""
    
    PI = 3.14159
    E = 2.71828
    
    @staticmethod
    def is_prime(n: int) -> bool:
        """소수 판별 (정적 메서드)"""
        if n < 2:
            return False
        if n == 2:
            return True
        if n % 2 == 0:
            return False
        
        for i in range(3, int(math.sqrt(n)) + 1, 2):
            if n % i == 0:
                return False
        return True
    
    @staticmethod
    def factorial(n: int) -> int:
        """팩토리얼 계산"""
        if n < 0:
            raise ValueError("음수는 팩토리얼을 계산할 수 없습니다")
        if n <= 1:
            return 1
        
        result = 1
        for i in range(2, n + 1):
            result *= i
        return result
    
    @staticmethod
    def gcd(a: int, b: int) -> int:
        """최대공약수 계산"""
        while b:
            a, b = b, a % b
        return abs(a)
    
    @staticmethod
    def lcm(a: int, b: int) -> int:
        """최소공배수 계산"""
        return abs(a * b) // MathUtils.gcd(a, b)
    
    @classmethod
    def circle_area(cls, radius: float) -> float:
        """원의 넓이 계산 (클래스 메서드)"""
        return cls.PI * radius ** 2
    
    @classmethod
    def circle_circumference(cls, radius: float) -> float:
        """원의 둘레 계산"""
        return 2 * cls.PI * radius

# 정적 메서드 사용
print("=== 수학 유틸리티 사용 ===")
print(f"17은 소수인가? {MathUtils.is_prime(17)}")
print(f"18은 소수인가? {MathUtils.is_prime(18)}")
print(f"5! = {MathUtils.factorial(5)}")
print(f"gcd(12, 18) = {MathUtils.gcd(12, 18)}")
print(f"lcm(12, 18) = {MathUtils.lcm(12, 18)}")
print(f"반지름 5인 원의 넓이: {MathUtils.circle_area(5):.2f}")

# ============================================================================
# 4. 특수 메서드 (Special Methods / Magic Methods)
# ============================================================================

print("\n" + "=" * 50)
print("4. 특수 메서드 (Special Methods)")
print("=" * 50)

class Vector:
    """2D 벡터 클래스 - 특수 메서드 예제"""
    
    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y
    
    def __str__(self) -> str:
        """문자열 표현 (사용자용)"""
        return f"Vector({self.x}, {self.y})"
    
    def __repr__(self) -> str:
        """문자열 표현 (개발자용)"""
        return f"Vector(x={self.x}, y={self.y})"
    
    def __add__(self, other):
        """벡터 덧셈"""
        if isinstance(other, Vector):
            return Vector(self.x + other.x, self.y + other.y)
        return NotImplemented
    
    def __sub__(self, other):
        """벡터 뺄셈"""
        if isinstance(other, Vector):
            return Vector(self.x - other.x, self.y - other.y)
        return NotImplemented
    
    def __mul__(self, scalar):
        """스칼라 곱셈"""
        if isinstance(scalar, (int, float)):
            return Vector(self.x * scalar, self.y * scalar)
        return NotImplemented
    
    def __rmul__(self, scalar):
        """오른쪽 스칼라 곱셈"""
        return self.__mul__(scalar)
    
    def __eq__(self, other) -> bool:
        """동등성 비교"""
        if isinstance(other, Vector):
            return abs(self.x - other.x) < 1e-9 and abs(self.y - other.y) < 1e-9
        return False
    
    def __len__(self) -> int:
        """벡터의 크기 (정수로 반환)"""
        return int(self.magnitude())
    
    def __bool__(self) -> bool:
        """불린 변환 (영벡터가 아니면 True)"""
        return self.x != 0 or self.y != 0
    
    def __getitem__(self, index):
        """인덱스 접근"""
        if index == 0:
            return self.x
        elif index == 1:
            return self.y
        else:
            raise IndexError("벡터는 0, 1 인덱스만 지원합니다")
    
    def __setitem__(self, index, value):
        """인덱스 할당"""
        if index == 0:
            self.x = value
        elif index == 1:
            self.y = value
        else:
            raise IndexError("벡터는 0, 1 인덱스만 지원합니다")
    
    def magnitude(self) -> float:
        """벡터의 크기"""
        return math.sqrt(self.x ** 2 + self.y ** 2)
    
    def normalize(self):
        """단위벡터로 정규화"""
        mag = self.magnitude()
        if mag == 0:
            raise ValueError("영벡터는 정규화할 수 없습니다")
        return Vector(self.x / mag, self.y / mag)
    
    def dot_product(self, other) -> float:
        """내적 계산"""
        if isinstance(other, Vector):
            return self.x * other.x + self.y * other.y
        raise TypeError("벡터 타입이어야 합니다")

# 벡터 클래스 사용
print("=== 벡터 클래스 사용 ===")
v1 = Vector(3, 4)
v2 = Vector(1, 2)

print(f"v1: {v1}")
print(f"v2: {v2}")
print(f"v1 + v2: {v1 + v2}")
print(f"v1 - v2: {v1 - v2}")
print(f"v1 * 2: {v1 * 2}")
print(f"3 * v1: {3 * v1}")
print(f"v1 == v2: {v1 == v2}")
print(f"v1의 크기: {v1.magnitude():.2f}")
print(f"v1의 길이 (len): {len(v1)}")
print(f"v1이 영벡터가 아닌가? {bool(v1)}")
print(f"v1[0]: {v1[0]}, v1[1]: {v1[1]}")
print(f"v1과 v2의 내적: {v1.dot_product(v2)}")

# ============================================================================
# 5. 프로퍼티 (Properties)
# ============================================================================

print("\n" + "=" * 50)
print("5. 프로퍼티 (Properties)")
print("=" * 50)

class BankAccount:
    """은행 계좌 클래스 - 프로퍼티 예제"""
    
    def __init__(self, account_number: str, owner: str, initial_balance: float = 0):
        self.account_number = account_number
        self.owner = owner
        self._balance = initial_balance  # private 변수
        self._transaction_history = []
    
    @property
    def balance(self) -> float:
        """잔액 조회 (읽기 전용)"""
        return self._balance
    
    @property
    def transaction_count(self) -> int:
        """거래 횟수"""
        return len(self._transaction_history)
    
    @property
    def account_status(self) -> str:
        """계좌 상태"""
        if self._balance < 0:
            return "마이너스"
        elif self._balance == 0:
            return "잔액 없음"
        elif self._balance < 100000:
            return "일반"
        else:
            return "우대"
    
    def deposit(self, amount: float) -> bool:
        """입금"""
        if amount <= 0:
            raise ValueError("입금액은 0보다 커야 합니다")
        
        self._balance += amount
        self._add_transaction("입금", amount)
        return True
    
    def withdraw(self, amount: float) -> bool:
        """출금"""
        if amount <= 0:
            raise ValueError("출금액은 0보다 커야 합니다")
        
        if amount > self._balance:
            raise ValueError("잔액이 부족합니다")
        
        self._balance -= amount
        self._add_transaction("출금", amount)
        return True
    
    def transfer(self, target_account, amount: float) -> bool:
        """계좌 이체"""
        if not isinstance(target_account, BankAccount):
            raise TypeError("유효한 계좌 객체여야 합니다")
        
        self.withdraw(amount)
        target_account.deposit(amount)
        
        self._add_transaction(f"이체 → {target_account.owner}", amount)
        target_account._add_transaction(f"이체 ← {self.owner}", amount)
        
        return True
    
    def _add_transaction(self, transaction_type: str, amount: float):
        """거래 내역 추가 (private 메서드)"""
        transaction = {
            "timestamp": datetime.now(),
            "type": transaction_type,
            "amount": amount,
            "balance": self._balance
        }
        self._transaction_history.append(transaction)
    
    def get_transaction_history(self, limit: int = 5) -> List[dict]:
        """거래 내역 조회"""
        return self._transaction_history[-limit:]
    
    def get_account_info(self) -> str:
        """계좌 정보"""
        return f"""
=== 계좌 정보 ===
계좌번호: {self.account_number}
예금주: {self.owner}
잔액: {self.balance:,}원
계좌상태: {self.account_status}
거래횟수: {self.transaction_count}회
        """.strip()

# 은행 계좌 사용
print("=== 은행 계좌 사용 ===")
account1 = BankAccount("123-456-789", "김파이썬", 50000)
account2 = BankAccount("987-654-321", "이자바", 100000)

print(account1.get_account_info())

print(f"\n=== 거래 실행 ===")
account1.deposit(30000)
print(f"입금 후 잔액: {account1.balance:,}원")

account1.withdraw(20000)
print(f"출금 후 잔액: {account1.balance:,}원")

account1.transfer(account2, 15000)
print(f"이체 후 account1 잔액: {account1.balance:,}원")
print(f"이체 후 account2 잔액: {account2.balance:,}원")

print(f"\n=== 거래 내역 ===")
for transaction in account1.get_transaction_history():
    print(f"{transaction['timestamp'].strftime('%H:%M:%S')} | "
          f"{transaction['type']} | "
          f"{transaction['amount']:,}원 | "
          f"잔액: {transaction['balance']:,}원")

# ============================================================================
# 6. 접근 제어와 캡슐화 (Access Control and Encapsulation)
# ============================================================================

print("\n" + "=" * 50)
print("6. 접근 제어와 캡슐화")
print("=" * 50)

class Car:
    """자동차 클래스 - 접근 제어 예제"""
    
    def __init__(self, brand: str, model: str, year: int):
        self.brand = brand          # public
        self.model = model          # public
        self._year = year           # protected (관례상)
        self.__engine_started = False  # private (name mangling)
        self.__fuel_level = 100     # private
        self.__odometer = 0         # private
    
    @property
    def year(self) -> int:
        """연도 조회"""
        return self._year
    
    @property
    def is_running(self) -> bool:
        """엔진 상태 조회"""
        return self.__engine_started
    
    @property
    def fuel_level(self) -> int:
        """연료량 조회"""
        return self.__fuel_level
    
    @property
    def odometer(self) -> float:
        """주행거리 조회"""
        return self.__odometer
    
    def start_engine(self) -> str:
        """엔진 시동"""
        if self.__engine_started:
            return "이미 엔진이 켜져 있습니다"
        
        if self.__fuel_level <= 0:
            return "연료가 부족합니다"
        
        self.__engine_started = True
        return "엔진이 시작되었습니다"
    
    def stop_engine(self) -> str:
        """엔진 정지"""
        if not self.__engine_started:
            return "엔진이 이미 꺼져 있습니다"
        
        self.__engine_started = False
        return "엔진이 정지되었습니다"
    
    def drive(self, distance: float) -> str:
        """주행"""
        if not self.__engine_started:
            return "먼저 엔진을 시작해주세요"
        
        if distance <= 0:
            return "유효한 거리를 입력해주세요"
        
        # 연료 소모 계산 (10km당 1리터)
        fuel_needed = distance / 10
        
        if fuel_needed > self.__fuel_level:
            max_distance = self.__fuel_level * 10
            return f"연료가 부족합니다. 최대 {max_distance:.1f}km만 주행 가능합니다"
        
        self.__fuel_level -= fuel_needed
        self.__odometer += distance
        
        return f"{distance}km 주행했습니다. 남은 연료: {self.__fuel_level:.1f}L"
    
    def refuel(self, amount: float) -> str:
        """연료 보충"""
        if amount <= 0:
            return "유효한 연료량을 입력해주세요"
        
        if self.__fuel_level + amount > 100:
            amount = 100 - self.__fuel_level
        
        self.__fuel_level += amount
        return f"{amount:.1f}L 연료를 보충했습니다. 현재 연료: {self.__fuel_level:.1f}L"
    
    def get_car_info(self) -> str:
        """자동차 정보"""
        status = "운행 중" if self.__engine_started else "정지"
        return f"""
=== 자동차 정보 ===
브랜드: {self.brand}
모델: {self.model}
연도: {self._year}
상태: {status}
연료량: {self.__fuel_level:.1f}L
주행거리: {self.__odometer:.1f}km
        """.strip()

# 자동차 클래스 사용
print("=== 자동차 클래스 사용 ===")
my_car = Car("현대", "아반떼", 2022)

print(my_car.get_car_info())

print(f"\n=== 자동차 조작 ===")
print(my_car.start_engine())
print(my_car.drive(50))
print(my_car.drive(300))
print(my_car.refuel(20))
print(my_car.drive(100))
print(my_car.stop_engine())

print(f"\n최종 주행거리: {my_car.odometer}km")

# private 변수 접근 시도 (실패 예제)
print(f"\n=== 접근 제어 테스트 ===")
print(f"public 접근 - brand: {my_car.brand}")
print(f"protected 접근 - year: {my_car.year}")  # 프로퍼티로 접근

# 다음은 오류가 발생합니다 (주석 처리)
# print(my_car.__fuel_level)  # AttributeError
# print(my_car.__engine_started)  # AttributeError

# name mangling으로 접근 가능하지만 권장하지 않음
print(f"name mangling 접근 (권장하지 않음): {my_car._Car__fuel_level}")

# ============================================================================
# 7. 클래스와 객체 실습 예제
# ============================================================================

print("\n" + "=" * 50)
print("7. 종합 실습 예제")
print("=" * 50)

class Library:
    """도서관 관리 시스템"""
    
    def __init__(self, name: str):
        self.name = name
        self._books = {}  # ISBN: Book 객체
        self._members = {}  # member_id: Member 객체
        self._loans = {}  # loan_id: Loan 객체
        self._next_loan_id = 1
    
    def add_book(self, book):
        """도서 추가"""
        self._books[book.isbn] = book
        return f"도서 '{book.title}'이(가) 추가되었습니다"
    
    def add_member(self, member):
        """회원 추가"""
        self._members[member.member_id] = member
        return f"회원 '{member.name}'이(가) 등록되었습니다"
    
    def loan_book(self, member_id: str, isbn: str) -> str:
        """도서 대출"""
        if member_id not in self._members:
            return "등록되지 않은 회원입니다"
        
        if isbn not in self._books:
            return "등록되지 않은 도서입니다"
        
        book = self._books[isbn]
        member = self._members[member_id]
        
        if not book.is_available:
            return f"'{book.title}'은(는) 현재 대출 중입니다"
        
        loan_id = str(self._next_loan_id)
        self._next_loan_id += 1
        
        loan = Loan(loan_id, member, book)
        self._loans[loan_id] = loan
        
        book.loan()
        member.add_loan(loan)
        
        return f"'{book.title}'이(가) {member.name}님에게 대출되었습니다"
    
    def return_book(self, loan_id: str) -> str:
        """도서 반납"""
        if loan_id not in self._loans:
            return "유효하지 않은 대출 ID입니다"
        
        loan = self._loans[loan_id]
        if loan.is_returned:
            return "이미 반납된 도서입니다"
        
        loan.return_book()
        loan.book.return_book()
        
        return f"'{loan.book.title}'이(가) 반납되었습니다"
    
    def get_library_status(self) -> str:
        """도서관 현황"""
        total_books = len(self._books)
        available_books = sum(1 for book in self._books.values() if book.is_available)
        total_members = len(self._members)
        active_loans = sum(1 for loan in self._loans.values() if not loan.is_returned)
        
        return f"""
=== {self.name} 현황 ===
총 도서 수: {total_books}권
대출 가능: {available_books}권
대출 중: {total_books - available_books}권
총 회원 수: {total_members}명
활성 대출: {active_loans}건
        """.strip()

class Book:
    """도서 클래스"""
    
    def __init__(self, isbn: str, title: str, author: str, publisher: str, year: int):
        self.isbn = isbn
        self.title = title
        self.author = author
        self.publisher = publisher
        self.year = year
        self.is_available = True
        self.loan_count = 0
    
    def loan(self):
        """대출 처리"""
        self.is_available = False
        self.loan_count += 1
    
    def return_book(self):
        """반납 처리"""
        self.is_available = True
    
    def __str__(self):
        status = "대출 가능" if self.is_available else "대출 중"
        return f"'{self.title}' by {self.author} ({status})"

class Member:
    """회원 클래스"""
    
    def __init__(self, member_id: str, name: str, email: str):
        self.member_id = member_id
        self.name = name
        self.email = email
        self.loans = []
        self.registration_date = datetime.now()
    
    def add_loan(self, loan):
        """대출 기록 추가"""
        self.loans.append(loan)
    
    def get_current_loans(self):
        """현재 대출 중인 도서"""
        return [loan for loan in self.loans if not loan.is_returned]
    
    def get_loan_history(self):
        """대출 이력"""
        return self.loans.copy()

class Loan:
    """대출 클래스"""
    
    def __init__(self, loan_id: str, member, book):
        self.loan_id = loan_id
        self.member = member
        self.book = book
        self.loan_date = datetime.now()
        self.return_date = None
        self.is_returned = False
    
    def return_book(self):
        """반납 처리"""
        self.return_date = datetime.now()
        self.is_returned = True
    
    def get_loan_period(self) -> int:
        """대출 기간 (일수)"""
        end_date = self.return_date if self.return_date else datetime.now()
        return (end_date - self.loan_date).days

# 도서관 시스템 테스트
print("=== 도서관 관리 시스템 ===")

# 도서관 생성
library = Library("파이썬 도서관")

# 도서 추가
book1 = Book("978-1-111-111-11", "파이썬 프로그래밍", "김파이썬", "코딩출판사", 2023)
book2 = Book("978-2-222-222-22", "자료구조와 알고리즘", "이알고", "컴퓨터북스", 2022)
book3 = Book("978-3-333-333-33", "데이터 사이언스", "박데이터", "AI출판", 2023)

library.add_book(book1)
library.add_book(book2)
library.add_book(book3)

# 회원 추가
member1 = Member("M001", "김학생", "student@email.com")
member2 = Member("M002", "이연구", "researcher@email.com")

library.add_member(member1)
library.add_member(member2)

print(library.get_library_status())

# 대출 테스트
print(f"\n=== 대출 테스트 ===")
print(library.loan_book("M001", "978-1-111-111-11"))
print(library.loan_book("M001", "978-2-222-222-22"))
print(library.loan_book("M002", "978-1-111-111-11"))  # 이미 대출 중

print(library.get_library_status())

# 반납 테스트
print(f"\n=== 반납 테스트 ===")
print(library.return_book("1"))  # 첫 번째 대출 반납

print(library.get_library_status())

print("\n" + "=" * 50)
print("Python 객체지향 프로그래밍 1: 클래스와 객체 학습 완료!")
print("=" * 50)