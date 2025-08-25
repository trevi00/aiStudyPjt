"""
Python 객체지향 프로그래밍 3: 캡슐화와 추상화 (Encapsulation and Abstraction)

이 모듈에서는 객체지향 프로그래밍의 핵심 원칙인 캡슐화와 추상화를 깊이 학습합니다.
- 접근 제어 (public, protected, private)
- 프로퍼티와 데코레이터
- getter, setter, deleter
- 추상 클래스와 인터페이스 고급 활용
- 데이터 은닉과 정보 은닉
- 불변 객체 (Immutable Objects)
- 컨텍스트 매니저
"""

from abc import ABC, abstractmethod
from typing import Any, Optional, List, Dict, Union
from dataclasses import dataclass, field
from datetime import datetime, date
import functools
import weakref

# ============================================================================
# 1. 고급 접근 제어 (Advanced Access Control)
# ============================================================================

print("=" * 50)
print("1. 고급 접근 제어 (Advanced Access Control)")
print("=" * 50)

class BankAccount:
    """은행 계좌 클래스 - 고급 캡슐화 예제"""
    
    # 클래스 변수 (모든 인스턴스가 공유)
    _bank_name = "파이썬 은행"
    _interest_rate = 0.03
    __account_counter = 1000000  # private 클래스 변수
    
    def __init__(self, owner: str, initial_balance: float = 0):
        # Public 속성
        self.owner = owner
        self.created_date = datetime.now()
        
        # Protected 속성 (관례상 _ 접두사)
        self._account_number = self._generate_account_number()
        self._transaction_history = []
        
        # Private 속성 (__ 접두사로 name mangling)
        self.__balance = 0
        self.__pin = None
        self.__is_frozen = False
        
        # 초기 입금
        if initial_balance > 0:
            self.deposit(initial_balance)
    
    @classmethod
    def _generate_account_number(cls) -> str:
        """계좌번호 생성 (protected 클래스 메서드)"""
        cls.__account_counter += 1
        return f"{cls._bank_name[:2].upper()}-{cls.__account_counter}"
    
    @property
    def balance(self) -> float:
        """잔액 조회 (읽기 전용 프로퍼티)"""
        return self.__balance
    
    @property
    def account_number(self) -> str:
        """계좌번호 조회 (읽기 전용)"""
        return self._account_number
    
    @property
    def is_frozen(self) -> bool:
        """계좌 동결 상태 조회"""
        return self.__is_frozen
    
    def set_pin(self, new_pin: str) -> bool:
        """PIN 설정"""
        if len(new_pin) != 4 or not new_pin.isdigit():
            raise ValueError("PIN은 4자리 숫자여야 합니다")
        
        self.__pin = new_pin
        return True
    
    def _verify_pin(self, pin: str) -> bool:
        """PIN 확인 (protected 메서드)"""
        return self.__pin == pin
    
    def deposit(self, amount: float) -> bool:
        """입금"""
        if self.__is_frozen:
            raise ValueError("동결된 계좌에는 입금할 수 없습니다")
        
        if amount <= 0:
            raise ValueError("입금액은 0보다 커야 합니다")
        
        self.__balance += amount
        self._add_transaction("입금", amount)
        return True
    
    def withdraw(self, amount: float, pin: str) -> bool:
        """출금 (PIN 확인 필요)"""
        if self.__is_frozen:
            raise ValueError("동결된 계좌에서는 출금할 수 없습니다")
        
        if not self._verify_pin(pin):
            raise ValueError("PIN이 올바르지 않습니다")
        
        if amount <= 0:
            raise ValueError("출금액은 0보다 커야 합니다")
        
        if amount > self.__balance:
            raise ValueError("잔액이 부족합니다")
        
        self.__balance -= amount
        self._add_transaction("출금", amount)
        return True
    
    def _add_transaction(self, transaction_type: str, amount: float):
        """거래 내역 추가 (protected 메서드)"""
        transaction = {
            "timestamp": datetime.now(),
            "type": transaction_type,
            "amount": amount,
            "balance": self.__balance
        }
        self._transaction_history.append(transaction)
    
    def __freeze_account(self):
        """계좌 동결 (private 메서드)"""
        self.__is_frozen = True
    
    def __unfreeze_account(self):
        """계좌 동결 해제 (private 메서드)"""
        self.__is_frozen = False
    
    def admin_freeze(self, admin_key: str):
        """관리자용 계좌 동결"""
        if admin_key != "ADMIN_2023":
            raise ValueError("관리자 권한이 없습니다")
        self.__freeze_account()
    
    def admin_unfreeze(self, admin_key: str):
        """관리자용 계좌 동결 해제"""
        if admin_key != "ADMIN_2023":
            raise ValueError("관리자 권한이 없습니다")
        self.__unfreeze_account()
    
    def get_transaction_history(self, pin: str, limit: int = 10) -> List[Dict]:
        """거래 내역 조회 (PIN 확인 필요)"""
        if not self._verify_pin(pin):
            raise ValueError("PIN이 올바르지 않습니다")
        
        return self._transaction_history[-limit:].copy()
    
    def __str__(self) -> str:
        """문자열 표현"""
        status = "동결" if self.__is_frozen else "정상"
        return f"계좌번호: {self._account_number}, 예금주: {self.owner}, 상태: {status}"
    
    def __repr__(self) -> str:
        """개발자용 문자열 표현"""
        return f"BankAccount(owner='{self.owner}', balance={self.__balance})"

# 캡슐화 예제 실행
print("=== 캡슐화 예제 ===")
account = BankAccount("김파이썬", 100000)
account.set_pin("1234")

print(account)
print(f"잔액: {account.balance:,}원")
print(f"계좌번호: {account.account_number}")

# 정상적인 접근
account.deposit(50000)
account.withdraw(30000, "1234")

# 잘못된 접근 시도
try:
    account.withdraw(20000, "9999")  # 틀린 PIN
except ValueError as e:
    print(f"오류: {e}")

# Private 속성 접근 시도
try:
    print(account.__balance)  # AttributeError
except AttributeError:
    print("Private 속성에 직접 접근할 수 없습니다")

# Name mangling을 통한 접근 (권장하지 않음)
print(f"Name mangling 접근: {account._BankAccount__balance}")

# ============================================================================
# 2. 프로퍼티 고급 활용 (Advanced Properties)
# ============================================================================

print("\n" + "=" * 50)
print("2. 프로퍼티 고급 활용 (Advanced Properties)")
print("=" * 50)

class Temperature:
    """온도 클래스 - 프로퍼티 고급 예제"""
    
    def __init__(self, celsius: float = 0):
        self._celsius = celsius
        self._history = [celsius]
    
    @property
    def celsius(self) -> float:
        """섭씨 온도"""
        return self._celsius
    
    @celsius.setter
    def celsius(self, value: float):
        """섭씨 온도 설정"""
        if value < -273.15:
            raise ValueError("절대 영도보다 낮을 수 없습니다")
        self._celsius = value
        self._history.append(value)
    
    @celsius.deleter
    def celsius(self):
        """섭씨 온도 삭제 (0으로 초기화)"""
        self._celsius = 0
        self._history.append(0)
    
    @property
    def fahrenheit(self) -> float:
        """화씨 온도"""
        return (self._celsius * 9/5) + 32
    
    @fahrenheit.setter
    def fahrenheit(self, value: float):
        """화씨 온도 설정"""
        celsius_value = (value - 32) * 5/9
        self.celsius = celsius_value  # setter를 통해 검증
    
    @property
    def kelvin(self) -> float:
        """켈빈 온도"""
        return self._celsius + 273.15
    
    @kelvin.setter
    def kelvin(self, value: float):
        """켈빈 온도 설정"""
        if value < 0:
            raise ValueError("켈빈 온도는 0보다 낮을 수 없습니다")
        self.celsius = value - 273.15
    
    @property
    def temperature_scale(self) -> str:
        """온도 범위 판별"""
        if self._celsius < 0:
            return "빙점 이하"
        elif self._celsius < 100:
            return "상온"
        else:
            return "끓는점 이상"
    
    @property
    def history(self) -> List[float]:
        """온도 변경 이력 (읽기 전용)"""
        return self._history.copy()
    
    def reset_history(self):
        """이력 초기화"""
        self._history = [self._celsius]
    
    def __str__(self) -> str:
        return f"{self._celsius:.1f}°C ({self.fahrenheit:.1f}°F, {self.kelvin:.1f}K)"

# 프로퍼티 예제
print("=== 프로퍼티 예제 ===")
temp = Temperature(25)
print(f"초기 온도: {temp}")
print(f"온도 범위: {temp.temperature_scale}")

# 다양한 방법으로 온도 설정
temp.fahrenheit = 100  # 화씨로 설정
print(f"화씨 100도로 설정: {temp}")

temp.kelvin = 300  # 켈빈으로 설정
print(f"켈빈 300도로 설정: {temp}")

print(f"온도 변경 이력: {temp.history}")

# deleter 사용
del temp.celsius
print(f"온도 삭제 후: {temp}")

# ============================================================================
# 3. 계산된 프로퍼티와 캐싱 (Computed Properties and Caching)
# ============================================================================

print("\n" + "=" * 50)
print("3. 계산된 프로퍼티와 캐싱")
print("=" * 50)

class GeometricShape:
    """기하학적 도형 클래스 - 계산된 프로퍼티 예제"""
    
    def __init__(self):
        self._cache = {}
        self._dirty_flags = set()
    
    def _invalidate_cache(self, *properties):
        """캐시 무효화"""
        for prop in properties:
            if prop in self._cache:
                del self._cache[prop]
            self._dirty_flags.add(prop)
    
    def _get_cached_or_compute(self, property_name: str, compute_func):
        """캐시된 값 반환 또는 계산"""
        if property_name not in self._cache:
            self._cache[property_name] = compute_func()
            self._dirty_flags.discard(property_name)
        return self._cache[property_name]

class Circle(GeometricShape):
    """원 클래스"""
    
    def __init__(self, radius: float):
        super().__init__()
        self._radius = radius
    
    @property
    def radius(self) -> float:
        return self._radius
    
    @radius.setter
    def radius(self, value: float):
        if value <= 0:
            raise ValueError("반지름은 0보다 커야 합니다")
        self._radius = value
        self._invalidate_cache("area", "circumference", "diameter")
    
    @property
    def diameter(self) -> float:
        """지름 (캐싱됨)"""
        return self._get_cached_or_compute("diameter", lambda: 2 * self._radius)
    
    @property
    def area(self) -> float:
        """넓이 (캐싱됨)"""
        import math
        return self._get_cached_or_compute("area", lambda: math.pi * self._radius ** 2)
    
    @property
    def circumference(self) -> float:
        """둘레 (캐싱됨)"""
        import math
        return self._get_cached_or_compute("circumference", lambda: 2 * math.pi * self._radius)
    
    def get_cache_status(self) -> Dict:
        """캐시 상태 확인"""
        return {
            "cached_properties": list(self._cache.keys()),
            "dirty_flags": list(self._dirty_flags),
            "cache_size": len(self._cache)
        }

# 캐싱 예제
print("=== 계산된 프로퍼티와 캐싱 ===")
circle = Circle(5)

print(f"반지름: {circle.radius}")
print(f"캐시 상태: {circle.get_cache_status()}")

print(f"지름: {circle.diameter}")  # 첫 계산
print(f"넓이: {circle.area:.2f}")  # 첫 계산
print(f"캐시 상태: {circle.get_cache_status()}")

print(f"지름: {circle.diameter}")  # 캐시에서 반환
print(f"넓이: {circle.area:.2f}")  # 캐시에서 반환

# 반지름 변경 시 캐시 무효화
circle.radius = 10
print(f"반지름 변경 후 캐시 상태: {circle.get_cache_status()}")

print(f"새로운 지름: {circle.diameter}")  # 재계산
print(f"새로운 넓이: {circle.area:.2f}")  # 재계산

# ============================================================================
# 4. 추상화 고급 패턴 (Advanced Abstraction Patterns)
# ============================================================================

print("\n" + "=" * 50)
print("4. 추상화 고급 패턴")
print("=" * 50)

class DataProcessor(ABC):
    """데이터 처리기 추상 클래스"""
    
    def __init__(self, name: str):
        self.name = name
        self._processed_count = 0
        self._error_count = 0
    
    @abstractmethod
    def validate_data(self, data: Any) -> bool:
        """데이터 유효성 검사"""
        pass
    
    @abstractmethod
    def transform_data(self, data: Any) -> Any:
        """데이터 변환"""
        pass
    
    @abstractmethod
    def save_data(self, data: Any) -> bool:
        """데이터 저장"""
        pass
    
    def process(self, data: Any) -> bool:
        """템플릿 메서드 패턴"""
        try:
            # 1. 유효성 검사
            if not self.validate_data(data):
                raise ValueError("유효하지 않은 데이터입니다")
            
            # 2. 데이터 변환
            transformed_data = self.transform_data(data)
            
            # 3. 데이터 저장
            if self.save_data(transformed_data):
                self._processed_count += 1
                self._log_success(data)
                return True
            else:
                raise Exception("데이터 저장 실패")
                
        except Exception as e:
            self._error_count += 1
            self._log_error(data, e)
            return False
    
    def _log_success(self, data: Any):
        """성공 로그 (protected 메서드)"""
        print(f"[{self.name}] 데이터 처리 성공: {type(data).__name__}")
    
    def _log_error(self, data: Any, error: Exception):
        """오류 로그 (protected 메서드)"""
        print(f"[{self.name}] 데이터 처리 실패: {error}")
    
    def get_statistics(self) -> Dict:
        """처리 통계"""
        total = self._processed_count + self._error_count
        success_rate = (self._processed_count / total * 100) if total > 0 else 0
        
        return {
            "processed": self._processed_count,
            "errors": self._error_count,
            "total": total,
            "success_rate": f"{success_rate:.1f}%"
        }

class CSVProcessor(DataProcessor):
    """CSV 데이터 처리기"""
    
    def __init__(self):
        super().__init__("CSV 처리기")
        self._saved_data = []  # 메모리에 저장 (예제용)
    
    def validate_data(self, data: Any) -> bool:
        """CSV 데이터 유효성 검사"""
        if not isinstance(data, str):
            return False
        
        lines = data.strip().split('\n')
        if len(lines) < 2:  # 헤더 + 최소 1개 데이터 행
            return False
        
        # 모든 행이 같은 수의 컬럼을 가지는지 확인
        header_cols = len(lines[0].split(','))
        return all(len(line.split(',')) == header_cols for line in lines[1:])
    
    def transform_data(self, data: str) -> List[Dict]:
        """CSV를 딕셔너리 리스트로 변환"""
        lines = data.strip().split('\n')
        headers = [h.strip() for h in lines[0].split(',')]
        
        result = []
        for line in lines[1:]:
            values = [v.strip() for v in line.split(',')]
            row_dict = dict(zip(headers, values))
            result.append(row_dict)
        
        return result
    
    def save_data(self, data: List[Dict]) -> bool:
        """데이터 저장"""
        self._saved_data.extend(data)
        return True
    
    def get_saved_data(self) -> List[Dict]:
        """저장된 데이터 조회"""
        return self._saved_data.copy()

class JSONProcessor(DataProcessor):
    """JSON 데이터 처리기"""
    
    def __init__(self):
        super().__init__("JSON 처리기")
        self._saved_data = []
    
    def validate_data(self, data: Any) -> bool:
        """JSON 데이터 유효성 검사"""
        import json
        try:
            if isinstance(data, str):
                json.loads(data)
            elif isinstance(data, (dict, list)):
                json.dumps(data)
            else:
                return False
            return True
        except json.JSONDecodeError:
            return False
    
    def transform_data(self, data: Any) -> Dict:
        """JSON 데이터 변환"""
        import json
        
        if isinstance(data, str):
            parsed_data = json.loads(data)
        else:
            parsed_data = data
        
        # 변환 예제: 모든 문자열 값을 소문자로
        def transform_recursive(obj):
            if isinstance(obj, dict):
                return {k: transform_recursive(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [transform_recursive(item) for item in obj]
            elif isinstance(obj, str):
                return obj.lower()
            else:
                return obj
        
        return transform_recursive(parsed_data)
    
    def save_data(self, data: Dict) -> bool:
        """데이터 저장"""
        self._saved_data.append(data)
        return True
    
    def get_saved_data(self) -> List[Dict]:
        """저장된 데이터 조회"""
        return self._saved_data.copy()

# 추상화 패턴 예제
print("=== 추상화 패턴 예제 ===")

# CSV 처리기 테스트
csv_processor = CSVProcessor()
csv_data = """name,age,city
Alice,25,Seoul
Bob,30,Busan
Charlie,35,Daegu"""

print("CSV 데이터 처리:")
success = csv_processor.process(csv_data)
print(f"처리 결과: {'성공' if success else '실패'}")
print(f"저장된 데이터: {csv_processor.get_saved_data()}")
print(f"통계: {csv_processor.get_statistics()}")

# JSON 처리기 테스트
json_processor = JSONProcessor()
json_data = {"Name": "ALICE", "Age": 25, "City": "SEOUL"}

print(f"\nJSON 데이터 처리:")
success = json_processor.process(json_data)
print(f"처리 결과: {'성공' if success else '실패'}")
print(f"저장된 데이터: {json_processor.get_saved_data()}")

# 잘못된 데이터 처리
print(f"\n잘못된 데이터 처리:")
csv_processor.process("invalid,csv\ndata")  # 컬럼 수 불일치
json_processor.process("invalid json")     # 잘못된 JSON

print(f"CSV 처리기 최종 통계: {csv_processor.get_statistics()}")
print(f"JSON 처리기 최종 통계: {json_processor.get_statistics()}")

# ============================================================================
# 5. 불변 객체 (Immutable Objects)
# ============================================================================

print("\n" + "=" * 50)
print("5. 불변 객체 (Immutable Objects)")
print("=" * 50)

@dataclass(frozen=True)
class Point:
    """불변 점 클래스"""
    x: float
    y: float
    
    def distance_from_origin(self) -> float:
        """원점으로부터의 거리"""
        return (self.x ** 2 + self.y ** 2) ** 0.5
    
    def distance_to(self, other: 'Point') -> float:
        """다른 점까지의 거리"""
        return ((self.x - other.x) ** 2 + (self.y - other.y) ** 2) ** 0.5
    
    def translate(self, dx: float, dy: float) -> 'Point':
        """이동 (새로운 객체 반환)"""
        return Point(self.x + dx, self.y + dy)

class ImmutableBankAccount:
    """불변 은행계좌 클래스"""
    
    def __init__(self, owner: str, balance: float, account_number: str):
        # 한 번만 설정 가능하도록 __setattr__ 오버라이딩
        object.__setattr__(self, '_owner', owner)
        object.__setattr__(self, '_balance', balance)
        object.__setattr__(self, '_account_number', account_number)
        object.__setattr__(self, '_frozen', True)
    
    def __setattr__(self, name, value):
        """속성 설정 방지"""
        if hasattr(self, '_frozen') and self._frozen:
            raise AttributeError("불변 객체는 수정할 수 없습니다")
        super().__setattr__(name, value)
    
    def __delattr__(self, name):
        """속성 삭제 방지"""
        raise AttributeError("불변 객체는 삭제할 수 없습니다")
    
    @property
    def owner(self) -> str:
        return self._owner
    
    @property
    def balance(self) -> float:
        return self._balance
    
    @property
    def account_number(self) -> str:
        return self._account_number
    
    def deposit(self, amount: float) -> 'ImmutableBankAccount':
        """입금 (새로운 객체 반환)"""
        if amount <= 0:
            raise ValueError("입금액은 0보다 커야 합니다")
        
        return ImmutableBankAccount(
            self._owner,
            self._balance + amount,
            self._account_number
        )
    
    def withdraw(self, amount: float) -> 'ImmutableBankAccount':
        """출금 (새로운 객체 반환)"""
        if amount <= 0:
            raise ValueError("출금액은 0보다 커야 합니다")
        
        if amount > self._balance:
            raise ValueError("잔액이 부족합니다")
        
        return ImmutableBankAccount(
            self._owner,
            self._balance - amount,
            self._account_number
        )
    
    def __str__(self) -> str:
        return f"계좌: {self._account_number}, 예금주: {self._owner}, 잔액: {self._balance:,}원"
    
    def __eq__(self, other) -> bool:
        if not isinstance(other, ImmutableBankAccount):
            return False
        return (self._account_number == other._account_number and
                self._balance == other._balance)
    
    def __hash__(self) -> int:
        """해시 가능하도록 만들기"""
        return hash((self._account_number, self._balance))

# 불변 객체 예제
print("=== 불변 객체 예제 ===")

# Point 클래스 (dataclass frozen)
point1 = Point(3, 4)
point2 = point1.translate(2, 1)

print(f"원본 점: {point1}")
print(f"이동된 점: {point2}")
print(f"원점으로부터의 거리: {point1.distance_from_origin():.2f}")

# 수정 시도 (오류 발생)
try:
    point1.x = 10  # FrozenInstanceError
except Exception as e:
    print(f"Point 수정 시도 오류: {type(e).__name__}")

# 불변 은행계좌
account = ImmutableBankAccount("김파이썬", 100000, "ACC-001")
print(f"\n원본 계좌: {account}")

# 거래 (새로운 객체 생성)
account_after_deposit = account.deposit(50000)
account_after_withdraw = account_after_deposit.withdraw(30000)

print(f"입금 후: {account_after_deposit}")
print(f"출금 후: {account_after_withdraw}")
print(f"원본은 그대로: {account}")

# 수정 시도 (오류 발생)
try:
    account.balance = 200000  # AttributeError
except AttributeError as e:
    print(f"계좌 수정 시도 오류: {e}")

# ============================================================================
# 6. 컨텍스트 매니저 (Context Managers)
# ============================================================================

print("\n" + "=" * 50)
print("6. 컨텍스트 매니저 (Context Managers)")
print("=" * 50)

class DatabaseConnection:
    """데이터베이스 연결 컨텍스트 매니저"""
    
    def __init__(self, db_name: str):
        self.db_name = db_name
        self.is_connected = False
        self.transaction_count = 0
    
    def __enter__(self):
        """컨텍스트 진입"""
        print(f"데이터베이스 '{self.db_name}' 연결 중...")
        self.is_connected = True
        print("데이터베이스 연결 완료")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """컨텍스트 종료"""
        print(f"데이터베이스 '{self.db_name}' 연결 종료 중...")
        self.is_connected = False
        
        if exc_type is not None:
            print(f"오류 발생으로 인한 롤백: {exc_val}")
            return False  # 예외 전파
        else:
            print("정상적으로 커밋")
            print("데이터베이스 연결 종료 완료")
            return True
    
    def execute_query(self, query: str) -> str:
        """쿼리 실행"""
        if not self.is_connected:
            raise RuntimeError("데이터베이스에 연결되지 않았습니다")
        
        self.transaction_count += 1
        return f"쿼리 실행: {query} (트랜잭션 #{self.transaction_count})"

class TimedOperation:
    """실행 시간 측정 컨텍스트 매니저"""
    
    def __init__(self, operation_name: str):
        self.operation_name = operation_name
        self.start_time = None
        self.end_time = None
    
    def __enter__(self):
        """타이머 시작"""
        import time
        self.start_time = time.time()
        print(f"'{self.operation_name}' 작업 시작")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """타이머 종료"""
        import time
        self.end_time = time.time()
        duration = self.end_time - self.start_time
        
        if exc_type is not None:
            print(f"'{self.operation_name}' 작업 실패 (실행 시간: {duration:.3f}초)")
        else:
            print(f"'{self.operation_name}' 작업 완료 (실행 시간: {duration:.3f}초)")
        
        return False  # 예외 전파
    
    @property
    def duration(self) -> Optional[float]:
        """실행 시간 반환"""
        if self.start_time and self.end_time:
            return self.end_time - self.start_time
        return None

from contextlib import contextmanager

@contextmanager
def temporary_setting(obj, attr_name: str, temp_value):
    """임시 설정 컨텍스트 매니저 (데코레이터 버전)"""
    old_value = getattr(obj, attr_name)
    setattr(obj, attr_name, temp_value)
    print(f"{attr_name}을(를) {old_value}에서 {temp_value}로 임시 변경")
    
    try:
        yield obj
    finally:
        setattr(obj, attr_name, old_value)
        print(f"{attr_name}을(를) 원래 값 {old_value}로 복원")

class ConfigManager:
    """설정 관리자"""
    
    def __init__(self):
        self.debug_mode = False
        self.log_level = "INFO"
        self.max_connections = 10

# 컨텍스트 매니저 예제
print("=== 컨텍스트 매니저 예제 ===")

# 데이터베이스 연결 컨텍스트 매니저
print("1. 데이터베이스 연결 관리:")
with DatabaseConnection("user_db") as db:
    print(db.execute_query("SELECT * FROM users"))
    print(db.execute_query("UPDATE users SET last_login = NOW()"))

print("\n2. 오류 상황에서의 데이터베이스 연결:")
try:
    with DatabaseConnection("error_db") as db:
        print(db.execute_query("SELECT * FROM users"))
        raise ValueError("의도적 오류 발생")
except ValueError:
    print("오류가 처리되었습니다")

print("\n3. 실행 시간 측정:")
with TimedOperation("복잡한 계산") as timer:
    import time
    # 복잡한 작업 시뮬레이션
    total = sum(i**2 for i in range(100000))
    time.sleep(0.1)  # 추가 지연
    print(f"계산 결과: {total}")

print(f"측정된 실행 시간: {timer.duration:.3f}초")

print("\n4. 임시 설정 변경:")
config = ConfigManager()
print(f"원본 설정 - debug: {config.debug_mode}, log_level: {config.log_level}")

with temporary_setting(config, "debug_mode", True):
    print(f"임시 설정 - debug: {config.debug_mode}")
    with temporary_setting(config, "log_level", "DEBUG"):
        print(f"중첩 임시 설정 - log_level: {config.log_level}")

print(f"복원된 설정 - debug: {config.debug_mode}, log_level: {config.log_level}")

print("\n" + "=" * 50)
print("Python 객체지향 프로그래밍 3: 캡슐화와 추상화 학습 완료!")
print("=" * 50)