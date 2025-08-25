"""
Python 기초 4: 예외 처리 (Exception Handling)

이 모듈에서는 Python의 예외 처리 메커니즘을 학습합니다.
try, except, finally, raise 등을 활용한 안전한 프로그래밍 기법을 다룹니다.
"""

import sys
import traceback
import logging
from typing import Optional, Union

# ============================================================================
# 1. 예외 처리 기초 (Exception Handling Basics)
# ============================================================================

print("=" * 50)
print("1. 예외 처리 기초 (Exception Handling Basics)")
print("=" * 50)

# 기본 try-except 구조
def basic_exception_handling():
    """기본적인 예외 처리"""
    print("=== 기본 예외 처리 ===")
    
    try:
        # 오류가 발생할 수 있는 코드
        result = 10 / 0
        print(f"결과: {result}")
    except ZeroDivisionError:
        print("0으로 나눌 수 없습니다!")
    
    print("프로그램이 계속 실행됩니다.")

# 여러 예외 처리
def multiple_exceptions():
    """여러 예외 처리"""
    print("\n=== 여러 예외 처리 ===")
    
    test_cases = [
        lambda: 10 / 0,           # ZeroDivisionError
        lambda: int("abc"),       # ValueError
        lambda: [1, 2, 3][10],    # IndexError
        lambda: {"a": 1}["b"]     # KeyError
    ]
    
    for i, test_func in enumerate(test_cases, 1):
        try:
            result = test_func()
            print(f"테스트 {i}: 성공 - {result}")
        except ZeroDivisionError:
            print(f"테스트 {i}: 0으로 나누기 오류")
        except ValueError:
            print(f"테스트 {i}: 값 변환 오류")
        except IndexError:
            print(f"테스트 {i}: 인덱스 범위 오류")
        except KeyError:
            print(f"테스트 {i}: 키 오류")

# 일반적인 예외 처리
def general_exception_handling():
    """일반적인 예외 처리"""
    print("\n=== 일반적인 예외 처리 ===")
    
    try:
        # 사용자 입력 시뮬레이션
        user_input = "invalid_number"
        number = int(user_input)
        result = 100 / number
        print(f"결과: {result}")
    except ValueError as e:
        print(f"숫자 변환 오류: {e}")
    except ZeroDivisionError as e:
        print(f"나누기 오류: {e}")
    except Exception as e:
        print(f"예상치 못한 오류: {type(e).__name__}: {e}")

basic_exception_handling()
multiple_exceptions()
general_exception_handling()

# ============================================================================
# 2. try-except-else-finally 구조
# ============================================================================

print("\n" + "=" * 50)
print("2. try-except-else-finally 구조")
print("=" * 50)

def complete_exception_structure():
    """완전한 예외 처리 구조"""
    print("=== 완전한 예외 처리 구조 ===")
    
    test_values = [10, 0, "abc"]
    
    for value in test_values:
        print(f"\n값 테스트: {value}")
        
        try:
            # 파일 열기 시뮬레이션
            print("  리소스 준비 중...")
            
            if isinstance(value, str):
                number = int(value)  # ValueError 발생 가능
            else:
                number = value
            
            result = 100 / number  # ZeroDivisionError 발생 가능
            
        except ValueError:
            print("  오류: 숫자로 변환할 수 없습니다")
        except ZeroDivisionError:
            print("  오류: 0으로 나눌 수 없습니다")
        else:
            # 예외가 발생하지 않았을 때만 실행
            print(f"  성공: 결과는 {result}")
        finally:
            # 항상 실행되는 블록
            print("  리소스 정리 완료")

complete_exception_structure()

# ============================================================================
# 3. 예외 정보 접근
# ============================================================================

print("\n" + "=" * 50)
print("3. 예외 정보 접근")
print("=" * 50)

def exception_information():
    """예외 정보 상세 접근"""
    print("=== 예외 정보 접근 ===")
    
    try:
        # 의도적으로 오류 발생
        numbers = [1, 2, 3]
        index = 10
        value = numbers[index]
    except IndexError as e:
        print(f"예외 타입: {type(e).__name__}")
        print(f"예외 메시지: {e}")
        print(f"예외 인수: {e.args}")
        
        # 트레이스백 정보
        import traceback
        print("트레이스백:")
        traceback.print_exc()

def detailed_error_info():
    """상세한 오류 정보"""
    print("\n=== 상세한 오류 정보 ===")
    
    try:
        # 중첩된 함수 호출에서 오류 발생
        def level1():
            def level2():
                def level3():
                    return 1 / 0
                return level3()
            return level2()
        
        level1()
    
    except Exception as e:
        print(f"오류 발생: {e}")
        
        # sys.exc_info() 사용
        exc_type, exc_value, exc_traceback = sys.exc_info()
        print(f"예외 타입: {exc_type}")
        print(f"예외 값: {exc_value}")
        
        # 상세 트레이스백
        print("\n상세 스택 트레이스:")
        for line in traceback.format_tb(exc_traceback):
            print(line.strip())

exception_information()
detailed_error_info()

# ============================================================================
# 4. 사용자 정의 예외
# ============================================================================

print("\n" + "=" * 50)
print("4. 사용자 정의 예외")
print("=" * 50)

# 기본 사용자 정의 예외
class CustomError(Exception):
    """기본 사용자 정의 예외"""
    pass

class ValidationError(Exception):
    """유효성 검사 오류"""
    def __init__(self, message, error_code=None):
        super().__init__(message)
        self.error_code = error_code

class AgeValidationError(ValidationError):
    """나이 유효성 검사 오류"""
    def __init__(self, age, message="잘못된 나이입니다"):
        super().__init__(f"{message}: {age}")
        self.age = age

def validate_age(age):
    """나이 유효성 검사"""
    if not isinstance(age, int):
        raise ValidationError("나이는 정수여야 합니다", "TYPE_ERROR")
    
    if age < 0:
        raise AgeValidationError(age, "나이는 0 이상이어야 합니다")
    
    if age > 150:
        raise AgeValidationError(age, "나이는 150 이하여야 합니다")
    
    return True

def test_custom_exceptions():
    """사용자 정의 예외 테스트"""
    print("=== 사용자 정의 예외 테스트 ===")
    
    test_ages = [25, -5, 200, "abc", 30]
    
    for age in test_ages:
        try:
            validate_age(age)
            print(f"나이 {age}: 유효함")
        except AgeValidationError as e:
            print(f"나이 검증 오류: {e}")
        except ValidationError as e:
            print(f"일반 검증 오류: {e} (코드: {e.error_code})")
        except Exception as e:
            print(f"예상치 못한 오류: {e}")

test_custom_exceptions()

# ============================================================================
# 5. raise 문 사용
# ============================================================================

print("\n" + "=" * 50)
print("5. raise 문 사용")
print("=" * 50)

def divide_positive_numbers(a, b):
    """양수만 나누기를 허용하는 함수"""
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        raise TypeError("인수는 숫자여야 합니다")
    
    if a <= 0 or b <= 0:
        raise ValueError("양수만 입력할 수 있습니다")
    
    if b == 0:
        raise ZeroDivisionError("0으로 나눌 수 없습니다")
    
    return a / b

def re_raise_example():
    """예외 재발생 예제"""
    print("=== 예외 재발생 예제 ===")
    
    try:
        result = divide_positive_numbers(-5, 3)
    except ValueError as e:
        print(f"값 오류 감지: {e}")
        print("로그에 기록 후 예외 재발생")
        raise  # 예외 재발생

def conditional_raise():
    """조건부 예외 발생"""
    print("\n=== 조건부 예외 발생 ===")
    
    def check_password_strength(password):
        """패스워드 강도 검사"""
        if len(password) < 8:
            raise ValueError("패스워드는 8자 이상이어야 합니다")
        
        if not any(c.isdigit() for c in password):
            raise ValueError("패스워드에 숫자가 포함되어야 합니다")
        
        if not any(c.isupper() for c in password):
            raise ValueError("패스워드에 대문자가 포함되어야 합니다")
        
        return True
    
    test_passwords = ["abc", "abcdefgh", "abcdefg1", "Abcdefg1"]
    
    for pwd in test_passwords:
        try:
            check_password_strength(pwd)
            print(f"패스워드 '{pwd}': 강도 검사 통과")
        except ValueError as e:
            print(f"패스워드 '{pwd}': {e}")

# raise 예제 실행
try:
    result = divide_positive_numbers(10, 5)
    print(f"정상 계산: {result}")
except Exception as e:
    print(f"오류: {e}")

try:
    re_raise_example()
except ValueError as e:
    print(f"재발생된 오류 처리: {e}")

conditional_raise()

# ============================================================================
# 6. 파일 처리와 예외 처리
# ============================================================================

print("\n" + "=" * 50)
print("6. 파일 처리와 예외 처리")
print("=" * 50)

def safe_file_operations():
    """안전한 파일 처리"""
    print("=== 안전한 파일 처리 ===")
    
    # 파일 읽기 (존재하지 않는 파일)
    filename = "nonexistent_file.txt"
    
    try:
        with open(filename, 'r', encoding='utf-8') as file:
            content = file.read()
            print(f"파일 내용: {content}")
    except FileNotFoundError:
        print(f"파일 '{filename}'을 찾을 수 없습니다")
    except PermissionError:
        print(f"파일 '{filename}'에 접근 권한이 없습니다")
    except IOError as e:
        print(f"파일 입출력 오류: {e}")

def create_and_read_file():
    """파일 생성 및 읽기"""
    print("\n=== 파일 생성 및 읽기 ===")
    
    filename = "test_file.txt"
    
    try:
        # 파일 쓰기
        with open(filename, 'w', encoding='utf-8') as file:
            file.write("Hello, Python!\n")
            file.write("예외 처리 학습 중입니다.\n")
        
        print(f"파일 '{filename}' 생성 완료")
        
        # 파일 읽기
        with open(filename, 'r', encoding='utf-8') as file:
            content = file.read()
            print(f"파일 내용:\n{content}")
        
    except Exception as e:
        print(f"파일 처리 오류: {e}")
    finally:
        # 파일 정리 (실제로는 필요시에만)
        try:
            import os
            if os.path.exists(filename):
                os.remove(filename)
                print(f"임시 파일 '{filename}' 삭제 완료")
        except Exception as e:
            print(f"파일 삭제 오류: {e}")

safe_file_operations()
create_and_read_file()

# ============================================================================
# 7. 로깅과 예외 처리
# ============================================================================

print("\n" + "=" * 50)
print("7. 로깅과 예외 처리")
print("=" * 50)

def setup_logging():
    """로깅 설정"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler()  # 콘솔 출력
        ]
    )
    return logging.getLogger(__name__)

def logging_with_exceptions():
    """로깅과 예외 처리 통합"""
    print("=== 로깅과 예외 처리 ===")
    
    logger = setup_logging()
    
    def risky_operation(value):
        """위험한 연산"""
        logger.info(f"연산 시작: {value}")
        
        try:
            if value < 0:
                raise ValueError("음수는 허용되지 않습니다")
            
            result = 100 / value
            logger.info(f"연산 성공: {result}")
            return result
            
        except ValueError as e:
            logger.error(f"값 오류: {e}")
            raise
        except ZeroDivisionError as e:
            logger.error(f"나누기 오류: {e}")
            raise
        except Exception as e:
            logger.critical(f"예상치 못한 오류: {e}")
            raise
        finally:
            logger.info("연산 종료")
    
    # 테스트 실행
    test_values = [10, 0, -5]
    
    for value in test_values:
        try:
            result = risky_operation(value)
        except Exception:
            pass  # 로그에 이미 기록됨

logging_with_exceptions()

# ============================================================================
# 8. 실습 예제들
# ============================================================================

print("\n" + "=" * 50)
print("8. 실습 예제들")
print("=" * 50)

def calculator_with_exceptions():
    """예외 처리가 포함된 계산기"""
    print("=== 안전한 계산기 ===")
    
    def safe_divide(a, b):
        """안전한 나누기"""
        try:
            return a / b
        except ZeroDivisionError:
            raise ValueError("0으로 나눌 수 없습니다")
        except TypeError:
            raise TypeError("숫자만 입력할 수 있습니다")
    
    def safe_sqrt(x):
        """안전한 제곱근"""
        import math
        
        try:
            if x < 0:
                raise ValueError("음수의 제곱근은 계산할 수 없습니다")
            return math.sqrt(x)
        except TypeError:
            raise TypeError("숫자만 입력할 수 있습니다")
    
    # 테스트 케이스
    operations = [
        ("나누기", lambda: safe_divide(10, 2)),
        ("0으로 나누기", lambda: safe_divide(10, 0)),
        ("제곱근", lambda: safe_sqrt(16)),
        ("음수 제곱근", lambda: safe_sqrt(-4)),
        ("타입 오류", lambda: safe_divide("a", "b"))
    ]
    
    for name, operation in operations:
        try:
            result = operation()
            print(f"{name}: 성공 - {result}")
        except (ValueError, TypeError) as e:
            print(f"{name}: 오류 - {e}")

def data_validator():
    """데이터 유효성 검사기"""
    print("\n=== 데이터 유효성 검사기 ===")
    
    class DataValidationError(Exception):
        """데이터 유효성 검사 오류"""
        pass
    
    def validate_email(email):
        """이메일 유효성 검사"""
        if not isinstance(email, str):
            raise DataValidationError("이메일은 문자열이어야 합니다")
        
        if '@' not in email:
            raise DataValidationError("이메일에 @가 포함되어야 합니다")
        
        if email.count('@') != 1:
            raise DataValidationError("이메일에 @는 하나만 있어야 합니다")
        
        local, domain = email.split('@')
        
        if not local:
            raise DataValidationError("이메일의 로컬 부분이 비어있습니다")
        
        if not domain:
            raise DataValidationError("이메일의 도메인 부분이 비어있습니다")
        
        if '.' not in domain:
            raise DataValidationError("도메인에 .이 포함되어야 합니다")
        
        return True
    
    def validate_phone(phone):
        """전화번호 유효성 검사"""
        if not isinstance(phone, str):
            raise DataValidationError("전화번호는 문자열이어야 합니다")
        
        # 숫자와 하이픈만 허용
        clean_phone = phone.replace('-', '').replace(' ', '')
        
        if not clean_phone.isdigit():
            raise DataValidationError("전화번호는 숫자와 하이픈만 포함해야 합니다")
        
        if len(clean_phone) < 10 or len(clean_phone) > 11:
            raise DataValidationError("전화번호는 10-11자리여야 합니다")
        
        return True
    
    # 테스트 데이터
    test_data = [
        ("email", "user@example.com", validate_email),
        ("email", "invalid-email", validate_email),
        ("email", "user@@example.com", validate_email),
        ("phone", "010-1234-5678", validate_phone),
        ("phone", "010-123-456", validate_phone),
        ("phone", "010-abcd-5678", validate_phone)
    ]
    
    for data_type, value, validator in test_data:
        try:
            validator(value)
            print(f"{data_type} '{value}': 유효함")
        except DataValidationError as e:
            print(f"{data_type} '{value}': {e}")

def retry_mechanism():
    """재시도 메커니즘"""
    print("\n=== 재시도 메커니즘 ===")
    
    import random
    import time
    
    def unreliable_operation():
        """불안정한 연산 시뮬레이션"""
        if random.random() < 0.7:  # 70% 확률로 실패
            raise ConnectionError("네트워크 연결 실패")
        return "성공!"
    
    def retry_operation(operation, max_retries=3, delay=1):
        """재시도 기능이 있는 연산 실행"""
        for attempt in range(max_retries + 1):
            try:
                result = operation()
                print(f"시도 {attempt + 1}: 성공 - {result}")
                return result
            
            except ConnectionError as e:
                if attempt < max_retries:
                    print(f"시도 {attempt + 1}: 실패 - {e}")
                    print(f"{delay}초 후 재시도...")
                    time.sleep(delay)
                else:
                    print(f"최대 재시도 횟수 초과: {e}")
                    raise
    
    # 재시도 테스트
    try:
        result = retry_operation(unreliable_operation, max_retries=3, delay=0.1)
    except ConnectionError as e:
        print(f"최종 실패: {e}")

def config_file_handler():
    """설정 파일 처리기"""
    print("\n=== 설정 파일 처리기 ===")
    
    import json
    
    class ConfigError(Exception):
        """설정 오류"""
        pass
    
    def load_config(filename):
        """설정 파일 로드"""
        try:
            with open(filename, 'r', encoding='utf-8') as file:
                config = json.load(file)
                return config
        
        except FileNotFoundError:
            raise ConfigError(f"설정 파일 '{filename}'을 찾을 수 없습니다")
        except json.JSONDecodeError as e:
            raise ConfigError(f"JSON 파싱 오류: {e}")
        except PermissionError:
            raise ConfigError(f"파일 '{filename}' 접근 권한이 없습니다")
    
    def validate_config(config):
        """설정 유효성 검사"""
        required_fields = ['database_url', 'api_key', 'debug_mode']
        
        for field in required_fields:
            if field not in config:
                raise ConfigError(f"필수 설정 항목이 누락됨: {field}")
        
        if not isinstance(config['debug_mode'], bool):
            raise ConfigError("debug_mode는 불린 값이어야 합니다")
        
        return True
    
    # 설정 파일 생성 및 테스트
    test_config = {
        "database_url": "sqlite:///test.db",
        "api_key": "test_key_123",
        "debug_mode": True
    }
    
    config_filename = "test_config.json"
    
    try:
        # 설정 파일 생성
        with open(config_filename, 'w', encoding='utf-8') as file:
            json.dump(test_config, file, indent=2)
        
        # 설정 파일 로드 및 검증
        config = load_config(config_filename)
        validate_config(config)
        print("설정 파일 로드 및 검증 성공")
        print(f"설정 내용: {config}")
        
    except ConfigError as e:
        print(f"설정 오류: {e}")
    finally:
        # 임시 파일 정리
        try:
            import os
            if os.path.exists(config_filename):
                os.remove(config_filename)
        except Exception:
            pass

# 실습 함수들 실행
calculator_with_exceptions()
data_validator()
retry_mechanism()
config_file_handler()

print("\n" + "=" * 50)
print("Python 기초 4: 예외 처리 학습 완료!")
print("=" * 50)