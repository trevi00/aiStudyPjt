"""
Python 기초 1: 변수, 자료형, 연산자
Variables, Data Types, and Operators

이 모듈에서는 Python의 기본적인 변수, 자료형, 연산자에 대해 학습합니다.
"""

# ============================================================================
# 1. 변수 (Variables)
# ============================================================================

print("=" * 50)
print("1. 변수 (Variables)")
print("=" * 50)

# 변수 선언과 할당
name = "Alice"
age = 25
height = 165.5
is_student = True

print(f"이름: {name}")
print(f"나이: {age}")
print(f"키: {height}cm")
print(f"학생 여부: {is_student}")

# 변수명 규칙
# 올바른 변수명
user_name = "Bob"
user1 = "Charlie"
_private_var = "hidden"

# 잘못된 변수명 (주석으로 표시)
# 1user = "Error"      # 숫자로 시작 불가
# user-name = "Error"  # 하이픈 사용 불가
# class = "Error"      # 예약어 사용 불가

print(f"\n변수명 예시:")
print(f"user_name: {user_name}")
print(f"user1: {user1}")
print(f"_private_var: {_private_var}")

# ============================================================================
# 2. 기본 자료형 (Basic Data Types)
# ============================================================================

print("\n" + "=" * 50)
print("2. 기본 자료형 (Basic Data Types)")
print("=" * 50)

# 숫자형 (Numeric Types)
integer_num = 42          # int (정수)
float_num = 3.14159       # float (실수)
complex_num = 3 + 4j      # complex (복소수)

print("숫자형:")
print(f"정수: {integer_num} (타입: {type(integer_num)})")
print(f"실수: {float_num} (타입: {type(float_num)})")
print(f"복소수: {complex_num} (타입: {type(complex_num)})")

# 문자열 (String)
single_quote = 'Hello'
double_quote = "World"
triple_quote = """여러 줄
문자열"""

print(f"\n문자열:")
print(f"작은따옴표: {single_quote}")
print(f"큰따옴표: {double_quote}")
print(f"삼중따옴표: {triple_quote}")

# 불린 (Boolean)
bool_true = True
bool_false = False

print(f"\n불린:")
print(f"참: {bool_true} (타입: {type(bool_true)})")
print(f"거짓: {bool_false} (타입: {type(bool_false)})")

# None (없음)
none_value = None
print(f"\nNone: {none_value} (타입: {type(none_value)})")

# ============================================================================
# 3. 컬렉션 자료형 (Collection Data Types)
# ============================================================================

print("\n" + "=" * 50)
print("3. 컬렉션 자료형 (Collection Data Types)")
print("=" * 50)

# 리스트 (List) - 순서가 있고 변경 가능
fruits = ["apple", "banana", "cherry"]
numbers = [1, 2, 3, 4, 5]
mixed = [1, "hello", 3.14, True]

print("리스트:")
print(f"과일: {fruits}")
print(f"숫자: {numbers}")
print(f"혼합: {mixed}")

# 튜플 (Tuple) - 순서가 있고 변경 불가능
coordinates = (10, 20)
rgb = (255, 128, 0)

print(f"\n튜플:")
print(f"좌표: {coordinates}")
print(f"RGB: {rgb}")

# 딕셔너리 (Dictionary) - 키-값 쌍
person = {
    "name": "Alice",
    "age": 25,
    "city": "Seoul"
}

print(f"\n딕셔너리:")
print(f"사람 정보: {person}")

# 집합 (Set) - 중복 없는 요소들
unique_numbers = {1, 2, 3, 4, 5}
duplicated = {1, 1, 2, 2, 3}  # 중복 제거됨

print(f"\n집합:")
print(f"고유 숫자: {unique_numbers}")
print(f"중복 제거: {duplicated}")

# ============================================================================
# 4. 산술 연산자 (Arithmetic Operators)
# ============================================================================

print("\n" + "=" * 50)
print("4. 산술 연산자 (Arithmetic Operators)")
print("=" * 50)

a = 10
b = 3

print(f"a = {a}, b = {b}")
print(f"덧셈 (a + b): {a + b}")
print(f"뺄셈 (a - b): {a - b}")
print(f"곱셈 (a * b): {a * b}")
print(f"나눗셈 (a / b): {a / b}")
print(f"몫 (a // b): {a // b}")
print(f"나머지 (a % b): {a % b}")
print(f"거듭제곱 (a ** b): {a ** b}")

# 복합 대입 연산자
x = 10
print(f"\n복합 대입 연산자:")
print(f"초기값: x = {x}")
x += 5
print(f"x += 5: {x}")
x -= 2
print(f"x -= 2: {x}")
x *= 3
print(f"x *= 3: {x}")
x //= 4
print(f"x //= 4: {x}")

# ============================================================================
# 5. 비교 연산자 (Comparison Operators)
# ============================================================================

print("\n" + "=" * 50)
print("5. 비교 연산자 (Comparison Operators)")
print("=" * 50)

x = 10
y = 20

print(f"x = {x}, y = {y}")
print(f"x == y: {x == y}")  # 같음
print(f"x != y: {x != y}")  # 다름
print(f"x < y: {x < y}")    # 작음
print(f"x <= y: {x <= y}")  # 작거나 같음
print(f"x > y: {x > y}")    # 큼
print(f"x >= y: {x >= y}")  # 크거나 같음

# 문자열 비교
str1 = "apple"
str2 = "banana"
print(f"\n문자열 비교:")
print(f"'{str1}' < '{str2}': {str1 < str2}")  # 사전순 비교

# ============================================================================
# 6. 논리 연산자 (Logical Operators)
# ============================================================================

print("\n" + "=" * 50)
print("6. 논리 연산자 (Logical Operators)")
print("=" * 50)

p = True
q = False

print(f"p = {p}, q = {q}")
print(f"p and q: {p and q}")  # 논리곱 (AND)
print(f"p or q: {p or q}")    # 논리합 (OR)
print(f"not p: {not p}")      # 부정 (NOT)

# 단축 평가 (Short-circuit evaluation)
print(f"\n단축 평가:")
result1 = False and print("이것은 실행되지 않음")
result2 = True or print("이것도 실행되지 않음")
print(f"result1: {result1}")
print(f"result2: {result2}")

# ============================================================================
# 7. 멤버십 연산자 (Membership Operators)
# ============================================================================

print("\n" + "=" * 50)
print("7. 멤버십 연산자 (Membership Operators)")
print("=" * 50)

fruits = ["apple", "banana", "cherry"]
text = "Hello World"

print(f"fruits: {fruits}")
print(f"'apple' in fruits: {'apple' in fruits}")
print(f"'grape' in fruits: {'grape' in fruits}")
print(f"'grape' not in fruits: {'grape' not in fruits}")

print(f"\ntext: '{text}'")
print(f"'Hello' in text: {'Hello' in text}")
print(f"'hello' in text: {'hello' in text}")  # 대소문자 구분

# ============================================================================
# 8. 신원 연산자 (Identity Operators)
# ============================================================================

print("\n" + "=" * 50)
print("8. 신원 연산자 (Identity Operators)")
print("=" * 50)

a = [1, 2, 3]
b = [1, 2, 3]
c = a

print(f"a = {a}")
print(f"b = {b}")
print(f"c = a")

print(f"a == b: {a == b}")    # 값이 같은지
print(f"a is b: {a is b}")    # 같은 객체인지
print(f"a is c: {a is c}")    # 같은 객체인지

print(f"id(a): {id(a)}")      # 객체의 메모리 주소
print(f"id(b): {id(b)}")
print(f"id(c): {id(c)}")

# ============================================================================
# 9. 타입 변환 (Type Conversion)
# ============================================================================

print("\n" + "=" * 50)
print("9. 타입 변환 (Type Conversion)")
print("=" * 50)

# 암시적 타입 변환
int_num = 10
float_num = 3.14
result = int_num + float_num  # int가 float로 자동 변환
print(f"암시적 변환: {int_num} + {float_num} = {result} (타입: {type(result)})")

# 명시적 타입 변환
print(f"\n명시적 변환:")
str_num = "123"
int_from_str = int(str_num)
print(f"str → int: '{str_num}' → {int_from_str}")

float_val = 3.14159
int_from_float = int(float_val)
print(f"float → int: {float_val} → {int_from_float}")

num = 42
str_from_int = str(num)
print(f"int → str: {num} → '{str_from_int}'")

# 불린 변환
print(f"\n불린 변환:")
print(f"bool(1): {bool(1)}")
print(f"bool(0): {bool(0)}")
print(f"bool(''): {bool('')}")
print(f"bool('hello'): {bool('hello')}")
print(f"bool([]): {bool([])}")
print(f"bool([1, 2, 3]): {bool([1, 2, 3])}")

# ============================================================================
# 10. 문자열 조작 (String Manipulation)
# ============================================================================

print("\n" + "=" * 50)
print("10. 문자열 조작 (String Manipulation)")
print("=" * 50)

# 문자열 인덱싱과 슬라이싱
text = "Python Programming"
print(f"문자열: '{text}'")
print(f"첫 번째 문자: '{text[0]}'")
print(f"마지막 문자: '{text[-1]}'")
print(f"처음 6글자: '{text[:6]}'")
print(f"7번째부터: '{text[7:]}'")
print(f"역순: '{text[::-1]}'")

# 문자열 메서드
name = "  alice BOB charlie  "
print(f"\n원본: '{name}'")
print(f"대문자: '{name.upper()}'")
print(f"소문자: '{name.lower()}'")
print(f"제목형: '{name.title()}'")
print(f"공백 제거: '{name.strip()}'")
print(f"단어 분리: {name.strip().split()}")

# 문자열 포매팅
age = 25
height = 175.5
print(f"\n문자열 포매팅:")
print(f"f-string: 나이는 {age}세, 키는 {height}cm입니다.")
print("format(): 나이는 {}세, 키는 {:.1f}cm입니다.".format(age, height))
print("% 포매팅: 나이는 %d세, 키는 %.1fcm입니다." % (age, height))

# ============================================================================
# 11. 실습 예제
# ============================================================================

print("\n" + "=" * 50)
print("11. 실습 예제")
print("=" * 50)

def variable_practice():
    """변수와 자료형 실습"""
    # 사용자 정보 저장
    user_info = {
        "name": "김파이썬",
        "age": 28,
        "height": 172.3,
        "hobbies": ["코딩", "독서", "영화감상"],
        "is_programmer": True,
        "languages": {"Python", "JavaScript", "Java"}
    }
    
    # 정보 출력
    print("=== 사용자 정보 ===")
    for key, value in user_info.items():
        print(f"{key}: {value} (타입: {type(value).__name__})")
    
    # 계산 예제
    birth_year = 2024 - user_info["age"]
    bmi = 65 / ((user_info["height"] / 100) ** 2)
    
    print(f"\n=== 계산 결과 ===")
    print(f"출생연도: {birth_year}년")
    print(f"BMI: {bmi:.2f}")
    
    # 조건부 메시지
    if user_info["is_programmer"]:
        message = f"{user_info['name']}님은 프로그래머입니다."
    else:
        message = f"{user_info['name']}님은 프로그래머가 아닙니다."
    
    print(f"메시지: {message}")

def calculator_example():
    """간단한 계산기 예제"""
    print("\n=== 간단한 계산기 ===")
    
    # 두 수 입력 (예제용 하드코딩)
    num1 = 15
    num2 = 4
    
    print(f"첫 번째 수: {num1}")
    print(f"두 번째 수: {num2}")
    print("-" * 20)
    
    # 모든 연산 수행
    operations = {
        "덧셈": num1 + num2,
        "뺄셈": num1 - num2,
        "곱셈": num1 * num2,
        "나눗셈": num1 / num2,
        "정수 나눗셈": num1 // num2,
        "나머지": num1 % num2,
        "거듭제곱": num1 ** num2
    }
    
    for operation, result in operations.items():
        print(f"{operation}: {result}")

def string_analysis():
    """문자열 분석 예제"""
    print("\n=== 문자열 분석 ===")
    
    text = "Python is awesome for data science and machine learning!"
    
    print(f"원본 텍스트: '{text}'")
    print(f"길이: {len(text)}글자")
    print(f"단어 수: {len(text.split())}개")
    print(f"대문자 개수: {sum(1 for c in text if c.isupper())}")
    print(f"소문자 개수: {sum(1 for c in text if c.islower())}")
    print(f"숫자 개수: {sum(1 for c in text if c.isdigit())}")
    print(f"공백 개수: {text.count(' ')}")
    
    # 특정 단어 찾기
    target_word = "Python"
    if target_word.lower() in text.lower():
        print(f"'{target_word}' 단어가 포함되어 있습니다.")
    else:
        print(f"'{target_word}' 단어가 포함되어 있지 않습니다.")

# 실습 함수들 실행
variable_practice()
calculator_example()
string_analysis()

print("\n" + "=" * 50)
print("Python 기초 1: 변수, 자료형, 연산자 학습 완료!")
print("=" * 50)