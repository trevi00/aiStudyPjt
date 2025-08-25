"""
Python 기초 3: 함수와 모듈 (Functions and Modules)

이 모듈에서는 Python의 함수 정의, 호출, 매개변수 전달 방식과
모듈 시스템을 학습합니다.
"""

import math
import random
import datetime
from typing import List, Dict, Optional, Union

# ============================================================================
# 1. 함수 기초 (Function Basics)
# ============================================================================

print("=" * 50)
print("1. 함수 기초 (Function Basics)")
print("=" * 50)

# 기본 함수 정의
def greet():
    """인사 함수"""
    print("안녕하세요!")

def greet_with_name(name):
    """이름을 받는 인사 함수"""
    print(f"안녕하세요, {name}님!")

def add_numbers(a, b):
    """두 수를 더하는 함수"""
    result = a + b
    return result

# 함수 호출
greet()
greet_with_name("Alice")
sum_result = add_numbers(5, 3)
print(f"5 + 3 = {sum_result}")

# 여러 값 반환
def get_name_age():
    """이름과 나이를 반환하는 함수"""
    return "Bob", 25

name, age = get_name_age()
print(f"이름: {name}, 나이: {age}")

# ============================================================================
# 2. 매개변수와 인수 (Parameters and Arguments)
# ============================================================================

print("\n" + "=" * 50)
print("2. 매개변수와 인수 (Parameters and Arguments)")
print("=" * 50)

# 기본값 매개변수
def introduce(name, age=25, city="서울"):
    """자기소개 함수 (기본값 포함)"""
    print(f"저는 {name}이고, {age}세이며, {city}에 살고 있습니다.")

introduce("Alice")
introduce("Bob", 30)
introduce("Charlie", 28, "부산")

# 키워드 인수
introduce(city="대구", name="Diana", age=22)

# 가변 위치 인수 (*args)
def sum_all(*numbers):
    """여러 숫자의 합을 구하는 함수"""
    total = sum(numbers)
    print(f"입력된 숫자들: {numbers}")
    print(f"합계: {total}")
    return total

sum_all(1, 2, 3)
sum_all(1, 2, 3, 4, 5, 6)

# 가변 키워드 인수 (**kwargs)
def display_info(**info):
    """딕셔너리 형태의 정보를 출력하는 함수"""
    print("정보:")
    for key, value in info.items():
        print(f"  {key}: {value}")

display_info(name="Alice", age=25, job="Engineer")
display_info(title="Python", author="Guido", year=1991)

# 복합 매개변수
def complex_function(required, default="기본값", *args, **kwargs):
    """다양한 매개변수 타입을 모두 사용하는 함수"""
    print(f"필수 인수: {required}")
    print(f"기본값 인수: {default}")
    print(f"가변 위치 인수: {args}")
    print(f"가변 키워드 인수: {kwargs}")

complex_function("필수값", "변경값", 1, 2, 3, name="Alice", age=25)

# ============================================================================
# 3. 지역변수와 전역변수 (Local and Global Variables)
# ============================================================================

print("\n" + "=" * 50)
print("3. 지역변수와 전역변수 (Local and Global Variables)")
print("=" * 50)

# 전역변수
global_var = "전역변수"

def function_with_local():
    """지역변수를 사용하는 함수"""
    local_var = "지역변수"
    print(f"함수 내부 - 지역변수: {local_var}")
    print(f"함수 내부 - 전역변수: {global_var}")

function_with_local()
print(f"함수 외부 - 전역변수: {global_var}")
# print(local_var)  # 오류 발생 - 지역변수는 함수 외부에서 접근 불가

# global 키워드
counter = 0

def increment_counter():
    """전역 카운터를 증가시키는 함수"""
    global counter
    counter += 1
    print(f"카운터: {counter}")

increment_counter()
increment_counter()
print(f"최종 카운터: {counter}")

# nonlocal 키워드 (중첩 함수)
def outer_function():
    """외부 함수"""
    x = 10
    
    def inner_function():
        """내부 함수"""
        nonlocal x
        x += 5
        print(f"내부 함수에서 x: {x}")
    
    print(f"외부 함수에서 x (변경 전): {x}")
    inner_function()
    print(f"외부 함수에서 x (변경 후): {x}")

outer_function()

# ============================================================================
# 4. 람다 함수 (Lambda Functions)
# ============================================================================

print("\n" + "=" * 50)
print("4. 람다 함수 (Lambda Functions)")
print("=" * 50)

# 기본 람다 함수
square = lambda x: x ** 2
print(f"5의 제곱: {square(5)}")

# 여러 매개변수
add = lambda x, y: x + y
print(f"3 + 7 = {add(3, 7)}")

# 조건부 람다
max_value = lambda a, b: a if a > b else b
print(f"10과 15 중 큰 값: {max_value(10, 15)}")

# 리스트와 함께 사용
numbers = [1, 2, 3, 4, 5]

# map() 함수와 함께
squares = list(map(lambda x: x ** 2, numbers))
print(f"원본: {numbers}")
print(f"제곱: {squares}")

# filter() 함수와 함께
evens = list(filter(lambda x: x % 2 == 0, numbers))
print(f"짝수: {evens}")

# sorted() 함수와 함께
students = [("Alice", 85), ("Bob", 90), ("Charlie", 78)]
sorted_by_score = sorted(students, key=lambda x: x[1])
print(f"성적순 정렬: {sorted_by_score}")

# ============================================================================
# 5. 내장 함수들 (Built-in Functions)
# ============================================================================

print("\n" + "=" * 50)
print("5. 내장 함수들 (Built-in Functions)")
print("=" * 50)

# 수학 관련
numbers = [1, 2, 3, 4, 5]
print(f"숫자들: {numbers}")
print(f"합계: {sum(numbers)}")
print(f"최대값: {max(numbers)}")
print(f"최소값: {min(numbers)}")
print(f"개수: {len(numbers)}")

# 타입 관련
value = 42
print(f"값: {value}")
print(f"타입: {type(value)}")
print(f"정수인가? {isinstance(value, int)}")

# 변환 관련
text_numbers = ["1", "2", "3", "4", "5"]
int_numbers = list(map(int, text_numbers))
print(f"문자열 숫자: {text_numbers}")
print(f"정수 변환: {int_numbers}")

# range와 enumerate
print(f"\nrange와 enumerate:")
for i, letter in enumerate("Python"):
    print(f"인덱스 {i}: {letter}")

# zip 함수
names = ["Alice", "Bob", "Charlie"]
scores = [85, 90, 78]
combined = list(zip(names, scores))
print(f"이름과 점수 조합: {combined}")

# ============================================================================
# 6. 함수 고급 기능 (Advanced Function Features)
# ============================================================================

print("\n" + "=" * 50)
print("6. 함수 고급 기능 (Advanced Function Features)")
print("=" * 50)

# 함수를 변수에 할당
def multiply(x, y):
    return x * y

operation = multiply
result = operation(4, 5)
print(f"함수를 변수에 할당: {result}")

# 함수를 인수로 전달
def apply_operation(func, a, b):
    """함수를 인수로 받아 실행하는 함수"""
    return func(a, b)

def add(x, y):
    return x + y

def subtract(x, y):
    return x - y

print(f"덧셈 적용: {apply_operation(add, 10, 3)}")
print(f"뺄셈 적용: {apply_operation(subtract, 10, 3)}")

# 함수를 반환하는 함수
def create_multiplier(n):
    """특정 수로 곱하는 함수를 생성하는 함수"""
    def multiplier(x):
        return x * n
    return multiplier

double = create_multiplier(2)
triple = create_multiplier(3)

print(f"2배 함수: 5 * 2 = {double(5)}")
print(f"3배 함수: 5 * 3 = {triple(5)}")

# 데코레이터 기초
def timer_decorator(func):
    """함수 실행 시간을 측정하는 데코레이터"""
    import time
    
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        print(f"{func.__name__} 실행 시간: {end_time - start_time:.4f}초")
        return result
    
    return wrapper

@timer_decorator
def slow_function():
    """시간이 걸리는 함수"""
    import time
    time.sleep(0.1)  # 0.1초 대기
    return "완료"

result = slow_function()

# ============================================================================
# 7. 모듈 시스템 (Module System)
# ============================================================================

print("\n" + "=" * 50)
print("7. 모듈 시스템 (Module System)")
print("=" * 50)

# 표준 라이브러리 모듈 사용
print(f"수학 모듈:")
print(f"원주율: {math.pi}")
print(f"10의 제곱근: {math.sqrt(10)}")
print(f"sin(π/2): {math.sin(math.pi/2)}")

print(f"\n랜덤 모듈:")
print(f"1-10 사이 랜덤 정수: {random.randint(1, 10)}")
print(f"0-1 사이 랜덤 실수: {random.random()}")

colors = ["red", "green", "blue", "yellow"]
print(f"랜덤 색상: {random.choice(colors)}")

print(f"\n날짜/시간 모듈:")
now = datetime.datetime.now()
print(f"현재 시간: {now}")
print(f"오늘 날짜: {now.date()}")
print(f"현재 시간: {now.time()}")

# 모듈의 특정 함수만 import
from math import factorial, gcd
print(f"\n특정 함수 import:")
print(f"5!: {factorial(5)}")
print(f"gcd(12, 18): {gcd(12, 18)}")

# 별칭 사용
import math as m
print(f"별칭 사용 - 자연상수: {m.e}")

# ============================================================================
# 8. 실습 예제들
# ============================================================================

print("\n" + "=" * 50)
print("8. 실습 예제들")
print("=" * 50)

def calculator():
    """간단한 계산기"""
    print("=== 계산기 ===")
    
    def add(x, y):
        return x + y
    
    def subtract(x, y):
        return x - y
    
    def multiply(x, y):
        return x * y
    
    def divide(x, y):
        if y == 0:
            return "0으로 나눌 수 없습니다"
        return x / y
    
    operations = {
        '+': add,
        '-': subtract,
        '*': multiply,
        '/': divide
    }
    
    # 예제 계산들
    test_cases = [
        (10, 5, '+'),
        (10, 5, '-'),
        (10, 5, '*'),
        (10, 5, '/'),
        (10, 0, '/')
    ]
    
    for a, b, op in test_cases:
        if op in operations:
            result = operations[op](a, b)
            print(f"{a} {op} {b} = {result}")

def temperature_converter():
    """온도 변환기"""
    print("\n=== 온도 변환기 ===")
    
    def celsius_to_fahrenheit(celsius):
        """섭씨를 화씨로 변환"""
        return (celsius * 9/5) + 32
    
    def fahrenheit_to_celsius(fahrenheit):
        """화씨를 섭씨로 변환"""
        return (fahrenheit - 32) * 5/9
    
    def celsius_to_kelvin(celsius):
        """섭씨를 켈빈으로 변환"""
        return celsius + 273.15
    
    def kelvin_to_celsius(kelvin):
        """켈빈을 섭씨로 변환"""
        return kelvin - 273.15
    
    # 테스트 온도들
    temperatures = [0, 25, 100]  # 섭씨 온도
    
    for temp in temperatures:
        fahrenheit = celsius_to_fahrenheit(temp)
        kelvin = celsius_to_kelvin(temp)
        print(f"{temp}°C = {fahrenheit:.1f}°F = {kelvin:.1f}K")

def statistics_calculator():
    """통계 계산기"""
    print("\n=== 통계 계산기 ===")
    
    def mean(numbers):
        """평균"""
        return sum(numbers) / len(numbers) if numbers else 0
    
    def median(numbers):
        """중앙값"""
        if not numbers:
            return 0
        sorted_nums = sorted(numbers)
        n = len(sorted_nums)
        if n % 2 == 0:
            return (sorted_nums[n//2 - 1] + sorted_nums[n//2]) / 2
        else:
            return sorted_nums[n//2]
    
    def mode(numbers):
        """최빈값"""
        if not numbers:
            return None
        
        frequency = {}
        for num in numbers:
            frequency[num] = frequency.get(num, 0) + 1
        
        max_count = max(frequency.values())
        modes = [num for num, count in frequency.items() if count == max_count]
        
        return modes[0] if len(modes) == 1 else modes
    
    def variance(numbers):
        """분산"""
        if len(numbers) < 2:
            return 0
        
        avg = mean(numbers)
        return sum((x - avg) ** 2 for x in numbers) / (len(numbers) - 1)
    
    def standard_deviation(numbers):
        """표준편차"""
        return variance(numbers) ** 0.5
    
    # 테스트 데이터
    data = [1, 2, 3, 4, 5, 5, 6, 7, 8, 9, 10]
    
    print(f"데이터: {data}")
    print(f"평균: {mean(data):.2f}")
    print(f"중앙값: {median(data):.2f}")
    print(f"최빈값: {mode(data)}")
    print(f"분산: {variance(data):.2f}")
    print(f"표준편차: {standard_deviation(data):.2f}")

def word_analyzer():
    """단어 분석기"""
    print("\n=== 단어 분석기 ===")
    
    def count_words(text):
        """단어 개수 세기"""
        return len(text.split())
    
    def count_characters(text, include_spaces=False):
        """문자 개수 세기"""
        if include_spaces:
            return len(text)
        else:
            return len(text.replace(' ', ''))
    
    def count_vowels(text):
        """모음 개수 세기"""
        vowels = 'aeiouAEIOU'
        return sum(1 for char in text if char in vowels)
    
    def reverse_words(text):
        """단어 순서 뒤집기"""
        return ' '.join(text.split()[::-1])
    
    def word_frequency(text):
        """단어 빈도 계산"""
        words = text.lower().split()
        frequency = {}
        for word in words:
            # 구두점 제거
            clean_word = ''.join(char for char in word if char.isalnum())
            if clean_word:
                frequency[clean_word] = frequency.get(clean_word, 0) + 1
        return frequency
    
    # 테스트 텍스트
    sample_text = "Python is awesome. Python is powerful and Python is easy to learn."
    
    print(f"텍스트: '{sample_text}'")
    print(f"단어 수: {count_words(sample_text)}")
    print(f"문자 수 (공백 포함): {count_characters(sample_text, True)}")
    print(f"문자 수 (공백 제외): {count_characters(sample_text, False)}")
    print(f"모음 수: {count_vowels(sample_text)}")
    print(f"단어 순서 뒤집기: '{reverse_words(sample_text)}'")
    print(f"단어 빈도: {word_frequency(sample_text)}")

def password_generator():
    """패스워드 생성기"""
    print("\n=== 패스워드 생성기 ===")
    
    import string
    
    def generate_password(length=12, use_uppercase=True, use_lowercase=True, 
                         use_digits=True, use_symbols=False):
        """패스워드 생성"""
        characters = ""
        
        if use_lowercase:
            characters += string.ascii_lowercase
        if use_uppercase:
            characters += string.ascii_uppercase
        if use_digits:
            characters += string.digits
        if use_symbols:
            characters += "!@#$%^&*"
        
        if not characters:
            return "사용할 문자가 없습니다"
        
        password = ''.join(random.choice(characters) for _ in range(length))
        return password
    
    def check_password_strength(password):
        """패스워드 강도 확인"""
        score = 0
        feedback = []
        
        if len(password) >= 8:
            score += 1
        else:
            feedback.append("8자 이상 사용하세요")
        
        if any(c.islower() for c in password):
            score += 1
        else:
            feedback.append("소문자를 포함하세요")
        
        if any(c.isupper() for c in password):
            score += 1
        else:
            feedback.append("대문자를 포함하세요")
        
        if any(c.isdigit() for c in password):
            score += 1
        else:
            feedback.append("숫자를 포함하세요")
        
        if any(c in "!@#$%^&*" for c in password):
            score += 1
        else:
            feedback.append("특수문자를 포함하세요")
        
        strength_levels = ["매우 약함", "약함", "보통", "강함", "매우 강함"]
        strength = strength_levels[min(score, 4)]
        
        return strength, feedback
    
    # 다양한 패스워드 생성
    passwords = [
        generate_password(8, True, True, True, False),
        generate_password(12, True, True, True, True),
        generate_password(16, True, True, True, True)
    ]
    
    for i, pwd in enumerate(passwords, 1):
        strength, feedback = check_password_strength(pwd)
        print(f"패스워드 {i}: {pwd}")
        print(f"강도: {strength}")
        if feedback:
            print(f"개선사항: {', '.join(feedback)}")
        print()

# 실습 함수들 실행
calculator()
temperature_converter()
statistics_calculator()
word_analyzer()
password_generator()

print("=" * 50)
print("Python 기초 3: 함수와 모듈 학습 완료!")
print("=" * 50)