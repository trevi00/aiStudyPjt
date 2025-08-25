"""
Python 기초 2: 제어문 (Control Structures)
if, for, while statements

이 모듈에서는 Python의 조건문과 반복문을 학습합니다.
프로그램의 흐름을 제어하는 핵심적인 구조들을 다룹니다.
"""

# ============================================================================
# 1. 조건문 (Conditional Statements) - if, elif, else
# ============================================================================

print("=" * 50)
print("1. 조건문 (Conditional Statements)")
print("=" * 50)

# 기본 if 문
age = 18
if age >= 18:
    print("성인입니다.")

# if-else 문
score = 85
if score >= 90:
    print("A학점")
else:
    print("B학점 이하")

# if-elif-else 문
temperature = 25
if temperature >= 30:
    print("더워요")
elif temperature >= 20:
    print("적당해요")
elif temperature >= 10:
    print("쌀쌀해요")
else:
    print("추워요")

print(f"현재 온도 {temperature}도: 적당해요")

# 중첩 조건문
weather = "sunny"
temperature = 25

if weather == "sunny":
    if temperature >= 25:
        print("해변에 가기 좋은 날씨!")
    else:
        print("산책하기 좋은 날씨!")
else:
    print("실내 활동을 추천합니다.")

# 조건부 표현식 (Ternary Operator)
age = 20
status = "성인" if age >= 18 else "미성년자"
print(f"나이 {age}세: {status}")

# ============================================================================
# 2. for 반복문 (for loops)
# ============================================================================

print("\n" + "=" * 50)
print("2. for 반복문 (for loops)")
print("=" * 50)

# 리스트 순회
fruits = ["apple", "banana", "cherry", "date"]
print("과일 목록:")
for fruit in fruits:
    print(f"- {fruit}")

# 문자열 순회
word = "Python"
print(f"\n'{word}'의 각 글자:")
for char in word:
    print(char, end=" ")
print()  # 줄바꿈

# range() 함수 사용
print(f"\n1부터 5까지:")
for i in range(1, 6):
    print(i, end=" ")
print()

print(f"\n0부터 9까지 (2씩 증가):")
for i in range(0, 10, 2):
    print(i, end=" ")
print()

# 인덱스와 값 함께 사용 (enumerate)
colors = ["red", "green", "blue"]
print(f"\n색상 목록 (인덱스 포함):")
for index, color in enumerate(colors):
    print(f"{index}: {color}")

# 딕셔너리 순회
student = {"name": "Alice", "age": 20, "major": "Computer Science"}
print(f"\n학생 정보:")
for key, value in student.items():
    print(f"{key}: {value}")

# 리스트 내포 (List Comprehension)
numbers = [1, 2, 3, 4, 5]
squares = [x**2 for x in numbers]
print(f"\n숫자: {numbers}")
print(f"제곱: {squares}")

# 조건부 리스트 내포
even_squares = [x**2 for x in numbers if x % 2 == 0]
print(f"짝수의 제곱: {even_squares}")

# ============================================================================
# 3. while 반복문 (while loops)
# ============================================================================

print("\n" + "=" * 50)
print("3. while 반복문 (while loops)")
print("=" * 50)

# 기본 while 문
count = 1
print("1부터 5까지 출력:")
while count <= 5:
    print(count, end=" ")
    count += 1
print()

# 사용자 입력 반복 (예제용 시뮬레이션)
print(f"\n패스워드 확인 시뮬레이션:")
password = "python123"
attempts = 0
max_attempts = 3

# 실제로는 input()을 사용하지만, 예제용으로 시뮬레이션
test_inputs = ["wrong1", "wrong2", "python123"]

while attempts < max_attempts:
    user_input = test_inputs[attempts]  # 실제: input("패스워드를 입력하세요: ")
    print(f"입력된 패스워드: {user_input}")
    
    if user_input == password:
        print("로그인 성공!")
        break
    else:
        attempts += 1
        remaining = max_attempts - attempts
        if remaining > 0:
            print(f"틀렸습니다. {remaining}번 더 시도할 수 있습니다.")
        else:
            print("로그인 실패! 계정이 잠겼습니다.")

# 무한 루프와 break
print(f"\n숫자 맞추기 게임 시뮬레이션:")
target = 7
guesses = [5, 9, 7]  # 실제로는 사용자 입력
attempt = 0

while True:
    guess = guesses[attempt]  # 실제: int(input("숫자를 맞춰보세요: "))
    print(f"추측: {guess}")
    
    if guess == target:
        print("정답!")
        break
    elif guess < target:
        print("더 큰 수입니다.")
    else:
        print("더 작은 수입니다.")
    
    attempt += 1
    if attempt >= len(guesses):  # 예제 종료 조건
        break

# ============================================================================
# 4. 반복문 제어 (Loop Control) - break, continue, pass
# ============================================================================

print("\n" + "=" * 50)
print("4. 반복문 제어 (Loop Control)")
print("=" * 50)

# break: 반복문 종료
print("break 예제 - 5를 찾으면 종료:")
numbers = [1, 3, 5, 7, 9]
for num in numbers:
    print(f"현재 숫자: {num}")
    if num == 5:
        print("5를 찾았습니다!")
        break

# continue: 현재 반복 건너뛰기
print(f"\ncontinue 예제 - 짝수만 출력:")
for i in range(1, 11):
    if i % 2 != 0:  # 홀수면
        continue    # 다음 반복으로
    print(i, end=" ")
print()

# pass: 아무것도 하지 않음 (placeholder)
print(f"\npass 예제 - 구현 예정 부분:")
for i in range(3):
    if i == 1:
        pass  # 나중에 구현할 부분
        print("구현 예정")
    else:
        print(f"처리: {i}")

# ============================================================================
# 5. 중첩 반복문 (Nested Loops)
# ============================================================================

print("\n" + "=" * 50)
print("5. 중첩 반복문 (Nested Loops)")
print("=" * 50)

# 2차원 배열 출력
matrix = [
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9]
]

print("2차원 배열:")
for row in matrix:
    for element in row:
        print(element, end=" ")
    print()  # 행 바꿈

# 구구단
print(f"\n구구단 2~4단:")
for i in range(2, 5):
    print(f"\n{i}단:")
    for j in range(1, 10):
        print(f"{i} x {j} = {i*j}")

# 별 패턴 출력
print(f"\n별 패턴:")
for i in range(1, 6):
    for j in range(i):
        print("*", end="")
    print()

# ============================================================================
# 6. 실습 예제들
# ============================================================================

print("\n" + "=" * 50)
print("6. 실습 예제들")
print("=" * 50)

def number_guessing_game():
    """숫자 맞추기 게임"""
    print("=== 숫자 맞추기 게임 ===")
    import random
    
    target = random.randint(1, 100)
    attempts = 0
    max_attempts = 7
    
    # 게임 시뮬레이션 (실제로는 사용자 입력 받음)
    test_guesses = [50, 75, 60, 65, 62, 63, 64]  # 예제 추측들
    
    print("1부터 100 사이의 숫자를 맞춰보세요!")
    print(f"최대 {max_attempts}번 시도할 수 있습니다.")
    print(f"(정답: {target})")  # 실제 게임에서는 보여주지 않음
    
    while attempts < max_attempts:
        if attempts < len(test_guesses):
            guess = test_guesses[attempts]
        else:
            break
            
        print(f"\n시도 {attempts + 1}: {guess}")
        attempts += 1
        
        if guess == target:
            print(f"축하합니다! {attempts}번 만에 맞추셨습니다!")
            return
        elif guess < target:
            print("더 큰 수입니다.")
        else:
            print("더 작은 수입니다.")
        
        remaining = max_attempts - attempts
        if remaining > 0:
            print(f"남은 기회: {remaining}번")
    
    print(f"\n게임 종료! 정답은 {target}이었습니다.")

def grade_calculator():
    """성적 계산기"""
    print("\n=== 성적 계산기 ===")
    
    # 학생들의 점수 (실제로는 입력받음)
    students = {
        "Alice": [85, 92, 78, 96],
        "Bob": [76, 84, 88, 82],
        "Charlie": [95, 89, 92, 88],
        "Diana": [68, 72, 75, 70]
    }
    
    print("학생별 성적 분석:")
    print("-" * 40)
    
    for name, scores in students.items():
        total = sum(scores)
        average = total / len(scores)
        
        # 등급 계산
        if average >= 90:
            grade = "A"
        elif average >= 80:
            grade = "B"
        elif average >= 70:
            grade = "C"
        elif average >= 60:
            grade = "D"
        else:
            grade = "F"
        
        print(f"{name:8}: 평균 {average:5.1f} ({grade}등급)")
    
    # 전체 통계
    all_scores = []
    for scores in students.values():
        all_scores.extend(scores)
    
    class_average = sum(all_scores) / len(all_scores)
    highest_score = max(all_scores)
    lowest_score = min(all_scores)
    
    print("-" * 40)
    print(f"전체 평균: {class_average:.1f}")
    print(f"최고 점수: {highest_score}")
    print(f"최저 점수: {lowest_score}")

def pattern_generator():
    """다양한 패턴 생성기"""
    print("\n=== 패턴 생성기 ===")
    
    # 1. 직각삼각형
    print("1. 직각삼각형:")
    for i in range(1, 6):
        print("*" * i)
    
    # 2. 역삼각형
    print("\n2. 역삼각형:")
    for i in range(5, 0, -1):
        print("*" * i)
    
    # 3. 정삼각형
    print("\n3. 정삼각형:")
    height = 5
    for i in range(1, height + 1):
        spaces = " " * (height - i)
        stars = "*" * (2 * i - 1)
        print(spaces + stars)
    
    # 4. 다이아몬드
    print("\n4. 다이아몬드:")
    size = 5
    # 위쪽 삼각형
    for i in range(1, size + 1):
        spaces = " " * (size - i)
        stars = "*" * (2 * i - 1)
        print(spaces + stars)
    # 아래쪽 삼각형
    for i in range(size - 1, 0, -1):
        spaces = " " * (size - i)
        stars = "*" * (2 * i - 1)
        print(spaces + stars)

def multiplication_table():
    """구구단 출력기"""
    print("\n=== 구구단 ===")
    
    # 사용자 선택 시뮬레이션
    choice = 1  # 실제로는 사용자 입력
    
    if choice == 1:
        # 전체 구구단
        print("전체 구구단 (2~9단):")
        for dan in range(2, 10):
            print(f"\n[{dan}단]")
            for i in range(1, 10):
                result = dan * i
                print(f"{dan} × {i} = {result:2d}")
    
    elif choice == 2:
        # 특정 단
        target_dan = 7  # 실제로는 사용자 입력
        print(f"{target_dan}단:")
        for i in range(1, 10):
            result = target_dan * i
            print(f"{target_dan} × {i} = {result:2d}")
    
    # 구구단 표 형태로 출력
    print(f"\n구구단 표:")
    print("   ", end="")
    for i in range(1, 10):
        print(f"{i:3d}", end="")
    print()
    
    for dan in range(2, 10):
        print(f"{dan}단", end="")
        for i in range(1, 10):
            result = dan * i
            print(f"{result:3d}", end="")
        print()

def prime_numbers():
    """소수 찾기"""
    print("\n=== 소수 찾기 ===")
    
    limit = 50
    primes = []
    
    print(f"1부터 {limit}까지의 소수:")
    
    for num in range(2, limit + 1):
        is_prime = True
        
        # 2부터 num-1까지 나누어 확인
        for i in range(2, int(num ** 0.5) + 1):
            if num % i == 0:
                is_prime = False
                break
        
        if is_prime:
            primes.append(num)
    
    # 소수 출력 (10개씩 한 줄에)
    for i, prime in enumerate(primes):
        print(f"{prime:3d}", end=" ")
        if (i + 1) % 10 == 0:
            print()  # 줄바꿈
    
    if len(primes) % 10 != 0:
        print()  # 마지막 줄바꿈
    
    print(f"\n총 {len(primes)}개의 소수를 찾았습니다.")

def fibonacci_sequence():
    """피보나치 수열"""
    print("\n=== 피보나치 수열 ===")
    
    n = 20  # 20번째까지
    
    print(f"피보나치 수열 (첫 {n}개):")
    
    if n >= 1:
        a, b = 0, 1
        print(a, end=" ")
        
        if n >= 2:
            print(b, end=" ")
            
            for i in range(2, n):
                c = a + b
                print(c, end=" ")
                a, b = b, c
        
        print()  # 줄바꿈
    
    # 특정 수가 피보나치 수인지 확인
    target = 89
    a, b = 0, 1
    found = False
    
    if target == 0 or target == 1:
        found = True
    else:
        while b < target:
            a, b = b, a + b
        
        if b == target:
            found = True
    
    if found:
        print(f"{target}은 피보나치 수입니다.")
    else:
        print(f"{target}은 피보나치 수가 아닙니다.")

# 실습 함수들 실행
number_guessing_game()
grade_calculator()
pattern_generator()
multiplication_table()
prime_numbers()
fibonacci_sequence()

print("\n" + "=" * 50)
print("Python 기초 2: 제어문 학습 완료!")
print("=" * 50)