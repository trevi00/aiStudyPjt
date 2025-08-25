# Week 1: Python 기초 문법

## 🎯 학습 목표
- Python 기본 문법을 이해하고 간단한 프로그램을 작성할 수 있다
- 변수, 자료형, 제어문을 자유롭게 사용할 수 있다
- 함수를 정의하고 호출할 수 있다

## 📅 일간 학습 계획

### Day 1: Python 기초와 변수
**학습 내용:**
- Python 설치 및 환경 설정
- 인터프리터 사용법
- 변수와 기본 자료형 (int, float, str, bool)
- 변수 명명 규칙

**실습 코드:**
```python
# 기본 변수 선언
name = "AI 학습자"
age = 25
height = 175.5
is_student = True

print(f"이름: {name}")
print(f"나이: {age}")
print(f"키: {height}cm")
print(f"학생 여부: {is_student}")

# 자료형 확인
print(type(name))
print(type(age))
```

**과제:**
간단한 자기소개 프로그램 만들기

### Day 2: 문자열과 리스트
**학습 내용:**
- 문자열 조작 (슬라이싱, 메서드)
- 리스트 생성과 조작
- 인덱싱과 슬라이싱

**실습 코드:**
```python
# 문자열 조작
message = "Python으로 AI 배우기"
print(message.upper())
print(message.split())
print(message[0:6])

# 리스트 조작
fruits = ["사과", "바나나", "오렌지"]
fruits.append("포도")
fruits.remove("바나나")
print(fruits)

# 리스트 컴프리헨션
numbers = [1, 2, 3, 4, 5]
squares = [x**2 for x in numbers]
print(squares)
```

**과제:**
쇼핑 리스트 관리 프로그램

### Day 3: 딕셔너리와 세트
**학습 내용:**
- 딕셔너리 생성과 조작
- 키-값 관계 이해
- 세트의 특성과 활용

**실습 코드:**
```python
# 딕셔너리 활용
student = {
    "name": "김AI",
    "age": 22,
    "subjects": ["Python", "수학", "영어"]
}

student["grade"] = "A"
print(student.keys())
print(student.values())

# 세트 활용
set1 = {1, 2, 3, 4, 5}
set2 = {4, 5, 6, 7, 8}
print(set1.intersection(set2))  # 교집합
print(set1.union(set2))         # 합집합
```

**과제:**
학생 성적 관리 시스템

### Day 4: 조건문과 반복문
**학습 내용:**
- if, elif, else 조건문
- for, while 반복문
- break, continue 제어문

**실습 코드:**
```python
# 조건문
score = 85
if score >= 90:
    grade = "A"
elif score >= 80:
    grade = "B"
elif score >= 70:
    grade = "C"
else:
    grade = "D"

print(f"점수: {score}, 등급: {grade}")

# 반복문
# 1부터 10까지 짝수만 출력
for i in range(1, 11):
    if i % 2 == 0:
        print(i)

# while문으로 팩토리얼 계산
n = 5
factorial = 1
temp = n
while temp > 0:
    factorial *= temp
    temp -= 1
print(f"{n}! = {factorial}")
```

**과제:**
간단한 계산기 프로그램

### Day 5: 함수
**학습 내용:**
- 함수 정의와 호출
- 매개변수와 반환값
- 지역변수와 전역변수
- 람다 함수

**실습 코드:**
```python
# 기본 함수
def greet(name, age=20):
    return f"안녕하세요, {name}님! 나이는 {age}세이군요."

print(greet("철수"))
print(greet("영희", 25))

# 여러 반환값
def calculate(a, b):
    return a + b, a - b, a * b, a / b

add, sub, mul, div = calculate(10, 3)
print(f"덧셈: {add}, 뺄셈: {sub}, 곱셈: {mul}, 나눗셈: {div}")

# 람다 함수
square = lambda x: x ** 2
numbers = [1, 2, 3, 4, 5]
squared = list(map(square, numbers))
print(squared)

# filter와 함께 사용
even_numbers = list(filter(lambda x: x % 2 == 0, numbers))
print(even_numbers)
```

**과제:**
다양한 수학 함수가 포함된 계산기

### Day 6: 파일 입출력과 예외 처리
**학습 내용:**
- 파일 읽기와 쓰기
- with 문 사용법
- try-except 예외 처리

**실습 코드:**
```python
# 파일 쓰기
data = ["Python", "AI", "머신러닝", "딥러닝"]
with open("study_topics.txt", "w", encoding="utf-8") as f:
    for topic in data:
        f.write(topic + "\n")

# 파일 읽기
try:
    with open("study_topics.txt", "r", encoding="utf-8") as f:
        content = f.read()
        print(content)
except FileNotFoundError:
    print("파일을 찾을 수 없습니다.")

# 예외 처리
def safe_divide(a, b):
    try:
        result = a / b
        return result
    except ZeroDivisionError:
        return "0으로 나눌 수 없습니다."
    except TypeError:
        return "숫자만 입력 가능합니다."

print(safe_divide(10, 2))
print(safe_divide(10, 0))
print(safe_divide(10, "abc"))
```

**과제:**
텍스트 파일 분석 프로그램

### Day 7: 종합 실습 프로젝트
**프로젝트**: 간단한 주소록 관리 시스템

**요구사항:**
1. 연락처 추가, 수정, 삭제 기능
2. 연락처 검색 기능
3. 파일로 저장/불러오기
4. 메뉴 기반 인터페이스

**구현 예시:**
```python
import json

class AddressBook:
    def __init__(self):
        self.contacts = {}
        self.load_contacts()
    
    def add_contact(self, name, phone, email):
        self.contacts[name] = {
            "phone": phone,
            "email": email
        }
        print(f"{name} 연락처가 추가되었습니다.")
    
    def search_contact(self, name):
        if name in self.contacts:
            contact = self.contacts[name]
            print(f"이름: {name}")
            print(f"전화번호: {contact['phone']}")
            print(f"이메일: {contact['email']}")
        else:
            print("연락처를 찾을 수 없습니다.")
    
    def save_contacts(self):
        with open("contacts.json", "w", encoding="utf-8") as f:
            json.dump(self.contacts, f, ensure_ascii=False, indent=2)
    
    def load_contacts(self):
        try:
            with open("contacts.json", "r", encoding="utf-8") as f:
                self.contacts = json.load(f)
        except FileNotFoundError:
            self.contacts = {}

# 메인 프로그램
def main():
    book = AddressBook()
    
    while True:
        print("\n=== 주소록 관리 시스템 ===")
        print("1. 연락처 추가")
        print("2. 연락처 검색")
        print("3. 모든 연락처 보기")
        print("4. 종료")
        
        choice = input("선택하세요: ")
        
        if choice == "1":
            name = input("이름: ")
            phone = input("전화번호: ")
            email = input("이메일: ")
            book.add_contact(name, phone, email)
        elif choice == "2":
            name = input("검색할 이름: ")
            book.search_contact(name)
        elif choice == "3":
            for name in book.contacts:
                book.search_contact(name)
                print("-" * 20)
        elif choice == "4":
            book.save_contacts()
            print("프로그램을 종료합니다.")
            break

if __name__ == "__main__":
    main()
```

## 📝 주간 과제

### 최종 과제: 개인 프로젝트
다음 중 하나를 선택해서 구현하세요:

1. **가계부 프로그램**
   - 수입/지출 기록
   - 카테고리별 분류
   - 월별/연도별 통계

2. **단어장 프로그램**
   - 영어 단어 추가/삭제
   - 랜덤 퀴즈 기능
   - 학습 진도 저장

3. **할일 관리 프로그램**
   - 할일 추가/완료/삭제
   - 우선순위 설정
   - 마감일 알림

## 🔍 자가 평가 체크리스트

- [ ] 변수와 자료형을 올바르게 사용할 수 있다
- [ ] 조건문과 반복문으로 로직을 구현할 수 있다
- [ ] 함수를 정의하고 매개변수를 활용할 수 있다
- [ ] 파일 입출력을 할 수 있다
- [ ] 예외 처리를 적용할 수 있다
- [ ] 200줄 이상의 프로그램을 작성할 수 있다

## 🚀 다음 주 준비

Week 2에서는 **NumPy와 Pandas**를 배워 데이터 처리의 기초를 다집니다!