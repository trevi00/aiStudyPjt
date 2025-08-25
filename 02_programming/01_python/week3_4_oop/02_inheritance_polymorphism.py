"""
Python 객체지향 프로그래밍 2: 상속과 다형성 (Inheritance and Polymorphism)

이 모듈에서는 객체지향 프로그래밍의 핵심 개념인 상속과 다형성을 학습합니다.
- 단일 상속과 다중 상속
- 메서드 오버라이딩
- super() 함수 활용
- 추상 클래스와 인터페이스
- 다형성과 덕 타이핑
- 메서드 해상도 순서 (MRO)
"""

from abc import ABC, abstractmethod
from typing import List, Union, Protocol
import math

# ============================================================================
# 1. 기본 상속 (Basic Inheritance)
# ============================================================================

print("=" * 50)
print("1. 기본 상속 (Basic Inheritance)")
print("=" * 50)

class Animal:
    """동물 기본 클래스"""
    
    def __init__(self, name: str, species: str, age: int):
        self.name = name
        self.species = species
        self.age = age
        self.energy = 100
    
    def eat(self, food: str) -> str:
        """먹기"""
        self.energy = min(100, self.energy + 20)
        return f"{self.name}이(가) {food}을(를) 먹습니다. 에너지: {self.energy}"
    
    def sleep(self) -> str:
        """잠자기"""
        self.energy = 100
        return f"{self.name}이(가) 잠을 잡니다. 에너지가 완전히 회복되었습니다."
    
    def make_sound(self) -> str:
        """소리 내기 - 하위 클래스에서 재정의 예정"""
        return f"{self.name}이(가) 소리를 냅니다."
    
    def get_info(self) -> str:
        """동물 정보"""
        return f"이름: {self.name}, 종: {self.species}, 나이: {self.age}세, 에너지: {self.energy}"

class Dog(Animal):
    """강아지 클래스"""
    
    def __init__(self, name: str, breed: str, age: int):
        super().__init__(name, "개", age)  # 부모 클래스 생성자 호출
        self.breed = breed
        self.loyalty = 100
    
    def make_sound(self) -> str:
        """메서드 오버라이딩"""
        return f"{self.name}이(가) 멍멍하고 짖습니다!"
    
    def fetch(self, item: str) -> str:
        """강아지 고유 메서드"""
        if self.energy < 20:
            return f"{self.name}이(가) 너무 피곤해서 {item}을(를) 가져올 수 없습니다."
        
        self.energy -= 20
        self.loyalty = min(100, self.loyalty + 10)
        return f"{self.name}이(가) {item}을(를) 가져왔습니다! 충성도: {self.loyalty}"
    
    def wag_tail(self) -> str:
        """꼬리 흔들기"""
        return f"{self.name}이(가) 꼬리를 흔듭니다!"
    
    def get_info(self) -> str:
        """강아지 정보 - 부모 메서드 확장"""
        base_info = super().get_info()
        return f"{base_info}, 품종: {self.breed}, 충성도: {self.loyalty}"

class Cat(Animal):
    """고양이 클래스"""
    
    def __init__(self, name: str, color: str, age: int):
        super().__init__(name, "고양이", age)
        self.color = color
        self.independence = 80
    
    def make_sound(self) -> str:
        """메서드 오버라이딩"""
        return f"{self.name}이(가) 야옹하고 웁니다."
    
    def climb(self, location: str) -> str:
        """고양이 고유 메서드"""
        if self.energy < 15:
            return f"{self.name}이(가) 너무 피곤해서 {location}에 올라갈 수 없습니다."
        
        self.energy -= 15
        return f"{self.name}이(가) {location}에 올라갔습니다."
    
    def purr(self) -> str:
        """그르렁거리기"""
        return f"{self.name}이(가) 그르렁거립니다."
    
    def get_info(self) -> str:
        """고양이 정보"""
        base_info = super().get_info()
        return f"{base_info}, 색깔: {self.color}, 독립성: {self.independence}"

# 상속 예제 실행
print("=== 기본 상속 예제 ===")
dog = Dog("멍멍이", "골든 리트리버", 3)
cat = Cat("야옹이", "검은색", 2)

print(dog.get_info())
print(cat.get_info())
print()

print(dog.make_sound())
print(cat.make_sound())
print()

print(dog.fetch("공"))
print(cat.climb("나무"))
print()

print(dog.eat("사료"))
print(cat.eat("참치"))

# ============================================================================
# 2. 다중 상속 (Multiple Inheritance)
# ============================================================================

print("\n" + "=" * 50)
print("2. 다중 상속 (Multiple Inheritance)")
print("=" * 50)

class Flyable:
    """날 수 있는 능력을 가진 믹스인 클래스"""
    
    def __init__(self):
        self.altitude = 0
        self.max_altitude = 1000
    
    def fly(self, height: int) -> str:
        """비행"""
        if height > self.max_altitude:
            height = self.max_altitude
        
        self.altitude = height
        return f"고도 {self.altitude}m로 비행 중입니다."
    
    def land(self) -> str:
        """착륙"""
        self.altitude = 0
        return "착륙했습니다."

class Swimmable:
    """수영할 수 있는 능력을 가진 믹스인 클래스"""
    
    def __init__(self):
        self.depth = 0
        self.max_depth = 100
    
    def swim(self, depth: int) -> str:
        """수영"""
        if depth > self.max_depth:
            depth = self.max_depth
        
        self.depth = depth
        return f"수심 {self.depth}m에서 수영 중입니다."
    
    def surface(self) -> str:
        """수면으로 올라오기"""
        self.depth = 0
        return "수면으로 올라왔습니다."

class Bird(Animal, Flyable):
    """새 클래스 - 다중 상속"""
    
    def __init__(self, name: str, species: str, age: int, wingspan: float):
        Animal.__init__(self, name, species, age)
        Flyable.__init__(self)
        self.wingspan = wingspan
        self.max_altitude = 3000  # 새는 더 높이 날 수 있음
    
    def make_sound(self) -> str:
        return f"{self.name}이(가) 지저귑니다."
    
    def migrate(self, distance: int) -> str:
        """이주"""
        if self.energy < 50:
            return f"{self.name}이(가) 너무 피곤해서 이주할 수 없습니다."
        
        self.energy -= 50
        return f"{self.name}이(가) {distance}km 이주했습니다."
    
    def get_info(self) -> str:
        base_info = super().get_info()
        return f"{base_info}, 날개폭: {self.wingspan}cm, 고도: {self.altitude}m"

class Duck(Bird, Swimmable):
    """오리 클래스 - 다중 상속과 다이아몬드 문제"""
    
    def __init__(self, name: str, age: int):
        Bird.__init__(self, name, "오리", age, 60)
        Swimmable.__init__(self)
        self.max_altitude = 500  # 오리는 높이 날지 못함
        self.waterproof = True
    
    def make_sound(self) -> str:
        return f"{self.name}이(가) 꽥꽥합니다."
    
    def dive(self) -> str:
        """다이빙"""
        if not self.waterproof:
            return f"{self.name}이(가) 방수 기능이 없어서 다이빙할 수 없습니다."
        
        return self.swim(10) + " 다이빙!"
    
    def get_info(self) -> str:
        base_info = Animal.get_info(self)  # 특정 부모 클래스 메서드 호출
        return f"{base_info}, 날개폭: {self.wingspan}cm, 고도: {self.altitude}m, 수심: {self.depth}m"

# 다중 상속 예제
print("=== 다중 상속 예제 ===")
eagle = Bird("독수리", "검은독수리", 5, 200)
duck = Duck("도널드", 3)

print(eagle.get_info())
print(duck.get_info())
print()

print(eagle.fly(1500))
print(eagle.migrate(1000))
print()

print(duck.fly(300))
print(duck.swim(5))
print(duck.dive())
print(duck.land())
print(duck.surface())

# MRO (Method Resolution Order) 확인
print(f"\n=== MRO (메서드 해상도 순서) ===")
print(f"Duck의 MRO: {Duck.__mro__}")

# ============================================================================
# 3. 추상 클래스 (Abstract Classes)
# ============================================================================

print("\n" + "=" * 50)
print("3. 추상 클래스 (Abstract Classes)")
print("=" * 50)

class Shape(ABC):
    """도형 추상 클래스"""
    
    def __init__(self, color: str):
        self.color = color
    
    @abstractmethod
    def area(self) -> float:
        """넓이 계산 - 추상 메서드"""
        pass
    
    @abstractmethod
    def perimeter(self) -> float:
        """둘레 계산 - 추상 메서드"""
        pass
    
    def get_info(self) -> str:
        """도형 정보 - 구현된 메서드"""
        return f"색깔: {self.color}, 넓이: {self.area():.2f}, 둘레: {self.perimeter():.2f}"
    
    @classmethod
    def get_shape_type(cls) -> str:
        """도형 타입 반환"""
        return cls.__name__

class Rectangle(Shape):
    """직사각형 클래스"""
    
    def __init__(self, color: str, width: float, height: float):
        super().__init__(color)
        self.width = width
        self.height = height
    
    def area(self) -> float:
        """넓이 구현"""
        return self.width * self.height
    
    def perimeter(self) -> float:
        """둘레 구현"""
        return 2 * (self.width + self.height)
    
    def is_square(self) -> bool:
        """정사각형 여부"""
        return abs(self.width - self.height) < 1e-9

class Circle(Shape):
    """원 클래스"""
    
    def __init__(self, color: str, radius: float):
        super().__init__(color)
        self.radius = radius
    
    def area(self) -> float:
        """넓이 구현"""
        return math.pi * self.radius ** 2
    
    def perimeter(self) -> float:
        """둘레 구현"""
        return 2 * math.pi * self.radius
    
    def diameter(self) -> float:
        """지름"""
        return 2 * self.radius

class Triangle(Shape):
    """삼각형 클래스"""
    
    def __init__(self, color: str, a: float, b: float, c: float):
        super().__init__(color)
        if not self._is_valid_triangle(a, b, c):
            raise ValueError("유효하지 않은 삼각형입니다")
        self.a = a
        self.b = b
        self.c = c
    
    def _is_valid_triangle(self, a: float, b: float, c: float) -> bool:
        """삼각형 유효성 검사"""
        return (a + b > c) and (b + c > a) and (c + a > b)
    
    def area(self) -> float:
        """헤론의 공식으로 넓이 계산"""
        s = self.perimeter() / 2  # 반둘레
        return math.sqrt(s * (s - self.a) * (s - self.b) * (s - self.c))
    
    def perimeter(self) -> float:
        """둘레 구현"""
        return self.a + self.b + self.c
    
    def triangle_type(self) -> str:
        """삼각형 종류 판별"""
        sides = sorted([self.a, self.b, self.c])
        
        # 직각삼각형 확인 (피타고라스 정리)
        if abs(sides[0]**2 + sides[1]**2 - sides[2]**2) < 1e-9:
            return "직각삼각형"
        
        # 정삼각형 확인
        if abs(self.a - self.b) < 1e-9 and abs(self.b - self.c) < 1e-9:
            return "정삼각형"
        
        # 이등변삼각형 확인
        if (abs(self.a - self.b) < 1e-9 or 
            abs(self.b - self.c) < 1e-9 or 
            abs(self.c - self.a) < 1e-9):
            return "이등변삼각형"
        
        return "일반삼각형"

# 추상 클래스 예제
print("=== 추상 클래스 예제 ===")

# Shape() 직접 생성은 불가능 (추상 클래스)
# shape = Shape("빨간색")  # TypeError 발생

rectangle = Rectangle("파란색", 5, 3)
circle = Circle("빨간색", 4)
triangle = Triangle("초록색", 3, 4, 5)

shapes = [rectangle, circle, triangle]

for shape in shapes:
    print(f"{shape.get_shape_type()}: {shape.get_info()}")

print(f"\n직사각형이 정사각형인가? {rectangle.is_square()}")
print(f"원의 지름: {circle.diameter():.2f}")
print(f"삼각형 종류: {triangle.triangle_type()}")

# ============================================================================
# 4. 프로토콜과 덕 타이핑 (Protocols and Duck Typing)
# ============================================================================

print("\n" + "=" * 50)
print("4. 프로토콜과 덕 타이핑 (Protocols and Duck Typing)")
print("=" * 50)

class Drawable(Protocol):
    """그리기 가능한 객체의 프로토콜"""
    
    def draw(self) -> str:
        """그리기 메서드"""
        ...
    
    def move(self, x: int, y: int) -> str:
        """이동 메서드"""
        ...

class Square:
    """정사각형 클래스 - Drawable 프로토콜 구현"""
    
    def __init__(self, size: int, x: int = 0, y: int = 0):
        self.size = size
        self.x = x
        self.y = y
    
    def draw(self) -> str:
        return f"정사각형(크기: {self.size})을 ({self.x}, {self.y})에 그립니다"
    
    def move(self, x: int, y: int) -> str:
        self.x += x
        self.y += y
        return f"정사각형을 ({self.x}, {self.y})로 이동했습니다"
    
    def rotate(self, angle: int) -> str:
        return f"정사각형을 {angle}도 회전했습니다"

class Star:
    """별 클래스 - Drawable 프로토콜 구현"""
    
    def __init__(self, points: int, x: int = 0, y: int = 0):
        self.points = points
        self.x = x
        self.y = y
    
    def draw(self) -> str:
        return f"{self.points}각 별을 ({self.x}, {self.y})에 그립니다"
    
    def move(self, x: int, y: int) -> str:
        self.x += x
        self.y += y
        return f"별을 ({self.x}, {self.y})로 이동했습니다"
    
    def twinkle(self) -> str:
        return f"{self.points}각 별이 반짝입니다"

class Text:
    """텍스트 클래스 - 부분적으로 Drawable 프로토콜 구현"""
    
    def __init__(self, content: str, x: int = 0, y: int = 0):
        self.content = content
        self.x = x
        self.y = y
    
    def draw(self) -> str:
        return f"텍스트 '{self.content}'를 ({self.x}, {self.y})에 그립니다"
    
    def move(self, x: int, y: int) -> str:
        self.x += x
        self.y += y
        return f"텍스트를 ({self.x}, {self.y})로 이동했습니다"
    
    def change_font(self, font: str) -> str:
        return f"폰트를 {font}로 변경했습니다"

def draw_objects(objects: List[Drawable]) -> List[str]:
    """그리기 가능한 객체들을 그리는 함수"""
    results = []
    for obj in objects:
        results.append(obj.draw())
        results.append(obj.move(10, 5))
    return results

# 프로토콜과 덕 타이핑 예제
print("=== 프로토콜과 덕 타이핑 ===")

square = Square(10)
star = Star(5)
text = Text("Hello World")

drawable_objects = [square, star, text]

# 덕 타이핑: draw()와 move() 메서드가 있으면 Drawable로 취급
for result in draw_objects(drawable_objects):
    print(result)

# 각 객체의 고유 메서드 호출
print(f"\n=== 고유 메서드 ===")
print(square.rotate(45))
print(star.twinkle())
print(text.change_font("Arial"))

# ============================================================================
# 5. 다형성 활용 예제 (Polymorphism Examples)
# ============================================================================

print("\n" + "=" * 50)
print("5. 다형성 활용 예제")
print("=" * 50)

class Vehicle(ABC):
    """탈것 추상 클래스"""
    
    def __init__(self, brand: str, model: str, year: int):
        self.brand = brand
        self.model = model
        self.year = year
        self.speed = 0
        self.fuel = 100
    
    @abstractmethod
    def start_engine(self) -> str:
        """엔진 시동"""
        pass
    
    @abstractmethod
    def accelerate(self, amount: int) -> str:
        """가속"""
        pass
    
    @abstractmethod
    def brake(self, amount: int) -> str:
        """제동"""
        pass
    
    def honk(self) -> str:
        """경적"""
        return "빵빵!"
    
    def get_info(self) -> str:
        """차량 정보"""
        return f"{self.year} {self.brand} {self.model} - 속도: {self.speed}km/h, 연료: {self.fuel}%"

class Car(Vehicle):
    """자동차 클래스"""
    
    def __init__(self, brand: str, model: str, year: int, doors: int):
        super().__init__(brand, model, year)
        self.doors = doors
        self.max_speed = 180
    
    def start_engine(self) -> str:
        return f"{self.brand} {self.model}의 엔진을 시동합니다. 부릉!"
    
    def accelerate(self, amount: int) -> str:
        self.speed = min(self.max_speed, self.speed + amount)
        self.fuel = max(0, self.fuel - amount * 0.5)
        return f"가속! 현재 속도: {self.speed}km/h"
    
    def brake(self, amount: int) -> str:
        self.speed = max(0, self.speed - amount)
        return f"제동! 현재 속도: {self.speed}km/h"
    
    def open_doors(self) -> str:
        return f"{self.doors}개의 문을 엽니다"

class Motorcycle(Vehicle):
    """오토바이 클래스"""
    
    def __init__(self, brand: str, model: str, year: int, engine_cc: int):
        super().__init__(brand, model, year)
        self.engine_cc = engine_cc
        self.max_speed = 220
    
    def start_engine(self) -> str:
        return f"{self.brand} {self.model}의 엔진을 시동합니다. 우르릉!"
    
    def accelerate(self, amount: int) -> str:
        self.speed = min(self.max_speed, self.speed + amount * 1.2)  # 오토바이는 더 빠르게 가속
        self.fuel = max(0, self.fuel - amount * 0.3)
        return f"급가속! 현재 속도: {self.speed:.1f}km/h"
    
    def brake(self, amount: int) -> str:
        self.speed = max(0, self.speed - amount * 1.5)  # 오토바이는 더 빠르게 제동
        return f"급제동! 현재 속도: {self.speed:.1f}km/h"
    
    def wheelie(self) -> str:
        if self.speed > 30:
            return f"{self.engine_cc}cc 엔진으로 윌리를 합니다!"
        return "속도가 너무 낮아서 윌리를 할 수 없습니다"

class Truck(Vehicle):
    """트럭 클래스"""
    
    def __init__(self, brand: str, model: str, year: int, cargo_capacity: int):
        super().__init__(brand, model, year)
        self.cargo_capacity = cargo_capacity
        self.cargo_weight = 0
        self.max_speed = 100
    
    def start_engine(self) -> str:
        return f"{self.brand} {self.model} 트럭의 엔진을 시동합니다. 딜딜딜!"
    
    def accelerate(self, amount: int) -> str:
        # 화물 무게에 따라 가속 조정
        weight_factor = 1 - (self.cargo_weight / self.cargo_capacity) * 0.5
        actual_acceleration = amount * weight_factor
        self.speed = min(self.max_speed, self.speed + actual_acceleration)
        self.fuel = max(0, self.fuel - amount * 0.8)
        return f"중량 {self.cargo_weight}kg로 가속. 현재 속도: {self.speed:.1f}km/h"
    
    def brake(self, amount: int) -> str:
        # 화물이 많을수록 제동거리 증가
        weight_factor = 1 + (self.cargo_weight / self.cargo_capacity) * 0.3
        actual_brake = amount / weight_factor
        self.speed = max(0, self.speed - actual_brake)
        return f"무거운 화물로 인해 제동거리 증가. 현재 속도: {self.speed:.1f}km/h"
    
    def load_cargo(self, weight: int) -> str:
        if self.cargo_weight + weight > self.cargo_capacity:
            return f"화물 용량 초과! 최대 {self.cargo_capacity}kg까지 적재 가능"
        self.cargo_weight += weight
        return f"{weight}kg 화물 적재. 총 화물: {self.cargo_weight}kg"
    
    def honk(self) -> str:
        """트럭 경적 오버라이딩"""
        return "뻐어어어엉!"

class VehicleSimulator:
    """차량 시뮬레이터"""
    
    def __init__(self):
        self.vehicles: List[Vehicle] = []
    
    def add_vehicle(self, vehicle: Vehicle):
        """차량 추가"""
        self.vehicles.append(vehicle)
    
    def simulate_race(self, distance: int) -> List[tuple]:
        """레이스 시뮬레이션"""
        results = []
        
        print(f"=== {distance}km 레이스 시작! ===")
        
        for vehicle in self.vehicles:
            print(f"\n{vehicle.brand} {vehicle.model} 출발!")
            print(vehicle.start_engine())
            
            # 가속 단계
            for _ in range(3):
                print(vehicle.accelerate(30))
            
            print(vehicle.honk())
            
            # 최종 속도로 완주 시간 계산
            if vehicle.speed > 0:
                finish_time = distance / vehicle.speed
                results.append((vehicle, finish_time))
            else:
                results.append((vehicle, float('inf')))
        
        # 완주 시간 순으로 정렬
        results.sort(key=lambda x: x[1])
        return results
    
    def emergency_stop(self):
        """긴급 정지"""
        print(f"\n=== 긴급 정지! ===")
        for vehicle in self.vehicles:
            print(vehicle.brake(vehicle.speed))

# 다형성 예제 실행
print("=== 차량 시뮬레이터 ===")

# 차량들 생성
car = Car("현대", "아반떼", 2023, 4)
motorcycle = Motorcycle("야마하", "R1", 2022, 1000)
truck = Truck("볼보", "FH16", 2021, 20000)

# 트럭에 화물 적재
print(truck.load_cargo(15000))

# 시뮬레이터에 차량 추가
simulator = VehicleSimulator()
simulator.add_vehicle(car)
simulator.add_vehicle(motorcycle)
simulator.add_vehicle(truck)

# 레이스 시뮬레이션
race_results = simulator.simulate_race(100)

print(f"\n=== 레이스 결과 ===")
for i, (vehicle, time) in enumerate(race_results, 1):
    if time != float('inf'):
        print(f"{i}위: {vehicle.brand} {vehicle.model} - {time:.2f}시간")
    else:
        print(f"{i}위: {vehicle.brand} {vehicle.model} - 완주 실패")

# 긴급 정지
simulator.emergency_stop()

# 각 차량의 고유 기능 테스트
print(f"\n=== 고유 기능 테스트 ===")
print(car.open_doors())
print(motorcycle.wheelie())
print(truck.load_cargo(3000))

# ============================================================================
# 6. 메서드 해상도 순서 (MRO) 고급 예제
# ============================================================================

print("\n" + "=" * 50)
print("6. 메서드 해상도 순서 (MRO) 고급 예제")
print("=" * 50)

class A:
    def method(self):
        print("A.method() 호출")
        return "A"

class B(A):
    def method(self):
        print("B.method() 호출")
        result = super().method()
        return f"B->{result}"

class C(A):
    def method(self):
        print("C.method() 호출")
        result = super().method()
        return f"C->{result}"

class D(B, C):
    def method(self):
        print("D.method() 호출")
        result = super().method()
        return f"D->{result}"

class E(C, B):
    def method(self):
        print("E.method() 호출")
        result = super().method()
        return f"E->{result}"

# MRO 예제
print("=== MRO 예제 ===")
print("D의 MRO:", D.__mro__)
print("E의 MRO:", E.__mro__)

print("\nD.method() 호출:")
d = D()
result_d = d.method()
print(f"결과: {result_d}")

print("\nE.method() 호출:")
e = E()
result_e = e.method()
print(f"결과: {result_e}")

print("\n" + "=" * 50)
print("Python 객체지향 프로그래밍 2: 상속과 다형성 학습 완료!")
print("=" * 50)