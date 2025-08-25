"""
Python Week 3-4: 객체지향 프로그래밍 - 디자인 패턴 기초

디자인 패턴은 소프트웨어 설계에서 자주 발생하는 문제들에 대한 일반적인 해결책입니다.
재사용 가능한 객체지향 설계 템플릿으로, 코드의 유지보수성과 확장성을 향상시킵니다.

주요 학습 내용:
1. 싱글톤 패턴 (Singleton Pattern)
2. 팩토리 패턴 (Factory Pattern)
3. 옵저버 패턴 (Observer Pattern)
4. 전략 패턴 (Strategy Pattern)
5. 데코레이터 패턴 (Decorator Pattern)
6. 빌더 패턴 (Builder Pattern)
7. 어댑터 패턴 (Adapter Pattern)
"""

from abc import ABC, abstractmethod
from typing import List, Protocol, Any, Dict
from functools import wraps
import threading
from dataclasses import dataclass, field
from enum import Enum


# =============================================================================
# 1. 싱글톤 패턴 (Singleton Pattern)
# 클래스의 인스턴스가 하나만 생성되도록 보장하는 패턴
# =============================================================================

class DatabaseConnection:
    """
    싱글톤 패턴을 사용한 데이터베이스 연결 클래스
    애플리케이션 전체에서 하나의 데이터베이스 연결만 유지
    """
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if not self._initialized:
            self.connection_string = "database://localhost:5432/mydb"
            self.is_connected = False
            self._initialized = True
    
    def connect(self):
        if not self.is_connected:
            print(f"데이터베이스에 연결: {self.connection_string}")
            self.is_connected = True
        else:
            print("이미 연결되어 있습니다.")
    
    def disconnect(self):
        if self.is_connected:
            print("데이터베이스 연결 해제")
            self.is_connected = False


# 더 간단한 싱글톤 구현 (메타클래스 사용)
class SingletonMeta(type):
    _instances = {}
    _lock = threading.Lock()
    
    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            with cls._lock:
                if cls not in cls._instances:
                    cls._instances[cls] = super().__call__(*args, **kwargs)
        return cls._instances[cls]


class Logger(metaclass=SingletonMeta):
    """메타클래스를 사용한 로거 싱글톤"""
    
    def __init__(self):
        self.logs = []
    
    def log(self, message: str):
        self.logs.append(f"[LOG] {message}")
        print(f"[LOG] {message}")
    
    def get_logs(self) -> List[str]:
        return self.logs.copy()


# =============================================================================
# 2. 팩토리 패턴 (Factory Pattern)
# 객체 생성 로직을 캡슐화하여 클라이언트 코드에서 구체적인 클래스를 몰라도 객체를 생성할 수 있게 하는 패턴
# =============================================================================

class Animal(ABC):
    """동물 추상 클래스"""
    
    @abstractmethod
    def make_sound(self) -> str:
        pass
    
    @abstractmethod
    def get_species(self) -> str:
        pass


class Dog(Animal):
    def make_sound(self) -> str:
        return "멍멍!"
    
    def get_species(self) -> str:
        return "개"


class Cat(Animal):
    def make_sound(self) -> str:
        return "야옹!"
    
    def get_species(self) -> str:
        return "고양이"


class Bird(Animal):
    def make_sound(self) -> str:
        return "짹짹!"
    
    def get_species(self) -> str:
        return "새"


class AnimalFactory:
    """동물 객체를 생성하는 팩토리 클래스"""
    
    _animal_types = {
        'dog': Dog,
        'cat': Cat,
        'bird': Bird
    }
    
    @classmethod
    def create_animal(cls, animal_type: str) -> Animal:
        animal_class = cls._animal_types.get(animal_type.lower())
        if animal_class:
            return animal_class()
        else:
            raise ValueError(f"지원하지 않는 동물 타입: {animal_type}")
    
    @classmethod
    def register_animal(cls, animal_type: str, animal_class: type):
        """새로운 동물 타입을 등록"""
        cls._animal_types[animal_type.lower()] = animal_class
    
    @classmethod
    def get_available_types(cls) -> List[str]:
        return list(cls._animal_types.keys())


# =============================================================================
# 3. 옵저버 패턴 (Observer Pattern)
# 객체의 상태 변화를 관찰하는 옵저버들에게 자동으로 알림을 보내는 패턴
# =============================================================================

class Observer(Protocol):
    """옵저버 인터페이스"""
    
    def update(self, subject: 'Subject', *args, **kwargs) -> None:
        pass


class Subject:
    """관찰 대상 클래스"""
    
    def __init__(self):
        self._observers: List[Observer] = []
    
    def attach(self, observer: Observer):
        """옵저버 등록"""
        if observer not in self._observers:
            self._observers.append(observer)
    
    def detach(self, observer: Observer):
        """옵저버 해제"""
        if observer in self._observers:
            self._observers.remove(observer)
    
    def notify(self, *args, **kwargs):
        """모든 옵저버에게 알림"""
        for observer in self._observers:
            observer.update(self, *args, **kwargs)


class StockPrice(Subject):
    """주식 가격 클래스 (관찰 대상)"""
    
    def __init__(self, symbol: str, price: float):
        super().__init__()
        self.symbol = symbol
        self._price = price
    
    @property
    def price(self) -> float:
        return self._price
    
    @price.setter
    def price(self, new_price: float):
        old_price = self._price
        self._price = new_price
        change = new_price - old_price
        self.notify(old_price=old_price, new_price=new_price, change=change)


class StockDisplay:
    """주식 가격 표시기 (옵저버)"""
    
    def __init__(self, name: str):
        self.name = name
    
    def update(self, subject: StockPrice, **kwargs):
        old_price = kwargs.get('old_price')
        new_price = kwargs.get('new_price')
        change = kwargs.get('change')
        
        direction = "↑" if change > 0 else "↓" if change < 0 else "→"
        print(f"[{self.name}] {subject.symbol}: {old_price} → {new_price} {direction} ({change:+.2f})")


class StockAlert:
    """주식 알림 시스템 (옵저버)"""
    
    def __init__(self, threshold: float):
        self.threshold = threshold
    
    def update(self, subject: StockPrice, **kwargs):
        new_price = kwargs.get('new_price')
        change = kwargs.get('change')
        
        if abs(change) >= self.threshold:
            print(f"🚨 경고: {subject.symbol} 주가가 {change:+.2f} 변동했습니다! (현재가: {new_price})")


# =============================================================================
# 4. 전략 패턴 (Strategy Pattern)
# 알고리즘 계열을 정의하고 각각을 캡슐화하여 상호 교환 가능하게 만드는 패턴
# =============================================================================

class PaymentStrategy(Protocol):
    """결제 전략 인터페이스"""
    
    def pay(self, amount: float) -> str:
        pass


class CreditCardPayment:
    """신용카드 결제 전략"""
    
    def __init__(self, card_number: str, cardholder_name: str):
        self.card_number = card_number[-4:]  # 마지막 4자리만 저장
        self.cardholder_name = cardholder_name
    
    def pay(self, amount: float) -> str:
        return f"신용카드(****{self.card_number})로 {amount:,.0f}원 결제완료"


class PayPalPayment:
    """PayPal 결제 전략"""
    
    def __init__(self, email: str):
        self.email = email
    
    def pay(self, amount: float) -> str:
        return f"PayPal({self.email})로 {amount:,.0f}원 결제완료"


class BankTransferPayment:
    """계좌이체 결제 전략"""
    
    def __init__(self, account_number: str, bank_name: str):
        self.account_number = account_number[-4:]  # 마지막 4자리만 저장
        self.bank_name = bank_name
    
    def pay(self, amount: float) -> str:
        return f"{self.bank_name} 계좌(****{self.account_number})로 {amount:,.0f}원 이체완료"


class ShoppingCart:
    """쇼핑카트 클래스 (전략 패턴 사용)"""
    
    def __init__(self):
        self.items: List[Dict[str, Any]] = []
        self.payment_strategy: PaymentStrategy = None
    
    def add_item(self, name: str, price: float, quantity: int = 1):
        self.items.append({
            'name': name,
            'price': price,
            'quantity': quantity,
            'total': price * quantity
        })
    
    def get_total(self) -> float:
        return sum(item['total'] for item in self.items)
    
    def set_payment_strategy(self, strategy: PaymentStrategy):
        self.payment_strategy = strategy
    
    def checkout(self) -> str:
        if not self.payment_strategy:
            return "결제 방법이 설정되지 않았습니다."
        
        total = self.get_total()
        if total <= 0:
            return "장바구니가 비어있습니다."
        
        return self.payment_strategy.pay(total)


# =============================================================================
# 5. 데코레이터 패턴 (Decorator Pattern)
# 객체에 새로운 기능을 동적으로 추가하는 패턴
# =============================================================================

class Coffee(ABC):
    """커피 추상 클래스"""
    
    @abstractmethod
    def get_description(self) -> str:
        pass
    
    @abstractmethod
    def get_cost(self) -> float:
        pass


class Espresso(Coffee):
    """에스프레소 기본 커피"""
    
    def get_description(self) -> str:
        return "에스프레소"
    
    def get_cost(self) -> float:
        return 3000.0


class Americano(Coffee):
    """아메리카노 기본 커피"""
    
    def get_description(self) -> str:
        return "아메리카노"
    
    def get_cost(self) -> float:
        return 3500.0


class CoffeeDecorator(Coffee):
    """커피 데코레이터 기본 클래스"""
    
    def __init__(self, coffee: Coffee):
        self.coffee = coffee
    
    def get_description(self) -> str:
        return self.coffee.get_description()
    
    def get_cost(self) -> float:
        return self.coffee.get_cost()


class MilkDecorator(CoffeeDecorator):
    """우유 추가 데코레이터"""
    
    def get_description(self) -> str:
        return f"{self.coffee.get_description()} + 우유"
    
    def get_cost(self) -> float:
        return self.coffee.get_cost() + 500.0


class SugarDecorator(CoffeeDecorator):
    """설탕 추가 데코레이터"""
    
    def get_description(self) -> str:
        return f"{self.coffee.get_description()} + 설탕"
    
    def get_cost(self) -> float:
        return self.coffee.get_cost() + 200.0


class WhipCreamDecorator(CoffeeDecorator):
    """휘핑크림 추가 데코레이터"""
    
    def get_description(self) -> str:
        return f"{self.coffee.get_description()} + 휘핑크림"
    
    def get_cost(self) -> float:
        return self.coffee.get_cost() + 800.0


# =============================================================================
# 6. 빌더 패턴 (Builder Pattern)
# 복잡한 객체의 생성 과정을 단계별로 나누어 캡슐화하는 패턴
# =============================================================================

@dataclass
class Computer:
    """컴퓨터 클래스"""
    cpu: str = ""
    memory: str = ""
    storage: str = ""
    graphics: str = ""
    case: str = ""
    power_supply: str = ""
    cooling: str = ""
    
    def __str__(self):
        specs = []
        if self.cpu: specs.append(f"CPU: {self.cpu}")
        if self.memory: specs.append(f"메모리: {self.memory}")
        if self.storage: specs.append(f"저장장치: {self.storage}")
        if self.graphics: specs.append(f"그래픽카드: {self.graphics}")
        if self.case: specs.append(f"케이스: {self.case}")
        if self.power_supply: specs.append(f"파워: {self.power_supply}")
        if self.cooling: specs.append(f"쿨링: {self.cooling}")
        
        return "컴퓨터 사양:\n" + "\n".join(f"  - {spec}" for spec in specs)


class ComputerBuilder:
    """컴퓨터 빌더 클래스"""
    
    def __init__(self):
        self.computer = Computer()
    
    def set_cpu(self, cpu: str):
        self.computer.cpu = cpu
        return self
    
    def set_memory(self, memory: str):
        self.computer.memory = memory
        return self
    
    def set_storage(self, storage: str):
        self.computer.storage = storage
        return self
    
    def set_graphics(self, graphics: str):
        self.computer.graphics = graphics
        return self
    
    def set_case(self, case: str):
        self.computer.case = case
        return self
    
    def set_power_supply(self, power_supply: str):
        self.computer.power_supply = power_supply
        return self
    
    def set_cooling(self, cooling: str):
        self.computer.cooling = cooling
        return self
    
    def build(self) -> Computer:
        return self.computer


class ComputerDirector:
    """컴퓨터 디렉터 클래스 (사전 정의된 구성)"""
    
    @staticmethod
    def build_gaming_computer(builder: ComputerBuilder) -> Computer:
        """게이밍 컴퓨터 구성"""
        return (builder
                .set_cpu("Intel Core i7-13700K")
                .set_memory("DDR5-5600 32GB")
                .set_storage("NVMe SSD 1TB")
                .set_graphics("RTX 4070 Ti")
                .set_case("ATX 게이밍 케이스")
                .set_power_supply("750W 80+ Gold")
                .set_cooling("AIO 수냉쿨러")
                .build())
    
    @staticmethod
    def build_office_computer(builder: ComputerBuilder) -> Computer:
        """사무용 컴퓨터 구성"""
        return (builder
                .set_cpu("Intel Core i5-13400")
                .set_memory("DDR4-3200 16GB")
                .set_storage("SATA SSD 512GB")
                .set_graphics("내장 그래픽")
                .set_case("Micro ATX 케이스")
                .set_power_supply("450W 80+ Bronze")
                .set_cooling("기본 공랭쿨러")
                .build())


# =============================================================================
# 7. 어댑터 패턴 (Adapter Pattern)
# 호환되지 않는 인터페이스를 가진 클래스들이 함께 동작할 수 있게 하는 패턴
# =============================================================================

class MediaPlayer(Protocol):
    """미디어 플레이어 인터페이스"""
    
    def play(self, filename: str) -> str:
        pass


class AudioPlayer:
    """기존 오디오 플레이어 (MP3만 지원)"""
    
    def play_mp3(self, filename: str) -> str:
        return f"MP3 파일 재생: {filename}"


class AdvancedMediaPlayer(Protocol):
    """고급 미디어 플레이어 인터페이스"""
    
    def play_mp4(self, filename: str) -> str:
        pass
    
    def play_avi(self, filename: str) -> str:
        pass


class Mp4Player:
    """MP4 플레이어"""
    
    def play_mp4(self, filename: str) -> str:
        return f"MP4 파일 재생: {filename}"


class AviPlayer:
    """AVI 플레이어"""
    
    def play_avi(self, filename: str) -> str:
        return f"AVI 파일 재생: {filename}"


class MediaAdapter:
    """미디어 어댑터 클래스"""
    
    def __init__(self, audio_type: str):
        self.audio_type = audio_type.lower()
        
        if self.audio_type == "mp4":
            self.advanced_player = Mp4Player()
        elif self.audio_type == "avi":
            self.advanced_player = AviPlayer()
        else:
            self.advanced_player = None
    
    def play(self, filename: str) -> str:
        if self.audio_type == "mp4" and hasattr(self.advanced_player, 'play_mp4'):
            return self.advanced_player.play_mp4(filename)
        elif self.audio_type == "avi" and hasattr(self.advanced_player, 'play_avi'):
            return self.advanced_player.play_avi(filename)
        else:
            return f"지원하지 않는 형식: {self.audio_type}"


class UniversalMediaPlayer:
    """범용 미디어 플레이어 (어댑터 패턴 사용)"""
    
    def __init__(self):
        self.audio_player = AudioPlayer()
    
    def play(self, audio_type: str, filename: str) -> str:
        audio_type = audio_type.lower()
        
        if audio_type == "mp3":
            return self.audio_player.play_mp3(filename)
        elif audio_type in ["mp4", "avi"]:
            adapter = MediaAdapter(audio_type)
            return adapter.play(filename)
        else:
            return f"지원하지 않는 미디어 형식: {audio_type}"


# =============================================================================
# 실습 예제 및 테스트
# =============================================================================

def demonstrate_design_patterns():
    """디자인 패턴 시연"""
    
    print("=" * 60)
    print("디자인 패턴 기초 학습 - 실습 예제")
    print("=" * 60)
    
    # 1. 싱글톤 패턴 테스트
    print("\n1. 싱글톤 패턴")
    print("-" * 30)
    
    db1 = DatabaseConnection()
    db2 = DatabaseConnection()
    print(f"같은 인스턴스인가? {db1 is db2}")
    
    logger1 = Logger()
    logger2 = Logger()
    logger1.log("첫 번째 로그")
    logger2.log("두 번째 로그")
    print(f"로그 개수: {len(logger1.get_logs())}")
    
    # 2. 팩토리 패턴 테스트
    print("\n2. 팩토리 패턴")
    print("-" * 30)
    
    animals = []
    for animal_type in ['dog', 'cat', 'bird']:
        animal = AnimalFactory.create_animal(animal_type)
        animals.append(animal)
        print(f"{animal.get_species()}: {animal.make_sound()}")
    
    # 3. 옵저버 패턴 테스트
    print("\n3. 옵저버 패턴")
    print("-" * 30)
    
    stock = StockPrice("AAPL", 150.0)
    display1 = StockDisplay("메인 화면")
    display2 = StockDisplay("모바일 앱")
    alert = StockAlert(5.0)
    
    stock.attach(display1)
    stock.attach(display2)
    stock.attach(alert)
    
    stock.price = 155.0
    stock.price = 148.0
    
    # 4. 전략 패턴 테스트
    print("\n4. 전략 패턴")
    print("-" * 30)
    
    cart = ShoppingCart()
    cart.add_item("노트북", 1200000, 1)
    cart.add_item("마우스", 50000, 2)
    
    # 신용카드 결제
    cart.set_payment_strategy(CreditCardPayment("1234567890123456", "홍길동"))
    print(cart.checkout())
    
    # PayPal 결제
    cart.set_payment_strategy(PayPalPayment("user@example.com"))
    print(cart.checkout())
    
    # 5. 데코레이터 패턴 테스트
    print("\n5. 데코레이터 패턴")
    print("-" * 30)
    
    # 기본 커피
    coffee = Americano()
    print(f"{coffee.get_description()}: {coffee.get_cost()}원")
    
    # 우유 추가
    coffee_with_milk = MilkDecorator(coffee)
    print(f"{coffee_with_milk.get_description()}: {coffee_with_milk.get_cost()}원")
    
    # 우유 + 설탕 + 휘핑크림
    fancy_coffee = WhipCreamDecorator(SugarDecorator(MilkDecorator(Americano())))
    print(f"{fancy_coffee.get_description()}: {fancy_coffee.get_cost()}원")
    
    # 6. 빌더 패턴 테스트
    print("\n6. 빌더 패턴")
    print("-" * 30)
    
    # 직접 빌드
    custom_computer = (ComputerBuilder()
                      .set_cpu("AMD Ryzen 7")
                      .set_memory("DDR4 16GB")
                      .set_storage("SSD 512GB")
                      .build())
    print(custom_computer)
    
    # 디렉터를 통한 빌드
    gaming_pc = ComputerDirector.build_gaming_computer(ComputerBuilder())
    print(f"\n{gaming_pc}")
    
    # 7. 어댑터 패턴 테스트
    print("\n7. 어댑터 패턴")
    print("-" * 30)
    
    player = UniversalMediaPlayer()
    
    files = [
        ("mp3", "song.mp3"),
        ("mp4", "video.mp4"),
        ("avi", "movie.avi"),
        ("wav", "audio.wav")
    ]
    
    for file_type, filename in files:
        result = player.play(file_type, filename)
        print(result)


def design_pattern_exercises():
    """디자인 패턴 연습 문제"""
    
    print("\n" + "=" * 60)
    print("디자인 패턴 연습 문제")
    print("=" * 60)
    
    # 연습 1: 팩토리 패턴 확장
    print("\n연습 1: 새로운 동물 타입 추가")
    print("-" * 40)
    
    class Lion(Animal):
        def make_sound(self) -> str:
            return "으르렁!"
        
        def get_species(self) -> str:
            return "사자"
    
    # 새로운 동물 타입 등록
    AnimalFactory.register_animal('lion', Lion)
    
    lion = AnimalFactory.create_animal('lion')
    print(f"{lion.get_species()}: {lion.make_sound()}")
    print(f"사용 가능한 동물 타입: {AnimalFactory.get_available_types()}")
    
    # 연습 2: 옵저버 패턴 확장
    print("\n연습 2: 온도 모니터링 시스템")
    print("-" * 40)
    
    class TemperatureSensor(Subject):
        def __init__(self, location: str):
            super().__init__()
            self.location = location
            self._temperature = 20.0
        
        @property
        def temperature(self):
            return self._temperature
        
        @temperature.setter
        def temperature(self, value):
            old_temp = self._temperature
            self._temperature = value
            self.notify(old_temp=old_temp, new_temp=value, location=self.location)
    
    class TemperatureDisplay:
        def __init__(self, name: str):
            self.name = name
        
        def update(self, subject, **kwargs):
            location = kwargs.get('location')
            new_temp = kwargs.get('new_temp')
            print(f"[{self.name}] {location} 온도: {new_temp}°C")
    
    class TemperatureAlert:
        def __init__(self, min_temp: float, max_temp: float):
            self.min_temp = min_temp
            self.max_temp = max_temp
        
        def update(self, subject, **kwargs):
            location = kwargs.get('location')
            new_temp = kwargs.get('new_temp')
            
            if new_temp < self.min_temp:
                print(f"🥶 {location} 저온 경고: {new_temp}°C (최소: {self.min_temp}°C)")
            elif new_temp > self.max_temp:
                print(f"🔥 {location} 고온 경고: {new_temp}°C (최대: {self.max_temp}°C)")
    
    # 온도 센서 시스템 테스트
    sensor = TemperatureSensor("거실")
    display = TemperatureDisplay("메인 디스플레이")
    alert = TemperatureAlert(15.0, 30.0)
    
    sensor.attach(display)
    sensor.attach(alert)
    
    sensor.temperature = 25.0
    sensor.temperature = 35.0  # 고온 경고
    sensor.temperature = 10.0  # 저온 경고
    
    # 연습 3: 전략 패턴 확장
    print("\n연습 3: 정렬 알고리즘 전략")
    print("-" * 40)
    
    class SortStrategy(Protocol):
        def sort(self, data: List[int]) -> List[int]:
            pass
    
    class BubbleSort:
        def sort(self, data: List[int]) -> List[int]:
            data = data.copy()
            n = len(data)
            for i in range(n):
                for j in range(0, n - i - 1):
                    if data[j] > data[j + 1]:
                        data[j], data[j + 1] = data[j + 1], data[j]
            return data
    
    class QuickSort:
        def sort(self, data: List[int]) -> List[int]:
            if len(data) <= 1:
                return data.copy()
            
            pivot = data[len(data) // 2]
            left = [x for x in data if x < pivot]
            middle = [x for x in data if x == pivot]
            right = [x for x in data if x > pivot]
            
            return self.sort(left) + middle + self.sort(right)
    
    class Sorter:
        def __init__(self, strategy: SortStrategy):
            self.strategy = strategy
        
        def set_strategy(self, strategy: SortStrategy):
            self.strategy = strategy
        
        def sort_data(self, data: List[int]) -> List[int]:
            return self.strategy.sort(data)
    
    # 정렬 전략 테스트
    data = [64, 34, 25, 12, 22, 11, 90]
    print(f"원본 데이터: {data}")
    
    sorter = Sorter(BubbleSort())
    result1 = sorter.sort_data(data)
    print(f"버블 정렬 결과: {result1}")
    
    sorter.set_strategy(QuickSort())
    result2 = sorter.sort_data(data)
    print(f"퀵 정렬 결과: {result2}")


if __name__ == "__main__":
    demonstrate_design_patterns()
    design_pattern_exercises()