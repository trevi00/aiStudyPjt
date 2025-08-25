"""
Python Week 5-6: 데이터 구조와 알고리즘 - 스택, 큐, 덱

선형 데이터 구조 중에서 특별한 접근 규칙을 가진 구조들을 학습합니다.
이들은 특정 상황에서 매우 유용하며, 많은 알고리즘의 기초가 됩니다.

주요 학습 내용:
1. 스택(Stack) - LIFO(Last In, First Out) 구조
2. 큐(Queue) - FIFO(First In, First Out) 구조
3. 덱(Deque) - 양방향 큐
4. 우선순위 큐(Priority Queue)
5. 실무 활용 예제
"""

from typing import List, Optional, Any, Generic, TypeVar
from collections import deque
import heapq
from dataclasses import dataclass
from abc import ABC, abstractmethod
import time

T = TypeVar('T')


# =============================================================================
# 1. 스택(Stack) - LIFO 구조
# 마지막에 들어간 요소가 첫 번째로 나오는 구조
# =============================================================================

class Stack(Generic[T]):
    """리스트를 이용한 스택 구현"""
    
    def __init__(self):
        self._items: List[T] = []
    
    def push(self, item: T) -> None:
        """스택에 요소 추가 (top에 추가)"""
        self._items.append(item)
    
    def pop(self) -> T:
        """스택에서 요소 제거 및 반환 (top에서 제거)"""
        if self.is_empty():
            raise IndexError("빈 스택에서 pop할 수 없습니다")
        return self._items.pop()
    
    def peek(self) -> T:
        """스택의 top 요소 확인 (제거하지 않음)"""
        if self.is_empty():
            raise IndexError("빈 스택에서 peek할 수 없습니다")
        return self._items[-1]
    
    def is_empty(self) -> bool:
        """스택이 비어있는지 확인"""
        return len(self._items) == 0
    
    def size(self) -> int:
        """스택의 크기 반환"""
        return len(self._items)
    
    def clear(self) -> None:
        """스택 비우기"""
        self._items.clear()
    
    def __str__(self) -> str:
        return f"Stack({self._items})"
    
    def __len__(self) -> int:
        return len(self._items)


class StackApplications:
    """스택의 실용적 활용 예제"""
    
    @staticmethod
    def balanced_parentheses(expression: str) -> bool:
        """괄호 균형 검사"""
        stack = Stack[str]()
        pairs = {'(': ')', '[': ']', '{': '}'}
        
        for char in expression:
            if char in pairs:  # 열린 괄호
                stack.push(char)
            elif char in pairs.values():  # 닫힌 괄호
                if stack.is_empty():
                    return False
                if pairs[stack.pop()] != char:
                    return False
        
        return stack.is_empty()
    
    @staticmethod
    def evaluate_postfix(expression: str) -> float:
        """후위 표기법 수식 계산"""
        stack = Stack[float]()
        tokens = expression.split()
        
        for token in tokens:
            if token in ['+', '-', '*', '/']:
                if stack.size() < 2:
                    raise ValueError("잘못된 후위 표기법 수식")
                
                b = stack.pop()
                a = stack.pop()
                
                if token == '+':
                    result = a + b
                elif token == '-':
                    result = a - b
                elif token == '*':
                    result = a * b
                elif token == '/':
                    if b == 0:
                        raise ValueError("0으로 나눌 수 없습니다")
                    result = a / b
                
                stack.push(result)
            else:
                try:
                    stack.push(float(token))
                except ValueError:
                    raise ValueError(f"잘못된 토큰: {token}")
        
        if stack.size() != 1:
            raise ValueError("잘못된 후위 표기법 수식")
        
        return stack.pop()
    
    @staticmethod
    def infix_to_postfix(expression: str) -> str:
        """중위 표기법을 후위 표기법으로 변환"""
        stack = Stack[str]()
        output = []
        precedence = {'+': 1, '-': 1, '*': 2, '/': 2, '^': 3}
        
        tokens = expression.replace('(', ' ( ').replace(')', ' ) ').split()
        
        for token in tokens:
            if token.replace('.', '').replace('-', '').isdigit():  # 숫자
                output.append(token)
            elif token == '(':
                stack.push(token)
            elif token == ')':
                while not stack.is_empty() and stack.peek() != '(':
                    output.append(stack.pop())
                if not stack.is_empty():
                    stack.pop()  # '(' 제거
            elif token in precedence:
                while (not stack.is_empty() and 
                       stack.peek() != '(' and 
                       stack.peek() in precedence and
                       precedence[stack.peek()] >= precedence[token]):
                    output.append(stack.pop())
                stack.push(token)
        
        while not stack.is_empty():
            output.append(stack.pop())
        
        return ' '.join(output)
    
    @staticmethod
    def tower_of_hanoi(n: int, source: str = 'A', destination: str = 'C', auxiliary: str = 'B') -> List[str]:
        """하노이의 탑 문제 해결"""
        moves = []
        
        def hanoi(n: int, src: str, dest: str, aux: str):
            if n == 1:
                moves.append(f"{src} → {dest}")
            else:
                hanoi(n-1, src, aux, dest)
                moves.append(f"{src} → {dest}")
                hanoi(n-1, aux, dest, src)
        
        hanoi(n, source, destination, auxiliary)
        return moves


# =============================================================================
# 2. 큐(Queue) - FIFO 구조
# 첫 번째로 들어간 요소가 첫 번째로 나오는 구조
# =============================================================================

class Queue(Generic[T]):
    """리스트를 이용한 큐 구현 (비효율적이지만 이해를 위해)"""
    
    def __init__(self):
        self._items: List[T] = []
    
    def enqueue(self, item: T) -> None:
        """큐에 요소 추가 (rear에 추가)"""
        self._items.append(item)
    
    def dequeue(self) -> T:
        """큐에서 요소 제거 및 반환 (front에서 제거)"""
        if self.is_empty():
            raise IndexError("빈 큐에서 dequeue할 수 없습니다")
        return self._items.pop(0)  # O(n) 연산
    
    def front(self) -> T:
        """큐의 front 요소 확인"""
        if self.is_empty():
            raise IndexError("빈 큐에서 front를 확인할 수 없습니다")
        return self._items[0]
    
    def is_empty(self) -> bool:
        """큐가 비어있는지 확인"""
        return len(self._items) == 0
    
    def size(self) -> int:
        """큐의 크기 반환"""
        return len(self._items)
    
    def __str__(self) -> str:
        return f"Queue({self._items})"


class EfficientQueue(Generic[T]):
    """deque를 이용한 효율적인 큐 구현"""
    
    def __init__(self):
        self._items = deque()
    
    def enqueue(self, item: T) -> None:
        """큐에 요소 추가 (O(1))"""
        self._items.append(item)
    
    def dequeue(self) -> T:
        """큐에서 요소 제거 및 반환 (O(1))"""
        if self.is_empty():
            raise IndexError("빈 큐에서 dequeue할 수 없습니다")
        return self._items.popleft()
    
    def front(self) -> T:
        """큐의 front 요소 확인"""
        if self.is_empty():
            raise IndexError("빈 큐에서 front를 확인할 수 없습니다")
        return self._items[0]
    
    def is_empty(self) -> bool:
        return len(self._items) == 0
    
    def size(self) -> int:
        return len(self._items)
    
    def __str__(self) -> str:
        return f"Queue({list(self._items)})"


class CircularQueue(Generic[T]):
    """원형 큐 구현"""
    
    def __init__(self, capacity: int):
        self.capacity = capacity
        self._items: List[Optional[T]] = [None] * capacity
        self._front = 0
        self._rear = 0
        self._size = 0
    
    def enqueue(self, item: T) -> None:
        """원형 큐에 요소 추가"""
        if self.is_full():
            raise OverflowError("큐가 가득 찼습니다")
        
        self._items[self._rear] = item
        self._rear = (self._rear + 1) % self.capacity
        self._size += 1
    
    def dequeue(self) -> T:
        """원형 큐에서 요소 제거"""
        if self.is_empty():
            raise IndexError("빈 큐에서 dequeue할 수 없습니다")
        
        item = self._items[self._front]
        self._items[self._front] = None
        self._front = (self._front + 1) % self.capacity
        self._size -= 1
        return item
    
    def front(self) -> T:
        if self.is_empty():
            raise IndexError("빈 큐에서 front를 확인할 수 없습니다")
        return self._items[self._front]
    
    def is_empty(self) -> bool:
        return self._size == 0
    
    def is_full(self) -> bool:
        return self._size == self.capacity
    
    def size(self) -> int:
        return self._size
    
    def __str__(self) -> str:
        if self.is_empty():
            return "CircularQueue([])"
        
        items = []
        index = self._front
        for _ in range(self._size):
            items.append(self._items[index])
            index = (index + 1) % self.capacity
        
        return f"CircularQueue({items})"


class QueueApplications:
    """큐의 실용적 활용 예제"""
    
    @staticmethod
    def breadth_first_search(graph: dict, start: str) -> List[str]:
        """너비 우선 탐색 (BFS)"""
        visited = set()
        queue = EfficientQueue[str]()
        result = []
        
        queue.enqueue(start)
        visited.add(start)
        
        while not queue.is_empty():
            vertex = queue.dequeue()
            result.append(vertex)
            
            for neighbor in graph.get(vertex, []):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.enqueue(neighbor)
        
        return result
    
    @staticmethod
    def josephus_problem(n: int, k: int) -> int:
        """요세푸스 문제 해결"""
        queue = EfficientQueue[int]()
        
        # 1부터 n까지 사람들을 큐에 추가
        for i in range(1, n + 1):
            queue.enqueue(i)
        
        while queue.size() > 1:
            # k-1번 앞사람을 뒤로 보냄
            for _ in range(k - 1):
                queue.enqueue(queue.dequeue())
            
            # k번째 사람 제거
            eliminated = queue.dequeue()
            print(f"제거: {eliminated}")
        
        return queue.dequeue()  # 마지막 생존자
    
    @staticmethod
    def hot_potato_simulation(names: List[str], passes: int) -> str:
        """뜨거운 감자 게임 시뮬레이션"""
        queue = EfficientQueue[str]()
        
        for name in names:
            queue.enqueue(name)
        
        while queue.size() > 1:
            for _ in range(passes):
                queue.enqueue(queue.dequeue())
            
            eliminated = queue.dequeue()
            print(f"{eliminated} 탈락!")
        
        return queue.dequeue()


# =============================================================================
# 3. 덱(Deque) - 양방향 큐
# 양쪽 끝에서 삽입과 삭제가 모두 가능한 구조
# =============================================================================

class CustomDeque(Generic[T]):
    """커스텀 덱 구현 (학습용)"""
    
    def __init__(self):
        self._items: List[T] = []
    
    def add_front(self, item: T) -> None:
        """앞쪽에 요소 추가"""
        self._items.insert(0, item)
    
    def add_rear(self, item: T) -> None:
        """뒤쪽에 요소 추가"""
        self._items.append(item)
    
    def remove_front(self) -> T:
        """앞쪽에서 요소 제거"""
        if self.is_empty():
            raise IndexError("빈 덱에서 제거할 수 없습니다")
        return self._items.pop(0)
    
    def remove_rear(self) -> T:
        """뒤쪽에서 요소 제거"""
        if self.is_empty():
            raise IndexError("빈 덱에서 제거할 수 없습니다")
        return self._items.pop()
    
    def peek_front(self) -> T:
        """앞쪽 요소 확인"""
        if self.is_empty():
            raise IndexError("빈 덱입니다")
        return self._items[0]
    
    def peek_rear(self) -> T:
        """뒤쪽 요소 확인"""
        if self.is_empty():
            raise IndexError("빈 덱입니다")
        return self._items[-1]
    
    def is_empty(self) -> bool:
        return len(self._items) == 0
    
    def size(self) -> int:
        return len(self._items)
    
    def __str__(self) -> str:
        return f"Deque({self._items})"


class DequeApplications:
    """덱의 실용적 활용 예제"""
    
    @staticmethod
    def palindrome_checker(text: str) -> bool:
        """회문 검사기"""
        # 알파벳 문자만 추출하고 소문자로 변환
        clean_text = ''.join(char.lower() for char in text if char.isalpha())
        
        dq = deque(clean_text)
        
        while len(dq) > 1:
            if dq.popleft() != dq.pop():
                return False
        
        return True
    
    @staticmethod
    def sliding_window_maximum(nums: List[int], k: int) -> List[int]:
        """슬라이딩 윈도우 최댓값"""
        if not nums or k <= 0:
            return []
        
        dq = deque()  # 인덱스를 저장
        result = []
        
        for i in range(len(nums)):
            # 윈도우 범위를 벗어난 인덱스 제거
            while dq and dq[0] <= i - k:
                dq.popleft()
            
            # 현재 요소보다 작은 요소들의 인덱스 제거
            while dq and nums[dq[-1]] <= nums[i]:
                dq.pop()
            
            dq.append(i)
            
            # 윈도우가 완성되면 최댓값 추가
            if i >= k - 1:
                result.append(nums[dq[0]])
        
        return result
    
    @staticmethod
    def undo_redo_system():
        """실행 취소/다시 실행 시스템"""
        class Command:
            def __init__(self, action: str, data: Any):
                self.action = action
                self.data = data
                self.timestamp = time.time()
            
            def __str__(self):
                return f"{self.action}: {self.data}"
        
        class UndoRedoSystem:
            def __init__(self, max_history: int = 50):
                self.max_history = max_history
                self.history = deque(maxlen=max_history)
                self.redo_stack = []
                self.current_state = []
            
            def execute(self, command: Command):
                """명령 실행"""
                self.history.append(command)
                self.redo_stack.clear()  # 새 명령 실행 시 redo 스택 초기화
                
                # 실제 명령 실행 (여기서는 시뮬레이션)
                if command.action == "add":
                    self.current_state.append(command.data)
                elif command.action == "remove" and self.current_state:
                    self.current_state.remove(command.data)
                
                print(f"실행: {command}")
                print(f"현재 상태: {self.current_state}")
            
            def undo(self) -> bool:
                """실행 취소"""
                if not self.history:
                    return False
                
                command = self.history.pop()
                self.redo_stack.append(command)
                
                # 명령 취소 (역연산 수행)
                if command.action == "add" and command.data in self.current_state:
                    self.current_state.remove(command.data)
                elif command.action == "remove":
                    self.current_state.append(command.data)
                
                print(f"취소: {command}")
                print(f"현재 상태: {self.current_state}")
                return True
            
            def redo(self) -> bool:
                """다시 실행"""
                if not self.redo_stack:
                    return False
                
                command = self.redo_stack.pop()
                self.history.append(command)
                
                # 명령 다시 실행
                if command.action == "add":
                    self.current_state.append(command.data)
                elif command.action == "remove" and command.data in self.current_state:
                    self.current_state.remove(command.data)
                
                print(f"다시 실행: {command}")
                print(f"현재 상태: {self.current_state}")
                return True
        
        return UndoRedoSystem


# =============================================================================
# 4. 우선순위 큐(Priority Queue)
# 요소들이 우선순위에 따라 정렬되는 큐
# =============================================================================

@dataclass
class PriorityItem:
    """우선순위 아이템"""
    priority: int
    data: Any
    
    def __lt__(self, other):
        return self.priority < other.priority


class PriorityQueue(Generic[T]):
    """힙을 이용한 우선순위 큐"""
    
    def __init__(self, max_heap: bool = False):
        self._heap = []
        self._max_heap = max_heap
        self._counter = 0  # 동일한 우선순위 항목의 순서 보장
    
    def enqueue(self, priority: int, item: T) -> None:
        """우선순위와 함께 항목 추가"""
        if self._max_heap:
            priority = -priority  # 최대 힙을 위해 우선순위 반전
        
        heapq.heappush(self._heap, (priority, self._counter, item))
        self._counter += 1
    
    def dequeue(self) -> T:
        """가장 높은 우선순위 항목 제거 및 반환"""
        if self.is_empty():
            raise IndexError("빈 우선순위 큐입니다")
        
        priority, counter, item = heapq.heappop(self._heap)
        return item
    
    def peek(self) -> T:
        """가장 높은 우선순위 항목 확인"""
        if self.is_empty():
            raise IndexError("빈 우선순위 큐입니다")
        
        return self._heap[0][2]
    
    def is_empty(self) -> bool:
        return len(self._heap) == 0
    
    def size(self) -> int:
        return len(self._heap)
    
    def __str__(self) -> str:
        items = [(priority if not self._max_heap else -priority, item) 
                for priority, counter, item in self._heap]
        return f"PriorityQueue({items})"


class PriorityQueueApplications:
    """우선순위 큐 활용 예제"""
    
    @staticmethod
    def task_scheduler():
        """작업 스케줄러"""
        class Task:
            def __init__(self, name: str, priority: int, duration: int):
                self.name = name
                self.priority = priority
                self.duration = duration
            
            def __str__(self):
                return f"{self.name}(우선순위:{self.priority}, 시간:{self.duration}분)"
        
        # 우선순위 큐 생성 (숫자가 작을수록 높은 우선순위)
        task_queue = PriorityQueue[Task]()
        
        # 작업 추가
        tasks = [
            Task("긴급 버그 수정", 1, 30),
            Task("코드 리뷰", 3, 45),
            Task("문서 작성", 4, 60),
            Task("회의 준비", 2, 20),
            Task("테스트 작성", 3, 40),
        ]
        
        for task in tasks:
            task_queue.enqueue(task.priority, task)
        
        print("작업 실행 순서:")
        total_time = 0
        while not task_queue.is_empty():
            task = task_queue.dequeue()
            total_time += task.duration
            print(f"  {total_time}분: {task}")
        
        return total_time
    
    @staticmethod
    def dijkstra_shortest_path(graph: dict, start: str) -> dict:
        """다익스트라 최단 경로 알고리즘"""
        distances = {node: float('inf') for node in graph}
        distances[start] = 0
        pq = PriorityQueue[str]()
        pq.enqueue(0, start)
        visited = set()
        
        while not pq.is_empty():
            current = pq.dequeue()
            
            if current in visited:
                continue
            
            visited.add(current)
            
            for neighbor, weight in graph.get(current, []):
                distance = distances[current] + weight
                
                if distance < distances[neighbor]:
                    distances[neighbor] = distance
                    pq.enqueue(distance, neighbor)
        
        return distances
    
    @staticmethod
    def emergency_room_simulation():
        """응급실 시뮬레이션"""
        class Patient:
            def __init__(self, name: str, urgency: int, arrival_time: int):
                self.name = name
                self.urgency = urgency  # 1: 매우 응급, 5: 응급하지 않음
                self.arrival_time = arrival_time
            
            def __str__(self):
                urgency_levels = {1: "매우 응급", 2: "응급", 3: "보통", 4: "경미", 5: "비응급"}
                return f"{self.name} ({urgency_levels[self.urgency]})"
        
        # 응급실 대기열 (우선순위 큐)
        er_queue = PriorityQueue[Patient]()
        
        # 환자 도착
        patients = [
            Patient("김철수", 3, 10),
            Patient("이영희", 1, 15),  # 매우 응급
            Patient("박민수", 4, 20),
            Patient("정수진", 2, 25),  # 응급
            Patient("최준호", 5, 30),
        ]
        
        for patient in patients:
            er_queue.enqueue(patient.urgency, patient)
            print(f"{patient.arrival_time}시: {patient} 도착")
        
        print("\n진료 순서:")
        treatment_time = 35
        while not er_queue.is_empty():
            patient = er_queue.dequeue()
            print(f"{treatment_time}시: {patient} 진료 시작")
            treatment_time += 15  # 15분 간격으로 진료


# =============================================================================
# 성능 비교 및 분석
# =============================================================================

def performance_comparison():
    """다양한 구현의 성능 비교"""
    print("\n=== 성능 비교 ===")
    
    # 큐 성능 비교
    n = 10000
    
    # 리스트 기반 큐 (비효율적)
    start = time.time()
    simple_queue = Queue[int]()
    for i in range(n):
        simple_queue.enqueue(i)
    for i in range(n):
        simple_queue.dequeue()
    simple_time = time.time() - start
    
    # deque 기반 큐 (효율적)
    start = time.time()
    efficient_queue = EfficientQueue[int]()
    for i in range(n):
        efficient_queue.enqueue(i)
    for i in range(n):
        efficient_queue.dequeue()
    efficient_time = time.time() - start
    
    print(f"큐 성능 비교 ({n:,}개 요소):")
    print(f"  리스트 기반 큐: {simple_time:.4f}초")
    print(f"  deque 기반 큐:  {efficient_time:.4f}초")
    print(f"  성능 향상:      {simple_time/efficient_time:.1f}배")


# =============================================================================
# 실습 예제 및 테스트
# =============================================================================

def demonstrate_stacks():
    """스택 시연"""
    print("=== 스택 시연 ===")
    
    # 기본 스택 연산
    stack = Stack[int]()
    for i in range(1, 6):
        stack.push(i)
        print(f"Push {i}: {stack}")
    
    while not stack.is_empty():
        item = stack.pop()
        print(f"Pop {item}: {stack}")
    
    # 괄호 균형 검사
    print("\n괄호 균형 검사:")
    expressions = [
        "((()))",
        "([{}])",
        "([)]",
        "{[}]",
        ""
    ]
    
    for expr in expressions:
        result = StackApplications.balanced_parentheses(expr)
        print(f"  '{expr}': {'균형' if result else '불균형'}")
    
    # 후위 표기법 계산
    print("\n후위 표기법 계산:")
    postfix_expressions = [
        "3 4 + 2 *",
        "15 7 1 1 + - / 3 * 2 1 1 + + -",
        "5 1 2 + 4 * + 3 -"
    ]
    
    for expr in postfix_expressions:
        try:
            result = StackApplications.evaluate_postfix(expr)
            print(f"  '{expr}' = {result}")
        except Exception as e:
            print(f"  '{expr}': 오류 - {e}")
    
    # 중위 → 후위 변환
    print("\n중위 → 후위 변환:")
    infix_expressions = [
        "A + B * C",
        "(A + B) * C",
        "A * (B + C)",
        "A + B * C + D"
    ]
    
    for expr in infix_expressions:
        postfix = StackApplications.infix_to_postfix(expr)
        print(f"  {expr} → {postfix}")


def demonstrate_queues():
    """큐 시연"""
    print("\n=== 큐 시연 ===")
    
    # 기본 큐 연산
    queue = EfficientQueue[str]()
    people = ["Alice", "Bob", "Charlie", "David"]
    
    for person in people:
        queue.enqueue(person)
        print(f"Enqueue {person}: {queue}")
    
    while not queue.is_empty():
        person = queue.dequeue()
        print(f"Dequeue {person}: {queue}")
    
    # 원형 큐
    print("\n원형 큐:")
    circular = CircularQueue[int](5)
    
    for i in range(1, 6):
        circular.enqueue(i)
        print(f"Enqueue {i}: {circular}")
    
    for _ in range(2):
        item = circular.dequeue()
        print(f"Dequeue {item}: {circular}")
    
    for i in range(6, 9):
        circular.enqueue(i)
        print(f"Enqueue {i}: {circular}")
    
    # 너비 우선 탐색
    print("\n너비 우선 탐색:")
    graph = {
        'A': ['B', 'C'],
        'B': ['A', 'D', 'E'],
        'C': ['A', 'F'],
        'D': ['B'],
        'E': ['B', 'F'],
        'F': ['C', 'E']
    }
    
    bfs_result = QueueApplications.breadth_first_search(graph, 'A')
    print(f"  BFS 순서: {' → '.join(bfs_result)}")
    
    # 요세푸스 문제
    print("\n요세푸스 문제 (n=7, k=3):")
    survivor = QueueApplications.josephus_problem(7, 3)
    print(f"  최종 생존자: {survivor}")


def demonstrate_deques():
    """덱 시연"""
    print("\n=== 덱 시연 ===")
    
    # 회문 검사
    print("회문 검사:")
    texts = [
        "racecar",
        "A man a plan a canal Panama",
        "race a car",
        "hello"
    ]
    
    for text in texts:
        result = DequeApplications.palindrome_checker(text)
        print(f"  '{text}': {'회문' if result else '회문 아님'}")
    
    # 슬라이딩 윈도우 최댓값
    print("\n슬라이딩 윈도우 최댓값:")
    nums = [1, 3, -1, -3, 5, 3, 6, 7]
    k = 3
    result = DequeApplications.sliding_window_maximum(nums, k)
    print(f"  배열: {nums}")
    print(f"  윈도우 크기: {k}")
    print(f"  최댓값들: {result}")


def demonstrate_priority_queues():
    """우선순위 큐 시연"""
    print("\n=== 우선순위 큐 시연 ===")
    
    # 작업 스케줄러
    print("작업 스케줄러:")
    total_time = PriorityQueueApplications.task_scheduler()
    print(f"총 소요 시간: {total_time}분")
    
    # 다익스트라 알고리즘
    print("\n다익스트라 최단 경로:")
    graph = {
        'A': [('B', 4), ('C', 2)],
        'B': [('C', 1), ('D', 5)],
        'C': [('D', 8), ('E', 10)],
        'D': [('E', 2)],
        'E': []
    }
    
    distances = PriorityQueueApplications.dijkstra_shortest_path(graph, 'A')
    print("  A에서 각 노드까지의 최단 거리:")
    for node, distance in sorted(distances.items()):
        print(f"    A → {node}: {distance}")


if __name__ == "__main__":
    demonstrate_stacks()
    demonstrate_queues()
    demonstrate_deques()
    demonstrate_priority_queues()
    performance_comparison()
    
    # 실행 취소/다시 실행 시스템 시연
    print("\n=== 실행 취소/다시 실행 시스템 ===")
    undo_redo = DequeApplications.undo_redo_system()
    system = undo_redo()
    
    # 명령 실행
    from collections import namedtuple
    Command = namedtuple('Command', ['action', 'data'])
    
    system.execute(Command("add", "항목1"))
    system.execute(Command("add", "항목2"))
    system.execute(Command("add", "항목3"))
    
    # 실행 취소
    system.undo()
    system.undo()
    
    # 다시 실행
    system.redo()
    
    # 응급실 시뮬레이션
    print("\n=== 응급실 시뮬레이션 ===")
    PriorityQueueApplications.emergency_room_simulation()