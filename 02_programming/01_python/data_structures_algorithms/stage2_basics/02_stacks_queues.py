"""
데이터 구조와 알고리즘 2단계: 기초 (Basics)
Week 1-2 - 기본 자료구조: 스택과 큐

학습 목표:
1. 스택(Stack)의 LIFO 원리와 구현
2. 큐(Queue)의 FIFO 원리와 구현
3. 덱(Deque)의 양방향 연산
4. 실제 문제 해결에 스택과 큐 활용
"""

import time
from collections import deque
from typing import List, Any, Optional, Generic, TypeVar

T = TypeVar('T')


class Stack(Generic[T]):
    """스택 구현 클래스 - LIFO (Last In, First Out)"""
    
    def __init__(self):
        self._data: List[T] = []
    
    def push(self, item: T) -> None:
        """스택에 요소 추가 - O(1)"""
        self._data.append(item)
    
    def pop(self) -> T:
        """스택에서 요소 제거 및 반환 - O(1)"""
        if self.is_empty():
            raise IndexError("Pop from empty stack")
        return self._data.pop()
    
    def peek(self) -> T:
        """스택의 최상위 요소 확인 (제거하지 않음) - O(1)"""
        if self.is_empty():
            raise IndexError("Peek from empty stack")
        return self._data[-1]
    
    def is_empty(self) -> bool:
        """스택이 비어있는지 확인 - O(1)"""
        return len(self._data) == 0
    
    def size(self) -> int:
        """스택의 크기 반환 - O(1)"""
        return len(self._data)
    
    def __str__(self) -> str:
        """문자열 표현"""
        return f"Stack({self._data})"


class Queue(Generic[T]):
    """큐 구현 클래스 - FIFO (First In, First Out)"""
    
    def __init__(self):
        self._data: deque[T] = deque()
    
    def enqueue(self, item: T) -> None:
        """큐에 요소 추가 - O(1)"""
        self._data.append(item)
    
    def dequeue(self) -> T:
        """큐에서 요소 제거 및 반환 - O(1)"""
        if self.is_empty():
            raise IndexError("Dequeue from empty queue")
        return self._data.popleft()
    
    def front(self) -> T:
        """큐의 첫 번째 요소 확인 (제거하지 않음) - O(1)"""
        if self.is_empty():
            raise IndexError("Front of empty queue")
        return self._data[0]
    
    def is_empty(self) -> bool:
        """큐가 비어있는지 확인 - O(1)"""
        return len(self._data) == 0
    
    def size(self) -> int:
        """큐의 크기 반환 - O(1)"""
        return len(self._data)
    
    def __str__(self) -> str:
        """문자열 표현"""
        return f"Queue({list(self._data)})"


class CircularQueue(Generic[T]):
    """순환 큐 구현 클래스"""
    
    def __init__(self, capacity: int):
        self._capacity = capacity
        self._data: List[Optional[T]] = [None] * capacity
        self._front = 0
        self._rear = 0
        self._size = 0
    
    def enqueue(self, item: T) -> bool:
        """큐에 요소 추가 - O(1)"""
        if self.is_full():
            return False
        
        self._data[self._rear] = item
        self._rear = (self._rear + 1) % self._capacity
        self._size += 1
        return True
    
    def dequeue(self) -> Optional[T]:
        """큐에서 요소 제거 및 반환 - O(1)"""
        if self.is_empty():
            return None
        
        item = self._data[self._front]
        self._data[self._front] = None  # 메모리 정리
        self._front = (self._front + 1) % self._capacity
        self._size -= 1
        return item
    
    def front(self) -> Optional[T]:
        """큐의 첫 번째 요소 확인"""
        if self.is_empty():
            return None
        return self._data[self._front]
    
    def is_empty(self) -> bool:
        """큐가 비어있는지 확인"""
        return self._size == 0
    
    def is_full(self) -> bool:
        """큐가 가득 찼는지 확인"""
        return self._size == self._capacity
    
    def size(self) -> int:
        """큐의 현재 크기"""
        return self._size
    
    def __str__(self) -> str:
        """문자열 표현"""
        if self.is_empty():
            return "CircularQueue([])"
        
        items = []
        current = self._front
        for _ in range(self._size):
            items.append(self._data[current])
            current = (current + 1) % self._capacity
        
        return f"CircularQueue({items})"


class StackQueueAnalyzer:
    """스택과 큐 분석 클래스"""
    
    def __init__(self):
        self.examples_run = []
    
    def stack_concept_demo(self):
        """스택 기본 개념 시연"""
        print("=== 스택 (Stack) - LIFO 원리 ===")
        print()
        print("📚 스택의 특징:")
        print("- LIFO: Last In, First Out (후입선출)")
        print("- 한쪽 끝에서만 삽입/삭제 가능")
        print("- 주요 연산: push(), pop(), peek()")
        print("- 실생활 예: 책 더미, 접시 더미, 함수 호출 스택")
        print()
        
        # 스택 사용 예시
        stack = Stack[int]()
        
        print("🔄 스택 연산 시연:")
        operations = [
            ("push", 10), ("push", 20), ("push", 30),
            ("peek", None), ("pop", None), ("peek", None),
            ("push", 40), ("pop", None), ("pop", None)
        ]
        
        for operation, value in operations:
            if operation == "push":
                stack.push(value)
                print(f"push({value:2d}):  {stack}")
            elif operation == "pop":
                if not stack.is_empty():
                    popped = stack.pop()
                    print(f"pop() → {popped:2d}: {stack}")
                else:
                    print("pop() → 스택이 비어있음")
            elif operation == "peek":
                if not stack.is_empty():
                    top = stack.peek()
                    print(f"peek() → {top:2d}: {stack}")
                else:
                    print("peek() → 스택이 비어있음")
        
        print()
        self.examples_run.append("stack_concept_demo")
    
    def queue_concept_demo(self):
        """큐 기본 개념 시연"""
        print("=== 큐 (Queue) - FIFO 원리 ===")
        print()
        print("🚶 큐의 특징:")
        print("- FIFO: First In, First Out (선입선출)")
        print("- 한쪽 끝에서 삽입, 다른 끝에서 삭제")
        print("- 주요 연산: enqueue(), dequeue(), front()")
        print("- 실생활 예: 대기줄, 프린터 작업 큐, BFS")
        print()
        
        # 큐 사용 예시
        queue = Queue[str]()
        
        print("🔄 큐 연산 시연:")
        operations = [
            ("enqueue", "A"), ("enqueue", "B"), ("enqueue", "C"),
            ("front", None), ("dequeue", None), ("front", None),
            ("enqueue", "D"), ("dequeue", None), ("dequeue", None)
        ]
        
        for operation, value in operations:
            if operation == "enqueue":
                queue.enqueue(value)
                print(f"enqueue('{value}'):  {queue}")
            elif operation == "dequeue":
                if not queue.is_empty():
                    dequeued = queue.dequeue()
                    print(f"dequeue() → '{dequeued}': {queue}")
                else:
                    print("dequeue() → 큐가 비어있음")
            elif operation == "front":
                if not queue.is_empty():
                    front_item = queue.front()
                    print(f"front() → '{front_item}': {queue}")
                else:
                    print("front() → 큐가 비어있음")
        
        print()
        self.examples_run.append("queue_concept_demo")
    
    def circular_queue_demo(self):
        """순환 큐 시연"""
        print("=== 순환 큐 (Circular Queue) ===")
        print()
        print("🔄 순환 큐의 특징:")
        print("- 고정된 크기의 배열 사용")
        print("- 메모리 효율성 극대화")
        print("- 포인터가 배열의 끝에서 처음으로 순환")
        print("- 버퍼 시스템에 주로 사용")
        print()
        
        # 순환 큐 사용 예시
        cqueue = CircularQueue[int](5)  # 용량 5인 순환 큐
        
        print(f"초기 상태: {cqueue} (용량: 5)")
        
        # 큐를 가득 채우기
        print("\n📥 큐 채우기:")
        for i in range(1, 6):
            success = cqueue.enqueue(i * 10)
            print(f"enqueue({i*10:2d}): {cqueue} (성공: {success})")
        
        # 추가 시도 (실패)
        success = cqueue.enqueue(60)
        print(f"enqueue(60): {cqueue} (성공: {success}) ← 큐가 가득참")
        
        # 일부 제거
        print(f"\n📤 큐에서 제거:")
        for _ in range(2):
            item = cqueue.dequeue()
            print(f"dequeue() → {item}: {cqueue}")
        
        # 다시 추가 (순환 동작 확인)
        print(f"\n🔄 순환 동작 확인:")
        for value in [60, 70]:
            success = cqueue.enqueue(value)
            print(f"enqueue({value:2d}): {cqueue} (성공: {success})")
        
        print()
        self.examples_run.append("circular_queue_demo")
    
    def performance_comparison(self):
        """스택과 큐 성능 비교"""
        print("=== 성능 비교 ===")
        
        # 다양한 구현 방식 비교
        implementations = {
            "Stack (list)": lambda: Stack[int](),
            "Queue (deque)": lambda: Queue[int](),
            "Queue (list)": lambda: [],  # 비효율적인 구현
        }
        
        sizes = [1000, 10000, 100000]
        
        for size in sizes:
            print(f"\n📊 크기: {size:,}")
            
            # 스택 성능 (list 기반)
            stack = Stack[int]()
            start = time.time()
            for i in range(size):
                stack.push(i)
            for _ in range(size):
                stack.pop()
            stack_time = time.time() - start
            print(f"  Stack (push/pop):  {stack_time * 1000:.2f} ms")
            
            # 큐 성능 (deque 기반)
            queue = Queue[int]()
            start = time.time()
            for i in range(size):
                queue.enqueue(i)
            for _ in range(size):
                queue.dequeue()
            queue_time = time.time() - start
            print(f"  Queue (deque):     {queue_time * 1000:.2f} ms")
            
            # 비효율적인 큐 (list 기반)
            inefficient_queue = []
            start = time.time()
            for i in range(min(1000, size)):  # 큰 크기는 너무 느려서 제한
                inefficient_queue.append(i)
            for _ in range(min(1000, size)):
                if inefficient_queue:
                    inefficient_queue.pop(0)  # O(n) 연산!
            inefficient_time = time.time() - start
            print(f"  Queue (list.pop(0)): {inefficient_time * 1000:.2f} ms (크기 제한)")
        
        print()
        print("📈 성능 분석:")
        print("- Stack: 모든 연산이 O(1)")
        print("- Queue (deque): 모든 연산이 O(1)")
        print("- Queue (list.pop(0)): dequeue가 O(n) - 매우 비효율적!")
        print()
        
        self.examples_run.append("performance_comparison")
    
    def practical_problems(self):
        """실제 문제 해결 예시"""
        print("=== 실제 문제 해결 예시 ===")
        
        # 문제 1: 괄호 균형 검사
        print("문제 1: 괄호 균형 검사")
        test_strings = [
            "()",
            "()[]{}",
            "([{}])",
            "([)]",
            "(((",
            "))",
            ""
        ]
        
        for test in test_strings:
            result = self.is_balanced_parentheses(test)
            print(f"  '{test}' → {'균형' if result else '불균형'}")
        print()
        
        # 문제 2: 후위 표기법 계산
        print("문제 2: 후위 표기법 계산")
        postfix_expressions = [
            "3 4 +",           # 3 + 4 = 7
            "3 4 + 2 *",       # (3 + 4) * 2 = 14
            "3 4 2 * +",       # 3 + (4 * 2) = 11
            "15 7 1 1 + - / 3 * 2 1 1 + + -"  # 복잡한 계산
        ]
        
        for expr in postfix_expressions:
            result = self.evaluate_postfix(expr)
            print(f"  '{expr}' = {result}")
        print()
        
        # 문제 3: 문자열 뒤집기 (스택 사용)
        print("문제 3: 문자열 뒤집기")
        text = "Hello World"
        reversed_text = self.reverse_string_with_stack(text)
        print(f"  원본: '{text}'")
        print(f"  뒤집기: '{reversed_text}'")
        print()
        
        # 문제 4: 슬라이딩 윈도우 최댓값 (덱 사용)
        print("문제 4: 슬라이딩 윈도우 최댓값")
        arr = [1, 3, -1, -3, 5, 3, 6, 7]
        k = 3
        max_values = self.sliding_window_maximum(arr, k)
        print(f"  배열: {arr}")
        print(f"  윈도우 크기: {k}")
        print(f"  각 윈도우의 최댓값: {max_values}")
        print()
        
        self.examples_run.append("practical_problems")
    
    def is_balanced_parentheses(self, s: str) -> bool:
        """괄호 균형 검사 - O(n)"""
        stack = Stack[str]()
        pairs = {'(': ')', '[': ']', '{': '}'}
        
        for char in s:
            if char in pairs:  # 열린 괄호
                stack.push(char)
            elif char in pairs.values():  # 닫힌 괄호
                if stack.is_empty():
                    return False
                if pairs[stack.pop()] != char:
                    return False
        
        return stack.is_empty()
    
    def evaluate_postfix(self, expression: str) -> float:
        """후위 표기법 계산 - O(n)"""
        stack = Stack[float]()
        tokens = expression.split()
        
        for token in tokens:
            if token in ['+', '-', '*', '/']:
                # 연산자: 스택에서 두 개의 피연산자 꺼내기
                if stack.size() < 2:
                    raise ValueError("Invalid expression")
                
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
                        raise ValueError("Division by zero")
                    result = a / b
                
                stack.push(result)
            else:
                # 피연산자: 스택에 추가
                stack.push(float(token))
        
        if stack.size() != 1:
            raise ValueError("Invalid expression")
        
        return stack.pop()
    
    def reverse_string_with_stack(self, s: str) -> str:
        """스택을 사용한 문자열 뒤집기 - O(n)"""
        stack = Stack[str]()
        
        # 모든 문자를 스택에 추가
        for char in s:
            stack.push(char)
        
        # 스택에서 문자를 꺼내어 결과 구성
        result = ""
        while not stack.is_empty():
            result += stack.pop()
        
        return result
    
    def sliding_window_maximum(self, arr: List[int], k: int) -> List[int]:
        """슬라이딩 윈도우 최댓값 - 덱 사용 O(n)"""
        from collections import deque
        
        if not arr or k <= 0 or k > len(arr):
            return []
        
        dq = deque()  # 인덱스를 저장하는 덱
        result = []
        
        for i in range(len(arr)):
            # 윈도우 범위를 벗어난 인덱스 제거
            while dq and dq[0] <= i - k:
                dq.popleft()
            
            # 현재 원소보다 작은 원소들의 인덱스 제거
            while dq and arr[dq[-1]] < arr[i]:
                dq.pop()
            
            dq.append(i)
            
            # 윈도우가 완성되면 최댓값 추가
            if i >= k - 1:
                result.append(arr[dq[0]])
        
        return result
    
    def deque_operations_demo(self):
        """덱(Deque) 연산 시연"""
        print("=== 덱 (Deque) - 양방향 큐 ===")
        print()
        print("↔️ 덱의 특징:")
        print("- Double-Ended Queue의 줄임말")
        print("- 양쪽 끝에서 삽입/삭제 가능")
        print("- 스택과 큐의 기능을 모두 제공")
        print("- Python의 collections.deque 모듈")
        print()
        
        # 덱 사용 예시
        d = deque()
        
        operations = [
            ("append", "A"), ("appendleft", "B"), ("append", "C"),
            ("appendleft", "D"), ("pop", None), ("popleft", None),
            ("append", "E"), ("rotate", 2), ("rotate", -1)
        ]
        
        print("🔄 덱 연산 시연:")
        for operation, value in operations:
            if operation == "append":
                d.append(value)
                print(f"append('{value}'):      {list(d)}")
            elif operation == "appendleft":
                d.appendleft(value)
                print(f"appendleft('{value}'):  {list(d)}")
            elif operation == "pop":
                if d:
                    popped = d.pop()
                    print(f"pop() → '{popped}':     {list(d)}")
            elif operation == "popleft":
                if d:
                    popped = d.popleft()
                    print(f"popleft() → '{popped}': {list(d)}")
            elif operation == "rotate":
                d.rotate(value)
                print(f"rotate({value}):       {list(d)}")
        
        print()
        print("📊 덱의 시간복잡도:")
        print("- 양쪽 끝 삽입/삭제: O(1)")
        print("- 중간 접근/삽입/삭제: O(n)")
        print("- 회전 연산: O(k)")
        print()
        
        self.examples_run.append("deque_operations_demo")
    
    def run_all_examples(self):
        """모든 예시 실행"""
        print("🔨 데이터 구조와 알고리즘 2단계: 기초 - 스택과 큐")
        print("=" * 60)
        
        self.stack_concept_demo()
        self.queue_concept_demo()
        self.circular_queue_demo()
        self.deque_operations_demo()
        self.performance_comparison()
        self.practical_problems()
        
        print("=" * 60)
        print(f"완료된 예시들: {', '.join(self.examples_run)}")
        print("🎉 스택과 큐 학습을 완료했습니다!")
        print()
        print("🚀 다음 학습 내용:")
        print("- 연결 리스트 (Linked List)")
        print("- 기본 정렬 알고리즘")


def memory_usage_comparison():
    """메모리 사용량 비교"""
    print("\n=== 메모리 사용량 비교 ===")
    
    import sys
    
    # 다양한 구현의 메모리 사용량
    implementations = [
        ("빈 list", []),
        ("빈 deque", deque()),
        ("1000개 list", list(range(1000))),
        ("1000개 deque", deque(range(1000))),
    ]
    
    for name, obj in implementations:
        memory = sys.getsizeof(obj)
        print(f"  {name:15}: {memory:,} bytes")


if __name__ == "__main__":
    # 메인 실행부
    analyzer = StackQueueAnalyzer()
    analyzer.run_all_examples()
    
    # 메모리 사용량 비교
    memory_usage_comparison()
    
    print("\n🎯 실습 과제:")
    print("1. 우선순위 큐 구현")
    print("2. 스택을 이용한 중위 표기법 → 후위 표기법 변환")
    print("3. 큐를 이용한 BFS 구현")
    print("4. 스택을 이용한 함수 호출 스택 시뮬레이터")