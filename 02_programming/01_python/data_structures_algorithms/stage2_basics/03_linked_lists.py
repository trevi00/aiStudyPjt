"""
데이터 구조와 알고리즘 2단계: 기초 (Basics)
Week 1-2 - 기본 자료구조: 연결 리스트

학습 목표:
1. 연결 리스트의 구조와 원리 이해
2. 단일/이중/순환 연결 리스트 구현
3. 배열 vs 연결 리스트 비교
4. 연결 리스트를 활용한 실제 문제 해결
"""

import time
from typing import Any, Optional, Generic, TypeVar, Iterator

T = TypeVar('T')


class ListNode(Generic[T]):
    """단일 연결 리스트 노드"""
    
    def __init__(self, data: T, next_node: Optional['ListNode[T]'] = None):
        self.data: T = data
        self.next: Optional['ListNode[T]'] = next_node
    
    def __str__(self) -> str:
        return str(self.data)


class SinglyLinkedList(Generic[T]):
    """단일 연결 리스트 구현"""
    
    def __init__(self):
        self._head: Optional[ListNode[T]] = None
        self._size: int = 0
    
    def append(self, data: T) -> None:
        """리스트 끝에 노드 추가 - O(n)"""
        new_node = ListNode(data)
        
        if not self._head:
            self._head = new_node
        else:
            current = self._head
            while current.next:
                current = current.next
            current.next = new_node
        
        self._size += 1
    
    def prepend(self, data: T) -> None:
        """리스트 앞에 노드 추가 - O(1)"""
        new_node = ListNode(data, self._head)
        self._head = new_node
        self._size += 1
    
    def insert(self, index: int, data: T) -> None:
        """특정 위치에 노드 삽입 - O(n)"""
        if index < 0 or index > self._size:
            raise IndexError("Index out of range")
        
        if index == 0:
            self.prepend(data)
            return
        
        new_node = ListNode(data)
        current = self._head
        
        for _ in range(index - 1):
            current = current.next
        
        new_node.next = current.next
        current.next = new_node
        self._size += 1
    
    def delete(self, data: T) -> bool:
        """값으로 노드 삭제 - O(n)"""
        if not self._head:
            return False
        
        if self._head.data == data:
            self._head = self._head.next
            self._size -= 1
            return True
        
        current = self._head
        while current.next and current.next.data != data:
            current = current.next
        
        if current.next:
            current.next = current.next.next
            self._size -= 1
            return True
        
        return False
    
    def delete_at(self, index: int) -> T:
        """인덱스로 노드 삭제 - O(n)"""
        if index < 0 or index >= self._size:
            raise IndexError("Index out of range")
        
        if index == 0:
            data = self._head.data
            self._head = self._head.next
            self._size -= 1
            return data
        
        current = self._head
        for _ in range(index - 1):
            current = current.next
        
        data = current.next.data
        current.next = current.next.next
        self._size -= 1
        return data
    
    def find(self, data: T) -> int:
        """값으로 인덱스 찾기 - O(n)"""
        current = self._head
        index = 0
        
        while current:
            if current.data == data:
                return index
            current = current.next
            index += 1
        
        return -1
    
    def get(self, index: int) -> T:
        """인덱스로 값 접근 - O(n)"""
        if index < 0 or index >= self._size:
            raise IndexError("Index out of range")
        
        current = self._head
        for _ in range(index):
            current = current.next
        
        return current.data
    
    def size(self) -> int:
        """리스트 크기 반환 - O(1)"""
        return self._size
    
    def is_empty(self) -> bool:
        """리스트가 비어있는지 확인 - O(1)"""
        return self._head is None
    
    def reverse(self) -> None:
        """리스트 뒤집기 - O(n)"""
        prev = None
        current = self._head
        
        while current:
            next_node = current.next
            current.next = prev
            prev = current
            current = next_node
        
        self._head = prev
    
    def __iter__(self) -> Iterator[T]:
        """반복자 지원"""
        current = self._head
        while current:
            yield current.data
            current = current.next
    
    def __str__(self) -> str:
        """문자열 표현"""
        elements = list(self)
        return f"SinglyLinkedList({elements})"
    
    def __len__(self) -> int:
        """len() 함수 지원"""
        return self._size


class DoublyListNode(Generic[T]):
    """이중 연결 리스트 노드"""
    
    def __init__(self, data: T,
                 prev_node: Optional['DoublyListNode[T]'] = None,
                 next_node: Optional['DoublyListNode[T]'] = None):
        self.data: T = data
        self.prev: Optional['DoublyListNode[T]'] = prev_node
        self.next: Optional['DoublyListNode[T]'] = next_node


class DoublyLinkedList(Generic[T]):
    """이중 연결 리스트 구현"""
    
    def __init__(self):
        self._head: Optional[DoublyListNode[T]] = None
        self._tail: Optional[DoublyListNode[T]] = None
        self._size: int = 0
    
    def append(self, data: T) -> None:
        """리스트 끝에 노드 추가 - O(1)"""
        new_node = DoublyListNode(data)
        
        if not self._head:
            self._head = self._tail = new_node
        else:
            new_node.prev = self._tail
            self._tail.next = new_node
            self._tail = new_node
        
        self._size += 1
    
    def prepend(self, data: T) -> None:
        """리스트 앞에 노드 추가 - O(1)"""
        new_node = DoublyListNode(data)
        
        if not self._head:
            self._head = self._tail = new_node
        else:
            new_node.next = self._head
            self._head.prev = new_node
            self._head = new_node
        
        self._size += 1
    
    def delete(self, data: T) -> bool:
        """값으로 노드 삭제 - O(n)"""
        current = self._head
        
        while current:
            if current.data == data:
                if current.prev:
                    current.prev.next = current.next
                else:
                    self._head = current.next
                
                if current.next:
                    current.next.prev = current.prev
                else:
                    self._tail = current.prev
                
                self._size -= 1
                return True
            
            current = current.next
        
        return False
    
    def reverse(self) -> None:
        """리스트 뒤집기 - O(n)"""
        current = self._head
        
        while current:
            # prev와 next를 교환
            current.prev, current.next = current.next, current.prev
            current = current.prev  # 원래 next였던 노드로 이동
        
        # head와 tail 교환
        self._head, self._tail = self._tail, self._head
    
    def __iter__(self) -> Iterator[T]:
        """정방향 반복자"""
        current = self._head
        while current:
            yield current.data
            current = current.next
    
    def reverse_iter(self) -> Iterator[T]:
        """역방향 반복자"""
        current = self._tail
        while current:
            yield current.data
            current = current.prev
    
    def __str__(self) -> str:
        """문자열 표현"""
        elements = list(self)
        return f"DoublyLinkedList({elements})"
    
    def __len__(self) -> int:
        return self._size


class CircularLinkedList(Generic[T]):
    """순환 연결 리스트 구현"""
    
    def __init__(self):
        self._head: Optional[ListNode[T]] = None
        self._size: int = 0
    
    def append(self, data: T) -> None:
        """노드 추가 - O(n)"""
        new_node = ListNode(data)
        
        if not self._head:
            self._head = new_node
            new_node.next = new_node  # 자기 자신을 가리킴
        else:
            current = self._head
            while current.next != self._head:
                current = current.next
            
            current.next = new_node
            new_node.next = self._head
        
        self._size += 1
    
    def delete(self, data: T) -> bool:
        """값으로 노드 삭제 - O(n)"""
        if not self._head:
            return False
        
        # 노드가 하나뿐인 경우
        if self._size == 1 and self._head.data == data:
            self._head = None
            self._size -= 1
            return True
        
        # 첫 번째 노드가 삭제 대상인 경우
        if self._head.data == data:
            # 마지막 노드 찾기
            current = self._head
            while current.next != self._head:
                current = current.next
            
            current.next = self._head.next
            self._head = self._head.next
            self._size -= 1
            return True
        
        # 나머지 노드들 검사
        current = self._head
        while current.next != self._head:
            if current.next.data == data:
                current.next = current.next.next
                self._size -= 1
                return True
            current = current.next
        
        return False
    
    def __iter__(self) -> Iterator[T]:
        """반복자 (무한 루프 방지)"""
        if not self._head:
            return
        
        current = self._head
        count = 0
        while count < self._size:
            yield current.data
            current = current.next
            count += 1
    
    def __str__(self) -> str:
        elements = list(self)
        return f"CircularLinkedList({elements})"
    
    def __len__(self) -> int:
        return self._size


class LinkedListAnalyzer:
    """연결 리스트 분석 클래스"""
    
    def __init__(self):
        self.examples_run = []
    
    def concept_demo(self):
        """연결 리스트 기본 개념"""
        print("=== 연결 리스트 (Linked List) 개념 ===")
        print()
        print("🔗 연결 리스트의 특징:")
        print("- 노드들이 포인터로 연결된 선형 자료구조")
        print("- 각 노드는 데이터와 다음 노드의 참조를 포함")
        print("- 동적 크기: 런타임에 크기 변경 가능")
        print("- 메모리 효율성: 필요한 만큼만 할당")
        print()
        
        print("📊 배열 vs 연결 리스트:")
        comparison = [
            ("특성", "배열", "연결 리스트"),
            ("메모리 할당", "연속적", "비연속적"),
            ("크기", "고정/동적", "동적"),
            ("접근 시간", "O(1)", "O(n)"),
            ("삽입/삭제", "O(n)", "O(1)*"),
            ("메모리 오버헤드", "낮음", "높음"),
            ("캐시 효율성", "높음", "낮음")
        ]
        
        for row in comparison:
            print(f"{row[0]:12} | {row[1]:12} | {row[2]:12}")
        
        print("* 노드 위치를 알고 있을 때")
        print()
        
        self.examples_run.append("concept_demo")
    
    def singly_linked_list_demo(self):
        """단일 연결 리스트 시연"""
        print("=== 단일 연결 리스트 시연 ===")
        
        sll = SinglyLinkedList[int]()
        
        print("📝 기본 연산 시연:")
        
        # 요소 추가
        operations = [
            ("append", 10), ("append", 20), ("prepend", 5),
            ("insert", (1, 15)), ("append", 30)
        ]
        
        for operation, value in operations:
            if operation == "append":
                sll.append(value)
                print(f"append({value}):     {sll}")
            elif operation == "prepend":
                sll.prepend(value)
                print(f"prepend({value}):    {sll}")
            elif operation == "insert":
                index, data = value
                sll.insert(index, data)
                print(f"insert({index}, {data}): {sll}")
        
        print(f"\n현재 리스트: {sll}")
        print(f"크기: {len(sll)}")
        
        # 검색 연산
        print(f"\n🔍 검색 연산:")
        search_values = [15, 25]
        for value in search_values:
            index = sll.find(value)
            if index != -1:
                print(f"find({value}) → 인덱스 {index}")
            else:
                print(f"find({value}) → 없음")
        
        # 접근 연산
        print(f"\n📋 접근 연산:")
        for i in range(len(sll)):
            print(f"get({i}) → {sll.get(i)}")
        
        # 삭제 연산
        print(f"\n🗑️ 삭제 연산:")
        print(f"삭제 전: {sll}")
        sll.delete(15)
        print(f"delete(15): {sll}")
        deleted = sll.delete_at(0)
        print(f"delete_at(0) → {deleted}: {sll}")
        
        # 리스트 뒤집기
        print(f"\n🔄 리스트 뒤집기:")
        print(f"뒤집기 전: {sll}")
        sll.reverse()
        print(f"뒤집기 후: {sll}")
        
        print()
        self.examples_run.append("singly_linked_list_demo")
    
    def doubly_linked_list_demo(self):
        """이중 연결 리스트 시연"""
        print("=== 이중 연결 리스트 시연 ===")
        
        dll = DoublyLinkedList[str]()
        
        print("↔️ 이중 연결 리스트의 장점:")
        print("- 양방향 탐색 가능")
        print("- 뒤에서부터 추가/삭제 O(1)")
        print("- 노드 삭제 시 이전 노드 찾기 불필요")
        print()
        
        # 요소 추가
        elements = ["A", "B", "C", "D"]
        
        for elem in elements[:2]:
            dll.append(elem)
            print(f"append('{elem}'): {dll}")
        
        for elem in reversed(elements[2:]):
            dll.prepend(elem)
            print(f"prepend('{elem}'): {dll}")
        
        print(f"\n현재 리스트: {dll}")
        
        # 정방향/역방향 순회
        print(f"\n🔄 순회 방식:")
        print(f"정방향: {list(dll)}")
        print(f"역방향: {list(dll.reverse_iter())}")
        
        # 삭제 연산
        print(f"\n🗑️ 삭제 연산:")
        dll.delete("B")
        print(f"delete('B'): {dll}")
        
        # 리스트 뒤집기
        print(f"\n↩️ 리스트 뒤집기:")
        dll.reverse()
        print(f"reverse(): {dll}")
        
        print()
        self.examples_run.append("doubly_linked_list_demo")
    
    def circular_linked_list_demo(self):
        """순환 연결 리스트 시연"""
        print("=== 순환 연결 리스트 시연 ===")
        
        cll = CircularLinkedList[int]()
        
        print("🔄 순환 연결 리스트의 특징:")
        print("- 마지막 노드가 첫 번째 노드를 가리킴")
        print("- 순환 구조로 인한 특별한 처리 필요")
        print("- 라운드 로빈 스케줄링 등에 활용")
        print()
        
        # 요소 추가
        for i in range(1, 6):
            cll.append(i * 10)
            print(f"append({i*10}): {cll}")
        
        print(f"\n현재 리스트: {cll}")
        
        # 요소 삭제
        print(f"\n🗑️ 삭제 연산:")
        cll.delete(30)
        print(f"delete(30): {cll}")
        
        print()
        self.examples_run.append("circular_linked_list_demo")
    
    def performance_comparison(self):
        """성능 비교"""
        print("=== 성능 비교: 배열 vs 연결 리스트 ===")
        
        sizes = [1000, 5000, 10000]
        
        for size in sizes:
            print(f"\n📊 데이터 크기: {size:,}")
            
            # 리스트 생성 및 데이터 추가
            python_list = []
            linked_list = SinglyLinkedList[int]()
            
            # 파이썬 리스트 - 끝에 추가
            start = time.time()
            for i in range(size):
                python_list.append(i)
            py_append_time = time.time() - start
            
            # 연결 리스트 - 끝에 추가
            start = time.time()
            for i in range(size):
                linked_list.append(i)
            ll_append_time = time.time() - start
            
            print(f"  끝에 추가 - 파이썬 리스트: {py_append_time * 1000:.2f} ms")
            print(f"  끝에 추가 - 연결 리스트:   {ll_append_time * 1000:.2f} ms")
            
            # 앞에 추가 비교 (작은 크기로 테스트)
            if size <= 1000:
                small_py_list = []
                small_ll = SinglyLinkedList[int]()
                
                # 파이썬 리스트 - 앞에 추가 (비효율적)
                start = time.time()
                for i in range(size):
                    small_py_list.insert(0, i)
                py_prepend_time = time.time() - start
                
                # 연결 리스트 - 앞에 추가
                start = time.time()
                for i in range(size):
                    small_ll.prepend(i)
                ll_prepend_time = time.time() - start
                
                print(f"  앞에 추가 - 파이썬 리스트: {py_prepend_time * 1000:.2f} ms")
                print(f"  앞에 추가 - 연결 리스트:   {ll_prepend_time * 1000:.2f} ms")
            
            # 접근 시간 비교
            target_index = size // 2
            
            # 파이썬 리스트 - 인덱스 접근
            start = time.time()
            for _ in range(100):
                _ = python_list[target_index]
            py_access_time = time.time() - start
            
            # 연결 리스트 - 순차 접근
            start = time.time()
            for _ in range(100):
                _ = linked_list.get(target_index)
            ll_access_time = time.time() - start
            
            print(f"  접근(100회) - 파이썬 리스트: {py_access_time * 1000:.2f} ms")
            print(f"  접근(100회) - 연결 리스트:   {ll_access_time * 1000:.2f} ms")
        
        print()
        self.examples_run.append("performance_comparison")
    
    def practical_problems(self):
        """실제 문제 해결"""
        print("=== 실제 문제 해결 ===")
        
        # 문제 1: 연결 리스트 중간값 찾기 (Floyd's Algorithm)
        print("문제 1: 연결 리스트의 중간 노드 찾기")
        sll = SinglyLinkedList[int]()
        for i in range(1, 8):
            sll.append(i)
        
        print(f"리스트: {sll}")
        middle = self.find_middle_node(sll)
        print(f"중간 노드: {middle}")
        print()
        
        # 문제 2: 연결 리스트 사이클 검출
        print("문제 2: 연결 리스트 사이클 검출")
        cyclic_list = self.create_cyclic_list()
        has_cycle = self.has_cycle(cyclic_list)
        print(f"사이클 존재: {has_cycle}")
        print()
        
        # 문제 3: 두 정렬된 연결 리스트 병합
        print("문제 3: 두 정렬된 연결 리스트 병합")
        list1 = SinglyLinkedList[int]()
        list2 = SinglyLinkedList[int]()
        
        for val in [1, 3, 5]:
            list1.append(val)
        for val in [2, 4, 6]:
            list2.append(val)
        
        print(f"리스트1: {list1}")
        print(f"리스트2: {list2}")
        
        merged = self.merge_sorted_lists(list1, list2)
        print(f"병합결과: {merged}")
        print()
        
        # 문제 4: 연결 리스트 뒤집기 (재귀적)
        print("문제 4: 연결 리스트 뒤집기 (재귀)")
        original = SinglyLinkedList[int]()
        for i in range(1, 6):
            original.append(i)
        
        print(f"원본: {original}")
        reversed_list = self.reverse_recursive(original)
        print(f"뒤집기: {reversed_list}")
        print()
        
        self.examples_run.append("practical_problems")
    
    def find_middle_node(self, linked_list: SinglyLinkedList[T]) -> Optional[T]:
        """Floyd's 두 포인터 기법으로 중간 노드 찾기"""
        if linked_list.is_empty():
            return None
        
        slow = fast = linked_list._head
        
        while fast and fast.next:
            slow = slow.next
            fast = fast.next.next
        
        return slow.data if slow else None
    
    def create_cyclic_list(self) -> ListNode[int]:
        """사이클이 있는 연결 리스트 생성 (테스트용)"""
        # 1 -> 2 -> 3 -> 4 -> 5
        #           ^         |
        #           +---------+
        
        nodes = [ListNode(i) for i in range(1, 6)]
        
        for i in range(4):
            nodes[i].next = nodes[i + 1]
        
        nodes[4].next = nodes[2]  # 사이클 생성
        
        return nodes[0]  # 헤드 반환
    
    def has_cycle(self, head: Optional[ListNode[T]]) -> bool:
        """Floyd's Cycle Detection Algorithm"""
        if not head or not head.next:
            return False
        
        slow = fast = head
        
        while fast and fast.next:
            slow = slow.next
            fast = fast.next.next
            
            if slow == fast:
                return True
        
        return False
    
    def merge_sorted_lists(self, 
                          list1: SinglyLinkedList[T], 
                          list2: SinglyLinkedList[T]) -> SinglyLinkedList[T]:
        """두 정렬된 연결 리스트 병합"""
        result = SinglyLinkedList[T]()
        
        # 임시로 파이썬 리스트로 변환하여 병합
        values1 = list(list1)
        values2 = list(list2)
        
        i = j = 0
        
        while i < len(values1) and j < len(values2):
            if values1[i] <= values2[j]:
                result.append(values1[i])
                i += 1
            else:
                result.append(values2[j])
                j += 1
        
        # 남은 요소들 추가
        while i < len(values1):
            result.append(values1[i])
            i += 1
        
        while j < len(values2):
            result.append(values2[j])
            j += 1
        
        return result
    
    def reverse_recursive(self, linked_list: SinglyLinkedList[T]) -> SinglyLinkedList[T]:
        """재귀적으로 연결 리스트 뒤집기"""
        result = SinglyLinkedList[T]()
        
        def reverse_helper(node: Optional[ListNode[T]]) -> None:
            if not node:
                return
            
            reverse_helper(node.next)
            result.append(node.data)
        
        reverse_helper(linked_list._head)
        return result
    
    def memory_analysis(self):
        """메모리 사용량 분석"""
        print("=== 메모리 사용량 분석 ===")
        
        import sys
        
        # 파이썬 리스트 vs 연결 리스트 메모리 비교
        sizes = [100, 1000, 5000]
        
        for size in sizes:
            # 파이썬 리스트
            py_list = list(range(size))
            py_memory = sys.getsizeof(py_list)
            for item in py_list:
                py_memory += sys.getsizeof(item)
            
            # 연결 리스트 (대략적 계산)
            # 각 노드: 데이터 + next 포인터 + 객체 오버헤드
            node_overhead = sys.getsizeof(ListNode(0))
            ll_memory = size * node_overhead
            
            print(f"크기 {size:4d} - 파이썬 리스트: {py_memory:6,}bytes, "
                  f"연결 리스트: {ll_memory:6,}bytes")
            
            overhead_ratio = (ll_memory / py_memory - 1) * 100
            print(f"           연결 리스트 오버헤드: +{overhead_ratio:.1f}%")
            print()
        
        print("💡 메모리 효율성:")
        print("- 연결 리스트는 포인터와 객체 오버헤드로 인해 더 많은 메모리 사용")
        print("- 하지만 동적 할당으로 필요한 만큼만 사용")
        print("- 배열은 미리 할당된 공간 중 일부가 낭비될 수 있음")
        print()
        
        self.examples_run.append("memory_analysis")
    
    def run_all_examples(self):
        """모든 예시 실행"""
        print("🔗 데이터 구조와 알고리즘 2단계: 기초 - 연결 리스트")
        print("=" * 60)
        
        self.concept_demo()
        self.singly_linked_list_demo()
        self.doubly_linked_list_demo()
        self.circular_linked_list_demo()
        self.performance_comparison()
        self.practical_problems()
        self.memory_analysis()
        
        print("=" * 60)
        print(f"완료된 예시들: {', '.join(self.examples_run)}")
        print("🎉 연결 리스트 학습을 완료했습니다!")
        print()
        print("🚀 다음 학습 내용:")
        print("- 기본 정렬 알고리즘 (버블, 삽입, 선택)")


if __name__ == "__main__":
    # 메인 실행부
    analyzer = LinkedListAnalyzer()
    analyzer.run_all_examples()
    
    print("\n🎯 실습 과제:")
    print("1. LRU 캐시를 이중 연결 리스트로 구현")
    print("2. 연결 리스트를 이용한 다항식 계산기")
    print("3. 연결 리스트 기반 스택/큐 구현")
    print("4. 두 연결 리스트의 교집합 찾기")