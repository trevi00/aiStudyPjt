"""
데이터 구조와 알고리즘 5단계: 확장 (Extension)
Week 1-2 - 고급 자료구조: 균형 트리와 B-트리

학습 목표:
1. 자가 균형 이진 탐색 트리 (AVL, Red-Black)
2. B-트리와 B+트리 구조와 연산
3. 트라이(Trie) 구조와 문자열 처리
4. 실제 데이터베이스와 파일 시스템 응용
"""

import time
from typing import List, Dict, Optional, Any, Tuple
from enum import Enum


class Color(Enum):
    RED = 1
    BLACK = 2


class AVLNode:
    """AVL 트리 노드"""
    
    def __init__(self, data: Any):
        self.data = data
        self.left: Optional['AVLNode'] = None
        self.right: Optional['AVLNode'] = None
        self.height = 1


class AVLTree:
    """AVL 트리 구현 - 자가 균형 이진 탐색 트리"""
    
    def __init__(self):
        self.root: Optional[AVLNode] = None
        self.rotations = 0  # 회전 횟수 추적
    
    def insert(self, data: Any) -> None:
        """데이터 삽입"""
        self.root = self._insert(self.root, data)
    
    def _insert(self, node: Optional[AVLNode], data: Any) -> AVLNode:
        """재귀적 삽입"""
        # 1. 일반적인 BST 삽입
        if not node:
            return AVLNode(data)
        
        if data < node.data:
            node.left = self._insert(node.left, data)
        elif data > node.data:
            node.right = self._insert(node.right, data)
        else:
            return node  # 중복 데이터는 삽입하지 않음
        
        # 2. 높이 업데이트
        node.height = 1 + max(self._get_height(node.left), self._get_height(node.right))
        
        # 3. 균형 인수 계산
        balance = self._get_balance(node)
        
        # 4. 불균형이면 회전으로 균형 맞추기
        
        # Left Left Case
        if balance > 1 and data < node.left.data:
            return self._rotate_right(node)
        
        # Right Right Case
        if balance < -1 and data > node.right.data:
            return self._rotate_left(node)
        
        # Left Right Case
        if balance > 1 and data > node.left.data:
            node.left = self._rotate_left(node.left)
            return self._rotate_right(node)
        
        # Right Left Case
        if balance < -1 and data < node.right.data:
            node.right = self._rotate_right(node.right)
            return self._rotate_left(node)
        
        return node
    
    def delete(self, data: Any) -> None:
        """데이터 삭제"""
        self.root = self._delete(self.root, data)
    
    def _delete(self, node: Optional[AVLNode], data: Any) -> Optional[AVLNode]:
        """재귀적 삭제"""
        if not node:
            return node
        
        # 1. 일반적인 BST 삭제
        if data < node.data:
            node.left = self._delete(node.left, data)
        elif data > node.data:
            node.right = self._delete(node.right, data)
        else:
            # 삭제할 노드 발견
            if not node.left:
                return node.right
            elif not node.right:
                return node.left
            
            # 두 자식을 모두 가진 경우
            temp = self._get_min_value_node(node.right)
            node.data = temp.data
            node.right = self._delete(node.right, temp.data)
        
        # 2. 높이 업데이트
        node.height = 1 + max(self._get_height(node.left), self._get_height(node.right))
        
        # 3. 균형 인수 계산
        balance = self._get_balance(node)
        
        # 4. 불균형이면 회전
        
        # Left Left Case
        if balance > 1 and self._get_balance(node.left) >= 0:
            return self._rotate_right(node)
        
        # Left Right Case
        if balance > 1 and self._get_balance(node.left) < 0:
            node.left = self._rotate_left(node.left)
            return self._rotate_right(node)
        
        # Right Right Case
        if balance < -1 and self._get_balance(node.right) <= 0:
            return self._rotate_left(node)
        
        # Right Left Case
        if balance < -1 and self._get_balance(node.right) > 0:
            node.right = self._rotate_right(node.right)
            return self._rotate_left(node)
        
        return node
    
    def _get_height(self, node: Optional[AVLNode]) -> int:
        """노드 높이 반환"""
        if not node:
            return 0
        return node.height
    
    def _get_balance(self, node: Optional[AVLNode]) -> int:
        """균형 인수 계산"""
        if not node:
            return 0
        return self._get_height(node.left) - self._get_height(node.right)
    
    def _rotate_left(self, z: AVLNode) -> AVLNode:
        """왼쪽 회전"""
        self.rotations += 1
        y = z.right
        T2 = y.left
        
        # 회전 수행
        y.left = z
        z.right = T2
        
        # 높이 업데이트
        z.height = 1 + max(self._get_height(z.left), self._get_height(z.right))
        y.height = 1 + max(self._get_height(y.left), self._get_height(y.right))
        
        return y
    
    def _rotate_right(self, z: AVLNode) -> AVLNode:
        """오른쪽 회전"""
        self.rotations += 1
        y = z.left
        T3 = y.right
        
        # 회전 수행
        y.right = z
        z.left = T3
        
        # 높이 업데이트
        z.height = 1 + max(self._get_height(z.left), self._get_height(z.right))
        y.height = 1 + max(self._get_height(y.left), self._get_height(y.right))
        
        return y
    
    def _get_min_value_node(self, node: AVLNode) -> AVLNode:
        """최솟값 노드 찾기"""
        if not node or not node.left:
            return node
        return self._get_min_value_node(node.left)
    
    def inorder_traversal(self) -> List[Any]:
        """중위 순회"""
        result = []
        self._inorder(self.root, result)
        return result
    
    def _inorder(self, node: Optional[AVLNode], result: List[Any]) -> None:
        """중위 순회 헬퍼"""
        if node:
            self._inorder(node.left, result)
            result.append(node.data)
            self._inorder(node.right, result)
    
    def get_height(self) -> int:
        """트리 높이 반환"""
        return self._get_height(self.root)
    
    def display(self) -> None:
        """트리 시각화"""
        if self.root:
            self._display_helper(self.root, "", True)
    
    def _display_helper(self, node: Optional[AVLNode], prefix: str, is_last: bool) -> None:
        """트리 시각화 헬퍼"""
        if node:
            balance = self._get_balance(node)
            print(f"{prefix}{'└── ' if is_last else '├── '}{node.data} (h:{node.height}, b:{balance})")
            
            children = []
            if node.left:
                children.append((node.left, False))
            if node.right:
                children.append((node.right, True))
            
            for i, (child, is_child_last) in enumerate(children):
                extension = "    " if is_last else "│   "
                self._display_helper(child, prefix + extension, 
                                   is_child_last and i == len(children) - 1)


class RBNode:
    """Red-Black 트리 노드"""
    
    def __init__(self, data: Any, color: Color = Color.RED):
        self.data = data
        self.color = color
        self.left: Optional['RBNode'] = None
        self.right: Optional['RBNode'] = None
        self.parent: Optional['RBNode'] = None


class RedBlackTree:
    """Red-Black 트리 구현"""
    
    def __init__(self):
        self.NIL = RBNode(None, Color.BLACK)  # NIL 노드 (센티넬)
        self.root = self.NIL
        self.rotations = 0
    
    def insert(self, data: Any) -> None:
        """데이터 삽입"""
        node = RBNode(data)
        node.left = self.NIL
        node.right = self.NIL
        
        self._rb_insert(node)
    
    def _rb_insert(self, z: RBNode) -> None:
        """Red-Black 트리 삽입"""
        y = None
        x = self.root
        
        # 1. 일반적인 BST 삽입
        while x != self.NIL:
            y = x
            if z.data < x.data:
                x = x.left
            else:
                x = x.right
        
        z.parent = y
        if y is None:
            self.root = z
        elif z.data < y.data:
            y.left = z
        else:
            y.right = z
        
        z.left = self.NIL
        z.right = self.NIL
        z.color = Color.RED
        
        # 2. Red-Black 속성 복구
        self._rb_insert_fixup(z)
    
    def _rb_insert_fixup(self, z: RBNode) -> None:
        """삽입 후 Red-Black 속성 복구"""
        while z.parent and z.parent.color == Color.RED:
            if z.parent == z.parent.parent.left:
                y = z.parent.parent.right  # 삼촌 노드
                if y.color == Color.RED:
                    # Case 1: 삼촌이 빨강
                    z.parent.color = Color.BLACK
                    y.color = Color.BLACK
                    z.parent.parent.color = Color.RED
                    z = z.parent.parent
                else:
                    if z == z.parent.right:
                        # Case 2: 삼촌이 검정, z는 오른쪽 자식
                        z = z.parent
                        self._left_rotate(z)
                    
                    # Case 3: 삼촌이 검정, z는 왼쪽 자식
                    z.parent.color = Color.BLACK
                    z.parent.parent.color = Color.RED
                    self._right_rotate(z.parent.parent)
            else:
                # 대칭적인 경우
                y = z.parent.parent.left
                if y.color == Color.RED:
                    z.parent.color = Color.BLACK
                    y.color = Color.BLACK
                    z.parent.parent.color = Color.RED
                    z = z.parent.parent
                else:
                    if z == z.parent.left:
                        z = z.parent
                        self._right_rotate(z)
                    
                    z.parent.color = Color.BLACK
                    z.parent.parent.color = Color.RED
                    self._left_rotate(z.parent.parent)
        
        self.root.color = Color.BLACK
    
    def _left_rotate(self, x: RBNode) -> None:
        """왼쪽 회전"""
        self.rotations += 1
        y = x.right
        x.right = y.left
        
        if y.left != self.NIL:
            y.left.parent = x
        
        y.parent = x.parent
        
        if x.parent is None:
            self.root = y
        elif x == x.parent.left:
            x.parent.left = y
        else:
            x.parent.right = y
        
        y.left = x
        x.parent = y
    
    def _right_rotate(self, x: RBNode) -> None:
        """오른쪽 회전"""
        self.rotations += 1
        y = x.left
        x.left = y.right
        
        if y.right != self.NIL:
            y.right.parent = x
        
        y.parent = x.parent
        
        if x.parent is None:
            self.root = y
        elif x == x.parent.right:
            x.parent.right = y
        else:
            x.parent.left = y
        
        y.right = x
        x.parent = y
    
    def inorder_traversal(self) -> List[Any]:
        """중위 순회"""
        result = []
        self._inorder(self.root, result)
        return result
    
    def _inorder(self, node: RBNode, result: List[Any]) -> None:
        """중위 순회 헬퍼"""
        if node != self.NIL:
            self._inorder(node.left, result)
            result.append(node.data)
            self._inorder(node.right, result)
    
    def get_black_height(self) -> int:
        """블랙 높이 계산"""
        return self._black_height(self.root)
    
    def _black_height(self, node: RBNode) -> int:
        """블랙 높이 계산 헬퍼"""
        if node == self.NIL:
            return 1
        
        left_bh = self._black_height(node.left)
        if node.color == Color.BLACK:
            return left_bh + 1
        else:
            return left_bh


class BTreeNode:
    """B-트리 노드"""
    
    def __init__(self, leaf: bool = False):
        self.keys: List[Any] = []
        self.values: List[Any] = []  # 키에 대응하는 값들
        self.children: List['BTreeNode'] = []
        self.leaf = leaf
    
    def __str__(self) -> str:
        return f"Keys: {self.keys}"


class BTree:
    """B-트리 구현"""
    
    def __init__(self, min_degree: int = 3):
        self.min_degree = min_degree  # 최소 차수
        self.root = BTreeNode(leaf=True)
    
    def insert(self, key: Any, value: Any = None) -> None:
        """키-값 쌍 삽입"""
        if len(self.root.keys) == (2 * self.min_degree) - 1:
            # 루트가 가득 찬 경우 분할
            new_root = BTreeNode()
            new_root.children.append(self.root)
            self._split_child(new_root, 0)
            self.root = new_root
        
        self._insert_non_full(self.root, key, value)
    
    def _insert_non_full(self, node: BTreeNode, key: Any, value: Any) -> None:
        """가득 차지 않은 노드에 삽입"""
        i = len(node.keys) - 1
        
        if node.leaf:
            # 리프 노드에 삽입
            node.keys.append(None)
            node.values.append(None)
            
            while i >= 0 and key < node.keys[i]:
                node.keys[i + 1] = node.keys[i]
                node.values[i + 1] = node.values[i]
                i -= 1
            
            node.keys[i + 1] = key
            node.values[i + 1] = value
        else:
            # 적절한 자식으로 이동
            while i >= 0 and key < node.keys[i]:
                i -= 1
            i += 1
            
            # 자식이 가득 찬 경우 분할
            if len(node.children[i].keys) == (2 * self.min_degree) - 1:
                self._split_child(node, i)
                if key > node.keys[i]:
                    i += 1
            
            self._insert_non_full(node.children[i], key, value)
    
    def _split_child(self, parent: BTreeNode, index: int) -> None:
        """자식 노드 분할"""
        min_degree = self.min_degree
        full_child = parent.children[index]
        new_child = BTreeNode(leaf=full_child.leaf)
        
        # 키들을 새 노드로 이동
        new_child.keys = full_child.keys[min_degree:]
        new_child.values = full_child.values[min_degree:]
        full_child.keys = full_child.keys[:min_degree-1]
        full_child.values = full_child.values[:min_degree-1]
        
        # 자식들을 새 노드로 이동 (내부 노드인 경우)
        if not full_child.leaf:
            new_child.children = full_child.children[min_degree:]
            full_child.children = full_child.children[:min_degree]
        
        # 중간 키를 부모로 승격
        median_key = full_child.keys[min_degree-1] if len(full_child.keys) >= min_degree else full_child.keys[-1]
        median_value = full_child.values[min_degree-1] if len(full_child.values) >= min_degree else full_child.values[-1]
        
        parent.keys.insert(index, median_key)
        parent.values.insert(index, median_value)
        parent.children.insert(index + 1, new_child)
    
    def search(self, key: Any) -> Tuple[BTreeNode, int]:
        """키 탐색"""
        return self._search(self.root, key)
    
    def _search(self, node: BTreeNode, key: Any) -> Tuple[Optional[BTreeNode], int]:
        """키 탐색 헬퍼"""
        i = 0
        while i < len(node.keys) and key > node.keys[i]:
            i += 1
        
        if i < len(node.keys) and key == node.keys[i]:
            return node, i
        
        if node.leaf:
            return None, -1
        else:
            return self._search(node.children[i], key)
    
    def display(self) -> None:
        """B-트리 시각화"""
        self._display_helper(self.root, "", True)
    
    def _display_helper(self, node: BTreeNode, prefix: str, is_last: bool) -> None:
        """B-트리 시각화 헬퍼"""
        print(f"{prefix}{'└── ' if is_last else '├── '}{node.keys}")
        
        if not node.leaf:
            for i, child in enumerate(node.children):
                is_child_last = (i == len(node.children) - 1)
                extension = "    " if is_last else "│   "
                self._display_helper(child, prefix + extension, is_child_last)


class TrieNode:
    """트라이 노드"""
    
    def __init__(self):
        self.children: Dict[str, 'TrieNode'] = {}
        self.is_end_word = False
        self.frequency = 0  # 단어 빈도수
        self.value: Any = None  # 연관된 값


class Trie:
    """트라이(Prefix Tree) 구현"""
    
    def __init__(self):
        self.root = TrieNode()
        self.word_count = 0
    
    def insert(self, word: str, value: Any = None) -> None:
        """단어 삽입"""
        node = self.root
        
        for char in word.lower():
            if char not in node.children:
                node.children[char] = TrieNode()
            node = node.children[char]
        
        if not node.is_end_word:
            self.word_count += 1
        
        node.is_end_word = True
        node.frequency += 1
        node.value = value
    
    def search(self, word: str) -> bool:
        """단어 탐색"""
        node = self._get_node(word)
        return node is not None and node.is_end_word
    
    def starts_with(self, prefix: str) -> bool:
        """접두사로 시작하는 단어 존재 확인"""
        return self._get_node(prefix) is not None
    
    def _get_node(self, word: str) -> Optional[TrieNode]:
        """단어에 해당하는 노드 반환"""
        node = self.root
        
        for char in word.lower():
            if char not in node.children:
                return None
            node = node.children[char]
        
        return node
    
    def get_all_words_with_prefix(self, prefix: str) -> List[Tuple[str, int]]:
        """접두사로 시작하는 모든 단어 반환"""
        node = self._get_node(prefix)
        if not node:
            return []
        
        words = []
        self._collect_words(node, prefix.lower(), words)
        return sorted(words, key=lambda x: x[1], reverse=True)  # 빈도수 내림차순
    
    def _collect_words(self, node: TrieNode, prefix: str, words: List[Tuple[str, int]]) -> None:
        """단어들을 재귀적으로 수집"""
        if node.is_end_word:
            words.append((prefix, node.frequency))
        
        for char, child in node.children.items():
            self._collect_words(child, prefix + char, words)
    
    def delete(self, word: str) -> bool:
        """단어 삭제"""
        return self._delete(self.root, word.lower(), 0)
    
    def _delete(self, node: TrieNode, word: str, index: int) -> bool:
        """재귀적 단어 삭제"""
        if index == len(word):
            if not node.is_end_word:
                return False  # 단어가 존재하지 않음
            
            node.is_end_word = False
            node.frequency = 0
            self.word_count -= 1
            
            # 자식이 없으면 노드 삭제 가능
            return len(node.children) == 0
        
        char = word[index]
        if char not in node.children:
            return False
        
        should_delete_child = self._delete(node.children[char], word, index + 1)
        
        if should_delete_child:
            del node.children[char]
            # 현재 노드도 삭제 가능한지 확인
            return not node.is_end_word and len(node.children) == 0
        
        return False
    
    def auto_complete(self, prefix: str, limit: int = 10) -> List[str]:
        """자동완성 제안"""
        suggestions = self.get_all_words_with_prefix(prefix)
        return [word for word, freq in suggestions[:limit]]


class AdvancedTreeAnalyzer:
    """고급 트리 구조 분석 클래스"""
    
    def __init__(self):
        self.examples_run = []
    
    def avl_tree_demo(self):
        """AVL 트리 시연"""
        print("=== AVL 트리 (자가 균형 BST) ===")
        print()
        print("⚖️ AVL 트리 특징:")
        print("- 모든 노드의 좌우 서브트리 높이 차이 ≤ 1")
        print("- 삽입/삭제 시 자동으로 균형 유지")
        print("- 4가지 회전으로 균형 복구 (LL, RR, LR, RL)")
        print("- 탐색/삽입/삭제 모두 O(log n) 보장")
        print()
        
        avl = AVLTree()
        
        # 순차적 데이터 삽입 (불균형을 유발)
        data = [10, 20, 30, 40, 50, 25]
        
        print("🔄 순차 데이터 삽입 과정:")
        for value in data:
            print(f"\n{value} 삽입:")
            avl.insert(value)
            print(f"   트리 높이: {avl.get_height()}")
            print(f"   회전 횟수: {avl.rotations}")
        
        print(f"\n🌳 최종 AVL 트리 구조:")
        avl.display()
        
        print(f"\n📊 AVL 트리 통계:")
        print(f"   트리 높이: {avl.get_height()}")
        print(f"   총 회전 횟수: {avl.rotations}")
        print(f"   중위 순회: {avl.inorder_traversal()}")
        
        # 삭제 연산
        print(f"\n🗑️ 삭제 연산:")
        delete_values = [40, 30]
        for value in delete_values:
            print(f"\n{value} 삭제:")
            avl.delete(value)
            print(f"   트리 높이: {avl.get_height()}")
            print(f"   중위 순회: {avl.inorder_traversal()}")
        
        print()
        self.examples_run.append("avl_tree_demo")
    
    def red_black_tree_demo(self):
        """Red-Black 트리 시연"""
        print("=== Red-Black 트리 ===")
        print()
        print("🔴⚫ Red-Black 트리 특징:")
        print("- 각 노드는 빨강 또는 검정 색상")
        print("- 루트와 NIL 노드는 검정")
        print("- 빨강 노드의 자식은 모두 검정")
        print("- 모든 경로의 검정 노드 수 동일")
        print("- AVL보다 느슨한 균형, 삽입/삭제 더 빠름")
        print()
        
        rb_tree = RedBlackTree()
        
        # 데이터 삽입
        data = [7, 3, 18, 10, 22, 8, 11, 26]
        
        print("🔄 Red-Black 트리 삽입:")
        for value in data:
            rb_tree.insert(value)
            print(f"   {value} 삽입 완료")
        
        print(f"\n📊 Red-Black 트리 통계:")
        print(f"   총 회전 횟수: {rb_tree.rotations}")
        print(f"   블랙 높이: {rb_tree.get_black_height()}")
        print(f"   중위 순회: {rb_tree.inorder_traversal()}")
        
        print()
        self.examples_run.append("red_black_tree_demo")
    
    def b_tree_demo(self):
        """B-트리 시연"""
        print("=== B-트리 (다원 탐색 트리) ===")
        print()
        print("🗄️ B-트리 특징:")
        print("- 각 노드가 여러 개의 키를 저장")
        print("- 디스크 I/O 최소화를 위해 설계")
        print("- 데이터베이스와 파일 시스템에 널리 사용")
        print("- 모든 리프 노드가 같은 레벨")
        print()
        
        # 최소 차수 3인 B-트리 (최대 5개 키)
        btree = BTree(min_degree=3)
        
        print(f"🔢 B-트리 구성 (최소 차수: 3):")
        keys = [10, 20, 5, 6, 12, 30, 7, 17, 15, 18, 8, 16]
        
        for key in keys:
            btree.insert(key, f"값_{key}")
            print(f"   {key} 삽입")
        
        print(f"\n🌳 최종 B-트리 구조:")
        btree.display()
        
        # 탐색 테스트
        print(f"\n🔍 탐색 테스트:")
        search_keys = [15, 25, 6, 100]
        
        for key in search_keys:
            node, index = btree.search(key)
            if node:
                print(f"   {key} 발견: 값 = {node.values[index]}")
            else:
                print(f"   {key} 없음")
        
        print()
        print("💡 B-트리의 장점:")
        print("   - 디스크 블록 크기에 맞춰 노드 크기 조정")
        print("   - 캐시 지역성 향상")
        print("   - 균형 유지로 O(log n) 성능 보장")
        
        print()
        self.examples_run.append("b_tree_demo")
    
    def trie_demo(self):
        """트라이(Trie) 시연"""
        print("=== 트라이 (Prefix Tree) ===")
        print()
        print("📝 트라이 특징:")
        print("- 문자열 집합을 저장하는 트리 구조")
        print("- 공통 접두사를 공유하여 메모리 절약")
        print("- 자동완성, 맞춤법 검사, IP 라우팅 등에 활용")
        print("- 문자열 검색과 접두사 매칭에 최적화")
        print()
        
        trie = Trie()
        
        # 단어 사전 구축
        words = [
            ("apple", "사과"), ("app", "앱"), ("application", "응용프로그램"),
            ("apply", "적용하다"), ("apricot", "살구"), ("banana", "바나나"),
            ("band", "밴드"), ("bandana", "반다나"), ("can", "할 수 있다"),
            ("canada", "캐나다"), ("cancel", "취소"), ("car", "자동차"),
            ("card", "카드"), ("care", "돌보다"), ("careful", "조심스러운")
        ]
        
        print("📚 단어 사전 구축:")
        for word, meaning in words:
            trie.insert(word, meaning)
        
        print(f"   총 단어 수: {trie.word_count}")
        
        # 검색 테스트
        print(f"\n🔍 단어 검색:")
        search_words = ["app", "apple", "application", "apply", "apt"]
        
        for word in search_words:
            found = trie.search(word)
            print(f"   '{word}': {'✓' if found else '✗'}")
        
        # 접두사 검색
        print(f"\n📋 접두사 검색:")
        prefixes = ["app", "ban", "car", "xyz"]
        
        for prefix in prefixes:
            words_with_prefix = trie.get_all_words_with_prefix(prefix)
            print(f"   '{prefix}'로 시작하는 단어들:")
            
            if words_with_prefix:
                for word, freq in words_with_prefix[:5]:  # 상위 5개만
                    node = trie._get_node(word)
                    meaning = node.value if node and node.value else "의미 없음"
                    print(f"     - {word} ({meaning})")
            else:
                print(f"     없음")
        
        # 자동완성
        print(f"\n💡 자동완성 기능:")
        auto_prefixes = ["app", "can", "car"]
        
        for prefix in auto_prefixes:
            suggestions = trie.auto_complete(prefix, limit=3)
            print(f"   '{prefix}' → {suggestions}")
        
        print()
        self.examples_run.append("trie_demo")
    
    def performance_comparison(self):
        """고급 트리 구조 성능 비교"""
        print("=== 고급 트리 구조 성능 비교 ===")
        print()
        
        sizes = [1000, 5000, 10000]
        
        for size in sizes:
            print(f"📊 데이터 크기: {size:,}")
            
            # 테스트 데이터 준비
            import random
            data = list(range(1, size + 1))
            random.shuffle(data)
            
            # AVL 트리
            avl = AVLTree()
            start_time = time.time()
            for value in data:
                avl.insert(value)
            avl_time = time.time() - start_time
            
            # Red-Black 트리
            rb = RedBlackTree()
            start_time = time.time()
            for value in data:
                rb.insert(value)
            rb_time = time.time() - start_time
            
            # 일반 BST (비교용)
            class SimpleBST:
                def __init__(self):
                    self.root = None
                    
                def insert(self, data):
                    if not self.root:
                        self.root = AVLNode(data)
                    else:
                        self._insert_simple(self.root, data)
                
                def _insert_simple(self, node, data):
                    if data < node.data:
                        if not node.left:
                            node.left = AVLNode(data)
                        else:
                            self._insert_simple(node.left, data)
                    else:
                        if not node.right:
                            node.right = AVLNode(data)
                        else:
                            self._insert_simple(node.right, data)
            
            bst = SimpleBST()
            start_time = time.time()
            for value in data:
                bst.insert(value)
            bst_time = time.time() - start_time
            
            print(f"   AVL 트리:      {avl_time*1000:7.2f}ms, 높이: {avl.get_height()}, 회전: {avl.rotations}")
            print(f"   Red-Black:     {rb_time*1000:7.2f}ms, 회전: {rb.rotations}")
            print(f"   일반 BST:      {bst_time*1000:7.2f}ms")
            
            # 탐색 성능 테스트
            search_data = random.sample(data, min(100, size//10))
            
            # AVL 탐색
            start_time = time.time()
            for value in search_data:
                node = avl.root
                while node and node.data != value:
                    if value < node.data:
                        node = node.left
                    else:
                        node = node.right
            avl_search_time = time.time() - start_time
            
            print(f"   AVL 탐색:      {avl_search_time*1000:7.2f}ms (100회)")
            print()
        
        print("🎯 성능 분석 결과:")
        print("   - AVL: 엄격한 균형, 탐색 최적화")
        print("   - Red-Black: 느슨한 균형, 삽입/삭제 빠름")
        print("   - B-트리: 디스크 I/O 최적화")
        print("   - 트라이: 문자열 처리 특화")
        
        print()
        self.examples_run.append("performance_comparison")
    
    def real_world_applications(self):
        """실제 응용 사례"""
        print("=== 고급 트리의 실제 응용 ===")
        print()
        
        applications = [
            ("AVL 트리", [
                "메모리 데이터베이스 인덱스",
                "컴파일러 심볼 테이블",
                "계산 기하학 알고리즘",
                "실시간 시스템 (예측 가능한 성능)"
            ]),
            
            ("Red-Black 트리", [
                "Java TreeMap, C++ map",
                "리눅스 스케줄러 (CFS)",
                "gcc 컴파일러 내부 구조",
                "함수형 언어의 영구 데이터 구조"
            ]),
            
            ("B-트리", [
                "데이터베이스 인덱스 (MySQL, PostgreSQL)",
                "파일 시스템 (NTFS, ext4)",
                "NoSQL 데이터베이스 (MongoDB)",
                "SSD 컨트롤러"
            ]),
            
            ("B+ 트리", [
                "관계형 데이터베이스 클러스터 인덱스",
                "범위 쿼리 최적화",
                "파일 시스템 디렉터리",
                "분산 데이터베이스"
            ]),
            
            ("트라이", [
                "자동완성 시스템",
                "IP 라우팅 테이블",
                "맞춤법 검사기",
                "검색 엔진 쿼리 제안"
            ])
        ]
        
        for tree_type, use_cases in applications:
            print(f"🌳 {tree_type}:")
            for use_case in use_cases:
                print(f"   • {use_case}")
            print()
        
        # 실제 응용 예시: 간단한 데이터베이스 인덱스
        print("🗄️ 실제 응용 예시: 간단한 데이터베이스 인덱스")
        
        class DatabaseIndex:
            def __init__(self):
                self.btree = BTree(min_degree=10)  # 큰 차수로 디스크 I/O 최적화
                self.records = {}
            
            def insert_record(self, id: int, data: dict):
                self.records[id] = data
                self.btree.insert(id, data)
            
            def find_record(self, id: int):
                node, index = self.btree.search(id)
                if node:
                    return node.values[index]
                return None
            
            def range_query(self, start: int, end: int):
                # 간단한 범위 쿼리 구현
                results = []
                for record_id, data in self.records.items():
                    if start <= record_id <= end:
                        results.append(data)
                return sorted(results, key=lambda x: x.get('id', 0))
        
        # 데이터베이스 사용 예시
        db_index = DatabaseIndex()
        
        print("   레코드 삽입:")
        sample_records = [
            (1001, {"name": "Alice", "age": 25, "dept": "Engineering"}),
            (1005, {"name": "Bob", "age": 30, "dept": "Marketing"}),
            (1003, {"name": "Carol", "age": 28, "dept": "Engineering"}),
            (1007, {"name": "David", "age": 35, "dept": "Sales"}),
        ]
        
        for record_id, data in sample_records:
            db_index.insert_record(record_id, data)
            print(f"     ID {record_id}: {data['name']}")
        
        print("\n   레코드 검색:")
        search_id = 1003
        result = db_index.find_record(search_id)
        if result:
            print(f"     ID {search_id}: {result}")
        
        print("\n   범위 쿼리 (1002-1006):")
        range_results = db_index.range_query(1002, 1006)
        for record in range_results:
            print(f"     {record}")
        
        print()
        self.examples_run.append("real_world_applications")
    
    def run_all_examples(self):
        """모든 예시 실행"""
        print("🌳 데이터 구조와 알고리즘 5단계: 확장 - 고급 자료구조")
        print("=" * 65)
        
        self.avl_tree_demo()
        self.red_black_tree_demo()
        self.b_tree_demo()
        self.trie_demo()
        self.performance_comparison()
        self.real_world_applications()
        
        print("=" * 65)
        print(f"완료된 예시들: {', '.join(self.examples_run)}")
        print("🎉 고급 자료구조 학습을 완료했습니다!")
        print()
        print("🌳 학습 요약:")
        print("- AVL 트리: 엄격한 균형, O(log n) 보장")
        print("- Red-Black 트리: 실용적 균형, 라이브러리 활용")
        print("- B-트리: 디스크 최적화, 데이터베이스 핵심")
        print("- 트라이: 문자열 특화, 자동완성 시스템")
        print()
        print("🚀 다음 학습 내용:")
        print("- 문자열 알고리즘 (KMP, Rabin-Karp)")
        print("- 고급 그래프 알고리즘 (최단경로, 네트워크플로우)")


if __name__ == "__main__":
    # 메인 실행부
    analyzer = AdvancedTreeAnalyzer()
    analyzer.run_all_examples()
    
    print("\n🎯 실습 과제:")
    print("1. B+ 트리 구현 (범위 쿼리 최적화)")
    print("2. 압축 트라이 (Patricia Tree) 구현")
    print("3. 스플레이 트리 (Splay Tree) 구현")
    print("4. 세그먼트 트리와 펜윅 트리 구현")