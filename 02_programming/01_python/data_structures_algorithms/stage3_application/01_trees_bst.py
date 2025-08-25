"""
데이터 구조와 알고리즘 3단계: 응용 (Application)
Week 1-3 - 트리 구조와 이진 탐색 트리

학습 목표:
1. 트리의 기본 개념과 용어 이해
2. 이진 트리의 구현과 순회 방법
3. 이진 탐색 트리(BST)의 원리와 구현
4. 트리를 활용한 실제 문제 해결
"""

import time
from typing import Optional, List, Any, Iterator, Tuple
from collections import deque


class TreeNode:
    """이진 트리 노드"""
    
    def __init__(self, data: Any, 
                 left: Optional['TreeNode'] = None, 
                 right: Optional['TreeNode'] = None):
        self.data = data
        self.left = left
        self.right = right
    
    def __str__(self) -> str:
        return str(self.data)


class BinaryTree:
    """이진 트리 구현"""
    
    def __init__(self, root_data: Any = None):
        self.root = TreeNode(root_data) if root_data is not None else None
    
    def insert_level_order(self, data: Any) -> None:
        """레벨 순서로 노드 삽입 (완전 이진 트리)"""
        if not self.root:
            self.root = TreeNode(data)
            return
        
        queue = deque([self.root])
        
        while queue:
            node = queue.popleft()
            
            if not node.left:
                node.left = TreeNode(data)
                return
            elif not node.right:
                node.right = TreeNode(data)
                return
            else:
                queue.append(node.left)
                queue.append(node.right)
    
    def height(self, node: Optional[TreeNode] = None) -> int:
        """트리의 높이 계산"""
        if node is None:
            node = self.root
        
        if not node:
            return -1
        
        left_height = self.height(node.left)
        right_height = self.height(node.right)
        
        return 1 + max(left_height, right_height)
    
    def size(self, node: Optional[TreeNode] = None) -> int:
        """트리의 노드 개수"""
        if node is None:
            node = self.root
        
        if not node:
            return 0
        
        return 1 + self.size(node.left) + self.size(node.right)
    
    def preorder_traversal(self, node: Optional[TreeNode] = None) -> List[Any]:
        """전위 순회 (Root -> Left -> Right)"""
        if node is None:
            node = self.root
        
        result = []
        if node:
            result.append(node.data)
            result.extend(self.preorder_traversal(node.left))
            result.extend(self.preorder_traversal(node.right))
        
        return result
    
    def inorder_traversal(self, node: Optional[TreeNode] = None) -> List[Any]:
        """중위 순회 (Left -> Root -> Right)"""
        if node is None:
            node = self.root
        
        result = []
        if node:
            result.extend(self.inorder_traversal(node.left))
            result.append(node.data)
            result.extend(self.inorder_traversal(node.right))
        
        return result
    
    def postorder_traversal(self, node: Optional[TreeNode] = None) -> List[Any]:
        """후위 순회 (Left -> Right -> Root)"""
        if node is None:
            node = self.root
        
        result = []
        if node:
            result.extend(self.postorder_traversal(node.left))
            result.extend(self.postorder_traversal(node.right))
            result.append(node.data)
        
        return result
    
    def level_order_traversal(self) -> List[Any]:
        """레벨 순서 순회 (BFS)"""
        if not self.root:
            return []
        
        result = []
        queue = deque([self.root])
        
        while queue:
            node = queue.popleft()
            result.append(node.data)
            
            if node.left:
                queue.append(node.left)
            if node.right:
                queue.append(node.right)
        
        return result
    
    def display(self) -> None:
        """트리 시각화 출력"""
        if not self.root:
            print("Empty tree")
            return
        
        self._display_helper(self.root, "", True)
    
    def _display_helper(self, node: Optional[TreeNode], prefix: str, is_last: bool) -> None:
        """트리 시각화 헬퍼 함수"""
        if node:
            print(prefix + ("└── " if is_last else "├── ") + str(node.data))
            
            children = []
            if node.left:
                children.append((node.left, False))
            if node.right:
                children.append((node.right, True))
            
            for i, (child, is_child_last) in enumerate(children):
                extension = "    " if is_last else "│   "
                self._display_helper(child, prefix + extension, 
                                   is_child_last and i == len(children) - 1)


class BinarySearchTree(BinaryTree):
    """이진 탐색 트리 (BST) 구현"""
    
    def __init__(self):
        super().__init__()
    
    def insert(self, data: Any) -> None:
        """BST에 데이터 삽입 - O(log n) 평균, O(n) 최악"""
        self.root = self._insert_recursive(self.root, data)
    
    def _insert_recursive(self, node: Optional[TreeNode], data: Any) -> TreeNode:
        """재귀적 삽입"""
        if not node:
            return TreeNode(data)
        
        if data < node.data:
            node.left = self._insert_recursive(node.left, data)
        elif data > node.data:
            node.right = self._insert_recursive(node.right, data)
        
        return node
    
    def search(self, data: Any) -> bool:
        """BST에서 데이터 탐색 - O(log n) 평균, O(n) 최악"""
        return self._search_recursive(self.root, data)
    
    def _search_recursive(self, node: Optional[TreeNode], data: Any) -> bool:
        """재귀적 탐색"""
        if not node:
            return False
        
        if data == node.data:
            return True
        elif data < node.data:
            return self._search_recursive(node.left, data)
        else:
            return self._search_recursive(node.right, data)
    
    def find_min(self, node: Optional[TreeNode] = None) -> Optional[Any]:
        """최솟값 찾기"""
        if node is None:
            node = self.root
        
        if not node:
            return None
        
        while node.left:
            node = node.left
        
        return node.data
    
    def find_max(self, node: Optional[TreeNode] = None) -> Optional[Any]:
        """최댓값 찾기"""
        if node is None:
            node = self.root
        
        if not node:
            return None
        
        while node.right:
            node = node.right
        
        return node.data
    
    def delete(self, data: Any) -> None:
        """BST에서 데이터 삭제 - O(log n) 평균, O(n) 최악"""
        self.root = self._delete_recursive(self.root, data)
    
    def _delete_recursive(self, node: Optional[TreeNode], data: Any) -> Optional[TreeNode]:
        """재귀적 삭제"""
        if not node:
            return node
        
        if data < node.data:
            node.left = self._delete_recursive(node.left, data)
        elif data > node.data:
            node.right = self._delete_recursive(node.right, data)
        else:
            # 삭제할 노드를 찾았을 때
            
            # Case 1: 자식이 없는 경우 (리프 노드)
            if not node.left and not node.right:
                return None
            
            # Case 2: 자식이 하나인 경우
            if not node.left:
                return node.right
            if not node.right:
                return node.left
            
            # Case 3: 자식이 둘인 경우
            # 오른쪽 서브트리의 최솟값을 찾아 현재 노드의 데이터로 교체
            min_larger_node = self._find_min_node(node.right)
            node.data = min_larger_node.data
            node.right = self._delete_recursive(node.right, min_larger_node.data)
        
        return node
    
    def _find_min_node(self, node: TreeNode) -> TreeNode:
        """최솟값 노드 찾기"""
        while node.left:
            node = node.left
        return node
    
    def is_valid_bst(self, node: Optional[TreeNode] = None, 
                     min_val: float = float('-inf'), 
                     max_val: float = float('inf')) -> bool:
        """유효한 BST인지 확인"""
        if node is None:
            node = self.root
        
        if not node:
            return True
        
        if node.data <= min_val or node.data >= max_val:
            return False
        
        return (self.is_valid_bst(node.left, min_val, node.data) and
                self.is_valid_bst(node.right, node.data, max_val))
    
    def find_successor(self, data: Any) -> Optional[Any]:
        """중위 후계자 찾기"""
        node = self._find_node(self.root, data)
        if not node:
            return None
        
        # Case 1: 오른쪽 자식이 있는 경우
        if node.right:
            return self.find_min(node.right)
        
        # Case 2: 오른쪽 자식이 없는 경우
        successor = None
        current = self.root
        
        while current:
            if data < current.data:
                successor = current.data
                current = current.left
            elif data > current.data:
                current = current.right
            else:
                break
        
        return successor
    
    def _find_node(self, node: Optional[TreeNode], data: Any) -> Optional[TreeNode]:
        """노드 찾기"""
        if not node or node.data == data:
            return node
        
        if data < node.data:
            return self._find_node(node.left, data)
        else:
            return self._find_node(node.right, data)


class TreeAnalyzer:
    """트리와 BST 분석 클래스"""
    
    def __init__(self):
        self.examples_run = []
    
    def tree_concepts(self):
        """트리의 기본 개념"""
        print("=== 트리(Tree) 기본 개념 ===")
        print()
        print("🌳 트리의 정의:")
        print("- 계층적 구조를 가진 비선형 자료구조")
        print("- 노드(Node)와 간선(Edge)으로 구성")
        print("- 사이클이 없는 연결 그래프")
        print("- 하나의 루트(Root) 노드를 가짐")
        print()
        
        print("📚 트리 용어:")
        terms = [
            ("루트(Root)", "트리의 최상위 노드"),
            ("부모(Parent)", "특정 노드의 상위 노드"),
            ("자식(Child)", "특정 노드의 하위 노드"),
            ("리프(Leaf)", "자식이 없는 노드"),
            ("내부 노드", "자식이 있는 노드"),
            ("높이(Height)", "루트에서 가장 깊은 리프까지의 거리"),
            ("깊이(Depth)", "루트에서 특정 노드까지의 거리"),
            ("레벨(Level)", "같은 깊이를 가진 노드들의 집합"),
            ("서브트리", "트리의 일부분")
        ]
        
        for term, definition in terms:
            print(f"  • {term:12}: {definition}")
        
        print()
        
        print("🔢 이진 트리의 특성:")
        print("- 각 노드는 최대 2개의 자식을 가짐")
        print("- 왼쪽 자식과 오른쪽 자식으로 구분")
        print("- 완전 이진 트리: 마지막 레벨을 제외하고 모든 레벨이 완전히 채워짐")
        print("- 포화 이진 트리: 모든 내부 노드가 2개의 자식을 가짐")
        print()
        
        self.examples_run.append("tree_concepts")
    
    def binary_tree_demo(self):
        """이진 트리 시연"""
        print("=== 이진 트리 구현 및 순회 ===")
        print()
        
        # 이진 트리 생성
        bt = BinaryTree()
        
        # 레벨 순서로 노드 추가
        values = [1, 2, 3, 4, 5, 6, 7]
        print(f"🌳 트리 구성 (레벨 순서): {values}")
        
        for value in values:
            bt.insert_level_order(value)
        
        print("\n트리 구조:")
        bt.display()
        
        print(f"\n📊 트리 정보:")
        print(f"  높이: {bt.height()}")
        print(f"  노드 개수: {bt.size()}")
        
        # 다양한 순회 방법
        print(f"\n🔄 트리 순회:")
        print(f"  전위 순회 (Pre-order):  {bt.preorder_traversal()}")
        print(f"  중위 순회 (In-order):   {bt.inorder_traversal()}")
        print(f"  후위 순회 (Post-order): {bt.postorder_traversal()}")
        print(f"  레벨 순회 (Level-order): {bt.level_order_traversal()}")
        
        print()
        print("💡 순회 방법별 특징:")
        print("- 전위: 루트 먼저 방문 (복사, 표현식 평가)")
        print("- 중위: 왼쪽→루트→오른쪽 (BST에서 정렬된 순서)")
        print("- 후위: 자식들 먼저 방문 (삭제, 크기 계산)")
        print("- 레벨: 너비 우선 탐색 (최단 경로)")
        
        print()
        self.examples_run.append("binary_tree_demo")
    
    def bst_concept_demo(self):
        """이진 탐색 트리 개념 시연"""
        print("=== 이진 탐색 트리 (BST) 개념 ===")
        print()
        print("🎯 BST의 특성:")
        print("- 왼쪽 서브트리의 모든 값 < 노드의 값")
        print("- 오른쪽 서브트리의 모든 값 > 노드의 값")
        print("- 중위 순회 시 정렬된 순서로 출력")
        print("- 탐색, 삽입, 삭제 연산이 O(log n)")
        print()
        
        # BST 생성 및 삽입
        bst = BinarySearchTree()
        values = [50, 30, 70, 20, 40, 60, 80]
        
        print(f"🔄 BST 구성 과정:")
        for i, value in enumerate(values):
            bst.insert(value)
            print(f"단계 {i+1}: {value} 삽입")
            if i < 3:  # 처음 몇 단계만 자세히 보기
                bst.display()
                print()
        
        print("최종 BST 구조:")
        bst.display()
        
        print(f"\n📊 BST 정보:")
        print(f"  높이: {bst.height()}")
        print(f"  노드 개수: {bst.size()}")
        print(f"  최솟값: {bst.find_min()}")
        print(f"  최댓값: {bst.find_max()}")
        print(f"  중위 순회: {bst.inorder_traversal()}")
        print(f"  유효한 BST: {bst.is_valid_bst()}")
        
        print()
        self.examples_run.append("bst_concept_demo")
    
    def bst_operations_demo(self):
        """BST 연산 시연"""
        print("=== BST 기본 연산 시연 ===")
        print()
        
        bst = BinarySearchTree()
        values = [50, 30, 70, 20, 40, 60, 80, 10, 25, 35, 45]
        
        # 삽입
        print("🔄 삽입 연산:")
        for value in values:
            bst.insert(value)
        
        print("생성된 BST:")
        bst.display()
        print(f"중위 순회: {bst.inorder_traversal()}")
        
        # 탐색
        print(f"\n🔍 탐색 연산:")
        search_values = [35, 55, 10, 90]
        for value in search_values:
            found = bst.search(value)
            print(f"  {value} 탐색: {'발견' if found else '없음'}")
        
        # 후계자 찾기
        print(f"\n👥 후계자 찾기:")
        for value in [30, 50, 70]:
            successor = bst.find_successor(value)
            print(f"  {value}의 후계자: {successor}")
        
        # 삭제 연산
        print(f"\n🗑️ 삭제 연산:")
        delete_values = [10, 30, 50]  # 리프, 자식1개, 자식2개
        
        for value in delete_values:
            print(f"\n{value} 삭제 전:")
            bst.display()
            print(f"중위 순회: {bst.inorder_traversal()}")
            
            bst.delete(value)
            
            print(f"\n{value} 삭제 후:")
            bst.display()
            print(f"중위 순회: {bst.inorder_traversal()}")
        
        print()
        self.examples_run.append("bst_operations_demo")
    
    def bst_vs_array_performance(self):
        """BST vs 배열 성능 비교"""
        print("=== BST vs 배열 성능 비교 ===")
        print()
        
        import random
        
        sizes = [1000, 5000, 10000]
        
        for size in sizes:
            print(f"📊 데이터 크기: {size:,}")
            
            # 랜덤 데이터 생성
            data = random.sample(range(size * 10), size)
            
            # BST 구성
            bst = BinarySearchTree()
            start = time.time()
            for value in data:
                bst.insert(value)
            bst_insert_time = time.time() - start
            
            # 배열 정렬 (비교용)
            sorted_array = []
            start = time.time()
            for value in data:
                sorted_array.append(value)
            sorted_array.sort()
            array_sort_time = time.time() - start
            
            print(f"  구성 시간 - BST: {bst_insert_time*1000:.2f}ms, 정렬 배열: {array_sort_time*1000:.2f}ms")
            
            # 탐색 성능 비교
            search_targets = random.sample(data, min(100, size//10))
            
            # BST 탐색
            start = time.time()
            for target in search_targets:
                bst.search(target)
            bst_search_time = time.time() - start
            
            # 배열 이진 탐색
            import bisect
            start = time.time()
            for target in search_targets:
                bisect.bisect_left(sorted_array, target)
            array_search_time = time.time() - start
            
            print(f"  탐색 시간 - BST: {bst_search_time*1000:.2f}ms, 배열: {array_search_time*1000:.2f}ms")
            
            # BST 높이 분석
            print(f"  BST 높이: {bst.height()} (이상적: {int(size.bit_length()-1)})")
            print()
        
        print("💡 성능 분석:")
        print("- BST: 동적 삽입/삭제 효율적, 균형 상태에 따라 성능 변화")
        print("- 배열: 정적 데이터에 효율적, 캐시 지역성 우수")
        print()
        
        self.examples_run.append("bst_vs_array_performance")
    
    def tree_problems(self):
        """트리 관련 실제 문제"""
        print("=== 트리 관련 실제 문제 해결 ===")
        print()
        
        # 문제 1: 트리의 최대 깊이
        print("문제 1: 트리의 최대 깊이")
        bt1 = BinaryTree()
        for val in [3, 9, 20, None, None, 15, 7]:
            if val is not None:
                bt1.insert_level_order(val)
        
        max_depth = self.max_depth(bt1.root)
        print(f"트리: {bt1.level_order_traversal()}")
        print(f"최대 깊이: {max_depth}")
        print()
        
        # 문제 2: 대칭 트리 확인
        print("문제 2: 대칭 트리 확인")
        
        # 대칭 트리 생성
        symmetric_tree = BinaryTree()
        for val in [1, 2, 2, 3, 4, 4, 3]:
            symmetric_tree.insert_level_order(val)
        
        is_symmetric = self.is_symmetric(symmetric_tree.root)
        print("대칭 트리:")
        symmetric_tree.display()
        print(f"대칭성: {is_symmetric}")
        print()
        
        # 문제 3: 경로 합 확인
        print("문제 3: 특정 합을 가지는 루트-리프 경로 존재 확인")
        bst = BinarySearchTree()
        for val in [5, 4, 8, 11, 13, 4, 7, 2, 1]:
            bst.insert(val)
        
        target_sum = 22
        has_path = self.has_path_sum(bst.root, target_sum)
        print("BST:")
        bst.display()
        print(f"목표 합 {target_sum}을 가지는 경로: {'존재' if has_path else '없음'}")
        print()
        
        # 문제 4: 최저 공통 조상 (LCA)
        print("문제 4: 최저 공통 조상 찾기")
        bst = BinarySearchTree()
        for val in [6, 2, 8, 0, 4, 7, 9, 3, 5]:
            bst.insert(val)
        
        node1, node2 = 2, 8
        lca = self.find_lca_bst(bst.root, node1, node2)
        print("BST:")
        bst.display()
        print(f"노드 {node1}과 {node2}의 최저 공통 조상: {lca}")
        print()
        
        self.examples_run.append("tree_problems")
    
    def max_depth(self, root: Optional[TreeNode]) -> int:
        """트리의 최대 깊이"""
        if not root:
            return 0
        
        left_depth = self.max_depth(root.left)
        right_depth = self.max_depth(root.right)
        
        return 1 + max(left_depth, right_depth)
    
    def is_symmetric(self, root: Optional[TreeNode]) -> bool:
        """대칭 트리 확인"""
        if not root:
            return True
        
        return self._is_mirror(root.left, root.right)
    
    def _is_mirror(self, left: Optional[TreeNode], right: Optional[TreeNode]) -> bool:
        """두 서브트리가 거울상인지 확인"""
        if not left and not right:
            return True
        
        if not left or not right:
            return False
        
        return (left.data == right.data and
                self._is_mirror(left.left, right.right) and
                self._is_mirror(left.right, right.left))
    
    def has_path_sum(self, root: Optional[TreeNode], target_sum: int) -> bool:
        """특정 합을 가지는 루트-리프 경로 존재 확인"""
        if not root:
            return False
        
        if not root.left and not root.right:  # 리프 노드
            return root.data == target_sum
        
        remaining_sum = target_sum - root.data
        return (self.has_path_sum(root.left, remaining_sum) or
                self.has_path_sum(root.right, remaining_sum))
    
    def find_lca_bst(self, root: Optional[TreeNode], p: int, q: int) -> Optional[int]:
        """BST에서 최저 공통 조상 찾기"""
        if not root:
            return None
        
        if p < root.data and q < root.data:
            return self.find_lca_bst(root.left, p, q)
        elif p > root.data and q > root.data:
            return self.find_lca_bst(root.right, p, q)
        else:
            return root.data
    
    def tree_applications(self):
        """트리의 실제 응용"""
        print("=== 트리의 실제 응용 분야 ===")
        print()
        
        applications = [
            ("파일 시스템", [
                "디렉터리 구조 표현",
                "파일 탐색 및 관리",
                "권한 상속 구조"
            ]),
            
            ("데이터베이스", [
                "B-Tree 인덱스",
                "쿼리 실행 계획",
                "계층적 데이터 저장"
            ]),
            
            ("컴파일러", [
                "구문 분석 트리 (Parse Tree)",
                "추상 구문 트리 (AST)",
                "표현식 평가"
            ]),
            
            ("네트워크", [
                "라우팅 테이블",
                "DNS 계층 구조",
                "네트워크 토폴로지"
            ]),
            
            ("인공지능", [
                "의사결정 트리",
                "게임 트리 (미니맥스)",
                "지식 표현"
            ]),
            
            ("웹 개발", [
                "HTML DOM 구조",
                "XML/JSON 파싱",
                "사이트맵 구조"
            ])
        ]
        
        for domain, examples in applications:
            print(f"📌 {domain}:")
            for example in examples:
                print(f"   • {example}")
            print()
        
        # 간단한 표현식 트리 예시
        print("🧮 실제 예시: 수학 표현식 트리")
        print("표현식: (3 + 5) * (2 - 1)")
        print()
        print("표현식 트리:")
        print("      *")
        print("     / \\")
        print("    +   -")
        print("   / \\ / \\")
        print("  3  5 2  1")
        print()
        
        # 표현식 평가
        expr_result = self.evaluate_expression_tree()
        print(f"평가 결과: {expr_result}")
        print()
        
        self.examples_run.append("tree_applications")
    
    def evaluate_expression_tree(self) -> int:
        """간단한 표현식 트리 평가 예시"""
        # 표현식: (3 + 5) * (2 - 1)
        
        # 리프 노드들
        leaf_3 = TreeNode(3)
        leaf_5 = TreeNode(5)
        leaf_2 = TreeNode(2)
        leaf_1 = TreeNode(1)
        
        # 연산자 노드들
        plus_node = TreeNode('+', leaf_3, leaf_5)
        minus_node = TreeNode('-', leaf_2, leaf_1)
        multiply_node = TreeNode('*', plus_node, minus_node)
        
        return self._evaluate_node(multiply_node)
    
    def _evaluate_node(self, node: TreeNode) -> int:
        """노드 평가"""
        if isinstance(node.data, int):
            return node.data
        
        left_val = self._evaluate_node(node.left)
        right_val = self._evaluate_node(node.right)
        
        if node.data == '+':
            return left_val + right_val
        elif node.data == '-':
            return left_val - right_val
        elif node.data == '*':
            return left_val * right_val
        elif node.data == '/':
            return left_val // right_val
        
        return 0
    
    def run_all_examples(self):
        """모든 예시 실행"""
        print("🚀 데이터 구조와 알고리즘 3단계: 응용 - 트리와 BST")
        print("=" * 60)
        
        self.tree_concepts()
        self.binary_tree_demo()
        self.bst_concept_demo()
        self.bst_operations_demo()
        self.bst_vs_array_performance()
        self.tree_problems()
        self.tree_applications()
        
        print("=" * 60)
        print(f"완료된 예시들: {', '.join(self.examples_run)}")
        print("🎉 트리와 BST 학습을 완료했습니다!")
        print()
        print("🌳 학습 요약:")
        print("- 트리: 계층적 자료구조, 다양한 순회 방법")
        print("- BST: 효율적 탐색/삽입/삭제, O(log n) 평균 성능")
        print("- 응용: 파일시스템, 데이터베이스, 컴파일러 등")
        print()
        print("🚀 다음 학습 내용:")
        print("- 해시 테이블과 해싱")
        print("- 고급 정렬 알고리즘 (퀵, 머지, 힙 정렬)")


def tree_visualization_demo():
    """트리 시각화 추가 예시"""
    print("\n=== 트리 시각화 추가 예시 ===")
    
    # 불균형 BST 예시
    print("불균형 BST (최악의 경우):")
    unbalanced_bst = BinarySearchTree()
    for i in range(1, 8):
        unbalanced_bst.insert(i)
    
    unbalanced_bst.display()
    print(f"높이: {unbalanced_bst.height()} (선형 구조)")
    
    print("\n균형 BST:")
    balanced_bst = BinarySearchTree()
    for val in [4, 2, 6, 1, 3, 5, 7]:
        balanced_bst.insert(val)
    
    balanced_bst.display()
    print(f"높이: {balanced_bst.height()} (균형 구조)")


if __name__ == "__main__":
    # 메인 실행부
    analyzer = TreeAnalyzer()
    analyzer.run_all_examples()
    
    # 추가 시각화
    tree_visualization_demo()
    
    print("\n🎯 실습 과제:")
    print("1. AVL 트리 (자가 균형 BST) 구현")
    print("2. 트리를 이용한 힙(Heap) 구현")
    print("3. 트라이(Trie) 자료구조 구현")
    print("4. 세그먼트 트리(Segment Tree) 구현")