"""
Python Week 5-6: 데이터 구조와 알고리즘 - 트리와 그래프 기초

트리와 그래프는 계층적 관계와 복잡한 관계를 표현하는 비선형 데이터 구조입니다.
파일 시스템, 조직도, 네트워크, 소셜 관계 등 다양한 실무 상황에서 활용됩니다.

주요 학습 내용:
1. 트리(Tree) 기본 개념과 구현
2. 이진 트리(Binary Tree)와 이진 탐색 트리(BST)
3. 트리 순회 알고리즘 (전위, 중위, 후위, 레벨 순서)
4. 그래프(Graph) 기본 개념과 표현 방법
5. 그래프 탐색 알고리즘 (DFS, BFS)
6. 실무 활용 예제
"""

from typing import List, Optional, Dict, Set, Deque, Any
from collections import deque, defaultdict
from dataclasses import dataclass
from abc import ABC, abstractmethod
import json


# =============================================================================
# 1. 트리(Tree) 기본 구조
# 계층적 관계를 나타내는 비선형 데이터 구조
# =============================================================================

class TreeNode:
    """일반적인 트리 노드"""
    
    def __init__(self, data: Any):
        self.data = data
        self.children: List['TreeNode'] = []
        self.parent: Optional['TreeNode'] = None
    
    def add_child(self, child: 'TreeNode'):
        """자식 노드 추가"""
        child.parent = self
        self.children.append(child)
    
    def remove_child(self, child: 'TreeNode'):
        """자식 노드 제거"""
        if child in self.children:
            child.parent = None
            self.children.remove(child)
    
    def is_leaf(self) -> bool:
        """리프 노드인지 확인"""
        return len(self.children) == 0
    
    def is_root(self) -> bool:
        """루트 노드인지 확인"""
        return self.parent is None
    
    def get_level(self) -> int:
        """노드의 레벨 반환"""
        level = 0
        current = self.parent
        while current:
            level += 1
            current = current.parent
        return level
    
    def __str__(self):
        return str(self.data)


class Tree:
    """일반적인 트리 클래스"""
    
    def __init__(self, root_data: Any):
        self.root = TreeNode(root_data)
    
    def find_node(self, data: Any) -> Optional[TreeNode]:
        """데이터로 노드 찾기 (깊이 우선 탐색)"""
        return self._find_node_recursive(self.root, data)
    
    def _find_node_recursive(self, node: TreeNode, data: Any) -> Optional[TreeNode]:
        if node.data == data:
            return node
        
        for child in node.children:
            result = self._find_node_recursive(child, data)
            if result:
                return result
        
        return None
    
    def get_path_to_root(self, node: TreeNode) -> List[Any]:
        """노드에서 루트까지의 경로"""
        path = []
        current = node
        while current:
            path.append(current.data)
            current = current.parent
        return path[::-1]  # 루트부터 노드까지로 뒤집기
    
    def get_all_leaves(self) -> List[TreeNode]:
        """모든 리프 노드 반환"""
        leaves = []
        self._collect_leaves(self.root, leaves)
        return leaves
    
    def _collect_leaves(self, node: TreeNode, leaves: List[TreeNode]):
        if node.is_leaf():
            leaves.append(node)
        else:
            for child in node.children:
                self._collect_leaves(child, leaves)
    
    def display(self, node: Optional[TreeNode] = None, prefix: str = "", is_last: bool = True):
        """트리 구조 시각적 출력"""
        if node is None:
            node = self.root
        
        print(prefix + ("└── " if is_last else "├── ") + str(node.data))
        
        if node.children:
            for i, child in enumerate(node.children):
                is_last_child = i == len(node.children) - 1
                child_prefix = prefix + ("    " if is_last else "│   ")
                self.display(child, child_prefix, is_last_child)


# =============================================================================
# 2. 이진 트리(Binary Tree)
# 각 노드가 최대 2개의 자식을 가지는 트리
# =============================================================================

class BinaryTreeNode:
    """이진 트리 노드"""
    
    def __init__(self, data: Any):
        self.data = data
        self.left: Optional['BinaryTreeNode'] = None
        self.right: Optional['BinaryTreeNode'] = None
    
    def __str__(self):
        return str(self.data)


class BinaryTree:
    """이진 트리 클래스"""
    
    def __init__(self, root_data: Any = None):
        self.root = BinaryTreeNode(root_data) if root_data is not None else None
    
    def insert_level_order(self, data: Any):
        """레벨 순서로 노드 삽입"""
        new_node = BinaryTreeNode(data)
        
        if not self.root:
            self.root = new_node
            return
        
        queue = deque([self.root])
        
        while queue:
            current = queue.popleft()
            
            if not current.left:
                current.left = new_node
                return
            elif not current.right:
                current.right = new_node
                return
            else:
                queue.append(current.left)
                queue.append(current.right)
    
    def preorder_traversal(self, node: Optional[BinaryTreeNode] = None) -> List[Any]:
        """전위 순회 (Root → Left → Right)"""
        if node is None:
            node = self.root
        
        result = []
        if node:
            result.append(node.data)
            result.extend(self.preorder_traversal(node.left))
            result.extend(self.preorder_traversal(node.right))
        
        return result
    
    def inorder_traversal(self, node: Optional[BinaryTreeNode] = None) -> List[Any]:
        """중위 순회 (Left → Root → Right)"""
        if node is None:
            node = self.root
        
        result = []
        if node:
            result.extend(self.inorder_traversal(node.left))
            result.append(node.data)
            result.extend(self.inorder_traversal(node.right))
        
        return result
    
    def postorder_traversal(self, node: Optional[BinaryTreeNode] = None) -> List[Any]:
        """후위 순회 (Left → Right → Root)"""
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
            current = queue.popleft()
            result.append(current.data)
            
            if current.left:
                queue.append(current.left)
            if current.right:
                queue.append(current.right)
        
        return result
    
    def height(self, node: Optional[BinaryTreeNode] = None) -> int:
        """트리의 높이 계산"""
        if node is None:
            node = self.root
        
        if not node:
            return -1
        
        return 1 + max(self.height(node.left), self.height(node.right))
    
    def count_nodes(self, node: Optional[BinaryTreeNode] = None) -> int:
        """노드 개수 계산"""
        if node is None:
            node = self.root
        
        if not node:
            return 0
        
        return 1 + self.count_nodes(node.left) + self.count_nodes(node.right)
    
    def display(self, node: Optional[BinaryTreeNode] = None, prefix: str = "", is_left: bool = True):
        """이진 트리 시각적 출력"""
        if node is None:
            node = self.root
        
        if not node:
            return
        
        if node.right:
            self.display(node.right, prefix + ("│   " if is_left else "    "), False)
        
        print(prefix + ("└── " if is_left else "┌── ") + str(node.data))
        
        if node.left:
            self.display(node.left, prefix + ("    " if is_left else "│   "), True)


# =============================================================================
# 3. 이진 탐색 트리(Binary Search Tree)
# 왼쪽 자식 < 부모 < 오른쪽 자식 규칙을 따르는 이진 트리
# =============================================================================

class BinarySearchTree:
    """이진 탐색 트리"""
    
    def __init__(self):
        self.root: Optional[BinaryTreeNode] = None
    
    def insert(self, data: Any):
        """값 삽입"""
        self.root = self._insert_recursive(self.root, data)
    
    def _insert_recursive(self, node: Optional[BinaryTreeNode], data: Any) -> BinaryTreeNode:
        if not node:
            return BinaryTreeNode(data)
        
        if data < node.data:
            node.left = self._insert_recursive(node.left, data)
        elif data > node.data:
            node.right = self._insert_recursive(node.right, data)
        # 중복값은 무시
        
        return node
    
    def search(self, data: Any) -> bool:
        """값 검색"""
        return self._search_recursive(self.root, data)
    
    def _search_recursive(self, node: Optional[BinaryTreeNode], data: Any) -> bool:
        if not node:
            return False
        
        if data == node.data:
            return True
        elif data < node.data:
            return self._search_recursive(node.left, data)
        else:
            return self._search_recursive(node.right, data)
    
    def find_min(self, node: Optional[BinaryTreeNode] = None) -> Any:
        """최솟값 찾기"""
        if node is None:
            node = self.root
        
        if not node:
            return None
        
        while node.left:
            node = node.left
        
        return node.data
    
    def find_max(self, node: Optional[BinaryTreeNode] = None) -> Any:
        """최댓값 찾기"""
        if node is None:
            node = self.root
        
        if not node:
            return None
        
        while node.right:
            node = node.right
        
        return node.data
    
    def delete(self, data: Any):
        """값 삭제"""
        self.root = self._delete_recursive(self.root, data)
    
    def _delete_recursive(self, node: Optional[BinaryTreeNode], data: Any) -> Optional[BinaryTreeNode]:
        if not node:
            return node
        
        if data < node.data:
            node.left = self._delete_recursive(node.left, data)
        elif data > node.data:
            node.right = self._delete_recursive(node.right, data)
        else:  # 삭제할 노드 발견
            # 자식이 없는 경우
            if not node.left and not node.right:
                return None
            
            # 자식이 하나인 경우
            if not node.left:
                return node.right
            if not node.right:
                return node.left
            
            # 자식이 둘인 경우: 오른쪽 서브트리의 최솟값으로 대체
            min_val = self.find_min(node.right)
            node.data = min_val
            node.right = self._delete_recursive(node.right, min_val)
        
        return node
    
    def inorder_traversal(self) -> List[Any]:
        """중위 순회 (정렬된 순서로 반환)"""
        result = []
        self._inorder_recursive(self.root, result)
        return result
    
    def _inorder_recursive(self, node: Optional[BinaryTreeNode], result: List[Any]):
        if node:
            self._inorder_recursive(node.left, result)
            result.append(node.data)
            self._inorder_recursive(node.right, result)
    
    def is_valid_bst(self, node: Optional[BinaryTreeNode] = None, min_val: float = float('-inf'), max_val: float = float('inf')) -> bool:
        """유효한 이진 탐색 트리인지 확인"""
        if node is None:
            node = self.root
        
        if not node:
            return True
        
        if node.data <= min_val or node.data >= max_val:
            return False
        
        return (self.is_valid_bst(node.left, min_val, node.data) and 
                self.is_valid_bst(node.right, node.data, max_val))


# =============================================================================
# 4. 그래프(Graph) 기본 구조
# 정점(Vertex)과 간선(Edge)으로 이루어진 비선형 데이터 구조
# =============================================================================

class Graph:
    """인접 리스트를 사용한 그래프"""
    
    def __init__(self, directed: bool = False):
        self.directed = directed
        self.adj_list: Dict[Any, List[Any]] = defaultdict(list)
        self.vertices: Set[Any] = set()
    
    def add_vertex(self, vertex: Any):
        """정점 추가"""
        self.vertices.add(vertex)
        if vertex not in self.adj_list:
            self.adj_list[vertex] = []
    
    def add_edge(self, from_vertex: Any, to_vertex: Any):
        """간선 추가"""
        self.add_vertex(from_vertex)
        self.add_vertex(to_vertex)
        
        self.adj_list[from_vertex].append(to_vertex)
        
        if not self.directed:
            self.adj_list[to_vertex].append(from_vertex)
    
    def remove_edge(self, from_vertex: Any, to_vertex: Any):
        """간선 제거"""
        if to_vertex in self.adj_list[from_vertex]:
            self.adj_list[from_vertex].remove(to_vertex)
        
        if not self.directed and from_vertex in self.adj_list[to_vertex]:
            self.adj_list[to_vertex].remove(from_vertex)
    
    def remove_vertex(self, vertex: Any):
        """정점 제거"""
        if vertex not in self.vertices:
            return
        
        # 해당 정점과 연결된 모든 간선 제거
        for neighbor in list(self.adj_list[vertex]):
            self.remove_edge(vertex, neighbor)
        
        # 다른 정점들에서 이 정점으로의 간선 제거
        for v in self.vertices:
            if vertex in self.adj_list[v]:
                self.adj_list[v].remove(vertex)
        
        del self.adj_list[vertex]
        self.vertices.remove(vertex)
    
    def get_neighbors(self, vertex: Any) -> List[Any]:
        """정점의 인접 정점들 반환"""
        return self.adj_list.get(vertex, [])
    
    def has_edge(self, from_vertex: Any, to_vertex: Any) -> bool:
        """간선 존재 여부 확인"""
        return to_vertex in self.adj_list.get(from_vertex, [])
    
    def get_degree(self, vertex: Any) -> int:
        """정점의 차수 반환"""
        if vertex not in self.vertices:
            return 0
        
        degree = len(self.adj_list[vertex])
        
        if not self.directed:
            return degree
        
        # 방향 그래프의 경우 in-degree도 계산
        in_degree = sum(1 for v in self.vertices if vertex in self.adj_list[v])
        return degree + in_degree
    
    def display(self):
        """그래프 출력"""
        print(f"그래프 ({'방향' if self.directed else '무방향'}):")
        for vertex in sorted(self.vertices):
            neighbors = sorted(self.adj_list[vertex])
            print(f"  {vertex}: {neighbors}")


class WeightedGraph(Graph):
    """가중 그래프"""
    
    def __init__(self, directed: bool = False):
        super().__init__(directed)
        self.weights: Dict[tuple, float] = {}
    
    def add_edge(self, from_vertex: Any, to_vertex: Any, weight: float = 1.0):
        """가중 간선 추가"""
        super().add_edge(from_vertex, to_vertex)
        self.weights[(from_vertex, to_vertex)] = weight
        
        if not self.directed:
            self.weights[(to_vertex, from_vertex)] = weight
    
    def get_weight(self, from_vertex: Any, to_vertex: Any) -> Optional[float]:
        """간선의 가중치 반환"""
        return self.weights.get((from_vertex, to_vertex))
    
    def display(self):
        """가중 그래프 출력"""
        print(f"가중 그래프 ({'방향' if self.directed else '무방향'}):")
        for vertex in sorted(self.vertices):
            edges = []
            for neighbor in sorted(self.adj_list[vertex]):
                weight = self.get_weight(vertex, neighbor)
                edges.append(f"{neighbor}({weight})")
            print(f"  {vertex}: {edges}")


# =============================================================================
# 5. 그래프 탐색 알고리즘
# =============================================================================

class GraphTraversal:
    """그래프 탐색 알고리즘"""
    
    @staticmethod
    def depth_first_search(graph: Graph, start: Any, visited: Optional[Set[Any]] = None) -> List[Any]:
        """깊이 우선 탐색 (DFS) - 재귀"""
        if visited is None:
            visited = set()
        
        result = []
        
        if start not in visited:
            visited.add(start)
            result.append(start)
            
            for neighbor in graph.get_neighbors(start):
                result.extend(GraphTraversal.depth_first_search(graph, neighbor, visited))
        
        return result
    
    @staticmethod
    def dfs_iterative(graph: Graph, start: Any) -> List[Any]:
        """깊이 우선 탐색 (DFS) - 반복"""
        visited = set()
        stack = [start]
        result = []
        
        while stack:
            vertex = stack.pop()
            
            if vertex not in visited:
                visited.add(vertex)
                result.append(vertex)
                
                # 스택에 역순으로 추가 (알파벳 순서 유지를 위해)
                for neighbor in reversed(sorted(graph.get_neighbors(vertex))):
                    if neighbor not in visited:
                        stack.append(neighbor)
        
        return result
    
    @staticmethod
    def breadth_first_search(graph: Graph, start: Any) -> List[Any]:
        """너비 우선 탐색 (BFS)"""
        visited = set()
        queue = deque([start])
        result = []
        
        visited.add(start)
        
        while queue:
            vertex = queue.popleft()
            result.append(vertex)
            
            for neighbor in sorted(graph.get_neighbors(vertex)):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        
        return result
    
    @staticmethod
    def find_path(graph: Graph, start: Any, end: Any) -> Optional[List[Any]]:
        """두 정점 간의 경로 찾기 (BFS 사용)"""
        if start == end:
            return [start]
        
        visited = set()
        queue = deque([(start, [start])])
        visited.add(start)
        
        while queue:
            vertex, path = queue.popleft()
            
            for neighbor in graph.get_neighbors(vertex):
                if neighbor == end:
                    return path + [neighbor]
                
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, path + [neighbor]))
        
        return None  # 경로가 없음
    
    @staticmethod
    def find_all_paths(graph: Graph, start: Any, end: Any, path: Optional[List[Any]] = None) -> List[List[Any]]:
        """두 정점 간의 모든 경로 찾기"""
        if path is None:
            path = []
        
        path = path + [start]
        
        if start == end:
            return [path]
        
        paths = []
        for neighbor in graph.get_neighbors(start):
            if neighbor not in path:  # 사이클 방지
                new_paths = GraphTraversal.find_all_paths(graph, neighbor, end, path)
                paths.extend(new_paths)
        
        return paths
    
    @staticmethod
    def is_connected(graph: Graph) -> bool:
        """그래프가 연결되어 있는지 확인"""
        if not graph.vertices:
            return True
        
        start = next(iter(graph.vertices))
        visited = GraphTraversal.breadth_first_search(graph, start)
        
        return len(visited) == len(graph.vertices)
    
    @staticmethod
    def detect_cycle(graph: Graph) -> bool:
        """사이클 존재 여부 확인"""
        visited = set()
        rec_stack = set()
        
        def has_cycle_dfs(vertex: Any) -> bool:
            visited.add(vertex)
            rec_stack.add(vertex)
            
            for neighbor in graph.get_neighbors(vertex):
                if neighbor not in visited:
                    if has_cycle_dfs(neighbor):
                        return True
                elif neighbor in rec_stack:
                    return True
            
            rec_stack.remove(vertex)
            return False
        
        for vertex in graph.vertices:
            if vertex not in visited:
                if has_cycle_dfs(vertex):
                    return True
        
        return False


# =============================================================================
# 실무 활용 예제
# =============================================================================

@dataclass
class FileSystemNode:
    """파일 시스템 노드"""
    name: str
    is_directory: bool
    size: int = 0
    
    def __str__(self):
        return f"{'📁' if self.is_directory else '📄'} {self.name}"


class FileSystemTree:
    """파일 시스템을 트리로 표현"""
    
    def __init__(self, root_name: str = "root"):
        self.root = TreeNode(FileSystemNode(root_name, True))
    
    def create_directory(self, parent_path: str, dir_name: str) -> bool:
        """디렉토리 생성"""
        parent_node = self.find_node_by_path(parent_path)
        if not parent_node or not parent_node.data.is_directory:
            return False
        
        new_dir = TreeNode(FileSystemNode(dir_name, True))
        parent_node.add_child(new_dir)
        return True
    
    def create_file(self, parent_path: str, file_name: str, size: int = 0) -> bool:
        """파일 생성"""
        parent_node = self.find_node_by_path(parent_path)
        if not parent_node or not parent_node.data.is_directory:
            return False
        
        new_file = TreeNode(FileSystemNode(file_name, False, size))
        parent_node.add_child(new_file)
        return True
    
    def find_node_by_path(self, path: str) -> Optional[TreeNode]:
        """경로로 노드 찾기"""
        if path == "/" or path == "":
            return self.root
        
        parts = path.strip("/").split("/")
        current = self.root
        
        for part in parts:
            found = False
            for child in current.children:
                if child.data.name == part:
                    current = child
                    found = True
                    break
            
            if not found:
                return None
        
        return current
    
    def get_directory_size(self, path: str = "/") -> int:
        """디렉토리 크기 계산"""
        node = self.find_node_by_path(path)
        if not node:
            return 0
        
        return self._calculate_size(node)
    
    def _calculate_size(self, node: TreeNode) -> int:
        if not node.data.is_directory:
            return node.data.size
        
        total_size = 0
        for child in node.children:
            total_size += self._calculate_size(child)
        
        return total_size
    
    def list_directory(self, path: str = "/") -> List[str]:
        """디렉토리 내용 나열"""
        node = self.find_node_by_path(path)
        if not node or not node.data.is_directory:
            return []
        
        return [child.data.name for child in node.children]
    
    def display_tree(self, path: str = "/"):
        """파일 시스템 트리 출력"""
        node = self.find_node_by_path(path)
        if node:
            self._display_node(node)
    
    def _display_node(self, node: TreeNode, prefix: str = "", is_last: bool = True):
        print(prefix + ("└── " if is_last else "├── ") + str(node.data))
        
        if node.children:
            for i, child in enumerate(node.children):
                is_last_child = i == len(node.children) - 1
                child_prefix = prefix + ("    " if is_last else "│   ")
                self._display_node(child, child_prefix, is_last_child)


class SocialNetwork:
    """소셜 네트워크를 그래프로 표현"""
    
    def __init__(self):
        self.graph = Graph(directed=False)
        self.user_info: Dict[str, Dict[str, Any]] = {}
    
    def add_user(self, username: str, **info):
        """사용자 추가"""
        self.graph.add_vertex(username)
        self.user_info[username] = info
    
    def add_friendship(self, user1: str, user2: str):
        """친구 관계 추가"""
        self.graph.add_edge(user1, user2)
    
    def remove_friendship(self, user1: str, user2: str):
        """친구 관계 제거"""
        self.graph.remove_edge(user1, user2)
    
    def get_friends(self, username: str) -> List[str]:
        """친구 목록 반환"""
        return self.graph.get_neighbors(username)
    
    def get_mutual_friends(self, user1: str, user2: str) -> List[str]:
        """공통 친구 찾기"""
        friends1 = set(self.get_friends(user1))
        friends2 = set(self.get_friends(user2))
        return list(friends1.intersection(friends2))
    
    def find_connection_path(self, user1: str, user2: str) -> Optional[List[str]]:
        """두 사용자 간의 연결 경로 찾기"""
        return GraphTraversal.find_path(self.graph, user1, user2)
    
    def suggest_friends(self, username: str) -> List[str]:
        """친구 추천 (2단계 거리의 사용자들)"""
        friends = set(self.get_friends(username))
        suggestions = set()
        
        for friend in friends:
            for friend_of_friend in self.get_friends(friend):
                if friend_of_friend != username and friend_of_friend not in friends:
                    suggestions.add(friend_of_friend)
        
        return list(suggestions)
    
    def get_network_statistics(self) -> Dict[str, Any]:
        """네트워크 통계"""
        total_users = len(self.graph.vertices)
        total_friendships = sum(len(self.graph.get_neighbors(user)) for user in self.graph.vertices) // 2
        
        avg_friends = total_friendships * 2 / total_users if total_users > 0 else 0
        
        return {
            'total_users': total_users,
            'total_friendships': total_friendships,
            'average_friends_per_user': avg_friends,
            'is_connected': GraphTraversal.is_connected(self.graph)
        }


class DecisionTree:
    """의사결정 트리 간단 구현"""
    
    def __init__(self, question: str):
        self.root = TreeNode(question)
    
    def add_decision(self, parent_question: str, answer: str, next_question_or_result: str):
        """의사결정 추가"""
        parent_node = self._find_question_node(parent_question)
        if parent_node:
            decision_node = TreeNode(f"{answer} → {next_question_or_result}")
            parent_node.add_child(decision_node)
    
    def _find_question_node(self, question: str) -> Optional[TreeNode]:
        """질문 노드 찾기"""
        return self._search_node(self.root, question)
    
    def _search_node(self, node: TreeNode, target: str) -> Optional[TreeNode]:
        if target in str(node.data):
            return node
        
        for child in node.children:
            result = self._search_node(child, target)
            if result:
                return result
        
        return None
    
    def display_tree(self):
        """의사결정 트리 출력"""
        print("의사결정 트리:")
        self._display_node(self.root)
    
    def _display_node(self, node: TreeNode, prefix: str = "", is_last: bool = True):
        print(prefix + ("└── " if is_last else "├── ") + str(node.data))
        
        if node.children:
            for i, child in enumerate(node.children):
                is_last_child = i == len(node.children) - 1
                child_prefix = prefix + ("    " if is_last else "│   ")
                self._display_node(child, child_prefix, is_last_child)


# =============================================================================
# 실습 및 테스트 함수들
# =============================================================================

def demonstrate_trees():
    """트리 구조 시연"""
    print("=" * 60)
    print("트리 구조 학습")
    print("=" * 60)
    
    # 일반 트리
    print("\n1. 일반 트리 - 조직도 예제")
    org_tree = Tree("CEO")
    
    # 부서장들 추가
    cto = TreeNode("CTO")
    cfo = TreeNode("CFO")
    cmo = TreeNode("CMO")
    
    org_tree.root.add_child(cto)
    org_tree.root.add_child(cfo)
    org_tree.root.add_child(cmo)
    
    # 팀장들 추가
    dev_lead = TreeNode("개발팀장")
    qa_lead = TreeNode("QA팀장")
    cto.add_child(dev_lead)
    cto.add_child(qa_lead)
    
    finance_lead = TreeNode("재무팀장")
    cfo.add_child(finance_lead)
    
    # 개발자들 추가
    dev1 = TreeNode("시니어 개발자")
    dev2 = TreeNode("주니어 개발자")
    dev_lead.add_child(dev1)
    dev_lead.add_child(dev2)
    
    print("조직도:")
    org_tree.display()
    
    # 이진 트리
    print("\n2. 이진 트리 - 순회 예제")
    bt = BinaryTree()
    
    # 레벨 순서로 노드 삽입
    values = [1, 2, 3, 4, 5, 6, 7]
    for val in values:
        bt.insert_level_order(val)
    
    print("이진 트리 구조:")
    bt.display()
    
    print(f"\n전위 순회: {bt.preorder_traversal()}")
    print(f"중위 순회: {bt.inorder_traversal()}")
    print(f"후위 순회: {bt.postorder_traversal()}")
    print(f"레벨 순서: {bt.level_order_traversal()}")
    print(f"트리 높이: {bt.height()}")
    print(f"노드 개수: {bt.count_nodes()}")
    
    # 이진 탐색 트리
    print("\n3. 이진 탐색 트리")
    bst = BinarySearchTree()
    
    values = [50, 30, 70, 20, 40, 60, 80]
    for val in values:
        bst.insert(val)
    
    print(f"삽입 순서: {values}")
    print(f"중위 순회 (정렬된 순서): {bst.inorder_traversal()}")
    print(f"최솟값: {bst.find_min()}")
    print(f"최댓값: {bst.find_max()}")
    
    print(f"값 40 검색: {bst.search(40)}")
    print(f"값 90 검색: {bst.search(90)}")
    
    print("값 30 삭제 후:")
    bst.delete(30)
    print(f"중위 순회: {bst.inorder_traversal()}")


def demonstrate_graphs():
    """그래프 구조 시연"""
    print("\n" + "=" * 60)
    print("그래프 구조 학습")
    print("=" * 60)
    
    # 무방향 그래프
    print("\n1. 무방향 그래프 - 도시 연결")
    city_graph = Graph(directed=False)
    
    cities = ['서울', '부산', '대구', '인천', '광주', '대전']
    for city in cities:
        city_graph.add_vertex(city)
    
    # 도시 간 연결
    connections = [
        ('서울', '인천'), ('서울', '대전'), ('서울', '대구'),
        ('부산', '대구'), ('대구', '대전'), ('대전', '광주')
    ]
    
    for city1, city2 in connections:
        city_graph.add_edge(city1, city2)
    
    city_graph.display()
    
    # 그래프 탐색
    print(f"\n서울에서 시작하는 DFS: {GraphTraversal.depth_first_search(city_graph, '서울')}")
    print(f"서울에서 시작하는 BFS: {GraphTraversal.breadth_first_search(city_graph, '서울')}")
    
    # 경로 찾기
    path = GraphTraversal.find_path(city_graph, '서울', '부산')
    print(f"서울 → 부산 경로: {' → '.join(path) if path else '경로 없음'}")
    
    all_paths = GraphTraversal.find_all_paths(city_graph, '서울', '부산')
    print(f"서울 → 부산 모든 경로:")
    for i, path in enumerate(all_paths, 1):
        print(f"  경로 {i}: {' → '.join(path)}")
    
    print(f"그래프 연결성: {'연결됨' if GraphTraversal.is_connected(city_graph) else '연결되지 않음'}")
    
    # 방향 그래프
    print("\n2. 방향 그래프 - 웹페이지 링크")
    web_graph = Graph(directed=True)
    
    pages = ['홈', '소개', '제품', '연락처', '블로그']
    for page in pages:
        web_graph.add_vertex(page)
    
    # 페이지 간 링크
    links = [
        ('홈', '소개'), ('홈', '제품'), ('홈', '블로그'),
        ('소개', '연락처'), ('제품', '연락처'), ('블로그', '홈')
    ]
    
    for from_page, to_page in links:
        web_graph.add_edge(from_page, to_page)
    
    web_graph.display()
    
    print(f"사이클 존재: {'예' if GraphTraversal.detect_cycle(web_graph) else '아니오'}")
    
    # 가중 그래프
    print("\n3. 가중 그래프 - 교통 네트워크")
    traffic_graph = WeightedGraph(directed=False)
    
    locations = ['집', '회사', '마트', '학교', '병원']
    for loc in locations:
        traffic_graph.add_vertex(loc)
    
    # 거리 정보와 함께 연결
    routes = [
        ('집', '회사', 10), ('집', '마트', 5), ('집', '학교', 8),
        ('회사', '병원', 12), ('마트', '학교', 3), ('학교', '병원', 6)
    ]
    
    for from_loc, to_loc, distance in routes:
        traffic_graph.add_edge(from_loc, to_loc, distance)
    
    traffic_graph.display()


def demonstrate_practical_applications():
    """실무 활용 예제 시연"""
    print("\n" + "=" * 60)
    print("실무 활용 예제")
    print("=" * 60)
    
    # 파일 시스템
    print("\n1. 파일 시스템")
    fs = FileSystemTree()
    
    # 디렉토리 구조 생성
    fs.create_directory("/", "home")
    fs.create_directory("/", "var")
    fs.create_directory("/home", "user")
    fs.create_directory("/home/user", "documents")
    fs.create_directory("/home/user", "downloads")
    
    # 파일 생성
    fs.create_file("/home/user/documents", "report.pdf", 2048)
    fs.create_file("/home/user/documents", "notes.txt", 512)
    fs.create_file("/home/user/downloads", "music.mp3", 4096)
    fs.create_file("/var", "log.txt", 1024)
    
    print("파일 시스템 구조:")
    fs.display_tree()
    
    print(f"\n/home/user 디렉토리 크기: {fs.get_directory_size('/home/user')} bytes")
    print(f"/home/user/documents 내용: {fs.list_directory('/home/user/documents')}")
    
    # 소셜 네트워크
    print("\n2. 소셜 네트워크")
    sn = SocialNetwork()
    
    # 사용자 추가
    users = [
        ("alice", {"age": 25, "city": "서울"}),
        ("bob", {"age": 30, "city": "부산"}),
        ("charlie", {"age": 28, "city": "서울"}),
        ("diana", {"age": 26, "city": "대구"}),
        ("eve", {"age": 24, "city": "서울"})
    ]
    
    for username, info in users:
        sn.add_user(username, **info)
    
    # 친구 관계 설정
    friendships = [
        ("alice", "bob"), ("alice", "charlie"), ("bob", "diana"),
        ("charlie", "diana"), ("charlie", "eve"), ("diana", "eve")
    ]
    
    for user1, user2 in friendships:
        sn.add_friendship(user1, user2)
    
    print(f"Alice의 친구들: {sn.get_friends('alice')}")
    print(f"Bob과 Charlie의 공통 친구: {sn.get_mutual_friends('bob', 'charlie')}")
    
    path = sn.find_connection_path("alice", "eve")
    print(f"Alice → Eve 연결 경로: {' → '.join(path) if path else '연결 없음'}")
    
    suggestions = sn.suggest_friends("alice")
    print(f"Alice에게 추천할 친구: {suggestions}")
    
    stats = sn.get_network_statistics()
    print(f"네트워크 통계: {stats}")
    
    # 의사결정 트리
    print("\n3. 의사결정 트리 - 영화 추천")
    movie_tree = DecisionTree("어떤 장르를 선호하시나요?")
    
    # 의사결정 로직 구성
    movie_tree.add_decision("어떤 장르를 선호하시나요?", "액션", "스릴러를 좋아하시나요?")
    movie_tree.add_decision("어떤 장르를 선호하시나요?", "로맨스", "코미디 요소가 있으면 좋나요?")
    movie_tree.add_decision("어떤 장르를 선호하시나요?", "SF", "미래 설정을 좋아하시나요?")
    
    movie_tree.add_decision("스릴러를 좋아하시나요?", "예", "추천: 미션 임파서블")
    movie_tree.add_decision("스릴러를 좋아하시나요?", "아니오", "추천: 어벤져스")
    
    movie_tree.add_decision("코미디 요소가 있으면 좋나요?", "예", "추천: 노팅힐")
    movie_tree.add_decision("코미디 요소가 있으면 좋나요?", "아니오", "추천: 타이타닉")
    
    movie_tree.display_tree()


if __name__ == "__main__":
    demonstrate_trees()
    demonstrate_graphs()
    demonstrate_practical_applications()