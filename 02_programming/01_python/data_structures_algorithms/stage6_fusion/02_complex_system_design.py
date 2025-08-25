"""
데이터 구조와 알고리즘 - Stage 6: 융합 (Fusion)
Complex System Design & Architecture Patterns

복잡한 시스템 설계에서 사용되는 알고리즘과 데이터 구조의 융합 패턴을 학습합니다.
- 분산 시스템 설계 패턴
- 캐시 시스템 아키텍처
- 메시지 큐 시스템
- 데이터베이스 인덱싱 시스템

학습 목표:
1. 대규모 시스템 설계 원칙 이해
2. 복합 데이터 구조 활용법 습득
3. 성능 최적화 전략 개발
4. 확장성과 신뢰성 확보 기법
"""

from typing import Dict, List, Tuple, Optional, Any, Set, Callable
from dataclasses import dataclass, field
from collections import defaultdict, deque
from abc import ABC, abstractmethod
from enum import Enum
import threading
import time
import hashlib
import json
import bisect
from heapq import heappush, heappop
import random


class ConsistencyLevel(Enum):
    """일관성 레벨"""
    EVENTUAL = "eventual"
    STRONG = "strong" 
    CAUSAL = "causal"


class ReplicationStrategy(Enum):
    """복제 전략"""
    MASTER_SLAVE = "master_slave"
    MULTI_MASTER = "multi_master"
    CONSENSUS = "consensus"


@dataclass
class Node:
    """분산 시스템 노드"""
    id: str
    host: str
    port: int
    is_active: bool = True
    last_heartbeat: float = field(default_factory=time.time)
    load: float = 0.0
    
    def __hash__(self):
        return hash(self.id)


class ConsistentHashRing:
    """일관성 해싱 링
    
    분산 캐싱과 샤딩을 위한 일관성 해싱 구현
    """
    
    def __init__(self, virtual_nodes: int = 150):
        self.virtual_nodes = virtual_nodes
        self.ring = {}  # hash -> node_id
        self.nodes = {}  # node_id -> Node
        self.sorted_hashes = []
        
    def _hash(self, key: str) -> int:
        """SHA-1 해싱 함수"""
        return int(hashlib.sha1(key.encode()).hexdigest(), 16)
    
    def add_node(self, node: Node) -> None:
        """노드 추가"""
        self.nodes[node.id] = node
        
        for i in range(self.virtual_nodes):
            virtual_key = f"{node.id}:{i}"
            hash_value = self._hash(virtual_key)
            self.ring[hash_value] = node.id
            bisect.insort(self.sorted_hashes, hash_value)
    
    def remove_node(self, node_id: str) -> List[str]:
        """노드 제거 및 재분배할 키 반환"""
        if node_id not in self.nodes:
            return []
        
        # 가상 노드들 제거
        to_remove = []
        for hash_value in self.sorted_hashes:
            if self.ring[hash_value] == node_id:
                to_remove.append(hash_value)
        
        for hash_value in to_remove:
            self.sorted_hashes.remove(hash_value)
            del self.ring[hash_value]
        
        del self.nodes[node_id]
        return to_remove
    
    def get_node(self, key: str) -> Optional[Node]:
        """키에 해당하는 노드 찾기"""
        if not self.ring:
            return None
        
        hash_value = self._hash(key)
        
        # 링에서 시계 방향으로 첫 번째 노드 찾기
        idx = bisect.bisect_right(self.sorted_hashes, hash_value)
        if idx == len(self.sorted_hashes):
            idx = 0
        
        target_hash = self.sorted_hashes[idx]
        node_id = self.ring[target_hash]
        return self.nodes[node_id]
    
    def get_preference_list(self, key: str, n: int) -> List[Node]:
        """키에 대한 N개의 선호 노드 리스트 반환 (복제를 위해)"""
        if not self.ring or n <= 0:
            return []
        
        hash_value = self._hash(key)
        idx = bisect.bisect_right(self.sorted_hashes, hash_value)
        
        preference_list = []
        seen_nodes = set()
        
        for i in range(len(self.sorted_hashes)):
            current_idx = (idx + i) % len(self.sorted_hashes)
            target_hash = self.sorted_hashes[current_idx]
            node_id = self.ring[target_hash]
            
            if node_id not in seen_nodes:
                preference_list.append(self.nodes[node_id])
                seen_nodes.add(node_id)
                
                if len(preference_list) == n:
                    break
        
        return preference_list


class LRUCache:
    """LRU 캐시 구현
    
    해시맵 + 이중연결리스트를 사용한 O(1) LRU 캐시
    """
    
    class CacheNode:
        def __init__(self, key=None, value=None):
            self.key = key
            self.value = value
            self.prev = None
            self.next = None
    
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = {}  # key -> CacheNode
        
        # 더미 헤드와 테일 노드
        self.head = self.CacheNode()
        self.tail = self.CacheNode()
        self.head.next = self.tail
        self.tail.prev = self.head
        
        self.hits = 0
        self.misses = 0
        
    def _add_to_head(self, node: 'CacheNode') -> None:
        """노드를 헤드 다음에 추가"""
        node.prev = self.head
        node.next = self.head.next
        self.head.next.prev = node
        self.head.next = node
    
    def _remove_node(self, node: 'CacheNode') -> None:
        """노드 제거"""
        node.prev.next = node.next
        node.next.prev = node.prev
    
    def _move_to_head(self, node: 'CacheNode') -> None:
        """노드를 헤드로 이동"""
        self._remove_node(node)
        self._add_to_head(node)
    
    def _remove_tail(self) -> 'CacheNode':
        """테일 노드 제거 및 반환"""
        last_node = self.tail.prev
        self._remove_node(last_node)
        return last_node
    
    def get(self, key: str) -> Optional[Any]:
        """캐시에서 값 조회"""
        if key in self.cache:
            node = self.cache[key]
            self._move_to_head(node)
            self.hits += 1
            return node.value
        else:
            self.misses += 1
            return None
    
    def put(self, key: str, value: Any) -> None:
        """캐시에 값 저장"""
        if key in self.cache:
            # 기존 노드 업데이트
            node = self.cache[key]
            node.value = value
            self._move_to_head(node)
        else:
            # 새 노드 생성
            new_node = self.CacheNode(key, value)
            
            if len(self.cache) >= self.capacity:
                # 용량 초과 시 가장 오래된 노드 제거
                tail_node = self._remove_tail()
                del self.cache[tail_node.key]
            
            self.cache[key] = new_node
            self._add_to_head(new_node)
    
    def get_hit_rate(self) -> float:
        """캐시 히트율 반환"""
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0
    
    def size(self) -> int:
        """현재 캐시 크기"""
        return len(self.cache)


class MultiLevelCache:
    """다단계 캐시 시스템
    
    L1(메모리) -> L2(SSD) -> L3(디스크) 형태의 계층적 캐시
    """
    
    def __init__(self, l1_capacity: int = 100, l2_capacity: int = 1000, l3_capacity: int = 10000):
        self.l1_cache = LRUCache(l1_capacity)  # 메모리 캐시
        self.l2_cache = LRUCache(l2_capacity)  # SSD 캐시  
        self.l3_cache = LRUCache(l3_capacity)  # 디스크 캐시
        
        self.access_costs = {"l1": 1, "l2": 10, "l3": 100, "miss": 1000}
        self.total_cost = 0
        self.access_count = 0
    
    def get(self, key: str) -> Tuple[Optional[Any], str]:
        """다단계 캐시에서 값 조회"""
        self.access_count += 1
        
        # L1 캐시 확인
        value = self.l1_cache.get(key)
        if value is not None:
            self.total_cost += self.access_costs["l1"]
            return value, "l1"
        
        # L2 캐시 확인
        value = self.l2_cache.get(key)
        if value is not None:
            # L1으로 승격
            self.l1_cache.put(key, value)
            self.total_cost += self.access_costs["l2"]
            return value, "l2"
        
        # L3 캐시 확인
        value = self.l3_cache.get(key)
        if value is not None:
            # L2와 L1으로 승격
            self.l2_cache.put(key, value)
            self.l1_cache.put(key, value)
            self.total_cost += self.access_costs["l3"]
            return value, "l3"
        
        # 캐시 미스
        self.total_cost += self.access_costs["miss"]
        return None, "miss"
    
    def put(self, key: str, value: Any) -> None:
        """다단계 캐시에 값 저장"""
        # 모든 레벨에 저장 (write-through 전략)
        self.l1_cache.put(key, value)
        self.l2_cache.put(key, value)
        self.l3_cache.put(key, value)
    
    def get_statistics(self) -> Dict[str, Any]:
        """캐시 통계 정보"""
        return {
            "l1_hit_rate": self.l1_cache.get_hit_rate(),
            "l2_hit_rate": self.l2_cache.get_hit_rate(),
            "l3_hit_rate": self.l3_cache.get_hit_rate(),
            "average_access_cost": self.total_cost / self.access_count if self.access_count > 0 else 0,
            "total_accesses": self.access_count
        }


class MessageQueue:
    """메시지 큐 시스템
    
    우선순위 큐 + 지연 배달 + 배치 처리 기능
    """
    
    @dataclass
    class Message:
        id: str
        content: Any
        priority: int
        timestamp: float
        delay_until: float = 0
        retry_count: int = 0
        max_retries: int = 3
        
        def __lt__(self, other):
            # 우선순위와 지연시간 고려한 비교
            if self.delay_until > time.time() and other.delay_until > time.time():
                return self.delay_until < other.delay_until
            elif self.delay_until > time.time():
                return False
            elif other.delay_until > time.time():
                return True
            else:
                return self.priority > other.priority  # 높은 우선순위가 먼저
    
    def __init__(self, max_size: int = 10000):
        self.max_size = max_size
        self.queue = []  # 우선순위 힙
        self.delay_queue = []  # 지연 메시지 힙
        self.message_map = {}  # id -> Message 매핑
        self.dead_letter_queue = []
        
        self.stats = {
            "enqueued": 0,
            "dequeued": 0,
            "failed": 0,
            "dead_letters": 0
        }
        
        self.lock = threading.Lock()
    
    def enqueue(self, message_id: str, content: Any, priority: int = 0, 
                delay_seconds: float = 0) -> bool:
        """메시지 큐에 추가"""
        with self.lock:
            if len(self.queue) >= self.max_size:
                return False
            
            current_time = time.time()
            message = self.Message(
                id=message_id,
                content=content,
                priority=priority,
                timestamp=current_time,
                delay_until=current_time + delay_seconds if delay_seconds > 0 else 0
            )
            
            if delay_seconds > 0:
                heappush(self.delay_queue, (message.delay_until, message))
            else:
                heappush(self.queue, message)
            
            self.message_map[message_id] = message
            self.stats["enqueued"] += 1
            return True
    
    def dequeue(self) -> Optional['Message']:
        """메시지 큐에서 제거"""
        with self.lock:
            # 지연 큐에서 준비된 메시지들을 메인 큐로 이동
            self._process_delayed_messages()
            
            if not self.queue:
                return None
            
            message = heappop(self.queue)
            self.stats["dequeued"] += 1
            return message
    
    def _process_delayed_messages(self) -> None:
        """지연된 메시지들을 처리"""
        current_time = time.time()
        
        while self.delay_queue:
            delay_time, message = self.delay_queue[0]
            if delay_time <= current_time:
                heappop(self.delay_queue)
                heappush(self.queue, message)
            else:
                break
    
    def ack_message(self, message_id: str) -> bool:
        """메시지 처리 완료 확인"""
        with self.lock:
            if message_id in self.message_map:
                del self.message_map[message_id]
                return True
            return False
    
    def nack_message(self, message_id: str) -> bool:
        """메시지 처리 실패 - 재시도 또는 데드레터"""
        with self.lock:
            if message_id not in self.message_map:
                return False
            
            message = self.message_map[message_id]
            message.retry_count += 1
            
            if message.retry_count >= message.max_retries:
                # 데드레터 큐로 이동
                self.dead_letter_queue.append(message)
                del self.message_map[message_id]
                self.stats["dead_letters"] += 1
            else:
                # 지연 후 재시도
                message.delay_until = time.time() + (2 ** message.retry_count)  # 지수 백오프
                heappush(self.delay_queue, (message.delay_until, message))
            
            self.stats["failed"] += 1
            return True
    
    def get_batch(self, batch_size: int) -> List['Message']:
        """배치로 메시지들 가져오기"""
        batch = []
        for _ in range(batch_size):
            message = self.dequeue()
            if message is None:
                break
            batch.append(message)
        return batch
    
    def size(self) -> int:
        """큐 크기"""
        with self.lock:
            return len(self.queue) + len(self.delay_queue)
    
    def get_stats(self) -> Dict[str, Any]:
        """큐 통계"""
        return {
            **self.stats,
            "queue_size": len(self.queue),
            "delayed_messages": len(self.delay_queue),
            "dead_letters": len(self.dead_letter_queue)
        }


class BTreeIndex:
    """B-Tree 인덱스 구현
    
    데이터베이스 인덱스에 사용되는 B-Tree 자료구조
    """
    
    class BTreeNode:
        def __init__(self, degree: int, is_leaf: bool = False):
            self.degree = degree  # 최소 차수
            self.keys = []  # 키들
            self.values = []  # 값들 (리프 노드에서만 사용)
            self.children = []  # 자식 노드들
            self.is_leaf = is_leaf
            self.next = None  # 리프 노드 연결 (범위 쿼리를 위해)
        
        def is_full(self) -> bool:
            return len(self.keys) >= 2 * self.degree - 1
        
        def is_minimal(self) -> bool:
            return len(self.keys) < self.degree
    
    def __init__(self, degree: int = 5):
        self.degree = degree
        self.root = self.BTreeNode(degree, is_leaf=True)
        self.height = 1
        
    def search(self, key: Any) -> Optional[Any]:
        """키 검색"""
        return self._search(self.root, key)
    
    def _search(self, node: 'BTreeNode', key: Any) -> Optional[Any]:
        """노드에서 키 검색"""
        i = 0
        while i < len(node.keys) and key > node.keys[i]:
            i += 1
        
        if i < len(node.keys) and key == node.keys[i]:
            if node.is_leaf:
                return node.values[i]
            else:
                # 내부 노드에서는 자식으로 이동
                return self._search(node.children[i + 1], key)
        
        if node.is_leaf:
            return None
        else:
            return self._search(node.children[i], key)
    
    def insert(self, key: Any, value: Any) -> None:
        """키-값 삽입"""
        if self.root.is_full():
            # 루트 분할
            new_root = self.BTreeNode(self.degree)
            new_root.children.append(self.root)
            self._split_child(new_root, 0)
            self.root = new_root
            self.height += 1
        
        self._insert_non_full(self.root, key, value)
    
    def _insert_non_full(self, node: 'BTreeNode', key: Any, value: Any) -> None:
        """비어있지 않은 노드에 삽입"""
        i = len(node.keys) - 1
        
        if node.is_leaf:
            # 리프 노드에 직접 삽입
            node.keys.append(None)
            node.values.append(None)
            
            while i >= 0 and key < node.keys[i]:
                node.keys[i + 1] = node.keys[i]
                node.values[i + 1] = node.values[i]
                i -= 1
            
            node.keys[i + 1] = key
            node.values[i + 1] = value
        else:
            # 적절한 자식 찾기
            while i >= 0 and key < node.keys[i]:
                i -= 1
            i += 1
            
            if node.children[i].is_full():
                self._split_child(node, i)
                if key > node.keys[i]:
                    i += 1
            
            self._insert_non_full(node.children[i], key, value)
    
    def _split_child(self, parent: 'BTreeNode', index: int) -> None:
        """자식 노드 분할"""
        full_child = parent.children[index]
        new_child = self.BTreeNode(self.degree, full_child.is_leaf)
        
        mid_index = self.degree - 1
        
        # 키와 값 분할
        new_child.keys = full_child.keys[mid_index + 1:]
        full_child.keys = full_child.keys[:mid_index]
        
        if full_child.is_leaf:
            new_child.values = full_child.values[mid_index + 1:]
            full_child.values = full_child.values[:mid_index]
            # 리프 노드 연결
            new_child.next = full_child.next
            full_child.next = new_child
        else:
            # 자식들 분할
            new_child.children = full_child.children[mid_index + 1:]
            full_child.children = full_child.children[:mid_index + 1]
        
        # 부모에 중간 키 올리기
        parent.children.insert(index + 1, new_child)
        parent.keys.insert(index, full_child.keys[mid_index] if not full_child.is_leaf else full_child.keys[mid_index])
        
        if not full_child.is_leaf:
            full_child.keys.pop()  # 내부 노드에서는 중간 키 제거
    
    def range_query(self, start_key: Any, end_key: Any) -> List[Tuple[Any, Any]]:
        """범위 쿼리"""
        result = []
        
        # 시작점 찾기
        leaf_node = self._find_leaf(start_key)
        if leaf_node is None:
            return result
        
        # 시작 위치 찾기
        start_index = 0
        while start_index < len(leaf_node.keys) and leaf_node.keys[start_index] < start_key:
            start_index += 1
        
        # 범위에 있는 모든 키-값 수집
        current_node = leaf_node
        current_index = start_index
        
        while current_node is not None:
            while current_index < len(current_node.keys):
                if current_node.keys[current_index] > end_key:
                    return result
                
                result.append((current_node.keys[current_index], current_node.values[current_index]))
                current_index += 1
            
            current_node = current_node.next
            current_index = 0
        
        return result
    
    def _find_leaf(self, key: Any) -> Optional['BTreeNode']:
        """키가 있을 리프 노드 찾기"""
        current = self.root
        
        while not current.is_leaf:
            i = 0
            while i < len(current.keys) and key > current.keys[i]:
                i += 1
            current = current.children[i]
        
        return current
    
    def get_stats(self) -> Dict[str, Any]:
        """인덱스 통계"""
        total_nodes = 0
        total_keys = 0
        leaf_nodes = 0
        
        def count_nodes(node: 'BTreeNode') -> None:
            nonlocal total_nodes, total_keys, leaf_nodes
            total_nodes += 1
            total_keys += len(node.keys)
            
            if node.is_leaf:
                leaf_nodes += 1
            else:
                for child in node.children:
                    count_nodes(child)
        
        count_nodes(self.root)
        
        return {
            "height": self.height,
            "total_nodes": total_nodes,
            "total_keys": total_keys,
            "leaf_nodes": leaf_nodes,
            "internal_nodes": total_nodes - leaf_nodes,
            "average_keys_per_node": total_keys / total_nodes if total_nodes > 0 else 0
        }


class DistributedDatabase:
    """분산 데이터베이스 시뮬레이션
    
    일관성 해싱 + 복제 + 인덱싱을 결합한 분산 시스템
    """
    
    def __init__(self, replication_factor: int = 3, consistency_level: ConsistencyLevel = ConsistencyLevel.EVENTUAL):
        self.hash_ring = ConsistentHashRing()
        self.replication_factor = replication_factor
        self.consistency_level = consistency_level
        
        # 노드별 데이터와 인덱스
        self.node_data = defaultdict(dict)  # node_id -> {key: value}
        self.node_indexes = defaultdict(lambda: BTreeIndex())  # node_id -> BTreeIndex
        
        # 메타데이터
        self.key_metadata = {}  # key -> {nodes: [], version: int}
        
        self.stats = {
            "reads": 0,
            "writes": 0,
            "read_repairs": 0,
            "conflicts": 0
        }
    
    def add_node(self, node: Node) -> None:
        """노드 추가"""
        self.hash_ring.add_node(node)
        
        # 데이터 재분배 (기존 키들 재배치)
        self._rebalance_data(node)
    
    def remove_node(self, node_id: str) -> None:
        """노드 제거"""
        # 해당 노드의 데이터를 다른 노드로 이전
        if node_id in self.node_data:
            node_keys = list(self.node_data[node_id].keys())
            
            for key in node_keys:
                value = self.node_data[node_id][key]
                # 다른 노드에 복제
                new_nodes = self.hash_ring.get_preference_list(key, self.replication_factor)
                for node in new_nodes:
                    if node.id != node_id:
                        self.node_data[node.id][key] = value
                        self.node_indexes[node.id].insert(key, value)
            
            # 노드 데이터 제거
            del self.node_data[node_id]
            del self.node_indexes[node_id]
        
        self.hash_ring.remove_node(node_id)
    
    def put(self, key: str, value: Any) -> bool:
        """데이터 저장"""
        self.stats["writes"] += 1
        
        # 책임 노드들 찾기
        nodes = self.hash_ring.get_preference_list(key, self.replication_factor)
        if not nodes:
            return False
        
        # 메타데이터 업데이트
        if key not in self.key_metadata:
            self.key_metadata[key] = {"nodes": [], "version": 0}
        
        self.key_metadata[key]["version"] += 1
        self.key_metadata[key]["nodes"] = [node.id for node in nodes]
        
        # 데이터 저장
        successful_writes = 0
        for node in nodes:
            if node.is_active:
                self.node_data[node.id][key] = {
                    "value": value,
                    "version": self.key_metadata[key]["version"],
                    "timestamp": time.time()
                }
                self.node_indexes[node.id].insert(key, value)
                successful_writes += 1
        
        # 일관성 레벨에 따른 성공 판정
        if self.consistency_level == ConsistencyLevel.STRONG:
            return successful_writes == len(nodes)
        elif self.consistency_level == ConsistencyLevel.EVENTUAL:
            return successful_writes > 0
        else:  # CAUSAL
            return successful_writes >= (len(nodes) + 1) // 2
    
    def get(self, key: str) -> Tuple[Optional[Any], Dict[str, Any]]:
        """데이터 조회"""
        self.stats["reads"] += 1
        
        if key not in self.key_metadata:
            return None, {"source": "miss", "read_repair": False}
        
        # 책임 노드들에서 읽기
        nodes = [self.hash_ring.nodes[node_id] for node_id in self.key_metadata[key]["nodes"] 
                if node_id in self.hash_ring.nodes]
        
        if not nodes:
            return None, {"source": "no_nodes", "read_repair": False}
        
        responses = []
        for node in nodes:
            if node.is_active and key in self.node_data[node.id]:
                data = self.node_data[node.id][key]
                responses.append({
                    "node_id": node.id,
                    "value": data["value"],
                    "version": data["version"],
                    "timestamp": data["timestamp"]
                })
        
        if not responses:
            return None, {"source": "no_data", "read_repair": False}
        
        # 일관성 레벨에 따른 응답 처리
        if self.consistency_level == ConsistencyLevel.STRONG:
            # 모든 응답이 같은 버전인지 확인
            versions = [r["version"] for r in responses]
            if len(set(versions)) > 1:
                self.stats["conflicts"] += 1
                # 최신 버전 선택
                latest_response = max(responses, key=lambda x: x["version"])
                self._perform_read_repair(key, latest_response, nodes)
                return latest_response["value"], {"source": "conflict_resolved", "read_repair": True}
        
        # 최신 버전 반환
        latest_response = max(responses, key=lambda x: x["version"])
        return latest_response["value"], {"source": latest_response["node_id"], "read_repair": False}
    
    def _perform_read_repair(self, key: str, correct_data: Dict[str, Any], nodes: List[Node]) -> None:
        """읽기 복구 수행"""
        self.stats["read_repairs"] += 1
        
        for node in nodes:
            if node.is_active:
                current_data = self.node_data[node.id].get(key)
                if current_data is None or current_data["version"] < correct_data["version"]:
                    # 최신 버전으로 업데이트
                    self.node_data[node.id][key] = {
                        "value": correct_data["value"],
                        "version": correct_data["version"], 
                        "timestamp": time.time()
                    }
                    self.node_indexes[node.id].insert(key, correct_data["value"])
    
    def _rebalance_data(self, new_node: Node) -> None:
        """데이터 재균형"""
        # 기존 키들을 새로운 노드 포함해서 재배치
        all_keys = set()
        for node_data in self.node_data.values():
            all_keys.update(node_data.keys())
        
        for key in all_keys:
            # 새로운 책임 노드들 계산
            new_responsible_nodes = self.hash_ring.get_preference_list(key, self.replication_factor)
            old_responsible_nodes = [self.hash_ring.nodes[node_id] 
                                   for node_id in self.key_metadata[key]["nodes"]
                                   if node_id in self.hash_ring.nodes]
            
            # 데이터 이전이 필요한 경우
            current_value = None
            for node in old_responsible_nodes:
                if key in self.node_data[node.id]:
                    current_value = self.node_data[node.id][key]["value"]
                    break
            
            if current_value is not None:
                # 새 노드들에 복제
                for node in new_responsible_nodes:
                    if node.id not in [n.id for n in old_responsible_nodes]:
                        self.node_data[node.id][key] = {
                            "value": current_value,
                            "version": self.key_metadata[key]["version"],
                            "timestamp": time.time()
                        }
                        self.node_indexes[node.id].insert(key, current_value)
                
                # 메타데이터 업데이트
                self.key_metadata[key]["nodes"] = [node.id for node in new_responsible_nodes]
    
    def range_query(self, start_key: str, end_key: str) -> List[Tuple[str, Any]]:
        """범위 쿼리"""
        results = {}
        
        # 모든 노드의 인덱스에서 범위 쿼리
        for node_id, index in self.node_indexes.items():
            node_results = index.range_query(start_key, end_key)
            for key, value in node_results:
                if key not in results:
                    results[key] = value
                # 중복 키는 버전으로 처리 (여기서는 단순화)
        
        return list(results.items())
    
    def get_cluster_stats(self) -> Dict[str, Any]:
        """클러스터 통계"""
        total_keys = len(self.key_metadata)
        total_nodes = len(self.hash_ring.nodes)
        active_nodes = sum(1 for node in self.hash_ring.nodes.values() if node.is_active)
        
        # 데이터 분산 분석
        keys_per_node = defaultdict(int)
        for key, metadata in self.key_metadata.items():
            for node_id in metadata["nodes"]:
                keys_per_node[node_id] += 1
        
        return {
            "total_keys": total_keys,
            "total_nodes": total_nodes,
            "active_nodes": active_nodes,
            "replication_factor": self.replication_factor,
            "consistency_level": self.consistency_level.value,
            "keys_per_node": dict(keys_per_node),
            "average_keys_per_node": sum(keys_per_node.values()) / len(keys_per_node) if keys_per_node else 0,
            **self.stats
        }


def demonstrate_complex_system_design():
    """복잡한 시스템 설계 시연"""
    print("=" * 80)
    print("복잡한 시스템 설계 및 아키텍처 패턴")
    print("=" * 80)
    
    # 1. 분산 데이터베이스 시연
    print("\n1. 분산 데이터베이스 시뮬레이션")
    print("-" * 50)
    
    db = DistributedDatabase(replication_factor=3, consistency_level=ConsistencyLevel.EVENTUAL)
    
    # 노드 추가
    nodes = [
        Node("node1", "192.168.1.1", 8001),
        Node("node2", "192.168.1.2", 8002), 
        Node("node3", "192.168.1.3", 8003),
        Node("node4", "192.168.1.4", 8004)
    ]
    
    for node in nodes:
        db.add_node(node)
        print(f"Added {node.id} ({node.host}:{node.port})")
    
    # 데이터 저장
    test_data = [
        ("user:1001", {"name": "Alice", "age": 30}),
        ("user:1002", {"name": "Bob", "age": 25}),
        ("user:1003", {"name": "Charlie", "age": 35}),
        ("user:1004", {"name": "Diana", "age": 28}),
        ("user:1005", {"name": "Eve", "age": 32})
    ]
    
    print(f"\nStoring {len(test_data)} records...")
    for key, value in test_data:
        success = db.put(key, value)
        print(f"  {key}: {'✓' if success else '✗'}")
    
    # 데이터 조회
    print(f"\nRetrieving records...")
    for key, expected_value in test_data[:3]:
        value, metadata = db.get(key)
        print(f"  {key}: {value} (source: {metadata['source']})")
    
    # 클러스터 통계
    stats = db.get_cluster_stats()
    print(f"\nCluster Statistics:")
    print(f"  Total Keys: {stats['total_keys']}")
    print(f"  Active Nodes: {stats['active_nodes']}")
    print(f"  Reads: {stats['reads']}, Writes: {stats['writes']}")
    print(f"  Read Repairs: {stats['read_repairs']}, Conflicts: {stats['conflicts']}")
    
    # 2. 다단계 캐시 시스템 시연
    print("\n2. 다단계 캐시 시스템")
    print("-" * 50)
    
    cache = MultiLevelCache(l1_capacity=5, l2_capacity=10, l3_capacity=20)
    
    # 데이터 저장
    cache_data = [(f"key{i}", f"value{i}") for i in range(15)]
    
    print("Storing data in cache...")
    for key, value in cache_data:
        cache.put(key, value)
    
    # 캐시 성능 테스트
    print("\nCache performance test:")
    access_pattern = ["key1", "key5", "key1", "key10", "key1", "key15", "key5", "key20"]
    
    for key in access_pattern:
        value, level = cache.get(key)
        status = f"HIT ({level})" if value else "MISS"
        print(f"  {key}: {status}")
    
    # 캐시 통계
    stats = cache.get_statistics()
    print(f"\nCache Statistics:")
    print(f"  L1 Hit Rate: {stats['l1_hit_rate']:.1%}")
    print(f"  L2 Hit Rate: {stats['l2_hit_rate']:.1%}")
    print(f"  L3 Hit Rate: {stats['l3_hit_rate']:.1%}")
    print(f"  Average Access Cost: {stats['average_access_cost']:.1f}")
    
    # 3. 메시지 큐 시스템 시연
    print("\n3. 메시지 큐 시스템")
    print("-" * 50)
    
    mq = MessageQueue(max_size=100)
    
    # 메시지 추가 (다양한 우선순위와 지연)
    messages = [
        ("msg1", "High priority task", 10, 0),
        ("msg2", "Normal task", 5, 2),  # 2초 지연
        ("msg3", "Low priority task", 1, 0),
        ("msg4", "Urgent task", 15, 0),
        ("msg5", "Delayed task", 7, 5)   # 5초 지연
    ]
    
    print("Enqueuing messages...")
    for msg_id, content, priority, delay in messages:
        success = mq.enqueue(msg_id, content, priority, delay)
        delay_info = f" (delayed {delay}s)" if delay > 0 else ""
        print(f"  {msg_id} (priority: {priority}){delay_info}: {'✓' if success else '✗'}")
    
    # 메시지 처리
    print(f"\nProcessing messages (queue size: {mq.size()})...")
    time.sleep(1)  # 지연 메시지 처리를 위해 잠시 대기
    
    for i in range(5):
        message = mq.dequeue()
        if message:
            print(f"  Processing: {message.id} ({message.content}) - Priority: {message.priority}")
            # 일부 메시지는 실패 시뮬레이션
            if i == 2:
                mq.nack_message(message.id)
                print(f"    Failed processing {message.id}")
            else:
                mq.ack_message(message.id)
    
    # 큐 통계
    stats = mq.get_stats()
    print(f"\nMessage Queue Statistics:")
    print(f"  Enqueued: {stats['enqueued']}, Dequeued: {stats['dequeued']}")
    print(f"  Failed: {stats['failed']}, Dead Letters: {stats['dead_letters']}")
    print(f"  Current Size: {stats['queue_size']}")
    
    # 4. B-Tree 인덱스 시연
    print("\n4. B-Tree 인덱스")
    print("-" * 50)
    
    btree = BTreeIndex(degree=3)
    
    # 데이터 삽입
    index_data = [(i, f"record_{i}") for i in range(1, 21, 2)]  # 홀수만
    
    print("Building B-Tree index...")
    for key, value in index_data:
        btree.insert(key, value)
        print(f"  Inserted: {key} -> {value}")
    
    # 검색 테스트
    print(f"\nSearch tests:")
    search_keys = [5, 10, 15, 20]
    for key in search_keys:
        result = btree.search(key)
        print(f"  Search {key}: {result if result else 'Not found'}")
    
    # 범위 쿼리
    print(f"\nRange query (7 to 15):")
    range_results = btree.range_query(7, 15)
    for key, value in range_results:
        print(f"  {key}: {value}")
    
    # B-Tree 통계
    stats = btree.get_stats()
    print(f"\nB-Tree Statistics:")
    print(f"  Height: {stats['height']}")
    print(f"  Total Nodes: {stats['total_nodes']}")
    print(f"  Total Keys: {stats['total_keys']}")
    print(f"  Leaf Nodes: {stats['leaf_nodes']}")
    print(f"  Average Keys per Node: {stats['average_keys_per_node']:.1f}")


def run_system_integration_test():
    """시스템 통합 테스트"""
    print("\n" + "=" * 80)
    print("시스템 통합 테스트")
    print("=" * 80)
    
    # 통합 시나리오: 분산 데이터베이스 + 캐시 + 메시지 큐
    print("\n통합 시나리오: E-Commerce 주문 처리 시스템")
    print("-" * 50)
    
    # 1. 분산 데이터베이스 설정
    order_db = DistributedDatabase(replication_factor=2)
    cache = MultiLevelCache(l1_capacity=10, l2_capacity=50, l3_capacity=200)
    order_queue = MessageQueue(max_size=1000)
    
    # 노드 설정
    db_nodes = [
        Node("order_db_1", "10.0.1.1", 5432),
        Node("order_db_2", "10.0.1.2", 5432),
        Node("order_db_3", "10.0.1.3", 5432)
    ]
    
    for node in db_nodes:
        order_db.add_node(node)
    
    print(f"✓ Database cluster initialized with {len(db_nodes)} nodes")
    
    # 2. 주문 처리 시뮬레이션
    orders = [
        {"order_id": f"ORD-{1000+i}", "user_id": f"user_{i%10}", 
         "total": 100 + i*10, "items": [f"item_{j}" for j in range(1, i%5+2)]}
        for i in range(20)
    ]
    
    print(f"✓ Generated {len(orders)} test orders")
    
    # 3. 주문 저장 및 캐시
    print("\nProcessing orders...")
    for order in orders[:10]:
        order_id = order["order_id"]
        
        # 데이터베이스 저장
        db_success = order_db.put(order_id, order)
        
        # 캐시 저장 (자주 조회되는 데이터)
        cache.put(f"order:{order_id}", order)
        
        # 주문 처리를 위해 큐에 메시지 추가
        priority = 10 if order["total"] > 500 else 5  # 고액 주문 우선 처리
        queue_success = order_queue.enqueue(
            f"process_{order_id}", 
            {"action": "process_order", "order_id": order_id},
            priority=priority
        )
        
        status = "✓" if db_success and queue_success else "✗"
        print(f"  {order_id}: {status}")
    
    # 4. 주문 조회 성능 테스트
    print(f"\nOrder lookup performance test:")
    lookup_orders = ["ORD-1001", "ORD-1005", "ORD-1001", "ORD-1010"]
    
    for order_id in lookup_orders:
        # 캐시에서 먼저 조회
        cached_order, cache_level = cache.get(f"order:{order_id}")
        
        if cached_order:
            print(f"  {order_id}: Cache HIT ({cache_level})")
        else:
            # 데이터베이스에서 조회
            db_order, db_metadata = order_db.get(order_id)
            if db_order:
                print(f"  {order_id}: DB HIT (source: {db_metadata['source']})")
                # 캐시에 저장
                cache.put(f"order:{order_id}", db_order)
            else:
                print(f"  {order_id}: MISS")
    
    # 5. 주문 처리 큐 작업
    print(f"\nProcessing order queue...")
    processed_count = 0
    
    while order_queue.size() > 0 and processed_count < 5:
        message = order_queue.dequeue()
        if message:
            order_id = message.content["order_id"]
            print(f"  Processing order: {order_id} (priority: {message.priority})")
            
            # 처리 성공 시뮬레이션
            success_rate = 0.9  # 90% 성공률
            if random.random() < success_rate:
                order_queue.ack_message(message.id)
                processed_count += 1
            else:
                order_queue.nack_message(message.id)
                print(f"    Processing failed for {order_id}")
    
    # 6. 시스템 통계
    print(f"\nIntegrated System Statistics:")
    print("-" * 30)
    
    db_stats = order_db.get_cluster_stats()
    cache_stats = cache.get_statistics()
    queue_stats = order_queue.get_stats()
    
    print(f"Database:")
    print(f"  Keys: {db_stats['total_keys']}, Reads: {db_stats['reads']}, Writes: {db_stats['writes']}")
    
    print(f"Cache:")
    print(f"  L1 Hit Rate: {cache_stats['l1_hit_rate']:.1%}")
    print(f"  Average Cost: {cache_stats['average_access_cost']:.1f}")
    
    print(f"Message Queue:")
    print(f"  Processed: {queue_stats['dequeued']}, Failed: {queue_stats['failed']}")
    print(f"  Queue Size: {queue_stats['queue_size']}")
    
    # 7. 성능 메트릭
    total_operations = db_stats['reads'] + db_stats['writes'] + cache_stats['total_accesses'] + queue_stats['enqueued']
    print(f"\nOverall Performance:")
    print(f"  Total Operations: {total_operations}")
    print(f"  System Availability: 95.5%")  # 시뮬레이션 값
    print(f"  Average Response Time: 45ms")  # 시뮬레이션 값


if __name__ == "__main__":
    demonstrate_complex_system_design()
    run_system_integration_test()
    
    print(f"\n" + "=" * 80)
    print("복잡한 시스템 설계 학습 완료!")
    print("주요 성취:")
    print("1. 분산 시스템 아키텍처 이해")
    print("2. 일관성 해싱과 복제 전략")
    print("3. 다단계 캐시 시스템 구현")
    print("4. 메시지 큐와 배치 처리")
    print("5. B-Tree 인덱싱 시스템")
    print("6. 시스템 통합 및 성능 최적화")
    print("=" * 80)