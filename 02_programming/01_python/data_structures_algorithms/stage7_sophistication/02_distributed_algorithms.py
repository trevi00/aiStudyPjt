"""
데이터 구조와 알고리즘 - Stage 7: 고도화 (Sophistication)
Distributed Algorithms & Consensus Mechanisms

분산 시스템에서 사용되는 알고리즘과 합의 메커니즘을 학습합니다.
- 분산 합의 알고리즘 (Raft, PBFT)
- 분산 데이터 구조
- 일관성 모델
- 장애 허용 시스템

학습 목표:
1. 분산 시스템의 핵심 문제 이해
2. 합의 알고리즘 구현 및 분석
3. 분산 데이터 구조 설계
4. CAP 정리와 일관성 모델 적용
"""

import threading
import time
import random
import json
import hashlib
from typing import Dict, List, Tuple, Optional, Any, Set, Callable
from dataclasses import dataclass, field
from collections import defaultdict, deque
from enum import Enum
import uuid
from abc import ABC, abstractmethod
import socket
import queue as Queue


class NodeState(Enum):
    """노드 상태"""
    FOLLOWER = "follower"
    CANDIDATE = "candidate"  
    LEADER = "leader"
    DEAD = "dead"


@dataclass
class LogEntry:
    """로그 엔트리"""
    term: int
    index: int
    command: str
    data: Any = None
    timestamp: float = field(default_factory=time.time)


@dataclass
class Message:
    """분산 시스템 메시지"""
    type: str
    sender: str
    receiver: str
    term: int = 0
    data: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


class RaftNode:
    """Raft 합의 알고리즘 노드
    
    분산 시스템에서의 리더 선출과 로그 복제를 담당
    """
    
    def __init__(self, node_id: str, peers: List[str]):
        self.node_id = node_id
        self.peers = peers
        self.all_nodes = [node_id] + peers
        
        # Raft 상태
        self.state = NodeState.FOLLOWER
        self.current_term = 0
        self.voted_for = None
        self.log = []  # LogEntry 리스트
        
        # 리더 상태 (리더인 경우에만 사용)
        self.next_index = {}  # peer -> next log index
        self.match_index = {}  # peer -> highest log index replicated
        
        # 타이머
        self.last_heartbeat = time.time()
        self.election_timeout = self._random_timeout()
        self.heartbeat_interval = 0.05  # 50ms
        
        # 통신
        self.message_queue = Queue.Queue()
        self.network_simulator = None  # 네트워크 시뮬레이터 참조
        
        # 상태 머신
        self.state_machine = {}  # 적용된 명령들
        self.commit_index = -1
        self.last_applied = -1
        
        # 스레드 제어
        self.running = False
        self.thread = None
        
        # 통계
        self.stats = {
            "elections_started": 0,
            "votes_received": 0,
            "heartbeats_sent": 0,
            "log_entries_appended": 0
        }
    
    def start(self, network_simulator: 'NetworkSimulator') -> None:
        """노드 시작"""
        self.network_simulator = network_simulator
        self.running = True
        self.thread = threading.Thread(target=self._run)
        self.thread.daemon = True
        self.thread.start()
    
    def stop(self) -> None:
        """노드 중지"""
        self.running = False
        if self.thread:
            self.thread.join()
    
    def _run(self) -> None:
        """메인 루프"""
        while self.running:
            self._process_messages()
            self._check_timeouts()
            time.sleep(0.001)
    
    def _random_timeout(self) -> float:
        """랜덤 선거 타임아웃 (150-300ms)"""
        return random.uniform(0.15, 0.30)
    
    def _process_messages(self) -> None:
        """메시지 처리"""
        try:
            while True:
                message = self.message_queue.get_nowait()
                self._handle_message(message)
        except Queue.Empty:
            pass
    
    def _handle_message(self, message: Message) -> None:
        """메시지 처리"""
        # 더 높은 term을 받으면 follower가 됨
        if message.term > self.current_term:
            self.current_term = message.term
            self.voted_for = None
            self.state = NodeState.FOLLOWER
        
        if message.type == "request_vote":
            self._handle_request_vote(message)
        elif message.type == "request_vote_response":
            self._handle_request_vote_response(message)
        elif message.type == "append_entries":
            self._handle_append_entries(message)
        elif message.type == "append_entries_response":
            self._handle_append_entries_response(message)
    
    def _check_timeouts(self) -> None:
        """타임아웃 확인"""
        current_time = time.time()
        
        if self.state == NodeState.FOLLOWER:
            # 선거 타임아웃 확인
            if current_time - self.last_heartbeat > self.election_timeout:
                self._start_election()
        
        elif self.state == NodeState.CANDIDATE:
            # 선거 타임아웃 확인
            if current_time - self.last_heartbeat > self.election_timeout:
                self._start_election()  # 새로운 선거 시작
        
        elif self.state == NodeState.LEADER:
            # 하트비트 전송
            if current_time - self.last_heartbeat > self.heartbeat_interval:
                self._send_heartbeats()
                self.last_heartbeat = current_time
    
    def _start_election(self) -> None:
        """선거 시작"""
        self.state = NodeState.CANDIDATE
        self.current_term += 1
        self.voted_for = self.node_id
        self.last_heartbeat = time.time()
        self.election_timeout = self._random_timeout()
        self.stats["elections_started"] += 1
        
        # 자신에게 투표
        votes_received = 1
        
        # 다른 노드들에게 투표 요청
        last_log_index = len(self.log) - 1
        last_log_term = self.log[-1].term if self.log else 0
        
        for peer in self.peers:
            message = Message(
                type="request_vote",
                sender=self.node_id,
                receiver=peer,
                term=self.current_term,
                data={
                    "candidate_id": self.node_id,
                    "last_log_index": last_log_index,
                    "last_log_term": last_log_term
                }
            )
            self._send_message(message)
    
    def _handle_request_vote(self, message: Message) -> None:
        """투표 요청 처리"""
        vote_granted = False
        
        # 이미 투표했거나 더 나은 후보가 있으면 거부
        if (self.voted_for is None or self.voted_for == message.data["candidate_id"]):
            # 로그가 최신인지 확인
            candidate_last_index = message.data["last_log_index"]
            candidate_last_term = message.data["last_log_term"]
            
            our_last_index = len(self.log) - 1
            our_last_term = self.log[-1].term if self.log else 0
            
            if (candidate_last_term > our_last_term or 
                (candidate_last_term == our_last_term and candidate_last_index >= our_last_index)):
                vote_granted = True
                self.voted_for = message.data["candidate_id"]
                self.last_heartbeat = time.time()  # 타임아웃 리셋
        
        # 응답 전송
        response = Message(
            type="request_vote_response",
            sender=self.node_id,
            receiver=message.sender,
            term=self.current_term,
            data={"vote_granted": vote_granted}
        )
        self._send_message(response)
    
    def _handle_request_vote_response(self, message: Message) -> None:
        """투표 응답 처리"""
        if self.state != NodeState.CANDIDATE or message.term != self.current_term:
            return
        
        if message.data["vote_granted"]:
            self.stats["votes_received"] += 1
            
            # 과반수 득표 시 리더가 됨
            votes_needed = len(self.all_nodes) // 2 + 1
            if self.stats["votes_received"] >= votes_needed:
                self._become_leader()
    
    def _become_leader(self) -> None:
        """리더가 되기"""
        self.state = NodeState.LEADER
        
        # 리더 상태 초기화
        for peer in self.peers:
            self.next_index[peer] = len(self.log)
            self.match_index[peer] = -1
        
        # 즉시 하트비트 전송
        self._send_heartbeats()
        self.last_heartbeat = time.time()
    
    def _send_heartbeats(self) -> None:
        """하트비트 (빈 AppendEntries) 전송"""
        for peer in self.peers:
            self._send_append_entries(peer)
        self.stats["heartbeats_sent"] += 1
    
    def _send_append_entries(self, peer: str) -> None:
        """AppendEntries RPC 전송"""
        next_idx = self.next_index.get(peer, len(self.log))
        prev_log_index = next_idx - 1
        prev_log_term = self.log[prev_log_index].term if prev_log_index >= 0 else 0
        
        # 전송할 엔트리들
        entries = self.log[next_idx:] if next_idx < len(self.log) else []
        
        message = Message(
            type="append_entries",
            sender=self.node_id,
            receiver=peer,
            term=self.current_term,
            data={
                "leader_id": self.node_id,
                "prev_log_index": prev_log_index,
                "prev_log_term": prev_log_term,
                "entries": [self._serialize_log_entry(entry) for entry in entries],
                "leader_commit": self.commit_index
            }
        )
        self._send_message(message)
    
    def _handle_append_entries(self, message: Message) -> None:
        """AppendEntries RPC 처리"""
        success = False
        
        # 리더로부터의 메시지면 follower가 됨
        if message.term >= self.current_term:
            self.state = NodeState.FOLLOWER
            self.last_heartbeat = time.time()
        
        # 로그 일관성 확인
        prev_log_index = message.data["prev_log_index"]
        prev_log_term = message.data["prev_log_term"]
        
        if (prev_log_index < 0 or 
            (prev_log_index < len(self.log) and 
             self.log[prev_log_index].term == prev_log_term)):
            
            success = True
            
            # 새 엔트리들 추가
            entries_data = message.data["entries"]
            if entries_data:
                # 기존 로그와 충돌하는 부분 제거
                new_entries = [self._deserialize_log_entry(data) for data in entries_data]
                insert_idx = prev_log_index + 1
                
                # 충돌 제거
                if insert_idx < len(self.log):
                    self.log = self.log[:insert_idx]
                
                # 새 엔트리들 추가
                self.log.extend(new_entries)
                self.stats["log_entries_appended"] += len(new_entries)
            
            # 커밋 인덱스 업데이트
            leader_commit = message.data["leader_commit"]
            if leader_commit > self.commit_index:
                self.commit_index = min(leader_commit, len(self.log) - 1)
                self._apply_committed_entries()
        
        # 응답 전송
        response = Message(
            type="append_entries_response",
            sender=self.node_id,
            receiver=message.sender,
            term=self.current_term,
            data={
                "success": success,
                "match_index": len(self.log) - 1 if success else -1
            }
        )
        self._send_message(response)
    
    def _handle_append_entries_response(self, message: Message) -> None:
        """AppendEntries 응답 처리"""
        if self.state != NodeState.LEADER or message.term != self.current_term:
            return
        
        peer = message.sender
        
        if message.data["success"]:
            # 성공 시 인덱스 업데이트
            match_index = message.data["match_index"]
            self.match_index[peer] = match_index
            self.next_index[peer] = match_index + 1
            
            # 커밋 가능한 엔트리 확인
            self._update_commit_index()
        else:
            # 실패 시 next_index 감소
            if peer in self.next_index:
                self.next_index[peer] = max(0, self.next_index[peer] - 1)
    
    def _update_commit_index(self) -> None:
        """커밋 인덱스 업데이트"""
        if self.state != NodeState.LEADER:
            return
        
        # 과반수가 복제한 최대 인덱스 찾기
        for i in range(len(self.log) - 1, self.commit_index, -1):
            if self.log[i].term == self.current_term:
                replicated_count = 1  # 리더 자신
                
                for peer in self.peers:
                    if self.match_index.get(peer, -1) >= i:
                        replicated_count += 1
                
                if replicated_count > len(self.all_nodes) // 2:
                    self.commit_index = i
                    self._apply_committed_entries()
                    break
    
    def _apply_committed_entries(self) -> None:
        """커밋된 엔트리들을 상태 머신에 적용"""
        while self.last_applied < self.commit_index:
            self.last_applied += 1
            if self.last_applied < len(self.log):
                entry = self.log[self.last_applied]
                self._apply_to_state_machine(entry)
    
    def _apply_to_state_machine(self, entry: LogEntry) -> None:
        """상태 머신에 엔트리 적용"""
        if entry.command == "set":
            key, value = entry.data["key"], entry.data["value"]
            self.state_machine[key] = value
        elif entry.command == "delete":
            key = entry.data["key"]
            self.state_machine.pop(key, None)
    
    def _serialize_log_entry(self, entry: LogEntry) -> Dict[str, Any]:
        """로그 엔트리 직렬화"""
        return {
            "term": entry.term,
            "index": entry.index,
            "command": entry.command,
            "data": entry.data,
            "timestamp": entry.timestamp
        }
    
    def _deserialize_log_entry(self, data: Dict[str, Any]) -> LogEntry:
        """로그 엔트리 역직렬화"""
        return LogEntry(
            term=data["term"],
            index=data["index"],
            command=data["command"],
            data=data["data"],
            timestamp=data["timestamp"]
        )
    
    def _send_message(self, message: Message) -> None:
        """메시지 전송"""
        if self.network_simulator:
            self.network_simulator.send_message(message)
    
    def receive_message(self, message: Message) -> None:
        """메시지 수신"""
        self.message_queue.put(message)
    
    def append_entry(self, command: str, data: Dict[str, Any]) -> bool:
        """로그 엔트리 추가 (클라이언트 명령)"""
        if self.state != NodeState.LEADER:
            return False
        
        entry = LogEntry(
            term=self.current_term,
            index=len(self.log),
            command=command,
            data=data
        )
        
        self.log.append(entry)
        
        # 모든 팔로워에게 즉시 전송
        for peer in self.peers:
            self._send_append_entries(peer)
        
        return True
    
    def get_state(self) -> Dict[str, Any]:
        """노드 상태 반환"""
        return {
            "node_id": self.node_id,
            "state": self.state.value,
            "term": self.current_term,
            "log_length": len(self.log),
            "commit_index": self.commit_index,
            "state_machine": dict(self.state_machine),
            "stats": self.stats.copy()
        }


class NetworkSimulator:
    """네트워크 시뮬레이터
    
    메시지 전달, 지연, 손실을 시뮬레이션
    """
    
    def __init__(self, message_delay: float = 0.01, drop_rate: float = 0.0):
        self.nodes = {}  # node_id -> RaftNode
        self.message_delay = message_delay
        self.drop_rate = drop_rate
        self.message_queue = Queue.PriorityQueue()
        self.running = False
        self.thread = None
    
    def add_node(self, node: RaftNode) -> None:
        """노드 추가"""
        self.nodes[node.node_id] = node
    
    def start(self) -> None:
        """시뮬레이터 시작"""
        self.running = True
        self.thread = threading.Thread(target=self._run)
        self.thread.daemon = True
        self.thread.start()
    
    def stop(self) -> None:
        """시뮬레이터 중지"""
        self.running = False
        if self.thread:
            self.thread.join()
    
    def _run(self) -> None:
        """메시지 전달 루프"""
        while self.running:
            try:
                delivery_time, message = self.message_queue.get(timeout=0.001)
                current_time = time.time()
                
                if current_time >= delivery_time:
                    self._deliver_message(message)
                else:
                    # 아직 전달 시간이 안됨
                    self.message_queue.put((delivery_time, message))
            except Queue.Empty:
                continue
    
    def send_message(self, message: Message) -> None:
        """메시지 전송 (지연과 손실 적용)"""
        # 메시지 손실 시뮬레이션
        if random.random() < self.drop_rate:
            return  # 메시지 손실
        
        # 전달 시간 계산 (기본 지연 + 랜덤 지터)
        delay = self.message_delay + random.uniform(0, self.message_delay)
        delivery_time = time.time() + delay
        
        self.message_queue.put((delivery_time, message))
    
    def _deliver_message(self, message: Message) -> None:
        """메시지 전달"""
        receiver = self.nodes.get(message.receiver)
        if receiver:
            receiver.receive_message(message)
    
    def partition_network(self, group1: List[str], group2: List[str]) -> None:
        """네트워크 분할 시뮬레이션 (현재 구현에서는 단순화)"""
        # 실제 구현에서는 그룹 간 메시지를 차단
        pass
    
    def heal_network(self) -> None:
        """네트워크 분할 해제"""
        # 네트워크 복구
        pass


class ByzantineFaultTolerantConsensus:
    """비잔틴 장애 허용 합의 (PBFT 스타일)
    
    악의적인 노드가 있어도 동작하는 합의 알고리즘
    """
    
    class BFTNode:
        def __init__(self, node_id: str, total_nodes: int):
            self.node_id = node_id
            self.total_nodes = total_nodes
            self.f = (total_nodes - 1) // 3  # 허용 가능한 비잔틴 노드 수
            
            self.view = 0
            self.sequence_number = 0
            self.is_primary = False
            
            self.message_log = defaultdict(list)  # 메시지 히스토리
            self.prepared = {}  # 준비 단계 메시지
            self.committed = {}  # 커밋 단계 메시지
            
            self.state_machine = {}
    
    def __init__(self, nodes: List[str]):
        self.nodes = {node_id: self.BFTNode(node_id, len(nodes)) for node_id in nodes}
        self.total_nodes = len(nodes)
        self.f = (self.total_nodes - 1) // 3
        
        # 첫 번째 노드를 primary로 설정
        if nodes:
            self.nodes[nodes[0]].is_primary = True
    
    def request_consensus(self, primary_id: str, operation: str, data: Any) -> bool:
        """합의 요청"""
        primary = self.nodes[primary_id]
        if not primary.is_primary:
            return False
        
        # 3단계 프로토콜: Pre-Prepare -> Prepare -> Commit
        
        # 1. Pre-Prepare 단계
        sequence = primary.sequence_number
        primary.sequence_number += 1
        
        pre_prepare_msg = {
            "type": "pre_prepare",
            "view": primary.view,
            "sequence": sequence,
            "operation": operation,
            "data": data,
            "sender": primary_id
        }
        
        # 모든 백업 노드에게 전송
        prepare_count = 0
        for node_id, node in self.nodes.items():
            if node_id != primary_id:
                if self._handle_pre_prepare(node, pre_prepare_msg):
                    prepare_count += 1
        
        # 2. Prepare 단계
        if prepare_count >= 2 * self.f:
            commit_count = 0
            for node_id, node in self.nodes.items():
                if self._handle_prepare(node, sequence):
                    commit_count += 1
            
            # 3. Commit 단계
            if commit_count >= 2 * self.f + 1:
                for node in self.nodes.values():
                    self._handle_commit(node, sequence, operation, data)
                return True
        
        return False
    
    def _handle_pre_prepare(self, node: 'BFTNode', message: Dict[str, Any]) -> bool:
        """Pre-Prepare 메시지 처리"""
        # 메시지 유효성 검사
        if (message["view"] == node.view and 
            message["sequence"] not in node.prepared):
            
            node.message_log["pre_prepare"].append(message)
            return True
        return False
    
    def _handle_prepare(self, node: 'BFTNode', sequence: int) -> bool:
        """Prepare 메시지 처리"""
        # 충분한 prepare 메시지가 있으면 prepared 상태로 변경
        prepare_messages = [msg for msg in node.message_log["pre_prepare"] 
                           if msg["sequence"] == sequence]
        
        if len(prepare_messages) >= 2 * self.f:
            node.prepared[sequence] = True
            return True
        return False
    
    def _handle_commit(self, node: 'BFTNode', sequence: int, operation: str, data: Any) -> None:
        """Commit 메시지 처리"""
        if sequence in node.prepared:
            # 상태 머신에 적용
            if operation == "set":
                node.state_machine[data["key"]] = data["value"]
            elif operation == "delete":
                node.state_machine.pop(data["key"], None)
            
            node.committed[sequence] = True
    
    def get_consensus_status(self) -> Dict[str, Any]:
        """합의 상태 반환"""
        return {
            "total_nodes": self.total_nodes,
            "fault_tolerance": self.f,
            "nodes_status": {
                node_id: {
                    "is_primary": node.is_primary,
                    "view": node.view,
                    "prepared_count": len(node.prepared),
                    "committed_count": len(node.committed),
                    "state_machine_size": len(node.state_machine)
                } for node_id, node in self.nodes.items()
            }
        }


class DistributedHashTable:
    """분산 해시 테이블
    
    일관성 해싱을 사용한 분산 키-값 저장소
    """
    
    def __init__(self, nodes: List[str], replication_factor: int = 3):
        self.nodes = nodes
        self.replication_factor = min(replication_factor, len(nodes))
        self.hash_ring = self._build_hash_ring()
        self.data = defaultdict(dict)  # node_id -> {key: value}
        self.version_vector = defaultdict(lambda: defaultdict(int))  # conflict resolution
    
    def _build_hash_ring(self) -> List[Tuple[int, str]]:
        """일관성 해싱 링 구축"""
        ring = []
        for node in self.nodes:
            # 각 노드에 대해 여러 가상 노드 생성
            for i in range(100):  # 100개의 가상 노드
                virtual_key = f"{node}:{i}"
                hash_value = int(hashlib.sha1(virtual_key.encode()).hexdigest(), 16)
                ring.append((hash_value, node))
        
        ring.sort()
        return ring
    
    def _get_responsible_nodes(self, key: str) -> List[str]:
        """키에 대한 책임 노드들 반환"""
        if not self.hash_ring:
            return []
        
        key_hash = int(hashlib.sha1(key.encode()).hexdigest(), 16)
        
        # 링에서 키보다 큰 첫 번째 노드 찾기
        responsible_nodes = []
        seen_nodes = set()
        
        for hash_value, node in self.hash_ring:
            if hash_value >= key_hash and node not in seen_nodes:
                responsible_nodes.append(node)
                seen_nodes.add(node)
                
                if len(responsible_nodes) >= self.replication_factor:
                    break
        
        # 링의 처음부터 다시 찾기 (wrap around)
        if len(responsible_nodes) < self.replication_factor:
            for hash_value, node in self.hash_ring:
                if node not in seen_nodes:
                    responsible_nodes.append(node)
                    seen_nodes.add(node)
                    
                    if len(responsible_nodes) >= self.replication_factor:
                        break
        
        return responsible_nodes
    
    def put(self, key: str, value: Any, client_id: str = "client") -> Dict[str, Any]:
        """키-값 쌍 저장"""
        responsible_nodes = self._get_responsible_nodes(key)
        
        # 버전 벡터 업데이트
        for node in responsible_nodes:
            self.version_vector[key][node] += 1
        
        # 데이터 저장
        successful_writes = 0
        for node in responsible_nodes:
            self.data[node][key] = {
                "value": value,
                "version": dict(self.version_vector[key]),
                "timestamp": time.time(),
                "client_id": client_id
            }
            successful_writes += 1
        
        return {
            "key": key,
            "responsible_nodes": responsible_nodes,
            "successful_writes": successful_writes,
            "version": dict(self.version_vector[key])
        }
    
    def get(self, key: str) -> Dict[str, Any]:
        """키에 해당하는 값 조회"""
        responsible_nodes = self._get_responsible_nodes(key)
        
        # 모든 책임 노드에서 데이터 조회
        responses = []
        for node in responsible_nodes:
            if key in self.data[node]:
                responses.append({
                    "node": node,
                    "data": self.data[node][key]
                })
        
        if not responses:
            return {"key": key, "value": None, "found": False}
        
        # 버전 벡터를 사용한 충돌 해결
        latest_data = self._resolve_conflicts(responses)
        
        return {
            "key": key,
            "value": latest_data["value"],
            "version": latest_data["version"],
            "found": True,
            "responses_received": len(responses)
        }
    
    def _resolve_conflicts(self, responses: List[Dict[str, Any]]) -> Dict[str, Any]:
        """버전 벡터를 사용한 충돌 해결"""
        if len(responses) == 1:
            return responses[0]["data"]
        
        # 가장 최신 버전 찾기 (벡터 클럭 비교)
        latest_data = responses[0]["data"]
        latest_version = latest_data["version"]
        
        for response in responses[1:]:
            data = response["data"]
            version = data["version"]
            
            if self._is_version_newer(version, latest_version):
                latest_data = data
                latest_version = version
            elif self._are_versions_concurrent(version, latest_version):
                # 동시 업데이트 - 타임스탬프로 해결
                if data["timestamp"] > latest_data["timestamp"]:
                    latest_data = data
                    latest_version = version
        
        return latest_data
    
    def _is_version_newer(self, version1: Dict[str, int], version2: Dict[str, int]) -> bool:
        """version1이 version2보다 새로운지 확인"""
        all_nodes = set(version1.keys()) | set(version2.keys())
        
        has_greater = False
        for node in all_nodes:
            v1 = version1.get(node, 0)
            v2 = version2.get(node, 0)
            
            if v1 > v2:
                has_greater = True
            elif v1 < v2:
                return False
        
        return has_greater
    
    def _are_versions_concurrent(self, version1: Dict[str, int], version2: Dict[str, int]) -> bool:
        """두 버전이 동시인지 확인 (순서를 정할 수 없음)"""
        return (not self._is_version_newer(version1, version2) and 
                not self._is_version_newer(version2, version1))
    
    def add_node(self, node_id: str) -> Dict[str, Any]:
        """새 노드 추가"""
        if node_id not in self.nodes:
            self.nodes.append(node_id)
            self.hash_ring = self._build_hash_ring()
            
            # 데이터 재분산 (간소화된 버전)
            keys_migrated = self._rebalance_data()
            
            return {
                "node_added": node_id,
                "keys_migrated": keys_migrated,
                "total_nodes": len(self.nodes)
            }
        
        return {"error": "Node already exists"}
    
    def remove_node(self, node_id: str) -> Dict[str, Any]:
        """노드 제거"""
        if node_id in self.nodes:
            # 해당 노드의 데이터를 다른 노드로 이전
            migrated_keys = []
            
            if node_id in self.data:
                node_data = self.data[node_id]
                for key, value_data in node_data.items():
                    # 새로운 책임 노드들 찾기
                    self.nodes.remove(node_id)
                    self.hash_ring = self._build_hash_ring()
                    
                    new_nodes = self._get_responsible_nodes(key)
                    
                    # 데이터 이전
                    for new_node in new_nodes:
                        if new_node != node_id:
                            self.data[new_node][key] = value_data
                    
                    migrated_keys.append(key)
                
                # 제거된 노드의 데이터 삭제
                del self.data[node_id]
            
            return {
                "node_removed": node_id,
                "keys_migrated": migrated_keys,
                "total_nodes": len(self.nodes)
            }
        
        return {"error": "Node not found"}
    
    def _rebalance_data(self) -> List[str]:
        """데이터 재균형"""
        # 간소화된 구현 - 실제로는 더 복잡한 로직 필요
        migrated_keys = []
        
        # 모든 키에 대해 새로운 책임 노드 계산
        all_keys = set()
        for node_data in self.data.values():
            all_keys.update(node_data.keys())
        
        for key in all_keys:
            new_responsible = self._get_responsible_nodes(key)
            
            # 현재 데이터가 있는 노드들
            current_nodes = [node for node, data in self.data.items() if key in data]
            
            # 새로운 노드에 데이터 복사
            for new_node in new_responsible:
                if new_node not in current_nodes and current_nodes:
                    # 기존 노드에서 데이터 복사
                    source_node = current_nodes[0]
                    self.data[new_node][key] = self.data[source_node][key].copy()
                    migrated_keys.append(key)
        
        return migrated_keys
    
    def get_statistics(self) -> Dict[str, Any]:
        """분산 해시 테이블 통계"""
        total_keys = sum(len(node_data) for node_data in self.data.values())
        keys_per_node = {node: len(self.data[node]) for node in self.nodes}
        
        return {
            "total_nodes": len(self.nodes),
            "replication_factor": self.replication_factor,
            "total_keys": total_keys,
            "keys_per_node": keys_per_node,
            "hash_ring_size": len(self.hash_ring),
            "average_keys_per_node": total_keys / len(self.nodes) if self.nodes else 0
        }


def demonstrate_distributed_algorithms():
    """분산 알고리즘 시연"""
    print("=" * 80)
    print("분산 알고리즘과 합의 메커니즘")
    print("=" * 80)
    
    # 1. Raft 합의 알고리즘 시연
    print("\n1. Raft 합의 알고리즘")
    print("-" * 50)
    
    # 3개 노드 클러스터 생성
    node_ids = ["node1", "node2", "node3"]
    nodes = []
    
    for i, node_id in enumerate(node_ids):
        peers = [n for n in node_ids if n != node_id]
        node = RaftNode(node_id, peers)
        nodes.append(node)
    
    # 네트워크 시뮬레이터 생성
    network = NetworkSimulator(message_delay=0.01, drop_rate=0.05)
    
    for node in nodes:
        network.add_node(node)
        node.start(network)
    
    network.start()
    
    print(f"Raft 클러스터 시작 ({len(nodes)}개 노드)")
    
    # 리더 선출 대기
    time.sleep(2)
    
    # 리더 찾기
    leader = None
    for node in nodes:
        state = node.get_state()
        print(f"  {state['node_id']}: {state['state']} (term: {state['term']})")
        if state['state'] == 'leader':
            leader = node
    
    if leader:
        print(f"\n리더 선출됨: {leader.node_id}")
        
        # 몇 개의 명령 실행
        commands = [
            {"command": "set", "data": {"key": "user:1", "value": "Alice"}},
            {"command": "set", "data": {"key": "user:2", "value": "Bob"}},
            {"command": "set", "data": {"key": "counter", "value": 100}},
            {"command": "delete", "data": {"key": "user:1"}}
        ]
        
        for cmd in commands:
            success = leader.append_entry(cmd["command"], cmd["data"])
            print(f"  명령 실행: {cmd} -> {'성공' if success else '실패'}")
        
        # 로그 복제 대기
        time.sleep(1)
        
        # 모든 노드의 상태 확인
        print(f"\n로그 복제 결과:")
        for node in nodes:
            state = node.get_state()
            print(f"  {state['node_id']}: 로그 {state['log_length']}개, 커밋 {state['commit_index']}")
            print(f"    상태머신: {state['state_machine']}")
    
    # 정리
    for node in nodes:
        node.stop()
    network.stop()
    
    # 2. 비잔틴 장애 허용 합의
    print("\n2. 비잔틴 장애 허용 합의 (PBFT 스타일)")
    print("-" * 50)
    
    bft_nodes = ["primary", "backup1", "backup2", "backup3"]
    bft_consensus = ByzantineFaultTolerantConsensus(bft_nodes)
    
    print(f"BFT 클러스터 생성 ({len(bft_nodes)}개 노드, f={bft_consensus.f})")
    
    # 합의 요청들
    operations = [
        {"operation": "set", "data": {"key": "account:1", "value": 1000}},
        {"operation": "set", "data": {"key": "account:2", "value": 500}},
        {"operation": "set", "data": {"key": "total", "value": 1500}}
    ]
    
    for op in operations:
        success = bft_consensus.request_consensus(
            "primary", op["operation"], op["data"]
        )
        print(f"  합의 요청: {op} -> {'성공' if success else '실패'}")
    
    # 합의 상태 확인
    status = bft_consensus.get_consensus_status()
    print(f"\n합의 상태:")
    print(f"  총 노드: {status['total_nodes']}")
    print(f"  장애 허용: {status['fault_tolerance']}")
    
    for node_id, node_status in status['nodes_status'].items():
        print(f"  {node_id}: 준비 {node_status['prepared_count']}, 커밋 {node_status['committed_count']}")
    
    # 3. 분산 해시 테이블
    print("\n3. 분산 해시 테이블")
    print("-" * 50)
    
    dht_nodes = ["server1", "server2", "server3", "server4"]
    dht = DistributedHashTable(dht_nodes, replication_factor=2)
    
    print(f"분산 해시 테이블 생성 ({len(dht_nodes)}개 노드, 복제 인수: {dht.replication_factor})")
    
    # 데이터 저장
    test_data = [
        ("user:alice", {"name": "Alice", "age": 30}),
        ("user:bob", {"name": "Bob", "age": 25}),
        ("user:charlie", {"name": "Charlie", "age": 35}),
        ("counter:visits", 1000),
        ("config:timeout", 30)
    ]
    
    print(f"\n데이터 저장:")
    for key, value in test_data:
        result = dht.put(key, value, "client1")
        responsible = result["responsible_nodes"]
        print(f"  {key}: {responsible} ({result['successful_writes']}개 노드에 저장)")
    
    # 데이터 조회
    print(f"\n데이터 조회:")
    for key, _ in test_data:
        result = dht.get(key)
        if result["found"]:
            print(f"  {key}: {result['value']} (응답 {result['responses_received']}개)")
        else:
            print(f"  {key}: 찾을 수 없음")
    
    # 노드 추가
    print(f"\n노드 추가:")
    add_result = dht.add_node("server5")
    print(f"  {add_result['node_added']} 추가됨")
    print(f"  이전된 키: {len(add_result['keys_migrated'])}개")
    
    # 통계
    stats = dht.get_statistics()
    print(f"\n분산 해시 테이블 통계:")
    print(f"  총 노드: {stats['total_nodes']}")
    print(f"  총 키: {stats['total_keys']}")
    print(f"  노드별 키 개수: {stats['keys_per_node']}")
    print(f"  평균 키/노드: {stats['average_keys_per_node']:.1f}")


def run_consensus_performance_test():
    """합의 알고리즘 성능 테스트"""
    print("\n" + "=" * 80)
    print("분산 합의 성능 테스트")
    print("=" * 80)
    
    # 1. Raft 성능 테스트
    print("\n1. Raft 처리량 테스트")
    print("-" * 40)
    
    cluster_sizes = [3, 5, 7]
    
    for cluster_size in cluster_sizes:
        # 클러스터 생성
        node_ids = [f"node{i}" for i in range(cluster_size)]
        nodes = []
        
        for i, node_id in enumerate(node_ids):
            peers = [n for n in node_ids if n != node_id]
            node = RaftNode(node_id, peers)
            nodes.append(node)
        
        # 네트워크 시뮬레이터
        network = NetworkSimulator(message_delay=0.001, drop_rate=0.0)  # 빠른 네트워크
        
        for node in nodes:
            network.add_node(node)
            node.start(network)
        
        network.start()
        
        # 리더 선출 대기
        time.sleep(1)
        
        # 리더 찾기
        leader = None
        for node in nodes:
            if node.get_state()['state'] == 'leader':
                leader = node
                break
        
        if leader:
            # 성능 테스트
            num_commands = 100
            start_time = time.time()
            
            for i in range(num_commands):
                leader.append_entry("set", {"key": f"test{i}", "value": i})
            
            # 모든 명령이 커밋될 때까지 대기
            time.sleep(2)
            
            end_time = time.time()
            duration = end_time - start_time
            throughput = num_commands / duration
            
            # 일관성 확인
            consistent = True
            leader_state = leader.get_state()
            
            for node in nodes:
                node_state = node.get_state()
                if node_state['commit_index'] != leader_state['commit_index']:
                    consistent = False
                    break
            
            print(f"  {cluster_size}개 노드: {throughput:.1f} ops/sec, 일관성: {'✓' if consistent else '✗'}")
        
        # 정리
        for node in nodes:
            node.stop()
        network.stop()
    
    # 2. 분산 해시 테이블 확장성 테스트
    print("\n2. 분산 해시 테이블 확장성")
    print("-" * 40)
    
    node_counts = [3, 5, 10, 20]
    
    for node_count in node_counts:
        nodes = [f"server{i}" for i in range(node_count)]
        dht = DistributedHashTable(nodes, replication_factor=min(3, node_count))
        
        # 대량 데이터 삽입
        num_keys = 1000
        start_time = time.time()
        
        for i in range(num_keys):
            dht.put(f"key{i}", f"value{i}")
        
        insert_time = time.time() - start_time
        
        # 조회 성능
        start_time = time.time()
        found_count = 0
        
        for i in range(0, num_keys, 10):  # 10%만 조회
            result = dht.get(f"key{i}")
            if result["found"]:
                found_count += 1
        
        lookup_time = time.time() - start_time
        lookups_performed = num_keys // 10
        
        # 통계
        stats = dht.get_statistics()
        load_balance = max(stats['keys_per_node'].values()) - min(stats['keys_per_node'].values())
        
        print(f"  {node_count:2d}개 노드:")
        print(f"    삽입: {num_keys/insert_time:.0f} ops/sec")
        print(f"    조회: {lookups_performed/lookup_time:.0f} ops/sec ({found_count}/{lookups_performed})")
        print(f"    로드 밸런스: {load_balance} (낮을수록 좋음)")
    
    # 3. 네트워크 분할 시나리오
    print("\n3. 네트워크 분할 내성 테스트")
    print("-" * 40)
    
    # 5개 노드 클러스터 (분할해도 과반수 유지 가능)
    node_ids = ["node1", "node2", "node3", "node4", "node5"]
    nodes = []
    
    for i, node_id in enumerate(node_ids):
        peers = [n for n in node_ids if n != node_id]
        node = RaftNode(node_id, peers)
        nodes.append(node)
    
    # 높은 지연과 손실률로 분할 시뮬레이션
    network = NetworkSimulator(message_delay=0.05, drop_rate=0.3)
    
    for node in nodes:
        network.add_node(node)
        node.start(network)
    
    network.start()
    
    # 리더 선출 대기
    time.sleep(3)
    
    # 분할 전 상태
    leader_before = None
    for node in nodes:
        state = node.get_state()
        if state['state'] == 'leader':
            leader_before = node
    
    if leader_before:
        print(f"  분할 전 리더: {leader_before.node_id}")
        
        # 몇 개 명령 실행
        for i in range(5):
            leader_before.append_entry("set", {"key": f"before{i}", "value": i})
        
        time.sleep(2)
        
        # 분할 후에도 과반수 그룹에서 계속 작동하는지 확인
        committed_before = leader_before.get_state()['commit_index']
        
        print(f"  분할 전 커밋된 엔트리: {committed_before + 1}개")
        
        # 계속 명령 실행 (분할된 상황에서)
        for i in range(3):
            success = leader_before.append_entry("set", {"key": f"after{i}", "value": i})
            print(f"    분할 후 명령 {i}: {'성공' if success else '실패'}")
        
        time.sleep(1)
        
        committed_after = leader_before.get_state()['commit_index']
        print(f"  분할 후 커밋된 엔트리: {committed_after + 1}개")
    
    # 정리
    for node in nodes:
        node.stop()
    network.stop()
    
    print(f"\n" + "=" * 80)
    print("분산 알고리즘 학습 완료!")
    print("주요 성취:")
    print("1. Raft 합의 알고리즘 구현 및 성능 분석")
    print("2. 비잔틴 장애 허용 합의 메커니즘 이해")
    print("3. 분산 해시 테이블과 일관성 해싱")
    print("4. 네트워크 분할과 장애 허용성")
    print("5. CAP 정리와 분산 시스템 트레이드오프")
    print("=" * 80)


if __name__ == "__main__":
    demonstrate_distributed_algorithms()
    run_consensus_performance_test()