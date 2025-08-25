"""
Python 1-2주차 실습 프로젝트 (Practice Projects)

이 모듈에서는 1-2주차에서 학습한 내용들을 종합하여
실제 프로젝트들을 구현해봅니다.

포함된 프로젝트:
1. 계산기 프로그램
2. 숫자 맞추기 게임 
3. 파일 입출력 프로그램
4. 간단한 RPG 게임 (텍스트 기반)
5. 할일 목록 관리자
"""

import random
import json
import os
from datetime import datetime
from typing import List, Dict, Optional

# ============================================================================
# 프로젝트 1: 고급 계산기
# ============================================================================

class AdvancedCalculator:
    """고급 계산기 클래스"""
    
    def __init__(self):
        self.history = []
    
    def add(self, a: float, b: float) -> float:
        """덧셈"""
        result = a + b
        self._add_to_history(f"{a} + {b}", result)
        return result
    
    def subtract(self, a: float, b: float) -> float:
        """뺄셈"""
        result = a - b
        self._add_to_history(f"{a} - {b}", result)
        return result
    
    def multiply(self, a: float, b: float) -> float:
        """곱셈"""
        result = a * b
        self._add_to_history(f"{a} * {b}", result)
        return result
    
    def divide(self, a: float, b: float) -> float:
        """나눗셈"""
        if b == 0:
            raise ValueError("0으로 나눌 수 없습니다")
        result = a / b
        self._add_to_history(f"{a} / {b}", result)
        return result
    
    def power(self, base: float, exponent: float) -> float:
        """거듭제곱"""
        result = base ** exponent
        self._add_to_history(f"{base} ^ {exponent}", result)
        return result
    
    def sqrt(self, x: float) -> float:
        """제곱근"""
        if x < 0:
            raise ValueError("음수의 제곱근은 계산할 수 없습니다")
        result = x ** 0.5
        self._add_to_history(f"√{x}", result)
        return result
    
    def factorial(self, n: int) -> int:
        """팩토리얼"""
        if not isinstance(n, int) or n < 0:
            raise ValueError("음이 아닌 정수만 입력할 수 있습니다")
        
        if n == 0 or n == 1:
            result = 1
        else:
            result = 1
            for i in range(2, n + 1):
                result *= i
        
        self._add_to_history(f"{n}!", result)
        return result
    
    def _add_to_history(self, expression: str, result: float):
        """계산 기록 추가"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.history.append({
            "timestamp": timestamp,
            "expression": expression,
            "result": result
        })
    
    def get_history(self) -> List[Dict]:
        """계산 기록 반환"""
        return self.history.copy()
    
    def clear_history(self):
        """계산 기록 삭제"""
        self.history.clear()
    
    def run_interactive(self):
        """대화형 계산기 실행"""
        print("=== 고급 계산기 ===")
        print("사용 가능한 연산:")
        print("1. 덧셈 (+)")
        print("2. 뺄셈 (-)")
        print("3. 곱셈 (*)")
        print("4. 나눗셈 (/)")
        print("5. 거듭제곱 (^)")
        print("6. 제곱근 (sqrt)")
        print("7. 팩토리얼 (!)")
        print("8. 계산 기록 (history)")
        print("9. 기록 삭제 (clear)")
        print("0. 종료 (quit)")
        
        # 시뮬레이션을 위한 입력들
        simulation_inputs = [
            "1", "10", "5",     # 덧셈
            "2", "20", "8",     # 뺄셈
            "3", "6", "7",      # 곱셈
            "4", "15", "3",     # 나눗셈
            "5", "2", "8",      # 거듭제곱
            "6", "25",          # 제곱근
            "7", "5",           # 팩토리얼
            "8",                # 기록 보기
            "0"                 # 종료
        ]
        
        input_index = 0
        
        while input_index < len(simulation_inputs):
            try:
                choice = simulation_inputs[input_index]
                print(f"\n선택: {choice}")
                input_index += 1
                
                if choice == "0":
                    print("계산기를 종료합니다.")
                    break
                elif choice == "1":  # 덧셈
                    a = float(simulation_inputs[input_index])
                    b = float(simulation_inputs[input_index + 1])
                    input_index += 2
                    result = self.add(a, b)
                    print(f"결과: {a} + {b} = {result}")
                elif choice == "2":  # 뺄셈
                    a = float(simulation_inputs[input_index])
                    b = float(simulation_inputs[input_index + 1])
                    input_index += 2
                    result = self.subtract(a, b)
                    print(f"결과: {a} - {b} = {result}")
                elif choice == "3":  # 곱셈
                    a = float(simulation_inputs[input_index])
                    b = float(simulation_inputs[input_index + 1])
                    input_index += 2
                    result = self.multiply(a, b)
                    print(f"결과: {a} * {b} = {result}")
                elif choice == "4":  # 나눗셈
                    a = float(simulation_inputs[input_index])
                    b = float(simulation_inputs[input_index + 1])
                    input_index += 2
                    result = self.divide(a, b)
                    print(f"결과: {a} / {b} = {result}")
                elif choice == "5":  # 거듭제곱
                    base = float(simulation_inputs[input_index])
                    exp = float(simulation_inputs[input_index + 1])
                    input_index += 2
                    result = self.power(base, exp)
                    print(f"결과: {base} ^ {exp} = {result}")
                elif choice == "6":  # 제곱근
                    x = float(simulation_inputs[input_index])
                    input_index += 1
                    result = self.sqrt(x)
                    print(f"결과: √{x} = {result}")
                elif choice == "7":  # 팩토리얼
                    n = int(simulation_inputs[input_index])
                    input_index += 1
                    result = self.factorial(n)
                    print(f"결과: {n}! = {result}")
                elif choice == "8":  # 기록 보기
                    history = self.get_history()
                    if history:
                        print("\n=== 계산 기록 ===")
                        for record in history[-5:]:  # 최근 5개만 표시
                            print(f"{record['timestamp']}: {record['expression']} = {record['result']}")
                    else:
                        print("계산 기록이 없습니다.")
                elif choice == "9":  # 기록 삭제
                    self.clear_history()
                    print("계산 기록이 삭제되었습니다.")
                else:
                    print("잘못된 선택입니다.")
                    
            except ValueError as e:
                print(f"입력 오류: {e}")
            except Exception as e:
                print(f"오류가 발생했습니다: {e}")

# ============================================================================
# 프로젝트 2: 숫자 맞추기 게임
# ============================================================================

class NumberGuessingGame:
    """숫자 맞추기 게임 클래스"""
    
    def __init__(self, min_num: int = 1, max_num: int = 100, max_attempts: int = 7):
        self.min_num = min_num
        self.max_num = max_num
        self.max_attempts = max_attempts
        self.target_number = None
        self.attempts = 0
        self.game_history = []
    
    def start_new_game(self):
        """새 게임 시작"""
        self.target_number = random.randint(self.min_num, self.max_num)
        self.attempts = 0
        print(f"\n=== 숫자 맞추기 게임 ===")
        print(f"{self.min_num}부터 {self.max_num} 사이의 숫자를 맞춰보세요!")
        print(f"최대 {self.max_attempts}번 시도할 수 있습니다.")
    
    def make_guess(self, guess: int) -> str:
        """추측 시도"""
        if self.target_number is None:
            return "게임이 시작되지 않았습니다"
        
        if guess < self.min_num or guess > self.max_num:
            return f"{self.min_num}부터 {self.max_num} 사이의 숫자를 입력하세요"
        
        self.attempts += 1
        
        if guess == self.target_number:
            message = f"축하합니다! {self.attempts}번 만에 맞추셨습니다!"
            self._save_game_result(True, self.attempts)
            return message
        
        if self.attempts >= self.max_attempts:
            message = f"게임 종료! 정답은 {self.target_number}이었습니다."
            self._save_game_result(False, self.attempts)
            return message
        
        if guess < self.target_number:
            hint = "더 큰 수입니다"
        else:
            hint = "더 작은 수입니다"
        
        remaining = self.max_attempts - self.attempts
        return f"{hint}. 남은 기회: {remaining}번"
    
    def _save_game_result(self, won: bool, attempts: int):
        """게임 결과 저장"""
        result = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "target": self.target_number,
            "won": won,
            "attempts": attempts
        }
        self.game_history.append(result)
    
    def get_statistics(self) -> Dict:
        """게임 통계 반환"""
        if not self.game_history:
            return {"total_games": 0}
        
        total_games = len(self.game_history)
        won_games = sum(1 for game in self.game_history if game["won"])
        win_rate = (won_games / total_games) * 100
        
        won_attempts = [game["attempts"] for game in self.game_history if game["won"]]
        avg_attempts = sum(won_attempts) / len(won_attempts) if won_attempts else 0
        
        return {
            "total_games": total_games,
            "won_games": won_games,
            "win_rate": win_rate,
            "average_attempts": avg_attempts
        }
    
    def play_simulation(self):
        """게임 시뮬레이션"""
        # 여러 게임 시뮬레이션
        for game_num in range(3):
            print(f"\n=== 게임 {game_num + 1} ===")
            self.start_new_game()
            
            # 시뮬레이션용 추측 전략 (이진 탐색)
            low, high = self.min_num, self.max_num
            
            while self.attempts < self.max_attempts:
                guess = (low + high) // 2
                print(f"시도 {self.attempts + 1}: {guess}")
                
                result = self.make_guess(guess)
                print(result)
                
                if "축하합니다" in result or "게임 종료" in result:
                    break
                
                if "더 큰" in result:
                    low = guess + 1
                else:
                    high = guess - 1
        
        # 통계 출력
        stats = self.get_statistics()
        print(f"\n=== 게임 통계 ===")
        print(f"총 게임 수: {stats['total_games']}")
        print(f"승리 게임 수: {stats['won_games']}")
        print(f"승률: {stats['win_rate']:.1f}%")
        if stats['average_attempts'] > 0:
            print(f"평균 시도 횟수: {stats['average_attempts']:.1f}")

# ============================================================================
# 프로젝트 3: 파일 입출력 프로그램
# ============================================================================

class FileManager:
    """파일 관리 클래스"""
    
    def __init__(self):
        self.current_directory = os.getcwd()
    
    def write_text_file(self, filename: str, content: str, mode: str = 'w') -> bool:
        """텍스트 파일 쓰기"""
        try:
            with open(filename, mode, encoding='utf-8') as file:
                file.write(content)
            print(f"파일 '{filename}'에 쓰기 완료")
            return True
        except Exception as e:
            print(f"파일 쓰기 오류: {e}")
            return False
    
    def read_text_file(self, filename: str) -> Optional[str]:
        """텍스트 파일 읽기"""
        try:
            with open(filename, 'r', encoding='utf-8') as file:
                content = file.read()
            print(f"파일 '{filename}' 읽기 완료")
            return content
        except FileNotFoundError:
            print(f"파일 '{filename}'을 찾을 수 없습니다")
            return None
        except Exception as e:
            print(f"파일 읽기 오류: {e}")
            return None
    
    def append_to_file(self, filename: str, content: str) -> bool:
        """파일에 내용 추가"""
        return self.write_text_file(filename, content, mode='a')
    
    def copy_file(self, source: str, destination: str) -> bool:
        """파일 복사"""
        try:
            content = self.read_text_file(source)
            if content is not None:
                return self.write_text_file(destination, content)
            return False
        except Exception as e:
            print(f"파일 복사 오류: {e}")
            return False
    
    def delete_file(self, filename: str) -> bool:
        """파일 삭제"""
        try:
            if os.path.exists(filename):
                os.remove(filename)
                print(f"파일 '{filename}' 삭제 완료")
                return True
            else:
                print(f"파일 '{filename}'이 존재하지 않습니다")
                return False
        except Exception as e:
            print(f"파일 삭제 오류: {e}")
            return False
    
    def list_files(self, directory: str = ".") -> List[str]:
        """디렉토리 내 파일 목록"""
        try:
            files = [f for f in os.listdir(directory) if os.path.isfile(os.path.join(directory, f))]
            return sorted(files)
        except Exception as e:
            print(f"디렉토리 읽기 오류: {e}")
            return []
    
    def get_file_info(self, filename: str) -> Optional[Dict]:
        """파일 정보 조회"""
        try:
            if not os.path.exists(filename):
                return None
            
            stat = os.stat(filename)
            return {
                "name": filename,
                "size": stat.st_size,
                "modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                "is_file": os.path.isfile(filename)
            }
        except Exception as e:
            print(f"파일 정보 조회 오류: {e}")
            return None
    
    def demonstrate(self):
        """파일 관리 기능 시연"""
        print("=== 파일 관리 시스템 ===")
        
        # 테스트 파일 생성
        test_filename = "test_file.txt"
        test_content = """안녕하세요, Python!
이것은 테스트 파일입니다.
파일 입출력을 연습하고 있습니다.
"""
        
        # 1. 파일 쓰기
        print("\n1. 파일 쓰기")
        self.write_text_file(test_filename, test_content)
        
        # 2. 파일 읽기
        print("\n2. 파일 읽기")
        content = self.read_text_file(test_filename)
        if content:
            print("파일 내용:")
            print(content)
        
        # 3. 파일에 내용 추가
        print("\n3. 파일에 내용 추가")
        additional_content = "\n추가된 내용입니다.\n"
        self.append_to_file(test_filename, additional_content)
        
        # 4. 수정된 파일 읽기
        print("\n4. 수정된 파일 읽기")
        updated_content = self.read_text_file(test_filename)
        if updated_content:
            print("수정된 파일 내용:")
            print(updated_content)
        
        # 5. 파일 복사
        print("\n5. 파일 복사")
        copied_filename = "copied_test_file.txt"
        self.copy_file(test_filename, copied_filename)
        
        # 6. 파일 목록 조회
        print("\n6. 현재 디렉토리 파일 목록")
        files = self.list_files()
        for file in files:
            if file.startswith("test_") or file.startswith("copied_"):
                info = self.get_file_info(file)
                if info:
                    print(f"  {info['name']} ({info['size']} bytes, {info['modified']})")
        
        # 7. 파일 정리
        print("\n7. 테스트 파일 정리")
        self.delete_file(test_filename)
        self.delete_file(copied_filename)

# ============================================================================
# 프로젝트 4: 간단한 RPG 게임
# ============================================================================

class Character:
    """캐릭터 클래스"""
    
    def __init__(self, name: str, hp: int, attack: int, defense: int):
        self.name = name
        self.max_hp = hp
        self.hp = hp
        self.attack = attack
        self.defense = defense
        self.level = 1
        self.exp = 0
        self.exp_to_next_level = 100
    
    def is_alive(self) -> bool:
        """생존 여부"""
        return self.hp > 0
    
    def take_damage(self, damage: int):
        """데미지 받기"""
        actual_damage = max(1, damage - self.defense)
        self.hp = max(0, self.hp - actual_damage)
        return actual_damage
    
    def heal(self, amount: int):
        """회복"""
        self.hp = min(self.max_hp, self.hp + amount)
    
    def gain_exp(self, amount: int):
        """경험치 획득"""
        self.exp += amount
        while self.exp >= self.exp_to_next_level:
            self.level_up()
    
    def level_up(self):
        """레벨업"""
        self.exp -= self.exp_to_next_level
        self.level += 1
        self.max_hp += 10
        self.hp = self.max_hp  # 레벨업 시 체력 완전 회복
        self.attack += 5
        self.defense += 2
        self.exp_to_next_level = int(self.exp_to_next_level * 1.5)
        print(f"{self.name}이(가) 레벨 {self.level}로 올랐습니다!")
    
    def get_status(self) -> str:
        """상태 정보"""
        return f"{self.name} (Lv.{self.level}) HP:{self.hp}/{self.max_hp} ATK:{self.attack} DEF:{self.defense} EXP:{self.exp}/{self.exp_to_next_level}"

class Monster:
    """몬스터 클래스"""
    
    def __init__(self, name: str, hp: int, attack: int, defense: int, exp_reward: int):
        self.name = name
        self.max_hp = hp
        self.hp = hp
        self.attack = attack
        self.defense = defense
        self.exp_reward = exp_reward
    
    def is_alive(self) -> bool:
        return self.hp > 0
    
    def take_damage(self, damage: int):
        actual_damage = max(1, damage - self.defense)
        self.hp = max(0, self.hp - actual_damage)
        return actual_damage

class SimpleRPG:
    """간단한 RPG 게임"""
    
    def __init__(self):
        self.player = None
        self.monsters = [
            Monster("고블린", 30, 15, 2, 50),
            Monster("오크", 50, 25, 5, 80),
            Monster("트롤", 80, 35, 8, 120),
            Monster("드래곤", 150, 50, 15, 200)
        ]
    
    def create_character(self, name: str) -> Character:
        """캐릭터 생성"""
        return Character(name, 100, 20, 5)
    
    def battle(self, player: Character, monster: Monster) -> bool:
        """전투 시스템"""
        print(f"\n=== {monster.name}과(와)의 전투 시작! ===")
        
        while player.is_alive() and monster.is_alive():
            # 플레이어 공격
            damage = player.attack + random.randint(-5, 5)
            actual_damage = monster.take_damage(damage)
            print(f"{player.name}이(가) {monster.name}에게 {actual_damage} 데미지를 입혔습니다!")
            print(f"{monster.name} HP: {monster.hp}/{monster.max_hp}")
            
            if not monster.is_alive():
                print(f"{monster.name}을(를) 물리쳤습니다!")
                player.gain_exp(monster.exp_reward)
                print(f"{monster.exp_reward} 경험치를 획득했습니다!")
                return True
            
            # 몬스터 공격
            damage = monster.attack + random.randint(-3, 3)
            actual_damage = player.take_damage(damage)
            print(f"{monster.name}이(가) {player.name}에게 {actual_damage} 데미지를 입혔습니다!")
            print(f"{player.name} HP: {player.hp}/{player.max_hp}")
            
            if not player.is_alive():
                print(f"{player.name}이(가) 쓰러졌습니다...")
                return False
            
            print()  # 한 줄 공백
        
        return player.is_alive()
    
    def play_game(self):
        """게임 실행"""
        print("=== 간단한 RPG 게임 ===")
        
        # 캐릭터 생성
        player_name = "용사"  # 실제로는 사용자 입력
        self.player = self.create_character(player_name)
        print(f"캐릭터 '{player_name}'이(가) 생성되었습니다!")
        print(self.player.get_status())
        
        # 전투 시뮬레이션
        defeated_monsters = 0
        
        for monster_template in self.monsters:
            if not self.player.is_alive():
                break
            
            # 몬스터 생성 (템플릿에서 복사)
            monster = Monster(
                monster_template.name,
                monster_template.max_hp,
                monster_template.attack,
                monster_template.defense,
                monster_template.exp_reward
            )
            
            # 전투 전 상태 표시
            print(f"\n현재 상태: {self.player.get_status()}")
            
            # 전투 실행
            if self.battle(self.player, monster):
                defeated_monsters += 1
                
                # 전투 후 회복 (간단화)
                heal_amount = 20
                self.player.heal(heal_amount)
                print(f"{heal_amount} HP를 회복했습니다!")
                
            else:
                print("게임 오버!")
                break
        
        # 게임 결과
        print(f"\n=== 게임 결과 ===")
        print(f"물리친 몬스터 수: {defeated_monsters}/{len(self.monsters)}")
        print(f"최종 레벨: {self.player.level}")
        
        if defeated_monsters == len(self.monsters):
            print("축하합니다! 모든 몬스터를 물리쳤습니다!")
        else:
            print("다음에 다시 도전해보세요!")

# ============================================================================
# 프로젝트 5: 할일 목록 관리자
# ============================================================================

class TodoItem:
    """할일 항목 클래스"""
    
    def __init__(self, title: str, description: str = "", priority: str = "medium"):
        self.id = id(self)  # 간단한 ID 생성
        self.title = title
        self.description = description
        self.priority = priority  # high, medium, low
        self.completed = False
        self.created_at = datetime.now()
        self.completed_at = None
    
    def mark_completed(self):
        """완료 표시"""
        self.completed = True
        self.completed_at = datetime.now()
    
    def mark_incomplete(self):
        """미완료 표시"""
        self.completed = False
        self.completed_at = None
    
    def to_dict(self) -> Dict:
        """딕셔너리로 변환"""
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "priority": self.priority,
            "completed": self.completed,
            "created_at": self.created_at.isoformat(),
            "completed_at": self.completed_at.isoformat() if self.completed_at else None
        }
    
    @classmethod
    def from_dict(cls, data: Dict):
        """딕셔너리에서 생성"""
        item = cls(data["title"], data["description"], data["priority"])
        item.id = data["id"]
        item.completed = data["completed"]
        item.created_at = datetime.fromisoformat(data["created_at"])
        if data["completed_at"]:
            item.completed_at = datetime.fromisoformat(data["completed_at"])
        return item

class TodoManager:
    """할일 목록 관리자"""
    
    def __init__(self, filename: str = "todos.json"):
        self.filename = filename
        self.todos: List[TodoItem] = []
        self.load_todos()
    
    def add_todo(self, title: str, description: str = "", priority: str = "medium") -> TodoItem:
        """할일 추가"""
        todo = TodoItem(title, description, priority)
        self.todos.append(todo)
        self.save_todos()
        return todo
    
    def remove_todo(self, todo_id: int) -> bool:
        """할일 삭제"""
        for i, todo in enumerate(self.todos):
            if todo.id == todo_id:
                del self.todos[i]
                self.save_todos()
                return True
        return False
    
    def mark_completed(self, todo_id: int) -> bool:
        """할일 완료 표시"""
        todo = self.get_todo(todo_id)
        if todo:
            todo.mark_completed()
            self.save_todos()
            return True
        return False
    
    def mark_incomplete(self, todo_id: int) -> bool:
        """할일 미완료 표시"""
        todo = self.get_todo(todo_id)
        if todo:
            todo.mark_incomplete()
            self.save_todos()
            return True
        return False
    
    def get_todo(self, todo_id: int) -> Optional[TodoItem]:
        """할일 조회"""
        for todo in self.todos:
            if todo.id == todo_id:
                return todo
        return None
    
    def get_todos_by_status(self, completed: bool = None) -> List[TodoItem]:
        """상태별 할일 조회"""
        if completed is None:
            return self.todos.copy()
        return [todo for todo in self.todos if todo.completed == completed]
    
    def get_todos_by_priority(self, priority: str) -> List[TodoItem]:
        """우선순위별 할일 조회"""
        return [todo for todo in self.todos if todo.priority == priority]
    
    def save_todos(self):
        """할일 목록 저장"""
        try:
            data = [todo.to_dict() for todo in self.todos]
            with open(self.filename, 'w', encoding='utf-8') as file:
                json.dump(data, file, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"저장 오류: {e}")
    
    def load_todos(self):
        """할일 목록 로드"""
        try:
            if os.path.exists(self.filename):
                with open(self.filename, 'r', encoding='utf-8') as file:
                    data = json.load(file)
                    self.todos = [TodoItem.from_dict(item) for item in data]
        except Exception as e:
            print(f"로드 오류: {e}")
            self.todos = []
    
    def display_todos(self, todos: List[TodoItem] = None):
        """할일 목록 출력"""
        if todos is None:
            todos = self.todos
        
        if not todos:
            print("할일이 없습니다.")
            return
        
        print("\n=== 할일 목록 ===")
        for todo in todos:
            status = "✓" if todo.completed else "○"
            priority_symbol = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(todo.priority, "⚪")
            
            print(f"{status} [{priority_symbol}] {todo.title}")
            if todo.description:
                print(f"    {todo.description}")
            
            created = todo.created_at.strftime("%Y-%m-%d %H:%M")
            print(f"    생성: {created}")
            
            if todo.completed and todo.completed_at:
                completed = todo.completed_at.strftime("%Y-%m-%d %H:%M")
                print(f"    완료: {completed}")
            
            print()
    
    def demonstrate(self):
        """할일 관리자 시연"""
        print("=== 할일 목록 관리자 ===")
        
        # 기존 할일 모두 삭제 (시연용)
        self.todos = []
        
        # 할일 추가
        print("\n1. 할일 추가")
        todo1 = self.add_todo("Python 공부하기", "변수와 자료형 학습", "high")
        todo2 = self.add_todo("운동하기", "30분 조깅", "medium")
        todo3 = self.add_todo("장보기", "우유, 빵, 계란 구매", "low")
        todo4 = self.add_todo("보고서 작성", "월말 프로젝트 보고서", "high")
        
        print("할일들이 추가되었습니다.")
        
        # 전체 할일 목록 보기
        print("\n2. 전체 할일 목록")
        self.display_todos()
        
        # 할일 완료 처리
        print("\n3. 할일 완료 처리")
        self.mark_completed(todo1.id)
        self.mark_completed(todo3.id)
        print("일부 할일을 완료했습니다.")
        
        # 완료된 할일만 보기
        print("\n4. 완료된 할일")
        completed_todos = self.get_todos_by_status(True)
        self.display_todos(completed_todos)
        
        # 미완료 할일만 보기
        print("\n5. 미완료 할일")
        incomplete_todos = self.get_todos_by_status(False)
        self.display_todos(incomplete_todos)
        
        # 높은 우선순위 할일만 보기
        print("\n6. 높은 우선순위 할일")
        high_priority_todos = self.get_todos_by_priority("high")
        self.display_todos(high_priority_todos)
        
        # 통계 정보
        print("\n7. 통계 정보")
        total = len(self.todos)
        completed = len(self.get_todos_by_status(True))
        incomplete = len(self.get_todos_by_status(False))
        
        print(f"전체 할일: {total}개")
        print(f"완료된 할일: {completed}개")
        print(f"미완료 할일: {incomplete}개")
        print(f"완료율: {(completed/total*100):.1f}%" if total > 0 else "완료율: 0%")
        
        # 파일 정리 (시연용)
        try:
            if os.path.exists(self.filename):
                os.remove(self.filename)
        except:
            pass

# ============================================================================
# 메인 실행 부분
# ============================================================================

def main():
    """모든 프로젝트 실행"""
    print("Python 1-2주차 실습 프로젝트")
    print("=" * 60)
    
    # 프로젝트 1: 고급 계산기
    print("\n프로젝트 1: 고급 계산기")
    calculator = AdvancedCalculator()
    calculator.run_interactive()
    
    # 프로젝트 2: 숫자 맞추기 게임
    print("\n프로젝트 2: 숫자 맞추기 게임")
    game = NumberGuessingGame()
    game.play_simulation()
    
    # 프로젝트 3: 파일 입출력 프로그램
    print("\n프로젝트 3: 파일 관리 시스템")
    file_manager = FileManager()
    file_manager.demonstrate()
    
    # 프로젝트 4: 간단한 RPG 게임
    print("\n프로젝트 4: 간단한 RPG 게임")
    rpg = SimpleRPG()
    rpg.play_game()
    
    # 프로젝트 5: 할일 목록 관리자
    print("\n프로젝트 5: 할일 목록 관리자")
    todo_manager = TodoManager("demo_todos.json")
    todo_manager.demonstrate()
    
    print("\n" + "=" * 60)
    print("모든 실습 프로젝트 완료!")
    print("Python 1-2주차 기초 학습이 끝났습니다.")
    print("=" * 60)

if __name__ == "__main__":
    main()