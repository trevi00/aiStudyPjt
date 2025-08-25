"""
Python Week 7-8: 라이브러리와 프레임워크 - 표준 라이브러리

Python 표준 라이브러리는 Python 설치 시 기본으로 제공되는 강력한 모듈 집합입니다.
외부 의존성 없이도 다양한 기능을 구현할 수 있게 해주는 핵심 도구들을 학습합니다.

주요 학습 내용:
1. 파일 및 디렉토리 처리 (os, pathlib, shutil)
2. 날짜와 시간 처리 (datetime, calendar)
3. 정규 표현식 (re)
4. JSON과 CSV 데이터 처리
5. 네트워킹과 HTTP (urllib, http)
6. 로깅 (logging)
7. 멀티스레딩과 멀티프로세싱
8. 데이터베이스 연결 (sqlite3)
9. 실무 활용 예제
"""

import os
import sys
import pathlib
import shutil
import datetime
import calendar
import re
import json
import csv
import urllib.request
import urllib.parse
import http.server
import socketserver
import logging
import threading
import multiprocessing
import sqlite3
import time
import random
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import tempfile
import zipfile
import hashlib
import base64


# =============================================================================
# 1. 파일 및 디렉토리 처리
# =============================================================================

class FileSystemOperations:
    """파일 시스템 작업 유틸리티"""
    
    @staticmethod
    def explore_directory(path: str) -> Dict[str, Any]:
        """디렉토리 구조 탐색"""
        path_obj = pathlib.Path(path)
        
        if not path_obj.exists():
            return {"error": "경로가 존재하지 않습니다"}
        
        info = {
            "path": str(path_obj.absolute()),
            "is_directory": path_obj.is_dir(),
            "size": 0,
            "files": [],
            "directories": [],
            "total_files": 0,
            "total_directories": 0
        }
        
        if path_obj.is_file():
            info["size"] = path_obj.stat().st_size
            info["modified"] = datetime.datetime.fromtimestamp(path_obj.stat().st_mtime)
            return info
        
        try:
            for item in path_obj.iterdir():
                if item.is_file():
                    file_info = {
                        "name": item.name,
                        "size": item.stat().st_size,
                        "extension": item.suffix,
                        "modified": datetime.datetime.fromtimestamp(item.stat().st_mtime)
                    }
                    info["files"].append(file_info)
                    info["size"] += file_info["size"]
                    info["total_files"] += 1
                
                elif item.is_dir():
                    dir_info = {
                        "name": item.name,
                        "path": str(item)
                    }
                    info["directories"].append(dir_info)
                    info["total_directories"] += 1
        
        except PermissionError:
            info["error"] = "접근 권한이 없습니다"
        
        return info
    
    @staticmethod
    def find_files_by_pattern(directory: str, pattern: str) -> List[str]:
        """패턴으로 파일 찾기"""
        path_obj = pathlib.Path(directory)
        if not path_obj.exists():
            return []
        
        return [str(p) for p in path_obj.rglob(pattern)]
    
    @staticmethod
    def organize_files_by_extension(source_dir: str, target_dir: str) -> Dict[str, int]:
        """확장자별로 파일 정리"""
        source_path = pathlib.Path(source_dir)
        target_path = pathlib.Path(target_dir)
        
        if not source_path.exists():
            return {"error": "소스 디렉토리가 존재하지 않습니다"}
        
        target_path.mkdir(parents=True, exist_ok=True)
        
        stats = {}
        
        for file_path in source_path.iterdir():
            if file_path.is_file():
                extension = file_path.suffix.lower() or "no_extension"
                
                # 확장자별 디렉토리 생성
                ext_dir = target_path / extension[1:] if extension != "no_extension" else target_path / "no_extension"
                ext_dir.mkdir(exist_ok=True)
                
                # 파일 복사
                try:
                    shutil.copy2(file_path, ext_dir / file_path.name)
                    stats[extension] = stats.get(extension, 0) + 1
                except Exception as e:
                    print(f"파일 복사 실패 {file_path}: {e}")
        
        return stats
    
    @staticmethod
    def backup_directory(source_dir: str, backup_dir: str) -> Dict[str, Any]:
        """디렉토리 백업"""
        source_path = pathlib.Path(source_dir)
        backup_path = pathlib.Path(backup_dir)
        
        if not source_path.exists():
            return {"success": False, "error": "소스 디렉토리가 존재하지 않습니다"}
        
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_name = f"{source_path.name}_backup_{timestamp}"
        full_backup_path = backup_path / backup_name
        
        try:
            shutil.copytree(source_path, full_backup_path)
            
            # 백업 정보 수집
            total_size = sum(f.stat().st_size for f in full_backup_path.rglob('*') if f.is_file())
            file_count = len([f for f in full_backup_path.rglob('*') if f.is_file()])
            
            return {
                "success": True,
                "backup_path": str(full_backup_path),
                "total_size": total_size,
                "file_count": file_count,
                "timestamp": timestamp
            }
        
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    @staticmethod
    def create_zip_archive(source_dir: str, zip_path: str) -> Dict[str, Any]:
        """디렉토리를 ZIP 파일로 압축"""
        source_path = pathlib.Path(source_dir)
        
        if not source_path.exists():
            return {"success": False, "error": "소스 디렉토리가 존재하지 않습니다"}
        
        try:
            with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                for file_path in source_path.rglob('*'):
                    if file_path.is_file():
                        arcname = file_path.relative_to(source_path)
                        zipf.write(file_path, arcname)
            
            zip_size = pathlib.Path(zip_path).stat().st_size
            return {
                "success": True,
                "zip_path": zip_path,
                "zip_size": zip_size
            }
        
        except Exception as e:
            return {"success": False, "error": str(e)}


# =============================================================================
# 2. 날짜와 시간 처리
# =============================================================================

class DateTimeUtilities:
    """날짜와 시간 처리 유틸리티"""
    
    @staticmethod
    def get_current_time_info() -> Dict[str, Any]:
        """현재 시간 정보"""
        now = datetime.datetime.now()
        utc_now = datetime.datetime.utcnow()
        
        return {
            "local_time": now.strftime("%Y-%m-%d %H:%M:%S"),
            "utc_time": utc_now.strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp": now.timestamp(),
            "weekday": now.strftime("%A"),
            "month": now.strftime("%B"),
            "day_of_year": now.timetuple().tm_yday,
            "week_number": now.isocalendar()[1],
            "timezone": str(now.astimezone().tzinfo)
        }
    
    @staticmethod
    def calculate_age(birth_date: str) -> Dict[str, int]:
        """나이 계산 (생년월일 입력: YYYY-MM-DD)"""
        try:
            birth = datetime.datetime.strptime(birth_date, "%Y-%m-%d")
            today = datetime.datetime.now()
            
            age_years = today.year - birth.year
            if today.month < birth.month or (today.month == birth.month and today.day < birth.day):
                age_years -= 1
            
            # 다음 생일까지 일 수
            next_birthday = birth.replace(year=today.year)
            if next_birthday < today:
                next_birthday = next_birthday.replace(year=today.year + 1)
            
            days_to_birthday = (next_birthday - today).days
            
            return {
                "years": age_years,
                "days_to_birthday": days_to_birthday,
                "total_days": (today - birth).days
            }
        
        except ValueError:
            return {"error": "잘못된 날짜 형식입니다. YYYY-MM-DD 형식을 사용하세요."}
    
    @staticmethod
    def get_business_days(start_date: str, end_date: str) -> Dict[str, Any]:
        """영업일 계산"""
        try:
            start = datetime.datetime.strptime(start_date, "%Y-%m-%d")
            end = datetime.datetime.strptime(end_date, "%Y-%m-%d")
            
            business_days = 0
            weekend_days = 0
            current = start
            
            while current <= end:
                if current.weekday() < 5:  # 월요일(0) ~ 금요일(4)
                    business_days += 1
                else:
                    weekend_days += 1
                current += datetime.timedelta(days=1)
            
            total_days = (end - start).days + 1
            
            return {
                "total_days": total_days,
                "business_days": business_days,
                "weekend_days": weekend_days,
                "percentage_business": round(business_days / total_days * 100, 2)
            }
        
        except ValueError:
            return {"error": "잘못된 날짜 형식입니다."}
    
    @staticmethod
    def generate_calendar_month(year: int, month: int) -> str:
        """월 달력 생성"""
        try:
            cal = calendar.monthcalendar(year, month)
            month_name = calendar.month_name[month]
            
            result = f"\n{month_name} {year}\n"
            result += "Mo Tu We Th Fr Sa Su\n"
            
            for week in cal:
                week_str = ""
                for day in week:
                    if day == 0:
                        week_str += "   "
                    else:
                        week_str += f"{day:2d} "
                result += week_str + "\n"
            
            return result
        
        except (ValueError, calendar.IllegalMonthError):
            return "잘못된 년도 또는 월입니다."
    
    @staticmethod
    def find_date_patterns(text: str) -> List[Dict[str, str]]:
        """텍스트에서 날짜 패턴 찾기"""
        patterns = [
            (r'\d{4}-\d{2}-\d{2}', 'YYYY-MM-DD'),
            (r'\d{2}/\d{2}/\d{4}', 'MM/DD/YYYY'),
            (r'\d{2}-\d{2}-\d{4}', 'MM-DD-YYYY'),
            (r'\d{1,2}/\d{1,2}/\d{4}', 'M/D/YYYY'),
        ]
        
        found_dates = []
        for pattern, format_name in patterns:
            matches = re.findall(pattern, text)
            for match in matches:
                found_dates.append({
                    "date": match,
                    "format": format_name,
                    "position": text.find(match)
                })
        
        return found_dates


# =============================================================================
# 3. 정규 표현식 처리
# =============================================================================

class RegexUtilities:
    """정규 표현식 유틸리티"""
    
    @staticmethod
    def validate_email(email: str) -> Dict[str, Any]:
        """이메일 주소 검증"""
        pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        is_valid = bool(re.match(pattern, email))
        
        if is_valid:
            parts = email.split('@')
            username = parts[0]
            domain = parts[1]
            
            return {
                "valid": True,
                "email": email,
                "username": username,
                "domain": domain,
                "top_level_domain": domain.split('.')[-1]
            }
        else:
            return {"valid": False, "email": email}
    
    @staticmethod
    def validate_phone_number(phone: str) -> Dict[str, Any]:
        """전화번호 검증 (한국 형식)"""
        # 다양한 한국 전화번호 형식
        patterns = {
            'mobile': r'^01[016789]-?\d{3,4}-?\d{4}$',
            'seoul': r'^02-?\d{3,4}-?\d{4}$',
            'area': r'^0[3-6][1-5]?-?\d{3,4}-?\d{4}$',
            'toll_free': r'^080-?\d{3,4}-?\d{4}$'
        }
        
        # 숫자만 추출
        numbers_only = re.sub(r'[^\d]', '', phone)
        
        for phone_type, pattern in patterns.items():
            if re.match(pattern, phone):
                return {
                    "valid": True,
                    "phone": phone,
                    "type": phone_type,
                    "numbers_only": numbers_only,
                    "formatted": f"{numbers_only[:3]}-{numbers_only[3:7]}-{numbers_only[7:]}" if len(numbers_only) == 11 else phone
                }
        
        return {"valid": False, "phone": phone}
    
    @staticmethod
    def extract_urls(text: str) -> List[Dict[str, str]]:
        """텍스트에서 URL 추출"""
        url_pattern = r'https?://(?:[-\w.])+(?:[:\d]+)?(?:/(?:[\w/_.])*(?:\?(?:[\w&=%.])*)?(?:#(?:\w)*)?)?'
        
        urls = []
        for match in re.finditer(url_pattern, text):
            url = match.group()
            parsed = urllib.parse.urlparse(url)
            
            urls.append({
                "url": url,
                "domain": parsed.netloc,
                "path": parsed.path,
                "query": parsed.query,
                "scheme": parsed.scheme,
                "position": match.start()
            })
        
        return urls
    
    @staticmethod
    def clean_text(text: str) -> Dict[str, str]:
        """텍스트 정리"""
        original = text
        
        # HTML 태그 제거
        no_html = re.sub(r'<[^>]+>', '', text)
        
        # 이메일 마스킹
        masked_email = re.sub(r'([a-zA-Z0-9._%+-]+)@([a-zA-Z0-9.-]+\.[a-zA-Z]{2,})', 
                             r'\1@***', no_html)
        
        # 전화번호 마스킹
        masked_phone = re.sub(r'01[016789]-?\d{3,4}-?\d{4}', '010-****-****', masked_email)
        
        # 여러 공백을 하나로
        normalized_spaces = re.sub(r'\s+', ' ', masked_phone)
        
        # 특수문자 제거 (기본 구두점 제외)
        no_special = re.sub(r'[^\w\s가-힣.,!?]', '', normalized_spaces)
        
        return {
            "original": original,
            "no_html": no_html,
            "masked": masked_phone,
            "normalized": normalized_spaces.strip(),
            "clean": no_special.strip()
        }
    
    @staticmethod
    def find_patterns(text: str, pattern: str) -> List[Dict[str, Any]]:
        """패턴 찾기 및 상세 정보"""
        matches = []
        
        for match in re.finditer(pattern, text, re.IGNORECASE):
            matches.append({
                "match": match.group(),
                "start": match.start(),
                "end": match.end(),
                "groups": match.groups() if match.groups() else [],
                "context": text[max(0, match.start()-10):match.end()+10]
            })
        
        return matches


# =============================================================================
# 4. JSON과 CSV 데이터 처리
# =============================================================================

class DataProcessor:
    """JSON과 CSV 데이터 처리"""
    
    @staticmethod
    def process_json_file(file_path: str) -> Dict[str, Any]:
        """JSON 파일 처리"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            def analyze_structure(obj, path="root"):
                """JSON 구조 분석"""
                if isinstance(obj, dict):
                    return {
                        "type": "object",
                        "keys": list(obj.keys()),
                        "key_count": len(obj),
                        "path": path,
                        "children": {k: analyze_structure(v, f"{path}.{k}") for k, v in obj.items()}
                    }
                elif isinstance(obj, list):
                    return {
                        "type": "array",
                        "length": len(obj),
                        "path": path,
                        "item_types": list(set(type(item).__name__ for item in obj)),
                        "sample": obj[:3] if obj else []
                    }
                else:
                    return {
                        "type": type(obj).__name__,
                        "value": obj,
                        "path": path
                    }
            
            return {
                "success": True,
                "data": data,
                "structure": analyze_structure(data),
                "file_size": os.path.getsize(file_path)
            }
        
        except FileNotFoundError:
            return {"success": False, "error": "파일을 찾을 수 없습니다"}
        except json.JSONDecodeError as e:
            return {"success": False, "error": f"JSON 파싱 오류: {e}"}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    @staticmethod
    def create_sample_json(file_path: str) -> bool:
        """샘플 JSON 파일 생성"""
        sample_data = {
            "employees": [
                {
                    "id": 1,
                    "name": "김철수",
                    "department": "개발팀",
                    "position": "시니어 개발자",
                    "salary": 75000,
                    "hire_date": "2020-03-15",
                    "skills": ["Python", "JavaScript", "SQL"],
                    "contact": {
                        "email": "kim@company.com",
                        "phone": "010-1234-5678"
                    }
                },
                {
                    "id": 2,
                    "name": "이영희",
                    "department": "마케팅팀",
                    "position": "마케팅 매니저",
                    "salary": 65000,
                    "hire_date": "2021-07-01",
                    "skills": ["SEO", "SNS 마케팅", "데이터 분석"],
                    "contact": {
                        "email": "lee@company.com",
                        "phone": "010-2345-6789"
                    }
                }
            ],
            "company": {
                "name": "테크 컴퍼니",
                "founded": 2018,
                "location": "서울",
                "employee_count": 50
            },
            "last_updated": datetime.datetime.now().isoformat()
        }
        
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(sample_data, f, ensure_ascii=False, indent=2)
            return True
        except Exception:
            return False
    
    @staticmethod
    def process_csv_file(file_path: str) -> Dict[str, Any]:
        """CSV 파일 처리"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                # CSV 형식 자동 감지
                sample = f.read(1024)
                f.seek(0)
                sniffer = csv.Sniffer()
                dialect = sniffer.sniff(sample)
                
                reader = csv.DictReader(f, dialect=dialect)
                data = list(reader)
                
                if not data:
                    return {"success": False, "error": "CSV 파일이 비어있습니다"}
                
                # 열 분석
                columns = list(data[0].keys())
                column_stats = {}
                
                for col in columns:
                    values = [row[col] for row in data if row[col]]
                    column_stats[col] = {
                        "non_empty_count": len(values),
                        "empty_count": len(data) - len(values),
                        "sample_values": values[:5],
                        "data_types": list(set(type(DataProcessor._try_convert(val)).__name__ for val in values))
                    }
                
                return {
                    "success": True,
                    "data": data,
                    "row_count": len(data),
                    "column_count": len(columns),
                    "columns": columns,
                    "column_stats": column_stats,
                    "delimiter": dialect.delimiter,
                    "file_size": os.path.getsize(file_path)
                }
        
        except FileNotFoundError:
            return {"success": False, "error": "파일을 찾을 수 없습니다"}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    @staticmethod
    def _try_convert(value: str):
        """문자열을 적절한 타입으로 변환 시도"""
        if not value:
            return value
        
        # 정수 시도
        try:
            return int(value)
        except ValueError:
            pass
        
        # 실수 시도
        try:
            return float(value)
        except ValueError:
            pass
        
        # 불린 시도
        if value.lower() in ['true', 'false']:
            return value.lower() == 'true'
        
        return value
    
    @staticmethod
    def create_sample_csv(file_path: str) -> bool:
        """샘플 CSV 파일 생성"""
        sample_data = [
            ["이름", "나이", "부서", "급여", "입사일"],
            ["김철수", "30", "개발팀", "75000", "2020-03-15"],
            ["이영희", "28", "마케팅팀", "65000", "2021-07-01"],
            ["박민수", "35", "개발팀", "80000", "2019-11-20"],
            ["정수진", "32", "인사팀", "70000", "2020-08-10"],
            ["최준호", "29", "개발팀", "72000", "2021-02-01"]
        ]
        
        try:
            with open(file_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerows(sample_data)
            return True
        except Exception:
            return False


# =============================================================================
# 5. 로깅 시스템
# =============================================================================

class LoggingManager:
    """로깅 관리자"""
    
    def __init__(self, log_file: str = "application.log"):
        self.log_file = log_file
        self.setup_logging()
    
    def setup_logging(self):
        """로깅 설정"""
        # 로거 생성
        self.logger = logging.getLogger("ApplicationLogger")
        self.logger.setLevel(logging.DEBUG)
        
        # 기존 핸들러 제거
        self.logger.handlers.clear()
        
        # 파일 핸들러
        file_handler = logging.FileHandler(self.log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        
        # 콘솔 핸들러
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.WARNING)
        
        # 포매터 설정
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        # 핸들러 추가
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
    
    def log_debug(self, message: str):
        """디버그 로그"""
        self.logger.debug(message)
    
    def log_info(self, message: str):
        """정보 로그"""
        self.logger.info(message)
    
    def log_warning(self, message: str):
        """경고 로그"""
        self.logger.warning(message)
    
    def log_error(self, message: str):
        """오류 로그"""
        self.logger.error(message)
    
    def log_critical(self, message: str):
        """치명적 오류 로그"""
        self.logger.critical(message)
    
    def analyze_log_file(self) -> Dict[str, Any]:
        """로그 파일 분석"""
        try:
            with open(self.log_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            stats = {
                "total_lines": len(lines),
                "levels": {"DEBUG": 0, "INFO": 0, "WARNING": 0, "ERROR": 0, "CRITICAL": 0},
                "recent_entries": lines[-10:] if lines else [],
                "file_size": os.path.getsize(self.log_file)
            }
            
            for line in lines:
                for level in stats["levels"]:
                    if level in line:
                        stats["levels"][level] += 1
                        break
            
            return stats
        
        except FileNotFoundError:
            return {"error": "로그 파일이 없습니다"}
        except Exception as e:
            return {"error": str(e)}


# =============================================================================
# 6. 멀티스레딩과 멀티프로세싱
# =============================================================================

class ConcurrencyExamples:
    """동시성 처리 예제"""
    
    @staticmethod
    def download_simulation(url_id: int, delay: float = 1.0) -> Dict[str, Any]:
        """다운로드 시뮬레이션"""
        start_time = time.time()
        
        # 가상의 다운로드 작업
        time.sleep(delay)
        
        end_time = time.time()
        
        return {
            "url_id": url_id,
            "start_time": start_time,
            "end_time": end_time,
            "duration": end_time - start_time,
            "thread_id": threading.current_thread().ident,
            "process_id": os.getpid()
        }
    
    @staticmethod
    def cpu_intensive_task(n: int) -> Dict[str, Any]:
        """CPU 집약적 작업"""
        start_time = time.time()
        
        # 소수 찾기
        primes = []
        for num in range(2, n):
            is_prime = True
            for i in range(2, int(num ** 0.5) + 1):
                if num % i == 0:
                    is_prime = False
                    break
            if is_prime:
                primes.append(num)
        
        end_time = time.time()
        
        return {
            "input": n,
            "prime_count": len(primes),
            "largest_prime": max(primes) if primes else None,
            "duration": end_time - start_time,
            "process_id": os.getpid()
        }
    
    @staticmethod
    def compare_threading_vs_processing():
        """스레딩 vs 프로세싱 비교"""
        print("동시성 처리 비교")
        print("=" * 50)
        
        # I/O 바운드 작업 (스레딩이 유리)
        print("\n1. I/O 바운드 작업 (다운로드 시뮬레이션)")
        urls = list(range(5))
        
        # 순차 처리
        start_time = time.time()
        sequential_results = [ConcurrencyExamples.download_simulation(url_id, 0.5) for url_id in urls]
        sequential_time = time.time() - start_time
        
        # 멀티스레딩
        start_time = time.time()
        with ThreadPoolExecutor(max_workers=3) as executor:
            threading_results = list(executor.map(
                lambda x: ConcurrencyExamples.download_simulation(x, 0.5), urls
            ))
        threading_time = time.time() - start_time
        
        print(f"순차 처리: {sequential_time:.2f}초")
        print(f"멀티스레딩: {threading_time:.2f}초")
        print(f"스레딩 속도 향상: {sequential_time / threading_time:.2f}배")
        
        # CPU 바운드 작업 (프로세싱이 유리)
        print("\n2. CPU 바운드 작업 (소수 찾기)")
        numbers = [1000, 1500, 2000, 2500, 3000]
        
        # 순차 처리
        start_time = time.time()
        sequential_cpu = [ConcurrencyExamples.cpu_intensive_task(n) for n in numbers]
        sequential_cpu_time = time.time() - start_time
        
        # 멀티프로세싱
        start_time = time.time()
        with ProcessPoolExecutor(max_workers=3) as executor:
            processing_results = list(executor.map(ConcurrencyExamples.cpu_intensive_task, numbers))
        processing_time = time.time() - start_time
        
        print(f"순차 처리: {sequential_cpu_time:.2f}초")
        print(f"멀티프로세싱: {processing_time:.2f}초")
        print(f"프로세싱 속도 향상: {sequential_cpu_time / processing_time:.2f}배")
        
        return {
            "io_bound": {
                "sequential": sequential_time,
                "threading": threading_time,
                "speedup": sequential_time / threading_time
            },
            "cpu_bound": {
                "sequential": sequential_cpu_time,
                "processing": processing_time,
                "speedup": sequential_cpu_time / processing_time
            }
        }


# =============================================================================
# 7. 데이터베이스 연결 (SQLite)
# =============================================================================

class DatabaseManager:
    """SQLite 데이터베이스 관리자"""
    
    def __init__(self, db_path: str = "example.db"):
        self.db_path = db_path
        self.connection = None
    
    def connect(self):
        """데이터베이스 연결"""
        try:
            self.connection = sqlite3.connect(self.db_path)
            self.connection.row_factory = sqlite3.Row  # 딕셔너리 형태로 결과 반환
            return True
        except Exception as e:
            print(f"데이터베이스 연결 실패: {e}")
            return False
    
    def disconnect(self):
        """데이터베이스 연결 해제"""
        if self.connection:
            self.connection.close()
            self.connection = None
    
    def create_tables(self):
        """테이블 생성"""
        if not self.connection:
            return False
        
        try:
            cursor = self.connection.cursor()
            
            # 직원 테이블
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS employees (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    department TEXT NOT NULL,
                    position TEXT,
                    salary INTEGER,
                    hire_date DATE,
                    email TEXT UNIQUE,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # 부서 테이블
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS departments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL,
                    manager_id INTEGER,
                    budget INTEGER,
                    FOREIGN KEY (manager_id) REFERENCES employees (id)
                )
            ''')
            
            self.connection.commit()
            return True
        
        except Exception as e:
            print(f"테이블 생성 실패: {e}")
            return False
    
    def insert_sample_data(self):
        """샘플 데이터 삽입"""
        if not self.connection:
            return False
        
        try:
            cursor = self.connection.cursor()
            
            # 부서 데이터
            departments = [
                ("개발팀", None, 5000000),
                ("마케팅팀", None, 3000000),
                ("인사팀", None, 2000000)
            ]
            
            cursor.executemany(
                "INSERT OR IGNORE INTO departments (name, manager_id, budget) VALUES (?, ?, ?)",
                departments
            )
            
            # 직원 데이터
            employees = [
                ("김철수", "개발팀", "시니어 개발자", 75000, "2020-03-15", "kim@company.com"),
                ("이영희", "마케팅팀", "마케팅 매니저", 65000, "2021-07-01", "lee@company.com"),
                ("박민수", "개발팀", "주니어 개발자", 55000, "2022-01-10", "park@company.com"),
                ("정수진", "인사팀", "인사 담당자", 60000, "2020-11-05", "jung@company.com"),
                ("최준호", "개발팀", "테크 리드", 85000, "2019-05-20", "choi@company.com")
            ]
            
            cursor.executemany(
                "INSERT OR IGNORE INTO employees (name, department, position, salary, hire_date, email) VALUES (?, ?, ?, ?, ?, ?)",
                employees
            )
            
            self.connection.commit()
            return True
        
        except Exception as e:
            print(f"데이터 삽입 실패: {e}")
            return False
    
    def query_employees(self, department: str = None) -> List[Dict[str, Any]]:
        """직원 조회"""
        if not self.connection:
            return []
        
        try:
            cursor = self.connection.cursor()
            
            if department:
                cursor.execute(
                    "SELECT * FROM employees WHERE department = ? ORDER BY name",
                    (department,)
                )
            else:
                cursor.execute("SELECT * FROM employees ORDER BY name")
            
            return [dict(row) for row in cursor.fetchall()]
        
        except Exception as e:
            print(f"직원 조회 실패: {e}")
            return []
    
    def get_department_statistics(self) -> List[Dict[str, Any]]:
        """부서별 통계"""
        if not self.connection:
            return []
        
        try:
            cursor = self.connection.cursor()
            cursor.execute('''
                SELECT 
                    department,
                    COUNT(*) as employee_count,
                    AVG(salary) as avg_salary,
                    MIN(salary) as min_salary,
                    MAX(salary) as max_salary,
                    SUM(salary) as total_salary
                FROM employees 
                GROUP BY department 
                ORDER BY employee_count DESC
            ''')
            
            return [dict(row) for row in cursor.fetchall()]
        
        except Exception as e:
            print(f"통계 조회 실패: {e}")
            return []
    
    def backup_to_json(self, output_file: str) -> bool:
        """데이터베이스를 JSON으로 백업"""
        if not self.connection:
            return False
        
        try:
            cursor = self.connection.cursor()
            
            # 모든 테이블 데이터 가져오기
            backup_data = {}
            
            # 직원 데이터
            cursor.execute("SELECT * FROM employees")
            backup_data["employees"] = [dict(row) for row in cursor.fetchall()]
            
            # 부서 데이터
            cursor.execute("SELECT * FROM departments")
            backup_data["departments"] = [dict(row) for row in cursor.fetchall()]
            
            backup_data["backup_date"] = datetime.datetime.now().isoformat()
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(backup_data, f, ensure_ascii=False, indent=2)
            
            return True
        
        except Exception as e:
            print(f"백업 실패: {e}")
            return False


# =============================================================================
# 실습 예제 및 통합 데모
# =============================================================================

def demonstrate_file_operations():
    """파일 시스템 작업 시연"""
    print("파일 시스템 작업 시연")
    print("=" * 50)
    
    # 임시 디렉토리 생성
    temp_dir = tempfile.mkdtemp()
    print(f"임시 디렉토리 생성: {temp_dir}")
    
    # 샘플 파일들 생성
    sample_files = [
        ("document.txt", "이것은 텍스트 문서입니다."),
        ("data.json", '{"name": "샘플", "value": 123}'),
        ("script.py", "print('Hello, World!')"),
        ("image.jpg", "가상의 이미지 데이터"),
        ("archive.zip", "가상의 압축 파일")
    ]
    
    for filename, content in sample_files:
        file_path = os.path.join(temp_dir, filename)
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
    
    # 디렉토리 분석
    dir_info = FileSystemOperations.explore_directory(temp_dir)
    print(f"\n디렉토리 분석 결과:")
    print(f"  총 파일 수: {dir_info['total_files']}")
    print(f"  총 크기: {dir_info['size']} bytes")
    print(f"  파일 목록:")
    for file_info in dir_info['files']:
        print(f"    {file_info['name']} ({file_info['size']} bytes)")
    
    # 파일 정리
    organize_dir = os.path.join(temp_dir, "organized")
    stats = FileSystemOperations.organize_files_by_extension(temp_dir, organize_dir)
    print(f"\n파일 정리 결과: {stats}")
    
    # 정리 후 cleanup
    shutil.rmtree(temp_dir)
    print(f"임시 디렉토리 정리 완료")


def demonstrate_datetime_utilities():
    """날짜/시간 유틸리티 시연"""
    print("\n날짜/시간 유틸리티 시연")
    print("=" * 50)
    
    # 현재 시간 정보
    time_info = DateTimeUtilities.get_current_time_info()
    print("현재 시간 정보:")
    for key, value in time_info.items():
        print(f"  {key}: {value}")
    
    # 나이 계산
    birth_date = "1990-05-15"
    age_info = DateTimeUtilities.calculate_age(birth_date)
    print(f"\n생년월일 {birth_date}의 나이 정보:")
    for key, value in age_info.items():
        print(f"  {key}: {value}")
    
    # 영업일 계산
    business_info = DateTimeUtilities.get_business_days("2024-01-01", "2024-01-31")
    print(f"\n2024년 1월 영업일 정보:")
    for key, value in business_info.items():
        print(f"  {key}: {value}")
    
    # 달력 생성
    calendar_str = DateTimeUtilities.generate_calendar_month(2024, 12)
    print(f"\n2024년 12월 달력:{calendar_str}")


def demonstrate_regex_utilities():
    """정규 표현식 유틸리티 시연"""
    print("\n정규 표현식 유틸리티 시연")
    print("=" * 50)
    
    # 이메일 검증
    emails = ["user@example.com", "invalid-email", "test@domain.co.kr"]
    print("이메일 검증:")
    for email in emails:
        result = RegexUtilities.validate_email(email)
        print(f"  {email}: {'유효' if result['valid'] else '무효'}")
    
    # 전화번호 검증
    phones = ["010-1234-5678", "02-123-4567", "invalid-phone"]
    print("\n전화번호 검증:")
    for phone in phones:
        result = RegexUtilities.validate_phone_number(phone)
        print(f"  {phone}: {'유효' if result['valid'] else '무효'}")
        if result['valid']:
            print(f"    타입: {result['type']}")
    
    # URL 추출
    text = "웹사이트 https://www.example.com 과 https://github.com/user/repo 를 확인하세요."
    urls = RegexUtilities.extract_urls(text)
    print(f"\nURL 추출 결과 ({len(urls)}개):")
    for url_info in urls:
        print(f"  {url_info['url']} (도메인: {url_info['domain']})")


def demonstrate_data_processing():
    """데이터 처리 시연"""
    print("\n데이터 처리 시연")
    print("=" * 50)
    
    # 임시 파일들 생성
    temp_dir = tempfile.mkdtemp()
    
    # JSON 파일 생성 및 처리
    json_file = os.path.join(temp_dir, "sample.json")
    if DataProcessor.create_sample_json(json_file):
        print("샘플 JSON 파일 생성 완료")
        
        json_result = DataProcessor.process_json_file(json_file)
        if json_result['success']:
            print(f"JSON 파일 분석:")
            print(f"  파일 크기: {json_result['file_size']} bytes")
            print(f"  구조 타입: {json_result['structure']['type']}")
            print(f"  최상위 키: {json_result['structure']['keys']}")
    
    # CSV 파일 생성 및 처리
    csv_file = os.path.join(temp_dir, "sample.csv")
    if DataProcessor.create_sample_csv(csv_file):
        print("\n샘플 CSV 파일 생성 완료")
        
        csv_result = DataProcessor.process_csv_file(csv_file)
        if csv_result['success']:
            print(f"CSV 파일 분석:")
            print(f"  행 수: {csv_result['row_count']}")
            print(f"  열 수: {csv_result['column_count']}")
            print(f"  컬럼: {csv_result['columns']}")
            print(f"  구분자: '{csv_result['delimiter']}'")
    
    # 정리
    shutil.rmtree(temp_dir)


def demonstrate_logging():
    """로깅 시스템 시연"""
    print("\n로깅 시스템 시연")
    print("=" * 50)
    
    # 로깅 매니저 생성
    log_manager = LoggingManager("demo.log")
    
    # 다양한 레벨의 로그 기록
    log_manager.log_info("애플리케이션 시작")
    log_manager.log_debug("디버그 정보: 변수 x = 10")
    log_manager.log_warning("경고: 메모리 사용량이 높습니다")
    log_manager.log_error("오류: 파일을 찾을 수 없습니다")
    log_manager.log_critical("치명적 오류: 데이터베이스 연결 실패")
    log_manager.log_info("애플리케이션 종료")
    
    # 로그 분석
    stats = log_manager.analyze_log_file()
    print("로그 파일 분석:")
    print(f"  총 로그 라인: {stats['total_lines']}")
    print(f"  레벨별 통계: {stats['levels']}")
    print(f"  파일 크기: {stats['file_size']} bytes")
    
    # 로그 파일 정리
    try:
        os.remove("demo.log")
    except FileNotFoundError:
        pass


def demonstrate_database():
    """데이터베이스 시연"""
    print("\n데이터베이스 시연")
    print("=" * 50)
    
    # 데이터베이스 매니저 생성
    db = DatabaseManager("demo.db")
    
    if db.connect():
        print("데이터베이스 연결 성공")
        
        # 테이블 생성 및 샘플 데이터 삽입
        if db.create_tables():
            print("테이블 생성 완료")
            
            if db.insert_sample_data():
                print("샘플 데이터 삽입 완료")
                
                # 직원 조회
                employees = db.query_employees()
                print(f"\n전체 직원 ({len(employees)}명):")
                for emp in employees:
                    print(f"  {emp['name']} - {emp['department']} ({emp['position']})")
                
                # 부서별 통계
                stats = db.get_department_statistics()
                print(f"\n부서별 통계:")
                for stat in stats:
                    print(f"  {stat['department']}: {stat['employee_count']}명, "
                          f"평균 급여: {stat['avg_salary']:,.0f}원")
                
                # JSON 백업
                backup_file = "db_backup.json"
                if db.backup_to_json(backup_file):
                    print(f"\n데이터베이스 백업 완료: {backup_file}")
                    
                    # 백업 파일 정리
                    try:
                        os.remove(backup_file)
                    except FileNotFoundError:
                        pass
        
        db.disconnect()
        print("데이터베이스 연결 해제")
    
    # 데이터베이스 파일 정리
    try:
        os.remove("demo.db")
    except FileNotFoundError:
        pass


def main():
    """메인 실행 함수"""
    print("Python 표준 라이브러리 종합 시연")
    print("=" * 70)
    
    demonstrate_file_operations()
    demonstrate_datetime_utilities()
    demonstrate_regex_utilities()
    demonstrate_data_processing()
    demonstrate_logging()
    demonstrate_database()
    
    # 동시성 처리 비교 (시간이 걸리므로 선택적 실행)
    run_concurrency = input("\n동시성 처리 비교를 실행하시겠습니까? (y/n): ").lower().strip()
    if run_concurrency == 'y':
        print("\n동시성 처리 비교 시연")
        print("=" * 50)
        ConcurrencyExamples.compare_threading_vs_processing()


if __name__ == "__main__":
    main()