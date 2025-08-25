"""
Python Week 7-8: 라이브러리와 프레임워크 - 웹 스크래핑

Requests와 BeautifulSoup을 사용한 웹 데이터 수집 기술을 학습합니다.
웹 페이지에서 정보를 추출하고 구조화된 데이터로 변환하는 방법을 다룹니다.

주요 학습 내용:
1. Requests 기초 - HTTP 요청과 응답
2. BeautifulSoup 기초 - HTML 파싱
3. 고급 스크래핑 기법
4. API 통합과 JSON 처리
5. 동적 웹 페이지 처리 (Selenium 기초)
6. 윤리적 스크래핑과 로봇 배제 표준
7. 실무 프로젝트

설치 필요: pip install requests beautifulsoup4 lxml selenium pandas
"""

import requests
from bs4 import BeautifulSoup
import json
import csv
import time
import random
from datetime import datetime, timedelta
import pandas as pd
from typing import List, Dict, Any, Optional
import re
from urllib.parse import urljoin, urlparse, parse_qs
import os
from pathlib import Path
import logging
from dataclasses import dataclass
import hashlib

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# =============================================================================
# 1. Requests 기초
# =============================================================================

class RequestsBasics:
    """Requests 라이브러리 기본 사용법"""
    
    @staticmethod
    def basic_requests_demo():
        """기본 HTTP 요청"""
        print("Requests 기본 사용법")
        print("=" * 50)
        
        # 테스트용 API 사용 (httpbin.org)
        base_url = "https://httpbin.org"
        
        # GET 요청
        print("\n1. GET 요청:")
        response = requests.get(f"{base_url}/get")
        print(f"상태 코드: {response.status_code}")
        print(f"응답 타입: {response.headers.get('content-type')}")
        
        # JSON 응답 처리
        if response.status_code == 200:
            data = response.json()
            print(f"응답 데이터 키: {list(data.keys())}")
            print(f"User-Agent: {data.get('headers', {}).get('User-Agent')}")
        
        # 파라미터 전달
        print("\n2. 파라미터를 포함한 GET 요청:")
        params = {
            'name': 'Python',
            'version': '3.9',
            'type': 'programming'
        }
        response = requests.get(f"{base_url}/get", params=params)
        data = response.json()
        print(f"전송된 파라미터: {data.get('args')}")
        
        # 헤더 설정
        print("\n3. 커스텀 헤더:")
        headers = {
            'User-Agent': 'Python Web Scraper 1.0',
            'Accept': 'application/json',
            'Custom-Header': 'MyValue'
        }
        response = requests.get(f"{base_url}/headers", headers=headers)
        data = response.json()
        print(f"전송된 헤더: {data.get('headers', {}).get('Custom-Header')}")
        
        # POST 요청
        print("\n4. POST 요청:")
        post_data = {
            'username': 'test_user',
            'email': 'test@example.com',
            'age': 25
        }
        response = requests.post(f"{base_url}/post", data=post_data)
        data = response.json()
        print(f"POST 데이터: {data.get('form')}")
        
        # JSON POST
        print("\n5. JSON POST 요청:")
        json_data = {
            'product': 'Laptop',
            'price': 1200,
            'specs': {
                'cpu': 'Intel i7',
                'ram': '16GB',
                'storage': '512GB SSD'
            }
        }
        response = requests.post(f"{base_url}/post", json=json_data)
        data = response.json()
        print(f"JSON 데이터: {data.get('json')}")
        
        return response
    
    @staticmethod
    def session_handling_demo():
        """세션 관리"""
        print("\n세션 관리")
        print("=" * 50)
        
        # 세션 생성
        session = requests.Session()
        
        # 세션 기본 헤더 설정
        session.headers.update({
            'User-Agent': 'Python Session Manager',
            'Accept-Language': 'ko-KR,ko;q=0.9,en;q=0.8'
        })
        
        # 쿠키 설정
        print("1. 쿠키 설정:")
        response = session.get('https://httpbin.org/cookies/set/session_id/abc123')
        print(f"설정된 쿠키: {dict(session.cookies)}")
        
        # 쿠키 확인
        print("\n2. 쿠키 확인:")
        response = session.get('https://httpbin.org/cookies')
        data = response.json()
        print(f"현재 쿠키: {data.get('cookies')}")
        
        # 세션 종료
        session.close()
        
        return session
    
    @staticmethod
    def error_handling_demo():
        """에러 처리"""
        print("\n에러 처리")
        print("=" * 50)
        
        test_urls = [
            ('https://httpbin.org/status/200', '정상'),
            ('https://httpbin.org/status/404', '404 Not Found'),
            ('https://httpbin.org/status/500', '500 Server Error'),
            ('https://httpbin.org/delay/10', '타임아웃 테스트'),
            ('https://invalid-url-that-does-not-exist.com', '잘못된 URL')
        ]
        
        for url, description in test_urls:
            print(f"\n테스트: {description}")
            try:
                response = requests.get(url, timeout=3)
                response.raise_for_status()  # 4xx, 5xx 에러 발생시 예외 발생
                print(f"  ✓ 성공: 상태 코드 {response.status_code}")
                
            except requests.exceptions.Timeout:
                print(f"  ✗ 타임아웃 에러")
            except requests.exceptions.ConnectionError:
                print(f"  ✗ 연결 에러")
            except requests.exceptions.HTTPError as e:
                print(f"  ✗ HTTP 에러: {e}")
            except requests.exceptions.RequestException as e:
                print(f"  ✗ 요청 에러: {e}")
    
    @staticmethod
    def download_file_demo():
        """파일 다운로드"""
        print("\n파일 다운로드")
        print("=" * 50)
        
        # 작은 이미지 다운로드
        image_url = "https://via.placeholder.com/150"
        
        # 방법 1: 메모리에 전체 로드
        print("1. 메모리 로드 방식:")
        response = requests.get(image_url)
        if response.status_code == 200:
            with open('downloaded_image.png', 'wb') as f:
                f.write(response.content)
            print(f"  파일 저장 완료: downloaded_image.png ({len(response.content)} bytes)")
        
        # 방법 2: 스트리밍 다운로드 (큰 파일용)
        print("\n2. 스트리밍 방식:")
        response = requests.get(image_url, stream=True)
        if response.status_code == 200:
            with open('streamed_image.png', 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            print(f"  스트리밍 저장 완료: streamed_image.png")
        
        # 정리
        try:
            os.remove('downloaded_image.png')
            os.remove('streamed_image.png')
        except FileNotFoundError:
            pass


# =============================================================================
# 2. BeautifulSoup 기초
# =============================================================================

class BeautifulSoupBasics:
    """BeautifulSoup HTML 파싱 기초"""
    
    @staticmethod
    def create_sample_html():
        """테스트용 HTML 생성"""
        html_content = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>샘플 웹 페이지</title>
        </head>
        <body>
            <div class="container">
                <h1 id="main-title">웹 스크래핑 학습</h1>
                <nav>
                    <ul class="menu">
                        <li><a href="/home">홈</a></li>
                        <li><a href="/about">소개</a></li>
                        <li><a href="/contact">연락처</a></li>
                    </ul>
                </nav>
                
                <div class="content">
                    <article class="post" data-id="1">
                        <h2>첫 번째 포스트</h2>
                        <p class="author">작성자: 김철수</p>
                        <p class="date">2024-01-15</p>
                        <p class="text">Python으로 웹 스크래핑을 배워봅시다.</p>
                        <div class="tags">
                            <span class="tag">Python</span>
                            <span class="tag">웹스크래핑</span>
                        </div>
                    </article>
                    
                    <article class="post" data-id="2">
                        <h2>두 번째 포스트</h2>
                        <p class="author">작성자: 이영희</p>
                        <p class="date">2024-01-16</p>
                        <p class="text">BeautifulSoup은 매우 유용한 라이브러리입니다.</p>
                        <div class="tags">
                            <span class="tag">BeautifulSoup</span>
                            <span class="tag">파싱</span>
                        </div>
                    </article>
                </div>
                
                <table class="data-table">
                    <thead>
                        <tr>
                            <th>제품명</th>
                            <th>가격</th>
                            <th>재고</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr>
                            <td>노트북</td>
                            <td>1,200,000원</td>
                            <td>5</td>
                        </tr>
                        <tr>
                            <td>마우스</td>
                            <td>30,000원</td>
                            <td>15</td>
                        </tr>
                        <tr>
                            <td>키보드</td>
                            <td>80,000원</td>
                            <td>10</td>
                        </tr>
                    </tbody>
                </table>
            </div>
        </body>
        </html>
        """
        return html_content
    
    @staticmethod
    def basic_parsing_demo():
        """기본 파싱"""
        print("\nBeautifulSoup 기본 파싱")
        print("=" * 50)
        
        html = BeautifulSoupBasics.create_sample_html()
        soup = BeautifulSoup(html, 'html.parser')
        
        # 1. 태그 찾기
        print("1. 태그 찾기:")
        title = soup.find('title')
        print(f"  제목: {title.text}")
        
        h1 = soup.find('h1')
        print(f"  H1: {h1.text}")
        print(f"  H1 ID: {h1.get('id')}")
        
        # 2. CSS 선택자
        print("\n2. CSS 선택자:")
        main_title = soup.select_one('#main-title')
        print(f"  ID 선택자: {main_title.text}")
        
        posts = soup.select('.post')
        print(f"  클래스 선택자: {len(posts)}개 포스트 발견")
        
        # 3. 모든 링크 추출
        print("\n3. 링크 추출:")
        links = soup.find_all('a')
        for link in links:
            print(f"  {link.text}: {link.get('href')}")
        
        # 4. 속성으로 찾기
        print("\n4. 속성으로 찾기:")
        post_with_id = soup.find('article', {'data-id': '1'})
        if post_with_id:
            title = post_with_id.find('h2').text
            print(f"  data-id=1인 포스트: {title}")
        
        # 5. 텍스트 검색
        print("\n5. 텍스트 검색:")
        author_tags = soup.find_all(text=re.compile('작성자'))
        print(f"  '작성자' 텍스트 발견: {len(author_tags)}개")
        
        return soup
    
    @staticmethod
    def extract_structured_data():
        """구조화된 데이터 추출"""
        print("\n구조화된 데이터 추출")
        print("=" * 50)
        
        html = BeautifulSoupBasics.create_sample_html()
        soup = BeautifulSoup(html, 'html.parser')
        
        # 1. 포스트 데이터 추출
        print("1. 포스트 데이터:")
        posts = []
        for article in soup.select('.post'):
            post = {
                'id': article.get('data-id'),
                'title': article.find('h2').text,
                'author': article.find('p', class_='author').text.replace('작성자: ', ''),
                'date': article.find('p', class_='date').text,
                'content': article.find('p', class_='text').text,
                'tags': [tag.text for tag in article.select('.tag')]
            }
            posts.append(post)
            print(f"  포스트 {post['id']}: {post['title']} by {post['author']}")
        
        # 2. 테이블 데이터 추출
        print("\n2. 테이블 데이터:")
        table = soup.find('table', class_='data-table')
        headers = [th.text for th in table.find_all('th')]
        
        table_data = []
        for row in table.find_all('tr')[1:]:  # 헤더 제외
            cells = row.find_all('td')
            if cells:
                row_data = {headers[i]: cells[i].text for i in range(len(cells))}
                table_data.append(row_data)
                print(f"  {row_data}")
        
        # 3. 네비게이션 메뉴 추출
        print("\n3. 네비게이션 메뉴:")
        menu_items = []
        for li in soup.select('.menu li'):
            link = li.find('a')
            menu_items.append({
                'text': link.text,
                'href': link.get('href')
            })
            print(f"  {link.text} -> {link.get('href')}")
        
        return posts, table_data, menu_items
    
    @staticmethod
    def navigation_demo():
        """DOM 탐색"""
        print("\nDOM 탐색")
        print("=" * 50)
        
        html = BeautifulSoupBasics.create_sample_html()
        soup = BeautifulSoup(html, 'html.parser')
        
        # 첫 번째 포스트 선택
        first_post = soup.find('article', class_='post')
        
        # 1. 부모 탐색
        print("1. 부모 요소:")
        parent = first_post.parent
        print(f"  부모 태그: {parent.name}")
        print(f"  부모 클래스: {parent.get('class')}")
        
        # 2. 형제 탐색
        print("\n2. 형제 요소:")
        next_sibling = first_post.find_next_sibling('article')
        if next_sibling:
            print(f"  다음 포스트: {next_sibling.find('h2').text}")
        
        # 3. 자식 탐색
        print("\n3. 자식 요소:")
        children = list(first_post.children)
        print(f"  자식 수: {len([c for c in children if c.name])}")  # 텍스트 노드 제외
        
        for child in first_post.children:
            if child.name:  # 태그인 경우만
                print(f"    - {child.name}: {child.get('class')}")
        
        # 4. 자손 탐색
        print("\n4. 모든 자손 태그:")
        all_tags = first_post.find_all()
        tag_counts = {}
        for tag in all_tags:
            tag_counts[tag.name] = tag_counts.get(tag.name, 0) + 1
        
        for tag_name, count in tag_counts.items():
            print(f"  {tag_name}: {count}개")


# =============================================================================
# 3. 고급 스크래핑 기법
# =============================================================================

class AdvancedScraping:
    """고급 스크래핑 기법"""
    
    @staticmethod
    def rate_limiter(min_delay: float = 1.0, max_delay: float = 3.0):
        """요청 속도 제한 데코레이터"""
        def decorator(func):
            def wrapper(*args, **kwargs):
                delay = random.uniform(min_delay, max_delay)
                logger.info(f"대기 중... {delay:.2f}초")
                time.sleep(delay)
                return func(*args, **kwargs)
            return wrapper
        return decorator
    
    @staticmethod
    def create_scraper_session():
        """스크래퍼용 세션 생성"""
        session = requests.Session()
        
        # 실제 브라우저처럼 보이는 헤더 설정
        session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'ko-KR,ko;q=0.9,en;q=0.8',
            'Accept-Encoding': 'gzip, deflate, br',
            'DNT': '1',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1'
        })
        
        # 재시도 설정
        from requests.adapters import HTTPAdapter
        from requests.packages.urllib3.util.retry import Retry
        
        retry_strategy = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
            method_whitelist=["HEAD", "GET", "OPTIONS"]
        )
        
        adapter = HTTPAdapter(max_retries=retry_strategy)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        
        return session
    
    @staticmethod
    @rate_limiter()
    def scrape_with_cache(url: str, cache_dir: str = 'cache'):
        """캐싱을 활용한 스크래핑"""
        print(f"\n캐싱 스크래핑: {url}")
        
        # 캐시 디렉토리 생성
        Path(cache_dir).mkdir(exist_ok=True)
        
        # URL을 기반으로 캐시 파일명 생성
        cache_key = hashlib.md5(url.encode()).hexdigest()
        cache_file = Path(cache_dir) / f"{cache_key}.html"
        
        # 캐시 확인
        if cache_file.exists():
            cache_age = time.time() - cache_file.stat().st_mtime
            if cache_age < 3600:  # 1시간 이내면 캐시 사용
                logger.info(f"캐시 사용 (나이: {cache_age:.0f}초)")
                with open(cache_file, 'r', encoding='utf-8') as f:
                    return f.read()
        
        # 새로 요청
        logger.info("새로운 요청 수행")
        session = AdvancedScraping.create_scraper_session()
        response = session.get(url)
        response.raise_for_status()
        
        # 캐시 저장
        with open(cache_file, 'w', encoding='utf-8') as f:
            f.write(response.text)
        
        return response.text
    
    @staticmethod
    def handle_pagination():
        """페이지네이션 처리"""
        print("\n페이지네이션 처리 예제")
        print("=" * 50)
        
        # 시뮬레이션용 페이지 생성 함수
        def create_page_html(page_num: int, total_pages: int = 5):
            items = [f"Item {i}" for i in range((page_num-1)*10 + 1, page_num*10 + 1)]
            
            html = f"""
            <html>
            <body>
                <h1>Page {page_num}</h1>
                <ul class="items">
                    {''.join(f'<li>{item}</li>' for item in items)}
                </ul>
                <div class="pagination">
            """
            
            for p in range(1, total_pages + 1):
                if p == page_num:
                    html += f'<span class="current">{p}</span> '
                else:
                    html += f'<a href="/page/{p}">{p}</a> '
            
            if page_num < total_pages:
                html += f'<a href="/page/{page_num + 1}" class="next">Next</a>'
            
            html += """
                </div>
            </body>
            </html>
            """
            return html
        
        # 모든 페이지 스크래핑
        all_items = []
        page = 1
        max_pages = 5
        
        while page <= max_pages:
            print(f"페이지 {page} 스크래핑...")
            
            # 페이지 HTML 가져오기 (시뮬레이션)
            html = create_page_html(page, max_pages)
            soup = BeautifulSoup(html, 'html.parser')
            
            # 아이템 추출
            items = soup.select('.items li')
            for item in items:
                all_items.append(item.text)
            
            # 다음 페이지 확인
            next_link = soup.find('a', class_='next')
            if next_link:
                page += 1
                time.sleep(0.5)  # 속도 제한
            else:
                break
        
        print(f"\n총 {len(all_items)}개 아이템 수집 완료")
        print(f"처음 5개: {all_items[:5]}")
        print(f"마지막 5개: {all_items[-5:]}")
        
        return all_items
    
    @staticmethod
    def handle_javascript_rendered():
        """JavaScript로 렌더링되는 페이지 처리 (Selenium 시뮬레이션)"""
        print("\nJavaScript 렌더링 페이지 처리")
        print("=" * 50)
        
        # Selenium 설치 안내
        print("실제 JavaScript 렌더링 페이지 스크래핑:")
        print("1. Selenium 설치: pip install selenium")
        print("2. 웹드라이버 다운로드 (Chrome, Firefox 등)")
        print("\n예제 코드:")
        
        selenium_example = """
        from selenium import webdriver
        from selenium.webdriver.common.by import By
        from selenium.webdriver.support.ui import WebDriverWait
        from selenium.webdriver.support import expected_conditions as EC
        
        # 드라이버 생성
        driver = webdriver.Chrome()  # 또는 Firefox()
        
        try:
            # 페이지 로드
            driver.get('https://example.com')
            
            # JavaScript 실행 대기
            wait = WebDriverWait(driver, 10)
            element = wait.until(
                EC.presence_of_element_located((By.CLASS_NAME, 'dynamic-content'))
            )
            
            # 페이지 소스 가져오기
            html = driver.page_source
            soup = BeautifulSoup(html, 'html.parser')
            
            # 데이터 추출
            data = soup.find_all('div', class_='item')
            
        finally:
            driver.quit()
        """
        
        print(selenium_example)
        
        # 시뮬레이션 데이터
        simulated_data = {
            'dynamic_content': [
                {'id': 1, 'title': 'Dynamic Item 1', 'loaded_by': 'JavaScript'},
                {'id': 2, 'title': 'Dynamic Item 2', 'loaded_by': 'AJAX'},
                {'id': 3, 'title': 'Dynamic Item 3', 'loaded_by': 'React'}
            ]
        }
        
        return simulated_data


# =============================================================================
# 4. API 통합
# =============================================================================

class APIIntegration:
    """API 통합과 JSON 처리"""
    
    @staticmethod
    def github_api_demo():
        """GitHub API 사용 예제"""
        print("\nGitHub API 사용 예제")
        print("=" * 50)
        
        # GitHub API 엔드포인트
        base_url = "https://api.github.com"
        
        # 1. 사용자 정보 조회
        username = "torvalds"  # Linus Torvalds
        
        try:
            response = requests.get(f"{base_url}/users/{username}")
            response.raise_for_status()
            
            user_data = response.json()
            
            print(f"사용자: {user_data['name']}")
            print(f"회사: {user_data.get('company', 'N/A')}")
            print(f"위치: {user_data.get('location', 'N/A')}")
            print(f"공개 저장소: {user_data['public_repos']}")
            print(f"팔로워: {user_data['followers']}")
            print(f"팔로잉: {user_data['following']}")
            
            # 2. 저장소 목록 조회
            repos_response = requests.get(
                f"{base_url}/users/{username}/repos",
                params={'sort': 'updated', 'per_page': 5}
            )
            repos_response.raise_for_status()
            
            repos = repos_response.json()
            
            print(f"\n최근 업데이트된 저장소:")
            for repo in repos:
                print(f"  - {repo['name']}: ⭐ {repo['stargazers_count']}")
            
        except requests.exceptions.RequestException as e:
            print(f"API 요청 실패: {e}")
        
        return user_data if 'user_data' in locals() else None
    
    @staticmethod
    def rest_api_wrapper():
        """REST API 래퍼 클래스"""
        
        class APIClient:
            """일반적인 REST API 클라이언트"""
            
            def __init__(self, base_url: str, api_key: Optional[str] = None):
                self.base_url = base_url.rstrip('/')
                self.session = requests.Session()
                
                if api_key:
                    self.session.headers['Authorization'] = f'Bearer {api_key}'
                
                self.session.headers.update({
                    'Content-Type': 'application/json',
                    'Accept': 'application/json'
                })
            
            def get(self, endpoint: str, params: Optional[dict] = None) -> dict:
                """GET 요청"""
                url = f"{self.base_url}/{endpoint.lstrip('/')}"
                response = self.session.get(url, params=params)
                response.raise_for_status()
                return response.json()
            
            def post(self, endpoint: str, data: dict) -> dict:
                """POST 요청"""
                url = f"{self.base_url}/{endpoint.lstrip('/')}"
                response = self.session.post(url, json=data)
                response.raise_for_status()
                return response.json()
            
            def put(self, endpoint: str, data: dict) -> dict:
                """PUT 요청"""
                url = f"{self.base_url}/{endpoint.lstrip('/')}"
                response = self.session.put(url, json=data)
                response.raise_for_status()
                return response.json()
            
            def delete(self, endpoint: str) -> bool:
                """DELETE 요청"""
                url = f"{self.base_url}/{endpoint.lstrip('/')}"
                response = self.session.delete(url)
                response.raise_for_status()
                return response.status_code == 204
            
            def close(self):
                """세션 종료"""
                self.session.close()
        
        # 사용 예제
        print("\nREST API 클라이언트 사용 예제:")
        
        # JSONPlaceholder API 사용 (테스트용 API)
        client = APIClient('https://jsonplaceholder.typicode.com')
        
        try:
            # GET 예제
            posts = client.get('/posts', params={'_limit': 3})
            print(f"포스트 {len(posts)}개 조회")
            
            for post in posts:
                print(f"  - {post['title'][:50]}...")
            
            # POST 예제
            new_post = {
                'title': 'Test Post',
                'body': 'This is a test post',
                'userId': 1
            }
            created = client.post('/posts', new_post)
            print(f"\n새 포스트 생성: ID = {created.get('id')}")
            
        finally:
            client.close()
        
        return APIClient


# =============================================================================
# 5. 실무 프로젝트
# =============================================================================

@dataclass
class Product:
    """제품 데이터 클래스"""
    title: str
    price: float
    description: str
    image_url: str
    rating: Optional[float] = None
    reviews: Optional[int] = None
    availability: str = "In Stock"
    
    def to_dict(self) -> dict:
        return {
            'title': self.title,
            'price': self.price,
            'description': self.description,
            'image_url': self.image_url,
            'rating': self.rating,
            'reviews': self.reviews,
            'availability': self.availability
        }


class EcommerceScraper:
    """이커머스 사이트 스크래퍼 (시뮬레이션)"""
    
    def __init__(self):
        self.session = AdvancedScraping.create_scraper_session()
        self.products = []
    
    def create_mock_product_page(self, product_id: int) -> str:
        """테스트용 제품 페이지 HTML 생성"""
        products_data = [
            {
                'title': 'Gaming Laptop Pro',
                'price': 1299.99,
                'description': 'High-performance gaming laptop with RTX graphics',
                'rating': 4.5,
                'reviews': 234,
                'image': '/images/laptop.jpg'
            },
            {
                'title': 'Wireless Mouse X1',
                'price': 49.99,
                'description': 'Ergonomic wireless mouse with 3-year battery life',
                'rating': 4.2,
                'reviews': 567,
                'image': '/images/mouse.jpg'
            },
            {
                'title': 'Mechanical Keyboard RGB',
                'price': 89.99,
                'description': 'RGB backlit mechanical keyboard with blue switches',
                'rating': 4.7,
                'reviews': 123,
                'image': '/images/keyboard.jpg'
            }
        ]
        
        product = products_data[product_id % len(products_data)]
        
        html = f"""
        <html>
        <body>
            <div class="product-container">
                <h1 class="product-title">{product['title']}</h1>
                <div class="product-price">${product['price']}</div>
                <div class="product-description">{product['description']}</div>
                <div class="product-rating">
                    <span class="rating-value">{product['rating']}</span>
                    <span class="review-count">({product['reviews']} reviews)</span>
                </div>
                <img class="product-image" src="{product['image']}" alt="{product['title']}">
                <div class="availability">In Stock</div>
            </div>
        </body>
        </html>
        """
        return html
    
    def scrape_product(self, product_id: int) -> Optional[Product]:
        """제품 정보 스크래핑"""
        try:
            # 실제로는 URL에서 가져오지만, 여기서는 시뮬레이션
            html = self.create_mock_product_page(product_id)
            soup = BeautifulSoup(html, 'html.parser')
            
            # 데이터 추출
            title = soup.find('h1', class_='product-title').text.strip()
            price_text = soup.find('div', class_='product-price').text.strip()
            price = float(price_text.replace('$', '').replace(',', ''))
            description = soup.find('div', class_='product-description').text.strip()
            image_url = soup.find('img', class_='product-image')['src']
            
            # 평점 처리
            rating_elem = soup.find('span', class_='rating-value')
            rating = float(rating_elem.text) if rating_elem else None
            
            # 리뷰 수 처리
            review_elem = soup.find('span', class_='review-count')
            if review_elem:
                reviews = int(re.search(r'\d+', review_elem.text).group())
            else:
                reviews = None
            
            # 재고 상태
            availability_elem = soup.find('div', class_='availability')
            availability = availability_elem.text.strip() if availability_elem else "Unknown"
            
            product = Product(
                title=title,
                price=price,
                description=description,
                image_url=image_url,
                rating=rating,
                reviews=reviews,
                availability=availability
            )
            
            return product
            
        except Exception as e:
            logger.error(f"제품 스크래핑 실패: {e}")
            return None
    
    def scrape_multiple_products(self, product_ids: List[int]) -> List[Product]:
        """여러 제품 스크래핑"""
        products = []
        
        for product_id in product_ids:
            logger.info(f"제품 {product_id} 스크래핑 중...")
            product = self.scrape_product(product_id)
            
            if product:
                products.append(product)
                logger.info(f"  ✓ {product.title} (${product.price})")
            
            # 속도 제한
            time.sleep(random.uniform(0.5, 1.5))
        
        self.products = products
        return products
    
    def save_to_csv(self, filename: str = 'products.csv'):
        """CSV 파일로 저장"""
        if not self.products:
            logger.warning("저장할 제품이 없습니다.")
            return
        
        df = pd.DataFrame([p.to_dict() for p in self.products])
        df.to_csv(filename, index=False, encoding='utf-8-sig')
        logger.info(f"{len(self.products)}개 제품을 {filename}에 저장했습니다.")
    
    def save_to_json(self, filename: str = 'products.json'):
        """JSON 파일로 저장"""
        if not self.products:
            logger.warning("저장할 제품이 없습니다.")
            return
        
        data = [p.to_dict() for p in self.products]
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"{len(self.products)}개 제품을 {filename}에 저장했습니다.")


class NewsScraper:
    """뉴스 스크래퍼 (시뮬레이션)"""
    
    @staticmethod
    def create_mock_news_site() -> str:
        """테스트용 뉴스 사이트 HTML"""
        html = """
        <html>
        <body>
            <div class="news-container">
                <article class="news-item">
                    <h2 class="headline">Python 3.12 Released with Major Performance Improvements</h2>
                    <div class="meta">
                        <span class="author">John Doe</span>
                        <span class="date">2024-01-20</span>
                        <span class="category">Technology</span>
                    </div>
                    <p class="summary">The latest version of Python brings significant speed improvements...</p>
                    <a href="/article/1" class="read-more">Read More</a>
                </article>
                
                <article class="news-item">
                    <h2 class="headline">AI Revolution: ChatGPT Updates Transform Industry</h2>
                    <div class="meta">
                        <span class="author">Jane Smith</span>
                        <span class="date">2024-01-19</span>
                        <span class="category">AI</span>
                    </div>
                    <p class="summary">Latest AI developments are reshaping how businesses operate...</p>
                    <a href="/article/2" class="read-more">Read More</a>
                </article>
                
                <article class="news-item">
                    <h2 class="headline">Web Scraping Best Practices for 2024</h2>
                    <div class="meta">
                        <span class="author">Bob Johnson</span>
                        <span class="date">2024-01-18</span>
                        <span class="category">Web Development</span>
                    </div>
                    <p class="summary">Learn the ethical and efficient ways to scrape web data...</p>
                    <a href="/article/3" class="read-more">Read More</a>
                </article>
            </div>
        </body>
        </html>
        """
        return html
    
    @staticmethod
    def scrape_news():
        """뉴스 스크래핑"""
        print("\n뉴스 스크래핑 프로젝트")
        print("=" * 50)
        
        html = NewsScraper.create_mock_news_site()
        soup = BeautifulSoup(html, 'html.parser')
        
        articles = []
        
        for article in soup.find_all('article', class_='news-item'):
            news_data = {
                'headline': article.find('h2', class_='headline').text.strip(),
                'author': article.find('span', class_='author').text.strip(),
                'date': article.find('span', class_='date').text.strip(),
                'category': article.find('span', class_='category').text.strip(),
                'summary': article.find('p', class_='summary').text.strip(),
                'link': article.find('a', class_='read-more')['href']
            }
            articles.append(news_data)
            
            print(f"\n제목: {news_data['headline']}")
            print(f"작성자: {news_data['author']} | 날짜: {news_data['date']}")
            print(f"카테고리: {news_data['category']}")
            print(f"요약: {news_data['summary'][:50]}...")
        
        # DataFrame으로 변환
        df = pd.DataFrame(articles)
        print(f"\n총 {len(articles)}개 기사 수집 완료")
        
        return df


# =============================================================================
# 6. 윤리적 스크래핑
# =============================================================================

class EthicalScraping:
    """윤리적 스크래핑 가이드"""
    
    @staticmethod
    def check_robots_txt(url: str):
        """robots.txt 확인"""
        print("\nrobots.txt 확인")
        print("=" * 50)
        
        parsed_url = urlparse(url)
        robots_url = f"{parsed_url.scheme}://{parsed_url.netloc}/robots.txt"
        
        try:
            response = requests.get(robots_url)
            if response.status_code == 200:
                print(f"robots.txt 내용 (처음 20줄):")
                lines = response.text.split('\n')[:20]
                for line in lines:
                    print(f"  {line}")
                
                # User-agent와 Disallow 규칙 파싱
                rules = {}
                current_agent = None
                
                for line in response.text.split('\n'):
                    line = line.strip()
                    if line.startswith('User-agent:'):
                        current_agent = line.split(':', 1)[1].strip()
                        rules[current_agent] = []
                    elif line.startswith('Disallow:') and current_agent:
                        path = line.split(':', 1)[1].strip()
                        if path:
                            rules[current_agent].append(path)
                
                return rules
            else:
                print(f"robots.txt를 찾을 수 없습니다 (상태 코드: {response.status_code})")
                return None
                
        except Exception as e:
            print(f"robots.txt 확인 실패: {e}")
            return None
    
    @staticmethod
    def best_practices():
        """스크래핑 모범 사례"""
        print("\n웹 스크래핑 모범 사례")
        print("=" * 50)
        
        practices = """
        1. robots.txt 준수
           - 사이트의 robots.txt 파일 확인
           - Disallow 규칙 준수
           - Crawl-delay 지시사항 따르기
        
        2. 요청 속도 제한
           - 요청 간 적절한 지연 시간 (최소 1초)
           - 동시 요청 수 제한
           - 피크 시간 피하기
        
        3. 적절한 User-Agent 설정
           - 봇임을 명시
           - 연락처 정보 포함
           - 예: 'MyBot/1.0 (contact@example.com)'
        
        4. 캐싱 활용
           - 동일한 페이지 반복 요청 방지
           - 로컬 캐시 구현
           - 캐시 만료 시간 설정
        
        5. 에러 처리
           - 4xx, 5xx 에러 시 재시도 제한
           - 429 (Too Many Requests) 적절히 처리
           - 백오프 전략 구현
        
        6. 법적/윤리적 고려사항
           - 저작권 확인
           - 개인정보 수집 주의
           - 서비스 약관 확인
           - 상업적 이용 시 허가 필요
        
        7. 서버 부하 최소화
           - 필요한 데이터만 요청
           - 오프피크 시간 활용
           - API가 있다면 API 우선 사용
        """
        
        print(practices)
        
        # 예제 구현
        print("\n모범 사례 구현 예제:")
        
        class EthicalScraper:
            def __init__(self, bot_name: str, contact: str):
                self.session = requests.Session()
                self.session.headers['User-Agent'] = f'{bot_name} ({contact})'
                self.min_delay = 1.0  # 최소 지연 시간
                self.last_request_time = 0
            
            def get(self, url: str) -> Optional[requests.Response]:
                # 속도 제한
                elapsed = time.time() - self.last_request_time
                if elapsed < self.min_delay:
                    time.sleep(self.min_delay - elapsed)
                
                try:
                    response = self.session.get(url, timeout=10)
                    self.last_request_time = time.time()
                    
                    # 429 에러 처리
                    if response.status_code == 429:
                        retry_after = response.headers.get('Retry-After', 60)
                        logger.warning(f"Rate limit hit. Waiting {retry_after} seconds...")
                        time.sleep(int(retry_after))
                        return self.get(url)  # 재시도
                    
                    response.raise_for_status()
                    return response
                    
                except requests.exceptions.RequestException as e:
                    logger.error(f"Request failed: {e}")
                    return None
        
        print("EthicalScraper 클래스 구현 완료")
        
        return EthicalScraper


# =============================================================================
# 실행 함수들
# =============================================================================

def demonstrate_requests():
    """Requests 시연"""
    print("Requests 라이브러리 학습")
    print("=" * 70)
    
    RequestsBasics.basic_requests_demo()
    RequestsBasics.session_handling_demo()
    RequestsBasics.error_handling_demo()
    RequestsBasics.download_file_demo()


def demonstrate_beautifulsoup():
    """BeautifulSoup 시연"""
    print("\nBeautifulSoup HTML 파싱 학습")
    print("=" * 70)
    
    soup = BeautifulSoupBasics.basic_parsing_demo()
    posts, table_data, menu = BeautifulSoupBasics.extract_structured_data()
    BeautifulSoupBasics.navigation_demo()


def demonstrate_advanced_techniques():
    """고급 기법 시연"""
    print("\n고급 스크래핑 기법")
    print("=" * 70)
    
    # 페이지네이션
    items = AdvancedScraping.handle_pagination()
    
    # JavaScript 렌더링
    js_data = AdvancedScraping.handle_javascript_rendered()
    
    # API 통합
    github_data = APIIntegration.github_api_demo()
    APIClient = APIIntegration.rest_api_wrapper()


def demonstrate_projects():
    """실무 프로젝트 시연"""
    print("\n실무 프로젝트")
    print("=" * 70)
    
    # 이커머스 스크래퍼
    print("\n1. 이커머스 제품 스크래핑:")
    scraper = EcommerceScraper()
    products = scraper.scrape_multiple_products([1, 2, 3])
    
    if products:
        scraper.save_to_json('products.json')
        scraper.save_to_csv('products.csv')
        
        # 정리
        try:
            os.remove('products.json')
            os.remove('products.csv')
        except FileNotFoundError:
            pass
    
    # 뉴스 스크래퍼
    print("\n2. 뉴스 스크래핑:")
    news_df = NewsScraper.scrape_news()
    
    return products, news_df


def demonstrate_ethical_scraping():
    """윤리적 스크래핑 시연"""
    print("\n윤리적 스크래핑")
    print("=" * 70)
    
    # robots.txt 확인
    rules = EthicalScraping.check_robots_txt('https://www.google.com')
    
    # 모범 사례
    EthicalScraper = EthicalScraping.best_practices()


if __name__ == "__main__":
    print("웹 스크래핑 종합 학습")
    print("=" * 70)
    
    try:
        demonstrate_requests()
        demonstrate_beautifulsoup()
        demonstrate_advanced_techniques()
        demonstrate_projects()
        demonstrate_ethical_scraping()
        
        print("\n학습 완료!")
        print("\n중요 포인트:")
        print("1. robots.txt를 항상 확인하고 준수하세요")
        print("2. 적절한 지연 시간을 두고 요청하세요")
        print("3. User-Agent를 명확히 설정하세요")
        print("4. 에러 처리를 철저히 하세요")
        print("5. 가능하면 API를 우선 사용하세요")
        
        print("\n다음 단계: Flask 웹 프레임워크")
        
    except ImportError as e:
        print(f"라이브러리 설치 필요: {e}")
        print("다음 명령어로 설치하세요:")
        print("pip install requests beautifulsoup4 lxml pandas")