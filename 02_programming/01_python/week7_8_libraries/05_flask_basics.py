"""
Flask 웹 프레임워크 기초
====================

Flask는 Python으로 웹 애플리케이션을 만들 때 가장 인기 있는 마이크로 프레임워크입니다.
간단하고 유연하며 확장 가능한 구조로 소규모부터 대규모 웹 애플리케이션까지 개발할 수 있습니다.

주요 특징:
- 경량이면서 확장 가능한 마이크로 프레임워크
- 간단한 구조와 직관적인 API
- Jinja2 템플릿 엔진 내장
- RESTful 요청 처리 지원
- 개발 서버와 디버거 내장

설치방법:
pip install Flask

참고: 실제 실행하려면 Flask 설치가 필요합니다.
"""

# 1. 기본 Flask 애플리케이션
print("=" * 50)
print("1. 기본 Flask 애플리케이션")
print("=" * 50)

"""
from flask import Flask

app = Flask(__name__)

@app.route('/')
def hello():
    return 'Hello, World!'

@app.route('/user/<name>')
def user(name):
    return f'Hello, {name}!'

if __name__ == '__main__':
    app.run(debug=True)
"""

print("Flask 애플리케이션의 기본 구조:")
print("- Flask(__name__): 애플리케이션 인스턴스 생성")
print("- @app.route(): URL 경로와 함수 매핑")
print("- app.run(): 개발 서버 실행")
print()

# 2. HTTP 메서드와 라우팅
print("=" * 50)
print("2. HTTP 메서드와 라우팅")
print("=" * 50)

class MockFlaskApp:
    def __init__(self):
        self.routes = {}
        self.methods_info = {
            'GET': '데이터 조회',
            'POST': '데이터 생성',
            'PUT': '데이터 전체 수정',
            'PATCH': '데이터 부분 수정',
            'DELETE': '데이터 삭제'
        }
    
    def route(self, path, methods=None):
        if methods is None:
            methods = ['GET']
        def decorator(func):
            self.routes[path] = {'function': func, 'methods': methods}
            return func
        return decorator
    
    def show_routes(self):
        print("등록된 라우트:")
        for path, info in self.routes.items():
            methods = ', '.join(info['methods'])
            print(f"  {path} [{methods}] -> {info['function'].__name__}")

mock_app = MockFlaskApp()

# 라우팅 예제
@mock_app.route('/')
def index():
    return "메인 페이지"

@mock_app.route('/api/users', methods=['GET', 'POST'])
def users():
    return "사용자 API"

@mock_app.route('/api/users/<int:user_id>', methods=['GET', 'PUT', 'DELETE'])
def user_detail(user_id):
    return f"사용자 {user_id} 상세정보"

@mock_app.route('/products/<category>')
def products_by_category(category):
    return f"{category} 카테고리 상품들"

@mock_app.route('/search')
def search():
    return "검색 페이지"

mock_app.show_routes()
print()

# 3. 요청 데이터 처리
print("=" * 50)
print("3. 요청 데이터 처리")
print("=" * 50)

class MockRequest:
    def __init__(self):
        self.args = {'q': 'python', 'page': '1'}  # Query parameters
        self.form = {'username': 'john', 'email': 'john@example.com'}  # Form data
        self.json = {'name': 'Product A', 'price': 29.99}  # JSON data
        self.method = 'POST'
        self.headers = {'Content-Type': 'application/json'}
    
    def get_json(self):
        return self.json

# Flask에서 요청 데이터 처리 예제 시뮬레이션
def handle_search_request():
    request = MockRequest()
    
    # Query parameters 처리
    query = request.args.get('q', '')
    page = int(request.args.get('page', 1))
    print(f"검색어: {query}, 페이지: {page}")
    
    # Form data 처리
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        print(f"폼 데이터 - 사용자명: {username}, 이메일: {email}")
    
    # JSON data 처리
    if request.headers.get('Content-Type') == 'application/json':
        json_data = request.get_json()
        print(f"JSON 데이터: {json_data}")

handle_search_request()
print()

# 4. 응답과 템플릿
print("=" * 50)
print("4. 응답과 템플릿")
print("=" * 50)

from datetime import datetime
import json

class MockResponse:
    def __init__(self, data, status_code=200, headers=None):
        self.data = data
        self.status_code = status_code
        self.headers = headers or {}
    
    def __str__(self):
        return f"Response({self.status_code}): {self.data}"

class MockTemplateRenderer:
    @staticmethod
    def render_template(template_name, **context):
        if template_name == 'index.html':
            return f"""
            <!DOCTYPE html>
            <html>
            <head><title>{context.get('title', 'Flask App')}</title></head>
            <body>
                <h1>{context.get('heading', 'Welcome')}</h1>
                <p>현재 시간: {context.get('current_time', 'Unknown')}</p>
                <p>사용자: {context.get('username', 'Guest')}</p>
            </body>
            </html>
            """
        return f"Template: {template_name} with context: {context}"

# 다양한 응답 타입 예제
def create_json_response():
    data = {
        'status': 'success',
        'data': {'id': 1, 'name': 'John Doe'},
        'timestamp': datetime.now().isoformat()
    }
    return MockResponse(json.dumps(data), 200, {'Content-Type': 'application/json'})

def create_html_response():
    context = {
        'title': 'Flask 기초',
        'heading': 'Flask 웹 애플리케이션',
        'current_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'username': 'Python 학습자'
    }
    html_content = MockTemplateRenderer.render_template('index.html', **context)
    return MockResponse(html_content, 200, {'Content-Type': 'text/html'})

def create_error_response():
    error_data = {
        'error': 'Not Found',
        'message': '요청한 리소스를 찾을 수 없습니다.',
        'status_code': 404
    }
    return MockResponse(json.dumps(error_data), 404, {'Content-Type': 'application/json'})

print("JSON 응답:")
json_resp = create_json_response()
print(json_resp)
print()

print("HTML 템플릿 응답:")
html_resp = create_html_response()
print("템플릿이 렌더링된 HTML의 일부:")
print(html_resp.data[:200] + "...")
print()

print("에러 응답:")
error_resp = create_error_response()
print(error_resp)
print()

# 5. 세션과 쿠키
print("=" * 50)
print("5. 세션과 쿠키")
print("=" * 50)

class MockSession:
    def __init__(self):
        self._data = {}
    
    def get(self, key, default=None):
        return self._data.get(key, default)
    
    def __setitem__(self, key, value):
        self._data[key] = value
    
    def __getitem__(self, key):
        return self._data[key]
    
    def pop(self, key, default=None):
        return self._data.pop(key, default)
    
    def clear(self):
        self._data.clear()
    
    def items(self):
        return self._data.items()

# 세션 사용 예제
def demonstrate_session():
    session = MockSession()
    
    # 로그인 시 세션에 사용자 정보 저장
    def login_user(username, user_id):
        session['username'] = username
        session['user_id'] = user_id
        session['logged_in'] = True
        print(f"사용자 {username} 로그인됨")
    
    # 로그인 확인
    def is_logged_in():
        return session.get('logged_in', False)
    
    # 현재 사용자 정보
    def get_current_user():
        if is_logged_in():
            return {
                'username': session.get('username'),
                'user_id': session.get('user_id')
            }
        return None
    
    # 로그아웃
    def logout_user():
        session.pop('username', None)
        session.pop('user_id', None)
        session.pop('logged_in', None)
        print("로그아웃됨")
    
    # 세션 사용 시나리오
    print("세션 관리 예제:")
    print(f"로그인 상태: {is_logged_in()}")
    
    login_user('john_doe', 123)
    print(f"로그인 상태: {is_logged_in()}")
    print(f"현재 사용자: {get_current_user()}")
    
    logout_user()
    print(f"로그인 상태: {is_logged_in()}")
    print(f"현재 사용자: {get_current_user()}")

demonstrate_session()
print()

# 6. 플래시 메시지
print("=" * 50)
print("6. 플래시 메시지")
print("=" * 50)

class MockFlash:
    def __init__(self):
        self._messages = []
    
    def flash(self, message, category='message'):
        self._messages.append({'message': message, 'category': category})
        print(f"플래시 메시지 추가 [{category}]: {message}")
    
    def get_flashed_messages(self, with_categories=False):
        messages = self._messages.copy()
        self._messages.clear()
        
        if with_categories:
            return [(msg['category'], msg['message']) for msg in messages]
        return [msg['message'] for msg in messages]

# 플래시 메시지 사용 예제
def demonstrate_flash_messages():
    flash_system = MockFlash()
    
    # 다양한 카테고리의 메시지 추가
    flash_system.flash('성공적으로 저장되었습니다!', 'success')
    flash_system.flash('입력 데이터를 확인해주세요.', 'warning')
    flash_system.flash('오류가 발생했습니다.', 'error')
    flash_system.flash('정보: 새로운 기능이 추가되었습니다.', 'info')
    
    print("\n플래시 메시지 조회:")
    messages = flash_system.get_flashed_messages(with_categories=True)
    for category, message in messages:
        print(f"[{category.upper()}] {message}")

demonstrate_flash_messages()
print()

# 7. 에러 처리
print("=" * 50)
print("7. 에러 처리")
print("=" * 50)

class MockErrorHandler:
    def __init__(self):
        self.error_handlers = {}
    
    def errorhandler(self, error_code):
        def decorator(func):
            self.error_handlers[error_code] = func
            return func
        return decorator
    
    def handle_error(self, error_code, error_message=""):
        if error_code in self.error_handlers:
            return self.error_handlers[error_code](error_message)
        return f"Unhandled error {error_code}: {error_message}"

# 에러 핸들러 설정
error_handler = MockErrorHandler()

@error_handler.errorhandler(404)
def not_found_error(error):
    return {
        'error': 'Not Found',
        'message': '요청한 페이지를 찾을 수 없습니다.',
        'status_code': 404
    }

@error_handler.errorhandler(500)
def internal_error(error):
    return {
        'error': 'Internal Server Error',
        'message': '서버 내부 오류가 발생했습니다.',
        'status_code': 500
    }

@error_handler.errorhandler(403)
def forbidden_error(error):
    return {
        'error': 'Forbidden',
        'message': '접근 권한이 없습니다.',
        'status_code': 403
    }

# 에러 처리 테스트
print("에러 처리 예제:")
print("404 에러:", error_handler.handle_error(404))
print("500 에러:", error_handler.handle_error(500))
print("403 에러:", error_handler.handle_error(403))
print()

# 8. RESTful API 구축
print("=" * 50)
print("8. RESTful API 구축")
print("=" * 50)

class User:
    def __init__(self, id, name, email):
        self.id = id
        self.name = name
        self.email = email
    
    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'email': self.email
        }

class UserAPI:
    def __init__(self):
        self.users = {
            1: User(1, "John Doe", "john@example.com"),
            2: User(2, "Jane Smith", "jane@example.com"),
            3: User(3, "Bob Johnson", "bob@example.com")
        }
        self.next_id = 4
    
    def get_all_users(self):
        """GET /api/users - 모든 사용자 조회"""
        return {
            'status': 'success',
            'data': [user.to_dict() for user in self.users.values()],
            'count': len(self.users)
        }
    
    def get_user(self, user_id):
        """GET /api/users/<id> - 특정 사용자 조회"""
        if user_id in self.users:
            return {
                'status': 'success',
                'data': self.users[user_id].to_dict()
            }
        return {
            'status': 'error',
            'message': 'User not found',
            'status_code': 404
        }
    
    def create_user(self, name, email):
        """POST /api/users - 새 사용자 생성"""
        new_user = User(self.next_id, name, email)
        self.users[self.next_id] = new_user
        self.next_id += 1
        
        return {
            'status': 'success',
            'message': 'User created successfully',
            'data': new_user.to_dict(),
            'status_code': 201
        }
    
    def update_user(self, user_id, name=None, email=None):
        """PUT /api/users/<id> - 사용자 정보 수정"""
        if user_id not in self.users:
            return {
                'status': 'error',
                'message': 'User not found',
                'status_code': 404
            }
        
        user = self.users[user_id]
        if name:
            user.name = name
        if email:
            user.email = email
        
        return {
            'status': 'success',
            'message': 'User updated successfully',
            'data': user.to_dict()
        }
    
    def delete_user(self, user_id):
        """DELETE /api/users/<id> - 사용자 삭제"""
        if user_id not in self.users:
            return {
                'status': 'error',
                'message': 'User not found',
                'status_code': 404
            }
        
        deleted_user = self.users.pop(user_id)
        return {
            'status': 'success',
            'message': 'User deleted successfully',
            'data': deleted_user.to_dict()
        }

# RESTful API 테스트
user_api = UserAPI()

print("RESTful API 예제:")
print("\n1. 모든 사용자 조회 (GET /api/users)")
result = user_api.get_all_users()
print(f"사용자 수: {result['count']}")
for user in result['data']:
    print(f"  - {user['name']} ({user['email']})")

print("\n2. 특정 사용자 조회 (GET /api/users/1)")
result = user_api.get_user(1)
if result['status'] == 'success':
    user = result['data']
    print(f"사용자 정보: {user['name']} - {user['email']}")

print("\n3. 새 사용자 생성 (POST /api/users)")
result = user_api.create_user("Alice Brown", "alice@example.com")
print(f"생성된 사용자: {result['data']['name']}")

print("\n4. 사용자 정보 수정 (PUT /api/users/1)")
result = user_api.update_user(1, name="John Updated", email="john.updated@example.com")
print(f"수정된 사용자: {result['data']['name']}")

print("\n5. 사용자 삭제 (DELETE /api/users/2)")
result = user_api.delete_user(2)
print(f"삭제된 사용자: {result['data']['name']}")

print("\n6. 삭제 후 전체 사용자 목록")
result = user_api.get_all_users()
print(f"남은 사용자 수: {result['count']}")
print()

# 9. 데이터베이스 연동 (SQLite 시뮬레이션)
print("=" * 50)
print("9. 데이터베이스 연동 시뮬레이션")
print("=" * 50)

import sqlite3
from contextlib import contextmanager

class MockDatabase:
    def __init__(self, db_name=":memory:"):
        self.db_name = db_name
        self.init_db()
    
    def init_db(self):
        """데이터베이스 초기화"""
        with sqlite3.connect(self.db_name) as conn:
            conn.execute('''
                CREATE TABLE IF NOT EXISTS products (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    price REAL NOT NULL,
                    category TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # 샘플 데이터 삽입
            sample_products = [
                ('노트북', 1500000, '전자제품'),
                ('책상', 300000, '가구'),
                ('의자', 150000, '가구'),
                ('마우스', 30000, '전자제품'),
                ('키보드', 80000, '전자제품')
            ]
            
            conn.executemany(
                'INSERT OR IGNORE INTO products (name, price, category) VALUES (?, ?, ?)',
                sample_products
            )
            conn.commit()
    
    @contextmanager
    def get_db_connection(self):
        """데이터베이스 연결 컨텍스트 매니저"""
        conn = sqlite3.connect(self.db_name)
        conn.row_factory = sqlite3.Row  # 딕셔너리 형태로 결과 반환
        try:
            yield conn
        finally:
            conn.close()
    
    def get_all_products(self):
        """모든 상품 조회"""
        with self.get_db_connection() as conn:
            cursor = conn.execute('SELECT * FROM products ORDER BY created_at DESC')
            return [dict(row) for row in cursor.fetchall()]
    
    def get_product_by_id(self, product_id):
        """ID로 상품 조회"""
        with self.get_db_connection() as conn:
            cursor = conn.execute('SELECT * FROM products WHERE id = ?', (product_id,))
            row = cursor.fetchone()
            return dict(row) if row else None
    
    def create_product(self, name, price, category):
        """새 상품 생성"""
        with self.get_db_connection() as conn:
            cursor = conn.execute(
                'INSERT INTO products (name, price, category) VALUES (?, ?, ?)',
                (name, price, category)
            )
            conn.commit()
            return cursor.lastrowid
    
    def update_product(self, product_id, name=None, price=None, category=None):
        """상품 정보 수정"""
        updates = []
        values = []
        
        if name:
            updates.append('name = ?')
            values.append(name)
        if price:
            updates.append('price = ?')
            values.append(price)
        if category:
            updates.append('category = ?')
            values.append(category)
        
        if not updates:
            return False
        
        values.append(product_id)
        query = f'UPDATE products SET {", ".join(updates)} WHERE id = ?'
        
        with self.get_db_connection() as conn:
            cursor = conn.execute(query, values)
            conn.commit()
            return cursor.rowcount > 0
    
    def delete_product(self, product_id):
        """상품 삭제"""
        with self.get_db_connection() as conn:
            cursor = conn.execute('DELETE FROM products WHERE id = ?', (product_id,))
            conn.commit()
            return cursor.rowcount > 0
    
    def get_products_by_category(self, category):
        """카테고리별 상품 조회"""
        with self.get_db_connection() as conn:
            cursor = conn.execute(
                'SELECT * FROM products WHERE category = ? ORDER BY name',
                (category,)
            )
            return [dict(row) for row in cursor.fetchall()]

# 데이터베이스 연동 예제
print("데이터베이스 연동 예제:")
db = MockDatabase()

print("\n1. 전체 상품 목록:")
products = db.get_all_products()
for product in products:
    print(f"  {product['id']}. {product['name']} - {product['price']:,}원 ({product['category']})")

print("\n2. 특정 상품 조회 (ID: 1):")
product = db.get_product_by_id(1)
if product:
    print(f"  상품: {product['name']}, 가격: {product['price']:,}원")

print("\n3. 새 상품 추가:")
new_id = db.create_product("태블릿", 800000, "전자제품")
print(f"  새 상품 ID: {new_id}")

print("\n4. 상품 정보 수정 (ID: 1):")
success = db.update_product(1, name="게이밍 노트북", price=2000000)
print(f"  수정 성공: {success}")

print("\n5. 카테고리별 상품 조회 (전자제품):")
electronics = db.get_products_by_category("전자제품")
for product in electronics:
    print(f"  - {product['name']}: {product['price']:,}원")
print()

# 10. 완전한 Flask 웹 애플리케이션 예제
print("=" * 50)
print("10. 완전한 Flask 웹 애플리케이션 구조")
print("=" * 50)

class CompleteFlaskApp:
    """완전한 Flask 애플리케이션 구조 예제"""
    
    def __init__(self):
        self.routes = []
        self.database = MockDatabase()
        print("Flask 애플리케이션 초기화 완료")
    
    def add_route(self, path, methods, handler):
        self.routes.append({
            'path': path,
            'methods': methods,
            'handler': handler
        })
    
    def setup_routes(self):
        """라우트 설정"""
        
        def index():
            products = self.database.get_all_products()
            return {
                'template': 'index.html',
                'context': {
                    'title': '상품 관리 시스템',
                    'products': products,
                    'product_count': len(products)
                }
            }
        
        def api_products():
            products = self.database.get_all_products()
            return {
                'status': 'success',
                'data': products,
                'count': len(products)
            }
        
        def api_create_product():
            # 실제로는 request.json에서 데이터를 가져옴
            sample_data = {'name': '새 상품', 'price': 50000, 'category': '기타'}
            product_id = self.database.create_product(
                sample_data['name'],
                sample_data['price'],
                sample_data['category']
            )
            product = self.database.get_product_by_id(product_id)
            return {
                'status': 'success',
                'message': '상품이 성공적으로 생성되었습니다.',
                'data': product
            }
        
        def api_product_detail(product_id):
            product = self.database.get_product_by_id(product_id)
            if product:
                return {
                    'status': 'success',
                    'data': product
                }
            return {
                'status': 'error',
                'message': '상품을 찾을 수 없습니다.',
                'status_code': 404
            }
        
        # 라우트 등록
        self.add_route('/', ['GET'], index)
        self.add_route('/api/products', ['GET'], api_products)
        self.add_route('/api/products', ['POST'], api_create_product)
        self.add_route('/api/products/<int:product_id>', ['GET'], 
                      lambda pid=None: api_product_detail(pid))
    
    def run_application(self):
        """애플리케이션 실행 시뮬레이션"""
        self.setup_routes()
        
        print("애플리케이션 라우트:")
        for route in self.routes:
            methods = ', '.join(route['methods'])
            print(f"  {route['path']} [{methods}]")
        
        print("\n메인 페이지 접속:")
        index_result = self.routes[0]['handler']()
        print(f"  템플릿: {index_result['template']}")
        print(f"  상품 수: {index_result['context']['product_count']}")
        
        print("\nAPI 테스트:")
        api_result = self.routes[1]['handler']()
        print(f"  API 응답: 상품 {api_result['count']}개 조회")
        
        print("\n새 상품 생성:")
        create_result = self.routes[2]['handler']()
        print(f"  결과: {create_result['message']}")
        print(f"  생성된 상품: {create_result['data']['name']}")

# Flask 애플리케이션 실행
app = CompleteFlaskApp()
app.run_application()
print()

# 11. Flask 확장 기능들
print("=" * 50)
print("11. Flask 확장 기능들")
print("=" * 50)

extensions_info = {
    "Flask-Login": {
        "purpose": "사용자 인증 및 세션 관리",
        "features": ["로그인/로그아웃", "사용자 세션 관리", "로그인 필수 데코레이터"]
    },
    "Flask-SQLAlchemy": {
        "purpose": "데이터베이스 ORM",
        "features": ["모델 정의", "데이터베이스 마이그레이션", "쿼리 빌더"]
    },
    "Flask-WTF": {
        "purpose": "폼 처리 및 CSRF 보호",
        "features": ["폼 검증", "CSRF 토큰", "파일 업로드"]
    },
    "Flask-Mail": {
        "purpose": "이메일 발송",
        "features": ["HTML/텍스트 메일", "첨부파일", "비동기 발송"]
    },
    "Flask-RESTful": {
        "purpose": "RESTful API 구축",
        "features": ["리소스 기반 라우팅", "요청 파싱", "응답 마샬링"]
    },
    "Flask-Migrate": {
        "purpose": "데이터베이스 마이그레이션",
        "features": ["스키마 변경 관리", "버전 관리", "롤백 기능"]
    }
}

print("주요 Flask 확장 기능들:")
for ext_name, info in extensions_info.items():
    print(f"\n{ext_name}:")
    print(f"  목적: {info['purpose']}")
    print("  주요 기능:")
    for feature in info['features']:
        print(f"    - {feature}")

print()

# 12. 배포 준비
print("=" * 50)
print("12. 배포 준비")
print("=" * 50)

deployment_checklist = {
    "환경 설정": [
        "환경 변수 설정 (SECRET_KEY, DATABASE_URL 등)",
        "DEBUG 모드 비활성화",
        "로깅 설정"
    ],
    "보안": [
        "HTTPS 설정",
        "CSRF 보호 활성화",
        "SQL 인젝션 방지",
        "XSS 방지"
    ],
    "성능": [
        "정적 파일 최적화",
        "데이터베이스 인덱싱",
        "캐싱 구현",
        "압축 활성화"
    ],
    "모니터링": [
        "로그 수집",
        "에러 추적",
        "성능 모니터링",
        "헬스 체크"
    ]
}

print("Flask 애플리케이션 배포 체크리스트:")
for category, items in deployment_checklist.items():
    print(f"\n{category}:")
    for item in items:
        print(f"  ☐ {item}")

print()

# 13. 실습 프로젝트: 간단한 블로그 시스템
print("=" * 50)
print("13. 실습 프로젝트: 간단한 블로그 시스템")
print("=" * 50)

class BlogPost:
    def __init__(self, id, title, content, author, created_at=None):
        self.id = id
        self.title = title
        self.content = content
        self.author = author
        self.created_at = created_at or datetime.now()
    
    def to_dict(self):
        return {
            'id': self.id,
            'title': self.title,
            'content': self.content,
            'author': self.author,
            'created_at': self.created_at.isoformat()
        }

class SimpleBlogApp:
    def __init__(self):
        self.posts = {}
        self.next_id = 1
        self.users = {'admin': 'password123'}  # 간단한 인증
        self.current_user = None
        
        # 샘플 포스트 생성
        self.create_post("Flask 시작하기", "Flask는 훌륭한 웹 프레임워크입니다.", "admin")
        self.create_post("Python 웹 개발", "Python으로 웹 개발을 해보세요.", "admin")
    
    def authenticate(self, username, password):
        """사용자 인증"""
        if username in self.users and self.users[username] == password:
            self.current_user = username
            return True
        return False
    
    def logout(self):
        """로그아웃"""
        self.current_user = None
    
    def is_logged_in(self):
        """로그인 상태 확인"""
        return self.current_user is not None
    
    def create_post(self, title, content, author):
        """새 포스트 생성"""
        post = BlogPost(self.next_id, title, content, author)
        self.posts[self.next_id] = post
        self.next_id += 1
        return post
    
    def get_all_posts(self):
        """모든 포스트 조회"""
        return sorted(self.posts.values(), key=lambda x: x.created_at, reverse=True)
    
    def get_post(self, post_id):
        """특정 포스트 조회"""
        return self.posts.get(post_id)
    
    def update_post(self, post_id, title=None, content=None):
        """포스트 수정"""
        if post_id not in self.posts:
            return False
        
        post = self.posts[post_id]
        if title:
            post.title = title
        if content:
            post.content = content
        
        return True
    
    def delete_post(self, post_id):
        """포스트 삭제"""
        if post_id in self.posts:
            del self.posts[post_id]
            return True
        return False
    
    def simulate_routes(self):
        """라우트 시뮬레이션"""
        routes = {
            'GET /': self.index,
            'GET /post/<id>': self.view_post,
            'GET /admin/login': self.login_form,
            'POST /admin/login': self.login,
            'GET /admin/posts': self.admin_posts,
            'POST /admin/posts': self.admin_create_post,
            'GET /admin/logout': self.logout_route
        }
        
        return routes
    
    def index(self):
        """메인 페이지"""
        posts = self.get_all_posts()
        return {
            'template': 'index.html',
            'context': {
                'title': '간단한 블로그',
                'posts': [post.to_dict() for post in posts]
            }
        }
    
    def view_post(self, post_id):
        """포스트 상세 보기"""
        post = self.get_post(post_id)
        if not post:
            return {'error': 'Post not found', 'status_code': 404}
        
        return {
            'template': 'post.html',
            'context': {
                'title': post.title,
                'post': post.to_dict()
            }
        }
    
    def login_form(self):
        """로그인 폼"""
        return {
            'template': 'login.html',
            'context': {'title': '로그인'}
        }
    
    def login(self):
        """로그인 처리"""
        username = 'admin'  # 실제로는 request.form에서 가져옴
        password = 'password123'
        
        if self.authenticate(username, password):
            return {'redirect': '/admin/posts', 'flash': '로그인 성공!'}
        else:
            return {'redirect': '/admin/login', 'flash': '로그인 실패!'}
    
    def admin_posts(self):
        """관리자 포스트 목록"""
        if not self.is_logged_in():
            return {'redirect': '/admin/login'}
        
        posts = self.get_all_posts()
        return {
            'template': 'admin_posts.html',
            'context': {
                'title': '포스트 관리',
                'posts': [post.to_dict() for post in posts]
            }
        }
    
    def admin_create_post(self):
        """새 포스트 생성"""
        if not self.is_logged_in():
            return {'redirect': '/admin/login'}
        
        # 실제로는 request.form에서 데이터를 가져옴
        title = "새로운 포스트"
        content = "이것은 관리자가 작성한 새로운 포스트입니다."
        
        post = self.create_post(title, content, self.current_user)
        return {
            'redirect': '/admin/posts',
            'flash': f'포스트 "{post.title}"이(가) 생성되었습니다!'
        }
    
    def logout_route(self):
        """로그아웃"""
        self.logout()
        return {'redirect': '/', 'flash': '로그아웃되었습니다.'}

# 블로그 시스템 테스트
print("간단한 블로그 시스템 예제:")
blog = SimpleBlogApp()

print("\n1. 메인 페이지:")
index_result = blog.index()
print(f"포스트 수: {len(index_result['context']['posts'])}")
for post in index_result['context']['posts']:
    print(f"  - {post['title']} (by {post['author']})")

print("\n2. 로그인 테스트:")
login_result = blog.login()
print(f"로그인 결과: {login_result['flash']}")
print(f"로그인 상태: {blog.is_logged_in()}")

print("\n3. 새 포스트 생성:")
create_result = blog.admin_create_post()
print(f"생성 결과: {create_result['flash']}")

print("\n4. 업데이트된 포스트 목록:")
updated_posts = blog.get_all_posts()
print(f"총 포스트 수: {len(updated_posts)}")
for post in updated_posts:
    print(f"  - {post.title}")

print("\n5. 특정 포스트 보기:")
first_post = blog.view_post(1)
if 'error' not in first_post:
    post_data = first_post['context']['post']
    print(f"제목: {post_data['title']}")
    print(f"내용: {post_data['content'][:50]}...")

print()

# 마무리
print("=" * 50)
print("Flask 기초 학습 완료!")
print("=" * 50)

summary_topics = [
    "기본 Flask 애플리케이션 구조",
    "HTTP 메서드와 라우팅",
    "요청 데이터 처리",
    "응답과 템플릿 렌더링",
    "세션과 쿠키 관리",
    "플래시 메시지",
    "에러 처리",
    "RESTful API 구축",
    "데이터베이스 연동",
    "완전한 웹 애플리케이션 구조",
    "Flask 확장 기능들",
    "배포 준비 사항",
    "실습 프로젝트: 블로그 시스템"
]

print("학습한 주요 내용:")
for i, topic in enumerate(summary_topics, 1):
    print(f"{i:2d}. {topic}")

print("\n다음 단계 추천:")
print("- 실제 Flask 설치 후 웹 애플리케이션 구축")
print("- 데이터베이스 연동 (SQLite, PostgreSQL, MySQL)")
print("- 사용자 인증 시스템 구현")
print("- REST API와 프론트엔드 연동")
print("- 클라우드 플랫폼 배포 (Heroku, AWS, GCP)")

print("\n실습 과제:")
print("1. 개인 블로그 시스템 완성")
print("2. TODO 리스트 웹 애플리케이션")
print("3. 간단한 쇼핑몰 시스템")
print("4. RESTful API 서버 구축")
print("5. 사용자 인증이 포함된 대시보드")