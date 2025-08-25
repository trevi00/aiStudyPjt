"""
Quick Test: Week 9 Advanced Deep Learning Applications
고급 딥러닝 응용 분야 핵심 개념 검증

빠른 테스트를 위한 핵심 구현:
1. 의료 AI - 간단한 이미지 분할
2. 자율주행 AI - 기본 객체 탐지
3. 금융 AI - 시계열 예측
4. 과학 AI - 그래프 신경망
5. 창조적 AI - 시퀀스 생성
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
import random


class QuickUNet(nn.Module):
    """간단한 U-Net"""
    
    def __init__(self, in_channels=1, out_channels=1):
        super(QuickUNet, self).__init__()
        
        # 인코더
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU()
        )
        self.pool1 = nn.MaxPool2d(2)
        
        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU()
        )
        
        # 디코더
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, out_channels, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # 인코더
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        
        # 디코더
        d1 = self.up1(e2)
        d1 = torch.cat([d1, e1], dim=1)
        out = self.dec1(d1)
        
        return out


class QuickYOLO(nn.Module):
    """간단한 YOLO 탐지기"""
    
    def __init__(self, num_classes=3):
        super(QuickYOLO, self).__init__()
        self.num_classes = num_classes
        
        # 백본
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((7, 7))
        )
        
        # 탐지 헤드 (7x7 그리드, 각 셀당 5+num_classes)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 256),
            nn.ReLU(),
            nn.Linear(256, 7 * 7 * (5 + num_classes))
        )
    
    def forward(self, x):
        features = self.backbone(x)
        out = self.head(features)
        return out.view(x.size(0), 7, 7, 5 + self.num_classes)


class QuickLSTM(nn.Module):
    """간단한 LSTM 예측기"""
    
    def __init__(self, input_size=5, hidden_size=32, num_layers=1):
        super(QuickLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
    
    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])  # 마지막 시점만 사용
        return out


class QuickGCN(nn.Module):
    """간단한 그래프 합성곱 네트워크"""
    
    def __init__(self, input_dim=10, hidden_dim=32, output_dim=1):
        super(QuickGCN, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x, adj):
        # 간단한 그래프 합성곱 (인접 행렬과 특성의 곱)
        x = F.relu(self.fc1(torch.matmul(adj, x)))
        x = F.relu(self.fc2(torch.matmul(adj, x)))
        x = self.fc3(torch.mean(x, dim=1))  # 글로벌 평균 풀링
        return x


class QuickTransformer(nn.Module):
    """간단한 트랜스포머 생성기"""
    
    def __init__(self, vocab_size=100, d_model=64, nhead=4, num_layers=2):
        super(QuickTransformer, self).__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(512, d_model))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.output_projection = nn.Linear(d_model, vocab_size)
    
    def forward(self, x):
        seq_len = x.size(1)
        
        # 임베딩 + 위치 인코딩
        x = self.embedding(x) + self.pos_encoding[:seq_len]
        
        # 트랜스포머
        x = self.transformer(x)
        
        # 출력 투영
        return self.output_projection(x)


def create_medical_data(num_samples=60, size=32):
    """의료 데이터 생성 (단순한 원형 마스크)"""
    images = torch.randn(num_samples, 1, size, size)
    masks = torch.zeros(num_samples, 1, size, size)
    
    for i in range(num_samples):
        center_x, center_y = random.randint(8, 24), random.randint(8, 24)
        radius = random.randint(3, 8)
        
        y, x = torch.meshgrid(torch.arange(size), torch.arange(size), indexing='ij')
        mask = ((x - center_x) ** 2 + (y - center_y) ** 2) <= radius ** 2
        masks[i, 0] = mask.float()
    
    return images, masks


def create_driving_data(num_samples=40, size=64):
    """자율주행 데이터 생성"""
    images = torch.randn(num_samples, 3, size, size)
    # 간단한 타겟 (실제로는 바운딩 박스 좌표)
    targets = torch.randn(num_samples, 7, 7, 8)  # 7x7 그리드, 8개 출력
    return images, targets


def create_financial_data(num_samples=200, seq_len=20):
    """금융 데이터 생성 (단순한 시계열)"""
    sequences = []
    targets = []
    
    for _ in range(num_samples):
        # 랜덤 워크
        trend = np.random.choice([-1, 1]) * 0.1
        noise = np.random.normal(0, 0.5, seq_len)
        
        sequence = np.cumsum(trend + noise).reshape(-1, 1)
        sequence = np.repeat(sequence, 5, axis=1)  # 5개 특성으로 확장
        
        sequences.append(sequence)
        targets.append([sequence[-1, 0] + np.random.normal(0, 0.1)])
    
    return torch.tensor(sequences, dtype=torch.float32), torch.tensor(targets, dtype=torch.float32)


def create_molecular_data(num_samples=30, max_atoms=10):
    """분자 데이터 생성"""
    molecules = []
    targets = []
    
    for _ in range(num_samples):
        num_atoms = random.randint(5, max_atoms)
        
        # 노드 특성
        node_features = torch.randn(num_atoms, 10)
        
        # 인접 행렬
        adj = torch.eye(num_atoms)  # 자기 연결
        for i in range(num_atoms):
            for j in range(i+1, num_atoms):
                if random.random() < 0.4:
                    adj[i, j] = adj[j, i] = 1.0
        
        # 패딩
        padded_features = torch.zeros(max_atoms, 10)
        padded_adj = torch.eye(max_atoms)
        
        padded_features[:num_atoms] = node_features
        padded_adj[:num_atoms, :num_atoms] = adj
        
        molecules.append((padded_features, padded_adj))
        targets.append(torch.randn(1))
    
    return molecules, torch.stack(targets)


def create_sequence_data(num_samples=100, seq_len=20, vocab_size=50):
    """시퀀스 데이터 생성"""
    sequences = torch.randint(0, vocab_size, (num_samples, seq_len))
    return sequences


def test_medical_ai():
    """의료 AI 테스트"""
    print("--- 의료 AI 테스트 ---")
    
    # 데이터
    images, masks = create_medical_data(num_samples=40, size=32)
    dataset = TensorDataset(images, masks)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)
    
    # 모델
    model = QuickUNet()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.BCELoss()
    
    # 학습
    losses = []
    for epoch in range(5):
        epoch_loss = 0.0
        for data, target in loader:
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(loader)
        losses.append(avg_loss)
        print(f"  에포크 {epoch}: 손실 = {avg_loss:.4f}")
    
    # Dice 점수 계산
    model.eval()
    total_dice = 0.0
    with torch.no_grad():
        for data, target in loader:
            output = model(data)
            # 간단한 Dice 계산
            intersection = (output * target).sum()
            union = output.sum() + target.sum()
            dice = (2 * intersection) / (union + 1e-8)
            total_dice += dice.item()
    
    avg_dice = total_dice / len(loader)
    print(f"  최종 Dice 점수: {avg_dice:.4f}")
    
    return losses, avg_dice


def test_autonomous_driving():
    """자율주행 AI 테스트"""
    print("--- 자율주행 AI 테스트 ---")
    
    # 데이터
    images, targets = create_driving_data(num_samples=32, size=64)
    dataset = TensorDataset(images, targets)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    # 모델
    model = QuickYOLO(num_classes=3)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()  # 간단한 회귀 손실
    
    # 학습
    losses = []
    for epoch in range(5):
        epoch_loss = 0.0
        for data, target in loader:
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(loader)
        losses.append(avg_loss)
        print(f"  에포크 {epoch}: 손실 = {avg_loss:.4f}")
    
    print(f"  최종 탐지 손실: {losses[-1]:.4f}")
    
    # 간단한 경로 계획
    start = [0, 0]
    goal = [10, 10]
    obstacles = [[5, 5], [7, 3]]
    
    path = [start]
    current = start
    
    for _ in range(8):
        # 목표 방향
        direction = np.array(goal) - np.array(current)
        direction = direction / (np.linalg.norm(direction) + 1e-8)
        
        # 장애물 회피
        for obs in obstacles:
            dist = np.linalg.norm(np.array(obs) - np.array(current))
            if dist < 3.0:
                avoid = np.array(current) - np.array(obs)
                direction += 0.5 * avoid / (dist + 1e-8)
        
        # 다음 위치
        next_pos = np.array(current) + direction * 1.5
        path.append(next_pos.tolist())
        current = next_pos.tolist()
        
        if np.linalg.norm(np.array(current) - np.array(goal)) < 1.0:
            break
    
    print(f"  계획된 경로: {len(path)}개 웨이포인트")
    
    return losses, path


def test_financial_ai():
    """금융 AI 테스트"""
    print("--- 금융 AI 테스트 ---")
    
    # 데이터
    sequences, targets = create_financial_data(num_samples=120, seq_len=15)
    dataset = TensorDataset(sequences, targets)
    loader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    # 모델
    model = QuickLSTM(input_size=5, hidden_size=32)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()
    
    # 학습
    losses = []
    for epoch in range(8):
        epoch_loss = 0.0
        for data, target in loader:
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(loader)
        losses.append(avg_loss)
        print(f"  에포크 {epoch}: 손실 = {avg_loss:.4f}")
    
    # 예측 정확도
    model.eval()
    correct_direction = 0
    total_predictions = 0
    
    with torch.no_grad():
        for data, target in loader:
            output = model(data)
            
            # 방향 예측 정확도 (상승/하락)
            for i in range(len(output)):
                pred_direction = 1 if output[i] > data[i, -1, 0] else -1
                true_direction = 1 if target[i] > data[i, -1, 0] else -1
                
                if pred_direction == true_direction:
                    correct_direction += 1
                total_predictions += 1
    
    direction_acc = correct_direction / total_predictions
    print(f"  방향 예측 정확도: {direction_acc:.3f}")
    
    return losses, direction_acc


def test_scientific_ai():
    """과학 AI 테스트"""
    print("--- 과학 AI 테스트 ---")
    
    # 분자 데이터
    molecules, targets = create_molecular_data(num_samples=24, max_atoms=8)
    
    # 배치 처리
    node_features = torch.stack([mol[0] for mol in molecules])
    adjacencies = torch.stack([mol[1] for mol in molecules])
    
    dataset = TensorDataset(node_features, adjacencies, targets)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    # 모델
    model = QuickGCN(input_dim=10, hidden_dim=32)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()
    
    # 학습
    losses = []
    for epoch in range(10):
        epoch_loss = 0.0
        for nodes, adj, target in loader:
            optimizer.zero_grad()
            output = model(nodes, adj)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(loader)
        losses.append(avg_loss)
        print(f"  에포크 {epoch}: 손실 = {avg_loss:.4f}")
    
    print(f"  분자 예측 최종 손실: {losses[-1]:.4f}")
    
    return losses


def test_creative_ai():
    """창조적 AI 테스트"""
    print("--- 창조적 AI 테스트 ---")
    
    # 시퀀스 데이터
    sequences = create_sequence_data(num_samples=60, seq_len=16, vocab_size=30)
    
    # 입력과 타겟 분리
    input_seq = sequences[:, :-1]
    target_seq = sequences[:, 1:]
    
    dataset = TensorDataset(input_seq, target_seq)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)
    
    # 모델
    model = QuickTransformer(vocab_size=30, d_model=32, nhead=2, num_layers=2)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    # 학습
    losses = []
    for epoch in range(8):
        epoch_loss = 0.0
        for input_data, target_data in loader:
            optimizer.zero_grad()
            output = model(input_data)
            
            # 손실 계산
            output_flat = output.view(-1, output.size(-1))
            target_flat = target_data.view(-1)
            
            loss = criterion(output_flat, target_flat)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(loader)
        losses.append(avg_loss)
        print(f"  에포크 {epoch}: 손실 = {avg_loss:.4f}")
    
    # 시퀀스 생성 테스트
    model.eval()
    with torch.no_grad():
        start_seq = torch.randint(0, 30, (1, 5))
        generated = start_seq.clone()
        
        for _ in range(10):
            output = model(generated)
            next_token = output[0, -1, :].argmax().unsqueeze(0).unsqueeze(0)
            generated = torch.cat([generated, next_token], dim=1)
            
            if generated.size(1) >= 15:
                break
    
    print(f"  생성된 시퀀스 길이: {generated.size(1)}")
    print(f"  생성된 시퀀스: {generated[0].tolist()[:10]}")
    
    return losses, generated[0].tolist()


def run_quick_applications_test():
    """빠른 응용 분야 테스트"""
    print("=== 빠른 응용 분야 테스트 ===\n")
    
    # 시드 설정
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
    results = {}
    
    # 1. 의료 AI
    print("1. 의료 AI")
    med_losses, med_dice = test_medical_ai()
    results['medical'] = {'losses': med_losses, 'dice': med_dice}
    
    print()
    
    # 2. 자율주행 AI
    print("2. 자율주행 AI")
    driving_losses, path = test_autonomous_driving()
    results['driving'] = {'losses': driving_losses, 'path': path}
    
    print()
    
    # 3. 금융 AI
    print("3. 금융 AI")
    fin_losses, direction_acc = test_financial_ai()
    results['financial'] = {'losses': fin_losses, 'accuracy': direction_acc}
    
    print()
    
    # 4. 과학 AI
    print("4. 과학 AI")
    sci_losses = test_scientific_ai()
    results['scientific'] = {'losses': sci_losses}
    
    print()
    
    # 5. 창조적 AI
    print("5. 창조적 AI")
    creative_losses, generated_seq = test_creative_ai()
    results['creative'] = {'losses': creative_losses, 'generated': generated_seq}
    
    # 결과 시각화
    plt.figure(figsize=(15, 10))
    
    # 1. 학습 곡선들
    plt.subplot(2, 3, 1)
    plt.plot(results['medical']['losses'], 'b-', label='의료 AI', linewidth=2)
    plt.plot(results['driving']['losses'], 'r-', label='자율주행', linewidth=2)
    plt.title('의료 & 자율주행 학습 곡선')
    plt.xlabel('에포크')
    plt.ylabel('손실')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 3, 2)
    plt.plot(results['financial']['losses'], 'g-', label='금융 AI', linewidth=2)
    plt.plot(results['creative']['losses'], 'm-', label='창조적 AI', linewidth=2)
    plt.title('금융 & 창조적 AI 학습 곡선')
    plt.xlabel('에포크')
    plt.ylabel('손실')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 3, 3)
    plt.plot(results['scientific']['losses'], 'brown', linewidth=2)
    plt.title('과학 AI 학습 곡선')
    plt.xlabel('에포크')
    plt.ylabel('손실')
    plt.grid(True, alpha=0.3)
    
    # 2. 경로 시각화
    plt.subplot(2, 3, 4)
    path_array = np.array(results['driving']['path'])
    plt.plot(path_array[:, 0], path_array[:, 1], 'b-o', linewidth=2, markersize=4)
    plt.scatter([0, 10], [0, 10], c=['green', 'red'], s=100, marker='s')
    plt.scatter([5, 7], [5, 3], c='orange', s=80, marker='^')
    plt.title('자율주행 경로 계획')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.grid(True, alpha=0.3)
    
    # 3. 성능 지표
    plt.subplot(2, 3, 5)
    applications = ['의료', '자율주행', '금융', '과학', '창조']
    performances = [
        results['medical']['dice'],
        1 - results['driving']['losses'][-1] / max(results['driving']['losses']),
        results['financial']['accuracy'],
        1 - results['scientific']['losses'][-1] / max(results['scientific']['losses']),
        1 - results['creative']['losses'][-1] / max(results['creative']['losses'])
    ]
    
    colors = ['lightcoral', 'lightgreen', 'lightblue', 'wheat', 'plum']
    bars = plt.bar(applications, performances, color=colors, alpha=0.8)
    plt.title('응용 분야별 성능')
    plt.ylabel('성능 점수')
    plt.xticks(rotation=45)
    
    for bar, perf in zip(bars, performances):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{perf:.3f}', ha='center', va='bottom')
    
    # 4. 생성 시퀀스 시각화
    plt.subplot(2, 3, 6)
    generated = results['creative']['generated'][:15]
    plt.bar(range(len(generated)), generated, alpha=0.7, color='magenta')
    plt.title('창조적 AI 생성 시퀀스')
    plt.xlabel('위치')
    plt.ylabel('토큰 값')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('quick_applications_test.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 결과 요약
    print("\n=== 결과 요약 ===")
    print(f"의료 AI Dice 점수: {results['medical']['dice']:.3f}")
    print(f"자율주행 AI 경로 길이: {len(results['driving']['path'])}개 점")
    print(f"금융 AI 방향 예측 정확도: {results['financial']['accuracy']:.3f}")
    print(f"과학 AI 최종 손실: {results['scientific']['losses'][-1]:.3f}")
    print(f"창조적 AI 생성 길이: {len(results['creative']['generated'])}개 토큰")
    
    return results


def demonstrate_application_domains():
    """응용 도메인 핵심 개념 설명"""
    print("\n=== 딥러닝 응용 도메인 핵심 개념 ===")
    
    print("1. 의료 AI:")
    print("   - 영상 분할: 병변, 장기 영역 자동 분할")
    print("   - U-Net: 인코더-디코더 구조로 정밀한 픽셀 분류")
    print("   - Dice 계수: 분할 성능 측정 지표")
    
    print("\n2. 자율주행 AI:")
    print("   - 객체 탐지: YOLO, R-CNN 등으로 실시간 탐지")
    print("   - 경로 계획: A*, RRT 등 알고리즘으로 안전한 경로")
    print("   - 센서 융합: 카메라, 라이다, 레이더 데이터 통합")
    
    print("\n3. 금융 AI:")
    print("   - 시계열 예측: LSTM, Transformer로 가격 예측")
    print("   - 이상 탐지: 부정 거래, 시장 이상 신호 탐지")
    print("   - 포트폴리오 최적화: 리스크 대비 수익률 최적화")
    
    print("\n4. 과학 연구 AI:")
    print("   - 그래프 신경망: 분자, 단백질 구조 분석")
    print("   - 물성 예측: 용해도, 독성, 안정성 예측")
    print("   - 신약 발견: 후보 물질 스크리닝 가속화")
    
    print("\n5. 창조적 AI:")
    print("   - 시퀀스 생성: Transformer로 음악, 텍스트 생성")
    print("   - 조건부 생성: 스타일, 장르 등 조건 반영")
    print("   - 창의성 평가: 참신성, 적절성 균형")
    
    print("\n핵심 기술들:")
    print("- CNN: 이미지 처리 (의료, 자율주행)")
    print("- RNN/LSTM: 시계열 처리 (금융, 창조)")
    print("- GNN: 그래프 구조 처리 (과학)")
    print("- Transformer: 시퀀스 모델링 (창조, 언어)")
    print("- 전이 학습: 사전 훈련 모델 활용")


if __name__ == "__main__":
    # 빠른 테스트 실행
    results = run_quick_applications_test()
    
    # 핵심 개념 설명
    demonstrate_application_domains()
    
    print(f"\n=== Quick Test 완료 ===")
    print("✓ 의료 AI - 이미지 분할")
    print("✓ 자율주행 AI - 객체 탐지 & 경로 계획")
    print("✓ 금융 AI - 시계열 예측")
    print("✓ 과학 AI - 그래프 신경망")
    print("✓ 창조적 AI - 시퀀스 생성")
    print(f"\n핵심: 실무 응용 + 도메인 특화 + 최첨단")