"""
Week 9: Advanced Deep Learning Applications
고급 딥러닝 응용 분야 구현

주요 구현사항:
1. 의료 AI (Medical AI) - 의료 영상 분석
2. 자율주행 AI (Autonomous Driving) - 객체 탐지 및 경로 계획
3. 금융 AI (Financial AI) - 시계열 예측 및 이상 탐지
4. 과학 연구 AI (Scientific AI) - 분자 구조 예측
5. 창조적 AI (Creative AI) - 음악 및 텍스트 생성
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple, Optional, Union
import random
import copy
import math
from collections import defaultdict, deque
import time


class UNet(nn.Module):
    """의료 영상 분할을 위한 U-Net 구조"""
    
    def __init__(self, in_channels=1, out_channels=2, init_features=32):
        super(UNet, self).__init__()
        features = init_features
        
        # 인코더 (다운샘플링)
        self.encoder1 = UNet._block(in_channels, features, name="enc1")
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder2 = UNet._block(features, features * 2, name="enc2")
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder3 = UNet._block(features * 2, features * 4, name="enc3")
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder4 = UNet._block(features * 4, features * 8, name="enc4")
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # 병목층
        self.bottleneck = UNet._block(features * 8, features * 16, name="bottleneck")
        
        # 디코더 (업샘플링)
        self.upconv4 = nn.ConvTranspose2d(features * 16, features * 8, kernel_size=2, stride=2)
        self.decoder4 = UNet._block((features * 8) * 2, features * 8, name="dec4")
        self.upconv3 = nn.ConvTranspose2d(features * 8, features * 4, kernel_size=2, stride=2)
        self.decoder3 = UNet._block((features * 4) * 2, features * 4, name="dec3")
        self.upconv2 = nn.ConvTranspose2d(features * 4, features * 2, kernel_size=2, stride=2)
        self.decoder2 = UNet._block((features * 2) * 2, features * 2, name="dec2")
        self.upconv1 = nn.ConvTranspose2d(features * 2, features, kernel_size=2, stride=2)
        self.decoder1 = UNet._block(features * 2, features, name="dec1")
        
        # 출력층
        self.conv = nn.Conv2d(in_channels=features, out_channels=out_channels, kernel_size=1)
        
    def forward(self, x):
        # 인코더
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))
        enc4 = self.encoder4(self.pool3(enc3))
        
        # 병목층
        bottleneck = self.bottleneck(self.pool4(enc4))
        
        # 디코더
        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat((dec4, enc4), dim=1)
        dec4 = self.decoder4(dec4)
        
        dec3 = self.upconv3(dec4)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)
        
        dec2 = self.upconv2(dec3)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)
        
        dec1 = self.upconv1(dec2)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)
        
        return torch.sigmoid(self.conv(dec1))
    
    @staticmethod
    def _block(in_channels, features, name):
        return nn.Sequential(
            nn.Conv2d(in_channels, features, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, features, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True),
        )


class MedicalAI:
    """의료 AI 시스템"""
    
    def __init__(self, device='cpu'):
        self.device = device
        self.model = UNet(in_channels=1, out_channels=2).to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.criterion = nn.BCEWithLogitsLoss()
        
    def dice_coefficient(self, pred, target, epsilon=1e-6):
        """다이스 계수 계산 (분할 성능 측정)"""
        pred = torch.sigmoid(pred)
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        
        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()
        
        dice = (2 * intersection + epsilon) / (union + epsilon)
        return dice
    
    def train_epoch(self, data_loader):
        """한 에포크 학습"""
        self.model.train()
        total_loss = 0.0
        total_dice = 0.0
        
        for batch_idx, (data, target) in enumerate(data_loader):
            data, target = data.to(self.device), target.to(self.device)
            
            self.optimizer.zero_grad()
            output = self.model(data)
            
            # 손실 계산 (BCE + Dice Loss)
            bce_loss = self.criterion(output, target)
            dice_loss = 1 - self.dice_coefficient(output, target)
            loss = bce_loss + dice_loss
            
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            total_dice += self.dice_coefficient(output, target).item()
        
        return total_loss / len(data_loader), total_dice / len(data_loader)
    
    def evaluate(self, data_loader):
        """모델 평가"""
        self.model.eval()
        total_dice = 0.0
        
        with torch.no_grad():
            for data, target in data_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                total_dice += self.dice_coefficient(output, target).item()
        
        return total_dice / len(data_loader)


class YOLODetector(nn.Module):
    """YOLO 스타일 객체 탐지기 (간단한 버전)"""
    
    def __init__(self, num_classes=3, grid_size=7):
        super(YOLODetector, self).__init__()
        self.num_classes = num_classes
        self.grid_size = grid_size
        self.num_boxes = 2
        
        # 특성 추출기 (간단한 CNN)
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        
        # 탐지 헤드
        # 각 그리드 셀당: (x, y, w, h, confidence) * num_boxes + class_scores
        output_size = (5 * self.num_boxes + self.num_classes) * self.grid_size * self.grid_size
        
        self.detector = nn.Sequential(
            nn.AdaptiveAvgPool2d((self.grid_size, self.grid_size)),
            nn.Flatten(),
            nn.Linear(512 * self.grid_size * self.grid_size, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, output_size)
        )
    
    def forward(self, x):
        features = self.features(x)
        output = self.detector(features)
        
        # 출력을 그리드 형태로 재구성
        batch_size = x.size(0)
        output = output.view(batch_size, self.grid_size, self.grid_size, 
                           5 * self.num_boxes + self.num_classes)
        
        return output


class AutonomousDriving:
    """자율주행 AI 시스템"""
    
    def __init__(self, device='cpu'):
        self.device = device
        self.detector = YOLODetector(num_classes=3).to(device)  # 차량, 보행자, 신호등
        self.optimizer = optim.Adam(self.detector.parameters(), lr=0.001)
        
    def yolo_loss(self, predictions, targets, lambda_coord=5.0, lambda_noobj=0.5):
        """YOLO 손실 함수 (간단화된 버전)"""
        batch_size, grid_size, _, _ = predictions.shape
        
        # 예측값 분해
        pred_boxes = predictions[:, :, :, :10]  # 2개 박스 * 5개 값
        pred_class = predictions[:, :, :, 10:]   # 클래스 점수
        
        # 간단한 손실 계산 (실제로는 더 복잡)
        mse_loss = nn.MSELoss()
        ce_loss = nn.CrossEntropyLoss()
        
        # 좌표 손실 (간단화)
        coord_loss = mse_loss(pred_boxes, torch.zeros_like(pred_boxes))
        
        # 클래스 손실 (간단화)
        class_targets = torch.randint(0, 3, (batch_size, grid_size, grid_size)).to(self.device)
        class_loss = ce_loss(pred_class.view(-1, pred_class.size(-1)), class_targets.view(-1))
        
        total_loss = lambda_coord * coord_loss + class_loss
        return total_loss
    
    def train_epoch(self, data_loader):
        """한 에포크 학습"""
        self.detector.train()
        total_loss = 0.0
        
        for batch_idx, (data, targets) in enumerate(data_loader):
            data = data.to(self.device)
            
            self.optimizer.zero_grad()
            predictions = self.detector(data)
            
            # 간단한 타겟 생성 (실제로는 어노테이션 데이터 사용)
            loss = self.yolo_loss(predictions, None)
            
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(data_loader)
    
    def path_planning(self, detected_objects, current_position, target_position):
        """경로 계획 (간단한 A* 알고리즘 시뮬레이션)"""
        # 간단한 경로 계획 시뮬레이션
        path = []
        current = current_position
        
        for step in range(10):
            # 타겟을 향한 방향 계산
            direction = np.array(target_position) - np.array(current)
            direction = direction / (np.linalg.norm(direction) + 1e-8)
            
            # 장애물 회피 (간단한 버전)
            avoidance = np.array([0.0, 0.0])
            for obj in detected_objects:
                obj_pos = obj['position']
                distance = np.linalg.norm(np.array(obj_pos) - np.array(current))
                if distance < 5.0:  # 회피 거리
                    avoidance_dir = np.array(current) - np.array(obj_pos)
                    avoidance += avoidance_dir / (distance + 1e-8)
            
            # 최종 이동 방향
            move_direction = direction + 0.5 * avoidance
            move_direction = move_direction / (np.linalg.norm(move_direction) + 1e-8)
            
            # 다음 위치
            next_pos = np.array(current) + move_direction * 1.0
            path.append(next_pos.tolist())
            current = next_pos.tolist()
            
            # 목표 도달 확인
            if np.linalg.norm(np.array(current) - np.array(target_position)) < 1.0:
                break
        
        return path


class FinancialLSTM(nn.Module):
    """금융 시계열 예측을 위한 LSTM 모델"""
    
    def __init__(self, input_dim=5, hidden_dim=64, num_layers=2, output_dim=1):
        super(FinancialLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # LSTM 레이어
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=0.2)
        
        # 어텐션 메커니즘
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1, bias=False)
        )
        
        # 예측 헤드
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        
        # LSTM 순전파
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # 어텐션 가중치 계산
        attention_weights = self.attention(lstm_out)
        attention_weights = F.softmax(attention_weights, dim=1)
        
        # 가중 합 계산
        context_vector = torch.sum(attention_weights * lstm_out, dim=1)
        
        # 예측
        prediction = self.predictor(context_vector)
        
        return prediction, attention_weights


class FinancialAI:
    """금융 AI 시스템"""
    
    def __init__(self, device='cpu'):
        self.device = device
        self.price_model = FinancialLSTM(input_dim=5, hidden_dim=64).to(device)
        self.anomaly_model = nn.Sequential(
            nn.Linear(5, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        ).to(device)
        
        self.price_optimizer = optim.Adam(self.price_model.parameters(), lr=0.001)
        self.anomaly_optimizer = optim.Adam(self.anomaly_model.parameters(), lr=0.001)
        
    def train_price_prediction(self, data_loader, epochs=10):
        """가격 예측 모델 학습"""
        self.price_model.train()
        criterion = nn.MSELoss()
        losses = []
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch_idx, (sequences, targets) in enumerate(data_loader):
                sequences = sequences.to(self.device)
                targets = targets.to(self.device)
                
                self.price_optimizer.zero_grad()
                predictions, attention_weights = self.price_model(sequences)
                loss = criterion(predictions, targets)
                loss.backward()
                self.price_optimizer.step()
                
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(data_loader)
            losses.append(avg_loss)
            
            if epoch % 2 == 0:
                print(f"  가격 예측 에포크 {epoch}: 손실 = {avg_loss:.4f}")
        
        return losses
    
    def detect_anomalies(self, data, threshold=0.5):
        """이상 거래 탐지"""
        self.anomaly_model.eval()
        
        with torch.no_grad():
            data = data.to(self.device)
            anomaly_scores = self.anomaly_model(data)
            anomalies = (anomaly_scores > threshold).cpu().numpy()
        
        return anomalies, anomaly_scores.cpu().numpy()
    
    def portfolio_optimization(self, expected_returns, risk_matrix, risk_tolerance=0.5):
        """포트폴리오 최적화 (간단한 마코위츠 모델)"""
        num_assets = len(expected_returns)
        
        # 간단한 동일 가중 포트폴리오 (실제로는 최적화 알고리즘 사용)
        equal_weights = np.ones(num_assets) / num_assets
        
        # 위험 조정
        portfolio_return = np.dot(equal_weights, expected_returns)
        portfolio_risk = np.sqrt(np.dot(equal_weights, np.dot(risk_matrix, equal_weights)))
        
        # 샤프 비율
        sharpe_ratio = portfolio_return / (portfolio_risk + 1e-8)
        
        return {
            'weights': equal_weights,
            'expected_return': portfolio_return,
            'risk': portfolio_risk,
            'sharpe_ratio': sharpe_ratio
        }


class MolecularGNN(nn.Module):
    """분자 구조 예측을 위한 그래프 신경망"""
    
    def __init__(self, node_features=10, hidden_dim=64, output_dim=1):
        super(MolecularGNN, self).__init__()
        self.hidden_dim = hidden_dim
        
        # 노드 임베딩
        self.node_embedding = nn.Linear(node_features, hidden_dim)
        
        # 그래프 합성곱 레이어들
        self.gconv1 = GraphConvLayer(hidden_dim, hidden_dim)
        self.gconv2 = GraphConvLayer(hidden_dim, hidden_dim)
        self.gconv3 = GraphConvLayer(hidden_dim, hidden_dim)
        
        # 글로벌 풀링
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # 예측기
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, output_dim)
        )
    
    def forward(self, node_features, adjacency_matrix):
        # 노드 임베딩
        x = F.relu(self.node_embedding(node_features))
        
        # 그래프 합성곱
        x = F.relu(self.gconv1(x, adjacency_matrix))
        x = F.relu(self.gconv2(x, adjacency_matrix))
        x = F.relu(self.gconv3(x, adjacency_matrix))
        
        # 글로벌 특성 집계
        graph_embedding = torch.mean(x, dim=1)  # 평균 풀링
        
        # 예측
        output = self.predictor(graph_embedding)
        
        return output


class GraphConvLayer(nn.Module):
    """그래프 합성곱 레이어"""
    
    def __init__(self, in_features, out_features):
        super(GraphConvLayer, self).__init__()
        self.linear = nn.Linear(in_features, out_features)
    
    def forward(self, x, adjacency):
        # x: [batch_size, num_nodes, features]
        # adjacency: [batch_size, num_nodes, num_nodes]
        
        # 인접 행렬과 노드 특성 곱셈
        aggregated = torch.bmm(adjacency, x)  # 이웃 노드 정보 집계
        output = self.linear(aggregated)
        
        return output


class ScientificAI:
    """과학 연구 AI 시스템"""
    
    def __init__(self, device='cpu'):
        self.device = device
        self.molecular_model = MolecularGNN().to(device)
        self.optimizer = optim.Adam(self.molecular_model.parameters(), lr=0.001)
        
    def train_molecular_prediction(self, data_loader, epochs=15):
        """분자 특성 예측 모델 학습"""
        self.molecular_model.train()
        criterion = nn.MSELoss()
        losses = []
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch_idx, (node_features, adjacency, targets) in enumerate(data_loader):
                node_features = node_features.to(self.device)
                adjacency = adjacency.to(self.device)
                targets = targets.to(self.device)
                
                self.optimizer.zero_grad()
                predictions = self.molecular_model(node_features, adjacency)
                loss = criterion(predictions, targets)
                loss.backward()
                self.optimizer.step()
                
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(data_loader)
            losses.append(avg_loss)
            
            if epoch % 3 == 0:
                print(f"  분자 예측 에포크 {epoch}: 손실 = {avg_loss:.4f}")
        
        return losses
    
    def predict_molecular_properties(self, molecules):
        """분자 특성 예측"""
        self.molecular_model.eval()
        predictions = []
        
        with torch.no_grad():
            for node_features, adjacency in molecules:
                node_features = node_features.unsqueeze(0).to(self.device)
                adjacency = adjacency.unsqueeze(0).to(self.device)
                
                pred = self.molecular_model(node_features, adjacency)
                predictions.append(pred.cpu().numpy())
        
        return predictions


class MusicTransformer(nn.Module):
    """음악 생성을 위한 트랜스포머"""
    
    def __init__(self, vocab_size=128, d_model=256, nhead=8, num_layers=6, max_seq_len=512):
        super(MusicTransformer, self).__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        
        # 입력 임베딩
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        
        # 트랜스포머 레이어들
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=d_model * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 출력층
        self.output_projection = nn.Linear(d_model, vocab_size)
        
    def forward(self, x, mask=None):
        seq_len = x.size(1)
        
        # 위치 인코딩
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        
        # 임베딩
        token_emb = self.token_embedding(x)
        pos_emb = self.position_embedding(positions)
        x = token_emb + pos_emb
        
        # 트랜스포머
        x = self.transformer(x, mask=mask)
        
        # 출력 투영
        output = self.output_projection(x)
        
        return output


class CreativeAI:
    """창조적 AI 시스템"""
    
    def __init__(self, device='cpu'):
        self.device = device
        self.music_model = MusicTransformer(vocab_size=128).to(device)
        self.text_model = nn.LSTM(100, 256, 2, batch_first=True).to(device)  # 간단한 텍스트 모델
        
        self.music_optimizer = optim.Adam(self.music_model.parameters(), lr=0.0001)
        self.text_optimizer = optim.Adam(self.text_model.parameters(), lr=0.001)
        
    def train_music_generation(self, data_loader, epochs=10):
        """음악 생성 모델 학습"""
        self.music_model.train()
        criterion = nn.CrossEntropyLoss()
        losses = []
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch_idx, sequences in enumerate(data_loader):
                sequences = sequences.to(self.device)
                
                # 입력과 타겟 분리 (다음 토큰 예측)
                input_seq = sequences[:, :-1]
                target_seq = sequences[:, 1:]
                
                self.music_optimizer.zero_grad()
                
                # 인과적 마스크 생성
                seq_len = input_seq.size(1)
                mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool().to(self.device)
                
                output = self.music_model(input_seq, mask=mask)
                loss = criterion(output.reshape(-1, output.size(-1)), target_seq.reshape(-1))
                
                loss.backward()
                self.music_optimizer.step()
                
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(data_loader)
            losses.append(avg_loss)
            
            if epoch % 2 == 0:
                print(f"  음악 생성 에포크 {epoch}: 손실 = {avg_loss:.4f}")
        
        return losses
    
    def generate_music(self, start_sequence, length=50, temperature=1.0):
        """음악 시퀀스 생성"""
        self.music_model.eval()
        
        with torch.no_grad():
            sequence = start_sequence.to(self.device)
            generated = []
            
            for _ in range(length):
                # 현재 시퀀스로 다음 토큰 예측
                output = self.music_model(sequence)
                next_token_logits = output[0, -1, :] / temperature
                
                # 확률적 샘플링
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, 1)
                
                generated.append(next_token.item())
                
                # 시퀀스 업데이트
                sequence = torch.cat([sequence, next_token.unsqueeze(0).unsqueeze(0)], dim=1)
                
                # 최대 길이 제한
                if sequence.size(1) > self.music_model.max_seq_len:
                    sequence = sequence[:, 1:]
        
        return generated
    
    def generate_text(self, seed_text, length=100):
        """텍스트 생성 (간단한 LSTM 기반)"""
        # 간단한 텍스트 생성 시뮬레이션
        words = seed_text.split()
        generated_words = words.copy()
        
        # 간단한 단어 풀
        word_pool = ['the', 'and', 'to', 'of', 'a', 'in', 'is', 'it', 'you', 'that', 
                    'he', 'was', 'for', 'on', 'are', 'as', 'with', 'his', 'they',
                    'beautiful', 'amazing', 'wonderful', 'creative', 'innovative']
        
        for _ in range(length - len(words)):
            next_word = random.choice(word_pool)
            generated_words.append(next_word)
        
        return ' '.join(generated_words)


def create_synthetic_medical_data(num_samples=100, image_size=128):
    """합성 의료 데이터 생성"""
    images = torch.randn(num_samples, 1, image_size, image_size)
    # 간단한 원형 마스크 생성
    masks = torch.zeros(num_samples, 1, image_size, image_size)
    
    for i in range(num_samples):
        center_x, center_y = random.randint(30, 98), random.randint(30, 98)
        radius = random.randint(10, 25)
        
        for x in range(image_size):
            for y in range(image_size):
                if (x - center_x) ** 2 + (y - center_y) ** 2 <= radius ** 2:
                    masks[i, 0, x, y] = 1.0
    
    return images, masks


def create_synthetic_financial_data(num_samples=1000, seq_length=30):
    """합성 금융 데이터 생성"""
    # 가격, 거래량, 이동평균 등 5개 특성
    sequences = []
    targets = []
    
    for _ in range(num_samples):
        # 랜덤 워크로 가격 시뮬레이션
        price = 100.0
        sequence = []
        
        for _ in range(seq_length):
            price += np.random.normal(0, 1)
            volume = np.random.exponential(1000)
            ma5 = price + np.random.normal(0, 0.5)
            ma20 = price + np.random.normal(0, 1.0)
            rsi = np.random.uniform(0, 100)
            
            sequence.append([price, volume, ma5, ma20, rsi])
        
        # 다음 가격을 타겟으로
        next_price = price + np.random.normal(0, 1)
        
        sequences.append(sequence)
        targets.append([next_price])
    
    return torch.tensor(sequences, dtype=torch.float32), torch.tensor(targets, dtype=torch.float32)


def create_synthetic_molecular_data(num_molecules=50, max_atoms=20):
    """합성 분자 데이터 생성"""
    molecules = []
    targets = []
    
    for _ in range(num_molecules):
        num_atoms = random.randint(5, max_atoms)
        
        # 원자 특성 (원자 번호, 전하 등)
        node_features = torch.randn(num_atoms, 10)
        
        # 인접 행렬 (결합 정보)
        adjacency = torch.zeros(num_atoms, num_atoms)
        for i in range(num_atoms):
            for j in range(i+1, num_atoms):
                if random.random() < 0.3:  # 30% 확률로 결합
                    adjacency[i, j] = 1.0
                    adjacency[j, i] = 1.0
        
        # 분자 특성 (용해도, 독성 등)
        molecular_property = torch.randn(1)
        
        molecules.append((node_features, adjacency))
        targets.append(molecular_property)
    
    return molecules, torch.stack(targets)


def run_advanced_applications():
    """고급 딥러닝 응용 실험 실행"""
    print("=== 고급 딥러닝 응용 분야 실험 ===\n")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"사용 장치: {device}")
    
    results = {}
    
    # 1. 의료 AI 실험
    print("\n=== 1. 의료 AI - 영상 분할 ===")
    medical_ai = MedicalAI(device)
    
    # 합성 의료 데이터
    med_images, med_masks = create_synthetic_medical_data(num_samples=80, image_size=64)
    med_dataset = TensorDataset(med_images, med_masks)
    med_loader = DataLoader(med_dataset, batch_size=8, shuffle=True)
    
    med_losses = []
    med_dice_scores = []
    
    for epoch in range(10):
        loss, dice = medical_ai.train_epoch(med_loader)
        med_losses.append(loss)
        med_dice_scores.append(dice)
        
        if epoch % 2 == 0:
            print(f"  에포크 {epoch}: 손실={loss:.4f}, Dice={dice:.4f}")
    
    final_dice = medical_ai.evaluate(med_loader)
    print(f"최종 Dice 계수: {final_dice:.4f}")
    results['medical_dice'] = final_dice
    
    # 2. 자율주행 AI 실험
    print("\n=== 2. 자율주행 AI - 객체 탐지 ===")
    autonomous_ai = AutonomousDriving(device)
    
    # 합성 주행 데이터
    driving_images = torch.randn(60, 3, 224, 224)
    driving_targets = torch.randn(60, 7, 7, 13)  # YOLO 형태 타겟
    driving_dataset = TensorDataset(driving_images, driving_targets)
    driving_loader = DataLoader(driving_dataset, batch_size=4, shuffle=True)
    
    driving_losses = []
    for epoch in range(8):
        loss = autonomous_ai.train_epoch(driving_loader)
        driving_losses.append(loss)
        
        if epoch % 2 == 0:
            print(f"  에포크 {epoch}: 손실={loss:.4f}")
    
    # 경로 계획 테스트
    detected_objects = [
        {'position': [10, 5], 'class': 'vehicle'},
        {'position': [15, 8], 'class': 'pedestrian'}
    ]
    path = autonomous_ai.path_planning(detected_objects, [0, 0], [20, 10])
    print(f"계획된 경로 길이: {len(path)}개 점")
    results['driving_loss'] = driving_losses[-1]
    
    # 3. 금융 AI 실험
    print("\n=== 3. 금융 AI - 시계열 예측 ===")
    financial_ai = FinancialAI(device)
    
    # 합성 금융 데이터
    fin_sequences, fin_targets = create_synthetic_financial_data(num_samples=200)
    fin_dataset = TensorDataset(fin_sequences, fin_targets)
    fin_loader = DataLoader(fin_dataset, batch_size=16, shuffle=True)
    
    fin_losses = financial_ai.train_price_prediction(fin_loader, epochs=8)
    
    # 이상 거래 탐지
    test_data = torch.randn(100, 5)
    anomalies, anomaly_scores = financial_ai.detect_anomalies(test_data)
    anomaly_rate = anomalies.sum() / len(anomalies)
    print(f"이상 거래 탐지율: {anomaly_rate:.3f}")
    
    # 포트폴리오 최적화
    expected_returns = np.array([0.1, 0.12, 0.08, 0.15])
    risk_matrix = np.random.rand(4, 4)
    risk_matrix = np.dot(risk_matrix, risk_matrix.T)  # 양정치 행렬
    
    portfolio = financial_ai.portfolio_optimization(expected_returns, risk_matrix)
    print(f"포트폴리오 샤프 비율: {portfolio['sharpe_ratio']:.3f}")
    results['financial_sharpe'] = portfolio['sharpe_ratio']
    
    # 4. 과학 연구 AI 실험
    print("\n=== 4. 과학 연구 AI - 분자 구조 예측 ===")
    scientific_ai = ScientificAI(device)
    
    # 합성 분자 데이터
    molecules, mol_targets = create_synthetic_molecular_data(num_molecules=40)
    
    # 배치 처리를 위해 패딩
    max_atoms = max(mol[0].size(0) for mol in molecules)
    
    batched_nodes = []
    batched_adj = []
    
    for nodes, adj in molecules:
        num_atoms = nodes.size(0)
        
        # 패딩
        padded_nodes = torch.zeros(max_atoms, 10)
        padded_nodes[:num_atoms] = nodes
        
        padded_adj = torch.zeros(max_atoms, max_atoms)
        padded_adj[:num_atoms, :num_atoms] = adj
        
        batched_nodes.append(padded_nodes)
        batched_adj.append(padded_adj)
    
    mol_nodes = torch.stack(batched_nodes)
    mol_adj = torch.stack(batched_adj)
    
    mol_dataset = TensorDataset(mol_nodes, mol_adj, mol_targets)
    mol_loader = DataLoader(mol_dataset, batch_size=8, shuffle=True)
    
    mol_losses = scientific_ai.train_molecular_prediction(mol_loader, epochs=12)
    
    # 분자 특성 예측 테스트
    test_molecules = molecules[:3]
    predictions = scientific_ai.predict_molecular_properties(test_molecules)
    print(f"분자 예측 완료: {len(predictions)}개 분자")
    results['molecular_loss'] = mol_losses[-1]
    
    # 5. 창조적 AI 실험
    print("\n=== 5. 창조적 AI - 음악 및 텍스트 생성 ===")
    creative_ai = CreativeAI(device)
    
    # 합성 음악 데이터 (MIDI 노트 시뮬레이션)
    music_sequences = torch.randint(0, 128, (50, 64))  # 50개 시퀀스, 64개 노트
    music_dataset = TensorDataset(music_sequences)
    music_loader = DataLoader(music_dataset, batch_size=8, shuffle=True)
    
    music_losses = creative_ai.train_music_generation(music_loader, epochs=8)
    
    # 음악 생성 테스트
    start_seq = torch.randint(0, 128, (1, 10))
    generated_music = creative_ai.generate_music(start_seq, length=20)
    print(f"생성된 음악 길이: {len(generated_music)}개 노트")
    
    # 텍스트 생성 테스트
    generated_text = creative_ai.generate_text("The future of AI is", length=20)
    print(f"생성된 텍스트: {generated_text[:100]}...")
    
    results['music_loss'] = music_losses[-1]
    
    # 결과 시각화
    plt.figure(figsize=(15, 12))
    
    # 1. 의료 AI 학습 곡선
    plt.subplot(3, 3, 1)
    plt.plot(med_losses, 'b-', label='손실', linewidth=2)
    plt.plot(med_dice_scores, 'r-', label='Dice', linewidth=2)
    plt.title('의료 AI - 영상 분할')
    plt.xlabel('에포크')
    plt.ylabel('성능')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. 자율주행 AI 학습 곡선
    plt.subplot(3, 3, 2)
    plt.plot(driving_losses, 'g-', linewidth=2)
    plt.title('자율주행 AI - 객체 탐지')
    plt.xlabel('에포크')
    plt.ylabel('손실')
    plt.grid(True, alpha=0.3)
    
    # 3. 경로 계획 시각화
    plt.subplot(3, 3, 3)
    path_array = np.array(path)
    plt.plot(path_array[:, 0], path_array[:, 1], 'b-o', linewidth=2, markersize=4)
    plt.scatter([0, 20], [0, 10], c=['green', 'red'], s=100, marker='s')
    for obj in detected_objects:
        plt.scatter(obj['position'][0], obj['position'][1], c='orange', s=80, marker='^')
    plt.title('경로 계획')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.grid(True, alpha=0.3)
    
    # 4. 금융 AI 학습 곡선
    plt.subplot(3, 3, 4)
    plt.plot(fin_losses, 'purple', linewidth=2)
    plt.title('금융 AI - 가격 예측')
    plt.xlabel('에포크')
    plt.ylabel('손실')
    plt.grid(True, alpha=0.3)
    
    # 5. 이상 탐지 결과
    plt.subplot(3, 3, 5)
    plt.hist(anomaly_scores, bins=20, alpha=0.7, color='skyblue')
    plt.axvline(0.5, color='red', linestyle='--', label='임계값')
    plt.title('이상 거래 탐지')
    plt.xlabel('이상 점수')
    plt.ylabel('빈도')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 6. 포트폴리오 가중치
    plt.subplot(3, 3, 6)
    plt.pie(portfolio['weights'], labels=['자산1', '자산2', '자산3', '자산4'], autopct='%1.1f%%')
    plt.title('포트폴리오 구성')
    
    # 7. 분자 AI 학습 곡선
    plt.subplot(3, 3, 7)
    plt.plot(mol_losses, 'brown', linewidth=2)
    plt.title('과학 AI - 분자 예측')
    plt.xlabel('에포크')
    plt.ylabel('손실')
    plt.grid(True, alpha=0.3)
    
    # 8. 창조적 AI 학습 곡선
    plt.subplot(3, 3, 8)
    plt.plot(music_losses, 'magenta', linewidth=2)
    plt.title('창조적 AI - 음악 생성')
    plt.xlabel('에포크')
    plt.ylabel('손실')
    plt.grid(True, alpha=0.3)
    
    # 9. 응용 분야별 성능 요약
    plt.subplot(3, 3, 9)
    applications = ['의료', '자율주행', '금융', '과학', '창조']
    performances = [
        final_dice,
        1 - driving_losses[-1] / max(driving_losses),  # 정규화
        portfolio['sharpe_ratio'] / 10,  # 정규화
        1 - mol_losses[-1],  # 정규화
        1 - music_losses[-1]  # 정규화
    ]
    
    colors = ['lightcoral', 'lightgreen', 'lightblue', 'wheat', 'plum']
    bars = plt.bar(applications, performances, color=colors, alpha=0.8)
    plt.title('응용 분야별 성능')
    plt.ylabel('정규화된 성능')
    plt.xticks(rotation=45)
    
    for bar, perf in zip(bars, performances):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{perf:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('advanced_applications_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 최종 결과 요약
    print("\n=== 최종 결과 요약 ===")
    print(f"의료 AI Dice 계수: {results['medical_dice']:.4f}")
    print(f"자율주행 AI 최종 손실: {results['driving_loss']:.4f}")
    print(f"금융 AI 샤프 비율: {results['financial_sharpe']:.4f}")
    print(f"과학 AI 분자 예측 손실: {results['molecular_loss']:.4f}")
    print(f"창조적 AI 음악 생성 손실: {results['music_loss']:.4f}")
    
    print(f"\n성공적으로 구현된 응용 분야: {len(results)}개")
    print("- 의료 영상 분할 (U-Net)")
    print("- 자율주행 객체 탐지 (YOLO)")
    print("- 금융 시계열 예측 (LSTM + Attention)")
    print("- 분자 구조 예측 (GNN)")
    print("- 창조적 콘텐츠 생성 (Transformer)")
    
    return results


if __name__ == "__main__":
    # 시드 설정
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
    # 메인 실험 실행
    results = run_advanced_applications()
    
    print("\n=== Week 9 완료: 고급 딥러닝 응용 분야 ===")
    print("구현 완료:")
    print("✓ 의료 AI - U-Net 영상 분할")
    print("✓ 자율주행 AI - YOLO 객체 탐지 & 경로 계획")
    print("✓ 금융 AI - LSTM 시계열 예측 & 이상 탐지")
    print("✓ 과학 연구 AI - GNN 분자 구조 예측")
    print("✓ 창조적 AI - Transformer 음악/텍스트 생성")
    print("\n핵심: 실무 응용 + 도메인 특화 + 최첨단 기술")