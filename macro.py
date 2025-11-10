# Chrome Dino 게임 강화학습 (Transformer-DQN)
# 필요한 라이브러리:
# pip install torch torchvision opencv-python numpy pillow mss pynput screeninfo

import math
import random
import time
from collections import deque

import cv2
import mss
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from pynput.keyboard import Key, Controller as KeyController

# --------------------------
# 환경/하이퍼파라미터
# --------------------------
SEQ_LEN = 8           # 시퀀스 길이 T
IN_CH = 2             # 입력 채널(그레이스케일=1). 프레임 차분까지 쓰려면 2로
H, W = 128, 128         # 네트워크 입력 해상도
NUM_ACTIONS = 3       # 0: noop, 1: jump(space), 2: duck(down)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"사용 디바이스: {device}")

# --------------------------
# Positional Encoding
# --------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            # 홀수 차원 보호
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):  # x: (B,T,D)
        T = x.size(1)
        return x + self.pe[:T].unsqueeze(0)


# --------------------------
# Frame Encoder (CNN)
# --------------------------
class FrameEncoder(nn.Module):
    def __init__(self, in_ch=1, out_dim=256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=8, stride=4), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),    nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),    nn.ReLU(inplace=True),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, in_ch, H, W)
            conv_out = self.conv(dummy)
            flat = conv_out.view(1, -1).size(1)
        self.fc = nn.Linear(flat, out_dim)

    def forward(self, x):  # x: (B,C,H,W)
        h = self.conv(x)
        h = h.flatten(1)
        z = self.fc(h)  # (B,D)
        return z


# --------------------------
# Transformer DQN
# --------------------------
class TransformerDQN(nn.Module):
    def __init__(self, in_ch=1, num_actions=3, d_model=256, nhead=4, nlayers=3, dropout=0.1,
                 multi_step_output=False):
        super().__init__()
        self.multi_step_output = multi_step_output
        self.enc = FrameEncoder(in_ch=in_ch, out_dim=d_model)
        self.pos = PositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True
        )
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=nlayers)
        self.head = nn.Linear(d_model, num_actions)

    def forward(self, frames):  # frames: (B,T,C,H,W)
        B, T, C, h, w = frames.shape
        x = frames.view(B * T, C, h, w)
        z = self.enc(x)            # (B*T, D)
        z = z.view(B, T, -1)       # (B,T,D)
        z = self.pos(z)            # (B,T,D)
        z = self.tr(z)             # (B,T,D)
        q = self.head(z)           # (B,T,A)
        return q[:, -1, :] if not self.multi_step_output else q  # 기본: 마지막 타임스텝 Q


# --------------------------
# Replay Buffer (단일 전이)
# --------------------------
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        # state, next_state: (T,C,H,W) ndarray(float32)
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)


# --------------------------
# Dino Game Env (스크린 캡처 + 키 입력)
# --------------------------
class DinoGameEnv:
    def __init__(self):
        self.sct = mss.mss()

        # 모니터 자동 감지
        # try:
        #     import screeninfo
        #     m = screeninfo.get_monitors()[0]
        #     self.monitor = {"top": 0, "left": 0, "width": m.width, "height": m.height}
        # except Exception:
        self.monitor = {"top": 300, "left": 2558, "width": 3522-2558, "height": 530-300}

        # (선택) ROI로 좁히기 — 필요 시 주석 해제 후 좌표 조정
        # Wm, Hm = self.monitor["width"], self.monitor["height"]
        # roi_w, roi_h = 600, 200
        # left = (Wm - roi_w) // 2
        # top = int(Hm * 0.55)
        # self.monitor = {"top": top, "left": left, "width": roi_w, "height": roi_h}

        self.frame_stack = deque(maxlen=SEQ_LEN)
        self.prev_frame = None
        self.prev_score = 0
        self.minus_score = 0.3
        self.action_score = 0
        self.start_time = time.time()

        # 키보드 컨트롤러 (pynput)
        self.kbd = KeyController()

    def reset(self):
        # 시작/재시작
        self.kbd.press(Key.space); time.sleep(0.3); self.kbd.release(Key.space)
        time.sleep(0.5)
        self.kbd.press(Key.space); time.sleep(0.3); self.kbd.release(Key.space)
        time.sleep(0.5)
        self.frame_stack.clear()
        self.prev_frame = None

        for _ in range(SEQ_LEN):
            frame = self._get_screen()  # (H,W), float32 in [0,1]
            self.frame_stack.append(frame)

        self.prev_score = 0
        self.start_time = time.time()
        return self._get_state()        # (T,C,H,W)

    def _get_screen(self):
        shot = np.array(self.sct.grab(self.monitor))
        gray = cv2.cvtColor(shot, cv2.COLOR_BGRA2GRAY)
        resized = cv2.resize(gray, (W, H))
        _, binary = cv2.threshold(resized, 127, 255, cv2.THRESH_BINARY)
        normalized = binary.astype(np.float32) / 255.0  # (H,W), 0/1
        return normalized

    def _get_state(self):
        # (T, C, H, W)로 반환
        frames = list(self.frame_stack)  # each (H,W)
        frames = np.stack(frames, axis=0)                 # (T,H,W)
        frames = frames[:, None, :, :]                    # (T,1,H,W)  C=1
        # 만약 프레임 차분까지 입력하고 싶다면:
        if IN_CH == 2:
            diffs = np.zeros_like(frames)
            diffs[1:] = np.clip(frames[1:] - frames[:-1], 0.0, 1.0)
            frames = np.concatenate([frames, diffs], axis=1)  # (T,2,H,W)
        return frames.astype(np.float32)

    def _get_score(self):
        # 간단한 생존 시간 기반 점수
        time_score = (time.time() - self.start_time - 3) 
        score = 0.1 + time_score*0.01 + self.action_score
        return score

    def _is_game_over(self):
        """게임 오버 감지 (크기: 230x964 기준)"""
        screenshot = np.array(self.sct.grab(self.monitor))
        gray = cv2.cvtColor(screenshot, cv2.COLOR_BGRA2GRAY)
        
        # 화면 평균 밝기로 주간/야간 모드 판별
        mean_brightness = np.mean(gray)
        is_night_mode = mean_brightness < 128
        
        height, width = gray.shape
        
        # "GAME OVER" 텍스트는 화면 상단 중앙에 위치
        # 이미지 기준: 대략 y=50~80, x=중앙
        text_region = gray[int(height*0.2):int(height*0.4), 
                          int(width*0.3):int(width*0.7)]
        
        # 적응형 이진화
        if is_night_mode:
            _, binary = cv2.threshold(text_region, 150, 255, cv2.THRESH_BINARY)
        else:
            _, binary = cv2.threshold(text_region, 100, 255, cv2.THRESH_BINARY_INV)
        
        # 형태학적 연산으로 노이즈 제거
        kernel = np.ones((2, 2), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        # 연결된 컴포넌트 분석
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
        
        game_over_letters = []
        
        for i in range(1, num_labels):
            x, y, w, h, area = stats[i]
            
            # "GAME OVER"의 각 글자 특징:
            # - 정사각형에 가까운 형태 (각 글자)
            # - 적절한 크기
            # - 일정한 높이에 배치
            
            aspect_ratio = w / h if h > 0 else 0
            region_height = text_region.shape[0]
            
            # 각 글자는 대략 정사각형 형태 (0.5 ~ 2.0)
            if (0.3 < aspect_ratio < 3.0 and
                h > region_height * 0.3 and  # 높이가 충분히 큼
                h < region_height * 0.8 and  # 높이가 너무 크지 않음
                w > 5 and  # 최소 너비
                area > 30):  # 최소 면적
                
                game_over_letters.append((x, y, w, h))
        
        # "GAME OVER"는 9글자 (공백 포함) 또는 8글자
        # 최소 6개 이상의 글자가 감지되면 게임오버로 판단
        if len(game_over_letters) >= 6:
            # 글자들이 수평으로 배열되어 있는지 확인
            if len(game_over_letters) > 1:
                game_over_letters.sort(key=lambda x: x[0])  # x좌표로 정렬
                
                # 글자들의 y좌표가 비슷한지 확인 (같은 줄에 있는지)
                y_coords = [letter[1] for letter in game_over_letters]
                y_std = np.std(y_coords)
                
                # y좌표 표준편차가 작으면 같은 줄
                if y_std < 10:
                    return True
        
        # 추가 검증: 재시작 버튼 감지
        # 이미지 기준으로 "GAME OVER" 아래 중앙에 위치
        center_y, center_x = int(height * 0.5), width // 2
        roi_size = 40
        
        if (center_y - roi_size >= 0 and center_y + roi_size < height and
            center_x - roi_size >= 0 and center_x + roi_size < width):
            
            restart_roi = gray[center_y-roi_size:center_y+roi_size,
                              center_x-roi_size:center_x+roi_size]
            
            # 재시작 버튼의 사각형 패턴 감지
            if is_night_mode:
                _, button_binary = cv2.threshold(restart_roi, 150, 255, cv2.THRESH_BINARY)
            else:
                _, button_binary = cv2.threshold(restart_roi, 100, 255, cv2.THRESH_BINARY_INV)
            
            # 버튼 영역의 픽셀 비율 확인
            button_pixels = np.sum(button_binary == 255)
            button_ratio = button_pixels / button_binary.size
            
            # 재시작 버튼은 중간 정도의 픽셀 비율을 가짐
            if 0.15 < button_ratio < 0.4:
                return True
        
        return False
    
    def step(self, action):
        # 0: noop, 1: jump, 2: duck
        self.action_score = 0
        if action == 1:
            self.kbd.press(Key.up); self.kbd.release(Key.up)
            self.action_score -= 0.1
        elif action == 2:
            self.kbd.press(Key.down); time.sleep(0.1); self.kbd.release(Key.down)
            self.action_score -= 0.1

        time.sleep(0.05)

        frame = self._get_screen()
        self.frame_stack.append(frame)

        next_state = self._get_state()

        # reward = 0.1
        reward = self._get_score()
        done = False
        if self._is_game_over():
            time.sleep(0.5)
            reward = -10.0
            done = True

        return next_state, reward, done


# --------------------------
# DQN Agent (Transformer)
# --------------------------
class DQNAgent:
    def __init__(self, seq_len=SEQ_LEN, in_ch=IN_CH, num_actions=NUM_ACTIONS):
        self.num_actions = num_actions
        self.seq_len = seq_len
        self.in_ch = in_ch

        self.policy_net = TransformerDQN(in_ch=in_ch, num_actions=num_actions).to(device)
        self.target_net = TransformerDQN(in_ch=in_ch, num_actions=num_actions).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=2.5e-4)
        self.memory = ReplayBuffer(10000)

        self.epsilon = 1.0
        self.epsilon_min = 0.001
        self.epsilon_decay = 0.995
        self.gamma = 0.99
        self.batch_size = 32
        self.update_target_every = 1000
        self.steps = 0

    def select_action(self, state):
        # state: (T,C,H,W) numpy
        if random.random() < self.epsilon:
            return random.randrange(self.num_actions)
        with torch.no_grad():
            s = torch.from_numpy(state).unsqueeze(0).to(device)  # (1,T,C,H,W)
            q = self.policy_net(s)  # (1,A)
            return q.argmax(dim=1).item()

    def train_step(self):
        if len(self.memory) < self.batch_size:
            return

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        states = torch.from_numpy(np.array(states)).float().to(device)         # (B,T,C,H,W)
        next_states = torch.from_numpy(np.array(next_states)).float().to(device)
        actions = torch.tensor(actions, dtype=torch.long, device=device)       # (B,)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=device)    # (B,)
        dones = torch.tensor(dones, dtype=torch.float32, device=device)        # (B,)

        # Q(s,a)
        q = self.policy_net(states)                    # (B,A)
        q_sa = q.gather(1, actions.unsqueeze(1)).squeeze(1)  # (B,)

        # target: r + gamma * max_a' Q_target(s',a')
        with torch.no_grad():
            q_next = self.target_net(next_states)      # (B,A)
            q_next_max = q_next.max(1)[0]              # (B,)
            target = rewards + (1.0 - dones) * self.gamma * q_next_max

        loss = nn.MSELoss()(q_sa, target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        self.steps += 1
        if self.steps % self.update_target_every == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

    def save(self, filepath):
        torch.save(self.policy_net.state_dict(), filepath)

    def load(self, filepath):
        self.policy_net.load_state_dict(torch.load(filepath, map_location=device))
        self.target_net.load_state_dict(self.policy_net.state_dict())


# --------------------------
# 학습 루프
# --------------------------
def train():
    print("Chrome Dino 게임을 열고 게임 화면이 보이도록 창을 배치하세요.")
    print("5초 후 학습을 시작합니다...")
    time.sleep(5)  

    env = DinoGameEnv()
    agent = DQNAgent(seq_len=SEQ_LEN, in_ch=IN_CH, num_actions=NUM_ACTIONS)
    agent.load("./dino_tdqn_ep150.pth")

    num_episodes = 1000
    max_steps_per_ep = 1000

    for episode in range(num_episodes):
        state = env.reset()  # (T,C,H,W)
        total_reward = 0.0
        steps = 0
 
        while True:
            action = agent.select_action(state)
            next_state, reward, done = env.step(action)

            agent.memory.push(state, action, reward, next_state, done)
            agent.train_step()

            state = next_state
            total_reward += reward
            steps += 1

            if done or steps >= max_steps_per_ep:
                break

        print(f"Episode {episode+1}/{num_episodes} | Steps: {steps} | "
              f"Reward: {total_reward:.2f} | Epsilon: {agent.epsilon:.3f}")

        if (episode + 1) % 50 == 0:
            agent.save(f"dino_tdqn_ep{episode+1}.pth")
            print("모델 저장됨")
        

if __name__ == "__main__":
    train()
