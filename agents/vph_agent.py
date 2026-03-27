import json
import time
import math
import random
import requests
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Tuple

try:
    import pybullet as p
    import pybullet_data
    PYBULLET_AVAILABLE = True
except ImportError:
    PYBULLET_AVAILABLE = False

# ─────────────────────────────────────────────
# 1. 데이터 구조 및 설정 (main.py 호환용)
# ─────────────────────────────────────────────

# ─────────────────────────────────────────────
# 1. 데이터 구조 및 설정
# ─────────────────────────────────────────────
@dataclass
class AgentState:
    agent_id: str
    position: list = field(default_factory=lambda: [0.0, 0.0, 0.0])

@dataclass
class MissionConfig:
    task_type: str
    target_pos: list
    target_object: str

# ─────────────────────────────────────────────
# 2. 물리 환경 클래스 (구체 2개, 상자 1개, 마커 추가)
# ─────────────────────────────────────────────
class PhysicalEnvironment:
    def __init__(self, gui: bool = False, gravity: float = -9.81):
        self.gui = gui
        self.gravity = gravity
        self.physics_client = None
        self.agents = {}
        self._sim_mode = not PYBULLET_AVAILABLE

    def initialize(self):
        if self._sim_mode: return self
        mode = p.GUI if self.gui else p.DIRECT
        self.physics_client = p.connect(mode)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, self.gravity)
        p.loadURDF("plane.urdf")
        
        # [시각적 요소] 시작점과 목표점 텍스트 표시
        p.addUserDebugText("START", [1.0, 0.0, 0.5], textColorRGB=[1, 1, 0], textSize=2.0)
        p.addUserDebugText("GOAL", [4.0, 0.0, 0.5], textColorRGB=[0, 1, 0], textSize=2.0)
        # 목표 지점 바닥에 X자 표시
        p.addUserDebugLine([3.8, -0.2, 0.01], [4.2, 0.2, 0.01], [0, 1, 0], 3)
        p.addUserDebugLine([3.8, 0.2, 0.01], [4.2, -0.2, 0.01], [0, 1, 0], 3)

        # [협동 대상] 밀어야 할 무거운 상자 생성
        box_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.2, 0.2, 0.2], rgbaColor=[0.6, 0.4, 0.2, 1])
        box_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.2, 0.2, 0.2])
        self.box_id = p.createMultiBody(baseMass=5.0, baseCollisionShapeIndex=box_col, baseVisualShapeIndex=box_vis, basePosition=[1.0, 0.0, 0.2])
        p.changeDynamics(self.box_id, -1, lateralFriction=0.2) # 적당한 마찰력

        # [에이전트] 파란색(001), 빨간색(002) 구체 딱 2개만 생성
        colors = [[0.2, 0.5, 1.0, 1], [1.0, 0.3, 0.3, 1]]
        for i in range(1, 3):
            aid = f"VPH_{i:03d}"
            vis_id = p.createVisualShape(p.GEOM_SPHERE, radius=0.15, rgbaColor=colors[i-1])
            col_id = p.createCollisionShape(p.GEOM_SPHERE, radius=0.15)
            # 상자 바로 뒤에 나란히 배치
            body_id = p.createMultiBody(baseMass=2.0, baseCollisionShapeIndex=col_id, baseVisualShapeIndex=vis_id, basePosition=[0.0, -0.5 + i*0.3, 0.15])
            self.agents[aid] = {"id": body_id}
            
        return self

    def close(self):
        if self.physics_client is not None:
            p.disconnect(self.physics_client)

# ─────────────────────────────────────────────
# 3. AI 의도 인식 엔진 (Ollama 연동)
# ─────────────────────────────────────────────

# ─────────────────────────────────────────────
# 3. AI 의도 인식 엔진 (Ollama 다중 모델 연동)
# ─────────────────────────────────────────────
class IntentRecognitionEngine:
    # 🧠 [수정됨] 기본 모델을 설정하되, 외부에서 바꿀 수 있도록 model_name 매개변수 추가
    def __init__(self, agent_id: str, model_name: str = "qwen2:1.5b"):
        self.agent_id = agent_id
        self.model_name = model_name 
        self.url = "http://localhost:11434/api/generate"

    def query(self, state_desc: str):
        prompt = f"당신은 피지컬 AI {self.agent_id}입니다. 상황: {state_desc}. x,y축 힘(-1~1)을 JSON으로 결정하세요: {{\"x_force\": 0.5, \"y_force\": 0.2, \"reason\": \"이유\"}}"
        try:
            # 🧠 [수정됨] 하드코딩된 모델명 대신 self.model_name 사용
            resp = requests.post(self.url, json={"model": self.model_name, "prompt": prompt, "stream": False, "format": "json"}, timeout=3)
            return json.loads(resp.json()['response'])
        except:
            return {"x_force": 0.0, "y_force": 0.0, "reason": f"[{self.model_name}] 연결 오류"}
# ─────────────────────────────────────────────
# 4. 가상 피지컬 휴먼 에이전트 (핵심 로직)
# ─────────────────────────────────────────────

class VirtualPhysicalHuman:
    def __init__(self, agent_id: str, env: PhysicalEnvironment, data_dir: str = "./data"):
        self.agent_id = agent_id
        self.env = env
        self.body_id = env.agents[agent_id]['id']
        self.intent_engine = IntentRecognitionEngine(agent_id)
        self.mission_log = []

    def execute_mission(self, mission: MissionConfig) -> dict:
        print(f"  → [{self.agent_id}] 물리 미션 실행 중: {mission.task_type}")
        last_dist = 999
        success = False
        
        # 👈 [핵심] 실제 물리 루프가 돌아가야 로봇이 움직입니다.
        for step in range(100):
            p.stepSimulation()
            
            if step % 20 == 0:
                pos, _ = p.getBasePositionAndOrientation(self.body_id)
                dist = np.linalg.norm(np.array(pos[:2]) - np.array(mission.target_pos[:2]))
                feedback = "접근 중" if dist < last_dist else "멀어짐(방향수정)"
                last_dist = dist

                # AI에게 의도(힘) 물어보기
                state = f"현재위치:{pos[:2]}, 목표:{mission.target_pos[:2]}, 피드백:{feedback}"
                decision = self.intent_engine.query(state)
                
                # [실제 힘 가하기]
                fx, fy = decision.get('x_force', 0), decision.get('y_force', 0)
                p.applyExternalForce(self.body_id, -1, [fx*500, fy*500, 0], pos, p.WORLD_FRAME)

                if dist < 0.3: success = True; break
            time.sleep(1/240.)

        res = {"success": success, "agent_id": self.agent_id}
        self.mission_log.append(res)
        return res

    def export_lora_weights(self):
        s_rate = sum(1 for m in self.mission_log if m["success"]) / max(len(self.mission_log), 1)
        return {"agent_id": self.agent_id, "success_rate": s_rate, "delta_weights": {"rank": 16}}