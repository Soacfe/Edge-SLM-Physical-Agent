import pybullet as p
import pybullet_data
import time
import requests
import json
import numpy as np

# --- 1. Ollama 에지 LLM 연동 (피드백 반영형) ---
def query_physical_ai(pos, target_pos, feedback):
    url = "http://localhost:11434/api/generate"
    # AI에게 '물리적 의도'를 결정하게 하며, 이전 결과(피드백)를 통해 지능을 개선하도록 유도함
    prompt = f"""
    [시스템: 피지컬 AI 제어 에이전트]
    - 현재 로봇 위치 (x, y): {pos}
    - 목표 오리 위치 (x, y): {target_pos}
    - 이전 시도 피드백: {feedback}
    
    목표에 도달하기 위해 x축과 y축으로 가할 물리적 힘(-1.0에서 1.0 사이)을 결정하세요.
    반드시 JSON 형식으로만 응답하세요: {{"x_force": 0.5, "y_force": 0.2, "reason": "이유"}}
    """
    try:
        response = requests.post(url, json={
            "model": "qwen2:1.5b", # 설치된 모델명에 맞춰 수정 (예: qwen2.5:3b)
            "prompt": prompt,
            "stream": False,
            "format": "json"
        }, timeout=5)
        return json.loads(response.json()['response'])
    except Exception as e:
        return {"x_force": 0.0, "y_force": 0.0, "reason": f"연결 오류: {e}"}

# --- 2. 물리 환경 설정 ---
p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
p.loadURDF("plane.urdf")

# 에이전트(로봇) 생성
agent = p.loadURDF("sphere2.urdf", [0, 0, 0.5], globalScaling=0.5)
p.changeDynamics(agent, -1, mass=1.0, lateralFriction=0.1) # 마찰력을 낮춰 잘 굴러가게 설정

# 목표물(오리) 생성
target_pos = [4.0, 4.0]
p.loadURDF("duck_vhacd.urdf", [target_pos[0], target_pos[1], 0.5])

# --- 3. 실시간 제어 변수 초기화 ---
last_dist = 999
feedback_text = "미션 시작. 목표인 오리를 향해 이동을 시작하세요."
current_fx, current_fy = 0.0, 0.0 # AI가 결정한 힘의 상태 저장

print("\n" + "="*50)
print(">>> 피지컬 AI '자기-진화' 시뮬레이션 시작")
print(">>> 로봇이 오리에 닿을 때까지 실시간으로 학습하며 이동합니다.")
print("="*50 + "\n")

# --- 4. 메인 시뮬레이션 루프 ---
for step in range(10000): # 충분한 시간 동안 실행
    p.stepSimulation()
    
    # [지능 단계] 60스텝(약 1초)마다 AI가 상황을 판단하고 '의도'를 수정함
    if step % 60 == 0:
        curr_pos, _ = p.getBasePositionAndOrientation(agent)
        # 2D 거리 계산
        curr_dist = np.linalg.norm(np.array(curr_pos[:2]) - np.array(target_pos))
        
        # [자기 진화 피드백] 이전 행동의 결과를 평가하여 LLM에게 전달
        if curr_dist < last_dist:
            feedback_text = f"성공적: 거리가 {curr_dist:.2f}m로 줄었습니다. 이 방향을 유지하세요."
        else:
            feedback_text = f"실패: 거리가 {curr_dist:.2f}m로 정체되거나 멀어졌습니다. 힘의 방향을 바꾸세요."
        last_dist = curr_dist
        
        # LLM에게 새로운 물리적 의도 요청 (Think)
        decision = query_physical_ai(curr_pos[:2], target_pos, feedback_text)
        current_fx = decision.get('x_force', 0.0)
        current_fy = decision.get('y_force', 0.0)
        
        # 터미널 로그 출력 (논문 데이터용)
        print(f"[{step}] AI 판단: {decision['reason']}")
        print(f"      -> 결정된 힘: x={current_fx:.2f}, y={current_fy:.2f} | 거리: {curr_dist:.2f}m")

        # 시각적 가이드라인 생성 (AI의 이동 의도를 빨간 선으로 표시)
        p.addUserDebugLine(curr_pos, [curr_pos[0]+current_fx*2, curr_pos[1]+current_fy*2, curr_pos[2]], [1, 0, 0], lineWidth=2, lifeTime=1)

    # [행동 단계] AI가 결정한 힘을 '매 스텝'마다 지속적으로 가함 (Act)
    # 500배의 증폭값을 주어 마찰을 뚫고 시원하게 움직이게 함
    force_vector = [current_fx * 500, current_fy * 500, 0]
    p.applyExternalForce(agent, -1, force_vector, curr_pos, p.WORLD_FRAME)
    
    # (선택 사항) 더 확실한 움직임을 원할 경우 속도 제어 병행
    # p.resetBaseVelocity(agent, [current_fx*3, current_fy*3, 0]) 

    # 목표 도달 판정
    if last_dist < 0.4:
        print("\n" + "★"*20)
        print("🚩 미션 성공: 오리에 도달했습니다!")
        print("★"*20)
        break

    time.sleep(1./240.) # 실시간 속도 동기화

input("\n👉 시뮬레이션이 종료되었습니다. 창을 끄려면 [Enter]를 누르세요...")
p.disconnect()