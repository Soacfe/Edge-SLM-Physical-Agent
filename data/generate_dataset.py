"""
협동 로그 데이터셋 생성기
Affordance, Failure_Reason, Constraint 기반 물리적 의도 포함 1000건 JSON 생성
"""

import json
import random
import uuid
from datetime import datetime, timedelta
from pathlib import Path

# ─────────────────────────────────────────────
# 물리적 데이터 풀
# ─────────────────────────────────────────────

AFFORDANCES = [
    {"object": "door_handle", "action": "grip_and_pull", "description": "손잡이를 잡고 당겨야 함", "grip_type": "pinch"},
    {"object": "heavy_box",   "action": "two_hand_lift",  "description": "양손으로 들어 올려야 함", "grip_type": "power"},
    {"object": "fragile_glass","action": "gentle_grasp",  "description": "약한 힘으로 감싸쥐어야 함", "grip_type": "precision"},
    {"object": "lever",        "action": "push_down",     "description": "수직 하향력으로 눌러야 함", "grip_type": "power"},
    {"object": "small_button", "action": "single_finger_press","description": "단일 손가락으로 가압", "grip_type": "precision"},
    {"object": "rope",         "action": "pull_tension",  "description": "장력을 유지하며 당겨야 함", "grip_type": "power"},
    {"object": "screwdriver",  "action": "rotate_clockwise","description": "시계 방향으로 회전 토크 적용", "grip_type": "precision"},
    {"object": "tray",         "action": "flat_carry",    "description": "수평 유지하며 운반", "grip_type": "power"},
    {"object": "keyboard",     "action": "light_tap",     "description": "가벼운 충격으로 타이핑", "grip_type": "precision"},
    {"object": "valve",        "action": "twist_open",    "description": "반시계 방향으로 비틀어 열기", "grip_type": "power"},
]

FAILURE_REASONS = [
    {"code": "FR001", "category": "friction",    "description": "마찰력 부족으로 미끄러짐",          "sensor": "force_sensor", "value_range": [0.1, 0.3]},
    {"code": "FR002", "category": "collision",   "description": "충돌 위험 감지로 멈춤",            "sensor": "proximity_sensor", "value_range": [0.0, 0.05]},
    {"code": "FR003", "category": "torque",      "description": "최대 토크 초과로 모터 정지",        "sensor": "torque_sensor", "value_range": [5.1, 8.0]},
    {"code": "FR004", "category": "balance",     "description": "무게 중심 이탈로 낙하",            "sensor": "imu_sensor", "value_range": [15.0, 45.0]},
    {"code": "FR005", "category": "visibility",  "description": "시야 가림으로 목표 인식 실패",      "sensor": "camera", "value_range": [0.0, 0.2]},
    {"code": "FR006", "category": "timeout",     "description": "제한 시간 초과로 미션 중단",        "sensor": "timer", "value_range": [30.0, 60.0]},
    {"code": "FR007", "category": "grip_slip",   "description": "그립 압력 불균형으로 물체 이탈",   "sensor": "pressure_sensor", "value_range": [0.05, 0.2]},
    {"code": "FR008", "category": "path_block",  "description": "경로 장애물 회피 실패",            "sensor": "lidar", "value_range": [0.0, 0.1]},
    {"code": "FR009", "category": "power",       "description": "배터리 부족으로 동작 중단",         "sensor": "battery_monitor", "value_range": [0.0, 15.0]},
    {"code": "FR010", "category": "coordination","description": "협동 에이전트 동기화 오류",         "sensor": "sync_signal", "value_range": [0.0, 0.5]},
]

CONSTRAINTS = [
    {"type": "torque",       "unit": "Nm",  "max": 5.0,  "description": "최대 가용 토크 5Nm 이하"},
    {"type": "force",        "unit": "N",   "max": 20.0, "description": "최대 그립력 20N 이하"},
    {"type": "velocity",     "unit": "m/s", "max": 0.5,  "description": "이동 속도 0.5m/s 이하"},
    {"type": "acceleration", "unit": "m/s2","max": 1.2,  "description": "가속도 1.2m/s² 이하"},
    {"type": "payload",      "unit": "kg",  "max": 3.0,  "description": "최대 적재 중량 3kg"},
    {"type": "reach",        "unit": "m",   "max": 0.8,  "description": "팔 뻗기 최대 거리 0.8m"},
    {"type": "angle",        "unit": "deg", "max": 120.0,"description": "관절 최대 각도 120도"},
    {"type": "pressure",     "unit": "kPa", "max": 50.0, "description": "최대 접촉 압력 50kPa"},
    {"type": "temperature",  "unit": "C",   "max": 45.0, "description": "동작 환경 온도 45°C 이하"},
    {"type": "noise",        "unit": "dB",  "max": 60.0, "description": "진동 소음 60dB 이하"},
]

MISSIONS = [
    "open_door", "carry_object", "assemble_part", "press_button",
    "rotate_valve", "pick_place", "handover", "inspect_surface",
    "push_cart", "tighten_screw"
]

AGENT_IDS = [f"VPH_{i:03d}" for i in range(1, 6)]  # 5개 가상 피지컬 휴먼

ENVIRONMENTS = ["warehouse_A", "lab_B", "corridor_C", "assembly_line_D", "outdoor_E"]

# ─────────────────────────────────────────────
# 레코드 생성 함수
# ─────────────────────────────────────────────

def generate_record(idx: int, base_time: datetime) -> dict:
    agent_id   = random.choice(AGENT_IDS)
    mission    = random.choice(MISSIONS)
    env        = random.choice(ENVIRONMENTS)
    affordance = random.choice(AFFORDANCES)
    constraint = random.choice(CONSTRAINTS)
    success    = random.random() > 0.35  # 65% 성공률

    timestamp  = base_time + timedelta(seconds=idx * random.uniform(30, 120))

    record = {
        "record_id":   str(uuid.uuid4()),
        "index":       idx,
        "timestamp":   timestamp.isoformat(),
        "agent_id":    agent_id,
        "environment": env,
        "mission": {
            "id":      f"MSN_{idx:04d}",
            "type":    mission,
            "success": success,
            "duration_sec": round(random.uniform(3.0, 45.0), 2),
        },
        "affordance": {
            "object":      affordance["object"],
            "action":      affordance["action"],
            "description": affordance["description"],
            "grip_type":   affordance["grip_type"],
            "estimated_force_N": round(random.uniform(1.0, 18.0), 2),
        },
        "constraint": {
            "type":        constraint["type"],
            "unit":        constraint["unit"],
            "max_value":   constraint["max"],
            "actual_value": round(
                random.uniform(constraint["max"] * 0.4, constraint["max"] * (1.3 if not success else 0.9)),
                3
            ),
            "description": constraint["description"],
            "violated":    not success and random.random() > 0.4,
        },
        "sensor_readings": {
            "force_N":      round(random.uniform(0.5, 22.0), 3),
            "torque_Nm":    round(random.uniform(0.1, 7.0), 3),
            "velocity_mps": round(random.uniform(0.0, 0.8), 3),
            "friction_coef":round(random.uniform(0.1, 0.8), 3),
            "proximity_m":  round(random.uniform(0.01, 2.0), 3),
        },
        "intent": {
            "predicted_next_action": random.choice([a["action"] for a in AFFORDANCES]),
            "confidence": round(random.uniform(0.5, 0.99), 3),
            "context_window": random.randint(3, 10),
        },
        "lora_metadata": {
            "adapter_version": f"v{random.randint(1, 5)}.{random.randint(0, 9)}",
            "local_steps":     random.randint(10, 200),
            "loss":            round(random.uniform(0.05, 1.2), 4),
        },
    }

    # 실패 시 failure_reason 추가
    if not success:
        fr = random.choice(FAILURE_REASONS)
        record["failure_reason"] = {
            "code":        fr["code"],
            "category":    fr["category"],
            "description": fr["description"],
            "sensor":      fr["sensor"],
            "measured_value": round(random.uniform(*fr["value_range"]), 4),
            "self_evolution_note": (
                f"[자기진화] {fr['description']} 원인 분석 완료. "
                f"다음 미션에서 {fr['category']} 파라미터 조정 필요."
            ),
        }
    else:
        record["failure_reason"] = None
        record["success_guide"] = (
            f"{affordance['action']} 수행 시 {constraint['type']} "
            f"{constraint['max']} {constraint['unit']} 이내 유지 → 성공 패턴 기록"
        )

    return record


# ─────────────────────────────────────────────
# 메인 생성 루프
# ─────────────────────────────────────────────

def generate_dataset(n: int = 1000, output_dir: str = ".") -> str:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    base_time = datetime(2025, 1, 1, 9, 0, 0)
    records   = [generate_record(i + 1, base_time) for i in range(n)]

    output_path = Path(output_dir) / "cooperative_log_dataset.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"total": n, "generated_at": datetime.now().isoformat(), "records": records},
                  f, ensure_ascii=False, indent=2)

    # 에이전트별 분리 저장 (연합 학습용)
    for agent_id in AGENT_IDS:
        agent_records = [r for r in records if r["agent_id"] == agent_id]
        agent_path = Path(output_dir) / f"agent_{agent_id}.json"
        with open(agent_path, "w", encoding="utf-8") as f:
            json.dump({"agent_id": agent_id, "total": len(agent_records), "records": agent_records},
                      f, ensure_ascii=False, indent=2)
        print(f"  → {agent_id}: {len(agent_records)}건 저장")

    print(f"\n✅ 전체 {n}건 데이터셋 생성 완료: {output_path}")
    return str(output_path)


if __name__ == "__main__":
    generate_dataset(n=1000, output_dir=".")
