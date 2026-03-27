# Edge-SLM + LoRA 연합 학습 기반 가상 피지컬 휴먼
## 선제적 의도 인식 및 자기진화형 협업 지능 연구

---

## 프로젝트 구조

```
vph_project/
├── main.py                         # 메인 파이프라인 실행
├── requirements.txt
│
├── data/
│   └── generate_dataset.py         # 협동 로그 1,000건 JSON 생성
│       └── generated/              # 생성된 데이터셋 (자동 생성)
│           ├── cooperative_log_dataset.json
│           └── agent_VPH_00X.json  # 에이전트별 분리 데이터
│
├── agents/
│   └── vph_agent.py                # PyBullet 물리 환경 + VPH 에이전트
│
├── models/
│   └── intent_model.py             # SLM + LoRA + Ollama 의도 인식
│       └── lora_adapters/          # 로컬 학습 어댑터 저장
│
├── federated/
│   └── fl_core.py                  # Flower 연합 학습 + 지식 베이스
│       ├── results/
│       └── knowledge_base.json     # 공유 지식 베이스
│
└── experiments/
    └── run_experiment.py           # 성능 비교 실험 + CSV/JSON 출력
        └── results/
```

---

## 설치

```bash
# 1. 가상환경 생성
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 2. 의존성 설치
pip install -r requirements.txt

# 3. Ollama 설치 (선택 - 의도 인식용)
# https://ollama.ai 에서 설치 후:
ollama pull qwen2:1.5b
```

---

## 실행

```bash
# 전체 파이프라인 (권장)
python main.py --mode all

# 단계별 실행
python main.py --mode data         # STEP 1: 데이터셋 생성
python main.py --mode train        # STEP 2-3: 미션 실행 + LoRA 학습
python main.py --mode federate     # STEP 4: 연합 학습
python main.py --mode experiment   # STEP 5: 성능 비교
```

---

## 아키텍처

```
┌─────────────────────────────────────────────────┐
│              연합 학습 서버 (Flower)               │
│         FedAvg 집계 + 협동 지식 베이스 업데이트     │
└────────┬────────┬────────┬────────┬─────────────┘
         │ LoRA   │ LoRA   │ LoRA   │ LoRA  (가중치만 전송)
    ┌────▼──┐ ┌───▼──┐ ┌───▼──┐ ┌───▼──┐
    │VPH_001│ │VPH_002│ │VPH_003│ │VPH_004│  ...
    │로컬학습│ │로컬학습│ │로컬학습│ │로컬학습│
    │데이터  │ │데이터  │ │데이터  │ │데이터  │ (로컬 유지)
    └───────┘ └───────┘ └───────┘ └───────┘
         │         │         │         │
    PyBullet 물리 환경 (미션 실행, 센서 데이터 수집)
```

---

## 핵심 컴포넌트

| 컴포넌트 | 파일 | 역할 |
|----------|------|------|
| 데이터 생성기 | `data/generate_dataset.py` | Affordance/Failure/Constraint 로그 1000건 |
| VPH 에이전트 | `agents/vph_agent.py` | PyBullet 환경, 미션 실행, 자기진화 |
| 의도 인식 | `models/intent_model.py` | Ollama + LoRA, 선제적 의도 예측 |
| 연합 학습 | `federated/fl_core.py` | Flower FedAvg, 지식 베이스 관리 |
| 실험 | `experiments/run_experiment.py` | 성능 비교, CSV/JSON 자동 생성 |

---

## 출력 데이터 예시

### 협동 로그 레코드 (JSON)
```json
{
  "record_id": "...",
  "agent_id": "VPH_001",
  "mission": { "type": "open_door", "success": true },
  "affordance": { "object": "door_handle", "action": "grip_and_pull",
                  "description": "손잡이를 잡고 당겨야 함" },
  "constraint": { "type": "torque", "max_value": 5.0, "unit": "Nm",
                  "violated": false },
  "failure_reason": null,
  "success_guide": "grip_and_pull 수행 시 torque 5.0 Nm 이내 유지 → 성공"
}
```

### 성능 비교표
```
방법                     | 성공률   | 레이턴시(ms) | 의도정확도 | 적응속도
Standalone (No LoRA)     |  52.3%  |     85.2   |   57.1%  |  1.840s
Standalone + LoRA        |  67.8%  |     72.4   |   72.3%  |  0.923s
Federated LoRA [제안]    |  84.1%  |     65.7   |   89.2%  |  0.412s
```

---

## 자기진화 메커니즘

각 에이전트는 실패 시 자동으로 원인을 분석하고 다음 미션 프롬프트에 반영합니다:

```
[자기진화] 마찰력 부족으로 미끄러짐 원인 분석 완료.
다음 미션에서 friction 파라미터 조정 필요.
→ 다음 미션: "이전 실패: friction 부족 → friction 파라미터 주의 요망"
```

---

## 논문 기여 포인트

1. **프라이버시 보존 학습**: 물리 행동 데이터는 로컬, LoRA 가중치만 공유
2. **선제적 의도 인식**: 행동 선후 관계 분석으로 다음 행동 사전 예측
3. **자기진화**: 실패 → 분석 → 프롬프트 반영 → 성능 개선 루프
4. **협동 지식 베이스**: 전 에이전트 공유 지식의 점진적 진화
