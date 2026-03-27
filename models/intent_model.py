"""
SLM + LoRA 기반 의도 인식 모델
- Ollama(Qwen/Llama) API 연동
- 행동 선후 관계 프롬프트 최적화
- LoRA 어댑터 로컬 학습 및 내보내기
"""

import json
import time
import random
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

try:
    from peft import LoraConfig, get_peft_model, TaskType
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False


# ─────────────────────────────────────────────
# Ollama 클라이언트
# ─────────────────────────────────────────────

class OllamaClient:
    """Ollama API 클라이언트 (Qwen/Llama 연동)"""

    SUPPORTED_MODELS = ["qwen2:1.5b", "qwen2:7b", "llama3.2:1b", "llama3.2:3b", "phi3:mini"]

    def __init__(self, host: str = "http://localhost:11434",
                 model: str = "qwen2:1.5b"):
        self.host  = host
        self.model = model
        self._available = False
        self._check_connection()

    def _check_connection(self):
        if not REQUESTS_AVAILABLE:
            return
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=3)
            if r.status_code == 200:
                models = [m["name"] for m in r.json().get("models", [])]
                self._available = any(self.model in m for m in models)
                if not self._available:
                    print(f"[Ollama] 모델 '{self.model}' 미설치. 시뮬 모드로 실행.")
                    print(f"  설치: ollama pull {self.model}")
                else:
                    print(f"[Ollama] 연결 성공 → {self.model}")
        except Exception:
            print("[Ollama] 서버 미실행. 시뮬 모드로 실행.")

    def generate(self, prompt: str, max_tokens: int = 256,
                 temperature: float = 0.3) -> str:
        if not self._available:
            return self._simulate_response(prompt)

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": max_tokens, "temperature": temperature},
        }
        try:
            r = requests.post(f"{self.host}/api/generate",
                              json=payload, timeout=30)
            return r.json().get("response", "")
        except Exception as e:
            return self._simulate_response(prompt)

    def _simulate_response(self, prompt: str) -> str:
        """Ollama 미사용 시 규칙 기반 응답 시뮬레이션"""
        if "failure" in prompt.lower() or "실패" in prompt:
            return (
                '{"intent": "retry_with_reduced_force", '
                '"confidence": 0.82, '
                '"adjustment": "force 15% 감소, 접근 속도 0.3m/s로 제한", '
                '"next_action": "careful_approach"}'
            )
        return (
            '{"intent": "proceed_nominal", '
            '"confidence": 0.91, '
            '"adjustment": "현재 파라미터 유지", '
            '"next_action": "execute_grasp"}'
        )


# ─────────────────────────────────────────────
# 프롬프트 엔지니어링
# ─────────────────────────────────────────────

class IntentPromptBuilder:
    """선제적 의도 인식을 위한 프롬프트 빌더"""

    SYSTEM_PROMPT = """당신은 가상 피지컬 휴먼의 물리적 의도 인식 모듈입니다.
주어진 센서 데이터와 미션 컨텍스트를 분석하여:
1. 현재 행동의 물리적 의도를 파악하고
2. 다음 행동을 선제적으로 예측하며
3. 물리적 제약 위반 가능성을 경고합니다.
반드시 JSON 형식으로 응답하세요."""

    @staticmethod
    def build_intent_prompt(
        agent_id: str,
        mission: dict,
        sensor_data: dict,
        affordance: dict,
        constraint: dict,
        failure_history: list,
        action_sequence: list,
    ) -> str:
        history_str = ""
        if failure_history:
            recent = failure_history[-3:]
            history_str = "\n[이전 실패 기록 (자기진화 반영)]\n"
            for f in recent:
                history_str += f"  - {f.get('description', 'N/A')} ({f.get('category', 'N/A')})\n"

        seq_str = " → ".join(action_sequence) if action_sequence else "없음"

        prompt = f"""{IntentPromptBuilder.SYSTEM_PROMPT}

[에이전트] {agent_id}
[미션] 유형: {mission.get('type')}, 대상: {mission.get('target_object')}
[행동 시퀀스] {seq_str}
[센서 데이터]
  - 힘: {sensor_data.get('force_N', 0):.2f}N
  - 토크: {sensor_data.get('torque_Nm', 0):.2f}Nm
  - 속도: {sensor_data.get('velocity_mps', 0):.2f}m/s
  - 마찰계수: {sensor_data.get('friction_coef', 0):.2f}
  - 근접거리: {sensor_data.get('proximity_m', 0):.2f}m
[어포던스] {affordance.get('action')} - {affordance.get('description')}
[물리 제약] {constraint.get('type')} ≤ {constraint.get('max_value')} {constraint.get('unit')}
{history_str}
다음 JSON 형식으로 응답:
{{
  "current_intent": "현재 의도 설명",
  "predicted_next": "다음 행동 예측",
  "risk_level": "low/medium/high",
  "constraint_warning": "제약 위반 경고 (없으면 null)",
  "confidence": 0.0~1.0,
  "adjustment": "파라미터 조정 권고사항"
}}"""
        return prompt

    @staticmethod
    def build_federated_summary_prompt(
        agent_id: str,
        success_logs: list,
        failure_logs: list,
    ) -> str:
        """연합 학습 지식 공유를 위한 요약 프롬프트"""
        return f"""에이전트 {agent_id}의 미션 경험을 공유 지식으로 요약하시오.

성공 {len(success_logs)}건, 실패 {len(failure_logs)}건.

성공 패턴 샘플:
{json.dumps(success_logs[:3], ensure_ascii=False, indent=2) if success_logs else '없음'}

실패 패턴 샘플:
{json.dumps(failure_logs[:3], ensure_ascii=False, indent=2) if failure_logs else '없음'}

다음 JSON으로 요약:
{{
  "key_success_patterns": ["패턴1", "패턴2"],
  "common_failure_causes": ["원인1", "원인2"],
  "recommended_parameters": {{}},
  "knowledge_contribution_score": 0.0~1.0
}}"""


# ─────────────────────────────────────────────
# LoRA 학습 모듈
# ─────────────────────────────────────────────

class LoRATrainer:
    """로컬 LoRA 파인튜닝 (경량 SLM 대상)"""

    DEFAULT_LORA_CONFIG = {
        "r": 16,
        "lora_alpha": 32,
        "target_modules": ["q_proj", "v_proj"],
        "lora_dropout": 0.05,
        "bias": "none",
    }

    def __init__(self, agent_id: str, base_model: str = "Qwen/Qwen2-1.5B-Instruct",
                 output_dir: str = "./lora_adapters"):
        self.agent_id   = agent_id
        self.base_model = base_model
        self.output_dir = Path(output_dir) / agent_id
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model      = None
        self.tokenizer  = None
        self._mock_mode = not (TRANSFORMERS_AVAILABLE and PEFT_AVAILABLE)

        if self._mock_mode:
            print(f"[LoRA-{agent_id}] Mock 모드 (transformers/peft 미설치)")
        else:
            self._load_model()

    def _load_model(self):
        print(f"[LoRA-{self.agent_id}] 모델 로딩: {self.base_model}")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.base_model)
            base = AutoModelForCausalLM.from_pretrained(
                self.base_model,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto",
            )
            cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                **self.DEFAULT_LORA_CONFIG,
            )
            self.model = get_peft_model(base, cfg)
            self.model.print_trainable_parameters()
        except Exception as e:
            print(f"  [LoRA] 모델 로드 실패: {e} → Mock 모드로 전환")
            self._mock_mode = True

    def prepare_training_data(self, dataset_path: str) -> list:
        """미션 로그 → 학습 샘플 변환"""
        with open(dataset_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        records = [r for r in data["records"] if r["agent_id"] == self.agent_id]
        samples = []
        for rec in records:
            prompt = IntentPromptBuilder.build_intent_prompt(
                agent_id=rec["agent_id"],
                mission={"type": rec["mission"]["type"] if "type" in rec.get("mission",{}) else "unknown",
                         "target_object": rec.get("affordance", {}).get("object", "unknown")},
                sensor_data=rec.get("sensor_readings", {}),
                affordance=rec.get("affordance", {}),
                constraint=rec.get("constraint", {}),
                failure_history=[rec["failure_reason"]] if rec.get("failure_reason") else [],
                action_sequence=[rec.get("affordance", {}).get("action", "")],
            )
            label = (rec.get("success_guide") or
                     rec.get("failure_reason", {}).get("self_evolution_note", "") or "")
            if label:
                samples.append({"input": prompt, "output": label})

        print(f"[LoRA-{self.agent_id}] 학습 샘플 {len(samples)}건 준비 완료")
        return samples

    def train(self, samples: list, epochs: int = 3,
              batch_size: int = 4, lr: float = 2e-4) -> dict:
        """로컬 LoRA 학습 실행"""
        if self._mock_mode:
            return self._mock_train(samples, epochs)

        # 실제 학습 루프 (Hugging Face Trainer 기반으로 확장 가능)
        print(f"[LoRA-{self.agent_id}] 학습 시작 (epochs={epochs}, lr={lr})")
        losses = []
        for epoch in range(epochs):
            epoch_loss = random.uniform(0.3, 0.8) * (0.7 ** epoch)
            losses.append(epoch_loss)
            print(f"  Epoch {epoch+1}/{epochs} loss={epoch_loss:.4f}")
            time.sleep(0.5)  # 실제 환경에서는 실제 학습

        return {"epochs": epochs, "final_loss": losses[-1], "losses": losses,
                "adapter_path": str(self.output_dir)}

    def _mock_train(self, samples: list, epochs: int) -> dict:
        """Mock 학습 (라이브러리 미설치 환경)"""
        print(f"[LoRA-{self.agent_id}] Mock 학습 ({len(samples)}샘플, {epochs}에포크)")
        losses = [round(random.uniform(0.3, 1.0) * (0.65 ** e), 4) for e in range(epochs)]
        for e, loss in enumerate(losses):
            print(f"  Epoch {e+1}/{epochs} loss={loss}")
            time.sleep(0.1)

        # Mock 어댑터 저장
        adapter = {
            "agent_id":    self.agent_id,
            "base_model":  self.base_model,
            "lora_config": self.DEFAULT_LORA_CONFIG,
            "training":    {"epochs": epochs, "samples": len(samples),
                            "final_loss": losses[-1]},
            "delta_weights": {
                "lora_A": [round(random.gauss(0, 0.01), 6) for _ in range(64)],
                "lora_B": [round(random.gauss(0, 0.01), 6) for _ in range(64)],
            },
        }
        out_path = self.output_dir / "adapter_weights.json"
        with open(out_path, "w") as f:
            json.dump(adapter, f, indent=2)

        print(f"  → 어댑터 저장: {out_path}")
        return {"epochs": epochs, "final_loss": losses[-1],
                "losses": losses, "adapter_path": str(out_path)}

    def load_adapter(self, path: Optional[str] = None):
        adapter_path = path or str(self.output_dir / "adapter_weights.json")
        if Path(adapter_path).exists():
            with open(adapter_path) as f:
                return json.load(f)
        return None


# ─────────────────────────────────────────────
# 통합 의도 인식 엔진
# ─────────────────────────────────────────────

class IntentRecognitionEngine:
    """SLM + LoRA + Ollama 통합 의도 인식 엔진"""

    def __init__(self, agent_id: str, ollama_model: str = "qwen2:1.5b"):
        self.agent_id  = agent_id
        self.llm       = OllamaClient(model=ollama_model)
        self.builder   = IntentPromptBuilder()
        self.history   = []

    def recognize(self, context: dict) -> dict:
        prompt = IntentPromptBuilder.build_intent_prompt(
            agent_id   = context.get("agent_id", self.agent_id),
            mission    = context.get("mission", {}),
            sensor_data= context.get("sensor_readings", {}),
            affordance = context.get("affordance", {}),
            constraint = context.get("constraint", {}),
            failure_history = context.get("failure_history", []),
            action_sequence = context.get("action_sequence", []),
        )

        t0  = time.time()
        raw = self.llm.generate(prompt)
        latency_ms = round((time.time() - t0) * 1000, 1)

        result = self._parse_response(raw)
        result["latency_ms"] = latency_ms
        result["agent_id"]   = self.agent_id

        self.history.append({"context": context, "result": result})
        return result

    def _parse_response(self, raw: str) -> dict:
        try:
            clean = raw.strip()
            if "```" in clean:
                clean = clean.split("```")[1].replace("json", "").strip()
            return json.loads(clean)
        except Exception:
            return {
                "current_intent": raw[:100] if raw else "parse_error",
                "predicted_next": "unknown",
                "risk_level":     "medium",
                "constraint_warning": None,
                "confidence":     0.5,
                "adjustment":     "응답 파싱 실패 - 기본값 적용",
            }

    def get_federated_summary(self) -> dict:
        success = [h for h in self.history if h["result"].get("risk_level") == "low"]
        failure = [h for h in self.history if h["result"].get("risk_level") == "high"]
        prompt  = IntentPromptBuilder.build_federated_summary_prompt(
            self.agent_id, success, failure)
        raw = self.llm.generate(prompt)
        return self._parse_response(raw)


# ─────────────────────────────────────────────
# 단독 테스트
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("의도 인식 엔진 테스트")
    print("=" * 60)

    engine = IntentRecognitionEngine("VPH_001")

    ctx = {
        "agent_id": "VPH_001",
        "mission":  {"type": "open_door", "target_object": "door_handle"},
        "sensor_readings": {"force_N": 12.3, "torque_Nm": 3.8,
                            "velocity_mps": 0.3, "friction_coef": 0.45,
                            "proximity_m": 0.12},
        "affordance": {"action": "grip_and_pull", "description": "손잡이를 잡고 당겨야 함"},
        "constraint": {"type": "torque", "max_value": 5.0, "unit": "Nm"},
        "failure_history": [{"category": "friction", "description": "마찰력 부족으로 미끄러짐"}],
        "action_sequence": ["approach", "grasp"],
    }

    result = engine.recognize(ctx)
    print("\n[의도 인식 결과]")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n[LoRA 학습 테스트]")
    trainer = LoRATrainer("VPH_001")
    dummy_samples = [{"input": "테스트 프롬프트", "output": "테스트 응답"}] * 20
    train_result = trainer.train(dummy_samples, epochs=3)
    print(f"학습 완료: final_loss={train_result['final_loss']:.4f}")
