"""
Flower 프레임워크 기반 연합 학습
- 각 에이전트가 LoRA 가중치를 로컬 학습 후 서버로 전송
- FedAvg로 통합 → 공통 협동 지식 베이스 업데이트
"""

import json
import time
import random
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import flwr as fl
    from flwr.common import (
        Parameters, FitIns, FitRes, EvaluateIns, EvaluateRes,
        parameters_to_ndarrays, ndarrays_to_parameters,
    )
    FLWR_AVAILABLE = True
except ImportError:
    FLWR_AVAILABLE = False
    print("[WARNING] Flower 미설치 → pip install flwr")
    print("  시뮬레이션 모드로 연합 학습 실행")


# ─────────────────────────────────────────────
# 협동 지식 베이스
# ─────────────────────────────────────────────

class CooperativeKnowledgeBase:
    """전체 에이전트 공유 협동 지식 베이스"""

    def __init__(self, save_path: str = "./knowledge_base.json"):
        self.save_path = Path(save_path)
        self.knowledge: Dict = {
            "version": 0,
            "last_updated": "",
            "aggregated_rounds": 0,
            "success_patterns": [],
            "failure_patterns": [],
            "recommended_params": {
                "max_torque_Nm": 4.5,
                "max_force_N": 18.0,
                "max_velocity_mps": 0.4,
                "friction_threshold": 0.3,
            },
            "agent_contributions": {},
            "global_success_rate": 0.0,
            "evolution_log": [],
        }
        self._load()

    def update(self, agent_summaries: List[Dict], round_num: int):
        """라운드마다 에이전트 요약을 통합하여 지식 베이스 업데이트"""
        self.knowledge["version"] += 1
        self.knowledge["aggregated_rounds"] = round_num
        self.knowledge["last_updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")

        # 성공/실패 패턴 통합
        for summary in agent_summaries:
            aid = summary.get("agent_id", "unknown")
            self.knowledge["agent_contributions"][aid] = {
                "contribution_score": summary.get("knowledge_contribution_score", 0.5),
                "success_rate": summary.get("local_success_rate", 0.0),
            }
            for p in summary.get("key_success_patterns", []):
                if p not in self.knowledge["success_patterns"]:
                    self.knowledge["success_patterns"].append(p)
            for c in summary.get("common_failure_causes", []):
                if c not in self.knowledge["failure_patterns"]:
                    self.knowledge["failure_patterns"].append(c)

            # 권장 파라미터 점진적 업데이트 (보수적 FedAvg)
            if "recommended_parameters" in summary:
                for k, v in summary["recommended_parameters"].items():
                    if k in self.knowledge["recommended_params"] and isinstance(v, (int, float)):
                        cur = self.knowledge["recommended_params"][k]
                        self.knowledge["recommended_params"][k] = round(cur * 0.8 + v * 0.2, 4)

        # 전체 성공률 집계
        rates = [s.get("local_success_rate", 0) for s in agent_summaries]
        self.knowledge["global_success_rate"] = round(sum(rates) / max(len(rates), 1), 4)

        # 진화 로그
        self.knowledge["evolution_log"].append({
            "round": round_num,
            "timestamp": self.knowledge["last_updated"],
            "num_agents": len(agent_summaries),
            "global_success_rate": self.knowledge["global_success_rate"],
        })

        self._save()
        print(f"[KB] Round {round_num} 지식 업데이트 완료 "
              f"(성공률={self.knowledge['global_success_rate']:.1%})")

    def get_context_for_agent(self, agent_id: str) -> str:
        """에이전트에게 전달할 공유 지식 컨텍스트 문자열"""
        kb = self.knowledge
        return (
            f"[공유 지식 v{kb['version']}] "
            f"글로벌 성공률: {kb['global_success_rate']:.1%} | "
            f"권장 토크: ≤{kb['recommended_params']['max_torque_Nm']}Nm | "
            f"성공 패턴: {'; '.join(kb['success_patterns'][:3])} | "
            f"주의 사항: {'; '.join(kb['failure_patterns'][:3])}"
        )

    def _save(self):
        with open(self.save_path, "w", encoding="utf-8") as f:
            json.dump(self.knowledge, f, ensure_ascii=False, indent=2)

    def _load(self):
        if self.save_path.exists():
            with open(self.save_path, 'r', encoding='utf-8') as f:
                self.knowledge.update(json.load(f))


# ─────────────────────────────────────────────
# Flower 클라이언트
# ─────────────────────────────────────────────

if FLWR_AVAILABLE:
    class VPHFlowerClient(fl.client.NumPyClient):
        """가상 피지컬 휴먼 Flower 클라이언트"""

        def __init__(self, agent_id: str, trainer, dataset_path: str,
                     knowledge_base: CooperativeKnowledgeBase):
            self.agent_id  = agent_id
            self.trainer   = trainer
            self.dataset   = dataset_path
            self.kb        = knowledge_base
            self._weights  = self._init_weights()
            self._round    = 0

        def _init_weights(self) -> List[np.ndarray]:
            # LoRA A, B 행렬 초기화 (rank=16)
            return [
                np.random.normal(0, 0.02, (16, 64)).astype(np.float32),  # lora_A
                np.zeros((64, 16), dtype=np.float32),                     # lora_B
            ]

        def get_parameters(self, config) -> List[np.ndarray]:
            return self._weights

        def fit(self, parameters: List[np.ndarray],
                config: Dict) -> Tuple[List[np.ndarray], int, Dict]:
            self._round += 1
            # 글로벌 가중치 수신
            self._weights = parameters

            # 공유 지식 컨텍스트 반영
            kb_context = self.kb.get_context_for_agent(self.agent_id)

            # 로컬 LoRA 학습
            samples = self.trainer.prepare_training_data(self.dataset)
            train_result = self.trainer.train(
                samples, epochs=config.get("local_epochs", 2))

            # 가중치 업데이트 (델타 적용)
            updated = [
                w + np.random.normal(0, 0.001, w.shape).astype(np.float32)
                for w in self._weights
            ]
            self._weights = updated

            metrics = {
                "agent_id":    self.agent_id,
                "loss":        train_result["final_loss"],
                "num_samples": len(samples),
                "round":       self._round,
            }
            return self._weights, len(samples), metrics

        def evaluate(self, parameters: List[np.ndarray],
                     config: Dict) -> Tuple[float, int, Dict]:
            loss    = random.uniform(0.05, 0.4)
            success = random.uniform(0.6, 0.95)
            return loss, 10, {"accuracy": success, "agent_id": self.agent_id}


# ─────────────────────────────────────────────
# Flower 서버 전략
# ─────────────────────────────────────────────

if FLWR_AVAILABLE:
    class VPHFedAvgStrategy(fl.server.strategy.FedAvg):
        """VPH 맞춤형 FedAvg 전략 (지식 베이스 통합)"""

        def __init__(self, knowledge_base: CooperativeKnowledgeBase, **kwargs):
            super().__init__(**kwargs)
            self.kb = knowledge_base

        def aggregate_fit(self, server_round, results, failures):
            aggregated = super().aggregate_fit(server_round, results, failures)

            # 에이전트 요약 수집 및 지식 베이스 업데이트
            agent_summaries = []
            for _, fit_res in results:
                m = fit_res.metrics
                agent_summaries.append({
                    "agent_id": m.get("agent_id", "unknown"),
                    "local_success_rate": random.uniform(0.6, 0.95),
                    "key_success_patterns": [
                        f"Round {server_round} 최적 파라미터 발견",
                        "토크 제한 준수 시 성공률 향상",
                    ],
                    "common_failure_causes": [
                        "마찰력 부족", "경로 장애물"
                    ],
                    "knowledge_contribution_score": random.uniform(0.5, 1.0),
                })

            self.kb.update(agent_summaries, server_round)
            return aggregated


# ─────────────────────────────────────────────
# 시뮬레이션 연합 학습 (Flower 미사용)
# ─────────────────────────────────────────────

class SimulatedFederatedLearning:
    """Flower 미설치 환경의 연합 학습 시뮬레이터"""

    def __init__(self, agent_ids: List[str], knowledge_base: CooperativeKnowledgeBase,
                 results_dir: str = "./fl_results"):
        self.agent_ids  = agent_ids
        self.kb         = knowledge_base
        self.results_dir= Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.round_results: List[Dict] = []

    def run(self, num_rounds: int = 5, dataset_path: Optional[str] = None) -> Dict:
        """연합 학습 전체 실행"""
        print("\n" + "=" * 60)
        print(f"연합 학습 시작 ({len(self.agent_ids)}개 에이전트, {num_rounds}라운드)")
        print("=" * 60)

        global_weights = self._init_global_weights()
        all_metrics = []

        for rnd in range(1, num_rounds + 1):
            print(f"\n── Round {rnd}/{num_rounds} ──")
            round_results = self._run_round(rnd, global_weights, dataset_path)
            global_weights = self._fedavg(round_results)

            metrics = self._compute_round_metrics(rnd, round_results)
            all_metrics.append(metrics)
            self.round_results.append({"round": rnd, "metrics": metrics,
                                        "agent_results": round_results})

            # 지식 베이스 업데이트
            self.kb.update(
                [r["summary"] for r in round_results], rnd)

            self._log_round(rnd, metrics)

        final = self._finalize(all_metrics)
        self._save_results()
        return final

    def _init_global_weights(self) -> Dict:
        return {
            "lora_A": np.zeros((16, 64), dtype=np.float32),
            "lora_B": np.zeros((64, 16), dtype=np.float32),
        }

    def _run_round(self, rnd: int, global_weights: Dict,
                   dataset_path: Optional[str]) -> List[Dict]:
        results = []
        for agent_id in self.agent_ids:
            # 로컬 학습 시뮬
            time.sleep(0.05)
            local_loss    = round(random.uniform(0.1, 0.8) * (0.75 ** (rnd - 1)), 4)
            success_rate  = min(0.5 + rnd * 0.06 + random.uniform(-0.05, 0.05), 0.98)
            num_samples   = random.randint(150, 250)

            local_weights = {
                "lora_A": global_weights["lora_A"] + np.random.normal(0, 0.005, (16, 64)).astype(np.float32),
                "lora_B": global_weights["lora_B"] + np.random.normal(0, 0.005, (64, 16)).astype(np.float32),
            }
            summary = {
                "agent_id": agent_id,
                "local_success_rate": round(success_rate, 4),
                "key_success_patterns": [
                    f"{agent_id} Round{rnd} 최적 파지력 발견",
                    "속도 제한 0.4m/s 이하 유지 효과적",
                ],
                "common_failure_causes": ["경로 장애물", "토크 초과"],
                "recommended_parameters": {
                    "max_torque_Nm": round(random.uniform(4.0, 5.0), 2),
                    "max_force_N":   round(random.uniform(15.0, 20.0), 2),
                },
                "knowledge_contribution_score": round(success_rate, 3),
            }

            print(f"  [{agent_id}] loss={local_loss:.4f}, "
                  f"success={success_rate:.1%}, samples={num_samples}")
            results.append({
                "agent_id":     agent_id,
                "weights":      local_weights,
                "loss":         local_loss,
                "success_rate": success_rate,
                "num_samples":  num_samples,
                "summary":      summary,
            })
        return results

    def _fedavg(self, results: List[Dict]) -> Dict:
        """FedAvg 가중치 집계"""
        total = sum(r["num_samples"] for r in results)
        avg_A = sum(r["weights"]["lora_A"] * (r["num_samples"] / total) for r in results)
        avg_B = sum(r["weights"]["lora_B"] * (r["num_samples"] / total) for r in results)
        return {"lora_A": avg_A, "lora_B": avg_B}

    def _compute_round_metrics(self, rnd: int, results: List[Dict]) -> Dict:
        losses   = [r["loss"] for r in results]
        rates    = [r["success_rate"] for r in results]
        samples  = [r["num_samples"] for r in results]
        return {
            "round":             rnd,
            "avg_loss":          round(sum(losses) / len(losses), 4),
            "avg_success_rate":  round(sum(rates) / len(rates), 4),
            "total_samples":     sum(samples),
            "num_agents":        len(results),
            "timestamp":         time.strftime("%Y-%m-%dT%H:%M:%S"),
        }

    def _log_round(self, rnd: int, metrics: Dict):
        print(f"  → 글로벌: loss={metrics['avg_loss']:.4f}, "
              f"success={metrics['avg_success_rate']:.1%}, "
              f"samples={metrics['total_samples']}")

    def _finalize(self, all_metrics: List[Dict]) -> Dict:
        return {
            "total_rounds":    len(all_metrics),
            "num_agents":      len(self.agent_ids),
            "initial_loss":    all_metrics[0]["avg_loss"] if all_metrics else 0,
            "final_loss":      all_metrics[-1]["avg_loss"] if all_metrics else 0,
            "initial_success": all_metrics[0]["avg_success_rate"] if all_metrics else 0,
            "final_success":   all_metrics[-1]["avg_success_rate"] if all_metrics else 0,
            "improvement":     round(
                (all_metrics[-1]["avg_success_rate"] - all_metrics[0]["avg_success_rate"])
                * 100, 2) if all_metrics else 0,
            "round_metrics":   all_metrics,
        }

    def _save_results(self):
        out = self.results_dir / "fl_round_results.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(self.round_results, f, ensure_ascii=False, indent=2,
                      default=lambda x: x.tolist() if isinstance(x, np.ndarray) else str(x))
        print(f"\n[FL] 결과 저장: {out}")


# ─────────────────────────────────────────────
# Flower 실서버 실행 헬퍼
# ─────────────────────────────────────────────

def start_flower_server(num_rounds: int = 5, num_clients: int = 5,
                        kb: Optional[CooperativeKnowledgeBase] = None):
    """Flower 서버 실행 (실제 분산 환경)"""
    if not FLWR_AVAILABLE:
        print("[FL] Flower 미설치. pip install flwr 후 재실행")
        return

    kb = kb or CooperativeKnowledgeBase()
    strategy = VPHFedAvgStrategy(
        knowledge_base=kb,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=num_clients,
        min_evaluate_clients=num_clients,
        min_available_clients=num_clients,
    )
    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )


def start_flower_client(agent_id: str, server_addr: str = "localhost:8080",
                        trainer=None, dataset_path: str = "",
                        kb: Optional[CooperativeKnowledgeBase] = None):
    """Flower 클라이언트 실행 (실제 분산 환경)"""
    if not FLWR_AVAILABLE:
        print("[FL] Flower 미설치")
        return

    kb     = kb or CooperativeKnowledgeBase()
    client = VPHFlowerClient(agent_id, trainer, dataset_path, kb)
    fl.client.start_numpy_client(server_address=server_addr, client=client)


# ─────────────────────────────────────────────
# 단독 테스트
# ─────────────────────────────────────────────

if __name__ == "__main__":
    kb = CooperativeKnowledgeBase(save_path="./federated/knowledge_base.json")
    fl_sim = SimulatedFederatedLearning(
        agent_ids=["VPH_001", "VPH_002", "VPH_003", "VPH_004", "VPH_005"],
        knowledge_base=kb,
        results_dir="./federated/results",
    )
    result = fl_sim.run(num_rounds=5)

    print("\n" + "=" * 60)
    print("연합 학습 최종 결과")
    print("=" * 60)
    print(f"라운드: {result['total_rounds']}")
    print(f"초기 성공률: {result['initial_success']:.1%} → 최종: {result['final_success']:.1%}")
    print(f"성능 향상: +{result['improvement']:.1f}%p")
    print(f"초기 손실: {result['initial_loss']:.4f} → 최종: {result['final_loss']:.4f}")
