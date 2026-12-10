"""Report development comparisons without treating pending trials as failures."""
import json
from pathlib import Path


def write_comparison(root):
    variants = [
        ("초기 GR00T", "development_results_v149.json", None),
        ("Qwen 교차 판독", "staged_evaluation_results_v148.json", "evaluation_consistency_v148"),
        ("기록 호환 설정", "staged_evaluation_results_v150.json", "evaluation_recorded_profile_v150"),
    ]
    output = []
    for name, filename, folder in variants:
        path = root / filename
        if not path.exists():
            output.append({"name": name, "completed": 0, "planned": 4, "successes": None})
            continue
        value = json.loads(path.read_text())
        rows = value["rows"] if isinstance(value, dict) else value
        details = []
        for index, row in enumerate(rows, 1):
            correct = row.get("initial_barcode_correct")
            predicted = row.get("initial_barcode_prediction")
            log = row.get("log")
            ready_states = row.get("ready_states", [])
            initial_targets = None
            if folder:
                log = root / folder / f"trial_{index:02d}_seed_{row['seed']}/eval.log"
                records = [json.loads(line.split("[flip-policy-staged] ", 1)[1])
                           for line in log.read_text(errors="replace").splitlines()
                           if "[flip-policy-staged] {" in line]
                plans = [r["vlm_event"]["response"] for r in records
                         if (r.get("vlm_event") or {}).get("event") == "plan_staged_approach"]
                predicted = plans[0]["barcode_status"] if plans else None
                correct = predicted == ("side_visible" if row["mode"] == "side" else "down_hidden")
                initial_targets = plans[0].get("targets") if plans else None
                ready_states = list(dict.fromkeys(
                    "".join(str(int(r["memory"]["ready"][a])) for a in ("north", "south"))
                    for r in records if "ready" in r.get("memory", {})))
            details.append({"seed": row["seed"], "mode": row["mode"], "yaw_deg": row["yaw_deg"],
                            "result": row["result"], "barcode_prediction": predicted,
                            "barcode_correct": correct, "milestones": row["milestones"],
                            "error": row.get("error", ""), "reason": row.get("reason"),
                            "external_timeout_stop": row.get("external_timeout_stop", False),
                            "completion_approved": row.get("completion_approved", False),
                            "logged_ready_states": ready_states, "initial_vlm_targets": initial_targets,
                            "log": str(log) if log else None})
        stage_counts = {
            event: sum(any(m["event"] == event for m in r["milestones"]) for r in rows)
            for event in ("bilateral_contact", "lift", "align", "reveal_turn", "final_flip",
                          "land_and_separate", "button")
        }
        output.append({"name": name, "completed": len(rows), "planned": 4,
                       "successes": sum(r["result"] == "success" for r in rows),
                       "initial_barcode_correct": sum(r["barcode_correct"] for r in details),
                       "success_rate": sum(r["result"] == "success" for r in rows) / 4 if len(rows) == 4 else None,
                       "stage_counts_over_completed_trials": stage_counts, "rows": details})
    report = {"scope": "development comparison; these cases informed changes and are not independent heldout trials",
              "new_physical_training_episodes": 1, "warmstart_legacy_episodes": 50,
              "steps_per_agent": 500,
              "metric_note": "Barcode accuracy scores only the initial side/down/up class, not target-face correctness. READY states are model signals, not proof of physical contact.",
              "budget_note": "Contact budget amended to 1500 steps. Recorded profile expands overall budget to 16000 steps; it changes camera and IK together.",
              "variants": output}
    (root / "comparison_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    lines = ["# GR00T 개발 비교\n", "기존50개 학습 체크포인트에 새 물리 side 시연1개를 양팔 각각500step 추가 학습했습니다.\n",
             "| 설정 | 평가 완료 | 전체 성공 | 초기 바코드 판독 정답 |",
             "|---|---:|---:|---:|"]
    for variant in output:
        count = variant["completed"]
        lines.append(f"| {variant['name']} | {count}/4 | {variant['successes'] if count else '대기'}/{count or '—'} | {variant.get('initial_barcode_correct', '—')}/{count or '—'} |")
    lines += ["", "진행 중인 설정의 성공률은 확정하지 않습니다. 이4조건은 수정에 사용한 개발 사례입니다.",
              "바코드 지표는 초기 방향(side/down/up) 분류만 평가하며, L면 배정이나 완료 판정 정확도를 뜻하지 않습니다.",
              "READY는 모델의 준비 신호입니다. 양팔 READY=11이어도 실제 양측 접촉이 성립하지 않을 수 있습니다.",
              "접근 제한은1500step입니다. 기록 호환 설정은 영상과 IK를 함께 바꾸고 전체 상한을16000step으로 늘렸으므로 단일 요소 ablation이 아닙니다.",
              "초기 평가의 down−160°는 외부 중단 후 원본 로그의 READY 전 접촉 위반도 별도로 보존했습니다."]
    for variant in output:
        if variant["name"] != "기록 호환 설정" or not variant["completed"]:
            continue
        lines += ["", "## 기록 호환 설정의 완료된 조건", "",
                  "| 조건 | 결과 | 기록된 READY 순서 | 종료 원인 |",
                  "|---|---|---|---|"]
        approval_notes = []
        for row in variant["rows"]:
            error = row["error"].replace("RuntimeError: ", "")
            ready = "→".join(row["logged_ready_states"]) or "미기록"
            lines.append(f"| {row['mode']} {row['yaw_deg']}° / {row['seed']} | {row['result']} | {ready} | {error or '오류 메시지 없음'} |")
            if row["completion_approved"] and not any(m["event"] == "final_flip" for m in row["milestones"]):
                approval_notes.append(f"seed {row['seed']}: 최종 flip 단계 기록 없이 VLM이 완료를 승인했습니다. 전체 성공으로 인정하지 않습니다.")
        if approval_notes:
            lines += ["", *approval_notes]
    (root / "COMPARISON_KO.md").write_text("\n".join(lines) + "\n")
    return report


if __name__ == "__main__":
    root = Path(__file__).resolve().parent / "artifacts/physical_staged50/groot_pilot_v146"
    print(json.dumps(write_comparison(root), ensure_ascii=False, indent=2))
