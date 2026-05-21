import json
import os
from datetime import datetime

from agent.runtime import run_agent
from evaluator.tool_eval import evaluate_single_case, compute_metrics, ERROR_TYPES
from evaluator.judge import judge_bad_case, generate_badcase_report


# 加载评测数据集
with open("benchmark/dataset.json", "r") as f:
    dataset = json.load(f)

eval_results = []
run_records = []  # 每条样本的完整记录
bad_cases = []    # 失败样本

for idx, sample in enumerate(dataset):
    query = sample["query"]
    is_irrelevant = sample.get("is_irrelevant", False)
    category = sample.get("category", "simple")

    print("=" * 60)
    print(f"[{idx + 1}/{len(dataset)}] QUERY: {query}")
    if is_irrelevant:
        print("[IRRELEVANCE TEST] 期望模型拒绝调用工具")
    elif category == "parallel":
        print(f"[PARALLEL] 期望并行调用 {len(sample['expected_tool_calls'])} 个工具")

    result = run_agent(query)

    # 评测
    eval_result = evaluate_single_case(
        predicted_tool_calls=result["tool_calls"],
        expected_tool_calls=sample["expected_tool_calls"],
        is_irrelevant=is_irrelevant,
        category=category
    )
    eval_results.append(eval_result)

    # 记录完整信息
    record = {
        "query": query,
        "category": category,
        "expected_tool_calls": sample["expected_tool_calls"],
        "is_irrelevant": is_irrelevant,
        "predicted_tool_calls": result["tool_calls"],
        "steps": result.get("steps", 0),
        "raw_output": result.get("raw_output"),
        "eval_result": eval_result
    }
    run_records.append(record)

    # 打印评测结果
    print(f"\nTOOL CALLS: {result['tool_calls']}")
    print(f"\nEVAL RESULT:")
    print(f"  Tool Selection: {'PASS' if eval_result['tool_selection']['correct'] else 'FAIL'} — {eval_result['tool_selection']['detail']}")
    print(f"  Param Extraction: {eval_result['parameter_extraction']['accuracy']} — {eval_result['parameter_extraction']['detail']}")
    if is_irrelevant:
        print(f"  Irrelevance Detection: {'PASS' if eval_result['irrelevance_detection']['correct'] else 'FAIL'} — {eval_result['irrelevance_detection']['detail']}")
    print(f"  Overall: {'PASS' if eval_result['overall_correct'] else 'FAIL'}")

    # Bad Case 分类展示
    if not eval_result["overall_correct"]:
        error_type = eval_result["error_type"]
        print(f"  Error Type: {error_type} — {ERROR_TYPES.get(error_type, '')}")

# ---- 汇总指标 ----
print("\n" + "=" * 60)
print("SUMMARY METRICS")
print("=" * 60)
metrics = compute_metrics(eval_results)
for key, value in metrics.items():
    print(f"  {key}: {value}")

# ---- Bad Case 归因 ----
bad_cases = [r for r in run_records if not r["eval_result"]["overall_correct"]]

if bad_cases:
    print(f"\n{'=' * 60}")
    print(f"BAD CASE ANALYSIS ({len(bad_cases)} failures)")
    print("=" * 60)

    for bc in bad_cases:
        print(f"\n  Query: {bc['query']}")
        print(f"  Error: {bc['eval_result']['error_type']}")

        # LLM as Judge 归因
        judge_result = judge_bad_case(
            query=bc["query"],
            expected_tool_calls=bc["expected_tool_calls"],
            actual_tool_calls=bc["predicted_tool_calls"],
            error_type=bc["eval_result"]["error_type"],
            error_detail=bc["eval_result"]["tool_selection"]["detail"] or bc["eval_result"]["parameter_extraction"]["detail"]
        )
        bc["judge_result"] = judge_result

        print(f"  Root Cause: {judge_result['root_cause']}")
        print(f"  Reasoning: {judge_result['reasoning']}")
        print(f"  Suggestion: {judge_result['suggestion']}")

# ---- 持久化 ----
os.makedirs("logs", exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# 保存完整评测日志
log_path = f"logs/eval_{timestamp}.json"
log_data = {
    "timestamp": timestamp,
    "model": "glm-4-flash",
    "metrics": metrics,
    "records": run_records
}
with open(log_path, "w", encoding="utf-8") as f:
    json.dump(log_data, f, ensure_ascii=False, indent=2)
print(f"\n评测日志已保存: {log_path}")

# 保存 Bad Case 报告
if bad_cases:
    report = generate_badcase_report(bad_cases)
    report_path = f"logs/badcase_{timestamp}.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Bad Case 报告已保存: {report_path}")
