"""
LLM as Judge：对 Bad Case 做语义归因（对齐 τ-bench / AWS 实践）

归因维度：
- model_reasoning: 模型推理能力不足（理解错意图、逻辑错误）
- prompt_issue: Prompt 引导不够（描述不清、缺少边界说明）
- data_issue: 数据集问题（标注有误、歧义 query）
- tool_schema_issue: 工具 schema 定义问题（描述模糊、参数类型不合理）
"""

import json
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("ZHIPU_API_KEY"),
    base_url="https://open.bigmodel.cn/api/paas/v4"
)

JUDGE_PROMPT = """You are an expert evaluator for LLM Function Calling systems.

Given a failed test case, analyze the ROOT CAUSE of the failure and classify it into exactly ONE of these categories:

1. **model_reasoning** — The model failed to understand the user's intent or made a logical error, despite having correct tools and clear instructions.
2. **prompt_issue** — The system prompt or tool descriptions are unclear, incomplete, or misleading, causing the model to fail.
3. **data_issue** — The test data itself is ambiguous, incorrectly labeled, or has conflicting expectations.
4. **tool_schema_issue** — The tool schema definition is problematic (vague description, missing required field, wrong type), making it hard for any model to call correctly.

Respond with ONLY a JSON object with keys: root_cause, reasoning, suggestion.

---
Failed Test Case:

Query: {query}
Expected Tool Calls: {expected}
Actual Tool Calls: {actual}
Error Type: {error_type}
Error Detail: {error_detail}
"""


def judge_bad_case(query, expected_tool_calls, actual_tool_calls, error_type, error_detail):
    """
    对单条 Bad Case 做语义归因

    Args:
        query: 用户 query
        expected_tool_calls: 期望工具调用
        actual_tool_calls: 实际工具调用
        error_type: 自动分类的错误类型
        error_detail: 错误详情

    Returns:
        dict: 归因结果 {"root_cause", "reasoning", "suggestion"}
    """
    prompt = JUDGE_PROMPT.format(
        query=query,
        expected=json.dumps(expected_tool_calls, ensure_ascii=False),
        actual=json.dumps(actual_tool_calls, ensure_ascii=False),
        error_type=error_type,
        error_detail=error_detail
    )

    response = client.chat.completions.create(
        model="glm-4-flash",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1
    )

    output = response.choices[0].message.content.strip()

    # 去除可能的 markdown 代码块
    if output.startswith("```"):
        output = output.split("\n", 1)[1]
        output = output.rsplit("```", 1)[0]

    try:
        return json.loads(output)
    except json.JSONDecodeError:
        return {
            "root_cause": "unknown",
            "reasoning": f"Judge output parse failed: {output[:200]}",
            "suggestion": ""
        }


def generate_badcase_report(bad_cases):
    """
    生成 Bad Case 报告

    Args:
        bad_cases: 列表，每项包含 query, expected, actual, eval_result, judge_result

    Returns:
        dict: Bad Case 报告
    """
    if not bad_cases:
        return {"total_bad_cases": 0, "summary": "All cases passed!"}

    # 归因分布
    root_cause_dist = {}
    for bc in bad_cases:
        rc = bc.get("judge_result", {}).get("root_cause", "unknown")
        root_cause_dist[rc] = root_cause_dist.get(rc, 0) + 1

    # 按错误类型分组
    error_type_dist = {}
    for bc in bad_cases:
        et = bc["eval_result"].get("error_type", "unknown")
        error_type_dist[et] = error_type_dist.get(et, 0) + 1

    report = {
        "total_bad_cases": len(bad_cases),
        "error_type_distribution": error_type_dist,
        "root_cause_distribution": root_cause_dist,
        "details": bad_cases
    }

    return report
