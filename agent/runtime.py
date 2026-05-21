import json
import os

from dotenv import load_dotenv
from openai import OpenAI

from agent.prompts import SYSTEM_PROMPT
from agent.tools import TOOLS, TOOL_SCHEMAS

load_dotenv()

client = OpenAI(
    api_key=os.getenv("ZHIPU_API_KEY"),
    base_url="https://open.bigmodel.cn/api/paas/v4"
)

MAX_STEPS = 5  # Multi-step 最大步数，防止死循环


def _execute_tool_calls(message):
    """解析并执行一轮 tool_calls，返回 tool_calls 列表和 tool_results 列表"""
    tool_calls = []
    tool_results = []

    for tc in message.tool_calls:
        tool_name = tc.function.name
        args = json.loads(tc.function.arguments)

        tool_calls.append({
            "tool": tool_name,
            "args": args
        })

        if tool_name in TOOLS:
            result = TOOLS[tool_name](**args)
        else:
            result = {"error": f"Unknown tool: {tool_name}"}
        tool_results.append(result)

    return tool_calls, tool_results


def run_agent(user_query: str, max_steps: int = MAX_STEPS):
    """
    运行 Agent，支持 Multi-step Function Calling

    流程：
    1. 发送 query 给模型
    2. 如果模型返回 tool_calls → 执行工具 → 将结果回传模型 → 重复
    3. 如果模型不再调用工具 → 返回所有步骤的 tool_calls

    Args:
        user_query: 用户查询
        max_steps: 最大执行步数

    Returns:
        dict: 包含所有步骤的 tool_calls 和 tool_results
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query}
    ]

    all_tool_calls = []
    all_tool_results = []
    steps = 0

    while steps < max_steps:
        response = client.chat.completions.create(
            model="glm-4-flash",
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto"
        )

        message = response.choices[0].message

        # 无工具调用 → Agent 完成
        if not message.tool_calls:
            break

        # 执行当前轮次的 tool_calls（并行调用）
        step_tool_calls, step_tool_results = _execute_tool_calls(message)

        all_tool_calls.extend(step_tool_calls)
        all_tool_results.extend(step_tool_results)
        steps += 1

        # 将 assistant 的 tool_call 消息加入上下文
        messages.append(message)

        # 将每个工具执行结果回传给模型
        for tc, result in zip(message.tool_calls, step_tool_results):
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(result, ensure_ascii=False)
            })

    return {
        "query": user_query,
        "tool_calls": all_tool_calls,
        "tool_results": all_tool_results,
        "steps": steps,
        "raw_output": message.content if not message.tool_calls else None
    }
