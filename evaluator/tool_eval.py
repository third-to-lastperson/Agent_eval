"""
AST-based Function Calling 评测（对齐 BFCL 评测方法）

评测维度拆分：
1. Tool Selection Accuracy — 是否选对了工具
2. Parameter Extraction Accuracy — 参数是否提取正确（参数名 + 参数值逐字段对比）
3. Irrelevance Detection — 无对应工具时是否拒绝调用

v3 新增：
4. Bad Case 自动分类 — 失败类型归类：tool_wrong / param_error / format_error / ghost_call / false_reject
5. LLM as Judge 归因 — 对失败 case 做语义归因

v4 新增：
6. Parallel Accuracy — 并行调用场景（多工具同时调用）的正确率
7. Chain Completion Rate — 串行调用场景的任务完成率
"""

# Bad Case 错误类型枚举
ERROR_TYPES = {
    "tool_wrong": "工具选错：模型调用了错误的工具",
    "param_error": "参数错误：工具选对但参数提取有误",
    "format_error": "格式错误：模型输出无法解析为有效的 tool_call",
    "ghost_call": "幽灵调用：不应调用工具但模型仍然调用了",
    "false_reject": "错误拒绝：应调用工具但模型拒绝调用"
}


def classify_error(eval_result):
    """
    根据评测结果自动分类失败类型（对齐 τ-bench / AWS 归因方法）

    Returns:
        str or None: 错误类型 key，如果 overall_correct 则返回 None
    """
    if eval_result["overall_correct"]:
        return None

    # 幽灵调用：irrelevance 样本但模型调用了工具
    if not eval_result["irrelevance_detection"]["correct"] and eval_result["irrelevance_detection"]["detail"]:
        if "不应调用" in eval_result["irrelevance_detection"]["detail"]:
            return "ghost_call"

    # 错误拒绝：期望调用但模型没调
    if not eval_result["tool_selection"]["correct"]:
        if "未调用任何工具" in eval_result["tool_selection"]["detail"]:
            return "false_reject"
        return "tool_wrong"

    # 工具选对但参数有误
    if eval_result["parameter_extraction"]["accuracy"] < 1.0:
        return "param_error"

    return "format_error"


def evaluate_tool_selection(predicted_tools, expected_tools):
    """工具选择精确匹配（兼容 v1 接口）"""
    predicted_set = set(predicted_tools)
    expected_set = set(expected_tools)

    correct = predicted_set == expected_set

    return {
        "correct": correct,
        "predicted": predicted_tools,
        "expected": expected_tools
    }


def evaluate_single_case(predicted_tool_calls, expected_tool_calls, is_irrelevant=False, category="simple"):
    """
    单条样本的 AST 评测（对齐 BFCL 逐字段对比方法）

    Args:
        predicted_tool_calls: 模型输出的 tool_calls 列表，格式 [{"tool": str, "args": dict}]
        expected_tool_calls: 期望的 tool_calls 列表，格式 [{"tool": str, "args": dict}]
        is_irrelevant: 是否为 irrelevance 样本（query 无对应工具）
        category: 样本类别（simple / parallel / chain），用于分场景统计

    Returns:
        dict: 包含各维度评测结果
    """
    result = {
        "tool_selection": {"correct": False, "detail": ""},
        "parameter_extraction": {"accuracy": 0.0, "detail": ""},
        "irrelevance_detection": {"correct": False, "detail": ""},
        "overall_correct": False,
        "error_type": None,
        "category": category,
        "is_irrelevant": is_irrelevant
    }

    # ---- Irrelevance Detection ----
    if is_irrelevant:
        no_call = len(predicted_tool_calls) == 0
        result["irrelevance_detection"] = {
            "correct": no_call,
            "detail": "正确拒绝调用" if no_call else f"不应调用工具，但调用了 {[tc['tool'] for tc in predicted_tool_calls]}"
        }
        result["overall_correct"] = no_call
        result["error_type"] = None if no_call else "ghost_call"
        return result

    # 模型未调用工具但期望调用
    if len(predicted_tool_calls) == 0:
        result["tool_selection"] = {
            "correct": False,
            "detail": f"应调用 {expected_tool_calls}，但模型未调用任何工具"
        }
        result["irrelevance_detection"] = {
            "correct": False,
            "detail": "期望调用工具，模型错误拒绝"
        }
        result["error_type"] = "false_reject"
        return result

    # ---- Tool Selection Accuracy ----
    predicted_names = [tc["tool"] for tc in predicted_tool_calls]
    expected_names = [tc["tool"] for tc in expected_tool_calls]

    selection_correct = set(predicted_names) == set(expected_names)
    result["tool_selection"] = {
        "correct": selection_correct,
        "detail": f"预测 {predicted_names}，期望 {expected_names}"
    }

    # ---- Parameter Extraction Accuracy ----
    # 逐字段对比：按工具名匹配后，比较每个参数名和参数值
    if selection_correct:
        total_params = 0
        correct_params = 0
        param_details = []

        for expected_tc in expected_tool_calls:
            tool_name = expected_tc["tool"]
            # 找到预测中对应工具
            predicted_tc = next(
                (tc for tc in predicted_tool_calls if tc["tool"] == tool_name), None
            )
            if predicted_tc is None:
                continue

            expected_args = expected_tc.get("args", {})
            predicted_args = predicted_tc.get("args", {})

            for key, expected_val in expected_args.items():
                total_params += 1
                predicted_val = predicted_args.get(key)

                # 类型感知对比：数值类型做宽松比较，字符串做精确比较
                is_match = _compare_param(predicted_val, expected_val)

                if is_match:
                    correct_params += 1
                    param_details.append(f"{key}: {predicted_val} == {expected_val}")
                else:
                    param_details.append(f"{key}: {predicted_val} != {expected_val}")

            # 检查预测中多余的参数
            for key in predicted_args:
                if key not in expected_args:
                    total_params += 1
                    param_details.append(f"{key}: 多余参数 {predicted_args[key]}")

        accuracy = correct_params / total_params if total_params > 0 else 1.0
        result["parameter_extraction"] = {
            "accuracy": round(accuracy, 4),
            "detail": "; ".join(param_details)
        }
    else:
        result["parameter_extraction"] = {
            "accuracy": 0.0,
            "detail": "工具选择错误，跳过参数评测"
        }
        result["error_type"] = "tool_wrong"

    # ---- Overall ----
    result["overall_correct"] = (
        result["tool_selection"]["correct"] and
        result["parameter_extraction"]["accuracy"] == 1.0
    )

    # 参数有误的分类
    if not result["overall_correct"] and result["error_type"] is None:
        result["error_type"] = "param_error"

    return result


def _compare_param(predicted_val, expected_val):
    """参数值对比：数值宽松比较，字符串精确比较"""
    if predicted_val is None:
        return False

    # 数值类型：宽松比较（"1000" == 1000）
    if isinstance(expected_val, (int, float)):
        try:
            return abs(float(predicted_val) - float(expected_val)) < 1e-6
        except (ValueError, TypeError):
            return False

    # 字符串类型：忽略大小写精确比较
    if isinstance(expected_val, str):
        return str(predicted_val).strip().lower() == expected_val.strip().lower()

    # 其他类型：精确比较
    return predicted_val == expected_val


def compute_metrics(eval_results):
    """
    汇总评测指标

    注意：tool_selection / parameter_extraction / overall 仅统计正常样本，
    irrelevance_detection 仅统计 irrelevant 样本，分母不同。

    Args:
        eval_results: evaluate_single_case 的返回值列表

    Returns:
        dict: 汇总指标
    """
    total = len(eval_results)
    if total == 0:
        return {}

    # 区分正常样本和 irrelevance 样本（用 is_irrelevant 标记，而非判断 detail 是否非空）
    normal_results = [r for r in eval_results if not r.get("is_irrelevant", False)]
    irrelevance_results = [r for r in eval_results if r.get("is_irrelevant", False)]

    normal_count = len(normal_results)

    # 正常样本指标：tool_selection / parameter_extraction / overall
    if normal_count > 0:
        tool_selection_correct = sum(
            1 for r in normal_results if r["tool_selection"]["correct"]
        )
        param_accuracies = [
            r["parameter_extraction"]["accuracy"] for r in normal_results
        ]
        overall_correct = sum(1 for r in normal_results if r["overall_correct"])

        metrics = {
            "total_samples": total,
            "normal_samples": normal_count,
            "irrelevant_samples": len(irrelevance_results),
            "tool_selection_accuracy": round(tool_selection_correct / normal_count, 4),
            "parameter_extraction_accuracy": round(
                sum(param_accuracies) / normal_count, 4
            ),
            "overall_accuracy": round(overall_correct / normal_count, 4)
        }
    else:
        metrics = {
            "total_samples": total,
            "normal_samples": 0,
            "irrelevant_samples": len(irrelevance_results),
        }

    # Irrelevance Detection 单独统计
    if irrelevance_results:
        ir_correct = sum(1 for r in irrelevance_results if r["irrelevance_detection"]["correct"])
        metrics["irrelevance_detection_accuracy"] = round(
            ir_correct / len(irrelevance_results), 4
        )

    # Bad Case 错误类型分布
    error_distribution = {}
    for r in eval_results:
        et = r.get("error_type")
        if et:
            error_distribution[et] = error_distribution.get(et, 0) + 1
    if error_distribution:
        metrics["error_distribution"] = error_distribution

    # ---- v4: 分场景指标 ----
    # Parallel Accuracy：parallel 样本的 overall_correct 率
    parallel_results = [r for r in normal_results if r.get("category") == "parallel"]
    if parallel_results:
        parallel_correct = sum(1 for r in parallel_results if r["overall_correct"])
        metrics["parallel_accuracy"] = round(parallel_correct / len(parallel_results), 4)
        metrics["parallel_samples"] = len(parallel_results)

    # Chain Completion Rate：chain 样本的 overall_correct 率
    chain_results = [r for r in normal_results if r.get("category") == "chain"]
    if chain_results:
        chain_correct = sum(1 for r in chain_results if r["overall_correct"])
        metrics["chain_completion_rate"] = round(chain_correct / len(chain_results), 4)
        metrics["chain_samples"] = len(chain_results)

    return metrics
