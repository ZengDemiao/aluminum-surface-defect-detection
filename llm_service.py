"""通过 DeepSeek API 分析缺陷预测结果，并提供清晰的错误信息。"""

from __future__ import annotations

import json
import os

import requests


DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"
DEFAULT_TIMEOUT_SECONDS = 30


class LLMServiceError(RuntimeError):
    """面向界面展示的大模型调用错误。"""


def build_messages(
    top_predictions: list[dict],
    user_question: str,
) -> list[dict[str, str]]:
    """构造系统提示和用户提示，明确主分类结果来自本地模型。"""
    prediction_json = json.dumps(top_predictions, ensure_ascii=False, indent=2)
    system_prompt = (
        "你是一名金属表面缺陷分析助手。用户提供的分类结果来自本地训练的 "
        "ResNet18 图像分类模型，不是你的分类结论。请尊重该结果，不要重新给图片分类，"
        "也不要声称自己看到了图片。请根据预测类别、置信度和用户问题，用中文给出："
        "1. 可能原因；2. 建议检查项目；3. 处理建议；4. 风险提醒。"
        "如果置信度较低或 Top-3 接近，应明确说明结果不确定并建议人工复核。"
        "回答简洁、专业，不要编造具体工艺参数。"
    )
    user_prompt = (
        f"本地模型 Top-3 预测结果：\n{prediction_json}\n\n"
        f"用户问题：{user_question.strip() or '请分析这个缺陷的可能原因和处理建议。'}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def analyze_with_deepseek(
    top_predictions: list[dict],
    user_question: str,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> str:
    """真实调用 DeepSeek Chat Completions API，返回文本分析结果。"""
    key = (api_key or os.getenv("DEEPSEEK_API_KEY", "")).strip()
    if not key:
        raise LLMServiceError("未配置 DEEPSEEK_API_KEY，无法调用大模型。")

    url = (base_url or os.getenv("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    model_name = (model or os.getenv("DEEPSEEK_MODEL") or DEFAULT_MODEL).strip()
    payload = {
        "model": model_name,
        "messages": build_messages(top_predictions, user_question),
        "temperature": 0.3,
        "stream": False,
    }

    try:
        response = requests.post(
            f"{url}/chat/completions",
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=timeout,
        )
    except requests.Timeout as exc:
        raise LLMServiceError("大模型请求超时，请稍后重试。") from exc
    except requests.RequestException as exc:
        raise LLMServiceError("无法连接大模型服务，请检查网络或代理设置。") from exc

    if response.status_code == 401:
        raise LLMServiceError("DeepSeek API Key 无效或已过期，请检查密钥配置。")
    if response.status_code == 429:
        raise LLMServiceError("API 请求过于频繁或账户额度不足，请稍后重试。")
    if response.status_code >= 500:
        raise LLMServiceError("DeepSeek 服务暂时不可用，请稍后重试。")
    if response.status_code >= 400:
        detail = ""
        try:
            error = response.json().get("error", {})
            detail = str(error.get("message", "")).strip()
        except (ValueError, AttributeError):
            pass
        suffix = f"：{detail[:200]}" if detail else ""
        raise LLMServiceError(f"大模型请求失败（HTTP {response.status_code}）{suffix}")

    try:
        data = response.json()
        content = data["choices"][0]["message"]["content"].strip()
    except (ValueError, KeyError, IndexError, AttributeError, TypeError) as exc:
        raise LLMServiceError("大模型返回了无法解析的数据，请稍后重试。") from exc

    if not content:
        raise LLMServiceError("大模型没有返回有效内容，请稍后重试。")
    return content
