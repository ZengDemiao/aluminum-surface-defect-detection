"""金属表面缺陷识别与智能分析系统：Streamlit 图形界面。"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from inference import DefectClassifier, PredictionResult, open_uploaded_image
from llm_service import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    LLMServiceError,
    analyze_with_deepseek,
)


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=False)

st.set_page_config(
    page_title="金属表面缺陷识别与智能分析系统",
    page_icon="🔍",
    layout="wide",
)


LOCAL_ADVICE: dict[str, str] = {
    "不导电": "检查前处理、固化条件、膜层厚度和接地状态，确认是否存在氧化或绝缘残留。",
    "擦花": "检查输送辊、夹具和周转过程中的摩擦，增加工序间防护并清洁接触部位。",
    "桔皮": "检查涂料粘度、喷距、雾化压力和流平时间，确认膜厚是否均匀。",
    "漏底": "检查喷涂覆盖、遮蔽和膜厚，重点检查边缘、凹槽及复杂结构位置。",
    "起坑": "检查前处理残留、颗粒污染和基材腐蚀，清洁环境并排查颗粒来源。",
    "碰伤": "检查夹具、搬运和包装环节，避免尖锐接触并增加缓冲隔离。",
    "碰凹": "检查辊道、导轨和堆垛方式，排除机械碰撞及局部受压。",
    "横条压凹": "检查辊道平行度、压力设置和压纹工序，排查周期性横向受力。",
    "脏点": "检查粉尘、油污和飞溅物，清洁喷房与挂具并过滤压缩空气。",
    "涂层开裂": "检查固化温度、板温、膜厚和基材状态，避免过厚或固化不足。",
    "凸粉": "检查供粉稳定性、静电电压和粉末流动性，排查积粉与异常放电。",
    "其他": "样本可能属于复合缺陷或训练集中未充分覆盖的类型，建议人工复核并补充样本。",
    "无瑕疵样本": "当前模型未发现明显缺陷，仍建议按质量计划进行抽样复核。",
}


def local_fallback_advice(result: PredictionResult) -> str:
    """API 不可用时的离线建议；明确标注来源，不冒充大模型输出。"""
    top = result.top_k(3)
    label = str(top[0]["label"])
    probability = float(top[0]["probability"])
    advice = LOCAL_ADVICE.get(label, "建议人工复核缺陷位置、尺寸和分布，并结合工艺记录进一步判断。")
    alternatives = "、".join(
        f"{item['label']}（{float(item['probability']):.2%}）" for item in top[1:]
    )
    uncertainty = ""
    if probability < 0.70:
        uncertainty = "\n\n⚠️ 当前最高置信度低于 70%，建议人工复核，不要仅凭此结果放行或报废。"
    return (
        "### 本地离线建议\n"
        "> 以下内容来自本地规则库，不是大模型生成结果；主分类仍由自训练 ResNet18 给出。\n\n"
        f"- **模型判断**：{label}（{probability:.2%}）\n"
        f"- **其他候选**：{alternatives or '无'}\n"
        f"- **处理建议**：{advice}\n"
        "- **下一步**：保留原图，结合尺寸、位置和工艺记录由质检人员复核。"
        f"{uncertainty}"
    )


@st.cache_resource(show_spinner=False)
def get_classifier() -> DefectClassifier:
    return DefectClassifier()


def reset_prediction_if_image_changed(file_id: str | None) -> None:
    if file_id != st.session_state.get("prediction_file_id"):
        for key in ("prediction", "prediction_file_id", "ai_text", "ai_source", "ai_model"):
            st.session_state.pop(key, None)


def main() -> None:
    st.title("🔍 金属表面缺陷识别与智能分析系统")
    st.caption("本地 ResNet18 分类 + DeepSeek 大模型分析 · 课程期末大作业")

    with st.sidebar:
        st.header("系统状态")
        try:
            classifier = get_classifier()
            st.success("本地模型已加载")
            st.write(f"- 模型：ResNet18\n- 类别数：{len(classifier.class_names)}\n"
                     f"- 输入尺寸：{classifier.image_size}×{classifier.image_size}\n"
                     f"- 推理设备：{classifier.device}")
            if classifier.val_accuracy is not None:
                st.write(f"- 验证集准确率：{float(classifier.val_accuracy):.2%}")
            if classifier.best_epoch is not None:
                st.write(f"- 最佳轮次：{classifier.best_epoch}")
        except Exception as exc:
            classifier = None
            st.error(f"模型加载失败：{exc}")

        st.divider()
        st.header("大模型配置")
        env_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        if env_key:
            st.success("已从环境变量读取 API Key")
        else:
            st.info("未检测到环境变量中的 API Key")

        session_key = st.text_input(
            "临时 API Key（仅保存在当前会话）",
            type="password",
            key="api_key_input",
            help="不会写入文件。留空时使用环境变量 DEEPSEEK_API_KEY。",
        )
        base_url = os.getenv("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL)
        st.caption(f"API 地址：{base_url}")
        model_name = st.text_input("模型名称", value=os.getenv("DEEPSEEK_MODEL", DEFAULT_MODEL))
        force_offline = st.checkbox(
            "强制离线（演示降级）",
            value=False,
            key="force_offline",
            help="忽略 API Key，直接展示本地离线建议。",
        )

    if classifier is None:
        st.stop()

    st.subheader("1. 上传金属表面图片")
    uploaded_file = st.file_uploader(
        "支持 JPG、JPEG、PNG",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False,
    )

    if uploaded_file is None:
        st.info("请先上传一张图片，再点击“开始识别”。")
        st.stop()

    file_bytes = uploaded_file.getvalue()
    file_id = hashlib.sha256(file_bytes).hexdigest()
    reset_prediction_if_image_changed(file_id)

    try:
        image = open_uploaded_image(uploaded_file)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    left, right = st.columns([1, 1])
    with left:
        st.image(image, caption=f"上传图片：{uploaded_file.name}", width="stretch")
    with right:
        st.write("### 模型信息")
        st.write(
            f"图片尺寸：{image.width}×{image.height} 像素  \n"
            f"预处理：Resize {classifier.image_size}×{classifier.image_size} → "
            "ToTensor → ImageNet 归一化  \n"
            "说明：分类结果完全由本地训练模型产生，大模型不会替代主预测。"
        )
        if st.button("开始识别", type="primary", width="stretch"):
            with st.spinner("正在调用本地 ResNet18 模型……"):
                try:
                    result = classifier.predict(image)
                except Exception as exc:
                    st.error(f"识别失败：{exc}")
                    st.stop()
            st.session_state["prediction"] = result
            st.session_state["prediction_file_id"] = file_id
            st.session_state.pop("ai_text", None)
            st.session_state.pop("ai_source", None)
            st.session_state.pop("ai_model", None)
            st.rerun()

    result: PredictionResult | None = st.session_state.get("prediction")
    if result is not None:
        st.divider()
        st.subheader("2. 缺陷识别结果")
        metric1, metric2, metric3 = st.columns(3)
        with metric1:
            st.metric("预测类别", result.top1_label)
        with metric2:
            st.metric("置信度", f"{result.top1_probability:.2%}")
        with metric3:
            st.metric("模型验证集准确率", f"{float(result.val_accuracy or 0):.2%}")

        top3 = result.top_k(3)
        st.write("**Top-3 预测概率**")
        st.bar_chart(
            {str(item["label"]): float(item["probability"]) for item in top3},
            horizontal=True,
        )
        if result.top1_probability < 0.70:
            st.warning("最高置信度低于 70%，建议结合原图和人工质检结果复核。")

        st.divider()
        st.subheader("3. AI 缺陷分析与处理建议")
        user_question = st.text_area(
            "想重点了解什么？",
            value="这个缺陷可能是什么原因？应该重点检查哪些项目并如何处理？",
            height=90,
        )
        if st.button("生成 AI 分析", type="primary", width="stretch"):
            active_key = "" if force_offline else (session_key or env_key).strip()
            if not active_key:
                message = (
                    "已启用强制离线模式，已切换到本地离线建议。"
                    if force_offline
                    else "未配置 API Key，已切换到本地离线建议。"
                )
                st.warning(message)
                st.session_state["ai_text"] = local_fallback_advice(result)
                st.session_state["ai_source"] = "local"
            else:
                with st.spinner("正在调用 DeepSeek 大模型……"):
                    try:
                        ai_text = analyze_with_deepseek(
                            top_predictions=result.top_k(3),
                            user_question=user_question,
                            api_key=active_key,
                            base_url=base_url.strip(),
                            model=model_name.strip(),
                        )
                    except LLMServiceError as exc:
                        st.warning(f"{exc} 已切换到本地离线建议。")
                        st.session_state["ai_text"] = local_fallback_advice(result)
                        st.session_state["ai_source"] = "local"
                    else:
                        st.session_state["ai_text"] = ai_text
                        st.session_state["ai_source"] = "deepseek"
                        st.session_state["ai_model"] = model_name

        if st.session_state.get("ai_text"):
            if st.session_state.get("ai_source") == "deepseek":
                st.success(f"分析来源：DeepSeek API（{st.session_state.get('ai_model', model_name)}）")
            st.markdown(st.session_state["ai_text"])

    st.divider()
    st.caption(
        "演示提示：先展示本地分类，再点击“生成 AI 分析”；"
        "不填 API Key 或断网时，分类结果仍会保留并显示本地离线建议。"
    )


if __name__ == "__main__":
    main()
