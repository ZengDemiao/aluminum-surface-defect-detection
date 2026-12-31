<h1 align="center">🔍 铝材表面瑕疵识别与智能问答系统</h1>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white" alt="Python"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-ResNet18-EE4C2C?style=flat&logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://streamlit.io/"><img src="https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=flat&logo=streamlit&logoColor=white" alt="Streamlit"></a>
  <a href="https://www.deepseek.com/"><img src="https://img.shields.io/badge/DeepSeek-AI%20Analysis-4D6BFE?style=flat" alt="DeepSeek"></a>
  <a href="https://github.com/ZengDemiao/aluminum-surface-defect-detection/releases/tag/v1.0"><img src="https://img.shields.io/badge/Release-v1.0-00A86B?style=flat&logo=github" alt="Release"></a>
</p>

<p align="center">
  <b>基于 ResNet18 + Streamlit + DeepSeek 的铝材表面瑕疵识别与智能分析系统</b><br>
  覆盖数据整理、模型训练、消融实验、误差分析、Web 应用封装与答辩材料，是《人工智能引论》期末大作业的完整实现。
</p>

<p align="center">
  <a href="#-项目亮点">项目亮点</a> •
  <a href="#-系统预览">系统预览</a> •
  <a href="#-快速开始">快速开始</a> •
  <a href="#-模型结果">模型结果</a> •
  <a href="#-技术原理">技术原理</a> •
  <a href="#-项目结构">项目结构</a> •
  <a href="#-提交材料">提交材料</a>
</p>

---

## ✨ 项目亮点

- ✅ **13 类铝材表面瑕疵识别**：基于自训练 ResNet18，输出预测类别、置信度和 Top-3 候选结果。
- ✅ **本地识别 + 大模型解释**：本地 CNN 负责图像分类，DeepSeek 负责缺陷原因、检查项目和处理建议分析。
- ✅ **离线也能运行**：未配置 API Key、断网或请求超时时，自动降级为本地规则建议。
- ✅ **完整实验闭环**：包含数据清洗、精确去重、标签冲突隔离、分层划分、迁移学习、消融实验和误差分析。
- ✅ **测试集表现**：Accuracy **92.27%**，Macro-F1 **90.63%**，Weighted-F1 **92.16%**。
- ✅ **开箱即用**：提供 Windows 一键启动脚本、模型下载脚本、运行说明和课堂答辩材料。

## 🖼️ 系统预览

<p align="center">
  <img src="results/figures/app_initial.png" alt="铝材表面瑕疵识别系统界面" width="88%">
</p>

> 主分类始终由本地模型完成，大模型不会替代本地模型的预测结果。

## 🚀 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/ZengDemiao/aluminum-surface-defect-detection.git
cd aluminum-surface-defect-detection
```

### 2. 下载模型与提交包

```bash
python download_assets.py
```

脚本会从 [v1.0 Release](https://github.com/ZengDemiao/aluminum-surface-defect-detection/releases/tag/v1.0) 下载三个 ResNet18 模型和三个提交压缩包，并自动放到对应目录。

### 3. 安装依赖

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements_app.txt
```

### 4. 配置 DeepSeek（可选）

```bash
copy .env.example .env
```

在 `.env` 中填写 `DEEPSEEK_API_KEY`。不填写密钥也可以完成本地图片分类，智能分析会自动降级为本地规则建议。

### 5. 启动应用

Windows 下双击：

```text
启动应用.bat
```

或手动执行：

```bash
streamlit run app.py
```

浏览器访问 <http://127.0.0.1:8501>。

---

## 📊 模型结果

### 最终模型

| 指标 | 结果 |
|---|---:|
| 模型 | ResNet18 + ImageNet 迁移学习 |
| 输入尺寸 | 256 × 256 |
| 测试集数量 | 440 张 |
| **Test Accuracy** | **92.27%** |
| **Test Macro-F1** | **90.63%** |
| Test Weighted-F1 | 92.16% |
| Test Macro-Recall | 89.70% |

### 优化实验对比

| 方案 | 验证准确率 | 验证 Macro-F1 | 结论 |
|---|---:|---:|---|
| ResNet18 基线 | 92.88% | 87.68% | 建立基线 |
| 类别加权 | 89.74% | 88.58% | Macro-F1 略升，但准确率下降，未采用 |
| Label Smoothing | 91.74% | 88.13% | 未超过基线，未采用 |
| 基线复现 | **93.16%** | **88.17%** | 最终模型 |

> 测试集只在最终模型确定后评估一次，未参与调参。

## 🧠 技术原理

| 模块 | 实现方式 | 作用 |
|---|---|---|
| 图像分类 | ResNet18 卷积神经网络 | 学习铝材表面纹理、形状和缺陷特征 |
| 迁移学习 | ImageNet 预训练权重 | 在小样本条件下提升收敛速度和泛化能力 |
| 数据增强 | 随机翻转、颜色扰动、标准化 | 提升训练集多样性，降低过拟合风险 |
| 智能分析 | DeepSeek Chat Completions | 根据分类结果生成自然语言解释和处理建议 |
| 离线降级 | 本地规则引擎 | 无 Key、断网或超时时保证应用可用 |

**系统流程：**

```text
上传图片 → 图片预处理 → ResNet18 本地分类 → Top-3 概率输出
                                      ↓
                             DeepSeek 智能分析 / 离线建议
```

## 📁 项目结构

```text
aluminum-surface-defect-detection/
├── app.py                         # Streamlit 应用入口
├── classifier_baseline.py         # ResNet18 训练、评估与推理
├── inference.py                   # 单张图片推理脚本
├── llm_service.py                 # DeepSeek 调用与离线降级
├── prepare_data.py                # 数据整理与标签清单生成
├── organize_and_split.py          # 图片校验、去重与分层划分
├── generate_visualizations.py     # 结果可视化
├── test_application.py            # 应用与推理测试
├── download_assets.py             # 从 Release 下载模型和提交包
├── runs/                          # 训练指标、混淆矩阵和模型目录
├── results/                       # 评估结果与图表
├── docx/                          # Word 实践报告与场景案例
├── ppt/                           # 课堂汇报 PPT
├── data_ready/                    # 轻量数据清单与统计信息
├── .streamlit/config.toml         # Streamlit 配置
├── .env.example                   # DeepSeek 配置示例
├── requirements.txt               # 训练依赖
├── requirements_app.txt           # 应用依赖
├── 启动应用.bat                    # Windows 一键启动
└── README_应用运行说明.md          # 详细运行说明
```

> 原始数据集和 `.venv` 未上传到 GitHub，避免仓库过大。数据处理步骤见 [数据处理起步说明](数据处理起步说明.md) 和 [CNN 分类训练逐步教程](CNN分类训练逐步教程.md)。

## 📦 提交材料

- 🧾 [第一部分提交说明](第一部分_提交说明.md)
- 📊 [模型训练与优化报告](第一部分_模型训练与优化报告.md)
- 🧠 [CNN 分类训练逐步教程](CNN分类训练逐步教程.md)
- 🚀 [应用运行说明](README_应用运行说明.md)
- 📦 [v1.0 Release 下载](https://github.com/ZengDemiao/aluminum-surface-defect-detection/releases/tag/v1.0)

## ⚠️ 使用说明

- `.env` 已被 `.gitignore` 排除，请勿将真实 API Key 提交到仓库。
- 上传图片仅在本地内存中处理；调用大模型时发送的是类别和概率，不发送原图。
- 模型输出仅供课程演示和学习研究，低置信度结果应由人工复核。
- 复现训练时，请自行准备天池铝型材表面瑕疵数据集，并放入 `dataset-industry/`。

## 👨‍💻 作者

**曾得淼** · 深圳职业技术大学 · 计算机应用技术

- GitHub：[ZengDemiao](https://github.com/ZengDemiao)
- 邮箱：230200026@mail.szpu.edu.cn
- 微信：ZDM13929791256

## 📄 许可证

本项目仅用于学习、课程作业和作品集展示。

<p align="center">如果这个项目对你有帮助，欢迎点一个 ⭐ Star！</p>
