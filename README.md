# 铝材表面瑕疵识别与智能问答系统

基于 **ResNet18 + Streamlit + DeepSeek** 的铝材表面瑕疵识别与智能分析系统。项目覆盖数据整理、模型训练、消融实验、误差分析、Web 应用封装和答辩材料，是《人工智能引论》期末大作业的完整实现。

## 主要功能

- 上传 JPG / JPEG / PNG 图片并进行本地预览
- 使用 ResNet18 对 13 类铝材表面瑕疵进行分类
- 展示预测类别、置信度和 Top-3 候选结果
- 调用 DeepSeek 生成缺陷原因、检查项目和处理建议
- 无 API Key、断网或请求超时时自动使用本地规则建议
- 置信度低于 70% 时提示人工复核

## 模型结果

| 方案 | Test Accuracy | Macro-F1 |
|---|---:|---:|
| ResNet18 基线 | 91.90% | 79.05% |
| Label Smoothing 优化 | **92.27%** | **79.44%** |

最终模型：`runs/resnet18_256/best_resnet18.pt`

> 模型权重和三个提交压缩包存放在 GitHub Release 中，避免超过 Git 单文件上传限制。克隆仓库后运行 `python download_assets.py` 即可下载到对应目录。

## 项目结构

```text
.
├── app.py                         # Streamlit 应用入口
├── classifier_baseline.py         # ResNet18 训练、评估与推理
├── inference.py                   # 单张图片推理脚本
├── llm_service.py                 # DeepSeek 调用与离线降级
├── prepare_data.py                # 数据整理与划分
├── organize_and_split.py          # 数据目录重组
├── generate_visualizations.py     # 结果可视化
├── test_application.py            # 应用测试
├── download_assets.py              # 从 Release 下载模型和提交包
├── runs/                          # 模型权重与训练指标
├── results/                       # 评估结果与图表
├── docx/                          # Word 报告
├── ppt/                           # 课堂汇报 PPT
├── data_ready/                    # 轻量样例与划分文件
├── .streamlit/config.toml         # Streamlit 配置
├── .env.example                   # DeepSeek 配置示例
├── requirements.txt               # 训练依赖
├── requirements_app.txt           # 应用依赖
├── 启动应用.bat                    # Windows 一键启动
└── README_应用运行说明.md          # 详细运行说明
```

> 原始数据集和 `.venv` 未上传到 GitHub，避免仓库过大。数据处理步骤见 `数据处理起步说明.md` 和 `CNN分类训练逐步教程.md`。

## 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/ZengDemiao/aluminum-surface-defect-detection.git
cd aluminum-surface-defect-detection
```

### 2. 下载模型与提交包

```bash
python download_assets.py
```

脚本会从 [v1.0 Release](https://github.com/ZengDemiao/aluminum-surface-defect-detection/releases/tag/v1.0) 下载三个 ResNet18 模型和三个提交压缩包。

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

浏览器访问 `http://127.0.0.1:8501`。

## 技术原理

- **卷积神经网络**：通过卷积层提取边缘、纹理和缺陷形状特征，池化层降低特征图尺寸，Softmax 输出类别概率。
- **ResNet18 残差连接**：通过 `y = F(x) + x` 缓解深层网络梯度消失问题。
- **迁移学习**：加载 ImageNet 预训练权重，替换分类层后在本项目数据上微调。
- **数据增强**：使用随机旋转、翻转、颜色抖动等策略提升泛化能力。
- **Label Smoothing**： soften 硬标签，降低过拟合风险，改善 Macro-F1。
- **本地 + 云端分工**：本地模型负责分类，DeepSeek 负责自然语言解释，兼顾速度、隐私和可解释性。

## 提交材料

- `学号_姓名_第一部分_模型训练与优化.zip`
- `第二部分_应用提交包_答辩可用版.zip`
- `第一部分_模型训练与优化报告.md`
- `ppt/课堂汇报_铝材表面瑕疵识别与智能问答.pptx`

## 说明

`.env` 已被 `.gitignore` 排除，请勿将真实 API Key 提交到仓库。
