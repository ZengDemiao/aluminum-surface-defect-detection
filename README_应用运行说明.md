<h1 align="center">🖥️ 金属表面缺陷识别与智能分析系统</h1>

<p align="center">
  <a href="https://streamlit.io/"><img src="https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=flat&logo=streamlit&logoColor=white" alt="Streamlit"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/ResNet18-Local%20Model-EE4C2C?style=flat&logo=pytorch&logoColor=white" alt="ResNet18"></a>
  <a href="https://www.deepseek.com/"><img src="https://img.shields.io/badge/DeepSeek-AI%20Analysis-4D6BFE?style=flat" alt="DeepSeek"></a>
</p>

> 本应用对应期末大作业第二部分，包含两个核心功能：

1. **本地缺陷识别**：上传图片后，调用自训练的 ResNet18 模型输出类别、置信度和 Top-3 概率。
2. **AI 缺陷分析**：通过 API Key 调用 DeepSeek 大模型，根据本地分类结果生成原因分析、检查项目和处理建议。

主分类始终由本地模型完成，大模型不会替代本地模型的预测。

## 📦 1. 文件说明

| 文件 | 用途 |
| --- | --- |
| `app.py` | Streamlit 图形界面 |
| `inference.py` | 加载模型、图片预处理和分类推理 |
| `llm_service.py` | DeepSeek API 调用和异常处理 |
| `runs/resnet18_256/best_resnet18.pt` | 自训练最佳模型 |
| `requirements_app.txt` | 应用运行依赖 |
| `.env.example` | 环境变量示例，不含真实密钥 |
| `启动应用.bat` | Windows 一键启动脚本 |
| `.streamlit/config.toml` | 关闭首次邮箱提示和使用统计，固定本地访问地址 |
| `test_application.py` | 模型推理与 API 模块测试 |
| `results/figures/app_initial.png` | 应用首屏截图 |

## 🚀 2. 快速启动

在 Windows 上直接双击 `启动应用.bat`，等待依赖检查和启动完成。脚本已关闭 Streamlit 首次运行时的邮箱提示，并会自动打开浏览器；不需要登录或填写邮箱。

也可以在 PowerShell 中手动运行：

```powershell
cd "C:\PWZ\东软\人工智能引论\作业报告\作业6——期末大作业"
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements_app.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

在 `.env` 中填写：

```dotenv
DEEPSEEK_API_KEY=你的真实APIKey
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-flash
```

保存后启动：

```powershell
python -m streamlit run app.py
```

浏览器通常会自动打开 `http://localhost:8501`。如果没有打开，手动访问该地址。

> API Key 只从环境变量或当前会话输入读取，不写入代码，也不写入模型文件。
> 提交作业前删除 `.env`，不要把真实密钥打包。

## 🎬 3. 课堂演示步骤

1. 启动应用，确认侧边栏显示“本地模型已加载”。
2. 上传一张金属表面缺陷图片。
3. 点击“开始识别”，展示预测类别、置信度和 Top-3 条形图。
4. 在文本框中输入问题，点击“生成 AI 分析”，展示 DeepSeek 返回内容。
5. 演示离线降级：勾选侧边栏“强制离线（演示降级）”，再次点击“生成 AI 分析”，界面会显示本地离线建议，同时保留本地分类结果。

建议现场演示时准备两种图片：一张高置信度图片和一张低置信度或复合缺陷图片，以说明模型局限。

## 🛠️ 4. 技术实现

- 模型结构：ResNet18，最后一层替换为 13 类分类层。
- 输入预处理：RGB 转换、Resize 到 256×256、ToTensor、ImageNet 均值和标准差归一化。
- 推理模式：Softmax 概率输出，Top-3 降序展示。
- 模型缓存：Streamlit `st.cache_resource` 保证模型只加载一次。
- 大模型接口：DeepSeek Chat Completions。
- API 地址：`https://api.deepseek.com/chat/completions`
- 默认模型：`deepseek-flash`
- 异常处理：未配置 Key、密钥无效、额度不足、超时、网络错误和服务端错误均可降级。

DeepSeek 官方文档：<https://api-docs.deepseek.com/>

## ✅ 5. 验证模型调用

运行模块测试：

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_application.py
```

测试会在数据集存在时读取一张真实图片并调用自训练模型，确认输出 13 类概率；若提交包未包含数据集，则使用合成图片验证模型链路。同时使用模拟响应验证 DeepSeek 请求构造和错误处理，不会消耗真实 API 额度。

## ⚠️ 6. 注意事项

- 无 API Key 或断网时，应用仍可完成本地图片分类。
- 大模型分析基于分类结果，不是对原图进行视觉诊断。
- 置信度较低时应由人工复核，不能直接作为放行或报废依据。
- 上传图片仅在本地内存中处理；调用大模型时发送的是类别和概率，不发送原图。
