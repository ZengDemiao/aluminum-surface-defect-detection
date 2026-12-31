# -*- coding: utf-8 -*-
from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

BASE = Path(__file__).resolve().parent.parent
WORK = BASE / "_work"
OUT = BASE / "ppt" / "课堂汇报_铝材表面瑕疵识别与智能问答.pptx"
OUT.parent.mkdir(parents=True, exist_ok=True)

NAVY = RGBColor(11, 31, 51)
TEAL = RGBColor(0, 166, 166)
ORANGE = RGBColor(243, 156, 18)
LIGHT = RGBColor(245, 247, 250)
MID = RGBColor(92, 103, 115)
DARK = RGBColor(34, 45, 57)
WHITE = RGBColor(255, 255, 255)
PALE_TEAL = RGBColor(225, 247, 247)
PALE_ORANGE = RGBColor(255, 246, 229)
FONT = "微软雅黑"


def set_run(run, size=20, bold=False, color=DARK):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def set_title(slide, text, size=30):
    title = slide.shapes.title
    title.text = text
    title.left = Inches(0.65)
    title.top = Inches(0.35)
    title.width = Inches(12.0)
    title.height = Inches(0.7)
    for p in title.text_frame.paragraphs:
        p.alignment = PP_ALIGN.LEFT
        for r in p.runs:
            set_run(r, size=size, bold=True, color=NAVY)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(1.12), Inches(12.0), Inches(0.035))
    bar.fill.solid()
    bar.fill.fore_color.rgb = TEAL
    bar.line.fill.background()


def set_body(shape, items, size=20, color=DARK, level_indent=True):
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.08)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    for idx, item in enumerate(items):
        if isinstance(item, tuple):
            text, level = item
        else:
            text, level = item, 0
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = text
        p.level = level
        p.font.name = FONT
        p.font.size = Pt(size if level == 0 else size - 2)
        p.font.color.rgb = color
        p.space_after = Pt(10 if level == 0 else 6)
        p.line_spacing = 1.12
        if level_indent:
            p.text = ("• " if level == 0 else "– ") + p.text


def body_placeholder(slide):
    for shp in slide.shapes:
        if shp.is_placeholder and shp.placeholder_format.type == 1:  # BODY
            return shp
    return None


def add_footer(slide, number):
    box = slide.shapes.add_textbox(Inches(0.65), Inches(7.08), Inches(10.8), Inches(0.3))
    tf = box.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    p.text = "人工智能引论 · 期末大作业课堂汇报"
    p.alignment = PP_ALIGN.LEFT
    for r in p.runs:
        set_run(r, size=12, color=MID)
    num = slide.shapes.add_textbox(Inches(12.0), Inches(7.08), Inches(0.55), Inches(0.3))
    ntf = num.text_frame
    ntf.clear()
    p2 = ntf.paragraphs[0]
    p2.text = str(number)
    p2.alignment = PP_ALIGN.RIGHT
    for r in p2.runs:
        set_run(r, size=12, color=MID)


def add_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def add_picture_fit(slide, path, left, top, max_w, max_h):
    with Image.open(path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w, h = iw * ratio, ih * ratio
    left += (max_w - w) / 2
    top += (max_h - h) / 2
    return slide.shapes.add_picture(str(path), Inches(left), Inches(top), width=Inches(w), height=Inches(h))


def add_textbox(slide, text, left, top, width, height, size=18, bold=False, color=DARK,
                align=PP_ALIGN.LEFT, fill=None, line=None, radius=False):
    if fill is not None or line is not None or radius:
        shp = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
            Inches(left), Inches(top), Inches(width), Inches(height)
        )
        if fill is None:
            shp.fill.background()
        else:
            shp.fill.solid()
            shp.fill.fore_color.rgb = fill
        if line is None:
            shp.line.fill.background()
        else:
            shp.line.color.rgb = line
        tf = shp.text_frame
    else:
        shp = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
        tf = shp.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.12)
    tf.margin_right = Inches(0.12)
    tf.margin_top = Inches(0.06)
    tf.margin_bottom = Inches(0.06)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.text = text
    p.alignment = align
    for r in p.runs:
        set_run(r, size=size, bold=bold, color=color)
    return shp


def add_flow_box(slide, text, left, top, width=2.65, height=0.8, fill=PALE_TEAL, color=NAVY):
    return add_textbox(slide, text, left, top, width, height, size=17, bold=True, color=color,
                       align=PP_ALIGN.CENTER, fill=fill, line=TEAL, radius=True)


def add_arrow(slide, left, top, width=0.45, height=0.28):
    shp = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(left), Inches(top), Inches(width), Inches(height))
    shp.fill.solid()
    shp.fill.fore_color.rgb = TEAL
    shp.line.fill.background()
    return shp


def build_class_montage():
    rows = list(csv.DictReader((BASE / "data" / "all_images.csv").open(encoding="utf-8-sig")))
    classes = []
    for row in rows:
        if row["label"] not in classes:
            classes.append(row["label"])
    classes.sort(key=lambda x: int(next(r["label_id"] for r in rows if r["label"] == x)))
    picks = {}
    for row in rows:
        if row["split"] == "train" and row["label"] not in picks:
            picks[row["label"]] = BASE / row["image_path"]
    cell_w, cell_h, label_h = 300, 225, 42
    cols = 4
    rows_n = 4
    canvas = Image.new("RGB", (cols * cell_w, rows_n * (cell_h + label_h)), "white")
    draw = ImageDraw.Draw(canvas)
    font_path = Path(r"C:\Windows\Fonts\msyh.ttc")
    font = ImageFont.truetype(str(font_path), 22) if font_path.exists() else ImageFont.load_default()
    for idx, label in enumerate(classes):
        r, c = divmod(idx, cols)
        x, y = c * cell_w, r * (cell_h + label_h)
        img = Image.open(picks[label]).convert("RGB")
        img = ImageOps.fit(img, (cell_w, cell_h), method=Image.Resampling.LANCZOS)
        canvas.paste(img, (x, y))
        draw.rectangle((x, y + cell_h, x + cell_w, y + cell_h + label_h), fill=(11, 31, 51))
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((x + (cell_w - tw) / 2, y + cell_h + (label_h - th) / 2 - 2), label, fill="white", font=font)
    # Last empty cell becomes a concise legend.
    idx = len(classes)
    r, c = divmod(idx, cols)
    x, y = c * cell_w, r * (cell_h + label_h)
    draw.rectangle((x, y, x + cell_w, y + cell_h + label_h), fill=(245, 247, 250))
    legend = "13 类铝材表面样本\n训练集代表性图像\n\n数据已去重并校验标签"
    draw.multiline_text((x + 26, y + 62), legend, fill=(34, 45, 57), font=font, spacing=12)
    out = WORK / "class_montage.png"
    canvas.save(out, dpi=(220, 220))
    return out


def style_table(table, header_size=14, body_size=13):
    for r_idx, row in enumerate(table.rows):
        for cell in row.cells:
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if r_idx == 0 else (LIGHT if r_idx % 2 == 0 else WHITE)
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.CENTER
                for run in p.runs:
                    set_run(run, size=header_size if r_idx == 0 else body_size,
                            bold=(r_idx == 0), color=WHITE if r_idx == 0 else DARK)


def build_ppt():
    montage = build_class_montage()
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # 1. Cover
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = NAVY
    title = slide.shapes.title
    title.text = "基于 ResNet18 的铝材表面瑕疵识别\n与智能问答应用"
    title.left = Inches(0.85)
    title.top = Inches(1.15)
    title.width = Inches(11.7)
    title.height = Inches(1.7)
    for p in title.text_frame.paragraphs:
        p.alignment = PP_ALIGN.LEFT
        for r in p.runs:
            set_run(r, size=36, bold=True, color=WHITE)
    subtitle = slide.placeholders[1]
    if subtitle is not None:
        subtitle.text = "人工智能引论 · 期末大作业课堂汇报"
        subtitle.left = Inches(0.9)
        subtitle.top = Inches(3.05)
        subtitle.width = Inches(11.5)
        subtitle.height = Inches(0.55)
        for p in subtitle.text_frame.paragraphs:
            for r in p.runs:
                set_run(r, size=22, color=TEAL)
    add_textbox(slide, "汇报人：【请填写】    学号：【请填写】", 0.9, 3.85, 8.5, 0.45,
                size=18, color=WHITE)
    badges = [("13 类瑕疵识别", 0.9), ("92.27% 测试准确率", 4.55), ("本地模型 + DeepSeek", 8.2)]
    for text, left in badges:
        add_textbox(slide, text, left, 5.35, 3.25, 0.72, size=17, bold=True, color=NAVY,
                    align=PP_ALIGN.CENTER, fill=PALE_TEAL, radius=True)
    add_textbox(slide, "数据驱动 · 迁移学习 · 智能应用", 0.9, 6.55, 11.5, 0.35,
                size=13, color=RGBColor(180, 198, 214))
    add_notes(slide, "开场介绍项目名称与汇报人。用一句话概括：完成从数据清洗、ResNet18迁移学习、模型优化到Streamlit智能问答应用的完整闭环。")

    # 2. Goals and scenario
    slide = prs.slides.add_slide(prs.slide_layouts[3])
    set_title(slide, "项目目标与业务场景")
    left = slide.placeholders[1]
    right = slide.placeholders[2]
    set_body(left, [
        "面向铝材表面质检，自动识别 13 类缺陷，降低人工目检的漏检与波动。",
        "构建“图像分类 + 大模型问答”的小型应用，输出类别、置信度与处理建议。",
        "本地完成模型推理，DeepSeek 仅增强解释；无网络时仍可使用基础分类功能。",
    ], size=20)
    set_body(right, [
        "上传图像：铝材表面照片或产线截图。",
        "本地识别：ResNet18 输出预测类别与 Top-3 概率。",
        "智能解释：结合预测结果生成原因分析与处理建议。",
        "结果留存：展示模型指标与优化前后对比。",
    ], size=19)
    add_footer(slide, 2)
    add_notes(slide, "先讲业务痛点，再讲应用形态。强调本项目不是只训练一个模型，而是把模型封装成可现场演示的小型应用。")

    # 3. Data
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    set_title(slide, "数据集与预处理")
    add_textbox(slide,
                "• 原始 2,386 张，数据审计后保留 2,197 张\n\n"
                "• 训练 1,406 / 验证 351 / 测试 440\n\n"
                "• 按内容哈希去重，隔离标签冲突样本\n\n"
                "• 训练增强：RandomResizedCrop、水平翻转、颜色抖动\n\n"
                "• 统一缩放至 256 × 256，并做 ImageNet 归一化",
                0.7, 1.45, 5.25, 4.95, size=19)
    add_picture_fit(slide, montage, 6.15, 1.4, 6.55, 5.25)
    add_textbox(slide, "图 1  13 类铝材表面样本示例", 6.2, 6.62, 6.4, 0.3,
                size=12, color=MID, align=PP_ALIGN.CENTER)
    add_footer(slide, 3)
    add_notes(slide, "说明数据清洗不是简单删文件：先按内容哈希去重，再处理标签冲突，最后才划分训练、验证、测试集。展示13类样本，让评委对任务有直观认识。")

    # 4. Model and training
    slide = prs.slides.add_slide(prs.slide_layouts[3])
    set_title(slide, "模型与训练方案")
    set_body(slide.placeholders[1], [
        "ResNet18 迁移学习，加载 ImageNet 预训练权重。",
        "AdamW：lr = 1e-4，weight_decay = 1e-4，batch = 32。",
        "ReduceLROnPlateau + 早停，保存验证集最佳模型。",
        "本地 GPU 训练；单图推理约 0.018 s（RTX 4060 Laptop）。",
    ], size=19)
    # Replace right content with a native table.
    right = slide.placeholders[2]
    right.left = Inches(7.0)
    right.top = Inches(1.55)
    right.width = Inches(5.65)
    right.height = Inches(3.9)
    rows, cols = 6, 2
    table = slide.shapes.add_table(rows, cols, Inches(7.0), Inches(1.55), Inches(5.65), Inches(3.9)).table
    table.columns[0].width = Inches(2.2)
    table.columns[1].width = Inches(3.45)
    values = [
        ("配置项", "取值"),
        ("输入尺寸", "256 × 256"),
        ("Batch size", "32"),
        ("最大轮次", "100（早停）"),
        ("优化器", "AdamW"),
        ("最佳轮次", "第 12 轮"),
    ]
    for r, vals in enumerate(values):
        for c, val in enumerate(vals):
            table.cell(r, c).text = val
    style_table(table, header_size=15, body_size=14)
    # Remove the original right placeholder so it does not show empty prompt text.
    sp = right._element
    sp.getparent().remove(sp)
    add_textbox(slide, "迁移学习让小样本工业场景更快收敛，也降低过拟合风险。", 0.8, 6.15, 11.8, 0.55,
                size=17, bold=True, color=TEAL, align=PP_ALIGN.CENTER, fill=PALE_TEAL, radius=True)
    add_footer(slide, 4)
    add_notes(slide, "突出迁移学习与训练策略。表格用于快速展示关键超参数，不需要逐项念。最佳模型来自第12轮，说明早停和验证集选模有效。")

    # 5. Optimization comparison
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    set_title(slide, "优化实验对比")
    rows, cols = 4, 5
    table = slide.shapes.add_table(rows, cols, Inches(0.65), Inches(1.55), Inches(6.1), Inches(3.25)).table
    widths = [1.65, 1.1, 1.1, 1.1, 1.15]
    for i, w in enumerate(widths):
        table.columns[i].width = Inches(w)
    values = [
        ("方案", "验证\n准确率", "验证\nMacro-F1", "测试\n准确率", "测试\nMacro-F1"),
        ("Baseline", "92.31%", "74.48%", "89.55%", "74.34%"),
        ("+ 类别加权", "91.45%", "78.07%", "90.91%", "75.23%"),
        ("+ 标签平滑", "93.16%", "81.33%", "92.27%", "79.44%"),
    ]
    for r, vals in enumerate(values):
        for c, val in enumerate(vals):
            table.cell(r, c).text = val
    style_table(table, header_size=12, body_size=12)
    add_picture_fit(slide, BASE / "results" / "figures" / "optimization_comparison.png", 6.95, 1.45, 5.8, 3.75)
    add_textbox(slide, "结论：标签平滑提升泛化能力，测试 Macro-F1 较 Baseline 提高 5.10 个百分点。",
                0.8, 5.45, 11.75, 0.72, size=18, bold=True, color=NAVY,
                align=PP_ALIGN.CENTER, fill=PALE_ORANGE, radius=True)
    add_textbox(slide, "表 1  三组消融实验结果", 0.7, 4.95, 5.9, 0.3, size=12, color=MID)
    add_footer(slide, 5)
    add_notes(slide, "这是课堂汇报的重点页。先读三组方案，再解释趋势：类别加权改善少数类但不一定提升总体准确率；标签平滑抑制过度自信，验证和测试指标都最好。强调测试Macro-F1提升5.10个百分点。")

    # 6. Final results
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    set_title(slide, "最终模型效果")
    add_picture_fit(slide, BASE / "results" / "figures" / "training_curves.png", 0.6, 1.4, 6.15, 4.55)
    add_picture_fit(slide, BASE / "results" / "figures" / "test_per_class_f1.png", 6.85, 1.4, 5.9, 4.55)
    add_textbox(slide, "测试准确率 92.27%    |    Macro-F1 79.44%    |    13 类平均召回 78.33%",
                0.8, 6.0, 11.75, 0.62, size=19, bold=True, color=WHITE,
                align=PP_ALIGN.CENTER, fill=NAVY, radius=True)
    add_textbox(slide, "图 2  训练 / 验证曲线                 图 3  测试集各类别 F1",
                0.7, 6.68, 11.9, 0.25, size=12, color=MID, align=PP_ALIGN.CENTER)
    add_footer(slide, 6)
    add_notes(slide, "左图说明模型收敛稳定，右图说明不同类别效果不均衡。总体准确率较高，但 Macro-F1 和平均召回仍有提升空间，为下一页误差分析做铺垫。")

    # 7. Error analysis
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    set_title(slide, "错误分析与改进方向")
    add_picture_fit(slide, BASE / "results" / "figures" / "test_confusion_matrix.png", 0.55, 1.35, 7.05, 5.45)
    add_textbox(slide,
                "• “其他”类召回率最低（54.17%），易与具体瑕疵混淆\n\n"
                "• 横条压凹、起坑等低样本类别 F1 波动较大\n\n"
                "• 后续：补充难例样本、类别平衡采样、引入轻量空间注意力模块",
                7.8, 1.7, 4.85, 4.65, size=19)
    add_textbox(slide, "图 4  测试集混淆矩阵", 0.7, 6.72, 6.8, 0.25, size=12, color=MID)
    add_footer(slide, 7)
    add_notes(slide, "不要只展示高分，也要讲不足。‘其他’类定义宽泛，模型容易与具体缺陷混淆。后续改进围绕难例挖掘、类别平衡和注意力机制展开。")

    # 8. Application architecture
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    set_title(slide, "应用架构与离线保障")
    add_textbox(slide,
                "• Streamlit 前端：上传、预览、分类、Top-3 概率、智能问答\n\n"
                "• 本地推理：ResNet18 + 类别映射，无网络也可完成分类\n\n"
                "• DeepSeek API：结合预测结果生成原因分析与处理建议\n\n"
                "• 异常兜底：无密钥 / 超时 / 网络错误自动切换本地规则建议",
                0.7, 1.45, 5.4, 4.95, size=18)
    # Architecture diagram on the right.
    add_flow_box(slide, "用户上传图像", 7.35, 1.55, 3.7, 0.72)
    add_arrow(slide, 8.98, 2.38, 0.45, 0.3)
    add_flow_box(slide, "本地 ResNet18 推理", 7.35, 2.8, 3.7, 0.72)
    add_arrow(slide, 8.98, 3.63, 0.45, 0.3)
    add_flow_box(slide, "类别 + 置信度 + Top-3", 7.35, 4.05, 3.7, 0.72, fill=PALE_ORANGE)
    add_arrow(slide, 8.98, 4.88, 0.45, 0.3)
    add_flow_box(slide, "DeepSeek 解释 / 本地建议", 7.35, 5.3, 3.7, 0.72, fill=PALE_ORANGE)
    add_textbox(slide, "离线可用：分类与本地规则建议不依赖外部 API", 7.1, 6.25, 5.2, 0.45,
                size=14, bold=True, color=TEAL, align=PP_ALIGN.CENTER)
    add_footer(slide, 8)
    add_notes(slide, "强调工程闭环和隐私意识：图像分类在本地完成，云端只接收预测结果而非原始图像。即使没有API Key或网络异常，应用也能给出本地规则建议。")

    # 9. Demo
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    set_title(slide, "应用演示")
    add_textbox(slide,
                "1. 上传一张铝材表面图像\n\n"
                "2. 查看预测类别、置信度与 Top-3 结果\n\n"
                "3. 点击“生成智能分析建议”\n\n"
                "4. 展示优化前后模型指标对比",
                0.7, 1.55, 4.45, 4.45, size=20)
    add_picture_fit(slide, BASE / "results" / "figures" / "app_initial.png", 5.35, 1.45, 7.35, 4.7)
    add_textbox(slide, "演示提示：未配置 API Key 时，应用会自动使用本地建议，不影响现场展示。",
                0.8, 6.15, 11.75, 0.55, size=16, color=NAVY,
                align=PP_ALIGN.CENTER, fill=PALE_TEAL, radius=True)
    add_footer(slide, 9)
    add_notes(slide, "现场演示顺序：上传图像→查看分类与Top-3→生成建议→打开优化对比。若网络或API不可用，直接展示本地建议兜底。可在此页切换到应用窗口进行演示。")

    # 10. Summary
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    set_title(slide, "个人总结与展望")
    set_body(slide.placeholders[1], [
        "完整实践了数据清洗、迁移学习、模型评估、误差分析与应用封装。",
        "认识到数据质量与类别不均衡对工业质检模型的重要影响。",
        "本地模型与云端大模型分工，兼顾隐私、成本与可解释性。",
        "后续将扩充数据、优化小样本类别，并探索模型轻量化部署。",
    ], size=21)
    add_textbox(slide, "谢谢观看，欢迎提问！", 0.85, 6.0, 11.6, 0.72,
                size=24, bold=True, color=WHITE, align=PP_ALIGN.CENTER, fill=TEAL, radius=True)
    add_footer(slide, 10)
    add_notes(slide, "用四点收束：数据、模型、应用、反思。最后感谢评委并邀请提问。")

    prs.save(OUT)
    return OUT


if __name__ == "__main__":
    print(build_ppt())
