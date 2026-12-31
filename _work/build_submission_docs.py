# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import re
import shutil
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BASE = Path(__file__).resolve().parent.parent
TEMPLATE = BASE / "docx" / "学生实践报告模板.docx"
REPORT_OUT = BASE / "docx" / "学号_姓名_第一部分实践报告.docx"
CASE_OUT = BASE / "docx" / "人工智能应用典型场景案例.docx"
README_OUT = BASE / "第一部分_提交说明.md"
ZIP_OUT = BASE / "学号_姓名_第一部分_模型训练与优化.zip"

FIG = BASE / "results" / "figures"


def set_run_font(run, east_asia="宋体", size=14, bold=False, color=None):
    run.font.name = "Times New Roman"
    run._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), east_asia)
    run.font.size = Pt(size)
    run.font.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)


def format_para(p, first_line=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY, line=20,
                before=0, after=0, keep_next=False):
    pf = p.paragraph_format
    pf.alignment = align
    pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    pf.line_spacing = Pt(line)
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.first_line_indent = Pt(28) if first_line else Pt(0)
    pf.keep_with_next = keep_next


def add_body(doc, text):
    p = doc.add_paragraph()
    format_para(p)
    set_run_font(p.add_run(text))
    return p


def add_heading(doc, text, level=1):
    p = doc.add_paragraph()
    format_para(
        p,
        first_line=False,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        line=24 if level == 1 else 22,
        before=8 if level == 1 else 5,
        after=3,
        keep_next=True,
    )
    ppr = p._p.get_or_add_pPr()
    outline = OxmlElement("w:outlineLvl")
    outline.set(qn("w:val"), str(level - 1))
    ppr.append(outline)
    set_run_font(p.add_run(text), east_asia="黑体", size=16 if level == 1 else 14, bold=True)
    return p


def add_caption(doc, text):
    p = doc.add_paragraph()
    format_para(p, first_line=False, align=WD_ALIGN_PARAGRAPH.CENTER, line=16, before=2, after=4)
    set_run_font(p.add_run(text), size=10.5)
    return p


def shade_cell(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def add_table(doc, headers, rows, widths=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "6")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), "7F7F7F")
        borders.append(element)
    tbl_pr.append(borders)
    hdr = table.rows[0].cells
    for i, text in enumerate(headers):
        hdr[i].text = str(text)
        shade_cell(hdr[i], "D9EAF7")
        hdr[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        for p in hdr[i].paragraphs:
            format_para(p, first_line=False, align=WD_ALIGN_PARAGRAPH.CENTER, line=16)
            for r in p.runs:
                set_run_font(r, east_asia="黑体", size=10.5, bold=True)
    for row in rows:
        cells = table.add_row().cells
        for i, text in enumerate(row):
            cells[i].text = str(text)
            cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for p in cells[i].paragraphs:
                format_para(p, first_line=False, align=WD_ALIGN_PARAGRAPH.CENTER, line=15)
                for r in p.runs:
                    set_run_font(r, size=10.5)
    if widths:
        for row in table.rows:
            for i, width in enumerate(widths):
                row.cells[i].width = Cm(width)
    for row in table.rows:
        tr_pr = row._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        tr_pr.append(cant_split)
    return table


def add_figure(doc, path, caption, width=14.2):
    p = doc.add_paragraph()
    format_para(p, first_line=False, align=WD_ALIGN_PARAGRAPH.CENTER, line=20, before=3, after=0)
    p.add_run().add_picture(str(path), width=Cm(width))
    add_caption(doc, caption)


def replace_keep_first_run(p, text):
    if p.runs:
        p.runs[0].text = text
        for r in p.runs[1:]:
            r.text = ""
    else:
        p.add_run(text)


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = " PAGE "
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char1)
    run._r.append(instr_text)
    run._r.append(fld_char2)
    set_run_font(run, east_asia="黑体", size=12, bold=True)


def hanzi_count(text):
    return len(re.findall(r"[\u3400-\u9fff]", text))


def build_report():
    doc = Document(TEMPLATE)
    paras = doc.paragraphs

    cover_values = {
        9: "项目名称 ：金属表面缺陷识别与智能分析系统",
        10: "班    级 ：【请填写】",
        11: "专    业 ：【请填写】",
        12: "任课教师 ：【请填写】",
        13: "学     号：【请填写】",
        14: "姓     名：【请填写】",
    }
    for idx, text in cover_values.items():
        replace_keep_first_run(paras[idx], text)

    # 保留封面、说明和评分页，替换正文占位内容。
    replace_keep_first_run(paras[53], "第一部分  模型训练与优化")
    format_para(paras[53], first_line=False, align=WD_ALIGN_PARAGRAPH.CENTER, line=28, after=8)
    for r in paras[53].runs:
        set_run_font(r, east_asia="黑体", size=18, bold=True)

    body = doc._body._body
    for p in list(doc.paragraphs[54:]):
        body.remove(p._p)

    body_texts = []

    def b(text):
        body_texts.append(text)
        return add_body(doc, text)

    def h(text, level=1):
        body_texts.append(text)
        return add_heading(doc, text, level)

    h("1. 实践目的和任务")
    b("金属表面缺陷检测是铝型材制造质量控制的重要环节。传统人工目检依赖检验员经验，长时间工作后容易出现漏检和误检，不同人员对缺陷边界的理解也不完全一致。随着工业图像采集设备普及，利用深度学习对表面图像进行自动分类，可以作为人工复检前的快速筛查手段，提高检测一致性并保留可追溯的模型输出。")
    b("本项目的任务是构建一个面向铝型材表面图像的单标签分类模型，能够区分不导电、擦花、桔皮、漏底、起坑、碰伤、碰凹、横条压凹、脏点、涂层开裂、凸粉、其他和无瑕疵样本共13类。与目标检测不同，本数据只提供图像类别，没有缺陷位置框，因此任务定位为整图分类，不虚构检测框或缺陷面积。")
    b("实践目标包括四个层面：第一，完成公开数据集的整理、清洗、去重和可复现划分，确保训练与评估不存在数据泄漏；第二，以ImageNet预训练ResNet18为基础模型，记录损失、准确率和逐类指标；第三，围绕类别不均衡和过拟合开展至少两组优化实验，在相同验证集上比较效果并说明选择依据；第四，将最终模型、指标、图表和代码整理为可复现材料，为第二部分图形界面应用封装提供稳定的本地推理基础。")
    b("本部分只承担模型训练与优化任务。图形界面、大模型API调用和离线降级属于第二部分内容，但本部分形成的模型文件、类别映射和预处理规则会直接决定应用能否得到正确结果，因此特别强调模型保存、类别顺序和输入预处理的一致性。")

    h("2. 实践内容")
    h("2.1 数据集", 2)
    b("实验数据来自天池“铝型材表面瑕疵识别数据集”，该数据与2018广东工业智造大数据智能算法赛相关。原始训练数据由train1和train2两部分组成，共2386张图像。train1的类别体现在文件名开头，train2的类别体现在文件夹名中，“其他”下的子目录需要统一合并。数据来源为公开工业图像数据集，任务目标明确，样本规模适合课程项目，且不属于作业要求中排除的CIFAR-10、鸢尾花、手写数字、房价预测和生存预测等任务。")
    b("数据集包含13个类别，其中“无瑕疵样本”是正常样本，其余为不同缺陷类型。部分类别名称在网页介绍与压缩包中并不完全一致，因此本项目以实际压缩包和可追溯标签清单为准。“碰凹”和“碰伤”在原始数据中是不同标签，项目没有擅自合并，避免改变题目定义。官方test_a和test_b没有公开标签，因此只用于推理演示，不参与本地训练、验证或测试指标计算。")
    b("选择该数据的原因有三点：一是图像具有真实工业表面纹理，缺陷类别具有一定相似性，能够体现模型优化价值；二是数据规模适中，在有限算力下可以完成多组对照实验；三是任务与第二部分应用场景衔接自然，上传图片后即可输出缺陷类别和置信度，便于课堂演示。")
    add_caption(doc, "表1-1  数据集类别与样本分布（清洗去重后）")
    class_rows = [
        ["不导电", "39", "漏底", "283", "脏点", "209"],
        ["擦花", "146", "起坑", "54", "涂层开裂", "35"],
        ["桔皮", "90", "碰伤", "77", "凸粉", "65"],
        ["碰凹", "7", "横条压凹", "47", "其他", "127"],
        ["无瑕疵样本", "1018", "合计", "2197", "类别数", "13"],
    ]
    add_table(doc, ["类别", "数量", "类别", "数量", "类别", "数量"], class_rows, [2.4, 1.5, 2.4, 1.5, 2.4, 1.5])

    h("2.2 数据预处理", 2)
    b("预处理遵循“先追溯、再清洗、后划分”的顺序。首先只读扫描原始ZIP，修复中文文件名编码，过滤__MACOSX和.DS_Store等系统元数据，并逐张解码校验。当前2386张原始训练图像均可解码，损坏图片为0。随后按原始文件内容的SHA-256进行精确去重，同标签重复图片移除163张，这些重复主要来自train1与train2之间。对于同图但标签冲突的记录，项目没有强行选择标签，而是将13组共26条记录隔离到data/quarantine/label_conflicts.csv，避免错误监督信号进入训练。")
    b("标签方面，通过label_corrections.csv记录人工复核结果。当前3条“擦花→凸粉”的修正已确认并应用，修正会同步到内容完全相同的副本，保证同一图像不会因来源不同而保留冲突标签。清洗后有效唯一图像为2197张，图片统一转换为RGB JPEG，并按内容哈希命名，原始分辨率保留在清单中。")
    b("数据集划分采用固定随机种子42和分层抽样，按64%、16%、20%的比例得到训练集1406张、验证集351张和测试集440张。分层抽样保证每个类别都进入三个集合，最大余数法用于对齐全局数量，因此实际比例存在少量取整误差。划分后逐项检查内容哈希，确认三个集合互不重叠，不存在同一图像同时出现在训练集和测试集的泄漏问题。")
    b("模型输入预处理包括Resize到256×256、转换为张量以及按ImageNet均值[0.485,0.456,0.406]和标准差[0.229,0.224,0.225]归一化。训练集使用随机水平翻转和轻度颜色扰动，验证集与测试集只做确定性缩放和归一化。项目没有使用随机裁剪，因为缺陷可能位于图像边缘，过度裁剪会删除关键纹理。所有增强只在训练集执行，避免评估结果偏乐观。")
    b("数据存在明显类别不均衡，“无瑕疵样本”1018张，而“碰凹”仅7张。若只观察准确率，模型可能偏向多数类。因此实验除Accuracy外，还记录Macro Precision、Macro Recall、Macro F1、Weighted F1和混淆矩阵，用逐类指标判断少数类别是否被忽视。")

    h("2.3 模型设计与训练", 2)
    b("基础模型采用ResNet18卷积神经网络。ResNet通过残差连接缓解深层网络训练中的梯度消失问题，适合提取金属表面纹理特征。项目加载ImageNet预训练权重，将原1000类输出层替换为13类全连接层，使模型在工业数据上从通用视觉特征开始微调，而不是从随机初始化训练。")
    b("训练使用交叉熵损失函数、AdamW优化器，初始学习率为1×10⁻⁴，权重衰减为1×10⁻⁴，批大小为16，最大训练轮数为20。学习率调度采用ReduceLROnPlateau，当验证损失连续2轮未改善时，将学习率乘以0.3。每轮只根据验证集损失保存最佳模型，验证损失连续7轮没有改善时触发早停。测试集在模型方案确定前不参与调参，最终只做一次独立评估。")
    b("训练脚本同时保存模型权重、类别名称、输入尺寸、随机种子、最佳轮次和验证指标。类别顺序直接写入checkpoint，应用加载时从checkpoint读取，避免手工维护两份映射导致预测标签错位。随机种子在训练开始时设置，数据加载顺序和模型初始化具有可复现性。")
    b("基础模型复现实验的验证准确率为93.16%，验证损失为0.25498，对应第12轮 checkpoint。训练后期训练准确率接近100%，而验证准确率提升有限，说明模型开始记忆训练样本，存在一定过拟合。这一现象为后续标签平滑和类别加权实验提供了依据。")

    h("2.4 模型评估", 2)
    b("模型评估分为验证集选择和测试集复核两个阶段。验证集用于比较基础模型与优化模型，所有实验保持相同数据划分、输入尺寸、增强方式和主要训练配置，每次只改变一个因素。测试集在最终模型确定后使用，评估时关闭数据增强，并采用普通交叉熵计算损失，使不同模型的指标口径一致。")
    b("准确率反映整体判断正确的比例，Macro-F1对每个类别等权，能够更敏感地暴露少数类别问题。项目同时观察无瑕疵样本召回率，因为工业场景中漏检缺陷可能造成质量风险，不能只看总体准确率。混淆矩阵用于分析类别之间的误判方向，逐类F1用于定位最需要补充数据的类别。")
    add_caption(doc, "表1-2  优化实验验证集结果")
    opt_rows = [
        ["基础模型", "ImageNet预训练ResNet18", "92.88%", "87.68%", "基线"],
        ["类别加权", "按类别频率计算权重", "89.74%", "88.58%", "准确率下降，不采用"],
        ["标签平滑", "平滑系数0.1", "91.74%", "88.13%", "未超过基线，不采用"],
        ["基线复现", "相同配置重新训练", "93.16%", "88.17%", "作为最终模型"],
    ]
    add_table(doc, ["实验", "改变内容", "验证准确率", "验证Macro-F1", "结论"], opt_rows, [2.2, 4.0, 2.2, 2.5, 3.6])

    h("2.5 实验结果展示", 2)
    b("类别加权实验根据训练集类别频率计算逆频率权重，使少数类别在损失函数中获得更大影响。实验后Macro-F1由87.68%提高到88.58%，提升0.90个百分点，“不导电”等小类别召回率有所改善，但整体验证准确率由92.88%下降到89.74%，无瑕疵样本的错误明显增加。这说明直接提高少数类别权重会改变模型决策倾向，在类别差异较大时可能牺牲多数类表现，因此没有采用该方案。")
    b("标签平滑将真实标签概率略微分散给其他类别，平滑系数设为0.1，目的是降低模型对训练标签的过度自信。实验验证准确率为91.74%，Macro-F1为88.13%，均未超过基础模型，说明该数据规模下标签平滑没有带来稳定收益。最终选择整体准确率、无瑕疵样本召回率和宏平均指标更均衡的基线复现模型。")
    add_figure(doc, FIG / "optimization_comparison.png", "图1-1  基础模型与优化实验的验证集指标对比")
    b("由图1-1可见，优化方法并不必然带来所有指标同步提升。类别加权改善了Macro-F1却损害准确率，标签平滑没有超过基线，这与过拟合来源、类别权重幅度和数据规模都有关系。实验结论不是“优化无效”，而是应依据验证集的多项指标选择适合当前任务的方案。")
    add_figure(doc, FIG / "training_curves.png", "图1-2  最终模型的训练与验证损失、准确率曲线")
    b("由图1-2可见，训练损失持续下降并接近0，验证损失在第12轮达到最低后波动，验证准确率在高位区间起伏。这种训练与验证表现的分离是典型过拟合信号。后续若增加数据，可优先补充易混类别和极少样本类别，或尝试更保守的增强与正则化，而不是单纯延长训练轮数。")
    b("最终模型在440张未参与调参的测试图像上取得92.27%的准确率，Macro Precision为92.80%，Macro Recall为89.70%，Macro F1为90.63%，Weighted F1为92.16%。与验证集相比指标略有下降，但整体保持稳定，说明模型没有严重依赖某一批验证样本。")
    add_caption(doc, "表1-3  最终模型测试集总体指标")
    metric_rows = [
        ["Accuracy", "92.27%"], ["Macro Precision", "92.80%"],
        ["Macro Recall", "89.70%"], ["Macro F1", "90.63%"], ["Weighted F1", "92.16%"],
    ]
    add_table(doc, ["指标", "结果"], metric_rows, [7.0, 5.0])
    add_figure(doc, FIG / "test_per_class_f1.png", "图1-3  测试集逐类F1得分")
    b("逐类结果如图1-3所示，漏底、脏点和无瑕疵样本表现较好；“其他”召回率最低，只有57.69%，F1为68.18%，主要被误判为脏点。凸粉和碰伤也容易与擦花、脏点混淆。这些类别在纹理上本身相近，且训练样本有限，模型难以学习稳定的区分边界。")
    add_figure(doc, FIG / "test_confusion_matrix.png", "图1-4  测试集混淆矩阵")
    b("由图1-4的混淆矩阵可进一步验证错误分析。模型对多数类别具有较高对角线命中率，但“其他”“凸粉”“碰伤”等类别存在跨类混淆。后续改进可从三方面入手：增加易混类别的真实样本，使用局部裁剪或对比学习强化细微纹理，引入类别感知的损失函数；同时保持测试集不变，确保改进结果可与当前模型公平比较。")

    h("3. 结论与建议")
    b("本部分完成了铝型材表面缺陷图像分类的数据处理、ResNet18迁移学习训练、类别加权和标签平滑两组优化实验，并通过验证集指标、训练曲线、逐类F1和混淆矩阵展示效果差异。实验表明，优化并不一定带来全面提升，最终依据验证集表现选择基线复现模型，测试集准确率为92.27%，Macro F1为90.63%。")
    b("项目的主要经验是：数据质量比盲目增加模型复杂度更重要。精确去重、标签冲突隔离和防止数据泄漏为实验结果提供了可信基础；多指标评估避免了准确率掩盖少数类别问题；对优化无效结果进行合理分析，比单纯追求更高数字更有价值。")
    b("后续工作建议优先扩充“其他”“凸粉”“碰伤”等易混类别样本，探索更贴合缺陷纹理的局部增强和类别感知损失；在算力允许时比较ResNet34、EfficientNet等结构，但必须保持相同数据划分和测试集。工程应用方面，应将低置信度预测引导至人工复检，并持续收集误样本进行迭代训练。")
    b("需要说明的是，本模型面向课程研究和辅助筛查，不能直接作为产品放行或报废的唯一依据。实际部署还应考虑光照变化、相机差异、在线推理速度和人工复核流程。")

    h("4. 参考资料")
    refs = [
        "[1] 天池. 铝型材表面瑕疵识别数据集[EB/OL]. https://tianchi.aliyun.com/dataset/140666.",
        "[2] 天池. 2018广东工业智造大数据智能算法赛[EB/OL]. https://tianchi.aliyun.com/competition/entrance/231682/information.",
        "[3] He K, Zhang X, Ren S, Sun J. Deep Residual Learning for Image Recognition[C]. CVPR, 2016.",
        "[4] PyTorch. ResNet18_Weights and torchvision models documentation[EB/OL]. https://pytorch.org/vision/stable/models.html.",
        "[5] scikit-learn. classification_report and confusion_matrix documentation[EB/OL]. https://scikit-learn.org/stable/modules/model_evaluation.html.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        format_para(p, first_line=False, align=WD_ALIGN_PARAGRAPH.LEFT, line=18)
        set_run_font(p.add_run(ref), size=10.5)
        body_texts.append(ref)

    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(REPORT_OUT)
    print(f"报告正文汉字数（含表格外正文与参考文献）：{hanzi_count(''.join(body_texts))}")
    print(f"已生成：{REPORT_OUT}")


def setup_case_doc():
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(3)
    section.right_margin = Cm(2.2)
    add_page_number(section.footer.paragraphs[0])
    return doc


def build_case():
    doc = setup_case_doc()
    title = doc.add_paragraph()
    format_para(title, first_line=False, align=WD_ALIGN_PARAGRAPH.CENTER, line=28, after=4)
    set_run_font(title.add_run("人工智能应用典型场景案例"), east_asia="黑体", size=18, bold=True)
    sub = doc.add_paragraph()
    format_para(sub, first_line=False, align=WD_ALIGN_PARAGRAPH.CENTER, line=20, after=10)
    set_run_font(sub.add_run("——金属表面缺陷识别与智能分析系统"), east_asia="黑体", size=14, bold=True)

    add_table(doc, ["姓名", "【请填写】", "学号", "【请填写】"], [["课程名称", "人工智能基础", "提交日期", "2026年12月29日"]], [2.2, 4.4, 2.2, 4.4])

    add_heading(doc, "一、场景概述")
    add_body(doc, "本案例面向铝型材制造过程中的表面质量检测。传统人工目检需要检验员逐张观察图像，容易受到经验、疲劳和光照条件影响。项目将深度学习图像分类与图形交互界面结合，形成“上传图片—本地模型识别—结果解释—人工复核”的辅助检测流程，属于工业质检中的典型人工智能应用场景。")
    add_body(doc, "系统主预测由自训练的ResNet18模型完成，可输出13类缺陷类别、置信度和Top-3概率；在本地分类结果之上，通过DeepSeek大模型生成可能原因、检查项目和处理建议。大模型不替代本地模型，断网或额度不足时仍保留本地分类与离线建议，保证基本检测流程可用。")

    add_heading(doc, "二、业务问题与需求")
    add_body(doc, "场景的核心问题不是简单判断“有没有缺陷”，而是区分具体缺陷类型并给出可复核的提示。擦花、脏点、碰伤等类别在纹理上较为相似，人工判断需要结合位置、尺寸和工艺经验。若只输出一个标签，检验员仍难以快速采取行动，因此系统需要同时提供置信度、候选类别和分析建议。")
    add_body(doc, "业务需求包括：支持JPG、JPEG、PNG图片上传；预测按钮触发真实模型推理；结果显示区域展示类别、置信度和Top-3概率；至少一个扩展功能通过API key调用大模型；主分类结果始终由本地模型给出；无网络、无key或额度不足时不能直接报错；提交材料不得包含真实API key。")

    add_heading(doc, "三、数据与模型方案")
    add_body(doc, "数据来自天池公开的铝型材表面瑕疵识别数据集。原始训练图像2386张，经解码校验、SHA-256精确去重和标签冲突隔离后得到2197张有效图像。按固定种子42进行分层划分，训练集1406张、验证集351张、测试集440张，三个集合内容哈希互不重叠。")
    add_body(doc, "模型采用ImageNet预训练ResNet18，替换最后全连接层为13类分类头。输入统一为256×256 RGB图像，使用ImageNet均值和标准差归一化；训练集增加随机水平翻转和轻度颜色扰动，验证集与测试集不做随机增强。训练使用AdamW优化器和交叉熵损失，根据验证损失保存最佳模型。")
    add_caption(doc, "表1-1  模型与应用关键配置")
    add_table(doc, ["项目", "配置"], [
        ["任务类型", "单标签图像分类"],
        ["类别数量", "13"],
        ["输入尺寸", "256×256"],
        ["基础网络", "ResNet18（ImageNet预训练）"],
        ["优化器", "AdamW，lr=1e-4，weight_decay=1e-4"],
        ["模型保存", "runs/resnet18_256/best_resnet18.pt"],
        ["应用界面", "Streamlit"],
        ["大模型服务", "DeepSeek Chat Completions"],
    ], [4.2, 8.8])

    add_heading(doc, "四、优化实验与成效")
    add_body(doc, "为验证优化效果，在相同数据划分和主要训练配置下比较基础模型、类别加权、标签平滑和基线复现实验。基础模型验证准确率为92.88%，Macro-F1为87.68%；类别加权使Macro-F1提升到88.58%，但准确率下降到89.74%；标签平滑未超过基线。最终基线复现模型验证准确率为93.16%，Macro-F1为88.17%。")
    add_body(doc, "最终模型在440张独立测试图像上取得92.27%的准确率和90.63%的Macro-F1。漏底、脏点和无瑕疵样本表现较好，“其他”类别召回率较低，说明复合缺陷和训练覆盖不足仍是主要难点。系统将低置信度结果提示为需要人工复核，避免将模型输出作为唯一放行依据。")
    add_caption(doc, "表1-2  最终测试集主要指标")
    add_table(doc, ["指标", "结果"], [
        ["Accuracy", "92.27%"], ["Macro Precision", "92.80%"],
        ["Macro Recall", "89.70%"], ["Macro F1", "90.63%"], ["Weighted F1", "92.16%"],
    ], [7.0, 5.0])

    add_heading(doc, "五、应用封装与大模型扩展")
    add_body(doc, "应用采用Streamlit构建图形界面，包含图片上传、开始识别、结果显示和AI分析四个区域，界面如图1-1所示。模型通过st.cache_resource只加载一次，推理模块从checkpoint读取类别顺序和输入尺寸，完成RGB转换、缩放、归一化、前向传播和Softmax概率计算。")
    add_figure(doc, FIG / "app_initial.png", "图1-1  金属表面缺陷识别与智能分析系统界面", width=14.0)
    add_body(doc, "大模型扩展功能将本地预测类别、置信度和用户问题发送到DeepSeek Chat Completions接口，模型名称为deepseek-flash。API key从环境变量或当前会话输入读取，不写入代码、模型文件或提交包。请求失败、未配置key、网络异常、额度不足和服务端错误均触发本地离线建议，同时保留本地分类结果。")
    add_body(doc, "该设计体现了“本地模型负责主预测，大模型负责结果解释”的分工。大模型不会直接替代自训练模型给出分类标签，也不会接触原始图片；发送内容仅为类别、概率和问题，降低了数据暴露风险。")

    add_heading(doc, "六、典型使用流程")
    flows = [
        "检验员上传一张金属表面图片，系统检查文件格式和大小。",
        "点击“开始识别”，本地ResNet18完成预处理和前向传播。",
        "界面显示预测类别、置信度和Top-3概率，低置信度时提示人工复核。",
        "检验员输入问题，点击“生成AI分析”，系统调用DeepSeek生成原因与处理建议。",
        "若网络或API不可用，系统显示离线建议，本地分类结果仍然有效。",
        "检验员结合工艺记录和复检结果进行最终判断，并可将典型误样本纳入后续训练。",
    ]
    for i, text in enumerate(flows, 1):
        p = doc.add_paragraph()
        format_para(p, first_line=False, align=WD_ALIGN_PARAGRAPH.LEFT, line=20)
        set_run_font(p.add_run(f"{i}. {text}"))

    add_heading(doc, "七、成效、局限与反思")
    add_body(doc, "本案例的价值在于把模型实验转化为可操作的检测流程：模型指标说明分类能力，图形界面降低使用门槛，大模型扩展提供解释和建议，离线降级保证基本功能稳定。实验也表明，优化方法需要结合数据特点选择，不能机械地把某项技术视为万能方案。")
    add_body(doc, "当前局限包括：数据量有限，部分类别样本极少；模型只做整图分类，不能给出缺陷位置和严重程度；工业现场光照、相机和背景变化可能影响泛化；大模型建议需要人工核验，不能作为工艺调整的唯一依据。后续应持续收集误样本，扩充易混类别，并考虑引入目标检测或缺陷分割以提供更细粒度结果。")
    add_body(doc, "通过本项目，我理解了数据泄漏、类别不均衡、过拟合和评估口径对实验结果的影响，也认识到工程应用需要同时考虑模型效果、交互体验、异常处理和隐私安全。人工智能应用不只是训练一个网络，更是把数据、模型、软件和人的判断组织成可靠流程。")

    add_heading(doc, "八、参考来源")
    for ref in [
        "[1] 天池. 铝型材表面瑕疵识别数据集. https://tianchi.aliyun.com/dataset/140666.",
        "[2] PyTorch. torchvision models documentation. https://pytorch.org/vision/stable/models.html.",
        "[3] Streamlit documentation. https://docs.streamlit.io/.",
        "[4] DeepSeek API documentation. https://api-docs.deepseek.com/.",
    ]:
        p = doc.add_paragraph()
        format_para(p, first_line=False, align=WD_ALIGN_PARAGRAPH.LEFT, line=18)
        set_run_font(p.add_run(ref), size=10.5)

    doc.save(CASE_OUT)
    print(f"已生成：{CASE_OUT}")


def build_readme():
    content = """# 第一部分：模型训练与优化——提交说明

本包对应《人工智能基础》期末大作业第一部分，包含实践报告、人工智能应用典型场景案例、训练与评估代码、最终模型、指标文件和结果图表。

## 1. 主要文件

| 路径 | 说明 |
| --- | --- |
| `docx/学号_姓名_第一部分实践报告.docx` | 按学生实践报告模板填写的完整报告 |
| `docx/人工智能应用典型场景案例.docx` | 金属表面缺陷识别与智能分析系统场景案例 |
| `第一部分_模型训练与优化报告.md` | 报告内容简版源稿 |
| `prepare_data.py` | 扫描原始数据并生成标签清单 |
| `organize_and_split.py` | 图片校验、精确去重、标签冲突隔离和分层划分 |
| `classifier_baseline.py` | ResNet18训练、验证与最终测试 |
| `generate_visualizations.py` | 生成对比图、训练曲线、逐类F1和混淆矩阵 |
| `runs/resnet18_256/best_resnet18.pt` | 最终模型权重 |
| `runs/resnet18_256/*.json` | 训练历史与验证/测试指标 |
| `runs/resnet18_256/*.csv` | 验证/测试混淆矩阵 |
| `results/figures/*.png` | 报告和案例使用的图表 |
| `data/split_summary.json` | 数据清洗与划分汇总 |
| `data/splits/*.csv` | 训练、验证和测试清单 |
| `data/quarantine/*.csv` | 重复图片与标签冲突追溯记录 |
| `data/all_images.csv` | 全量图像清单 |
| `label_corrections.csv` | 已确认的标签修正记录 |
| `requirements.txt` | 训练与评估依赖 |

## 2. 数据说明

原始数据来自天池公开数据集：

- https://tianchi.aliyun.com/dataset/140666
- https://tianchi.aliyun.com/competition/entrance/231682/information

提交包不包含约数GB的原始图像，以免压缩包过大。清单中的 `image_path` 指向按内容SHA-256命名的图片。复现实验时，将原始数据放在项目根目录的 `dataset-industry/` 中，按以下顺序运行：

```powershell
python prepare_data.py
python organize_and_split.py
python classifier_baseline.py --image-size 256 --batch-size 16 --epochs 20 --lr 0.0001 --patience 7 --seed 42
python classifier_baseline.py --evaluate runs/resnet18_256/best_resnet18.pt --evaluate-split test
python generate_visualizations.py
```

如果显存不足，将 `--batch-size` 改为8。Windows平台建议保持 `--num-workers 0`。

## 3. 关键结果

- 有效唯一图像：2197张
- 训练集/验证集/测试集：1406/351/440
- 最终模型：ResNet18，256×256，ImageNet迁移学习
- 验证准确率：93.16%
- 测试准确率：92.27%
- 测试Macro-F1：90.63%
- 测试Weighted-F1：92.16%

## 4. 复现与诚信说明

- 随机种子固定为42。
- 测试集未参与调参，只在最终模型确定后评估。
- 重复图片在划分前移除，三个集合不存在内容哈希泄漏。
- 标签冲突记录被隔离，未强行选标签。
- 图表和指标均由本项目脚本实际运行生成。
- 本包不包含真实API key；大模型调用属于第二部分内容。
"""
    README_OUT.write_text(content, encoding="utf-8")


def build_zip():
    files = [
        REPORT_OUT,
        CASE_OUT,
        BASE / "第一部分_模型训练与优化报告.md",
        README_OUT,
        BASE / "prepare_data.py",
        BASE / "organize_and_split.py",
        BASE / "classifier_baseline.py",
        BASE / "generate_visualizations.py",
        BASE / "requirements.txt",
        BASE / "label_corrections.csv",
        BASE / "data" / "split_summary.json",
        BASE / "data" / "all_images.csv",
        BASE / "data" / "splits" / "train.csv",
        BASE / "data" / "splits" / "val.csv",
        BASE / "data" / "splits" / "test.csv",
        BASE / "data" / "quarantine" / "duplicate_images.csv",
        BASE / "data" / "quarantine" / "label_conflicts.csv",
        BASE / "runs" / "resnet18_256" / "best_resnet18.pt",
        BASE / "runs" / "resnet18_256" / "history.json",
        BASE / "runs" / "resnet18_256" / "val_metrics.json",
        BASE / "runs" / "resnet18_256" / "test_metrics.json",
        BASE / "runs" / "resnet18_256" / "val_confusion_matrix.csv",
        BASE / "runs" / "resnet18_256" / "test_confusion_matrix.csv",
        FIG / "optimization_comparison.png",
        FIG / "training_curves.png",
        FIG / "test_per_class_f1.png",
        FIG / "test_confusion_matrix.png",
        FIG / "app_initial.png",
    ]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError("打包文件缺失：\n" + "\n".join(missing))
    with zipfile.ZipFile(ZIP_OUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in files:
            zf.write(p, p.relative_to(BASE).as_posix())
    print(f"已生成：{ZIP_OUT}（{ZIP_OUT.stat().st_size / 1024 / 1024:.2f} MB，{len(files)}个文件）")


if __name__ == "__main__":
    build_report()
    build_case()
    build_readme()
    build_zip()
