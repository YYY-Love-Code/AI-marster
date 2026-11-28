"""07_build_chinese.py - Chinese reading versions of the report and slides.

The English report and deck are the academic deliverables; these two files are
a parallel Chinese reading version with the same structure, the same figures
and the same measured numbers.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image as PILImage
from pptx import Presentation
from pptx.oxml import parse_xml
from pptx.oxml.ns import qn as pqn
from pptx.dml.color import RGBColor as PRGB
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches as In, Pt as PPt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a2_config import CLASS_NAMES, CLASS_SHORT, FIG, RESULTS, SUBMISSION  # noqa: E402

OUT_DOC = SUBMISSION / "WQF7009_YANG_YUYANG_26060369_Assignment2_Report_中文版.docx"
OUT_PPT = SUBMISSION / "WQF7009_YANG_YUYANG_26060369_Assignment2_Slides_中文版.pptx"

M = json.loads((RESULTS / "model_metrics.json").read_text(encoding="utf-8"))
INV = json.loads((RESULTS / "dataset_inventory.json").read_text(encoding="utf-8"))
DUP = json.loads((RESULTS / "duplicate_analysis.json").read_text(encoding="utf-8"))
CASES = json.loads((RESULTS / "case_register.json").read_text(encoding="utf-8"))
EM = json.loads((RESULTS / "explanation_metrics.json").read_text(encoding="utf-8"))
CM = np.array(M["confusion_matrix"], dtype=int)
ORDER = [k for k in ("A", "B", "C", "D") if k in CASES]
FN = int(CM[0, 2] + CM[1, 2] + CM[3, 2])
FP = int(CM[2, 0] + CM[2, 1] + CM[2, 3])
TYPE_CONF = int(CM[0, 1] + CM[0, 3] + CM[1, 0] + CM[1, 3]
                + CM[3, 0] + CM[3, 1])
RHO = np.mean([EM["cases"][k]["lrp_gradcam_spearman"] for k in ORDER])
DEL_L = np.mean([EM["cases"][k]["lrp_ablation"]["deletion_auc"] for k in ORDER])
DEL_G = np.mean([EM["cases"][k]["gradcam_ablation"]["deletion_auc"] for k in ORDER])
INS_L = np.mean([EM["cases"][k]["lrp_ablation"]["insertion_auc"] for k in ORDER])
INS_G = np.mean([EM["cases"][k]["gradcam_ablation"]["insertion_auc"] for k in ORDER])
INB_L = np.mean([EM["cases"][k]["lrp_region"]["inside_brain_fraction"] for k in ORDER])
INB_G = np.mean([EM["cases"][k]["gradcam_region"]["inside_brain_fraction"] for k in ORDER])
S = EM["sanity"]

CN = {"glioma_tumor": "胶质瘤", "meningioma_tumor": "脑膜瘤",
      "no_tumor": "无肿瘤", "pituitary_tumor": "垂体瘤"}


def cn(i):
    return CN[CLASS_NAMES[i]]


# ==========================================================================
# Chinese DOCX
# ==========================================================================
doc = Document()
sec = doc.sections[0]
sec.left_margin = sec.right_margin = Inches(0.85)
sec.top_margin = sec.bottom_margin = Inches(0.8)
style = doc.styles["Normal"]
style.font.name = "Microsoft YaHei"
style.font.size = Pt(10.5)
style.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
for h in ("Heading 1", "Heading 2", "Heading 3"):
    st = doc.styles[h]
    st.font.name = "Microsoft YaHei"
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    st.font.color.rgb = RGBColor(0x15, 0x3A, 0x5B)


def p(text, size=10.5, bold=False, italic=False, align=None, after=6):
    q = doc.add_paragraph()
    r = q.add_run(text)
    r.font.size = Pt(size); r.bold = bold; r.italic = italic
    r.font.name = "Microsoft YaHei"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    if align:
        q.alignment = align
    q.paragraph_format.space_after = Pt(after)
    q.paragraph_format.line_spacing = 1.28
    return q


def h1(t):
    q = doc.add_paragraph(style="Heading 1")
    q.add_run(t)
    q.paragraph_format.space_before = Pt(14)
    q.paragraph_format.space_after = Pt(6)


def h2(t):
    q = doc.add_paragraph(style="Heading 2")
    q.add_run(t)
    q.paragraph_format.space_before = Pt(10)
    q.paragraph_format.space_after = Pt(4)


def cap(t):
    p(t, 8.5, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=10)


def fig(name, caption, width=6.4):
    q = doc.add_paragraph()
    q.alignment = WD_ALIGN_PARAGRAPH.CENTER
    q.add_run().add_picture(str(FIG / name), width=Inches(width))
    q.paragraph_format.space_after = Pt(3)
    cap(caption)


def tbl(headers, rows, caption=None, widths=None):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, htxt in enumerate(headers):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(str(htxt))
        r.bold = True; r.font.size = Pt(9)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        shd = OxmlElement("w:shd")
        shd.set(qn("w:fill"), "153A5B")
        c._tc.get_or_add_tcPr().append(shd)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.size = Pt(9)
            r.font.name = "Microsoft YaHei"
            r._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    if caption:
        cap(caption)


p("作业二：脑部 MRI 分类与可解释性", 22, True,
  align=WD_ALIGN_PARAGRAPH.CENTER, after=4)
p("LRP 与 Grad-CAM 解释一个 VGG16 脑肿瘤分类模型", 13,
  align=WD_ALIGN_PARAGRAPH.CENTER, after=14)
p("姓名：YANG YUYANG    学号：26060369    课程：WQF7009 可解释人工智能",
  10, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
p("学期：2026/2027 第一学期    提交日期：2026 年 11 月 28 日",
  10, align=WD_ALIGN_PARAGRAPH.CENTER, after=14)
p("说明：本文是英文正式报告的中文阅读版，数据与图表完全一致；正式提交以英文版为准。",
  9, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=14)

h1("摘要")
p(f"本作业用两种「基于传播」的解释方法分析同一个四分类脑部 MRI 模型。数据集来自 "
  f"SartajBhuvaji 的 GitHub 仓库，共 {INV['total']:,} 张图像（胶质瘤、脑膜瘤、无肿瘤、垂体瘤），"
  f"按 05_lrp.py 的要求整理成小写 training/ 与 testing/ 目录。模型用 ImageNet 预训练的 VGG16，"
  f"冻结卷积部分，只重训最后两层全连接；在完整测试集 {M['test_n']} 张图像上准确率 "
  f"{M['accuracy']:.3f}、平衡准确率 {M['balanced_accuracy']:.3f}。随后对同一批图像、同一个模型、"
  f"同一个目标类别分别运行 LRP 和 Grad-CAM。四张测试图包括：一个高置信度正确病例、"
  f"一个把肿瘤判成无肿瘤的漏诊、一个置信度最低的正确阴性、一个肿瘤亚型混淆。"
  f"两张热力图在像素层面几乎不相关（平均 Spearman rho = {RHO:.2f}）：LRP 把正相关性放在"
  f"病灶边缘和颅骨上，病灶内部反而出现负相关；Grad-CAM 给出一片平滑的正向区域。"
  f"这说明模型很可能依赖高对比边界，而不是肿瘤内部组织。报告还用插入/删除曲线、"
  f"随机化检验和 sensitivity-n 检查解释是否真的依赖模型与标签。最大的局限是："
  f"数据集没有肿瘤标注、没有病人编号、没有扫描设备信息，而且 "
  f"{DUP['cross_split_groups']} 组重复图像同时出现在训练集和测试集，"
  f"因此定位精度和临床泛化能力都没有被验证。")

h1("1  引言")
p("MRI 是脑肿瘤检查的主要影像手段。卷积神经网络可以给出很高的分类准确率，"
  "但只给一个类别标签，医生不知道模型到底看了哪里，病人也听不懂结果意味着什么。"
  "课堂里反复强调的那句话在这里很直接：同一个预测，工程师问「它为什么会错」，"
  "医生问「它的理由和病理一致吗」，病人问「这对我意味着什么、下一步做什么」。"
  "热力图只能回答其中一类问题——哪些像素对这次输出贡献最大。它是一份「模型看了哪里」"
  "的线索，不是病灶，也不是诊断；而且准确率高的模型，解释不一定忠实。")
p("本次工作做三件事：按 05_lrp.py 实现 LRP；实现课堂讲过的 Grad-CAM 作为第二种方法；"
  "在同一个模型、同一张图、同一个目标类别上比较两者，并分别用病人能听懂的话"
  "和医生需要的技术语言把结果讲清楚。不做临床验证，不做肿瘤分割，不宣称诊断准确率。")

h1("2  数据集")
p(f"从指定仓库 master 分支下载 ZIP（commit 3ea9f4eae54c，访问日 2026-11-28），"
  f"共 {INV['total']:,} 张可读图像，训练 {INV['training']:,} 张、测试 {INV['testing']} 张，"
  f"全部保留，没有删除或改名类别文件夹。四类数量并不均衡：无肿瘤只有 395 张训练图，"
  f"另外三类各约 820 张。按文件内容做 SHA-1 检查，发现 {DUP['unique']:,} 张不重复图像、"
  f"{DUP['extra_copies']} 张重复副本；其中 {DUP['cross_split_groups']} 组同时出现在训练和测试里，"
  f"共 {DUP['cross_split_files']} 个文件，全部属于 no_tumor 类。也就是说，这个官方划分"
  f"并不完全独立，无肿瘤类的测试结果可能偏乐观。仓库没有提供病人编号、扫描参数、"
  f"肿瘤掩码或临床报告，所以无法核查病人层面的独立性，也无法验证定位是否准确。")
fig("fig_dataset_evidence.png", "图 1  下载与存储证据：来源、commit、压缩包校验和、本地目录树及文件数。")
fig("fig_inventory.png", "图 2  下载数据中各类别的训练/测试数量。", width=5.5)

h1("3  目录与加载")
p("源仓库是首字母大写的 Training/ 与 Testing/，05_lrp.py 读的是小写 training/ 与 testing/。"
  "把两个目录名改成小写后放到 xai-series/data/brain_mri/ 下，类别文件夹原样保留。"
  "另外修正了原始脚本的一处错误：它给 test_dataset 也传了 TRAIN_ROOT，"
  "这里改回 TEST_ROOT。两个 ImageFolder 的 class_to_idx 完全一致："
  "胶质瘤 0、脑膜瘤 1、无肿瘤 2、垂体瘤 3。")
p("测试集只用于最终评估，一次都没有参与训练或调参。选训练轮数时，"
  "是从训练集里划出 18% 做分层验证；确定轮数后再用全部训练图重训。"
  "但上面的重复图像问题依然存在，这是评估本身的局限。")
fig("fig_loader_evidence.png", "图 3  实际运行时的目录结构与加载输出。")

h1("4  模型与两种解释方法")
h2("4.1  模型")
p("网络就是 05_lrp.py 里的 VGG16：ImageNet 预训练权重，最后一层换成 4 类输出。"
  "卷积主干、自适应平均池化和第一层全连接保持预训练权重不动，"
  "把 4096 维特征缓存下来，只重训后两层全连接（20 轮，Adam 1e-4，"
  "类别加权交叉熵，batch 64）。这样做一是因为只有 CPU，"
  "二是完整保留 05_lrp.py 里 dense_to_conv 改写所依赖的层结构。"
  "输入统一缩放到 224×224 并做 ImageNet 归一化；因为特征被冻结，没有做数据增强。"
  "下面的 softmax 概率没有做校准，不能当成 validated 置信度。")
p(f"完整测试集结果：准确率 {M['accuracy']:.3f}，平衡准确率 {M['balanced_accuracy']:.3f}，"
  f"宏平均 F1 {M['classification_report']['macro avg']['f1-score']:.3f}。"
  f"混淆矩阵里有 {FN} 张肿瘤被判成无肿瘤，{FP} 张无肿瘤被判成肿瘤，"
  f"{TYPE_CONF} 张肿瘤亚型判错。胶质瘤最弱：100 张里 53 张被判成脑膜瘤。"
  f"训练集内部验证准确率 {M['validation_accuracy']:.3f}，测试却只有 {M['accuracy']:.3f}；"
  f"训练集内部的重复图像，以及源仓库 Training/ 与 Testing/ 之间明显的分布差异，"
  f"都是这个差距的原因。")
fig("fig_confusion_matrix.png", "图 4  完整测试集混淆矩阵（行=真实标签，列=预测类别，数字为张数）。",
    width=4.9)

h2("4.2  LRP：把输出分数一层层退回去")
p("从目标类别的输出分数出发，把它当作「相关性」，按每个神经元对下一层激活的贡献"
  "比例往回分配，一直分到输入像素。基础的 LRP-0 规则保证总相关性守恒；"
  "05_lrp.py 用的是分段复合规则：底层 LRP-gamma（偏正向贡献）、中层 LRP-epsilon"
  "（压掉噪声）、上层 LRP-0，池化层按平均池化处理，全连接层改写成等效卷积层。"
  "为让 z 规则的输入非负，报告里的实现把 ImageNet 归一化代数地折进第一层卷积："
  "权重除以通道标准差、偏置减去均值项、零填充换成均值填充，前向结果逐位一致，"
  "但反向传播看到的是 [0,1] 的原始像素。")
p(f"这里必须说清一个失败点：这套复合规则并不守恒。病例 A 的目标 logit 是 "
  f"{CASES['A']['logit_target']:.2f}，而落到图像像素上的相关性总和只有 "
  f"{CASES['A']['sum_relevance']:.2f}（{100*CASES['A']['conservation_ratio']:.1f}%）；"
  f"把常量填充/偏置单元也算上，也只有 {CASES['A']['sum_relevance_with_bias_padding']:.2f}。"
  f"原因是 epsilon 稳定项（每个预激活都加了 0.25×RMS(z)）和被 rho 变换过的偏置"
  f"吸收了大部分相关性。所以这张图只能当作「贡献排序」，不能当作 logit 的加法分解。"
  f"这也解释了后面 sensitivity-n 里 LRP 的相关性为什么不高。")
fig("fig_method_schematic.png", "图 5  两种基于传播的解释方法：作用在同一个模型、同一个目标类别上。")

h2("4.3  Grad-CAM：梯度加权的最后一层特征图")
p("第二种方法用课堂讲过的 Grad-CAM：对最后一个卷积层的每个通道，"
  "把目标 logit 对该通道的梯度在空间上取平均得到权重 alpha，"
  "再用 alpha 加权求和、过 ReLU、双线性放大到 224×224。ReLU 只保留支持该类别的证据，"
  "所以图里没有负向信息，数值也不具备可加性。它给的是一片平滑、容易读的粗定位，"
  "和 LRP 的细粒度带符号图正好互补。")
p("两者不能比原始数值：一个有正负、一个是 14×14 放大上来的正值图。"
  "比较时统一使用秩相关、前 10% 区域重叠、以及同一种「高斯模糊」移除基线下的"
  "插入/删除曲线。")

h2("4.4  四个病例")
tbl(["病例", "文件", "真实标签", "模型预测", "P(预测类)", "选它的原因"],
    [[k, Path(CASES[k]["path"]).name, cn(CASES[k]["true"]), cn(CASES[k]["pred"]),
      f"{CASES[k]['p_pred']:.3f}", CASES[k]["reason"]] for k in ORDER],
    "表 1  病例登记表，全部来自测试集。两张热力图解释的都是「预测类别」。",
    [0.5, 1.25, 0.85, 0.85, 0.75, 2.4])
for i, k in enumerate(ORDER):
    c = CASES[k]
    h2(f"病例 {k}：{cn(c['true'])} → {cn(c['pred'])}")
    p(f"文件 {Path(c['path']).name}；P(预测类) = {c['p_pred']:.4f}，"
      f"目标 logit = {c['logit_target']:.2f}；解释目标 = {cn(c['target'])}（索引 {c['target']}）。")
    fig(f"fig_case_{k}.png",
        f"图 {6+i}  病例 {k}。左：原图；中：LRP（红支持 / 蓝反对）；右：Grad-CAM（越暖越支持）。")
    e = EM["cases"][k]
    p(f"两图的秩相关 rho = {e['lrp_gradcam_spearman']:.2f}；"
      f"正相关性落在脑部前景掩码内的比例：LRP "
      f"{100*e['lrp_region']['inside_brain_fraction']:.1f}%，Grad-CAM "
      f"{100*e['gradcam_region']['inside_brain_fraction']:.1f}%。"
      f"病灶位置只是作者肉眼看图的印象，没有专家标注，也没有临床医生复核，"
      f"因此不宣称定位准确。")
    if k == "A":
        p("这一例最值得看：LRP 的红色相关性沿病灶外缘和颅骨形成一条细带，"
          "病灶内部反而是蓝色负相关；Grad-CAM 则给出覆盖病灶及周围组织的一片暖色区域。"
          "也就是说，模型很可能主要在用高对比边界，而不是肿瘤内部组织——"
          "这是 LRP 这种带符号、像素级方法才能暴露出来的「走捷径」迹象。")
    if k == "B":
        fig("fig_case_B_missed_class.png",
            "图 11  病例 B 改为解释「被漏掉的真实类别」，与成对的 LRP/Grad-CAM 比较分开。")
        p("这是临床上代价最高的错误：明明是肿瘤，模型回答无肿瘤。"
          "上面两张图解释的是错误的预测类别；换成被漏掉的真实类别后，热力图明显不同，"
          "说明「解释哪个输出」本身就会改变结论。")

h1("5  把结果讲给两类人")
h2("5.1  医生对病人（病例 A）")
p("「我和您一起看了这张片子，也用了一个帮我们找图像规律的电脑程序。"
  "程序觉得这些改变最像某一类发现，并且把它最留意的地方标了出来。"
  "您看，左边是您的原片，中间和右边是电脑自己画的两张标记。」", after=8)
p("「中间这张里，暖红色表示『这块让电脑更确信它的判断』，"
  "蓝色表示『这块让它不那么确信』；右边这张颜色越暖，表示那块地方对电脑越重要。"
  "两张标记大致都指向片子里的同一处，这挺有用——说明电脑不是在看完全不相干的地方。"
  "不过两张长得不一样：一张很细，还把头的轮廓也描了出来；另一张是一团柔和的颜色。"
  "电脑程序这样很正常，也正因如此我要自己把整张片子读一遍。"
  "我得说清楚：这些颜色表示电脑看了哪里，不表示哪里已经被证实有病，"
  "不是诊断，也不是严重程度的高低。」", after=8)
p("「接下来是这样：我会完整读片，结合您的症状和以前的影像一起看。"
  "电脑的判断只是帮我决定要不要再仔细查一下——比如换一种扫描、复查一次，"
  "或者请专科医生一起看。电脑有时候会错，包括看起来和这张很像的片子。"
  "我们不会只凭它做治疗决定。下一步无论是什么，我们都会一起商量，"
  "我会先把结果向您解释清楚再做。」", after=8)
p("给病人看图时配的一句话：「这是您的 MRI 和电脑对同一张片子做的两种标记。"
  "颜色表示电脑用了哪些地方，不表示已经确认有肿瘤。"
  "医生会读完整张片子，再决定需不需要进一步检查。」", italic=True)
h2("5.2  数据科学家对医生（病例 A）")
p(f"模型对 image(73).jpg 输出{cn(CASES['A']['pred'])}"
  f"（softmax {CASES['A']['p_pred']:.3f}，目标 logit {CASES['A']['logit_target']:.2f}），"
  f"数据集标签为{cn(CASES['A']['true'])}，两种方法都解释预测类别。"
  f"LRP 把正相关性放在病灶边缘和颅骨，病灶内部出现负相关；"
  f"Grad-CAM 给出覆盖病灶的平滑区域。两图像素级秩相关只有 "
  f"{EM['cases']['A']['lrp_gradcam_spearman']:.2f}，"
  f"所以「同一片区域」只是肉眼尺度上的印象，不是测出来的重合。"
  f"这些是关于模型输出的事实。病灶是病理事实，感兴趣区域是模型注意力分布，两者不能混用。")
p(f"可靠性：{M['test_n']} 张测试图准确率 {M['accuracy']:.3f}、平衡准确率 "
  f"{M['balanced_accuracy']:.3f}；{FN} 例肿瘤被判成无肿瘤，{FP} 例无肿瘤被判成肿瘤。"
  f"概率没有校准；卷积主干是自然图像预训练后冻结的，未必适配 MRI；"
  f"数据没有设备、中心、病人信息，无法检查分布偏移；"
  f"{DUP['cross_split_groups']} 组重复图像跨训练/测试边界。"
  f"解释本身也是近似：LRP 的稳定项与显示裁剪会改变量级，Grad-CAM 的 14×14 图"
  f"分不开相邻结构。定位精度、校准、外部验证、人类使用效果都没有测。")
p("临床用法：把热力图当作「先看哪里」的提示；如果高亮落在颅骨、图像边缘，"
  "或者两种方法差别很大，或者片子看着异常而模型报无肿瘤，都应该提高警惕而不是被说服。"
  "真正用于临床前，需要独立的病人级外部队列、放射科医生画的肿瘤掩码、"
  "概率校准，以及「有/无解释」的前瞻性读片对比。本次没有任何临床医生复核过这些热力图。")

h1("6  讨论")
h2("6.1  主要发现")
p(f"四张图里两种方法的像素级平均秩相关只有 {RHO:.2f}，"
  f"但它们都会把视线引到病灶那一带。这不是小问题，而是本次最主要的发现："
  f"两种方法描述的是同一个决策的不同侧面。LRP 更适合查错——它揭示出一个"
  f"「边缘/颅骨主导、病灶内部为负」的模式，提示模型可能在走高对比边界的捷径；"
  f"Grad-CAM 更容易读，在删除像素的实验里排序也更有效，但看不到反证，"
  f"也分不开相邻结构。两种近似解释差到这个程度，就不能再拿「看起来一致」"
  f"当作解释可信的证据。")
h2("6.2  两种解释的量化对比与错误代价")
p(f"用同一张图的高斯模糊版本作为唯一的移除基线（课堂第 3 讲的模糊掩蔽，"
  f"第 6 讲提醒过移除方式会偏向定义相近的解释方法），"
  f"平均删除 AUC：LRP {DEL_L:.3f}、Grad-CAM {DEL_G:.3f}（越低越好）；"
  f"平均插入 AUC：LRP {INS_L:.3f}、Grad-CAM {INS_G:.3f}（越高越好）。"
  f"删除实验里 Grad-CAM 明显更好，插入实验两者接近。这和肉眼观察一致："
  f"LRP 排名靠前的是细碎的边界片段，删掉后网络还能用别处补上；"
  f"Grad-CAM 排前面的紧凑区域是分类器真正依赖的。")
p(f"区域内相关性：LRP 平均 {100*INB_L:.1f}% 的正相关性落在脑部前景掩码内，"
  f"Grad-CAM 是 {100*INB_G:.1f}%。这个掩码由 Otsu 阈值自动生成，"
  f"是可复现的解剖代理，不是肿瘤标注，只能说明「有没有把注意力放到脑外」，"
  f"不能说明定位准不准。")
fig("fig_ablation_curves.png", "图 12  四张病例图的插入/删除曲线均值，阴影为一个标准差；虚线是一次随机像素顺序。",
    width=6.2)
sh = S["model_randomisation_last_conv"]
sd = S["data_randomisation"]
p(f"随机化检验（第 6 讲，Adebayo 等）：随机化分类头与最后一组卷积后，"
  f"LRP 与原图的 rho = {sh['lrp_spearman']:.2f}，Grad-CAM = {sh['gradcam_spearman']:.2f}；"
  f"用打乱标签重训后，rho 分别为 {sd['lrp_spearman']:.2f} 和 "
  f"{sd['gradcam_spearman']:.2f}。解释确实随模型和标签结构改变，"
  f"没有出现「换个模型图还一样」的失败。")
fig("fig_sanity_checks.png", "图 13  随机化检验：相关越低，说明解释越依赖训练好的模型与标签结构。",
    width=5.1)
p(f"误诊后果：测试集上 {FN} 例肿瘤被判成无肿瘤（延误转诊与复查，代价最高，见病例 B），"
  f"{FP} 例无肿瘤被判成肿瘤（本次为零），{TYPE_CONF} 例肿瘤亚型判错"
  f"（治疗与预后不同，见病例 D）。零假阳性不能当成安全证明——"
  f"无肿瘤类恰恰是重复图像跨划分最严重的那一类。病例 C 是最勉强的一个正确阴性，"
  f"可以看到「排除肿瘤」这种结论建立在什么证据上。假阳性的后果（重复拍片、焦虑、"
  f"甚至有创检查）在这里只能作为风险讨论，不能演示。")
p("没有测量的：与专家标注的定位比对、概率校准、跨设备鲁棒性、人类使用效果研究。"
  "像 pointing game 这类需要真值框的指标故意没有报——作者自己画一个框"
  "并不是有效的临床参照。")

h1("7  结论")
p(f"同一个 VGG16、同一批图、同一个目标类别，LRP 与 Grad-CAM 给出的答案并不相同。"
  f"LRP 显示正相关性沿病灶外缘与颅骨分布、病灶内部出现负相关，"
  f"提示模型依赖高对比边界；Grad-CAM 给出一片较粗的正向区域。"
  f"两者在像素级几乎不相关（平均 rho {RHO:.2f}），所以它们不是相互印证，"
  f"而是回答同一个问题的两种不同方式。对病人要说人话、讲清颜色不是诊断、"
  f"说明医生会复核并决定下一步；对医生要给出类别分数、混淆矩阵、已知错误模式，"
  f"以及明确列出哪些东西没有被验证。最重要的局限仍然是："
  f"没有经过验证的肿瘤标注、没有病人级划分信息、没有临床复核——"
  f"这些热力图解释的是模型行为，不是疾病本身。")

h1("8  文件与复现")
p("提交内容只有四份文档：英文正式报告、英文演示，以及本文件与 ..._Slides_中文版.pptx。"
  "代码不在提交包内，全部在公开仓库 github.com/YYY-Love-Code/AI-marster："
  "code/ 下依次是 01 训练、02 生成热图、03 量化评估、04 证据图、05 报告、06 幻灯片、"
  "07 中文版，以及负责重建数据集的 download_data.py；课程原始代码在 xai-series/；"
  "全部图在 figures/；数值、日志、逐图预测表在 results/。"
  "数据集与模型权重不进仓库：download_data.py 按 SHA-256 校验后重建 3264 张图，"
  "01_prepare_and_train.py 重建权重。运行环境与复现步骤见仓库根目录的 README。")

doc.save(str(OUT_DOC))
print("written:", OUT_DOC)

# ==========================================================================
# Chinese PPTX
# ==========================================================================
NAVY = PRGB(0x0E, 0x2A, 0x47)
BLUE = PRGB(0x1E, 0x5A, 0xA8)
TEAL = PRGB(0x2E, 0x7D, 0x8F)
LIGHT = PRGB(0xF2, 0xF6, 0xFB)
PALE = PRGB(0xE8, 0xEF, 0xF8)
INK = PRGB(0x1A, 0x22, 0x30)
MUTED = PRGB(0x5A, 0x68, 0x75)
LINE = PRGB(0xD6, 0xDC, 0xE5)
RED = PRGB(0xB0, 0x39, 0x2F)
AMBER = PRGB(0xC0, 0x7A, 0x2C)
WHITE = PRGB(0xFF, 0xFF, 0xFF)
FONT = "Microsoft YaHei"

prs = Presentation()
prs.slide_width = In(13.333)
prs.slide_height = In(7.5)
BLANK = prs.slide_layouts[6]
W, H = 13.333, 7.5
PAGE = {"n": 0}


def ns(bg=WHITE):
    s = prs.slides.add_slide(BLANK)
    sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width,
                            prs.slide_height)
    sh.fill.solid(); sh.fill.fore_color.rgb = bg; sh.line.fill.background()
    return s


def rc(s, x, y, w, h, fill=WHITE, line=None, lw=0.8, radius=True):
    k = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    sh = s.shapes.add_shape(k, In(x), In(y), In(w), In(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    if radius:
        try:
            sh.adjustments[0] = 0.045
        except Exception:
            pass
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line; sh.line.width = PPt(lw)
    sh.shadow.inherit = False
    return sh


def ztb(s, x, y, w, h):
    sh = s.shapes.add_textbox(In(x), In(y), In(w), In(h))
    tf = sh.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.TOP
    return tf


def zp(tf, text, size=13, bold=False, color=INK, first=False,
       after=4, italic=False, align=PP_ALIGN.LEFT, line=1.2):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align; p.line_spacing = line
    p.space_after = PPt(after)
    r = p.add_run(); r.text = text
    r.font.size = PPt(size); r.font.bold = bold; r.font.italic = italic
    r.font.color.rgb = color; r.font.name = FONT
    # python-pptx only writes <a:latin>; declare the East Asian typeface too,
    # otherwise PowerPoint falls back to a default CJK font for Chinese runs.
    rPr = r.font._rPr
    if rPr.find(pqn("a:ea")) is None:
        ea = parse_xml(
            '<a:ea xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'typeface="Microsoft YaHei"/>')
        latin = rPr.find(pqn("a:latin"))
        if latin is not None:
            latin.addnext(ea)
        else:
            rPr.append(ea)
    return p


def zhdr(s, kicker, title, sub=None):
    rc(s, 0, 0, W, 0.085, NAVY, radius=False)
    zp(ztb(s, 0.62, 0.30, 11.8, 0.28), kicker, 10.5, True, TEAL, first=True,
       after=0)
    zp(ztb(s, 0.62, 0.58, 12.0, 0.55), title, 26, True, NAVY, first=True,
       after=0, line=1.05)
    if sub:
        zp(ztb(s, 0.62, 1.14, 12.0, 0.34), sub, 11.5, False, MUTED, first=True,
           after=0, italic=True)
    rc(s, 0.62, 1.55, 12.09, 0.012, LINE, radius=False)


def zfoot(s, note="WQF7009  ·  作业二  ·  YANG YUYANG（26060369）"):
    PAGE["n"] += 1
    rc(s, 0.62, 7.03, 12.09, 0.01, LINE, radius=False)
    zp(ztb(s, 0.62, 7.10, 10.6, 0.26), note, 9, False, MUTED, first=True,
       after=0)
    zp(ztb(s, 12.05, 7.10, 0.66, 0.26), f"{PAGE['n']:02d}", 9.5, True, NAVY,
       first=True, after=0, align=PP_ALIGN.RIGHT)


def zimg(s, name, x, y, w, h):
    p = FIG / name
    iw, ih = PILImage.open(p).size
    ratio = ih / iw
    pw = min(w, h / ratio); ph = pw * ratio
    xx = x + (w - pw) / 2; yy = y + (h - ph) / 2
    rc(s, xx - 0.035, yy - 0.035, pw + 0.07, ph + 0.07, WHITE, LINE, 0.7,
       radius=False)
    s.shapes.add_picture(str(p), In(xx), In(yy), In(pw), In(ph))


def zcard(s, x, y, w, h, title, lines, accent=BLUE, size=11):
    rc(s, x, y, w, h, LIGHT, LINE, 0.7)
    rc(s, x, y, 0.055, h, accent, radius=False)
    tf = ztb(s, x + 0.24, y + 0.17, w - 0.45, h - 0.30)
    zp(tf, title, 14, True, NAVY, first=True, after=7)
    for i, ln in enumerate(lines):
        if isinstance(ln, tuple):
            t, c, b = ln
        else:
            t, c, b = ln, INK, False
        zp(tf, t, size, b, c, after=4)


def zkpi(s, x, y, w, h, value, caption, color=BLUE, note=None):
    rc(s, x, y, w, h, LIGHT, LINE, 0.7)
    tf = ztb(s, x + 0.18, y + 0.14, w - 0.36, h - 0.24)
    zp(tf, value, 26, True, color, first=True, after=1, line=1.0)
    zp(tf, caption, 10.5, False, INK, after=0)
    if note:
        zp(tf, note, 9, False, MUTED, after=0)


def znote(s, text, y=6.50):
    rc(s, 0.62, y, 12.09, 0.40, PALE)
    zp(ztb(s, 0.82, y + 0.09, 11.7, 0.26), text, 11.5, True, NAVY,
       first=True, after=0)


# 1 cover
s = ns(NAVY)
rc(s, 0.85, 2.00, 0.055, 2.65, TEAL, radius=False)
zp(ztb(s, 1.18, 1.92, 8.0, 0.3), "WQF7009  ·  可解释人工智能  ·  作业二",
   12, True, PRGB(0x9E, 0xC6, 0xD6), first=True, after=0)
zp(ztb(s, 1.18, 2.32, 7.5, 1.35), "解释一个脑部 MRI\n分类模型", 36, True,
   WHITE, first=True, after=0, line=1.08)
zp(ztb(s, 1.18, 3.82, 7.4, 0.7),
   "LRP 与 Grad-CAM 在同一台 VGG16 脑肿瘤模型上的对比", 15.5, False,
   PRGB(0xC8, 0xD6, 0xE4), first=True, after=0)
rc(s, 1.18, 4.70, 6.9, 0.012, PRGB(0x4A, 0x6D, 0x8C), radius=False)
tf = ztb(s, 1.18, 4.90, 7.2, 1.1)
zp(tf, "YANG YUYANG   ·   26060369", 14, True, WHITE, first=True, after=6)
zp(tf, "马来亚大学  ·  2026/2027 第一学期", 11.5, False,
   PRGB(0xA9, 0xBE, 0xD0), after=3)
zp(tf, "2026 年 11 月 28 日", 11.5, False, PRGB(0xA9, 0xBE, 0xD0), after=0)
for i, (nm, lab) in enumerate([("original_A.png", "原图"),
                               ("lrp_A.png", "LRP"),
                               ("gradcam_A.png", "Grad-CAM")]):
    x = 9.05 + i * 1.34
    rc(s, x - 0.05, 2.29, 1.24, 1.24, PRGB(0x1B, 0x3D, 0x5C), radius=False)
    s.shapes.add_picture(str(FIG / nm), In(x), In(2.34), In(1.14), In(1.14))
    zp(ztb(s, x - 0.05, 3.68, 1.24, 0.25), lab, 10, True,
       PRGB(0xC8, 0xD6, 0xE4), first=True, after=0, align=PP_ALIGN.CENTER)
tf = ztb(s, 9.05, 4.15, 3.85, 1.35)
zp(tf, "一张片子，一个模型，\n两种解释", 16, True, WHITE, first=True,
   after=6, line=1.15)
zp(tf, "两张热力图解释同一个预测类别、同一个模型。", 10.5, False,
   PRGB(0xA9, 0xBE, 0xD0), after=0)
zfoot(s)

# 2 why
s = ns()
zhdr(s, "问题", "只给一个类别标签，不够", "同一个预测，三个人问的是三个不同的问题。")
zcard(s, 0.62, 1.78, 3.88, 3.72, "工程师", [
    "「这个预测为什么错了？」", "需要知道模型在哪些输入上会崩、是不是系统性失效。",
    ("看：混淆矩阵、错误病例、随机化检验。", TEAL, True)], BLUE)
zcard(s, 4.72, 1.78, 3.88, 3.72, "医生", [
    "「它的理由和病理一致吗？」", "需要类别分数、已知错误模式，以及模型看了哪些区域。",
    ("看：LRP / Grad-CAM、不确定性、局限。", TEAL, True)], TEAL)
zcard(s, 8.82, 1.78, 3.88, 3.72, "病人", [
    "「这对我意味着什么？」", "需要听得懂的话、安心感，以及明确的下一步。",
    ("看：图像、诚实的说明、复查计划。", TEAL, True)], AMBER)
tf = ztb(s, 0.62, 5.70, 12.09, 0.75)
zp(tf, "热力图只回答一类问题：哪些输入区域对这次输出有贡献。", 13, True,
   NAVY, first=True, after=4)
zp(tf, "它是「模型看了哪里」的线索，不是病灶、不是诊断；"
       "模型准，也不代表解释忠实。", 11.5, False, MUTED, after=0)
znote(s, "解释是给一个具体的人、用来做一个具体的决定的。", y=6.48)
zfoot(s)

# 3 data
s = ns()
zhdr(s, "数据", "数据集里有什么，没有什么", "SartajBhuvaji 仓库 master 分支，2026-11-28 下载。")
zimg(s, "fig_inventory.png", 0.62, 1.78, 6.55, 3.55)
rc(s, 7.42, 1.78, 5.29, 3.55, LIGHT, LINE)
tf = ztb(s, 7.68, 1.98, 4.8, 3.2)
zp(tf, "磁盘上确实有", 14, True, NAVY, first=True, after=8)
for t in [f"{INV['total']:,} 张可读图像 · 4 个类别",
          f"{INV['training']:,} 训练 / {INV['testing']} 测试",
          "小写 training/ 与 testing/ 与 05_lrp.py 对齐",
          f"{DUP['unique']:,} 张不重复图，{DUP['extra_copies']} 张重复副本",
          f"{DUP['cross_split_groups']} 组重复图同时出现在训练与测试"]:
    zp(tf, "•  " + t, 11.5, False, INK, after=6)
zp(tf, "没有提供", 14, True, RED, after=6)
zp(tf, "肿瘤掩码、病人编号、扫描设备与中心信息、采集协议、临床报告。",
   11.5, False, INK, after=0)
znote(s, "没有掩码和病人编号，就无法验证定位精度，也无法验证病人层面的独立性。",
      y=5.62)
zfoot(s)

# 4 model
s = ns()
zhdr(s, "模型", "一个模型，两种方法共用", "保留 05_lrp.py 的 VGG16 层结构，LRP 的卷积改写才能直接用。")
stages = [("MRI\n224×224", 0.62, 1.85, 1.75, LIGHT),
          ("VGG16 卷积主干\nImageNet · 冻结", 2.62, 1.85, 2.65, PALE),
          ("fc6\n4096 · 冻结", 5.52, 1.85, 2.05, PALE),
          ("fc7\n4096 · 重训", 7.82, 1.85, 2.05, LIGHT),
          ("4 个输出\n胶质瘤 / 脑膜瘤 /\n无肿瘤 / 垂体瘤", 10.12, 1.85, 2.59, PALE)]
for i, (t, x, y, w, fill) in enumerate(stages):
    rc(s, x, y, w, 1.12, fill, LINE)
    zp(ztb(s, x + 0.12, y + 0.14, w - 0.24, 0.9), t, 11.5, True, NAVY,
       first=True, after=0, align=PP_ALIGN.CENTER)
    if i < 4:
        zp(ztb(s, x + w, y + 0.38, 0.28, 0.3), "→", 16, True, TEAL,
           first=True, after=0, align=PP_ALIGN.CENTER)
zcard(s, 0.62, 3.30, 5.95, 2.65, "训练", [
    "冻结主干，缓存一次 4096 维特征", "只重训最后两层全连接，20 轮",
    "Adam 1e-4、类别加权交叉熵、batch 64",
    "从训练集划 18% 分层验证来选轮数", "全程 CPU，随机种子 26060369"], BLUE, 11)
zcard(s, 6.77, 3.30, 5.94, 2.65, "预处理与检查", [
    "224×224、RGB、ImageNet 归一化", "特征冻结，因此不做数据增强",
    "预测和解释前统一 model.eval()", "评估完整测试集，而不是一个 batch",
    "报告 softmax 概率，但没有做校准"], TEAL, 11)
znote(s, "冻结 ImageNet 特征 + 重训分类头，只是迁移学习基线，不是临床系统。", y=6.20)
zfoot(s)

# 5 results
s = ns()
zhdr(s, "结果", f"完整测试集：{M['test_n']} 张", "一次评估；行是真实标签，列是预测类别。")
zimg(s, "fig_confusion_matrix.png", 0.62, 1.76, 5.75, 4.55)
zkpi(s, 6.62, 1.76, 2.92, 1.32, f"{M['accuracy']:.3f}", "准确率", BLUE,
     f"训练集内部验证 {M['validation_accuracy']:.3f}")
zkpi(s, 9.72, 1.76, 2.99, 1.32, f"{M['balanced_accuracy']:.3f}",
     "平衡准确率", TEAL, "四类召回率均值")
zkpi(s, 6.62, 3.22, 2.92, 1.32, f"{FN}", "肿瘤 → 无肿瘤", RED, "漏诊")
zkpi(s, 9.72, 3.22, 2.99, 1.32, f"{TYPE_CONF}", "肿瘤亚型判错", AMBER,
     f"{FP} 例无肿瘤 → 肿瘤")
rc(s, 6.62, 4.72, 6.09, 1.59, LIGHT, LINE)
tf = ztb(s, 6.84, 4.88, 5.65, 1.32)
zp(tf, "验证与测试为什么差这么多", 13, True, NAVY, first=True, after=6)
zp(tf, f"验证 {M['validation_accuracy']:.3f} → 测试 {M['accuracy']:.3f}。"
       f"训练集内部的重复图抬高了验证分数，源仓库 Training/ 与 Testing/ 的分布也明显不同。"
       f"105 张无肿瘤测试图全部判对——但这一类恰好有 "
       f"{DUP['cross_split_groups']} 组跨划分重复图。", 10.8, False, INK,
   after=0, line=1.18)
znote(s, "看起来很自信的输出 ≠ 经过验证的置信度：没有校准，没有外部队列。", y=6.48)
zfoot(s)

# 6 methods
s = ns()
zhdr(s, "方法", "两种基于传播的解释", "都是事后、类别相关的特征重要度方法，来自课堂内容。")
zimg(s, "fig_method_schematic.png", 0.62, 1.72, 12.09, 3.10)
zcard(s, 0.62, 5.00, 5.95, 1.35, "LRP · 反向分配相关性", [
    "从目标 logit 出发逐层回传；gamma / epsilon / LRP-0 复合规则；"
    "带正负号、像素级，最大池化按平均池化处理。"], RED, 10.5)
zcard(s, 6.77, 5.00, 5.94, 1.35, "Grad-CAM · 激活 × 梯度", [
    "最后一层卷积的梯度空间均值作权重；ReLU 只留支持证据；"
    "14×14 放大到 224²，不守恒。"], TEAL, 10.5)
zfoot(s)

# 7 case A
s = ns()
A = CASES["A"]
zhdr(s, "病例 A", "一张片子，两种解释，同一个目标类别",
     f"{Path(A['path']).name} · 标签 {cn(A['true'])} · 预测 {cn(A['pred'])} · "
     f"P = {A['p_pred']:.3f}")
zimg(s, "fig_case_A.png", 0.62, 1.72, 12.09, 3.95)
zcard(s, 0.62, 5.80, 3.88, 0.90, "A · 原图",
      ["缩放与归一化后的 MRI。"], BLUE, 10)
zcard(s, 4.72, 5.80, 3.88, 0.90, "B · LRP",
      ["正相关性在病灶外缘与颅骨，病灶内部为负。"], RED, 10)
zcard(s, 8.82, 5.80, 3.88, 0.90, "C · Grad-CAM",
      ["平滑暖色区域，覆盖病灶；只保留正向证据。"], AMBER, 10)
zfoot(s)

# 8 comparison
s = ns()
zhdr(s, "对比", "同一片病灶，像素级几乎不相关",
     f"四张病例图平均 Spearman rho = {RHO:.2f}。")
# left table drawn as shapes
rows = [["分辨率", "224×224 像素", "14×14 放大"],
        ["正负", "正 + 负", "只有正"],
        ["可加性", f"只回传 {100*CASES['A']['conservation_ratio']:.0f}% logit", "不可加"],
        ["看到反证", "能", "不能"],
        ["读数", "细、有噪", "平滑、稳定"],
        ["主要落点", "病灶边缘 + 颅骨", "病灶及周围组织"]]
rc(s, 0.62, 1.78, 6.35, 0.48, NAVY, radius=False)
for j, (t, xx, ww) in enumerate([("性质", 0.72, 1.85), ("LRP", 2.67, 2.15),
                                  ("Grad-CAM", 4.92, 1.95)]):
    zp(ztb(s, xx, 1.86, ww, 0.32), t, 11, True, WHITE, first=True, after=0)
for i, row in enumerate(rows):
    yy = 2.26 + i * 0.60
    rc(s, 0.62, yy, 6.35, 0.60, WHITE if i % 2 == 0 else LIGHT, LINE, 0.5,
       radius=False)
    for j, (t, xx, ww) in enumerate([(row[0], 0.72, 1.85), (row[1], 2.67, 2.15),
                                      (row[2], 4.92, 1.95)]):
        zp(ztb(s, xx, yy + 0.15, ww, 0.34), t, 10.5, j == 0, INK,
           first=True, after=0)
rc(s, 7.22, 1.78, 5.49, 4.05, LIGHT, LINE)
zp(ztb(s, 7.48, 1.98, 5.0, 0.30), "四张图上的实测值", 14, True, NAVY,
   first=True, after=0)
items = [("删除 AUC · 越低越好", DEL_L, DEL_G),
         ("插入 AUC · 越高越好", INS_L, INS_G),
         ("落在脑内的相关性", INB_L, INB_G)]
ys = [2.62, 3.62, 4.62]
for (name, vl, vg), yy in zip(items, ys):
    zp(ztb(s, 7.48, yy - 0.28, 4.95, 0.24), name, 10.5, True, INK,
       first=True, after=0)
    zp(ztb(s, 7.48, yy + 0.04, 0.62, 0.22), "LRP", 9.5, True, BLUE,
       first=True, after=0)
    rc(s, 8.12, yy + 0.06, 3.65, 0.17, PALE, radius=False)
    rc(s, 8.12, yy + 0.06, 3.65 * min(1, vl), 0.17, BLUE, radius=False)
    zp(ztb(s, 11.85, yy + 0.04, 0.62, 0.22), f"{vl:.2f}", 9.5, True, BLUE,
       first=True, after=0, align=PP_ALIGN.RIGHT)
    zp(ztb(s, 7.48, yy + 0.28, 0.62, 0.22), "GC", 9.5, True, RED,
       first=True, after=0)
    rc(s, 8.12, yy + 0.30, 3.65, 0.17, PALE, radius=False)
    rc(s, 8.12, yy + 0.30, 3.65 * min(1, vg), 0.17, RED, radius=False)
    zp(ztb(s, 11.85, yy + 0.28, 0.62, 0.22), f"{vg:.2f}", 9.5, True, RED,
       first=True, after=0, align=PP_ALIGN.RIGHT)
znote(s, "LRP 描出边界与颅骨，Grad-CAM 画成一团；差到这个程度是一个发现，不是画图问题。",
      y=6.10)
zfoot(s)

# 9 evaluation
s = ns()
zhdr(s, "解释的检验", "这些解释站得住吗？", "第 6 讲：扰动指标与随机化 sanity check。")
zimg(s, "fig_ablation_curves.png", 0.62, 1.76, 6.55, 3.65)
zimg(s, "fig_sanity_checks.png", 7.35, 1.95, 5.36, 3.10)
head = S["model_randomisation_last_conv"]
tf = ztb(s, 0.62, 5.48, 12.09, 0.95)
zp(tf, f"插入 / 删除  ·  删除实验里 Grad-CAM 的排序更有效（AUC {DEL_G:.3f} vs "
       f"LRP {DEL_L:.3f}）；插入实验两者接近（{INS_G:.3f} vs {INS_L:.3f}）。"
       f"LRP 排名靠前的是细碎边界片段，删掉后网络还能用别处补上。两者用同一个模糊基线。",
   10.3, False, INK, first=True, after=7, line=1.12)
zp(tf, f"随机化  ·  随机化分类头与最后一组卷积后，rho 变成 "
       f"{head['lrp_spearman']:.2f} / {head['gradcam_spearman']:.2f}；"
       f"打乱标签重训后又变一次。两种解释都确实依赖训练好的模型。",
   10.3, False, INK, after=0, line=1.12)
znote(s, "这些指标检验的是扰动下的行为，不是诊断是否正确。", y=6.48)
zfoot(s)

# 10 errors
s = ns()
B, C, D = CASES["B"], CASES["C"], CASES["D"]
zhdr(s, "错误与后果", "漏诊、勉强正确的阴性、亚型混淆", "四种病例，同一目标、同一模型、同一预处理。")
zimg(s, "fig_case_B.png", 0.62, 1.74, 12.09, 3.10)
zcard(s, 0.62, 4.98, 3.88, 1.42, "B · 肿瘤 → 无肿瘤", [
    f"{FN} 例漏诊。延误转诊与复查，代价最高。换成解释被漏掉的真实类别，热力图会变（图 11）。"],
    RED, 10)
zcard(s, 4.72, 4.98, 3.88, 1.42, f"C · 无肿瘤 → 无肿瘤", [
    f"最勉强的正确阴性。本次 {FP} 例假阳性；假阳性会带来重复拍片、焦虑甚至有创检查，"
    f"这里只能作为风险讨论。"], TEAL, 10)
zcard(s, 8.82, 4.98, 3.88, 1.42, f"D · {cn(D['true'])} → {cn(D['pred'])}", [
    f"{TYPE_CONF} 例亚型混淆；治疗与预后不同，光检出「有肿瘤」并不够。"],
    AMBER, 10)
zfoot(s)

# 11 patient
s = ns()
zhdr(s, "讲给病人", "我会这样对病人说", "大白话、有温度、不用术语、不把未证实的预测说成诊断。")
rc(s, 0.62, 1.76, 7.65, 4.75, LIGHT, LINE)
tf = ztb(s, 0.90, 1.98, 7.10, 4.35)
zp(tf, "「我和您一起看了这张片子，也用了一个帮我们找图像规律的电脑程序。"
       "程序觉得这些改变最像某一类发现，并且把它最留意的地方标了出来。」",
   12.3, False, INK, first=True, after=10, line=1.25)
zp(tf, "「中间这张里，暖红色表示『这块让电脑更确信』，蓝色表示『这块让它不那么确信』；"
       "右边颜色越暖，表示那块地方对电脑越重要。两张标记大致指向同一处，"
       "但长得不一样：一张很细，还把头的轮廓描了出来；另一张是一团柔和的颜色。"
       "这些颜色表示电脑看了哪里，不表示哪里已经证实有病，不是诊断，也不是严重程度。」",
   12.3, False, INK, after=10, line=1.25)
zp(tf, "「我会完整读片，结合您的症状和以前的影像一起看。电脑有时候会错。"
       "下一步无论是什么，我们都会一起商量，我先解释清楚再做。」",
   12.3, False, INK, after=0, line=1.25)
zimg(s, "original_A.png", 8.55, 1.76, 1.95, 1.95)
zimg(s, "lrp_A.png", 10.65, 1.76, 2.06, 1.95)
rc(s, 8.55, 3.90, 4.16, 2.61, PALE, LINE)
tf = ztb(s, 8.80, 4.10, 3.68, 2.25)
zp(tf, "给病人看图时的一句话", 12.5, True, NAVY, first=True, after=8)
zp(tf, "「这是您的 MRI 和电脑对同一张片子做的两种标记。颜色表示电脑用了哪些地方，"
       "不表示已经确认有肿瘤。医生会读完整张片子，再决定要不要进一步检查。」",
   11, False, INK, after=8, italic=True)
zp(tf, "两张标记不完全一样，这很正常，也不是关于您治疗的分歧。", 10, False,
   MUTED, after=0)
znote(s, "颜色不是诊断；医生复核整张片子，再决定要不要进一步检查。", y=6.62)
zfoot(s)

# 12 doctor + conclusion
s = ns()
zhdr(s, "讲给医生 · 结论", "有边界的结论", "证据说的是模型输出，不是诊断；三句话收尾。")
zcard(s, 0.62, 1.78, 5.95, 4.40, "给医生的要点", [
    f"模型输出{cn(A['pred'])}（softmax {A['p_pred']:.3f}，logit {A['logit_target']:.2f}）；"
    f"标签{cn(A['true'])}。",
    "LRP：正相关性在病灶边缘与颅骨，病灶内部为负 → 可能依赖高对比边界。"
    "Grad-CAM：一片平滑正向区域。两图 rho ≈ 0，不是相互印证。",
    f"测试准确率 {M['accuracy']:.3f}、平衡 {M['balanced_accuracy']:.3f}；"
    f"{FN} 例漏诊、{FP} 例假阳性，概率未校准。",
    "用法：只用来提示「先看哪里」。高亮落在颅骨/边缘、两法分歧、"
    "或片子异常却报无肿瘤时，都要提高警惕。",
    ("没有肿瘤掩码、没有病人级划分、没有临床复核。", RED, True)], BLUE, 11)
zcard(s, 6.77, 1.78, 5.94, 4.40, "三点结论", [
    "LRP 更适合查错：带符号、像素级，暴露了「边界/颅骨主导」这一可能的捷径；"
    "但 05_lrp.py 的复合规则并不守恒，只能当排序看。",
    "Grad-CAM 更好读，删除实验里排序也更有效，但看不到反证、分辨率粗；"
    "两者像素级几乎不相关。",
    "对病人说人话、讲清颜色不是诊断、说明医生会复核；对医生给分数、"
    "混淆矩阵、已知错误和未验证项。",
    ("热力图解释的是模型行为，不是疾病本身。", RED, True)], TEAL, 11)
znote(s, "最主要的局限：没有经过验证的肿瘤标注、没有病人级划分信息、没有临床复核。",
      y=6.35)
zfoot(s, "WQF7009 · 作业二 · YANG YUYANG（26060369） · 代码：github.com/YYY-Love-Code/AI-marster")


def zvalidate():
    bad = []
    for i, sl in enumerate(prs.slides, 1):
        for sh in sl.shapes:
            try:
                l, t, w, h = (sh.left / 914400, sh.top / 914400,
                              sh.width / 914400, sh.height / 914400)
            except Exception:
                continue
            if l < -0.01 or t < -0.01 or l + w > W + 0.01 or t + h > H + 0.01:
                bad.append((i, round(l, 2), round(t, 2), round(w, 2), round(h, 2)))
    return bad


issues = zvalidate()
print("slides:", len(prs.slides), "out-of-bounds shapes:", len(issues), issues[:10])
prs.save(str(OUT_PPT))
print("written:", OUT_PPT)
