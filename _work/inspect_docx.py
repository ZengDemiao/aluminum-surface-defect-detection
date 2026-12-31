from pathlib import Path
import sys
from docx import Document
from docx.oxml.ns import qn

sys.stdout.reconfigure(encoding="utf-8")


def iter_block_items(parent):
    from docx.document import Document as _Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    if isinstance(parent, _Document):
        parent_elm = parent.element.body
    else:
        parent_elm = parent._tc
    for child in parent_elm.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, parent)
        elif child.tag == qn("w:tbl"):
            yield Table(child, parent)


def main(path):
    doc = Document(path)
    print(f"FILE={Path(path).resolve()}")
    print(f"SECTIONS={len(doc.sections)} PARAS={len(doc.paragraphs)} TABLES={len(doc.tables)} INLINE_SHAPES={len(doc.inline_shapes)}")
    for si, section in enumerate(doc.sections):
        print(f"SECTION {si}: page={section.page_width}x{section.page_height} margins=({section.top_margin},{section.right_margin},{section.bottom_margin},{section.left_margin}) header={section.header_distance} footer={section.footer_distance}")
        print(f"  HEADER: {[p.text for p in section.header.paragraphs]}")
        print(f"  FOOTER: {[p.text for p in section.footer.paragraphs]}")
    print("--- BODY BLOCKS ---")
    pi = ti = 0
    for block in iter_block_items(doc):
        if block.__class__.__name__ == "Paragraph":
            p = block
            ppr = p._p.pPr
            style = p.style.name if p.style else ""
            print(f"P{pi:03d} [{style}] {p.text!r}")
            if ppr is not None:
                print(f"     pPrXML={ppr.xml}")
            for ri, run in enumerate(p.runs):
                if run.text:
                    print(f"     R{ri}: {run.text!r} bold={run.bold} italic={run.italic} size={run.font.size} name={run.font.name}")
            pi += 1
        else:
            t = block
            print(f"T{ti:03d} rows={len(t.rows)} cols={len(t.columns)}")
            for row_i, row in enumerate(t.rows):
                vals = [cell.text.replace("\n", "\\n") for cell in row.cells]
                print(f"     ROW{row_i}: {vals}")
            ti += 1
    print("--- CONTENT CONTROLS ---")
    sdt = doc.element.xpath(".//w:sdt")
    print(f"SDT_COUNT={len(sdt)}")
    for i, el in enumerate(sdt):
        texts = el.xpath(".//w:t/text()")
        print(f"SDT{i}: {texts}")
    print("--- ALL TEXT PLACEHOLDER-LIKE ---")
    all_text = "\n".join(doc.element.xpath(".//w:t/text()"))
    for line in all_text.splitlines():
        if any(tok in line for tok in ["____", "XXX", "xx", "（", ")", "姓名", "学号", "题目", "专业", "班级", "日期", "成绩"]):
            print(repr(line))


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        main(arg)
        print("\n" + "=" * 100 + "\n")
