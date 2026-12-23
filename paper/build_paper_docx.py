# -*- coding: utf-8 -*-
"""按学术论文格式生成 DOCX。"""

import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from paper_content import (ABSTRACT_EN, ABSTRACT_ZH, AFFIL_EN, AFFIL_ZH, APPENDIX_BLOCKS,
                           APPENDIX_TITLE, AUTHOR_EN, AUTHOR_ZH, BLOCKS, KEYWORDS_EN,
                           KEYWORDS_ZH, REFERENCES, TITLE_EN, TITLE_ZH)

HERE = Path(__file__).resolve().parent
OUT = Path(r'D:\Hex\project\AI\回归接续的断崖（论文）.docx')

SONG, HEI, KAI, FANG, TNR, MONO = '宋体', '黑体', '楷体', '仿宋', 'Times New Roman', 'Consolas'


def set_run_font(run, zh=SONG, west=TNR, size=10.5, bold=False, italic=False, mono=False):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = RGBColor(0, 0, 0)
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn('w:rFonts'))
    if rFonts is None:
        rFonts = OxmlElement('w:rFonts')
        rPr.insert(0, rFonts)
    rFonts.set(qn('w:ascii'), MONO if mono else west)
    rFonts.set(qn('w:hAnsi'), MONO if mono else west)
    rFonts.set(qn('w:eastAsia'), zh)
    rFonts.set(qn('w:cs'), west)


def style_font(style, zh, west, size, bold=False):
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor(0, 0, 0)
    style.font.name = west
    rPr = style.element.get_or_add_rPr()
    rFonts = rPr.find(qn('w:rFonts'))
    if rFonts is None:
        rFonts = OxmlElement('w:rFonts')
        rPr.insert(0, rFonts)
    for attr in ('w:ascii', 'w:hAnsi', 'w:cs'):
        rFonts.set(qn(attr), west)
    rFonts.set(qn('w:eastAsia'), zh)


def add_field(paragraph, instr, placeholder='更新域以生成', zh=SONG, size=10.5):
    def _run_with(el):
        run = paragraph.add_run()
        run._r.append(el)
        set_run_font(run, zh, TNR, size)
        return run

    begin = OxmlElement('w:fldChar')
    begin.set(qn('w:fldCharType'), 'begin')
    _run_with(begin)
    it = OxmlElement('w:instrText')
    it.set(qn('xml:space'), 'preserve')
    it.text = instr
    _run_with(it)
    sep = OxmlElement('w:fldChar')
    sep.set(qn('w:fldCharType'), 'separate')
    _run_with(sep)
    txt = paragraph.add_run(placeholder)
    set_run_font(txt, zh, TNR, size)
    end = OxmlElement('w:fldChar')
    end.set(qn('w:fldCharType'), 'end')
    _run_with(end)


# ------------------------------------------------------------------ 文档骨架
def build():
    doc = Document()

    normal = doc.styles['Normal']
    style_font(normal, SONG, TNR, 10.5)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.first_line_indent = Pt(21)

    for name, size, before, after in (('Heading 1', 14, 12, 6), ('Heading 2', 10.5, 6, 3),
                                      ('Heading 3', 10.5, 3, 3)):
        st = doc.styles[name]
        style_font(st, HEI, TNR, size, bold=True)
        pf = st.paragraph_format
        pf.space_before = Pt(before)
        pf.space_after = Pt(after)
        pf.line_spacing = 1.5
        pf.first_line_indent = Pt(0)
        pf.left_indent = Pt(0)
        pf.keep_with_next = True
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT

    sec = doc.sections[0]
    sec.page_width = Cm(21)
    sec.page_height = Cm(29.7)
    for side in ('top_margin', 'bottom_margin', 'left_margin', 'right_margin'):
        setattr(sec, side, Cm(2.5))

    # 首节页脚留空（题名、摘要与目录不显示页码）
    sec.footer.paragraphs[0].text = ''

    # ---------------- 题名与摘要
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(18)
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.line_spacing = 1.2
    set_run_font(p.add_run(TITLE_ZH), HEI, TNR, 18, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_after = Pt(6)
    set_run_font(p.add_run(AUTHOR_ZH), KAI, TNR, 12)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_after = Pt(12)
    set_run_font(p.add_run(AFFIL_ZH), SONG, TNR, 9)

    def labeled(label, content, zh_content=FANG, size=9, label_zh=HEI, west=TNR):
        par = doc.add_paragraph()
        par.paragraph_format.first_line_indent = Pt(0)
        par.paragraph_format.line_spacing = 1.5
        par.paragraph_format.space_after = Pt(0)
        set_run_font(par.add_run(label), label_zh, TNR, size, bold=False)
        set_run_font(par.add_run(content), zh_content, west, size)
        return par

    labeled('摘要：', ABSTRACT_ZH, FANG, 9)
    labeled('关键词：', KEYWORDS_ZH, FANG, 9)

    # ---------------- 英文部分
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(18)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.2
    set_run_font(p.add_run(TITLE_EN), HEI, TNR, 14, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_after = Pt(3)
    set_run_font(p.add_run(AUTHOR_EN), SONG, TNR, 10.5)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_after = Pt(10)
    set_run_font(p.add_run(AFFIL_EN), SONG, TNR, 9)

    labeled('Abstract: ', ABSTRACT_EN, SONG, 9, HEI, TNR)
    labeled('Keywords: ', KEYWORDS_EN, SONG, 9, HEI, TNR)

    # ---------------- 目录（新页，动态域）
    doc.add_page_break()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_after = Pt(12)
    set_run_font(p.add_run('目　录'), HEI, TNR, 14, bold=True)

    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.line_spacing = 1.0
    add_field(p, 'TOC \\o "1-2" \\h \\z \\u', placeholder='（请在 Word 中右键此处，选择“更新域”生成目录）')

    settings = doc.settings.element
    uf = OxmlElement('w:updateFields')
    uf.set(qn('w:val'), 'true')
    settings.append(uf)

    # ---------------- 正文：新节，页码从 1 开始
    body_sec = doc.add_section(WD_SECTION.NEW_PAGE)
    body_sec.page_width = Cm(21)
    body_sec.page_height = Cm(29.7)
    for side in ('top_margin', 'bottom_margin', 'left_margin', 'right_margin'):
        setattr(body_sec, side, Cm(2.5))
    pg = OxmlElement('w:pgNumType')
    pg.set(qn('w:start'), '1')
    anchor = body_sec._sectPr.find(qn('w:cols'))
    if anchor is not None:
        anchor.addprevious(pg)
    else:
        body_sec._sectPr.append(pg)
    body_sec.footer.is_linked_to_previous = False
    fp = body_sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fp.paragraph_format.first_line_indent = Pt(0)
    add_field(fp, ' PAGE ', placeholder='1', size=9)

    for block in BLOCKS:
        render(doc, block)

    # ---------------- 参考文献
    p = doc.add_paragraph(style='Heading 1')
    set_run_font(p.add_run('参考文献'), HEI, TNR, 14, bold=True)
    for ref in REFERENCES:
        par = doc.add_paragraph()
        pf = par.paragraph_format
        pf.first_line_indent = Pt(-18)
        pf.left_indent = Pt(18)
        pf.line_spacing = 1.0
        pf.space_after = Pt(2)
        pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        set_run_font(par.add_run(ref), SONG, TNR, 9)

    # ---------------- 附录
    p = doc.add_paragraph(style='Heading 1')
    set_run_font(p.add_run(APPENDIX_TITLE), HEI, TNR, 14, bold=True)
    for block in APPENDIX_BLOCKS:
        render(doc, block)

    props = doc.core_properties
    props.title = TITLE_ZH
    props.author = AUTHOR_ZH
    props.subject = '动态上下文模块调度（DCMS）'
    props.keywords = KEYWORDS_ZH

    doc.save(OUT)
    return OUT


# ------------------------------------------------------------------ 渲染块
def render(doc, block):
    kind = block[0]
    if kind == 'h1':
        p = doc.add_paragraph(style='Heading 1')
        set_run_font(p.add_run(block[1]), HEI, TNR, 14, bold=True)
    elif kind == 'h2':
        p = doc.add_paragraph(style='Heading 2')
        set_run_font(p.add_run(block[1]), HEI, TNR, 10.5, bold=True)
    elif kind == 'p':
        p = doc.add_paragraph()
        set_run_font(p.add_run(block[1]), SONG, TNR, 10.5)
    elif kind == 'f':
        add_formula(doc, block[1], block[2])
    elif kind == 'fig':
        add_figure(doc, block[1], block[2], block[3])
    elif kind == 'table':
        add_table(doc, block[1])
    elif kind == 'code':
        for line in block[1].split('\n'):
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.first_line_indent = Pt(0)
            pf.left_indent = Pt(24)
            pf.line_spacing = 1.0
            pf.space_after = Pt(0)
            set_run_font(p.add_run(line), SONG, TNR, 9, mono=True)


def add_formula(doc, text, number):
    import re
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.first_line_indent = Pt(0)
    pf.space_before = Pt(3)
    pf.space_after = Pt(3)
    pf.line_spacing = 1.5
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf.tab_stops.add_tab_stop(Cm(8.0), WD_TAB_ALIGNMENT.CENTER)
    pf.tab_stops.add_tab_stop(Cm(16.0), WD_TAB_ALIGNMENT.RIGHT)
    p.add_run().add_tab()

    text = text.replace('＝', '=').replace('×', '×')
    parts = re.split(r'(_\{[^}]*\}|\^\{[^}]*\}|_[A-Za-z0-9\u0370-\u03ff]|\^[A-Za-z0-9])', text)
    for part in parts:
        if not part:
            continue
        sub = sup = False
        if part.startswith('_{'):
            part, sub = part[2:-1], True
        elif part.startswith('^{'):
            part, sup = part[2:-1], True
        elif part.startswith('_'):
            part, sub = part[1:], True
        elif part.startswith('^'):
            part, sup = part[1:], True
        r = p.add_run(part)
        set_run_font(r, SONG, TNR, 10.5)
        if sub:
            r.font.subscript = True
        if sup:
            r.font.superscript = True

    p.add_run().add_tab()
    r = p.add_run(number)
    set_run_font(r, SONG, TNR, 10.5)


def add_figure(doc, filename, width_cm, caption):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(0)
    p.add_run().add_picture(str(HERE / filename), width=Cm(width_cm))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.first_line_indent = Pt(0)
    cap.paragraph_format.space_before = Pt(4)
    cap.paragraph_format.space_after = Pt(8)
    cap.paragraph_format.line_spacing = 1.0
    set_run_font(cap.add_run(caption), HEI, TNR, 9)


def _tbl_borders(table):
    tblPr = table._tbl.tblPr
    for old in tblPr.findall(qn('w:tblBorders')):
        tblPr.remove(old)
    borders = OxmlElement('w:tblBorders')
    for edge, val, sz in (('top', 'single', '8'), ('left', 'none', '0'),
                          ('bottom', 'single', '8'), ('right', 'none', '0'),
                          ('insideH', 'none', '0'), ('insideV', 'none', '0')):
        el = OxmlElement(f'w:{edge}')
        el.set(qn('w:val'), val)
        el.set(qn('w:sz'), sz)
        el.set(qn('w:space'), '0')
        el.set(qn('w:color'), '000000')
        borders.append(el)
    anchor = None
    for tag in ('w:shd', 'w:tblLayout', 'w:tblCellMar', 'w:tblLook'):
        anchor = tblPr.find(qn(tag))
        if anchor is not None:
            break
    if anchor is not None:
        anchor.addprevious(borders)
    else:
        tblPr.append(borders)


def _cell_bottom_border(cell, sz='4'):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement('w:tcBorders')
    el = OxmlElement('w:bottom')
    el.set(qn('w:val'), 'single')
    el.set(qn('w:sz'), sz)
    el.set(qn('w:space'), '0')
    el.set(qn('w:color'), '000000')
    borders.append(el)
    anchor = None
    for tag in ('w:shd', 'w:noWrap', 'w:tcMar', 'w:textDirection', 'w:tcFitText',
                'w:vAlign', 'w:hideMark'):
        anchor = tcPr.find(qn(tag))
        if anchor is not None:
            break
    if anchor is not None:
        anchor.addprevious(borders)
    else:
        tcPr.append(borders)


def _row_props(row, header=False):
    trPr = row._tr.get_or_add_trPr()
    cant = OxmlElement('w:cantSplit')
    trPr.append(cant)
    if header:
        th = OxmlElement('w:tblHeader')
        trPr.append(th)


def add_table(doc, spec):
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.first_line_indent = Pt(0)
    cap.paragraph_format.space_before = Pt(8)
    cap.paragraph_format.space_after = Pt(4)
    cap.paragraph_format.line_spacing = 1.0
    cap.paragraph_format.keep_with_next = True
    set_run_font(cap.add_run(spec['caption']), HEI, TNR, 9)

    headers, rows = spec['headers'], spec['rows']
    widths, aligns = spec['widths'], spec['aligns']
    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    _tbl_borders(table)

    for j, w in enumerate(widths):
        table.columns[j].width = Cm(w)
    for j, h in enumerate(headers):
        cell = table.cell(0, j)
        cell.width = Cm(widths[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        set_run_font(p.add_run(h), SONG, TNR, 9, bold=True)
        _cell_bottom_border(cell)
    _row_props(table.rows[0], header=True)

    align_map = {'l': WD_ALIGN_PARAGRAPH.LEFT, 'c': WD_ALIGN_PARAGRAPH.CENTER,
                 'r': WD_ALIGN_PARAGRAPH.RIGHT}
    for i, row in enumerate(rows, start=1):
        _row_props(table.rows[i])
        for j, val in enumerate(row):
            cell = table.cell(i, j)
            cell.width = Cm(widths[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = align_map[aligns[j]]
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.left_indent = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            set_run_font(p.add_run(str(val)), SONG, TNR, 9)

    tail = doc.add_paragraph()
    tail.paragraph_format.first_line_indent = Pt(0)
    tail.paragraph_format.line_spacing = 1.0
    tail.paragraph_format.space_before = Pt(0)
    tail.paragraph_format.space_after = Pt(0)
    set_run_font(tail.add_run(''), SONG, TNR, 6)


if __name__ == '__main__':
    path = build()
    print('saved:', path)
