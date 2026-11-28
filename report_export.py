"""Local Word export; no additional model calls."""
import re
from io import BytesIO
from docx import Document
from docx.shared import Inches, Pt, RGBColor


def add_inline(paragraph, text):
    for part in re.split(r'(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)', text):
        if not part:
            continue
        if part.startswith('**') and part.endswith('**'):
            paragraph.add_run(part[2:-2]).bold = True
        elif part.startswith('*') and part.endswith('*'):
            paragraph.add_run(part[1:-1]).italic = True
        elif part.startswith('`') and part.endswith('`'):
            paragraph.add_run(part[1:-1])
        else:
            paragraph.add_run(part)


def build_word_report(result, question):
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.27), Inches(11.69)
    section.top_margin = section.bottom_margin = Inches(.8)
    section.left_margin = section.right_margin = Inches(.85)
    normal = doc.styles['Normal']
    normal.font.name = 'Calibri'
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15
    for name in ('Title', 'Heading 1', 'Heading 2', 'Heading 3'):
        doc.styles[name].font.color.rgb = RGBColor.from_string('003054')
    section.header.paragraphs[0].text = 'HE STRATEGIC INTELLIGENCE  |  RESEARCH PROTOTYPE'
    section.footer.paragraphs[0].text = 'Evidence-informed decision support • Human verification required'
    doc.add_heading('Strategic Intelligence Report', 0)
    doc.add_heading('Submitted question', 2)
    doc.add_paragraph(question)
    evidence = result.get('evidence', [])
    if any(e.get('data_type') in {'simulated', 'simulated_institutional_data'} for e in evidence):
        doc.add_paragraph('Data transparency: This report contains simulated internal evidence, not verified performance of a real university.').runs[0].bold = True
    doc.add_paragraph(f"Execution time: {result.get('total_seconds', 0):.2f} seconds | Evidence records: {len(evidence)}")
    lines = result.get('report', '').splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or re.fullmatch(r'[-*_]{3,}', line):
            continue
        heading = re.match(r'^(#{1,6})\s+(.+)$', line)
        if heading:
            if heading[2].strip().casefold() != 'strategic intelligence report':
                add_inline(doc.add_heading('', min(3, max(1, len(heading[1])-1))), heading[2])
        elif line.startswith('|') and i < len(lines) and re.fullmatch(r'[| :\-]+', lines[i].strip()):
            rows = [[c.strip() for c in line.strip('|').split('|')]]
            i += 1
            while i < len(lines) and lines[i].strip().startswith('|'):
                rows.append([c.strip() for c in lines[i].strip().strip('|').split('|')]); i += 1
            width = max(map(len, rows))
            table = doc.add_table(rows=0, cols=width)
            table.style = 'Light Shading Accent 1'
            for j, row in enumerate(rows):
                cells = table.add_row().cells
                for k, cell in enumerate(row):
                    add_inline(cells[k].paragraphs[0], cell)
        elif re.match(r'^[-*+]\s+', line):
            add_inline(doc.add_paragraph(style='List Bullet'), re.sub(r'^[-*+]\s+', '', line))
        elif re.match(r'^\d+[.)]\s+', line):
            add_inline(doc.add_paragraph(style='List Number'), re.sub(r'^\d+[.)]\s+', '', line))
        else:
            add_inline(doc.add_paragraph(), line.removeprefix('> ').rstrip('\\'))
    warnings = list(dict.fromkeys(result.get('warnings') or []))
    if warnings:
        doc.add_heading('Retrieval warnings', 1)
        for warning in warnings:
            doc.add_paragraph(warning, style='List Bullet')
    doc.add_heading('Evidence provenance register', 1)
    for item in evidence:
        doc.add_paragraph(f"{item.get('source_id', '')} — {item.get('document', '')} | {item.get('section', '')} | {item.get('data_type', 'unknown')}")
        if item.get('source_url'):
            doc.add_paragraph(item['source_url'])
    buffer = BytesIO()
    doc.save(buffer)
    return buffer.getvalue()
