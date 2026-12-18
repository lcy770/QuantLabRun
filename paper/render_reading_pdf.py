"""Print build/preview.html as an anonymous local PDF with bundled ReportLab and pypdf."""
from dataclasses import dataclass, field
from functools import partial
from html import escape
from html.parser import HTMLParser
from pathlib import Path

from pypdf import PdfReader, PdfWriter, Transformation
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Flowable, Frame, KeepTogether, NextPageTemplate,
                                PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
W, H = letter
MARGIN, GUTTER = 54, 20
FULL = W - 2 * MARGIN
COL = (FULL - GUTTER) / 2
FONT_FOLDER = Path("C:/Windows/Fonts")
for family, filename in (("PaperSerif", "times.ttf"), ("PaperBold", "timesbd.ttf"),
                         ("PaperItalic", "timesi.ttf"), ("PaperBoldItalic", "timesbi.ttf"), ("PaperSans", "arial.ttf")):
    pdfmetrics.registerFont(TTFont(family, str(FONT_FOLDER / filename)))
pdfmetrics.registerFontFamily("PaperSerif", normal="PaperSerif", bold="PaperBold", italic="PaperItalic", boldItalic="PaperBoldItalic")
pdfmetrics.registerFontFamily("PaperBold", normal="PaperBold", bold="PaperBold", italic="PaperBoldItalic", boldItalic="PaperBoldItalic")
BODY = ParagraphStyle("body", fontName="PaperSerif", fontSize=10.7, leading=13.35, spaceAfter=7,
                      textColor=colors.HexColor("#141b24"), allowWidows=0, allowOrphans=0)
HEADING = ParagraphStyle("heading", parent=BODY, fontName="PaperBold", fontSize=13.3, leading=16,
                         spaceBefore=7, spaceAfter=5, keepWithNext=True)
SUB = ParagraphStyle("subheading", parent=HEADING, fontSize=11.4, leading=14)
CAPTION = ParagraphStyle("caption", parent=BODY, fontSize=9.1, leading=11.1, spaceBefore=4)
CELL = ParagraphStyle("cell", parent=CAPTION, spaceBefore=0, spaceAfter=0)
EQUATION = ParagraphStyle("math", parent=BODY, alignment=TA_CENTER, leading=19, spaceAfter=5)
REF = ParagraphStyle("reference", parent=BODY, fontSize=9.6, leading=11.8, leftIndent=8, firstLineIndent=-8)


@dataclass
class Element:
    tag: str
    attrs: dict = field(default_factory=dict)
    children: list = field(default_factory=list)


class Document(HTMLParser):
    def __init__(self, source):
        super().__init__()
        self.root = Element("root")
        self.stack = [self.root]
        self.feed(source)

    def handle_starttag(self, tag, attributes):
        node = Element(tag, dict(attributes))
        self.stack[-1].children.append(node)
        if tag not in {"meta", "img", "br"}:
            self.stack.append(node)

    def handle_endtag(self, tag):
        if self.stack[-1].tag == tag:
            self.stack.pop()

    def handle_data(self, data):
        self.stack[-1].children.append(data)


def direct(node, tag=None):
    return [item for item in node.children if isinstance(item, Element) and (tag is None or item.tag == tag)]


def markup(node):
    if isinstance(node, str):
        return escape(node, quote=False)
    if node.tag == "img" and node.attrs.get("class") == "math":
        resource = (BUILD / "math" / node.attrs["data-raster"]).as_posix()
        width, height, depth = (float(node.attrs[f"data-{key}"]) for key in ("width", "height", "depth"))
        scale = min(1., (COL - 8.) / width)
        return (f'<img src="{resource}" width="{width * scale}" height="{height * scale}"'
                f' valign="{-depth * scale}"/>')
    if node.tag == "br":
        return "<br/>"
    value = "".join(markup(item) for item in node.children)
    if node.tag in {"b", "strong"}:
        return f"<b>{value}</b>"
    if node.tag in {"i", "em"}:
        return f"<i>{value}</i>"
    if node.tag == "span" and node.attrs.get("class") == "todo":
        return f'<font color="#943c41"><b>{value}</b></font>'
    if node.tag == "a":
        return f'<a href="{escape(node.attrs["href"])}" color="#205781">{value}</a>'
    return value.strip()


class Plate(Flowable):
    """Reserve a rectangle and place the original vector PDF after pagination."""
    def __init__(self, path, width, ledger):
        super().__init__()
        self.file = path
        self.ledger = ledger
        shape = PdfReader(path).pages[0].mediabox
        self.scale = width / float(shape.width)
        self.width, self.height = width, float(shape.height) * self.scale

    def draw(self):
        x, y = self.canv.absolutePosition(0, 0)
        self.ledger.append((self.canv.getPageNumber(), self.file, x, y, self.scale))


def flow(node, placements, width=COL):
    if node.tag in {"p", "h2", "h3"}:
        style = {"h2": HEADING, "h3": SUB, "p": REF if node.attrs.get("class") == "reference" else BODY}[node.tag]
        return [Paragraph(markup(node), style)]
    if node.tag == "div" and node.attrs.get("class") == "equation":
        return [Paragraph(markup(node), EQUATION)]
    if node.tag == "section" and node.attrs.get("class") == "abstract":
        return [item for part in direct(node) for item in flow(part, placements)]
    if node.tag == "ol":
        return [Paragraph(f"{index}. {markup(child)}", BODY) for index, child in enumerate(direct(node, "li"), 1)]
    if node.tag == "figure":
        image, table = direct(node, "img"), direct(node, "table")
        if image:
            path = ROOT / "figures" / Path(image[0].attrs["src"]).with_suffix(".pdf").name
            content = Plate(path, width, placements)
        elif table:
            rows = [[Paragraph(markup(cell), CELL) for cell in direct(row)] for row in direct(table[0], "tr")]
            divisions = [width * .61] + [width * .39 / (len(rows[0]) - 1)] * (len(rows[0]) - 1)
            content = Table(rows, colWidths=divisions, hAlign="LEFT")
            content.setStyle(TableStyle([
                ("LINEABOVE", (0, 0), (-1, 0), .6, colors.HexColor("#223647")),
                ("LINEBELOW", (0, 0), (-1, 0), .5, colors.HexColor("#65747f")),
                ("LINEBELOW", (0, -1), (-1, -1), .6, colors.HexColor("#223647")),
                ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]))
        else:
            raise ValueError("A figure has no source")
        return [KeepTogether([Spacer(1, 4), content, Paragraph(markup(direct(node, "figcaption")[0]), CAPTION)])]
    raise ValueError(node.tag)


def columns(top):
    return [Frame(x, 52, COL, top - 52, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
            for x in (MARGIN, MARGIN + COL + GUTTER)]


def footer(canvas, doc):
    canvas.setFont("PaperSerif", 9)
    canvas.setFillColor(colors.HexColor("#36444f"))
    canvas.drawCentredString(W / 2, 32, str(doc.page))


def first_page(canvas, doc, title_lines):
    footer(canvas, doc)
    canvas.setFillColor(colors.HexColor("#2d5875"))
    canvas.setFont("PaperSans", 8)
    canvas.drawCentredString(W / 2, 739, "ANONYMOUS LONG PAPER DRAFT  /  OFFLINE PREVIEW")
    canvas.setFillColor(colors.HexColor("#151c23"))
    canvas.setFont("PaperBold", 21)
    canvas.drawCentredString(W / 2, 709, title_lines[0])
    canvas.setFont("PaperBold", 17)
    canvas.drawCentredString(W / 2, 685, title_lines[1])
    canvas.setFont("PaperSerif", 11)
    canvas.drawCentredString(W / 2, 662, "Anonymous submission")


def build():
    tree = Document((BUILD / "preview.html").read_text(encoding="utf-8"))
    body = direct(direct(tree.root, "html")[0], "body")[0]
    header = direct(direct(body, "header")[0], "h1")[0]
    title_lines = [item.strip() for item in header.children if isinstance(item, str) and item.strip()]
    contents = direct(direct(body, "main")[0])
    related = next(index for index, node in enumerate(contents) if node.tag == "h2" and "Related Work" in markup(node))
    architecture = next(node for node in contents if node.attrs.get("class") == "illustration wide")
    placements = []
    path = ROOT / "figures/architecture.pdf"
    graphic = Plate(path, FULL, placements)
    caption = Paragraph(markup(direct(architecture, "figcaption")[0]), CAPTION)
    _, caption_height = caption.wrap(FULL, H)
    caption_y = 730 - caption_height - graphic.height

    def architecture_page(canvas, doc):
        footer(canvas, doc)
        graphic.drawOn(canvas, MARGIN, 738 - graphic.height)
        caption.drawOn(canvas, MARGIN, caption_y)

    doc = BaseDocTemplate(str(BUILD / "reading-base.pdf"), pagesize=letter, title=" ".join(title_lines),
                          author="Anonymous", subject="Offline layout preview generated from the manuscript sources")
    doc.addPageTemplates([
        PageTemplate(id="opening", frames=columns(637), onPage=partial(first_page, title_lines=title_lines),
                     autoNextPageTemplate="body"),
        PageTemplate(id="architecture", frames=columns(caption_y - 14), onPage=architecture_page, autoNextPageTemplate="body"),
        PageTemplate(id="body", frames=columns(738), onPage=footer),
    ])
    first = [item for node in contents[:related] if node is not architecture for item in flow(node, placements)]
    rest = [item for node in contents[related:] if node is not architecture for item in flow(node, placements)]
    story = [*first, NextPageTemplate("architecture"), PageBreak(), *rest]
    for end in direct(body, "section"):
        story += [PageBreak(), *(item for node in direct(end) for item in flow(node, placements))]
    doc.build(story)
    writer = PdfWriter(clone_from=BUILD / "reading-base.pdf")
    for page, file, x, y, scale in placements:
        vector = PdfReader(file).pages[0]
        writer.pages[page - 1].merge_transformed_page(vector, Transformation().scale(scale).translate(x, y))
    with (ROOT / "paper.pdf").open("wb") as output:
        writer.write(output)


if __name__ == "__main__":
    build()
