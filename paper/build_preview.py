"""Create an offline reading PDF from main.tex's section files."""
from base64 import b64encode
from functools import lru_cache
from html import escape
from io import BytesIO
from hashlib import sha256
from pathlib import Path
import re

from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import math_to_image

ROOT = Path(__file__).resolve().parent
SECTIONS = ("abstract", "introduction", "related_work", "preliminaries", "method", "experiments", "results", "conclusion")
TODO = dict(todoExp="EXPERIMENT REQUIRED", todoRes="RESULT REQUIRED", todoEv="EVIDENCE REQUIRED")
CITES = {
    "yu2023synergistic": "Yu et al., 2023",
    "yu2026hybrid": "Yu et al., 2026",
    "petersen2021deep": "Petersen et al., 2021",
    "sutton1999between": "Sutton et al., 1999",
    "schulman2017ppo": "Schulman et al., 2017",
    "zaheer2017deep": "Zaheer et al., 2017",
    "ghorbani2019data": "Ghorbani and Zou, 2019",
    "shi2025alphaforge": "Shi et al., 2025",
    "jin2026alphapadi": "Jin et al., 2026",
    "jiang2025alphar1": "Jiang et al., 2025",
    "geng2023grammar": "Geng et al., 2023",
    "yin2017syntactic": "Yin and Neubig, 2017",
    "scholak2021picard": "Scholak et al., 2021",
    "ng1999policy": "Ng et al., 1999",
    "foerster2018counterfactual": "Foerster et al., 2018",
    "chen2019local": "Chen and Tian, 2019",
}
LABELS = {
    "fig:architecture": "1",
    "fig:transfer": "2",
    "fig:training": "3",
    "fig:attribution": "4",
    "fig:sampling": "5",
    "fig:valuation": "6",
    "tab:persistence": "1",
    "tab:trading": "2",
    "tab:periods": "3",
    "tab:edit": "4",
}
MARKER = re.compile(r"<=(\d+)>")


@lru_cache(maxsize=None)
def math_image(source, large=False):
    value = source.strip().replace(r"\tfrac", r"\frac").replace(r"\bigl", "").replace(r"\bigr", "")
    stream = BytesIO()
    depth = math_to_image("$" + re.sub(r"\s+", " ", value) + "$", stream,
                          prop=FontProperties(size=10.5 if large else 10), format="svg", color="#141c26")
    svg = stream.getvalue()
    width = re.search(rb'width="([\d.]+)pt"', svg)[1].decode()
    height = re.search(rb'height="([\d.]+)pt"', svg)[1].decode()
    encoded = b64encode(svg).decode("ascii")
    name = sha256(f"{large}:{value}".encode()).hexdigest()[:16] + ".png"
    asset = ROOT / "build/math" / name
    asset.parent.mkdir(parents=True, exist_ok=True)
    math_to_image("$" + re.sub(r"\s+", " ", value) + "$", asset, dpi=240,
                  prop=FontProperties(size=10.5 if large else 10), format="png", color="#141c26")
    return (f'<img class="math" alt="{escape(source)}" style="vertical-align:-{depth:.2f}pt" '
            f'data-raster="{name}" data-width="{width}" data-height="{height}" data-depth="{depth:.2f}" '
            f'src="data:image/svg+xml;base64,{encoded}">')


def clean_latin(value):
    return value.replace(r"{\'o}", "ó").replace(r"{\'a}", "á").replace("{", "").replace("}", "")


def inline(raw):
    elements = []

    def save(fragment):
        elements.append(fragment)
        return f"<!{len(elements) - 1}>"

    value = re.sub(r"\\\((.*?)\\\)|(?<!\\)\$(.+?)(?<!\\)\$", lambda m: save(math_image(m[1] or m[2])), raw, flags=re.S)
    value = re.sub(r"\\cite([pt])\{([^}]+)\}", lambda m: save(
        f"({escape(CITES[m[2]])})" if m[1] == "p" else escape(CITES[m[2]].replace(", ", " (") + ")")), value)
    value = re.sub(r"\\ref\{([^}]+)\}", lambda m: LABELS[m[1]], value)
    value = re.sub(r"\\label\{[^}]+\}", "", value)
    value = re.sub(r"\\(todo\w+)(?:\{\})?", lambda m: save('<span class="todo">[TODO: ' + TODO[m[1]] + "]</span>"), value)
    for latex, html in (("textbf", "strong"), ("emph", "em")):
        value = re.sub(r"\\" + latex + r"\{([^}]+)\}",
                       lambda m: save(f"<{html}>{escape(m[1])}</{html}>"), value)
    value = escape(value.replace(r"\%", "%").replace("~", "\u00a0").replace("---", "—").replace("--", "–"))
    return re.sub(r"&lt;!(\d+)&gt;", lambda m: elements[int(m[1])], value).strip()


def block(element, source):
    if element == "equation":
        aligned = source.replace(r"\begin{aligned}", "").replace(r"\end{aligned}", "")
        return '<div class="equation">' + "<br>".join(math_image(part.replace("&", ""), True)
                                                      for part in aligned.split(r"\\") if part.strip()) + "</div>"
    if element.startswith("figure"):
        graphic = re.search(r"\\includegraphics\[[^]]+\]\{([^}]+)\}", source)[1].replace(".pdf", ".svg")
        caption = re.search(r"\\caption\{([^}]+)\}", source)[1]
        label = LABELS[re.search(r"\\label\{([^}]+)\}", source)[1]]
        width = " wide" if element.endswith("*") else ""
        return (f'<figure class="illustration{width}"><img src="../{graphic}" alt="">'
                f'<figcaption><b>Figure {label}.</b> {inline(caption)}</figcaption></figure>')
    if element == "table":
        rows = re.search(r"\\begin\{tabular\}\{[^}]+\}(.*?)\\end\{tabular\}", source, re.S)[1]
        mapped = [[inline(x) for x in line.strip()[:-2].split("&")]
                  for line in rows.splitlines() if line.strip().endswith(r"\\")]
        head = "<tr>" + "".join(f"<th>{cell}</th>" for cell in mapped[0]) + "</tr>"
        body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in mapped[1:])
        caption = re.search(r"\\caption\{([^}]+)\}", source)[1]
        label = LABELS[re.search(r"\\label\{([^}]+)\}", source)[1]]
        return f"<figure><table>{head}{body}</table><figcaption><b>Table {label}.</b> {inline(caption)}</figcaption></figure>"
    if element == "enumerate":
        return "<ol>" + "".join(f"<li>{inline(item)}</li>" for item in source.split(r"\item") if item.strip()) + "</ol>"
    if element == "abstract":
        return "<section class='abstract'><h2>Abstract</h2><p>" + inline(source) + "</p></section>"
    raise ValueError(element)


class Renderer:
    def __init__(self):
        self.section = 0
        self.subsection = 0

    def render(self, name):
        raw = (ROOT / "sections" / f"{name}.tex").read_text(encoding="utf-8")
        elements = []

        def separate(match):
            elements.append(block(match[1], match[2]))
            return f"\n\n<={len(elements) - 1}>\n\n"

        raw = re.sub(r"\\begin\{(abstract|figure\*?|table|equation|enumerate)\}(?:\[[^]]*\])?(.*?)\\end\{\1\}", separate, raw, flags=re.S)
        raw = re.sub(r"\\label\{[^}]+\}", "", raw).replace(r"\clearpage", "")
        items = []
        for value in re.split(r"\n\s*\n", raw):
            value = value.strip()
            if not value:
                continue
            marker = MARKER.fullmatch(value)
            if marker:
                items.append(elements[int(marker[1])])
                continue
            heading = re.match(r"\\(section|subsection|paragraph)(\*?)\{([^}]+)\}\s*(.*)", value, re.S)
            if heading:
                level, star, text, rest = heading.groups()
                if level == "paragraph":
                    items.append(f"<p><strong>{inline(text)}</strong> {inline(rest)}</p>")
                    continue
                if star:
                    prefix = ""
                elif name in {"appendix", "development_diagnostics"}:
                    letter = "A" if name == "appendix" else "B"
                    if level == "section":
                        self.subsection = 0
                        prefix = f"{letter}. "
                    else:
                        self.subsection += 1
                        prefix = f"{letter}.{self.subsection} "
                elif level == "section":
                    self.section += 1
                    self.subsection = 0
                    prefix = f"{self.section}. "
                else:
                    self.subsection += 1
                    prefix = f"{self.section}.{self.subsection} "
                tag = "h2" if level == "section" else "h3"
                items.append(f"<{tag}>{prefix}{inline(text)}</{tag}>")
                if rest:
                    items.append(f"<p>{inline(rest)}</p>")
            else:
                items.append(f"<p>{inline(value)}</p>")
        return "\n".join(items)


def references():
    bib = (ROOT / "references.bib").read_text(encoding="utf-8")
    rows = []
    for item in re.split(r"(?m)^@", bib):
        if not item:
            continue
        header = re.match(r"\w+\{([^,]+),", item)[1]
        fields = dict(re.findall(r"(?m)^\s*(\w+)\s*=\s*\{(.*)\},?\s*$", item))
        title = escape(clean_latin(fields["title"]))
        authors = escape(clean_latin(fields["author"]).replace(" and ", " · "))
        channel = escape(fields.get("booktitle", fields.get("journal", "")))
        url = escape(fields["url"])
        rows.append((CITES[header], f'<p class="reference">{authors}. {fields["year"]}. '
                                    f'<a href="{url}">{title}</a>. <i>{channel}</i>.</p>'))
    return "\n".join(item for _, item in sorted(rows))


CSS = """
@page { size: Letter; margin: .78in .74in .76in; @bottom-center { content: counter(page); font: 9pt Georgia; } }
* { box-sizing: border-box; }
body { margin: 0; color: #151b22; font: 10.5pt/1.23 'Times New Roman', serif; }
header { text-align: center; margin: .06in 0 .24in; }
.eyebrow { letter-spacing: .08em; font: 8pt Arial, sans-serif; color: #355a72; }
h1 { font-size: 23pt; line-height: 1.08; margin: .12in 0 .08in; }
.author { font-size: 11pt; margin: .1in 0 0; }
.columns { columns: 2; column-gap: .28in; column-fill: auto; }
.endmatter { break-before: page; }
p { margin: 0 0 .085in; widows: 2; orphans: 2; }
h2, h3 { break-after: avoid; }
h2 { font-size: 13pt; margin: .14in 0 .06in; }
h3 { font-size: 11pt; margin: .105in 0 .05in; }
.abstract h2 { margin-top: 0; }
.abstract { background: #f1f5f7; padding: .09in .10in .025in; margin: 0 0 .12in; break-inside: avoid; }
.todo { color: #8d313a; font: bold 8pt Arial,sans-serif; }
figure { margin: .12in 0; break-inside: avoid; }
figure.illustration img:not(.math) { width: 100%; display: block; }
figure.wide { column-span: all; margin: .11in 0 .15in; }
figcaption { font-size: 9pt; line-height: 1.17; margin-top: .055in; }
table { width: 100%; border-collapse: collapse; font-size: 9.2pt; border-top: .7pt solid; border-bottom: .7pt solid; }
th, td { padding: .033in .035in; text-align: left; }
th { border-bottom: .6pt solid #59616a; }
td:not(:first-child), th:not(:first-child) { text-align: right; }
.equation { text-align: center; margin: .085in 0; line-height: 1.8; break-inside: avoid; }
.math { max-width: 100%; }
ol { margin: .04in 0 .09in; padding-left: .18in; }
li { margin-bottom: .055in; }
a { color: #173a56; text-decoration: none; }
.reference { padding-left: .11in; text-indent: -.11in; break-inside: avoid; font-size: 9.4pt; }
"""


def build():
    main = (ROOT / "main.tex").read_text(encoding="utf-8")
    title = re.search(r"\\title\{([^}]+)\}", main)[1]
    lines = [escape(line.strip()) for line in title.split(r"\\")]
    renderer = Renderer()
    article = "\n".join(renderer.render(section) for section in SECTIONS)
    assert not re.search(r"\\(?:begin|todo|cite|section)\b", article)
    end = renderer.render("limitations") + "\n<h2>References</h2>\n" + references()
    appendix = renderer.render("appendix") + "\n" + renderer.render("development_diagnostics")
    build_dir = ROOT / "build"
    build_dir.mkdir(exist_ok=True)
    html_path = build_dir / "preview.html"
    html_path.write_text(
        f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{" ".join(lines)}</title>'
        f"<style>{CSS}</style></head><body><header><div class='eyebrow'>ANONYMOUS LONG PAPER DRAFT · OFFLINE PREVIEW</div>"
        f"<h1>{'<br>'.join(lines)}</h1><div class='author'>Anonymous submission</div></header>"
        f"<main class='columns'>{article}</main><section class='columns endmatter'>{end}</section>"
        f"<section class='columns endmatter'>{appendix}</section></body></html>", encoding="utf-8")
if __name__ == "__main__":
    build()
