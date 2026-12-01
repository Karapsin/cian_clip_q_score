"""Build the tables-and-figures PDF from the notebook exports.

Requires XeLaTeX with geometry, booktabs, fontspec, and longtable, plus
fontconfig and DejaVu Serif. Run the figures and tables notebooks and
export_prompt_tables.py to refresh the exports.
"""

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import pymupdf


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from utils.paper_exhibits import (
    FIGURE_TITLES, FIGURE_VARIANTS, TABLE_TITLES, TABLE_VARIANTS, VARIANT_TITLES, number_label,
)


A4 = (595.28, 841.89)
MARGIN = 28
TABLE_GAP = 18
MIN_PAIR_SCALE = 0.90
PROMPT_TABLES = [
    ("9A", 8, "CLIP prompts used to score interior photos (old prompt set)", "table_09_A.tex"),
    ("9B", 8, "CLIP prompts used to score interior photos (recommended prompt set)", "table_09_B.tex"),
    ("10", 9, "CLIP prompts used to classify listing photos", "table_10.tex"),
]
FIGURE_PART_TITLES = {
    "08": {
        "A": {
            "a": "Interior polarity by total area and number of rooms",
            "b": "Interior polarity by number of rooms",
            "c": "Interior polarity by number of bathrooms",
        },
        "B": {
            "a": "Property scores by total area and number of rooms",
            "b": "Property scores by number of rooms",
            "c": "Property scores by number of bathrooms",
        },
    },
    "09": {
        "A": {
            "a": "Interior polarity by floor",
            "b": "Interior polarity by ceiling height",
            "c": "Interior polarity by repair type",
        },
        "B": {
            "a": "Property scores by floor",
            "b": "Property scores by ceiling height",
            "c": "Property scores by repair type",
        },
    },
    "15": {
        "A": {
            "a": "Held-out loss Shapley contributions from linear regression",
            "b": "Held-out loss Shapley contributions from gradient boosting",
        },
        "B": {
            "a": "Held-out loss Shapley contributions from linear regression",
            "b": "Held-out loss Shapley contributions from gradient boosting",
        },
    },
    "17": {
        "A": {
            "a": "Hazard ratios from the proportional hazards model",
            "b": "Partial effects on survival from the proportional hazards model",
        },
        "B": {
            "a": "Hazard ratios from the proportional hazards model",
            "b": "Partial effects on survival from the proportional hazards model",
        },
    },
    "A4": {
        "A": {
            "a": "Shapley contributions to held-out test MAE from linear regression",
            "b": "Shapley contributions to held-out test MAE from gradient boosting",
        },
        "B": {
            "a": "Shapley contributions to held-out test MAE from linear regression",
            "b": "Shapley contributions to held-out test MAE from gradient boosting",
        },
    },
}

TABLE_PREAMBLE = r"""
\documentclass[11pt]{article}
\usepackage[paperwidth=360mm,paperheight=400mm,margin=13mm]{geometry}
\usepackage{booktabs,fontspec}
\setmainfont{DejaVu Serif}
% The notebook exports put each multirow label on the first row of its group.
\newcommand{\multirow}[4][]{#4}
\pagestyle{empty}
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.10}
\newcommand{\exhibittable}[2]{%
  \begin{center}
    {\large\bfseries #1\par}
    \vspace{8pt}
    {\small\input{#2}\par}
  \end{center}
  \clearpage
}
\begin{document}
"""

PROMPT_TABLE_PREAMBLE = r"""
\documentclass[11pt]{article}
\usepackage[a4paper,margin=18mm]{geometry}
\usepackage{booktabs,fontspec,longtable}
\setmainfont{DejaVu Serif}
\pagestyle{empty}
\begin{document}
"""


@dataclass(frozen=True)
class RenderedTable:
    title: str
    page_index: int
    bounds: pymupdf.Rect


@dataclass(frozen=True)
class TableLayout:
    width: float
    height: float
    scale: float
    side_by_side: bool


def table_groups(directory):
    groups = []
    for number, name in TABLE_TITLES.items():
        group = []
        for variant in TABLE_VARIANTS.get(number, ("",)):
            suffix = f"_{variant}" if variant else ""
            title = f"Table {number_label(number)}{variant}. {name}"
            if variant:
                title += f" — {VARIANT_TITLES[variant]}"
            group.append((title, directory / f"table_{number}{suffix}.tex"))
        groups.append(group)
    groups.append([("Table S.1. Shared-sample asking-price models", directory / "table_price_shared.tex")])
    groups.append([("Table S.2. Shared-sample ad-closure models", directory / "table_duration_shared.tex")])
    return groups


def typeset_tables(groups, workspace):
    source = [TABLE_PREAMBLE]
    for group in groups:
        for title, path in group:
            shutil.copyfile(path, workspace / path.name)
            source.append(r"\exhibittable{" + title + "}{" + path.name + "}")
    source.append(r"\end{document}")
    (workspace / "tables.tex").write_text("\n".join(source), encoding="utf-8")
    result = subprocess.run(
        ["xelatex", "-interaction=nonstopmode", "-halt-on-error", "tables.tex"],
        cwd=workspace, env={**os.environ, "TEXMFVAR": str(workspace / "texmf-var")},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    )
    warnings = [line for line in result.stdout.splitlines() if line.startswith(("Missing character:", "Overfull "))]
    if result.returncode:
        raise RuntimeError(result.stdout)
    if warnings:
        raise RuntimeError("\n".join(warnings))
    return workspace / "tables.pdf"


def typeset_prompt_tables(project, workspace):
    directory = project / "outputs" / "tables"
    source = [PROMPT_TABLE_PREAMBLE]
    for number, counter, _, filename in PROMPT_TABLES:
        path = directory / filename
        shutil.copyfile(path, workspace / filename)
        source.append(r"\setcounter{table}{" + str(counter) + "}")
        source.append(r"\renewcommand{\thetable}{" + number + "}")
        source.append(r"\input{" + filename + "}")
        source.append(r"\clearpage")
    source.append(r"\end{document}")
    (workspace / "prompt_tables.tex").write_text("\n".join(source), encoding="utf-8")
    result = None
    for _ in range(2):
        result = subprocess.run(
            ["xelatex", "-interaction=nonstopmode", "-halt-on-error", "prompt_tables.tex"],
            cwd=workspace, env={**os.environ, "TEXMFVAR": str(workspace / "texmf-var")},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
        )
        if result.returncode:
            raise RuntimeError(result.stdout)
    warnings = [
        line for line in result.stdout.splitlines()
        if line.startswith(("Missing character:", "Overfull "))
    ]
    if warnings:
        raise RuntimeError("\n".join(warnings))
    return workspace / "prompt_tables.pdf"


def table_bounds(page):
    bounds = pymupdf.Rect()
    for kind, coordinates in page.get_bboxlog():
        if kind != "ignore-text":
            bounds |= pymupdf.Rect(coordinates)
    if bounds.is_empty:
        raise ValueError(f"Empty table on typeset page {page.number + 1}")
    return (bounds + (-1, -1, 1, 1)) & page.rect


def fit_table_sheet(tables):
    widths = [table.bounds.width for table in tables]
    heights = [table.bounds.height for table in tables]
    gap = TABLE_GAP * (len(tables) - 1)
    layouts = []
    for width, height in (A4, A4[::-1]):
        usable_width = width - 2 * MARGIN
        usable_height = height - 2 * MARGIN
        stacked = min(1, usable_width / max(widths), (usable_height - gap) / sum(heights))
        layouts.append(TableLayout(width, height, stacked, False))
        if len(tables) == 2:
            side_by_side = min(1, (usable_width - gap) / sum(widths), usable_height / max(heights))
            layouts.append(TableLayout(width, height, side_by_side, True))
    return max(layouts, key=lambda layout: layout.scale)


def append_table_sheet(document, typeset, tables, layout, outline):
    page = document.new_page(width=layout.width, height=layout.height)
    if layout.side_by_side:
        total_width = sum(table.bounds.width for table in tables) * layout.scale + TABLE_GAP
        position = (layout.width - total_width) / 2
    else:
        position = MARGIN
    for table in tables:
        width = table.bounds.width * layout.scale
        height = table.bounds.height * layout.scale
        if layout.side_by_side:
            x, y = position, MARGIN
            position += width + TABLE_GAP
        else:
            x, y = (layout.width - width) / 2, position
            position += height + TABLE_GAP
        frame = pymupdf.Rect(x, y, x + width, y + height)
        page.show_pdf_page(frame, typeset, table.page_index, clip=table.bounds)
        outline.append([2, table.title, page.number + 1])


def append_tables(document, typeset, groups, outline):
    if len(typeset) != sum(len(group) for group in groups):
        raise ValueError("Expected one typeset page per table")
    page_index = 0
    for group in groups:
        tables = []
        for title, _ in group:
            tables.append(RenderedTable(title, page_index, table_bounds(typeset[page_index])))
            page_index += 1
        layout = fit_table_sheet(tables)
        if len(tables) == 2 and layout.scale < MIN_PAIR_SCALE:
            for table in tables:
                single = [table]
                append_table_sheet(document, typeset, single, fit_table_sheet(single), outline)
        else:
            append_table_sheet(document, typeset, tables, layout, outline)


def append_prompt_tables(document, typeset, outline):
    first_page = len(document)
    for number, _, title, _ in PROMPT_TABLES:
        normalized_title = " ".join(title.split())
        page_index = next(
            (
                index for index, page in enumerate(typeset)
                if normalized_title in " ".join(re.sub(r"-\s+", "", page.get_text()).split())
            ),
            None,
        )
        if page_index is None:
            raise ValueError(f"Could not find prompt table caption: {title}")
        outline.append([2, f"Table {number}. {title}", first_page + page_index + 1])
    document.insert_pdf(typeset)


def append_titled_figure(document, figure, title):
    image = figure[0].rect
    width, height = A4[::-1] if image.width >= image.height else A4
    page = document.new_page(width=width, height=height)
    font_file = subprocess.check_output(
        ["fc-match", "-f", "%{file}", "DejaVu Serif:style=Bold"], text=True,
    ).strip()
    font = pymupdf.Font(fontfile=font_file)
    size = min(13.5, (width - 58) / font.text_length(title, fontsize=1))
    extent = font.text_length(title, fontsize=size)
    page.insert_font(fontname="ExhibitTitle", fontfile=font_file)
    page.insert_text(((width - extent) / 2, 34), title, fontname="ExhibitTitle", fontsize=size)
    page.show_pdf_page(pymupdf.Rect(25, 53, width - 25, height - 25), figure, 0)


def save_titled_figure(figure, title, output):
    with pymupdf.open() as titled:
        append_titled_figure(titled, figure, title)
        titled.save(output, deflate=True, garbage=4)


def append_figures(document, directory, outline):
    for number, name in FIGURE_TITLES.items():
        for variant in FIGURE_VARIANTS.get(number, ("",)):
            suffix = f"_{variant}" if variant else ""
            qualifier = f" · {VARIANT_TITLES[variant]}" if variant else ""
            title = f"Figure {number_label(number)}{variant}. {name}{qualifier}"
            path = directory / f"figure_{number}{suffix}.pdf"
            with pymupdf.open(path) as figure:
                if len(figure) != 1:
                    raise ValueError(f"Expected one page in {path}")
                titled_path = directory / f"figure_{number}{suffix}_with_title.pdf"
                save_titled_figure(figure, title, titled_path)
                if number in FIGURE_PART_TITLES:
                    for part, subtitle in FIGURE_PART_TITLES[number][variant].items():
                        part_suffix = f"{number}{part}_{variant}"
                        part_path = directory / f"figure_{part_suffix}.pdf"
                        part_title = (
                            f"Figure {number_label(number)}{variant}({part}). "
                            f"{subtitle} · {VARIANT_TITLES[variant]}"
                        )
                        with pymupdf.open(part_path) as part_figure:
                            if len(part_figure) != 1:
                                raise ValueError(f"Expected one page in {part_path}")
                            part_titled_path = directory / f"figure_{part_suffix}_with_title.pdf"
                            save_titled_figure(part_figure, part_title, part_titled_path)
                        with pymupdf.open(part_titled_path) as titled:
                            if len(titled) != 1:
                                raise ValueError(f"Expected one titled page in {part_titled_path}")
                            outline.append([2, part_title, len(document) + 1])
                            document.insert_pdf(titled)
                    continue
            with pymupdf.open(titled_path) as titled:
                if len(titled) != 1:
                    raise ValueError(f"Expected one titled page in {titled_path}")
                outline.append([2, title, len(document) + 1])
                document.insert_pdf(titled)


def build_pdf(project, output):
    groups = table_groups(project / "outputs" / "tables")
    with TemporaryDirectory(prefix=".exhibits-", dir=output.parent) as temporary, pymupdf.open() as document:
        workspace = Path(temporary)
        outline = [[1, "Tables", 1]]
        with pymupdf.open(typeset_tables(groups, workspace)) as typeset:
            append_tables(document, typeset, groups, outline)
        with pymupdf.open(typeset_prompt_tables(project, workspace)) as typeset:
            append_prompt_tables(document, typeset, outline)
        table_sheets = len(document)
        outline.append([1, "Figures", table_sheets + 1])
        append_figures(document, project / "outputs" / "figures", outline)
        document.set_toc(outline)
        document.set_metadata({"title": "Tables and figures"})
        rebuilt = workspace / "exhibits.pdf"
        document.save(rebuilt, deflate=True, garbage=4)
        rebuilt.replace(output)
        return table_sheets, len(document) - table_sheets


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output if args.output is not None else args.project / "tables_and_figures.pdf"
    tables, figures = build_pdf(args.project, output)
    print(f"Wrote {tables} table sheets and {figures} figure pages to {output}")
