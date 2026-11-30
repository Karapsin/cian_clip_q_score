"""Export the CLIP prompt lists as LaTeX longtables."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PROMPTS_PATH = ROOT / "inputs" / "prompts.json"
OUTPUT_DIR = ROOT / "outputs" / "tables"

TEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def escape_tex(text: str) -> str:
    return "".join(TEX_ESCAPES.get(character, character) for character in text)


def render_longtable(
    caption: str,
    label: str,
    headers: list[str],
    rows: list[list[str]],
    note: str | None = None,
) -> str:
    column_widths = {
        2: ["0.20", "0.74"],
        3: ["0.16", "0.18", "0.60"],
    }[len(headers)]
    column_count = len(headers)
    columns = "@{}" + "".join(
        f"p{{{width}\\textwidth}}" for width in column_widths
    ) + "@{}"
    header = " & ".join(escape_tex(value) for value in headers) + r" \\"
    lines = [
        r"\begingroup",
        r"\small",
        r"\renewcommand{\arraystretch}{1.1}",
        f"\\begin{{longtable}}{{{columns}}}",
        f"\\caption{{{escape_tex(caption)}}}\\label{{{label}}}\\\\",
        r"\toprule",
        header,
        r"\midrule",
        r"\endfirsthead",
        rf"\multicolumn{{{column_count}}}{{c}}{{\tablename\ \thetable{{}} -- continued}} \\",
        r"\toprule",
        header,
        r"\midrule",
        r"\endhead",
        r"\midrule",
        rf"\multicolumn{{{column_count}}}{{r}}{{Continued on next page}} \\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]
    for row in rows:
        lines.append(" & ".join(escape_tex(value) for value in row) + r" \\")
    lines.append(r"\end{longtable}")
    if note:
        lines.extend([r"\par\smallskip\noindent\footnotesize " + note, ""])
    lines.extend([r"\endgroup", ""])
    return "\n".join(lines)


def interior_prompt_rows(prompts: dict, prompt_set: str) -> list[list[str]]:
    score_classes = {
        "pos": "Positive",
        "mid": "Mid",
        "neg": "Negative",
        "unfinished": "Unfinished",
    }
    rows = []
    for score_class, class_prompts in prompts[prompt_set].items():
        if score_class not in score_classes:
            raise ValueError(f"Unknown interior score class: {score_class}")
        for prompt in class_prompts:
            rows.append([score_classes[score_class], prompt])
    return rows


def classification_prompt_rows(prompts: dict) -> list[list[str]]:
    categories = {
        "interior": ("Interior", "Interior"),
        "view": ("Exterior", "View"),
        "street": ("Exterior", "Street"),
        "common": ("Exterior", "Common area"),
        "floor_plan": ("Floor plan", "Floor plan"),
    }
    rows = []
    for category, (predicted_class, category_label) in categories.items():
        category_prompts = prompts["iep"][category]
        for prompt in category_prompts:
            rows.append([predicted_class, category_label, prompt])
    return rows


def main() -> None:
    with PROMPTS_PATH.open(encoding="utf-8") as prompt_file:
        prompts = json.load(prompt_file)

    tables = {
        "table_09_A.tex": render_longtable(
            "CLIP prompts used to score interior photos (old prompt set)",
            "tab:interior-clip-prompts",
            ["Score class", "Prompt"],
            interior_prompt_rows(prompts, "interior_old"),
        ),
        "table_09_B.tex": render_longtable(
            "CLIP prompts used to score interior photos (recommended prompt set)",
            "tab:recommended-interior-clip-prompts",
            ["Score class", "Prompt"],
            interior_prompt_rows(prompts, "interior_recommended"),
            note=(
                r"\textit{Note:} The Unfinished prompts define a fourth class. Photos with "
                r"four-class softmax probability $p_{\mathrm{unfinished}} \geq 0.90$ are "
                r"excluded from the interior polarity score; property-level mean "
                r"$p_{\mathrm{unfinished}}$ is included separately in Variant B."
            ),
        ),
        "table_10.tex": render_longtable(
            "CLIP prompts used to classify listing photos",
            "tab:photo-classification-prompts",
            ["Predicted class", "Prompt category", "Prompt"],
            classification_prompt_rows(prompts),
        ),
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for filename, contents in tables.items():
        (OUTPUT_DIR / filename).write_text(contents, encoding="utf-8")
        print(f"Wrote {OUTPUT_DIR / filename}")


if __name__ == "__main__":
    main()
