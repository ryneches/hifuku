#!/usr/bin/env python3
"""
Export a marimo notebook to PDF via a LaTeX intermediary.
Prose and figure outputs are included; code cells are hidden.

Usage
-----
  python scripts/export_pdf.py
  python scripts/export_pdf.py notebooks/hifuku_validation_v2.py -o hifuku_v2.pdf
  python scripts/export_pdf.py notebooks/hifuku_validation_v2.py --keep-tex
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def export_ipynb(nb_path: Path, out_path: Path) -> None:
    subprocess.run(
        [
            "marimo", "export", "ipynb",
            "--include-outputs",
            "--force",
            str(nb_path),
            "-o", str(out_path),
        ],
        check=True,
    )


# ---------------------------------------------------------------------------
# Output promotion helpers


def _extract_marimo_figures(html: str) -> list[str]:
    """Return base64 PNG strings from marimo data-data attributes.

    Cells that return mo.vstack([fig, ...]) serialize each matplotlib figure
    as a double-JSON-encoded data-data attribute:

        data-data='"{\\"image/png\\": \\"data:image/png;base64,...\\"}"'

    HTML-unescape + two json.loads calls recover the dict; the data-URI prefix
    is stripped before returning.
    """
    import html as _html_lib
    import json
    import re

    results = []
    for m in re.finditer(r"data-data='([^']+)'", html):
        try:
            outer = json.loads(_html_lib.unescape(m.group(1)))  # → str
            inner = json.loads(outer)                            # → dict
            if isinstance(inner, dict) and "image/png" in inner:
                uri = inner["image/png"]
                prefix = "data:image/png;base64,"
                results.append(uri[len(prefix):] if uri.startswith(prefix) else uri)
        except Exception:
            continue
    return results


def _extract_toyplot_svgs(html: str) -> list[str]:
    """Return raw SVG strings from Toyplot iframe srcdoc attributes."""
    import html as _html_lib
    import re

    results = []
    for m in re.finditer(r"srcdoc='([^']+)'", html):
        inner = _html_lib.unescape(m.group(1))
        # Greedy match: from first <svg to last </svg>
        svg_m = re.search(r"(<svg[\s\S]*</svg>)", inner)
        if svg_m:
            results.append(svg_m.group(1))
    return results


def _svg_to_png_b64(svg_text: str, tmp_dir: Path) -> str | None:
    """Convert an SVG string to a base64-encoded PNG via ImageMagick convert."""
    import base64

    key = abs(hash(svg_text)) % 10**9
    svg_file = tmp_dir / f"_svg_{key}.svg"
    png_file = svg_file.with_suffix(".png")
    svg_file.write_text(svg_text, encoding="utf-8")
    r = subprocess.run(
        ["convert", "-density", "150", "-background", "white",
         str(svg_file), str(png_file)],
        capture_output=True,
    )
    if r.returncode != 0 or not png_file.exists():
        return None
    return base64.b64encode(png_file.read_bytes()).decode("ascii")


def _html_to_latex(html: str) -> str | None:
    """Convert HTML (with data tables) to LaTeX via pandoc.

    Returns None if pandoc produces no table environment.
    """
    r = subprocess.run(
        ["pandoc", "-f", "html", "-t", "latex"],
        input=html, capture_output=True, text=True,
    )
    if r.returncode != 0:
        return None
    latex = r.stdout.strip()
    if r"\begin{longtable}" in latex or r"\begin{tabular}" in latex:
        return latex
    return None


def _new_outputs_for_html(html: str, tmp_dir: Path) -> list:
    """Return a list of new nbformat outputs to inject for a text/html cell output.

    Handles three cases:
    1. Marimo data-data figures (matplotlib inside mo.vstack) → image/png
    2. Toyplot/toytree iframe SVGs → image/png via ImageMagick
    3. HTML data tables (GreatTables, etc.) → text/latex via pandoc
    """
    import nbformat

    results = []

    # Case 1: marimo data-data (matplotlib figures)
    pngs = _extract_marimo_figures(html)
    if pngs:
        for b64 in pngs:
            results.append(nbformat.v4.new_output(
                "display_data", data={"image/png": b64}, metadata={},
            ))
        # data-data cells don't co-occur with iframes or tables
        return results

    # Case 2: Toyplot SVG iframes
    for svg_text in _extract_toyplot_svgs(html):
        b64 = _svg_to_png_b64(svg_text, tmp_dir)
        if b64:
            results.append(nbformat.v4.new_output(
                "display_data", data={"image/png": b64}, metadata={},
            ))

    # Case 3: HTML data tables (only if a header row is present)
    if "<table" in html and ("<thead" in html or "<th" in html):
        latex = _html_to_latex(html)
        if latex:
            results.append(nbformat.v4.new_output(
                "display_data", data={"text/latex": latex}, metadata={},
            ))

    return results


def promote_outputs(ipynb_path: Path, tmp_dir: Path) -> int:
    """Inject image/png and text/latex outputs for text/html cell outputs.

    Returns the total number of new outputs added.
    """
    import nbformat

    nb = nbformat.read(str(ipynb_path), as_version=4)
    n = 0
    for cell in nb.cells:
        new_outputs = []
        for output in cell.get("outputs", []):
            new_outputs.append(output)
            data = output.get("data", {})
            if "image/png" in data or "text/latex" in data:
                continue  # already has a usable output
            html = data.get("text/html", "")
            if isinstance(html, list):
                html = "".join(html)
            if not html:
                continue
            extras = _new_outputs_for_html(html, tmp_dir)
            new_outputs.extend(extras)
            n += len(extras)
        cell["outputs"] = new_outputs
    nbformat.write(nb, str(ipynb_path))
    return n


# ---------------------------------------------------------------------------


def export_latex(ipynb_path: Path, work_dir: Path) -> Path:
    """Convert ipynb to .tex in work_dir, writing all figure files alongside it.

    Returns the path to the produced .tex file.
    """
    import nbformat
    from nbconvert.exporters import LatexExporter
    from traitlets.config import Config

    nb = nbformat.read(str(ipynb_path), as_version=4)

    c = Config()
    c.LatexExporter.exclude_input = True
    c.LatexExporter.exclude_input_prompt = True
    c.LatexExporter.exclude_output_prompt = True

    exporter = LatexExporter(config=c)
    body, resources = exporter.from_notebook_node(nb)

    tex_path = work_dir / ipynb_path.with_suffix(".tex").name
    tex_path.write_text(body, encoding="utf-8")

    for fname, data in resources.get("outputs", {}).items():
        dest = work_dir / fname
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)

    return tex_path


def compile_pdf(tex_path: Path) -> Path:
    """Run xelatex twice (for cross-references) and return the produced PDF path."""
    cmd = [
        "xelatex",
        "-interaction=nonstopmode",
        "-output-directory", str(tex_path.parent),
        str(tex_path),
    ]
    for _ in range(2):
        result = subprocess.run(cmd, cwd=tex_path.parent, capture_output=True, text=True)
        if result.returncode != 0:
            log_tail = "\n".join(result.stdout.splitlines()[-60:])
            print(log_tail, file=sys.stderr)
            raise subprocess.CalledProcessError(result.returncode, cmd)

    return tex_path.with_suffix(".pdf")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "notebook",
        nargs="?",
        default="notebooks/hifuku_validation_v2.py",
        help="marimo notebook to export (default: notebooks/hifuku_validation_v2.py)",
    )
    ap.add_argument(
        "-o", "--output",
        default=None,
        metavar="PDF",
        help="output PDF path (default: <notebook stem>.pdf in current directory)",
    )
    ap.add_argument(
        "--keep-tex",
        action="store_true",
        help="copy the intermediate .tex and figure files alongside the output PDF",
    )
    args = ap.parse_args()

    nb_path = Path(args.notebook)
    if not nb_path.exists():
        sys.exit(f"notebook not found: {nb_path}")

    out_pdf = Path(args.output) if args.output else Path(nb_path.stem + ".pdf")

    with tempfile.TemporaryDirectory(prefix="hifuku_pdf_") as _tmp:
        tmp = Path(_tmp)
        ipynb_path = tmp / nb_path.with_suffix(".ipynb").name

        print(f"[1/4] marimo export ipynb  {nb_path}", flush=True)
        export_ipynb(nb_path, ipynb_path)

        print(f"[2/4] promoting outputs", flush=True)
        n = promote_outputs(ipynb_path, tmp)
        print(f"      {n} output(s) promoted (figures and tables)", flush=True)

        print(f"[3/4] nbconvert → LaTeX (code hidden)", flush=True)
        tex_path = export_latex(ipynb_path, tmp)

        print(f"[4/4] xelatex × 2", flush=True)
        pdf_path = compile_pdf(tex_path)

        shutil.copy2(pdf_path, out_pdf)

        if args.keep_tex:
            tex_dest = out_pdf.with_suffix(".tex")
            shutil.copy2(tex_path, tex_dest)
            for fig in tmp.rglob("*.png"):
                dest = out_pdf.parent / fig.relative_to(tmp)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(fig, dest)
            print(f"      .tex → {tex_dest}")

    print(f"Done: {out_pdf}")


if __name__ == "__main__":
    main()
