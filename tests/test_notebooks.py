"""Structural, execution, MathJax, GFM, link, gallery, animation, and metadata tests for all notebooks and docs."""

from __future__ import annotations

import base64
import re
from pathlib import Path

import nbformat
import pytest
import yaml

import rheoconst

ROOT = Path(__file__).resolve().parents[1]

#: Number of chapters (and worked-solution notebooks) the book contains.
N_CHAPTERS = 16
#: The three README animations exist only in the finished book.
FINAL = N_CHAPTERS == 16


def _chapter_notebooks() -> list[Path]:
    return sorted((ROOT / "notebooks").rglob("*.ipynb"))


def _solution_notebooks() -> list[Path]:
    return sorted((ROOT / "solutions").rglob("*.ipynb"))


def _all_notebooks() -> list[Path]:
    return _chapter_notebooks() + _solution_notebooks()


def test_notebook_counts_and_pairing():
    """All chapters and worked-solution notebooks exist and pair 1-to-1 by part and number."""
    chapters = _chapter_notebooks()
    solutions = _solution_notebooks()
    assert len(chapters) == N_CHAPTERS
    assert len(solutions) == N_CHAPTERS

    ch_keys = [(p.parent.name, p.name[:2]) for p in chapters]
    sol_keys = [(p.parent.name, p.name[:2]) for p in solutions]
    assert ch_keys == sol_keys
    assert [num for _, num in ch_keys] == [f"{i:02d}" for i in range(1, N_CHAPTERS + 1)]


def test_notebook_execution_metadata_and_unique_ids():
    """Every notebook is nbformat >= 4.5, freshly executed, with unique cell IDs and zero errors/stderr."""
    seen_ids: set[str] = set()
    total_pngs = 0
    neg_zero_re = re.compile(r"(?<![\d.])-0(?:\.0+)?(?![\d.])")

    for path in _all_notebooks():
        nb = nbformat.read(path, as_version=4)
        assert nb.nbformat == 4 and nb.nbformat_minor >= 5, f"{path.name}: nbformat {nb.nbformat}.{nb.nbformat_minor}"
        assert nb.metadata.get("kernelspec", {}).get("name") == "python3", f"{path.name}: kernelspec mismatch"
        lang_info = nb.metadata.get("language_info", {})
        assert "version" not in lang_info, f"{path.name}: leaked language_info.version"

        expected_exec = 1
        for i, cell in enumerate(nb.cells):
            cid = cell.get("id")
            assert cid and isinstance(cid, str), f"{path.name} cell {i}: missing cell id"
            assert cid not in seen_ids, f"{path.name} cell {i}: duplicate cell id {cid!r}"
            seen_ids.add(cid)
            assert "execution" not in cell.metadata, f"{path.name} cell {i}: leaked execution metadata"

            if cell.cell_type == "code":
                assert cell.execution_count == expected_exec, (
                    f"{path.name} cell {i}: expected execution_count {expected_exec}, got {cell.execution_count}"
                )
                expected_exec += 1
                has_png = False
                for out in cell.outputs:
                    assert out.output_type != "error", f"{path.name} cell {i}: traceback {out.get('ename')}"
                    if out.output_type == "stream" and out.get("name") == "stderr":
                        assert not out.get("text", "").strip(), f"{path.name} cell {i}: stderr {out.get('text')!r}"
                    if out.output_type == "stream" and out.get("name") == "stdout":
                        assert not neg_zero_re.search(out.get("text", "")), (
                            f"{path.name} cell {i}: negative-zero stdout leak"
                        )
                    if out.output_type == "display_data" and "image/png" in out.get("data", {}):
                        has_png = True
                        total_pngs += 1
                if "plt.show()" in cell.source:
                    assert has_png, f"{path.name} cell {i}: plt.show() captured no image/png output"

    assert total_pngs >= 4 * N_CHAPTERS, f"Expected at least {4 * N_CHAPTERS} embedded figures, found {total_pngs}"


def test_colab_badges_bootstrap_pedagogy_and_relative_links():
    """Every notebook has a matching Colab badge, @main fallback bootstrap, valid links, and chapter pedagogy."""
    link_re = re.compile(r"\[[^\]]*\]\(([^)#]+)(?:#[^)]*)?\)")
    total_exercises = 0

    for path in _all_notebooks():
        rel_repo = path.relative_to(ROOT).as_posix()
        expected_colab = f"https://colab.research.google.com/github/ktwyw/rheology-constitutive-laws/blob/main/{rel_repo}"
        nb = nbformat.read(path, as_version=4)

        md_cells = [c.source for c in nb.cells if c.cell_type == "markdown"]
        code_cells = [c.source for c in nb.cells if c.cell_type == "code"]
        md_text = "\n\n".join(md_cells)

        assert expected_colab in md_cells[0], f"{path.name}: missing or mismatched Colab badge {expected_colab}"
        assert (
            "rheoconst[notebooks] @ git+https://github.com/ktwyw/rheology-constitutive-laws.git@main" in code_cells[0]
        ), f"{path.name}: missing @main [notebooks] Colab pip fallback in first code cell"
        assert "Path.cwd().parents" in code_cells[0], (
            f"{path.name}: first code cell should walk ancestor directories"
        )
        assert "importlib.invalidate_caches()" in code_cells[0], (
            f"{path.name}: missing importlib.invalidate_caches() in first code cell"
        )
        assert "What to trust" not in md_text, f"{path.name}: rename 'What to trust' to 'Scope and validity'"

        if path.parts[-3] == "notebooks":
            assert "**Learning objectives**" in md_cells[0], f"{path.name}: missing Learning objectives"
            assert "../../docs/notation.md" in md_cells[0], f"{path.name}: missing notation link"
            assert "../../docs/errata_check.md" in md_cells[0], f"{path.name}: missing errata_check link"
            assert "../../docs/references.md" in md_cells[0], f"{path.name}: missing references link"
            assert "Scope and validity" in md_text, f"{path.name}: missing 'Scope and validity' section"
            ex_match = re.search(r"^## Exercises\b(.*?)(?:^## |\Z)", md_text, re.M | re.S)
            assert ex_match is not None, f"{path.name}: missing '## Exercises' section"
            ex_matches = re.findall(r"^[1-9]\.\s+\*\*", ex_match.group(1), re.M)
            assert len(ex_matches) == 4, f"{path.name}: expected 4 numbered exercises, found {len(ex_matches)}"
            total_exercises += len(ex_matches)
        else:
            ch_num = int(path.name[:2])
            assert f"[Back to Chapter {ch_num}]" in md_cells[-1], (
                f"{path.name}: missing '[Back to Chapter {ch_num}]' footer"
            )

        md_no_math = re.sub(r"\$\$.*?\$\$", "", md_text, flags=re.S)
        md_no_math = re.sub(r"(?<!\\)\$[^$\n]+\$", "", md_no_math)
        for target in link_re.findall(md_no_math):
            target = target.strip()
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (path.parent / target).resolve()
            assert resolved.exists(), f"{path.name}: broken relative link {target!r}"

    assert total_exercises == 4 * N_CHAPTERS


def test_mathjax_gfm_and_markdown_hygiene():
    """Zero \\operatorname, zero bare ^*, zero legacy \\rm, and strict GFM inline-math safety."""
    markdown_it = pytest.importorskip("markdown_it")
    md = markdown_it.MarkdownIt()
    rm_re = re.compile(r"\\rm\b")

    def check_source(label: str, text: str) -> None:
        tokens = md.parse(text)
        for tok in tokens:
            if tok.type == "inline" and tok.children:
                prose = "".join(c.content for c in tok.children if c.type == "text")
                assert r"\operatorname" not in prose, f"{label}: contains unsupported \\operatorname"
                assert "^*" not in prose, f"{label}: contains bare ^* (use ^{{\\ast}} instead)"
                assert not rm_re.search(prose), f"{label}: contains legacy TeX \\rm (use \\mathrm{{...}})"
                cleaned = prose.replace(r"\$", "")
                assert cleaned.count("$") % 2 == 0, f"{label}: unmatched '$' in prose: {prose!r}"

    doc_files = [
        ROOT / "README.md",
        ROOT / "CHANGELOG.md",
        ROOT / "docs" / "intro.md",
        ROOT / "docs" / "notation.md",
        ROOT / "docs" / "errata_check.md",
        ROOT / "docs" / "references.md",
    ]
    for doc in doc_files:
        text = doc.read_text(encoding="utf-8")
        rel_name = doc.relative_to(ROOT).as_posix()
        check_source(rel_name, text)
        text_no_code = re.sub(r"```.*?```", "", text, flags=re.S)
        text_no_code = re.sub(r"`+[^`\n]+`+", "", text_no_code)
        text_no_code = re.sub(r"\$\$.*?\$\$", "", text_no_code, flags=re.S)
        assert "($" not in text_no_code, f"{rel_name}: avoid '($' which breaks GitHub GFM inline math"
        assert "$)" not in text_no_code, f"{rel_name}: avoid '$)' which breaks GitHub GFM inline math"
        assert "-$" not in text_no_code, f"{rel_name}: avoid '-$' which breaks GitHub GFM inline math"
        for m in re.finditer(r"(?<!\\)\$(?!\$)([^$\n]+?)(?<!\\)\$", text_no_code):
            expr = m.group(0)
            inner = m.group(1)
            start, end = m.span()
            prev_ch = text_no_code[start - 1] if start > 0 else " "
            next_ch = text_no_code[end] if end < len(text_no_code) else " "
            assert not inner[0].isspace() and not inner[-1].isspace(), (
                f"{rel_name}: leading/trailing space inside inline math breaks GFM: {expr!r}"
            )
            assert "%" not in inner, (
                f"{rel_name}: '%' inside inline math breaks GFM/KaTeX: {expr!r}"
            )
            assert not re.search(r"<[A-Za-z]", inner), (
                f"{rel_name}: '<letter' inside inline math triggers GFM HTML tag parsing: {expr!r}"
            )
            assert "'_" not in inner and ")_" not in inner, (
                f"{rel_name}: punctuation before '_' inside inline math breaks GFM: {expr!r}"
            )
            assert not prev_ch.isalnum(), (
                f"{rel_name}: alphanumeric char {prev_ch!r} attached before inline math {expr!r}"
            )
            assert not next_ch.isalnum(), (
                f"{rel_name}: alphanumeric char {next_ch!r} attached after inline math {expr!r}"
            )
            assert not re.search(r"\\[,;: ]", inner), (
                f"{rel_name}: GFM unescapes backslash spacing inside inline math: {expr!r}"
            )
        for line in text_no_code.splitlines():
            if line.lstrip().startswith("|"):
                for m in re.finditer(r"(?<!\\)\$(?!\$)([^$\n]+?)(?<!\\)\$", line):
                    assert "|" not in m.group(0), (
                        f"{rel_name}: unescaped pipe inside inline math on table row: {m.group(0)!r}"
                    )

    for path in _all_notebooks():
        nb = nbformat.read(path, as_version=4)
        for i, cell in enumerate(nb.cells):
            if cell.cell_type == "markdown":
                label = f"{path.name}[{i}]"
                check_source(label, cell.source)
                cell_no_code = re.sub(r"```.*?```", "", cell.source, flags=re.S)
                cell_no_code = re.sub(r"`+[^`\n]+`+", "", cell_no_code)
                cell_no_code = re.sub(r"\$\$.*?\$\$", "", cell_no_code, flags=re.S)
                assert "-$" not in cell_no_code, f"{label}: avoid '-$' which breaks GitHub GFM inline math"
                assert not re.search(r"\]\(https://doi\.org/10\.1016/[^)\s]*\(", cell_no_code), (
                    f"{label}: unencoded '(' inside Elsevier 10.1016 DOI URL"
                )
                for m in re.finditer(r"(?<!\\)\$(?!\$)([^$\n]+?)(?<!\\)\$", cell_no_code):
                    expr = m.group(0)
                    inner = m.group(1)
                    start, end = m.span()
                    prev_ch = cell_no_code[start - 1] if start > 0 else " "
                    next_ch = cell_no_code[end] if end < len(cell_no_code) else " "
                    assert not inner[0].isspace() and not inner[-1].isspace(), (
                        f"{label}: leading/trailing space inside inline math breaks GFM: {expr!r}"
                    )
                    assert "%" not in inner, (
                        f"{label}: '%' inside inline math breaks GFM/KaTeX: {expr!r}"
                    )
                    assert not re.search(r"<[A-Za-z]", inner), (
                        f"{label}: '<letter' inside inline math triggers GFM HTML tag parsing: {expr!r}"
                    )
                    assert not prev_ch.isalnum() and not next_ch.isalnum(), (
                        f"{label}: alphanumeric attached to '$' delimiter breaks GFM: {expr!r}"
                    )
                    assert "'_" not in inner and ")_" not in inner, (
                        f"{label}: punctuation before '_' inside inline math breaks GFM: {expr!r}"
                    )
                for line in cell_no_code.splitlines():
                    if line.lstrip().startswith("|"):
                        for m in re.finditer(r"(?<!\\)\$(?!\$)([^$\n]+?)(?<!\\)\$", line):
                            assert "|" not in m.group(0), (
                                f"{label}: unescaped pipe inside inline math on table row: {m.group(0)!r}"
                            )


def test_visuals_links_myst_toc_and_metadata_consistency():
    """All gallery PNGs, 3 pure-white GIFs, relative doc links, myst.yml TOC, and NU metadata are consistent."""
    img_dir = ROOT / "docs" / "images"
    pngs = sorted(img_dir.glob("ch*.png"))
    assert len(pngs) == 2 * N_CHAPTERS + 1, f"Expected {2 * N_CHAPTERS + 1} gallery PNGs, found {len(pngs)}"
    readme_text = (ROOT / "README.md").read_text(encoding="utf-8")

    # Verify byte-for-byte sync between every gallery PNG and its executed chapter notebook
    ch_png_bytes: dict[str, list[bytes]] = {}
    for nb_path in _chapter_notebooks():
        ch = nb_path.stem.split("_")[0]
        nb = nbformat.read(nb_path, as_version=4)
        imgs: list[bytes] = []
        for cell in nb.cells:
            if cell.cell_type != "code":
                continue
            for out in cell.outputs:
                if out.output_type == "display_data" and "image/png" in out.data:
                    raw = out.data["image/png"]
                    if isinstance(raw, list):
                        raw = "".join(raw)
                    imgs.append(base64.b64decode(raw))
        ch_png_bytes[ch] = imgs

    for p in pngs:
        assert p.stat().st_size > 2000, f"Tiny or empty gallery image {p.name}"
        assert f"docs/images/{p.name}" in readme_text, f"Unreferenced gallery image {p.name}"
        m = re.fullmatch(r"ch(\d{2})_fig(\d+)\.png", p.name)
        assert m is not None, f"Unexpected gallery filename {p.name}"
        ch, fig_idx = m.group(1), int(m.group(2))
        assert p.read_bytes() == ch_png_bytes[ch][fig_idx - 1], (
            f"Gallery PNG {p.name} is out of sync with executed Chapter {ch} figure {fig_idx}"
        )

    required_gifs = ["stress_ellipsoid.gif", "startup_overshoot.gif", "lodge_memory.gif"] if FINAL else []
    for name in required_gifs:
        p = img_dir / name
        assert p.is_file() and p.stat().st_size > 20_000, f"Missing or tiny animation {name}"
        raw = p.read_bytes()
        assert raw[:6] in (b"GIF87a", b"GIF89a"), f"{name}: invalid GIF header"
        packed = raw[10]
        assert packed & 0x80, f"{name}: missing global color table"
        gct_len = 2 ** ((packed & 0x07) + 1)
        gct = raw[13 : 13 + 3 * gct_len]
        has_pure_white = any(gct[3 * i : 3 * i + 3] == b"\xff\xff\xff" for i in range(gct_len))
        assert has_pure_white, f"{name}: global color table lacks exact #ffffff white entry"
        try:
            from PIL import Image
        except ModuleNotFoundError:
            pass
        else:
            with Image.open(p) as im:
                assert im.convert("RGB").getpixel((0, 0)) == (255, 255, 255), (
                    f"{name}: top-left background pixel is not pure #ffffff"
                )

    # Verify all local Markdown links, <img src>, and MyST {figure} paths in top-level & docs markdown
    link_re = re.compile(r"(?:!\[[^\]]*\]|\[[^\]]*\])\(([^)#]+)(?:#[^)]*)?\)")
    img_re = re.compile(r'<img\s+[^>]*src="([^"]+)"')
    fig_re = re.compile(r"^```\{figure\}\s+(\S+)", re.M)

    for doc_rel in (
        "README.md",
        "CONTRIBUTING.md",
        "DATA_LICENSE.md",
        "docs/intro.md",
        "docs/notation.md",
        "docs/errata_check.md",
        "docs/references.md",
    ):
        doc = ROOT / doc_rel
        assert doc.is_file(), f"Missing {doc_rel}"
        text = doc.read_text(encoding="utf-8")
        assert "ktwyw/dpl" not in text, f"{doc_rel}: do not link private repository ktwyw/dpl"
        assert not re.search(r"\]\(https://doi\.org/10\.1016/[^)\s]*\(", text), (
            f"{doc_rel}: unencoded '(' inside Elsevier 10.1016 DOI URL breaks Markdown link parsing"
        )
        targets = link_re.findall(text) + img_re.findall(text) + fig_re.findall(text)
        for target in targets:
            target = target.strip()
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (doc.parent / target).resolve()
            assert resolved.exists(), f"{doc_rel}: broken relative path {target!r}"

    # Verify myst.yml YAML structure, numbering.equation == False, custom CSS, and complete TOC
    myst_cfg = yaml.safe_load((ROOT / "myst.yml").read_text(encoding="utf-8"))
    assert myst_cfg["project"].get("numbering", {}).get("equation") is False, (
        "myst.yml must set project.numbering.equation: false to avoid double-numbering \\tag{...}"
    )
    toc_files: list[str] = []
    toc_titles: list[str] = []

    def collect_toc(items: list[dict]) -> None:
        for entry in items:
            if "title" in entry:
                toc_titles.append(entry["title"])
            if "file" in entry:
                toc_files.append(entry["file"])
            if "children" in entry:
                collect_toc(entry["children"])

    collect_toc(myst_cfg["project"]["toc"])
    for t in toc_titles:
        assert len(t) <= 28, f"myst.yml TOC title too long for single-line sidebar ({len(t)} chars): {t!r}"
    top_titles = [entry.get("title") for entry in myst_cfg["project"]["toc"] if "title" in entry]
    assert "Worked Solutions" in top_titles, "myst.yml must group solutions under 'Worked Solutions'"
    assert "Appendices" in top_titles, "myst.yml must group reference pages under 'Appendices'"
    assert (ROOT / myst_cfg["site"]["options"]["style"]).is_file(), "myst.yml custom stylesheet missing"
    assert len(toc_files) == 2 * N_CHAPTERS + 4, f"Expected {2 * N_CHAPTERS + 4} TOC entries, found {len(toc_files)}"
    for rel in toc_files:
        assert (ROOT / rel).is_file(), f"myst.yml TOC references missing file {rel!r}"
    expected_toc = {p.relative_to(ROOT).as_posix() for p in _all_notebooks()} | {
        "docs/intro.md",
        "docs/notation.md",
        "docs/errata_check.md",
        "docs/references.md",
    }
    assert set(toc_files) == expected_toc

    # Verify single source of truth for dependencies (no duplicate requirements.txt)
    assert not (ROOT / "requirements.txt").exists(), "requirements.txt should be removed (use pyproject.toml)"

    # Verify version and NU affiliation consistency
    version = rheoconst.__version__
    assert f'version = "{version}"' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version: "{version}"' in (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert f"## {version}" in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"`{version}`" in (ROOT / "README.md").read_text(encoding="utf-8")

    for meta_rel in ("README.md", "docs/intro.md", "myst.yml", "CITATION.cff"):
        text = (ROOT / meta_rel).read_text(encoding="utf-8")
        assert "School of Engineering, Nazarbayev University" in text, f"{meta_rel}: missing NU School of Engineering"
        assert "School of Engineering and Digital Sciences" not in text, f"{meta_rel}: outdated school name"
        assert "wangyanwei@gmail.com" in text, f"{meta_rel}: missing author email"
