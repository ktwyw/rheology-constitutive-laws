"""Extract gallery figures directly from the executed chapter notebooks into docs/images (never redrawn).

The first two figures of every chapter go to the README gallery, and Figure 1.3 heads the checks table.
"""

from __future__ import annotations

import base64
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    written: set[str] = set()
    seen_chapters: set[str] = set()

    for nb_path in sorted((ROOT / "notebooks").glob("*/*.ipynb")):
        chapter = nb_path.stem.split("_")[0]
        if chapter in seen_chapters:
            raise RuntimeError(f"Duplicate chapter prefix {chapter!r} in {nb_path.name}")
        seen_chapters.add(chapter)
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
        needed = 3 if chapter == "01" else 2
        if len(imgs) < needed:
            raise RuntimeError(f"{nb_path.name}: expected at least {needed} figures, found {len(imgs)}")
        for k in range(1, needed + 1):
            fname = f"ch{chapter}_fig{k}.png"
            (OUT / fname).write_bytes(imgs[k - 1])
            written.add(fname)
        print(f"{nb_path.name}: exported {needed} gallery figures ({len(imgs)} total in notebook)")

    if not written:
        raise RuntimeError("No chapter notebooks found under notebooks/*/*.ipynb")
    for stale in sorted(OUT.glob("ch*.png")):
        if stale.name not in written:
            stale.unlink()


if __name__ == "__main__":
    main()
