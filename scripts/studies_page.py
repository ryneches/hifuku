#!/usr/bin/env python
"""Write docs/studies.md, the documentation page of studies/README.md.

The page is the README, with each relative link changed so that it works
from docs/: a link into docs/ becomes a link within the site, and any other
link becomes a link to the file in the repository on GitHub.  A test holds
the page equal to what this script writes, so run it after an edit of the
README:

    python scripts/studies_page.py
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "studies" / "README.md"
PAGE = ROOT / "docs" / "studies.md"
REPOSITORY = "https://github.com/ryneches/hifuku/blob/main/"
_LINK = re.compile(r"\]\((?!https?://|#)([^)]+)\)")


def render(text: str) -> str:
    """The page for the text of the README."""
    def link(match):
        target = (README.parent / match.group(1)).resolve().relative_to(ROOT)
        if target.parts[0] == "docs":
            return f"]({Path(*target.parts[1:]).as_posix()})"
        return f"]({REPOSITORY}{target.as_posix()})"
    header = ("<!-- Written by scripts/studies_page.py from studies/README.md; "
              "edit the README. -->\n")
    return header + _LINK.sub(link, text)


def main() -> None:
    PAGE.write_text(render(README.read_text(encoding="utf-8")), encoding="utf-8")
    print(f"wrote {PAGE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
