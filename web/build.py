"""Bundle ``web/src`` into the single offline page ``web/aodl_bench.html``."""

import re
from pathlib import Path

HERE = Path(__file__).parent


def bundle() -> str:
    """Return the page with every script inlined."""
    html = (HERE / "src" / "index.html").read_text(encoding="utf-8")

    def inline(match: re.Match) -> str:
        code = (HERE / "src" / match[1]).read_text(encoding="utf-8")
        return f"<script>\n{code}</script>"

    return re.sub(r'<script src="([\w.]+)"></script>', inline, html)


if __name__ == "__main__":
    target = HERE / "aodl_bench.html"
    target.write_text(bundle(), encoding="utf-8", newline="\n")
    print(f"wrote {target}")
