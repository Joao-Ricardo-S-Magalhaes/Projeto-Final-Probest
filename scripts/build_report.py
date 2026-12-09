"""Gera RELATORIO.html pronto para impressão/PDF a partir de RELATORIO.md."""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

HTML_STYLE = """
  body { font-family: "Segoe UI", Arial, sans-serif; max-width: 960px; margin: 2rem auto; padding: 0 1.5rem; color: #1f2937; line-height: 1.6; }
  h1, h2, h3, h4 { color: #0f172a; margin-top: 1.6em; }
  h1 { border-bottom: 2px solid #1e40af; padding-bottom: 0.4rem; }
  h2 { border-bottom: 1px solid #cbd5e1; padding-bottom: 0.25rem; }
  table { border-collapse: collapse; width: 100%; margin: 1rem 0; font-size: 0.88rem; }
  th, td { border: 1px solid #cbd5e1; padding: 6px 8px; text-align: left; }
  th { background-color: #f1f5f9; font-weight: 600; }
  tr:nth-child(even) td { background-color: #f8fafc; }
  code { background: #f1f5f9; padding: 1px 4px; border-radius: 3px; font-size: 0.9em; }
  figure { margin: 1.4rem 0; text-align: center; page-break-inside: avoid; }
  figure img { max-width: 100%; height: auto; border: 1px solid #e2e8f0; border-radius: 4px; }
  figcaption { font-size: 0.85rem; color: #475569; margin-top: 0.35rem; }
  hr { border: 0; border-top: 1px solid #cbd5e1; margin: 2rem 0; }
  @media print {
    body { max-width: 100%; margin: 0.5cm; padding: 0; font-size: 10.5pt; }
    a { color: #1e40af; text-decoration: none; }
    h1, h2 { page-break-after: avoid; }
  }
"""


def markdown_to_html(md_text: str, title: str = "Relatório do Projeto — COE241 / COS868 (M-Lab NDT)") -> str:
    """Converte Markdown técnico (com blocos LaTeX, tabelas e imagens) em HTML autônomo."""
    math_blocks: list[str] = []

    def hold_math(m: re.Match[str]) -> str:
        math_blocks.append(m.group(0))
        return f"@@MATH_{len(math_blocks) - 1}@@"

    protected = re.sub(r"\$\$.*?\$\$", hold_math, md_text, flags=re.S)
    protected = re.sub(r"(?<!\\)\$(?!\s)(?:[^$\n]|\\\$)+?(?<!\s)\$", hold_math, protected)

    def fmt_inline(text: str) -> str:
        escaped = html.escape(text)
        escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
        escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
        escaped = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", escaped)
        escaped = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', escaped)
        return re.sub(r"@@MATH_(\d+)@@", lambda m: math_blocks[int(m.group(1))], escaped)

    lines = protected.splitlines()
    out: list[str] = []
    i = 0

    while i < len(lines):
        s = lines[i].strip()
        if not s:
            i += 1
            continue
        if s == "---":
            out.append("<hr/>")
            i += 1
            continue

        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
        if m_img:
            alt, src = html.escape(m_img.group(1)), html.escape(m_img.group(2))
            out.append(f'<figure><img src="{src}" alt="{alt}"/><figcaption>{alt}</figcaption></figure>')
            i += 1
            continue

        m_h = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m_h:
            lvl = len(m_h.group(1))
            out.append(f"<h{lvl}>{fmt_inline(m_h.group(2))}</h{lvl}>")
            i += 1
            continue

        if s.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            headers = [c.strip() for c in s.strip("|").split("|")]
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            tbl = ["<table><thead><tr>" + "".join(f"<th>{fmt_inline(h)}</th>" for h in headers) + "</tr></thead><tbody>"]
            for r in rows:
                tbl.append("<tr>" + "".join(f"<td>{fmt_inline(c)}</td>" for c in r) + "</tr>")
            tbl.append("</tbody></table>")
            out.append("\n".join(tbl))
            continue

        if s.startswith("- ") or re.match(r"^\d+\.\s+", s):
            is_ol = not s.startswith("- ")
            tag = "ol" if is_ol else "ul"
            items: list[str] = []
            while i < len(lines):
                cur = lines[i].strip()
                if is_ol and re.match(r"^\d+\.\s+", cur):
                    items.append(re.sub(r"^\d+\.\s+", "", cur))
                    i += 1
                elif (not is_ol) and cur.startswith("- "):
                    items.append(cur[2:])
                    i += 1
                elif lines[i].startswith("  ") and items and not cur.startswith("#"):
                    items[-1] += " " + cur
                    i += 1
                else:
                    break
            out.append(f"<{tag}>" + "".join(f"<li>{fmt_inline(it)}</li>" for it in items) + f"</{tag}>")
            continue

        para = [s]
        i += 1
        while (
            i < len(lines)
            and lines[i].strip()
            and not lines[i].strip().startswith(("#", "|", "- ", "![", "---"))
            and not re.match(r"^\d+\.\s+", lines[i].strip())
        ):
            para.append(lines[i].strip())
            i += 1
        out.append(f"<p>{fmt_inline(' '.join(para))}</p>")

    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8"/>
<title>{html.escape(title)}</title>
<script>
window.MathJax = {{
  tex: {{ inlineMath: [["$", "$"], ["\\\\(", "\\\\)"]], displayMath: [["$$", "$$"], ["\\\\[", "\\\\]"]] }}
}};
</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
<style>{HTML_STYLE}</style>
</head>
<body>
{chr(10).join(out)}
</body>
</html>
"""


def build_report(input_md: Path, output_html: Path) -> None:
    md_text = input_md.read_text(encoding="utf-8")
    html_text = markdown_to_html(md_text)
    output_html.write_text(html_text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Converte RELATORIO.md em RELATORIO.html.")
    parser.add_argument("--input", type=Path, default=ROOT_DIR / "RELATORIO.md")
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "RELATORIO.html")
    args = parser.parse_args()
    build_report(args.input, args.output)
    print(f"Relatório HTML gerado em: {args.output} ({args.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
