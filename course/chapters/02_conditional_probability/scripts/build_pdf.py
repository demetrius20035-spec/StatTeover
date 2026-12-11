"""build_pdf.py — собирает chapter.pdf из chapter.md.

pandoc (markdown -> HTML, формулы оставляются как TeX) -> Chromium (Playwright,
Node.js) рендерит формулы KaTeX и печатает A4 с номерами страниц.
Требования: pandoc >= 2.11, Node.js с модулем playwright и Chromium,
npm (KaTeX ставится локально в build/node_modules при первом запуске).
"""
import os
import subprocess
import sys

from common import CHAPTER

BUILD = os.path.join(CHAPTER, "build")
FOOTER = "Глава 2. Условная вероятность и независимость"


def run(cmd, **kw):
    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True, **kw)


def main():
    if not os.path.isdir(os.path.join(BUILD, "node_modules", "katex")):
        run(["npm", "install", "--no-audit", "--no-fund"], cwd=BUILD)
    html = os.path.join(CHAPTER, "chapter.html")
    run([
        "pandoc", "chapter.md", "-s", "-o", html,
        "--toc", "--toc-depth=2", "--mathjax",
        "--css", "build/style.css",
        "--metadata", "toc-title=Содержание",
    ], cwd=CHAPTER)
    # стили pandoc по умолчанию ограничивают ширину body — убираем их
    with open(html, encoding="utf-8") as f:
        s = f.read()
    import re
    s = re.sub(r"<script[^>]*mathjax[^>]*>\s*</script>", "", s, flags=re.I)
    s = re.sub(r"<style>.*?</style>", "", s, count=1, flags=re.S)
    with open(html, "w", encoding="utf-8") as f:
        f.write(s)
    out = os.path.join(CHAPTER, "chapter.pdf")
    # playwright берётся из глобальных node-модулей (рядом с ним установлен Chromium)
    env = dict(os.environ)
    groot = subprocess.run(["npm", "root", "-g"], capture_output=True, text=True).stdout.strip()
    env["NODE_PATH"] = os.pathsep.join(p for p in (env.get("NODE_PATH", ""), groot) if p)
    run(["node", os.path.join(BUILD, "print_pdf.js"), html, out, FOOTER], env=env)
    os.remove(html)
    print(f"[pdf] {os.path.relpath(out, CHAPTER)}")


if __name__ == "__main__":
    sys.exit(main())
