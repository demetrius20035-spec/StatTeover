"""run_all.py — полный воспроизводимый прогон главы 01.

1) все check_*.py (результаты -> results/*.json, выборки -> data/*.npz);
2) plot_01_figures.py (figures/*.png, dpi=300);
3) render_chapter.py (chapter.template.md + results -> chapter.md);
4) build_pdf.py (chapter.md -> chapter.pdf); пропускается с флагом --no-pdf.
Печатает время каждого шага.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = [
    "check_01_axioms.py",
    "check_01_classical_examples.py",
    "check_01_geometric.py",
    "check_01_frequency.py",
    "check_01_logistic.py",
    "check_01_multiple_testing.py",
    "check_01_problems.py",
    "plot_01_figures.py",
    "render_chapter.py",
    "build_pdf.py",
]

if __name__ == "__main__":
    steps = [s for s in STEPS if not ("--no-pdf" in sys.argv and s == "build_pdf.py")]
    total = time.time()
    for s in steps:
        t = time.time()
        print(f"=== {s}", flush=True)
        subprocess.run([sys.executable, os.path.join(HERE, s)], check=True, cwd=HERE,
                       stdout=subprocess.DEVNULL if s.startswith("check") else None)
        print(f"    {time.time() - t:.1f} s", flush=True)
    print(f"=== всего {time.time() - total:.1f} s")
