"""run_all.py — полный воспроизводимый прогон главы 05.

1) все check_*.py (результаты -> results/*.json, выборки -> data/*.npz);
2) plot_05_figures.py (figures/*.png, dpi=300);
3) render_chapter.py (chapter.template.md + results -> chapter.md);
4) build_pdf.py (chapter.md -> chapter.pdf); пропускается с флагом --no-pdf.
Печатает время и пиковую память (ru_maxrss) каждого шага.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = [
    "check_05_definitions.py",
    "check_05_distributions.py",
    "check_05_heavy.py",
    "check_05_inequalities.py",
    "check_05_sample.py",
    "check_05_cumulants.py",
    "check_05_chaos.py",
    "check_05_ar.py",
    "check_05_roulette.py",
    "check_05_problems.py",
    "plot_05_figures.py",
    "render_chapter.py",
    "build_pdf.py",
]

if __name__ == "__main__":
    steps = [s for s in STEPS if not ("--no-pdf" in sys.argv and s == "build_pdf.py")]
    total = time.time()
    for s in steps:
        t = time.time()
        print(f"=== {s}", flush=True)
        p = subprocess.Popen([sys.executable, os.path.join(HERE, s)], cwd=HERE,
                             stdout=subprocess.DEVNULL if s.startswith("check") else None)
        _, status, ru = os.wait4(p.pid, 0)
        p.returncode = os.waitstatus_to_exitcode(status)
        if p.returncode != 0:
            sys.exit(f"шаг {s} завершился с кодом {p.returncode}")
        print(f"    {time.time() - t:.1f} s, пик памяти {ru.ru_maxrss / 1024**2:.2f} ГБ", flush=True)
    print(f"=== всего {time.time() - total:.1f} s")
