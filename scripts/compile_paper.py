from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require", action="store_true", help="Fail when no TeX engine is available")
    args = parser.parse_args()
    latexmk = shutil.which("latexmk")
    pdflatex = shutil.which("pdflatex")
    completed = None
    if latexmk is not None:
        completed = subprocess.run(
            [latexmk, "-pdf", "-interaction=nonstopmode", "-outdir=build", "main.tex"],
            cwd=Path("paper"),
            check=False,
        )
    if completed is None or completed.returncode != 0:
        if pdflatex is None:
            message = "Neither a working latexmk nor pdflatex is available; using existing PDF."
            if args.require or not Path("paper/main.pdf").exists():
                raise SystemExit(message)
            print(message)
            return
        subprocess.run(
            [pdflatex, "-interaction=nonstopmode", "-output-directory=build", "main.tex"],
            cwd=Path("paper"),
            check=True,
        )
        bibtex = shutil.which("bibtex")
        aux_file = Path("paper/build/main.aux")
        if bibtex is not None and aux_file.exists():
            subprocess.run([bibtex, "build/main"], cwd=Path("paper"), check=True)
        for _ in range(2):
            subprocess.run(
                [pdflatex, "-interaction=nonstopmode", "-output-directory=build", "main.tex"],
                cwd=Path("paper"),
                check=True,
            )
    shutil.copy2("paper/build/main.pdf", "paper/main.pdf")


if __name__ == "__main__":
    main()
