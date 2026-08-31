from __future__ import annotations

import csv
import math
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "Figures"
MRDIFF_ROOT = ROOT.parent / "mrDiff"
MAIN_CSV = MRDIFF_ROOT / "results" / "final_9datasets_main.csv"
LAMBDA = 0.10


def latex_escape(text: str) -> str:
    return text.replace("_", r"\_").replace("%", r"\%")


def compile_tex(tex_path: Path) -> None:
    subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", tex_path.name],
        cwd=tex_path.parent,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def write_architecture() -> None:
    tex = r"""\documentclass[border=3pt]{standalone}
\usepackage{pict2e}
\usepackage{xcolor}
\begin{document}
\setlength{\unitlength}{1mm}
\begin{picture}(176,88)
\definecolor{base}{RGB}{40,104,160}
\definecolor{adapt}{RGB}{178,96,38}
\definecolor{fuse}{RGB}{72,132,86}
\definecolor{soft}{RGB}{242,245,248}
\newcommand{\boxnode}[5]{\put(#1,#2){\colorbox{#5!12}{\framebox(#3,#4){#5\strut}}}}
\newcommand{\nodebox}[6]{\put(#1,#2){\colorbox{#6!12}{\framebox(#3,#4){\shortstack{#5}}}}}
\newcommand{\arr}[4]{\color{black}\Line(#1,#2)(#3,#4)}
\newcommand{\arrowhead}[2]{\put(#1,#2){\circle*{1.2}}}
\nodebox{67}{76}{42}{8}{Historical sequence\\$X$}{black}
\arr{88}{76}{88}{68}\arrowhead{88}{68}
\nodebox{16}{55}{58}{12}{Base spectral branch\\spectral decomposition\\dominant reconstruction}{base}
\nodebox{103}{55}{58}{12}{Adaptive spectral branch\\rFFT amplitude + energy\\salience gate}{adapt}
\arr{88}{72}{45}{67}\arrowhead{45}{67}
\arr{88}{72}{132}{67}\arrowhead{132}{67}
\nodebox{21}{36}{48}{10}{Base guidance encoder\\$c_b$}{base}
\nodebox{108}{36}{48}{10}{safe modulation\\adaptive encoder $c_a$}{adapt}
\arr{45}{55}{45}{46}\arrowhead{45}{46}
\arr{132}{55}{132}{46}\arrowhead{132}{46}
\nodebox{63}{18}{51}{12}{Residual correction\\$\Delta c=c_a-c_b$\\$c=c_b+\lambda\Delta c$}{fuse}
\arr{45}{36}{72}{30}\arrowhead{72}{30}
\arr{132}{36}{106}{30}\arrowhead{106}{30}
\nodebox{126}{18}{38}{12}{Diffusion denoiser\\$\epsilon_\theta(x_t,t,c)$}{black}
\arr{114}{24}{126}{24}\arrowhead{126}{24}
\nodebox{70}{2}{36}{8}{Forecast $\hat{Y}$}{black}
\arr{145}{18}{88}{10}\arrowhead{88}{10}
\put(14,49){\color{base}\Line(14,49)(76,49)}
\put(17,47){\color{base}\scriptsize preserved stable guidance path}
\put(101,49){\color{adapt}\Line(101,49)(163,49)}
\put(105,47){\color{adapt}\scriptsize adaptive information is corrective}
\end{picture}
\end{document}
"""
    path = FIG_DIR / "figure1.tex"
    path.write_text(tex)
    compile_tex(path)


def load_main_gate_paths() -> dict[str, Path]:
    paths: dict[str, Path] = {}
    with MAIN_CSV.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["method"] != "Residual Safe-ASG":
                continue
            if row["dataset"] in {"ETTh1", "Weather", "Caiso"}:
                paths[row["dataset"]] = MRDIFF_ROOT / row["gate_weights_path"]
    return paths


def sample_points(values: list[float], max_points: int = 90) -> list[tuple[int, float]]:
    if len(values) <= max_points:
        return list(enumerate(values))
    step = (len(values) - 1) / (max_points - 1)
    points = []
    for i in range(max_points):
        idx = round(i * step)
        points.append((idx, values[idx]))
    return points


def polyline(values: list[float], x0: float, y0: float, w: float, h: float) -> str:
    sampled = sample_points(values)
    ymin = min(values)
    ymax = max(values)
    if math.isclose(ymin, ymax):
        ymax = ymin + 1.0
    coords = []
    n = max(idx for idx, _ in sampled) or 1
    for idx, value in sampled:
        x = x0 + w * idx / n
        y = y0 + h * (value - ymin) / (ymax - ymin)
        coords.append(f"({x:.2f},{y:.2f})")
    return r"\polyline" + "".join(coords)


def read_gate_file(path: Path) -> tuple[list[float], list[float], list[float]]:
    gate: list[float] = []
    effective: list[float] = []
    residual: list[float] = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            g = float(row["average_gate_weight"])
            e = float(row["average_effective_weight"])
            gate.append(g)
            effective.append(e)
            residual.append(LAMBDA * abs(e - 1.0))
    return gate, effective, residual


def fmt_range(values: list[float]) -> str:
    return f"{min(values):.3g}--{max(values):.3g}"


def write_spectral_plots() -> None:
    paths = load_main_gate_paths()
    panels = []
    for dataset in ["ETTh1", "Weather", "Caiso"]:
        gate, effective, residual = read_gate_file(paths[dataset])
        panels.append((dataset, "gate $w$", gate))
        panels.append((dataset, r"$s_{\mathrm{safe}}$", effective))
        panels.append((dataset, r"$\lambda\Vert s_{\mathrm{safe}}-1\Vert$", residual))

    rows = ["ETTh1", "Weather", "Caiso"]
    cols = ["gate $w$", r"$s_{\mathrm{safe}}$", r"$\lambda\Vert s_{\mathrm{safe}}-1\Vert$"]
    data = {(dataset, title): vals for dataset, title, vals in panels}
    chunks = [
        r"\documentclass[border=3pt]{standalone}",
        r"\usepackage{pict2e}",
        r"\usepackage{xcolor}",
        r"\begin{document}",
        r"\setlength{\unitlength}{1mm}",
        r"\begin{picture}(180,144)",
        r"\definecolor{curve}{RGB}{38,104,164}",
        r"\definecolor{axis}{RGB}{60,60,60}",
    ]
    x0s = [19, 76, 133]
    y0s = [101, 58, 15]
    w, h = 44, 32
    for i, col in enumerate(cols):
        chunks.append(fr"\put({x0s[i]},138){{\color{{black}}\makebox({w},0){{\normalsize {col}}}}}")
    for r, dataset in enumerate(rows):
        chunks.append(fr"\put(1,{y0s[r] + 13}){{\color{{black}}\makebox(15,0)[r]{{\small {dataset}}}}}")
        for c, col in enumerate(cols):
            vals = data[(dataset, col)]
            x0, y0 = x0s[c], y0s[r]
            chunks.append(r"\linethickness{0.18mm}")
            chunks.append(fr"\color{{axis}}\Line({x0},{y0})({x0 + w},{y0})")
            chunks.append(fr"\color{{axis}}\Line({x0},{y0})({x0},{y0 + h})")
            chunks.append(fr"\color{{axis}}\Line({x0 + w},{y0})({x0 + w},{y0 + h})")
            chunks.append(fr"\color{{axis}}\Line({x0},{y0 + h})({x0 + w},{y0 + h})")
            chunks.append(r"\linethickness{0.45mm}")
            chunks.append(fr"\color{{curve}}{polyline(vals, x0, y0, w, h)}")
            chunks.append(fr"\put({x0},{y0 - 5}){{\color{{black}}\makebox({w},0){{\footnotesize {latex_escape(fmt_range(vals))}}}}}")
    chunks.extend(
        [
            r"\put(0,2){\color{black}\makebox(180,0){\footnotesize frequency index (low to high; per-panel y-range shown)}}",
            r"\end{picture}",
            r"\end{document}",
        ]
    )
    path = FIG_DIR / "figure2.tex"
    path.write_text("\n".join(chunks) + "\n")
    compile_tex(path)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    write_architecture()
    write_spectral_plots()


if __name__ == "__main__":
    main()
