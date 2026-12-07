import csv

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def plot_run(path, summary):
    with (path / "control.csv").open(encoding="utf-8") as h:
        centers = [r for r in csv.DictReader(h) if r["J0_V"]]
    fig = Figure(figsize=(8.4, 4.0), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    x = [int(r["iteration"]) for r in centers]
    ax.plot(x, [float(r["J0_V"]) for r in centers], ".-", label="Feedback PD at center command")
    if centers[0]["reference_V"]:
        ax.plot(x, [float(r["reference_V"]) for r in centers], label="Reference PD at center command")
    colors = {"capture": "#35788a", "track": "#33804a", "reacquire": "#a94722"}
    for idx, name in summary["transitions"]:
        ax.axvline(idx, color=colors[name], alpha=0.45, linestyle="--")
        ax.text(
            idx, 0.98, name, transform=ax.get_xaxis_transform(), fontsize=8, va="top", color=colors[name]
        )
    ax.set(xlabel="Control iteration (zero-based)", ylabel="Detector reading (V)")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(path / "convergence.png", dpi=150)
