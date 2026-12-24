"""One network per family, drawn beside its adjacency matrix.   python scripts/pairs_figure.py out.png A [--cols 2] [--which 1]"""
import argparse
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from n1000.build import run, select
from n1000.draw import _panel, draw

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("classes"); p.add_argument("--cols", type=int, default=2); p.add_argument("--which", type=float, default=.5)
    a = p.parse_args()
    fams = select(a.classes)
    nets, _, _ = run([(f.name, int(a.which * (f.n - 1))) for f in fams], 4)
    rows = -(-len(nets) // a.cols)
    fig, ax = plt.subplots(rows, 2 * a.cols, figsize=(3.6 * a.cols, 1.95 * rows), squeeze=False)
    for x in ax.ravel(): x.axis("off")
    for j, (net, m) in enumerate(nets):
        l, r = ax[j // a.cols, 2 * (j % a.cols)], ax[j // a.cols, 2 * (j % a.cols) + 1]
        draw(l, net, _panel((net, m)))
        r.imshow((net.matrix().toarray() > 0).reshape(200, 5, 200, 5).mean((1, 3)) ** .4, cmap="gray_r")
        l.set_title(m["title"], fontsize=7, loc="left", pad=2)
    fig.subplots_adjust(.01, .005, .99, .98, .03, .14); fig.savefig(a.out, dpi=170)
