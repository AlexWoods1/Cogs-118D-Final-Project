from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

ROUTES = {
    "green": "UUUUURRRRR",
    "yellow": "RRUUURRRUU",
    "red": "RUURURRURU",
}
COLORS = {
    "green": "#2ca02c",
    "yellow": "#e6b800",
    "red": "#d62728",
    "novel": "#4C78A8",
}
TURNS = {"green": 1, "yellow": 3, "red": 7}
# Novel routes share only S/G with learned (first step differs).
NOVELS = {
    "green": "RRRRRUUUUU",
    "red": "UUUUURRRRR",
}


def cells(route, start=(0, 5)):
    x, y = start
    pts = [(x, y)]
    for move in route:
        if move == "U":
            y -= 1
        elif move == "R":
            x += 1
        elif move == "D":
            y += 1
        elif move == "L":
            x -= 1
        pts.append((x, y))
    return pts


def draw_board(ax, routes, title, subtitle=None):
    ax.set_xlim(-0.55, 5.55)
    ax.set_ylim(-0.55, 5.55)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("#0b1f36")
    for spine in ax.spines.values():
        spine.set_visible(False)
    for row in range(6):
        for col in range(6):
            ax.add_patch(
                FancyBboxPatch(
                    (col - 0.42, row - 0.42),
                    0.84,
                    0.84,
                    boxstyle="round,pad=0.02,rounding_size=0.14",
                    facecolor="#163552",
                    edgecolor="none",
                    zorder=1,
                )
            )
    for name, route in routes:
        pts = cells(route)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(
            xs,
            ys,
            color=COLORS[name],
            lw=5.5,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=3,
            alpha=0.95,
        )
        ax.scatter(
            xs[1:-1],
            ys[1:-1],
            s=55,
            color=COLORS[name],
            zorder=4,
            edgecolors="white",
            linewidths=0.6,
        )
    ax.add_patch(Circle((0, 5), 0.28, color="#f39c12", zorder=5))
    ax.text(
        0,
        5,
        "S",
        ha="center",
        va="center",
        color="white",
        fontsize=11,
        fontweight="bold",
        zorder=6,
    )
    ax.add_patch(Circle((5, 0), 0.28, color="white", zorder=5))
    ax.text(
        5,
        0,
        "G",
        ha="center",
        va="center",
        color="#0b1f36",
        fontsize=11,
        fontweight="bold",
        zorder=6,
    )
    ax.set_title(title, fontsize=14, color="#111827", pad=10, fontweight="bold")
    if subtitle:
        ax.text(
            0.5,
            -0.08,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=10,
            color="#4B5563",
        )


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    for color in ("green", "yellow", "red"):
        fig, ax = plt.subplots(figsize=(4.2, 4.4), facecolor="white")
        turn_label = "1 turn" if TURNS[color] == 1 else f"{TURNS[color]} turns"
        draw_board(
            ax,
            [(color, ROUTES[color])],
            f"Practice · {color.title()}",
            subtitle=f"{turn_label} · flash then reproduce from memory",
        )
        path = out_dir / f"practice-{color}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        paths.append(path)

    for color in ("green", "red"):
        fig, ax = plt.subplots(figsize=(4.2, 4.4), facecolor="white")
        draw_board(
            ax,
            [(color, ROUTES[color]), ("novel", NOVELS[color])],
            f"Test · learned {color} + novel blue",
            subtitle="Both flash, then board goes dark · either route OK",
        )
        path = out_dir / f"test-{color}-novel.png"
        fig.tight_layout()
        fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        paths.append(path)

    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
