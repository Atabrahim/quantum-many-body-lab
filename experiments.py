"""Generate the README figure or explore the biased double dot with a slider."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider

from quantumforge import dimer, hartree_fock, invert_density


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()
    u = np.linspace(0, 8, 161)
    exact = np.array([np.linalg.eigvalsh(dimer(1, x))[0] for x in u])
    rhf, uhf, _ = np.array([hartree_fock(1, x) for x in u]).T
    if np.any(exact > uhf + 1e-12) or np.any(uhf > rhf + 1e-12):
        raise ArithmeticError("Variational ordering violated")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.6))
    fig.subplots_adjust(
        left=0.09,
        right=0.97,
        bottom=0.25 if args.interactive else 0.16,
        top=0.85,
        wspace=0.31,
    )
    for ax in (left, right):
        ax.set(xlabel="Repulsion  U/t", xlim=(0, 8))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.18)
        ax.set_axisbelow(True)
    left.set_title("Symmetric dots  •  b/t = 0", weight="bold")
    left.set_ylabel("Ground-state energy  E/t")
    left.axvline(2, color="gray", ls=":", label="U/t = 2")
    for values, label, color, style in [
        (exact, "Exact", "#153451", "-"),
        (rhf, "Restricted HF", "#c04e22", "--"),
        (uhf, "Unrestricted HF", "#008178", "-."),
    ]:
        left.plot(u, values, style, color=color, lw=2.4, label=label)
    left.legend(frameon=False, fontsize=9)
    right.set(ylabel="Site population difference  nL − nR", ylim=(-2, 2))

    def density(b):
        return [invert_density(1, x, b)[0] for x in u]

    (line,) = right.plot(
        u, np.zeros_like(u), color="#153451", lw=2.5, label="Interacting pair"
    )
    free = right.axhline(
        line.get_ydata()[0],
        color="#c04e22",
        ls="--",
        label="Noninteracting at same bias",
    )

    # Keep labels on the opposite side of the response.
    def legend(b):
        right.legend(
            frameon=False, loc="upper right" if b >= 0 else "lower right", fontsize=9
        )

    def update(b):
        legend(b)
        values = density(b)
        line.set_ydata(values)
        free.set_ydata([values[0]] * 2)
        right.set_title(f"Charge redistribution  •  b/t = {b:g}", weight="bold")
        fig.canvas.draw_idle()

    update(2)
    if args.interactive:
        slider = Slider(
            fig.add_axes([0.25, 0.075, 0.55, 0.04]),
            "Bias b/t",
            -4,
            4,
            valinit=2,
            valstep=0.1,
        )
        slider.on_changed(update)
        plt.show()
    else:
        fig.savefig("dimer.png", dpi=180)


if __name__ == "__main__":
    main()
