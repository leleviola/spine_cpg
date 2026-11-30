"""Esperimenti e grafici.

    python experiments/experiments.py cpg      # sincronizzazione del CPG da fasi casuali (senza fisica)
    python experiments/experiments.py swim     # nuoto libero: figura + GIF
    python experiments/experiments.py tracking # fedelta' dell'onda: libero vs testa incastrata
    python experiments/experiments.py sweep    # velocita' vs frequenza e lunghezza d'onda
    python experiments/experiments.py turn     # sterzata con offset
    python experiments/experiments.py cocon    # co-contrazione dei tendini (rigidezza variabile)
    python experiments/experiments.py all
I risultati vanno in out/ (nella radice del repository)
"""
import argparse
import csv
import os
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap

from spine_cpg.cpg import HopfChain
from spine_cpg.sim import GaitParams, SpineSim
from spine_cpg.spine_model import SpineParams

# i risultati vanno in <radice del repository>/out/
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")
os.makedirs(OUT, exist_ok=True)

# --- palette di riferimento (dataviz) ---------------------------------------
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ)
DIV_CMAP = LinearSegmentedColormap.from_list("div", ["#256abf", "#86b6ef", "#f0efec", "#f0a29b", "#d03b3b"])
DIV_NEG, DIV_POS = "#256abf", "#d03b3b"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "regular", "axes.titlelocation": "left",
    "lines.linewidth": 2.0, "font.family": "DejaVu Sans",
})

BODY = SpineParams()
BL = BODY.length  # lunghezza corpo (m)


def it(x, nd=2):
    """Numero con virgola decimale (italiano)."""
    return f"{x:.{nd}f}".replace(".", ",")


def title(ax, text):
    ax.set_title(text, color=INK)


def direct_label(ax, x, y, text, color, **kw):
    ax.text(x, y, text, color=INK2, fontsize=9, va="center", **kw)
    ax.plot([x], [y], marker="o", ms=0, color=color)


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  ->", path)
    return path


def fft_gain_phase(r, f, t_start=4.0):
    """Guadagno e fase (act/cmd) per sezione alla frequenza f, su cicli interi."""
    t = r["t"]
    ncyc = int((t[-1] - t_start) * f)
    m = t >= t[-1] - ncyc / f - 1e-9
    e = np.exp(-2j * np.pi * f * t[m])
    c = (r["theta_cmd"][m] * e[:, None]).sum(0)
    a = (r["theta_act"][m] * e[:, None]).sum(0)
    return np.abs(a) / np.abs(c), a, c


def path_speed(r, t0, t1):
    """Velocita' media lungo la traiettoria (m/s): vale anche quando il corpo curva."""
    m = (r["t"] >= t0) & (r["t"] <= t1)
    c = r["com"][m]
    return np.linalg.norm(np.diff(c, axis=0), axis=1).sum() / (r["t"][m][-1] - r["t"][m][0])


def mean_speed(r, t0, t1):
    """Velocita' media in avanti (m/s) tra t0 e t1, dallo spostamento del baricentro."""
    i0, i1 = np.searchsorted(r["t"], t0), min(np.searchsorted(r["t"], t1), len(r["t"]) - 1)
    return (r["com"][i1, 0] - r["com"][i0, 0]) / (r["t"][i1] - r["t"][i0])


# ============================================================ 1. CPG da solo
def exp_cpg():
    print("[cpg] sincronizzazione da fasi casuali")
    S, n_waves = BODY.n_sections, 1.0
    phi = 2 * np.pi * n_waves / S
    cpg = HopfChain(S, freq=1.0, phase_lag=phi, init="random", seed=3)
    dt, T = 0.002, 8.0
    ts, dphi, out = [], [], []
    for i in range(int(T / dt)):
        cpg.step(dt)
        if i % 5 == 0:
            ts.append(i * dt)
            d = np.angle(cpg.z[1:] / cpg.z[:-1])
            dphi.append(np.degrees(d))
            out.append(cpg.output.copy())
    ts, dphi, out = np.array(ts), np.array(dphi), np.array(out)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for j in range(dphi.shape[1]):
        ax[0].plot(ts, dphi[:, j], color=BLUE, alpha=0.55, lw=1.3)
    ax[0].axhline(-np.degrees(phi), color=INK2, lw=1, ls="--")
    ax[0].text(1.95, -np.degrees(phi) + 14, f"obiettivo {-np.degrees(phi):.0f}°".replace("-", "−"), ha="right", color=INK2, fontsize=9)
    ax[0].set_xlim(0, 2)
    ax[0].set_xlabel("tempo (s)")
    ax[0].set_ylabel("sfasamento tra vicini (°)")
    title(ax[0], "Da fasi casuali allo sfasamento imposto")
    m = (ts > 6) & (ts < 8)
    for k, c in ((0, BLUE), (1, ORANGE)):
        ax[1].plot(ts[m], out[m, k], color=c)
    ax[1].plot([], [], color=BLUE, label="sezione 0 (testa)")
    ax[1].plot([], [], color=ORANGE, label="sezione 1 (in ritardo di 60°)")
    ax[1].legend(frameon=False, loc="upper center", ncol=2, fontsize=8.5)
    ax[1].set_xlabel("tempo (s)")
    ax[1].set_ylabel("uscita CPG (normalizzata)")
    ax[1].set_ylim(-1.3, 1.6)
    title(ax[1], "Uscite di due sezioni vicine a regime")
    save(fig, "cpg_sync.png")
    print(f"  sfasamento finale medio: {dphi[-1].mean():.1f}° (atteso {-np.degrees(phi):.1f}°)")


# ================================================================ 2. nuoto
def exp_swim(T=14.0):
    print("[swim] nuoto libero")
    sim = SpineSim(replace(BODY, free_base=True), GaitParams(freq=1.0, n_waves=1.0))
    r = sim.rollout(T, record_dt=0.04, with_shape=True)
    v = mean_speed(r, 5.0, T)
    print(f"  velocita' media (5-{T:.0f} s): {v:.3f} m/s = {v / BL:.2f} lunghezze-corpo/s")

    t = r["t"]
    fig, axs = plt.subplots(2, 2, figsize=(11, 6.6))
    # (a) spazio-tempo
    ax = axs[0, 0]
    lim = np.degrees(np.abs(r["theta_act"]).max())
    im = ax.imshow(np.degrees(r["theta_act"]).T, aspect="auto", origin="upper", cmap=DIV_CMAP,
                   vmin=-lim, vmax=lim, extent=[t[0], t[-1], BODY.n_sections - 0.5, -0.5])
    ax.grid(False)
    ax.set_xlim(8, 12)
    ax.set_xlabel("tempo (s)")
    ax.set_ylabel("sezione (0 = testa)")
    title(ax, "Angolo di sezione: strisce oblique = onda viaggiante")
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("angolo (°)   blu: −y · rosso: +y", color=INK2)
    cb.outline.set_visible(False)
    # (b) comandato vs reale
    ax = axs[0, 1]
    s = BODY.n_sections - 1
    ax.plot(t, np.degrees(r["theta_cmd"][:, s]), color=BLUE, label="comandato")
    ax.plot(t, np.degrees(r["theta_act"][:, s]), color=ORANGE, label="reale")
    ax.set_xlim(8, 12)
    ax.set_ylim(-45, 55)
    ax.set_xlabel("tempo (s)")
    ax.set_ylabel("angolo sezione di coda (°)")
    ax.legend(frameon=False, loc="upper center", ncol=2)
    title(ax, "La coda segue il comando del CPG")
    # (c) avanzamento
    ax = axs[1, 0]
    ax.plot(t, r["com"][:, 0] * 100, color=BLUE)
    ax.set_xlabel("tempo (s)")
    ax.set_ylabel("posizione in avanti (cm)")
    title(ax, f"Avanza a {v * 100:.0f} cm/s ({it(v / BL)} lunghezze-corpo/s)")
    # (d) tensioni
    ax = axs[1, 1]
    sec = 3
    ns = BODY.n_sections
    ax.plot(t, r["tension"][:, sec], color=BLUE, label="tendine sinistro (+y)")
    ax.plot(t, r["tension"][:, ns + sec], color=ORANGE, label="tendine destro (−y)")
    ax.set_xlim(8, 12)
    ax.set_ylim(0, 2.7)
    ax.set_xlabel("tempo (s)")
    ax.set_ylabel("tensione (N)")
    ax.legend(frameon=False, loc="upper center", ncol=2)
    title(ax, "Sezione 3: i tendini si alternano e possono solo tirare")
    fig.tight_layout()
    save(fig, "swim_overview.png")

    make_gif(r, v)
    return r


def make_gif(r, v, t_from=2.0, name="swim.gif"):
    print("  [gif] rendering...")
    idx = np.where(r["t"] >= t_from)[0]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ns = BODY.n_sections
    tmax = max(1.0, r["tension"].max())
    head = np.array([r["pts"][i][0] for i in range(len(r["t"]))])

    def draw(k):
        i = idx[k]
        ax.clear()
        ax.set_facecolor(SURFACE)
        c = r["com"][i]
        ax.set_xlim(c[0] - 0.5, c[0] + 0.5)
        ax.set_ylim(c[1] - 0.222, c[1] + 0.222)
        ax.set_aspect("equal")
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        j0 = max(idx[0], i - 75)
        ax.plot(head[j0:i + 1, 0], head[j0:i + 1, 1], color=AXIS, lw=1.0, zorder=1)
        pts = r["pts"][i]
        ax.plot(pts[:, 0], pts[:, 1], color="#c3c2b7", lw=13, solid_capstyle="round", zorder=2)
        ax.plot(pts[:, 0], pts[:, 1], color="#898781", lw=1.2, zorder=3)
        ax.plot(pts[:-1, 0], pts[:-1, 1], "o", color=INK2, ms=4, zorder=4)
        ax.plot(pts[0, 0], pts[0, 1], "o", color=INK, ms=7, zorder=5)
        ten = r["tension"][i]
        for s in range(ns):
            for side, off in (("L", 0), ("R", ns)):
                f = ten[off + s]
                poly = r["tendons"][i][(s, side)]
                if f > 0.05:
                    col = SEQ_CMAP(min(1.0, 0.25 + 0.75 * f / tmax))
                    ax.plot(poly[:, 0], poly[:, 1], color=col, lw=1.5 + 3.0 * min(1, f / tmax), zorder=6)
                else:
                    ax.plot(poly[:, 0], poly[:, 1], color=MUTED, lw=0.8, ls=":", zorder=6)
        ax.text(0.01, 0.97, f"t = {r['t'][i]:4.1f} s", transform=ax.transAxes, va="top", color=INK2, fontsize=9)
        ax.text(0.99, 0.97, "tendini: tesi (blu, spessore = tensione) / lenti (punti)",
                transform=ax.transAxes, va="top", ha="right", color=INK2, fontsize=8)
        ax.text(0.01, 0.04, f"{it(v / BL)} lunghezze-corpo/s", transform=ax.transAxes, color=INK2, fontsize=9)

    anim = FuncAnimation(fig, draw, frames=len(idx), interval=40)
    path = os.path.join(OUT, name)
    anim.save(path, writer=PillowWriter(fps=25), dpi=90)
    plt.close(fig)
    print("  ->", path)


# ============================================================= 3. tracking
def exp_tracking(f=1.0, T=14.0):
    print("[tracking] fedelta' dell'onda")
    res = {}
    for label, free in (("nuoto libero", True), ("testa incastrata", False)):
        sim = SpineSim(replace(BODY, free_base=free), GaitParams(freq=f))
        r = sim.rollout(T)
        g, a, c = fft_gain_phase(r, f)
        res[label] = dict(gain=g, lag=np.degrees(np.angle(a[1:] / a[:-1])),
                          lag_cmd=np.degrees(np.angle(c[1:] / c[:-1])))
        print(f"  {label}: guadagno {np.round(g, 2)}  sfasamento tra sezioni {np.round(res[label]['lag'], 0)}")
    S = BODY.n_sections
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    cols = {"nuoto libero": BLUE, "testa incastrata": ORANGE}
    for k, d in res.items():
        ax[0].plot(range(S), d["gain"], "-o", color=cols[k], ms=5, label=k)
        ax[1].plot(range(1, S), d["lag"], "-o", color=cols[k], ms=5, label=k)
    ax[0].axhline(1, color=INK2, lw=1, ls="--", label="ideale (1)")
    ax[0].set_ylim(0.4, 1.35)
    ax[0].set_xticks(range(S))
    ax[0].set_xlabel("sezione (0 = testa)")
    ax[0].set_ylabel("ampiezza reale / comandata")
    ax[0].legend(frameon=False, loc="lower right")
    title(ax[0], "Guadagno di ogni sezione")
    lag_cmd = res["nuoto libero"]["lag_cmd"].mean()
    ax[1].axhline(lag_cmd, color=INK2, lw=1, ls="--", label=f"comandato ({lag_cmd:.0f}°)")
    ax[1].set_xticks(range(1, S))
    ax[1].set_xlabel("coppia di sezioni (i−1 → i)")
    ax[1].set_ylabel("sfasamento misurato (°)")
    ax[1].legend(frameon=False, loc="lower right")
    title(ax[1], "Sfasamento tra sezioni vicine")
    fig.tight_layout()
    save(fig, "tracking.png")


# ================================================================ 4. sweep
def exp_sweep(T=12.0):
    print("[sweep] velocita' vs frequenza e lunghezza d'onda")
    freqs = [0.5, 0.75, 1.0, 1.5, 2.0]
    waves = [0.5, 0.75, 1.0, 1.25, 1.5]
    V = np.zeros((len(waves), len(freqs)))
    for i, w in enumerate(waves):
        for j, f in enumerate(freqs):
            sim = SpineSim(replace(BODY, free_base=True), GaitParams(freq=f, n_waves=w))
            r = sim.rollout(T, record_dt=0.05)
            V[i, j] = mean_speed(r, 5.0, T) / BL
        print(f"  n_waves={w}: ", np.round(V[i], 2))
    with open(os.path.join(OUT, "sweep.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["n_waves \\ freq_Hz"] + freqs)
        for w, row in zip(waves, V):
            wr.writerow([w] + [f"{x:.4f}" for x in row])
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    im = ax.imshow(V, origin="lower", cmap=SEQ_CMAP, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(freqs)), [str(f) for f in freqs])
    ax.set_yticks(range(len(waves)), [str(w) for w in waves])
    ax.set_xlabel("frequenza del CPG (Hz)")
    ax.set_ylabel("lunghezze d'onda lungo il corpo")
    bi, bj = np.unravel_index(np.argmax(V), V.shape)
    ax.text(bj, bi, f"{V[bi, bj]:.2f}", ha="center", va="center", color="white", fontsize=10, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("velocità (lunghezze-corpo/s)", color=INK2)
    cb.outline.set_visible(False)
    title(ax, "Velocità in avanti: massimo evidenziato")
    save(fig, "sweep.png")
    print(f"  migliore: f={freqs[bj]} Hz, n_waves={waves[bi]} -> {V[bi, bj]:.2f} BL/s")


# ================================================================= 5. turn
def exp_turn(T=20.0):
    print("[turn] sterzata con offset")
    offs = [-6, -3, 0, 3, 6]
    cols = {-6: DIV_NEG, -3: "#6da7ec", 0: INK2, 3: "#f0a29b", 6: DIV_POS}
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    rates = []
    for o in offs:
        sim = SpineSim(replace(BODY, free_base=True), GaitParams(freq=1.0, offset_joint_deg=o))
        r = sim.rollout(T, record_dt=0.05)
        ax[0].plot(r["com"][:, 0], r["com"][:, 1], color=cols[o], lw=2, label=f"{o:+d}°".replace("-", "−"))
        m = r["t"] > 6
        rate = np.degrees(np.polyfit(r["t"][m], np.unwrap(r["yaw"][m]), 1)[0])
        rates.append(rate)
        print(f"  offset {o:+d}°/giunto: velocita' angolare {rate:+.1f} °/s, velocita' sul percorso {path_speed(r, 6, T) / BL:.2f} BL/s")
    ax[0].set_aspect("equal")
    ax[0].legend(frameon=False, title="offset per giunto", title_fontsize=9, loc="upper right", fontsize=9)
    ax[0].set_xlabel("x (m)")
    ax[0].set_ylabel("y (m)")
    title(ax[0], "Traiettorie del baricentro (offset per giunto)")
    ax[1].axhline(0, color=AXIS, lw=1)
    ax[1].plot(offs, rates, "-o", color=BLUE, ms=6)
    ax[1].set_xlabel("offset per giunto (°)")
    ax[1].set_ylabel("velocità di imbardata (°/s)")
    title(ax[1], "Un solo parametro governa la sterzata")
    fig.tight_layout()
    save(fig, "turn.png")


# =============================================================== 6. cocon
def exp_cocon(T=14.0):
    print("[cocon] co-contrazione dei tendini")
    cs = [0.0, 0.001, 0.002, 0.003, 0.004]
    amp, spd, tens = [], [], []
    for c in cs:
        sim = SpineSim(replace(BODY, free_base=True), GaitParams(freq=1.0, cocontraction=c))
        r = sim.rollout(T, record_dt=0.02)
        m = r["t"] > 5
        amp.append(np.degrees(np.abs(r["theta_act"][m, -1]).max()))
        spd.append(mean_speed(r, 5.0, T) / BL)
        tens.append(r["tension"][m].mean())
        print(f"  c={c * 1000:.0f} mm: ampiezza coda {amp[-1]:.1f}°, velocita' {spd[-1]:.2f} BL/s, tensione media {tens[-1]:.2f} N")
    xs = [c * 1000 for c in cs]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))
    for a, y, lab, t in zip(ax, (tens, amp, spd),
                            ("tensione media dei tendini (N)", "ampiezza di coda (°)", "velocità (lunghezze-corpo/s)"),
                            ("La tensione media cresce molto", "L'ampiezza resta quasi uguale", "La velocità cala")):
        a.plot(xs, y, "-o", color=BLUE, ms=5)
        a.set_ylim(0, max(y) * 1.15)
        a.set_xlabel("co-contrazione (mm di accorciamento)")
        a.set_ylabel(lab)
        title(a, t)
    fig.tight_layout()
    save(fig, "cocontraction.png")


EXPS = dict(cpg=exp_cpg, swim=exp_swim, tracking=exp_tracking, sweep=exp_sweep, turn=exp_turn, cocon=exp_cocon)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=list(EXPS) + ["all"])
    a = ap.parse_args()
    for k in (EXPS if a.what == "all" else [a.what]):
        EXPS[k]()
