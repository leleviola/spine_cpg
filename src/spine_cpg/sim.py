"""Simulatore: CPG di Hopf -> angoli di sezione -> lunghezze dei tendini -> MuJoCo."""
from dataclasses import dataclass

import mujoco
import numpy as np

from .cpg import HopfChain
from .spine_model import SpineParams, build_xml


@dataclass
class GaitParams:
    freq: float = 1.0               # Hz
    n_waves: float = 1.0            # lunghezze d'onda lungo il corpo
    amp_joint_deg: float = 18.0     # ampiezza per giunto alla coda (deg)
    amp_head_ratio: float = 0.4     # ampiezza in testa / ampiezza in coda
    offset_joint_deg: float = 0.0   # offset per giunto (>0 curva verso +y)
    cocontraction: float = 0.0      # m: accorcia entrambi i tendini (rigidezza)
    coupling: float = 10.0
    alpha: float = 20.0
    ramp_time: float = 1.0          # s, rampa iniziale dell'ampiezza
    init: str = "locked"            # "locked" | "random"
    backward: bool = False          # onda coda -> testa


class SpineSim:
    def __init__(self, body: SpineParams | None = None, gait: GaitParams | None = None):
        self.body = body or SpineParams()
        self.gait = gait or GaitParams()
        self.S = self.body.n_sections
        self.K = self.body.joints_per_section
        self.model = mujoco.MjModel.from_xml_string(build_xml(self.body))
        self.data = mujoco.MjData(self.model)
        m = self.model

        nm = mujoco.mj_name2id
        J = mujoco.mjtObj
        self.qadr = np.array([m.jnt_qposadr[nm(m, J.mjOBJ_JOINT, f"j{i}")]
                              for i in range(1, self.S * self.K + 1)])
        self.act = {sd: [nm(m, J.mjOBJ_ACTUATOR, f"m{s}{sd}") for s in range(self.S)] for sd in "LR"}
        self.ten = {sd: [nm(m, J.mjOBJ_TENDON, f"t{s}{sd}") for s in range(self.S)] for sd in "LR"}
        self.body_ids = [nm(m, J.mjOBJ_BODY, f"v{i}") for i in range(self.body.n_bodies)]
        self._build_tables()
        self.reset()

    # ------------------------------------------------------------------ mappa
    def _build_tables(self):
        """Tabella angolo di sezione -> lunghezza di ciascun tendine.

        Si usa la cinematica esatta di MuJoCo (nessuna approssimazione dl = d*theta):
        si impone alla sezione una curvatura uniforme e si legge la lunghezza.
        """
        m, S, K = self.model, self.S, self.K
        d2 = mujoco.MjData(m)
        self.theta_lim = np.deg2rad(self.body.joint_range_deg) * K * 0.9
        self.grid = np.linspace(-self.theta_lim, self.theta_lim, 81)
        self.tab = {sd: np.zeros((S, len(self.grid))) for sd in "LR"}
        for s in range(S):
            idx = self.qadr[s * K:(s + 1) * K]
            for gi, th in enumerate(self.grid):
                d2.qpos[:] = 0
                d2.qpos[idx] = th / K
                mujoco.mj_forward(m, d2)
                for sd in "LR":
                    self.tab[sd][s, gi] = d2.ten_length[self.ten[sd][s]]
        self.rest_len = {sd: self.tab[sd][:, len(self.grid) // 2].copy() for sd in "LR"}

    def tendon_targets(self, theta_cmd, cocontraction=0.0):
        """Angoli di sezione (S,) -> lunghezze target (L, R) dei tendini."""
        th = np.clip(theta_cmd, -self.theta_lim, self.theta_lim)
        L = np.array([np.interp(th[s], self.grid, self.tab["L"][s]) for s in range(self.S)])
        R = np.array([np.interp(th[s], self.grid, self.tab["R"][s]) for s in range(self.S)])
        return L - cocontraction, R - cocontraction

    # ---------------------------------------------------------------- stato
    def reset(self):
        g = self.gait
        mujoco.mj_resetData(self.model, self.data)
        sign = -1.0 if g.backward else 1.0
        phi = sign * 2 * np.pi * g.n_waves / self.S
        self.cpg = HopfChain(self.S, freq=g.freq, alpha=g.alpha, k=g.coupling,
                             phase_lag=phi, init=g.init)
        s = np.linspace(0, 1, self.S)
        self.theta_amp = self.K * np.deg2rad(g.amp_joint_deg) * (g.amp_head_ratio + (1 - g.amp_head_ratio) * s)
        self.theta_off = self.K * np.deg2rad(g.offset_joint_deg)
        L, R = self.tendon_targets(np.zeros(self.S))
        self.data.ctrl[self.act["L"]] = L
        self.data.ctrl[self.act["R"]] = R
        mujoco.mj_forward(self.model, self.data)
        self.theta_cmd = np.zeros(self.S)

    # -------------------------------------------------------------- controllo
    def command(self):
        g = self.gait
        ramp = min(1.0, self.data.time / g.ramp_time) if g.ramp_time > 0 else 1.0
        self.theta_cmd = ramp * self.theta_amp * self.cpg.output + self.theta_off
        L, R = self.tendon_targets(self.theta_cmd, g.cocontraction)
        self.data.ctrl[self.act["L"]] = L
        self.data.ctrl[self.act["R"]] = R

    def step(self):
        self.cpg.freq = self.gait.freq
        self.cpg.step(self.model.opt.timestep)
        self.command()
        mujoco.mj_step(self.model, self.data)

    # ---------------------------------------------------------------- misure
    def section_angles(self):
        return self.data.qpos[self.qadr].reshape(self.S, self.K).sum(axis=1)

    def body_points(self):
        """Posizioni (x, y) dei giunti piu' la punta della coda: (n_bodies + 1, 2)."""
        d = self.data
        pts = [d.xpos[b, :2].copy() for b in self.body_ids]
        last = self.body_ids[-1]
        R = d.xmat[last].reshape(3, 3)
        pts.append(d.xpos[last, :2] + R[:2, :2] @ np.array([-self.body.seg_len, 0.0]))
        return np.array(pts)

    def tendon_polylines(self):
        """Per ogni tendine, i punti (x, y) degli occhielli attraversati."""
        d, m = self.data, self.model
        K = self.K
        lines = {}
        for s in range(self.S):
            for sd in "LR":
                ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"s{b}{sd}")
                       for b in range(s * K, s * K + K + 1)]
                lines[(s, sd)] = d.site_xpos[ids, :2].copy()
        return lines

    def tensions(self):
        f = self.data.actuator_force
        return -f[self.act["L"]], -f[self.act["R"]]

    def rollout(self, T, record_dt=0.02, with_shape=False):
        """Simula T secondi e registra le grandezze principali."""
        dt = self.model.opt.timestep
        n = int(round(T / dt))
        every = max(1, int(round(record_dt / dt)))
        rec = {k: [] for k in ("t", "theta_cmd", "theta_act", "com", "yaw", "tension")}
        if with_shape:
            rec.update(pts=[], tendons=[])
        for i in range(n):
            self.step()
            if i % every == 0:
                d = self.data
                rec["t"].append(d.time)
                rec["theta_cmd"].append(self.theta_cmd.copy())
                rec["theta_act"].append(self.section_angles())
                rec["com"].append(d.subtree_com[self.body_ids[0], :2].copy())
                rec["yaw"].append(d.qpos[2] if self.body.free_base else 0.0)
                tl, tr = self.tensions()
                rec["tension"].append(np.concatenate([tl, tr]))
                if with_shape:
                    rec["pts"].append(self.body_points())
                    rec["tendons"].append({k: v for k, v in self.tendon_polylines().items()})
        out = {k: (np.array(v) if k != "tendons" else v) for k, v in rec.items()}
        if not np.all(np.isfinite(out["theta_act"])):
            raise RuntimeError("Simulazione instabile (NaN): riduci kp o il timestep")
        return out
