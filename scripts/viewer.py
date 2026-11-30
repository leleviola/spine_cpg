"""Viewer interattivo MuJoCo con il CPG attivo.

    python scripts/viewer.py

Serve un display (desktop Ubuntu). Non gira in ambienti senza schermo.
"""
import time

import mujoco.viewer

from spine_cpg import GaitParams, SpineSim


def main():
    sim = SpineSim(gait=GaitParams(freq=1.0))
    with mujoco.viewer.launch_passive(sim.model, sim.data) as v:
        v.cam.distance, v.cam.elevation = 1.2, -90   # vista dall'alto
        i = 0
        while v.is_running():
            t0 = time.time()
            sim.step()                               # CPG + tendini + mj_step
            i += 1
            if i % 10 == 0:
                v.sync()
            time.sleep(max(0.0, sim.model.opt.timestep - (time.time() - t0)))


if __name__ == "__main__":
    main()
