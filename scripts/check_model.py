"""Verifica rapida: il modello MuJoCo si compila e ha le dimensioni attese."""
import mujoco

from spine_cpg import SpineParams, build_xml

p = SpineParams()
m = mujoco.MjModel.from_xml_string(build_xml(p))
print(f"OK: {m.nbody - 1} vertebre, {m.njnt} giunti, {m.ntendon} tendini, "
      f"{m.nu} attuatori, lunghezza {p.length:.2f} m")
