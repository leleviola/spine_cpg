"""Modello MJCF parametrico di una colonna vertebrale a tendini (planare).

Geometria
---------
- N vertebre = capsule rigide in catena lungo -x (la testa e' v0 all'origine,
  la coda e' a x negativo, quindi "avanti" = +x).
- Tra due vertebre c'e' un giunto di rotazione attorno a z con rigidezza e
  smorzamento: rappresenta il nucleo flessibile (molla / TPU / silicone).
- I tendini sono in sezioni: ogni sezione copre `joints_per_section` giunti e ha
  una coppia di tendini antagonisti (sinistra y>0, destra y<0), instradati
  attraverso occhielli (site) posti a meta' di ogni vertebra, a distanza
  `tendon_offset` dall'asse.
- Ogni tendine e' tirato da un attuatore *in posizione sulla lunghezza* (come un
  servo con puleggia) e puo' solo tirare (forza <= 0), mai spingere.
- Convenzione: angolo di giunto positivo = la coda si piega verso +y.

Il fluido usa il modello a ellissoide di MuJoCo (drag anisotropo): e' cio' che
permette la propulsione ondulatoria anguilliforme.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class SpineParams:
    n_sections: int = 6
    joints_per_section: int = 2
    seg_len: float = 0.04            # m, lunghezza vertebra
    radius: float = 0.014            # m
    tendon_offset: float = 0.012     # m, braccio dei tendini (d)
    joint_stiffness: float = 0.06    # N m/rad, rigidezza del nucleo flessibile
    joint_damping: float = 0.004     # N m s/rad
    joint_range_deg: float = 35.0
    tendon_kp: float = 6000.0        # N/m, rigidezza servo-tendine
    tendon_kv: float = 60.0          # N s/m
    tendon_fmax: float = 10.0        # N, tensione massima del tendine
    free_base: bool = True           # False: testa incastrata nel mondo
    fluid_density: float = 1000.0
    fluid_viscosity: float = 0.001
    body_density: float = 1000.0     # neutralmente galleggiante
    timestep: float = 0.002

    @property
    def n_joints(self) -> int:
        return self.n_sections * self.joints_per_section

    @property
    def n_bodies(self) -> int:
        return self.n_joints + 1

    @property
    def length(self) -> float:
        return self.n_bodies * self.seg_len


def build_xml(p: SpineParams) -> str:
    l, r, d = p.seg_len, p.radius, p.tendon_offset
    rng = np.deg2rad(p.joint_range_deg)
    K, S = p.joints_per_section, p.n_sections

    out = ['<mujoco model="spine_cpg">',
           '  <compiler angle="radian"/>',
           f'  <option timestep="{p.timestep}" integrator="implicitfast" gravity="0 0 0" '
           f'density="{p.fluid_density}" viscosity="{p.fluid_viscosity}"/>',
           '  <default>',
           f'    <geom type="capsule" size="{r}" fluidshape="ellipsoid" density="{p.body_density}" '
           'contype="0" conaffinity="0" rgba="0.2 0.5 0.8 1"/>',
           '    <default class="spine">',
           f'      <joint type="hinge" axis="0 0 -1" limited="true" range="{-rng:.6f} {rng:.6f}" '
           f'stiffness="{p.joint_stiffness}" damping="{p.joint_damping}" armature="1e-5"/>',
           '    </default>',
           '    <default class="base">',
           '      <joint limited="false" stiffness="0" damping="0"/>',
           '    </default>',
           f'    <site size="{d / 6:.5f}" rgba="1 0.3 0.2 1"/>',
           '  </default>',
           '  <worldbody>']

    def body(i: int, indent: int):
        pad = ' ' * indent
        s = [f'{pad}<body name="v{i}" pos="{"0 0 0" if i == 0 else f"{-l} 0 0"}">']
        if i == 0 and p.free_base:
            s += [f'{pad}  <joint class="base" name="bx" type="slide" axis="1 0 0"/>',
                  f'{pad}  <joint class="base" name="by" type="slide" axis="0 1 0"/>',
                  f'{pad}  <joint class="base" name="bz" type="hinge" axis="0 0 1"/>']
        if i > 0:
            s.append(f'{pad}  <joint class="spine" name="j{i}"/>')
        s.append(f'{pad}  <geom fromto="0 0 0 {-l} 0 0"/>')
        s.append(f'{pad}  <site name="s{i}L" pos="{-l / 2} {d} 0"/>')
        s.append(f'{pad}  <site name="s{i}R" pos="{-l / 2} {-d} 0"/>')
        if i < p.n_bodies - 1:
            s += body(i + 1, indent + 2)
        s.append(f'{pad}</body>')
        return s

    out += body(0, 4)
    out.append('  </worldbody>')

    out.append('  <tendon>')
    for s in range(S):
        for side, rgba in (("L", "0.9 0.2 0.2 1"), ("R", "0.2 0.7 0.3 1")):
            out.append(f'    <spatial name="t{s}{side}" width="{d / 5:.5f}" rgba="{rgba}">')
            for b in range(s * K, s * K + K + 1):
                out.append(f'      <site site="s{b}{side}"/>')
            out.append('    </spatial>')
    out.append('  </tendon>')

    out.append('  <actuator>')
    for s in range(S):
        for side in "LR":
            out.append(f'    <position name="m{s}{side}" tendon="t{s}{side}" kp="{p.tendon_kp}" '
                       f'kv="{p.tendon_kv}" forcerange="{-p.tendon_fmax} 0"/>')
    out.append('  </actuator>')
    out.append('</mujoco>')
    return '\n'.join(out)

